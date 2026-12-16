"""Project memory: the full daily logs and keyword search over them.

Every exchange is appended to <project>/logs/YYYY-MM-DD.log as it happens, so
the logs are the lossless record. <project>/logs.db indexes them in an FTS5
table, ranked by BM25 with a small recency bonus. Indexing is incremental: a
per-file byte cursor means only text appended since the last pass is indexed.

One LogStore per open project; switching projects closes one and opens another.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import itertools
import re
import sqlite3
import threading
from pathlib import Path

import logfiles

# --- retrieval tuning ---------------------------------------------------------

RRF_K = 60
# Worth well under one rank step at the top (1/60 - 1/61 = 0.00027): recency breaks
# near-ties only.
RECENCY_PEAK = 0.015 / RRF_K
RECENCY_DAYS = 64
CHUNK_CHARS = 512           # fine-grained hits
ENTRY_RE = re.compile(r"(?m)^(?=### \[\d{4}-\d{2}-\d{2} \d{2}:\d{2}\])")
STAMP_RE = re.compile(r"### \[(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\]")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

_STOPWORDS = {'the', 'not', 'about', 'they', 'how', 'are', 'as', 'by', 'in', 'you', 'to',
              'at', 'when', 'is', 'does', 'or', 'a', 'of', 'were', 'why', 'with', 'he',
              'did', 'where', 'i', 'we', 'she', 'it', 'which', 'an', 'do', 'that', 'and',
              'from', 'its', 'was', 'what', 'on', 'there', 'be', 'here', 'for', 'this'}


def fts_query(query: str) -> str | None:
    seen, toks = set(), []
    for t in re.findall(r"[A-Za-z0-9_]+", query.lower()):
        if len(t) < 2 or t in _STOPWORDS or t in seen:
            continue
        seen.add(t)
        toks.append(t)
    return " OR ".join(f'"{t}"' for t in toks) if toks else None


def recency_bonus(day: str) -> float:
    """Peak today, stepping down by log2(age) to 0 at RECENCY_DAYS."""
    try:
        age = (dt.date.today() - dt.date.fromisoformat((day or "")[:10])).days
    except ValueError:
        return 0.0
    if age <= 0:
        return RECENCY_PEAK
    if age >= RECENCY_DAYS:
        return 0.0
    step = RECENCY_PEAK / math.log2(RECENCY_DAYS)
    return max(0.0, RECENCY_PEAK - step * math.floor(math.log2(age)))


def check_date(value, name: str) -> str | None:
    if value in (None, ""):
        return None
    v = str(value).strip()
    try:
        dt.date.fromisoformat(v)
    except ValueError:
        raise ValueError(f"{name} must be YYYY-MM-DD, got {value!r}")
    return v


def _pieces(text: str, size: int) -> list[str]:
    """Cut text into pieces of at most `size` chars, at a line break or space when
    one falls in the last 40% of the window."""
    out, i = [], 0
    while len(text) - i > size:
        window = text[i:i + size]
        cut = max(window.rfind("\n", int(size * 0.6)), window.rfind(" ", int(size * 0.6)))
        cut = cut + 1 if cut > 0 else size
        out.append(text[i:i + cut])
        i += cut
    out.append(text[i:])
    return [p.strip() for p in out if p.strip()]


def split_chunks(text: str, target: int | None = None) -> list[str]:
    """Group whole log entries into chunks of about `target` chars. An entry longer
    than that is cut at line/word boundaries, each piece repeating its header line
    so a hit still says when it was said and by whom."""
    target = target or CHUNK_CHARS
    entries = [e.strip() for e in ENTRY_RE.split(text) if e.strip()]
    out, buf = [], ""
    for e in entries:
        if len(e) > target:
            if buf:
                out.append(buf)
                buf = ""
            head, _, body = e.partition("\n")
            if not STAMP_RE.match(head):
                head, body = "", e
            room = max(64, target - len(head) - 10)
            for n, piece in enumerate(_pieces(body, room)):
                label = head + (" (cont.)" if n else "")
                out.append(f"{label}\n{piece}" if label else piece)
            continue
        if buf and len(buf) + 2 + len(e) > target:
            out.append(buf)
            buf = ""
        buf = f"{buf}\n\n{e}" if buf else e
    if buf:
        out.append(buf)
    return out


# --- the log writer -------------------------------------------------------------

def append_entry(logs_dir: Path, who: str, text: str, when: dt.datetime | None = None) -> Path:
    return logfiles.append(logs_dir, who, text or "", when)[0]


# A hit stores a byte span and a part number. Several chunks of a long
# entry share one span. Reuse split_chunks to reconstruct their headers.
_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(text, content='', tokenize='unicode61');
CREATE TABLE IF NOT EXISTS spans (
    id INTEGER PRIMARY KEY, day TEXT, idx INTEGER, pos INTEGER, size INTEGER, part INTEGER,
    UNIQUE(day, idx));
CREATE TABLE IF NOT EXISTS files (
    day TEXT PRIMARY KEY, offset INTEGER, next_idx INTEGER, tail_hash TEXT, archive TEXT);
"""

_HEADER = re.compile(rb"^### \[\d{4}-\d{2}-\d{2} \d{2}:\d{2}\]")


def _entries(stream):
    buf = bytearray()
    for line in stream:
        if _HEADER.match(line) and buf:
            if not buf.endswith(b"\n\n"):
                return
            yield bytes(buf)
            buf.clear()
        buf.extend(line)
    if buf.endswith(b"\n\n"):
        yield bytes(buf)


def _groups(stream):
    """Group adjacent short entries just as split_chunks does."""
    start = stream.tell()
    group = []
    length = 0
    for entry in _entries(stream):
        size = len(entry.decode("utf-8", "replace").strip())
        if group and length + 2 + size > CHUNK_CHARS:
            raw = b"".join(group)
            yield start, raw
            start += len(raw)
            group, length = [], 0
        length += size + (2 if group else 0)
        group.append(entry)
    if group:
        yield start, b"".join(group)


def point_id(source: str, idx: int) -> int:
    return int(hashlib.md5(f"{source}#{idx}".encode()).hexdigest()[:15], 16)


class LogStore:
    def __init__(self, logs_dir: Path, db_path: Path):
        self.logs_dir = Path(logs_dir)
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._maintenance_day = None
        self.db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            self._check_stamp()
            self.db.executescript(_SCHEMA)
        except sqlite3.Error:
            self.db.close()
            raise

    def close(self):
        with self._lock:
            self.db.close()

    def _check_stamp(self):
        stamp = f"spans-v1|chunk={CHUNK_CHARS}"
        row = self.db.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
        if row and row[0] == stamp:
            return
        with self.db:
            self.db.execute("BEGIN")
            for table in ("vecs", "chunks", "spans", "files"):
                self.db.execute(f"DROP TABLE IF EXISTS {table}")
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('embedder', ?)", (stamp,))
        if row:
            self.db.execute("VACUUM")

    def maintain(self):
        with self._lock:
            today = dt.date.today()
            if self._maintenance_day == today:
                return 0
            count = logfiles.archive_logs(self.logs_dir, today)
            self._maintenance_day = today
            return count

    def log_files(self):
        return list(logfiles.daily_files(self.logs_dir).values())

    @staticmethod
    def _tail_hash(fh, offset):
        start = max(0, offset - 4096)
        fh.seek(start)
        return hashlib.sha256(fh.read(offset - start)).hexdigest()

    def _reset(self):
        # Contentless FTS5 on older SQLite versions supports delete-all.
        with self.db:
            self.db.execute("INSERT INTO chunks(chunks) VALUES('delete-all')")
            self.db.execute("DELETE FROM spans")
            self.db.execute("DELETE FROM files")

    def index(self):
        """Skip unchanged archives. Stored offsets refer to decompressed bytes."""
        with self._lock:
            paths = logfiles.daily_files(self.logs_dir)
            cursors = {r[0]: r[1:] for r in self.db.execute(
                "SELECT day,offset,next_idx,tail_hash,archive FROM files")}
            if cursors.keys() - paths.keys():
                self._reset()
                cursors.clear()
            added = 0
            for day, path in paths.items():
                offset, idx, tail, archived = cursors.get(day, (0, 0, "", ""))
                st = path.stat()
                version = f"{st.st_ino}:{st.st_size}:{st.st_ctime_ns}" if path.suffix == ".gz" else ""
                if version and version == archived:
                    continue
                with logfiles.open_log(path) as fh:
                    if offset and ((not version and st.st_size < offset)
                                   or self._tail_hash(fh, offset) != tail):
                        self._reset()
                        return self.index()
                    if not version and offset == st.st_size and not archived:
                        continue
                    fh.seek(offset)
                    with self.db:
                        for pos, raw in _groups(fh):
                            chunks = split_chunks(raw.decode("utf-8", "replace"))
                            for part, text in enumerate(chunks):
                                rid = self.db.execute(
                                    "INSERT INTO spans(day, idx, pos, size, part) VALUES(?,?,?,?,?)",
                                    (day, idx, pos, len(raw), part)).lastrowid
                                self.db.execute("INSERT INTO chunks(rowid,text) VALUES(?,?)", (rid, text))
                                idx += 1
                                added += 1
                            offset = pos + len(raw)
                        self.db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?,?)",
                                        (day, offset, idx, self._tail_hash(fh, offset), version))
            return added

    def _hits(self, rows):
        """Read each matched day in order, then restore search rank."""
        hits = {}
        for day, grouped in itertools.groupby(sorted(rows), key=lambda r: r[0]):
            if not DATE_RE.fullmatch(day):
                raise ValueError("Invalid date in search index")
            path = self.logs_dir / (day + ".log")
            if not path.exists():
                path = path.with_suffix(".log.gz")
            with logfiles.open_log(path) as fh:
                previous = None
                for _, idx, pos, size, part in grouped:
                    if pos != previous:
                        fh.seek(pos)
                        pieces = split_chunks(fh.read(size).decode("utf-8", "replace"))
                        previous = pos
                    text = pieces[part]
                    m = STAMP_RE.search(text)
                    source = day + ".log"
                    hits[day, idx] = dict(point_id=point_id(source, idx), text=text, date=day,
                                          stamp=m[1] if m else day, source=source, idx=idx)
        return [hits[r[0], r[1]] for r in rows]

    def _keyword(self, query, limit, date_from, date_to):
        match = fts_query(query)
        if not match:
            return []
        sql = ("SELECT day,idx,pos,size,part FROM chunks JOIN spans ON spans.id=chunks.rowid "
               "WHERE chunks MATCH ?")
        params = [match]
        if date_from:
            sql += " AND day >= ?"
            params.append(date_from)
        if date_to:
            sql += " AND day <= ?"
            params.append(date_to)
        rows = self.db.execute(sql + " ORDER BY bm25(chunks) LIMIT ?", (*params, limit)).fetchall()
        return rows

    def search(self, query: str, limit: int = 5, date_from: str | None = None,
               date_to: str | None = None) -> list[dict]:
        """BM25 search, best first. Each hit gains 'score'."""
        query = (query or "").strip()
        if not query:
            raise ValueError("query is empty")
        with self._lock:
            self.index()
            pool = max(int(limit) * 3, 12)
            rows = self._keyword(query, pool, date_from, date_to)
            scored = [(1.0 / (RRF_K + rank) + recency_bonus(row[0]), row)
                      for rank, row in enumerate(rows)]
            best = sorted(scored, key=lambda item: item[0], reverse=True)[:int(limit)]
            hits = self._hits([row for _, row in best])
            for hit, (score, _) in zip(hits, best):
                hit["score"] = score
            return hits

    def chunks_between(self, date_from: str, date_to: str, start: int = 0,
                       limit: int = 10) -> tuple[list[dict], int]:
        """Chunks in time order for a date range, paged. Returns (page, total)."""
        with self._lock:
            self.index()
            where = "FROM spans WHERE day >= ? AND day <= ?"
            total = self.db.execute(f"SELECT count(*) {where}", (date_from, date_to)).fetchone()[0]
            rows = self.db.execute(f"SELECT day,idx,pos,size,part {where} ORDER BY day,idx LIMIT ? OFFSET ?",
                                   (date_from, date_to, int(limit), int(start))).fetchall()
            return self._hits(rows), total

    def chunk(self, source: str, idx: int) -> dict | None:
        with self._lock:
            self.index()
            rows = self.db.execute("SELECT day,idx,pos,size,part FROM spans WHERE day=? AND idx=?",
                                   (Path(source).stem, idx)).fetchall()
            return self._hits(rows)[0] if rows else None

    def dates(self):
        with self._lock:
            out = []
            for day, path in logfiles.daily_files(self.logs_dir).items():
                with logfiles.open_log(path) as fh:
                    count = sum(bool(_HEADER.match(line)) for line in fh)
                out.append((day, path.stat().st_size, count))
            return out


# --- rendering for the tools ------------------------------------------------------

def ref(hit: dict) -> str:
    return f"{hit['date']}#{hit['idx']}"


def render_hits(hits: list[dict], trim: int = 1500) -> str:
    lines = []
    for i, h in enumerate(hits, 1):
        text = h["text"]
        if len(text) > trim:
            text = text[:trim // 2] + f"\n... [{len(text) - trim} chars trimmed; log_read {ref(h)}] ...\n" + text[-trim // 2:]
        head = f"[{i}] ref={ref(h)} at {h['stamp']}"
        lines.append(f"{head}\n{text}")
    return "\n\n".join(lines)
