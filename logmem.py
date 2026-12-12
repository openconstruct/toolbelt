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
import os
import re
import sqlite3
import threading
from pathlib import Path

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
    """Append one entry to today's log. One write call per entry."""
    when = when or dt.datetime.now()
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / f"{when:%Y-%m-%d}.log"
    body = (text or "").rstrip()
    # A line that looks like an entry header would split the entry on reindex.
    body = re.sub(r"(?m)^### \[", "#​## [", body)
    label = re.sub(r"\s+", " ", str(who or "entry")).strip()[:160]
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"### [{when:%Y-%m-%d %H:%M}] {label}\n{body}\n\n")
        fh.flush()
        os.fsync(fh.fileno())
    return path


# --- the index ------------------------------------------------------------------

_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
    text, date UNINDEXED, stamp UNINDEXED, source UNINDEXED, idx UNINDEXED,
    tokenize='unicode61');
CREATE TABLE IF NOT EXISTS files (
    source TEXT PRIMARY KEY, offset INTEGER NOT NULL, next_idx INTEGER NOT NULL,
    tail_hash TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def point_id(source: str, idx: int) -> int:
    return int(hashlib.md5(f"{source}#{idx}".encode()).hexdigest()[:15], 16)


class LogStore:
    def __init__(self, logs_dir: Path, db_path: Path):
        self.logs_dir = Path(logs_dir)
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        try:
            self.db.executescript(_SCHEMA)
            cols = {r[1] for r in self.db.execute("PRAGMA table_info(files)")}
            if "tail_hash" not in cols:
                self.db.execute("ALTER TABLE files ADD COLUMN tail_hash TEXT NOT NULL DEFAULT ''")
                self.db.commit()
        except sqlite3.OperationalError as exc:
            self.db.close()
            raise RuntimeError(f"log search needs SQLite with FTS5: {exc}") from exc
        self._check_stamp()

    def close(self) -> None:
        with self._lock:
            try:
                self.db.close()
            except Exception:
                pass

    def _check_stamp(self) -> None:
        """The index is only valid for the chunking that built it; on any change
        (or an index from the embedding era), drop it and let index() rebuild."""
        stamp = f"fts|chunk={CHUNK_CHARS}"
        row = self.db.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
        if row and row[0] == stamp:
            return
        with self.db:
            self.db.execute("DROP TABLE IF EXISTS vecs")
            self.db.execute("DELETE FROM chunks")
            self.db.execute("DELETE FROM files")
            self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('embedder', ?)",
                            (stamp,))
        self.db.execute("VACUUM")

    # indexing
    def log_files(self) -> list[Path]:
        if not self.logs_dir.exists():
            return []
        return sorted(p for p in self.logs_dir.glob("*.log") if DATE_RE.fullmatch(p.stem))

    @staticmethod
    def _tail_hash(path: Path, offset: int) -> str:
        if offset <= 0:
            return ""
        start = max(0, offset - 4096)
        with path.open("rb") as fh:
            fh.seek(start)
            return hashlib.sha256(fh.read(offset - start)).hexdigest()

    def index(self) -> int:
        """Embed whatever was appended since the last pass. Returns new chunk count."""
        with self._lock:
            added = 0
            cursors = {r[0]: (r[1], r[2], r[3] or "") for r in
                       self.db.execute("SELECT source, offset, next_idx, tail_hash FROM files")}
            present = {p.name for p in self.log_files()}
            for gone in set(cursors) - present:
                self._drop(gone)
            for path in self.log_files():
                offset, next_idx, tail_hash = cursors.get(path.name, (0, 0, ""))
                size = path.stat().st_size
                rewritten = size < offset or (
                    offset > 0 and tail_hash and self._tail_hash(path, offset) != tail_hash)
                if rewritten:                    # file was rewritten: start over
                    self._drop(path.name)
                    offset, next_idx, tail_hash = 0, 0, ""
                if size == offset:
                    if offset and not tail_hash:
                        with self.db:
                            self.db.execute("UPDATE files SET tail_hash=? WHERE source=?",
                                            (self._tail_hash(path, offset), path.name))
                    continue
                with path.open("rb") as fh:
                    fh.seek(offset)
                    raw = fh.read(size - offset)
                # Index only whole entries. Each entry is one write ending "\n\n";
                # if a write is still in flight, stop before its header.
                if not raw.endswith(b"\n\n"):
                    cut = raw.rfind(b"\n### [")
                    if cut < 0:
                        continue
                    raw = raw[:cut + 1]
                chunks = split_chunks(raw.decode("utf-8", "replace"))
                new_offset = offset + len(raw)
                self._write(path.name, path.stem, new_offset, next_idx, chunks,
                            self._tail_hash(path, new_offset))
                added += len(chunks)
            return added

    def _drop(self, source: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM chunks WHERE source=?", (source,))
            self.db.execute("DELETE FROM files WHERE source=?", (source,))

    def _write(self, source: str, day: str, offset: int, next_idx: int, chunks: list[str],
               tail_hash: str = "") -> None:
        rows = []
        for i, text in enumerate(chunks):
            idx = next_idx + i
            m = STAMP_RE.search(text)
            rows.append((point_id(source, idx), text, day, m.group(1) if m else day, source, idx))
        with self.db:
            self.db.executemany(
                "INSERT INTO chunks(rowid, text, date, stamp, source, idx) VALUES (?,?,?,?,?,?)", rows)
            self.db.execute(
                "INSERT INTO files(source, offset, next_idx, tail_hash) VALUES (?,?,?,?) "
                "ON CONFLICT(source) DO UPDATE SET offset=excluded.offset, "
                "next_idx=excluded.next_idx, tail_hash=excluded.tail_hash",
                (source, offset, next_idx + len(chunks), tail_hash))

    # search
    def _row(self, pid: int) -> dict | None:
        r = self.db.execute("SELECT text, date, stamp, source, idx FROM chunks WHERE rowid=?",
                            (pid,)).fetchone()
        if r is None:
            return None
        return {"point_id": pid, "text": r[0], "date": r[1], "stamp": r[2],
                "source": r[3], "idx": int(r[4])}

    def _keyword(self, query, limit, date_from, date_to) -> list[dict]:
        match = fts_query(query)
        if not match:
            return []
        sql = "SELECT rowid FROM chunks WHERE chunks MATCH ?"
        params: list = [match]
        if date_from:
            sql += " AND date >= ?"
            params.append(date_from)
        if date_to:
            sql += " AND date <= ?"
            params.append(date_to)
        sql += " ORDER BY bm25(chunks) LIMIT ?"
        params.append(int(limit))
        return [h for h in (self._row(r[0]) for r in self.db.execute(sql, params)) if h]

    def search(self, query: str, limit: int = 5, date_from: str | None = None,
               date_to: str | None = None) -> list[dict]:
        """BM25 search, best first. Each hit gains 'score'."""
        query = (query or "").strip()
        if not query:
            raise ValueError("query is empty")
        with self._lock:
            self.index()
            pool = max(int(limit) * 3, 12)
            hits = self._keyword(query, pool, date_from, date_to)
            for rank, hit in enumerate(hits):
                hit["score"] = 1.0 / (RRF_K + rank) + recency_bonus(hit["date"])
            return sorted(hits, key=lambda h: h["score"], reverse=True)[:int(limit)]

    def chunks_between(self, date_from: str, date_to: str, start: int = 0,
                       limit: int = 10) -> tuple[list[dict], int]:
        """Chunks in time order for a date range, paged. Returns (page, total)."""
        with self._lock:
            self.index()
            where = "FROM chunks WHERE date >= ? AND date <= ?"
            total = self.db.execute(f"SELECT count(*) {where}", (date_from, date_to)).fetchone()[0]
            pids = self.db.execute(f"SELECT rowid {where} ORDER BY date, idx LIMIT ? OFFSET ?",
                                   (date_from, date_to, int(limit), int(start))).fetchall()
            return [h for h in (self._row(p[0]) for p in pids) if h], total

    def chunk(self, source: str, idx: int) -> dict | None:
        with self._lock:
            self.index()
            return self._row(point_id(source, int(idx)))

    def dates(self) -> list[tuple[str, int, int]]:
        """[(date, bytes, entries)] oldest first."""
        out = []
        for p in self.log_files():
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            out.append((p.stem, p.stat().st_size, len(STAMP_RE.findall(text))))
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
