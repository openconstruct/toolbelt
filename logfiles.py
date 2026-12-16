"""Daily transcript files. Offsets always count uncompressed UTF-8 bytes."""

import codecs
import datetime as dt
import fcntl
import gzip
import hashlib
import io
import os
from pathlib import Path
import re
import tempfile
import zlib

DAY = re.compile(r"(\d{4}-\d{2}-\d{2})\.log(?:\.gz)?")
BLOCK = 256 * 1024
KEEP_DAYS = 7


def daily_files(directory):
    """Prefer the original if a crash left both representations."""
    days = {}
    if directory.is_symlink():
        raise OSError(f"Refusing linked log directory: {directory}")
    if directory.exists():
        for path in directory.iterdir():
            match = DAY.fullmatch(path.name)
            if match and not path.is_symlink() and path.is_file():
                day = match[1]
                if day not in days or path.suffix == ".log":
                    days[day] = path
    return dict(sorted(days.items()))


def open_log(path, mode="rb"):
    opener = gzip.open if path.suffix == ".gz" else open
    kwargs = {} if mode == "rb" else dict(encoding="utf-8", errors="replace")
    return opener(path, mode, **kwargs)


def _hash(stream, dest=None):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(BLOCK), b""):
        digest.update(chunk)
        if dest is not None:
            dest.write(chunk)
    return digest.digest()


def _stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _archive(path):
    target = path.with_suffix(".log.gz")
    if target.is_symlink():
        raise OSError(f"Refusing linked archive: {target}")
    with path.open("rb") as source:
        fcntl.flock(source, fcntl.LOCK_EX)
        before = _stamp(os.fstat(source.fileno()))
        if _stamp(path.lstat()) != before:
            raise OSError(f"Log changed: {path}")
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if target.exists():
                # Interrupted after publish. Verify both before finishing.
                with gzip.open(target, "rb") as archived:
                    verified = os.fstat(archived.fileno())
                    if _hash(source) != _hash(archived):
                        raise OSError(f"Conflicting copies of {path.name}. Both retained.")
            else:
                with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".compress-", delete=False) as temp:
                    tmp = Path(temp.name)
                    try:
                        with gzip.GzipFile(fileobj=temp, filename="", mode="wb", compresslevel=3, mtime=0) as gz:
                            digest = _hash(source, gz)
                        temp.flush()
                        os.fsync(temp.fileno())
                        with gzip.open(tmp, "rb") as check:
                            if _hash(check) != digest:
                                raise OSError(f"Archive verification failed: {path.name}")
                        if _stamp(path.lstat()) != before:
                            raise OSError(f"Log changed while compressing: {path.name}")
                        # Atomic no-clobber publication on the same filesystem.
                        os.link(tmp, target)
                        verified = os.fstat(temp.fileno())
                    finally:
                        tmp.unlink(missing_ok=True)
            os.fsync(directory)
            published = target.lstat()
            if (not os.path.samestat(verified, published) or verified.st_size != published.st_size
                    or verified.st_mtime_ns != published.st_mtime_ns):
                raise OSError(f"Archive changed. Original retained: {path.name}")
            if _stamp(path.lstat()) != before:
                raise OSError(f"Original changed. Both copies retained: {path.name}")
            path.unlink()
            os.fsync(directory)
        finally:
            os.close(directory)


def archive_logs(directory, today=None):
    cutoff = (today or dt.date.today()) - dt.timedelta(days=KEEP_DAYS)
    count = 0
    failures = []
    for day, path in daily_files(directory).items():
        if path.suffix != ".log":
            continue
        try:
            if dt.date.fromisoformat(day) <= cutoff:
                _archive(path)
                count += 1
        except (OSError, EOFError, ValueError, zlib.error) as exc:
            failures.append(f"{day}: {exc}")
    if failures:
        raise OSError("Compression incomplete. " + failures[0])
    return count


def append(directory, who, text, when=None, *, tool_id=None):
    when = when or dt.datetime.now()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{when:%Y-%m-%d}.log"
    label = re.sub(r"\s+", " ", str(who or "entry")).strip()[:160]
    header = f"### [{when:%Y-%m-%d %H:%M}] {label}\n"
    if tool_id is not None:
        header += "id: " + re.sub(r"\s+", " ", str(tool_id)) + "\n"
    else:
        text = text.rstrip()
    # Escape header lookalikes reversibly, including pre-existing escapes.
    body = re.sub(r"(?m)^#(?=\u200b*## \[)", "#\u200b", text).encode()
    prefix = header.encode()
    if path.with_suffix(".log.gz").exists():
        raise OSError(f"Cannot append to archived day: {path.name}")
    with path.open("ab") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        if not os.path.samestat(path.stat(), os.fstat(fh.fileno())) or path.with_suffix(".log.gz").exists():
            raise OSError(f"Log changed before append: {path}")
        offset = os.fstat(fh.fileno()).st_size + len(prefix)
        fh.write(prefix + body + b"\n\n")
        fh.flush()
        os.fsync(fh.fileno())
    return path, f"{path.stem}@{offset}+{len(body)}"


def _result_page(fh, remaining, start, cap):
    """Skip characters incrementally even if the supplied byte range is huge."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    parts = []
    needed = cap + 1
    line_start = True
    while remaining and needed:
        block = fh.readline(min(remaining, BLOCK))
        if not block:
            raise ValueError("Tool result reference extends beyond the log")
        remaining -= len(block)
        text = decoder.decode(block, final=not remaining)
        if line_start:
            text = re.sub(r"^#\u200b(?=\u200b*## \[)", "#", text)
        line_start = block.endswith(b"\n")
        if start >= len(text):
            start -= len(text)
            continue
        piece = text[start:start + needed]
        parts.append(piece)
        needed -= len(piece)
        start = 0
    return "".join(parts)


def read_page(directory, ref, start, cap):
    match = re.fullmatch(r"(\d{4}-\d{2}-\d{2})(?:@(\d{1,18})\+(\d{1,18}))?", ref)
    if not match:
        raise ValueError("Use a date, a search hit (#N) or a tool result reference (@offset+length).")
    day, offset, size = match.groups()
    path = directory / f"{day}.log"
    if not path.exists():
        path = path.with_suffix(".log.gz")
    if path.is_symlink() or not path.is_file():
        return f"No log for {day}. log_dates lists the days that have one."
    with open_log(path) as fh:
        if offset:
            fh.seek(int(offset))
            page = _result_page(fh, int(size), start, cap)
        else:
            with io.TextIOWrapper(fh, encoding="utf-8", errors="replace") as stream:
                remaining = start
                while remaining:
                    chunk = stream.read(min(remaining, BLOCK))
                    if not chunk:
                        return f"start={start} is past the end of {day}."
                    remaining -= len(chunk)
                page = stream.read(cap + 1)
    if len(page) <= cap:
        return page
    cut = page.rfind("\n### [", cap // 2, cap) if not offset else -1
    end = cut + 1 if cut >= 0 else cap
    return page[:end] + f"\n[call log_read with ref={ref} and start={start + end} to continue]"
