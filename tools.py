"""The agent's tools, called in-process. One schema table, one implementation table.

Workspace: Read, Write, Edit, Glob, Grep, Bash (bash -c inside bubblewrap; only
the project workspace is writable). Web: WebSearch, WebFetch. Logs: log_search,
date_search, log_dates, log_read over the current project's LogStore.

Reads and Bash are confined to the project directory (plus a custom
workspace outside it, when configured). Relative paths resolve against the
workspace.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import glob as _globmod
import hashlib
import ipaddress
import json
import math
import os
import re
import secrets
import selectors
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import config
import context as prompt_context
import diffstore
import logmem
import logfiles
import sandbox

READ_DEFAULT_LIMIT = 2000
READ_LINE_CHARS = 2000
READ_MAX_CHARS = 40_000
MAX_TEXT_FILE_BYTES = 200_000_000
MAX_PDF_BYTES = 25_000_000
MAX_WRITE_BYTES = diffstore.MAX_WRITE_BYTES
SHELL_TIMEOUT_S = 120.0
SHELL_MAX_TIMEOUT_S = 600.0
SHELL_MAX_OUTPUT = 80_000
WEB_FETCH_MAX_BYTES = 10_000_000
PAGE_FOOTER_RESERVE = 300


class ToolDenied(PermissionError):
    """A guard refused. Distinct from a tool that ran and failed."""


@dataclass
class ToolContext:
    """What a tool call may touch. Built by the app per project, never from model args."""
    workspace: Path
    write_roots: list
    store: "logmem.LogStore | None" = None
    page_chars: int = READ_MAX_CHARS
    read_files: dict = field(default_factory=dict)   # path -> sha256 at last read/write
    project_root: Path | None = None
    tree_changed: bool = False
    backup_changed: bool = False


# --- paths ----------------------------------------------------------------------

_SENSITIVE_HOME = (".ssh", ".gnupg", ".aws", ".kube", ".config/gcloud",
                   ".docker/config.json", ".netrc", ".pypirc", ".git-credentials")


def _is_env_file(p: Path) -> bool:
    name = p.name.lower()
    return name == ".env" or (name.startswith(".env.") and
                              name not in (".env.example", ".env.sample", ".env.template"))


def _current_project_root(ctx: ToolContext) -> Path | None:
    if ctx.project_root:
        return ctx.project_root.resolve()
    workspace = ctx.workspace.resolve()
    projects_dir = config.PROJECTS_DIR.resolve()
    if workspace.parent.parent == projects_dir:
        return workspace.parent
    return None


def _protected_roots(ctx: ToolContext) -> list[Path]:
    home = Path.home().resolve()
    roots = [config.CONFIG_PATH.resolve()] + [(home / rel).resolve() for rel in _SENSITIVE_HOME]
    projects_dir = config.PROJECTS_DIR.resolve()
    current = _current_project_root(ctx)
    if projects_dir.is_dir():
        roots += [d.resolve() for d in projects_dir.iterdir()
                  if d.is_dir() and d.resolve() != current]
    elif current is None:
        roots.append(projects_dir)
    return roots


def _is_protected(ctx: ToolContext, p: Path) -> bool:
    p = p.resolve()
    if p == config.CONFIG_PATH.resolve() or _is_env_file(p):
        return True
    # A workspace the user deliberately placed under a sensitive-looking tree
    # stays usable; config and .env above are still refused.
    if sandbox.is_within(p, [Path(r).resolve() for r in ctx.write_roots]):
        return False
    return sandbox.is_within(p, _protected_roots(ctx))


def _allowed_roots(ctx: ToolContext) -> list[Path]:
    roots = []
    current = _current_project_root(ctx)
    if current:
        roots.append(current)
    roots += [Path(r).resolve() for r in ctx.write_roots]
    if not roots:
        roots.append(ctx.workspace.resolve())
    return list(dict.fromkeys(roots))


def _resolve(ctx: ToolContext, path: str, *, for_write: bool = False) -> Path:
    if not path:
        raise ValueError("path is required")
    p = Path(str(path)).expanduser()
    raw_path = p if p.is_absolute() else ctx.workspace / p
    p = raw_path.resolve()
    if for_write and raw_path.absolute().is_relative_to(ctx.workspace.resolve() / diffstore.DIFF_DIR):
        diffstore._require_inside(ctx.workspace, raw_path)
    if not sandbox.is_within(p, _allowed_roots(ctx)):
        raise ToolDenied(f"{p} is outside the project directory and is off limits.")
    if not for_write and _is_protected(ctx, p):
        raise ToolDenied(f"{p} is protected credential/project data and is off limits.")
    if for_write and p == config.CONFIG_PATH.resolve():
        raise ToolDenied(f"{p} is protected credential data and is off limits.")
    return p


def _filter_protected_lines(ctx: ToolContext, lines: list[str]) -> list[str]:
    """Drop Grep result lines whose file is protected. A line is either a bare
    path or "path\0rest" (--null), which comes back as "path:rest" for a match
    and "path-rest" for a context line."""
    protected = _protected_roots(ctx)
    allowed = _allowed_roots(ctx)
    backup = ctx.workspace.resolve() / diffstore.DIFF_DIR
    out = []
    # Both engines group matches by file. Reuse the last check only within
    # this result set, without retaining a list of every path searched.
    last_path, visible = None, False
    for line in lines:
        path, nul, rest = line.partition("\0")
        if path != last_path:
            last_path, visible = path, False
            if not os.path.isabs(path):
                continue  # context group separator
            try:
                candidate = Path(path).resolve()
            except (OSError, RuntimeError):
                continue
            visible = (not _is_env_file(candidate) and not candidate.is_relative_to(backup)
                       and sandbox.is_within(candidate, allowed)
                       and not sandbox.is_within(candidate, protected))
        if not visible:
            continue
        if nul:
            numbered = re.match(r"\d+([:-])", rest)
            line = path + (numbered.group(1) if numbered else ":") + rest
        out.append(line)
    return out


def _scan_roots(ctx, snapshot=None):
    """One traversal for environment masks and optional pre-command copies."""
    roots = _allowed_roots(ctx)
    workspace = ctx.workspace.resolve()
    found = []

    def scan_error(exc):
        if snapshot and snapshot.staging:
            snapshot.error = str(exc)
            snapshot.close()

    for root in roots:
        if any(root != other and root.is_relative_to(other) for other in roots):
            continue
        for base, _, files in os.walk(root, onerror=scan_error):
            folder = Path(base)
            # Even directories excluded from backup must be scanned for .env.
            if snapshot and snapshot.staging and folder.is_relative_to(workspace):
                rel = folder.relative_to(workspace)
                if _SNAPSHOT_SKIP_DIRS.isdisjoint(rel.parts):
                    for name in files:
                        try:
                            snapshot.add(folder / name, rel / name)
                        except OSError as exc:
                            snapshot.error = str(exc)
                            snapshot.close()
                            break
            for name in files:
                if name.lower().startswith(".env") and _is_env_file(folder / name):
                    found.append((folder / name).resolve())
    return found


def _mask_paths(ctx: ToolContext, env=None) -> list[Path]:
    paths = _protected_roots(ctx) + (_scan_roots(ctx) if env is None else env)
    roots = [Path(r).resolve() for r in ctx.write_roots]
    config_path = config.CONFIG_PATH.resolve()
    return list(dict.fromkeys(p for p in paths if p == config_path or
                              not any(r.is_relative_to(p) for r in roots)))


def _enforce_write(ctx: ToolContext, p: Path) -> None:
    if not sandbox.is_within(p, ctx.write_roots):
        raise ToolDenied(sandbox.refusal(p, ctx.write_roots))


def _mark_read(ctx: ToolContext, p: Path, digest: str) -> None:
    ctx.read_files[str(p)] = digest


def _check_fresh(ctx: ToolContext, p: Path, data: bytes) -> None:
    """`data` is what is on disk now."""
    seen = ctx.read_files.get(str(p))
    if seen is None:
        raise ToolDenied(f"refused: read {p} before modifying it.")
    if _digest(data) != seen:
        raise ToolDenied(f"refused: {p} changed on disk since you last read it. "
                         f"Read it again before modifying it.")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(p: Path, data: bytes) -> None:
    diffstore.atomic_write(p, data)


def _have(exe: str) -> bool:
    return shutil.which(exe) is not None


# --- filesystem -------------------------------------------------------------------

def _pdf_text(p: Path) -> str:
    if p.stat().st_size > MAX_PDF_BYTES:
        raise ValueError(f"PDF too large (cap {MAX_PDF_BYTES} bytes): {p}")
    if _have("pdftotext"):
        r = subprocess.run(["pdftotext", str(p), "-"], capture_output=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.decode("utf-8", "replace").replace("\f", "\n\n--- page break ---\n\n")
    raise ValueError("no PDF text extractor: install poppler-utils (pdftotext)")


def _window(ctx: ToolContext, picked: list[str], start: int, total: int, header: str = "") -> str:
    if total == 0:
        return header + "(empty file)"
    if start > total:
        return header + f"(file has only {total} lines)"
    rows, chars = [], 0
    budget = max(1000, ctx.page_chars - PAGE_FOOTER_RESERVE)
    for i, line in enumerate(picked, start):
        if len(line) > READ_LINE_CHARS:
            line = line[:READ_LINE_CHARS] + " ...[line truncated]"
        row = f"{i:6d}\t{line}"
        if rows and chars + len(row) > budget:
            break
        rows.append(row)
        chars += len(row) + 1
    end = start + len(rows) - 1
    body = header + "\n".join(rows)
    if end < total:
        body += f"\n[showing lines {start}-{end} of {total}; call Read with offset={end + 1} to continue]"
    return body


def fs_read(ctx, path: str, offset: int = 1, limit: int | None = None) -> str:
    p = _resolve(ctx, path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    if not p.is_file():
        raise ValueError(f"not a file: {p}")
    start = max(1, int(offset or 1))
    lim = READ_DEFAULT_LIMIT if limit is None else max(1, int(limit))
    if p.suffix.lower() == ".pdf":
        lines = _pdf_text(p).split("\n")
        _mark_read(ctx, p, _file_hash(p))
        return _window(ctx, lines[start - 1:start - 1 + lim], start, len(lines),
                       "[PDF text; figures not included]\n")
    if p.stat().st_size > MAX_TEXT_FILE_BYTES:
        raise ValueError(f"file too large (cap {MAX_TEXT_FILE_BYTES} bytes): {p}")
    picked, total = [], 0
    digest = hashlib.sha256()
    with p.open("rb") as f:
        if b"\0" in f.read(8192):
            raise ValueError(f"{p} looks binary; use Bash (file, xxd, strings) instead.")
        f.seek(0)
        for raw in f:
            digest.update(raw)
            total += 1
            if total >= start and len(picked) < lim:
                picked.append(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
    _mark_read(ctx, p, digest.hexdigest())
    return _window(ctx, picked, start, total)


def fs_write(ctx, path: str, content: str) -> str:
    p = _resolve(ctx, path, for_write=True)
    _enforce_write(ctx, p)
    b = str(content).encode("utf-8")
    diffstore.check_size(len(b))
    existed = p.exists()
    if existed:
        _check_fresh(ctx, p, diffstore.read_bounded(p))
    diffstore.save_with_backup(ctx.workspace, p, b, expected=ctx.read_files.get(str(p)) if existed else None)
    if existed:
        ctx.backup_changed = True
    else:
        ctx.tree_changed = True
    _mark_read(ctx, p, _digest(b))
    return f"{'Overwrote' if existed else 'Created'} {p} ({len(b):,} bytes)"


def fs_append(ctx, path: str, content: str) -> str:
    p = _resolve(ctx, path, for_write=True)
    _enforce_write(ctx, p)
    if not p.is_file():
        raise FileNotFoundError(f"{p} does not exist; create it with Write")
    b = str(content).encode("utf-8")
    diffstore.check_size(diffstore.regular_size(p) + len(b))
    old = diffstore.read_bounded(p, MAX_WRITE_BYTES - len(b))
    _check_fresh(ctx, p, old)
    data = old + b
    diffstore.save_with_backup(ctx.workspace, p, data, expected=ctx.read_files[str(p)])
    ctx.backup_changed = True
    _mark_read(ctx, p, _digest(data))
    lines = data.count(b"\n") + (not data.endswith(b"\n"))
    return f"Appended {len(b):,} bytes to {p} (now {lines:,} lines)"


def fs_edit(ctx, path: str, old: str, new: str, replace_all: bool = False) -> str:
    p = _resolve(ctx, path, for_write=True)
    _enforce_write(ctx, p)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    data = diffstore.read_bounded(p)
    _check_fresh(ctx, p, data)
    if not old:
        raise ValueError("old must not be empty")
    if old == new:
        raise ValueError("old and new are identical; nothing to change")
    text = data.decode("utf-8")
    n = text.count(old)
    if n == 0:
        hint = (" (the text exists but surrounding whitespace differs)"
                if old.strip() and old.strip() in text else "")
        raise ValueError("old string not found (whitespace must match exactly)" + hint)
    if n > 1 and not replace_all:
        raise ValueError(f"old string appears {n} times; pass replace_all or add context")
    delta = len(new.encode()) - len(old.encode())
    diffstore.check_size(len(data) + n * delta)
    out = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    encoded = out.encode("utf-8")
    diffstore.save_with_backup(ctx.workspace, p, encoded, expected=ctx.read_files[str(p)])
    ctx.backup_changed = True
    _mark_read(ctx, p, _digest(encoded))
    return f"Edited {p} ({n if replace_all else 1} replacement{'s' if replace_all and n > 1 else ''})"


def _expand_braces(pat: str) -> list[str]:
    m = re.search(r"\{([^{}]*)\}", pat)
    if not m:
        return [pat]
    out: list[str] = []
    for alt in m.group(1).split(","):
        for x in _expand_braces(pat[:m.start()] + alt + pat[m.end():]):
            if x not in out:
                out.append(x)
    return out


def fs_glob(ctx, pattern: str, path: str | None = None, max_results: int = 200) -> str:
    root = _resolve(ctx, path) if path else ctx.workspace
    pat = pattern if os.path.isabs(pattern) else pattern.lstrip("/")
    if not os.path.isabs(pat):
        parts = pat.split("/")
        pre = []
        while len(parts) > 1 and not any(c in parts[0] for c in "*?[]{"):
            pre.append(parts.pop(0))
        if pre:
            root, pat = root.joinpath(*pre).resolve(), "/".join(parts)
            if _is_protected(ctx, root):
                raise ToolDenied(f"{root} is protected credential/project data and is off limits.")
            if not root.is_dir():
                return "(no matches)"
    matches: list[Path] = []
    if _have("rg") and hasattr(_globmod, "translate") and not os.path.isabs(pat):
        rxs = [re.compile(_globmod.translate(x, recursive=True, include_hidden=True))
               for x in _expand_braces(pat)]
        res = run_process(["rg", "--files", "--hidden", "-g", "!.git", "-g", "!.diff",
                           "--no-messages", str(root)],
                          timeout_s=30, max_output=40_000_000)
        for line in res["stdout"].splitlines():
            if any(rx.match(os.path.relpath(line, root)) for rx in rxs):
                matches.append(Path(line))
    else:
        for x in _expand_braces(pat):
            for m in (Path(p) for p in _globmod.glob(x, root_dir=None if os.path.isabs(x) else root,
                                                      recursive=True)):
                m = m if m.is_absolute() else root / m
                if m.is_file():
                    matches.append(m)
                if len(matches) >= max_results * 4:
                    break

    def mtime(x):
        try:
            return x.stat().st_mtime
        except OSError:
            return 0
    matches = [m for m in matches if sandbox.is_within(m.resolve(), _allowed_roots(ctx))
               and not _is_protected(ctx, m.resolve())
               and not diffstore.is_diff_path(ctx.workspace, m)]
    matches.sort(key=mtime, reverse=True)
    hits = [str(m) for m in matches[:max_results]]
    if len(matches) > max_results:
        hits.append(f"... {len(matches) - max_results} more not shown; narrow the pattern")
    return "\n".join(hits) or "(no matches)"


def _grep_target(ctx, path, glob):
    target = _resolve(ctx, path or ".")
    if not target.exists() and path and _globmod.has_magic(path):
        if glob:
            raise ValueError("Use a directory in path and one wildcard filter in glob.")
        # Some models put the filter in path. Resolve the fixed prefix separately.
        parts = Path(path).parts
        at = next(i for i, part in enumerate(parts) if _globmod.has_magic(part))
        target = _resolve(ctx, str(Path(*parts[:at])))
        glob = "/".join(parts[at:])
    if not target.is_dir() and not target.is_file():
        raise ValueError(f"Search path is not a file or directory: {target}. Check it with Glob.")
    return str(target), glob


def fs_grep(ctx, pattern: str, path: str | None = None, glob: str | None = None, *,
            output_mode: str = "content", ignore_case: bool = False,
            line_numbers: bool = True, after=None, before=None, context=None,
            multiline: bool = False, type: str | None = None, literal: bool = False,
            no_ignore: bool = False, head_limit: int = 250, offset: int = 0) -> str:
    target, glob = _grep_target(ctx, path, glob)
    if output_mode not in ("content", "files_with_matches", "count"):
        raise ValueError("output_mode must be content, files_with_matches or count")
    rg = _have("rg")
    if rg:
        argv = ["rg", "--no-config", "--no-heading", "--color", "never", "--hidden",
                "--with-filename", "--engine", "auto", "--sort", "path"]
        if no_ignore:
            argv.append("--no-ignore")
        if multiline or "\n" in pattern:
            argv += ["-U", "--multiline-dotall"]
        if type:
            argv += ["--type", type]
        if glob:
            argv += ["--glob", glob]
        argv += ["-g", "!.git", "-g", "!.diff"]
    else:
        if multiline or "\n" in pattern or type or (glob and "/" in glob):
            raise ValueError("Multiline, type and directory globs require ripgrep. "
                             "Use a directory path and a filename glob with GNU grep.")
        argv = ["grep", "-r", "-H", "-I", "--exclude-dir=.git", "--exclude-dir=.diff"]
        if glob:
            argv.append(f"--include={glob}")
        if not literal:
            argv.append("-E")
    if literal:
        argv.append("-F")
    if ignore_case:
        argv.append("-i")
    if output_mode == "files_with_matches":
        argv.append("-l")
    elif output_mode == "count":
        argv.append("-c")
    else:
        if line_numbers:
            argv.append("-n")
        for flag, val in (("-C", context), ("-A", after), ("-B", before)):
            if val is not None:
                argv += [flag, str(int(val))]
    argv += ["--null" if rg else "-Z", "-e", pattern, "--", target]
    res = run_process(argv, timeout_s=30, max_output=4_000_000)
    if res["timed_out"]:
        raise RuntimeError("Search timed out after 30s. Narrow path or glob.")
    if res["exit_code"] not in (0, 1):
        message = res["stderr"].strip()[:1200] or "search did not complete"
        if not literal and ("regex" in message.lower() or "unmatched" in message.lower()):
            message += " For exact source text use literal=true."
        raise RuntimeError(message)
    # Do not treat vertical tabs or other Unicode line separators as record boundaries.
    sep = "\0" if output_mode == "files_with_matches" else "\n"
    records = res["stdout"].split(sep)
    if res["truncated"]:
        records.pop()  # last record may be partial
    lines = _filter_protected_lines(ctx, [line for line in records if line])
    if output_mode == "count":
        lines = [ln for ln in lines if not ln.endswith(":0")]
    if not rg and output_mode != "content":
        lines.sort()
    total = len(lines)
    page = lines[offset:offset + head_limit]
    if page:
        text = "\n".join(page)
        if offset + len(page) < total:
            text += f"\n[more results; continue with offset={offset + len(page)}]"
    elif res["truncated"]:
        text = "[No complete matches on this page.]"
    elif offset and total:
        text = f"[offset {offset} is past the {total} available lines. Start at offset=0.]"
    else:
        text = "(no matches)"
        if rg and not no_ignore and Path(target).is_dir():
            text += " [Ignore rules apply. Use no_ignore=true to include ignored files.]"
    if res["truncated"]:
        text += "\n[Incomplete search: output exceeded 4 MB. Narrow path, glob or pattern.]"
    return text


# --- processes --------------------------------------------------------------------

_SECRET_MARKERS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "OPENAI")


def _is_secret_name(name: str) -> bool:
    return any(s in name.upper() for s in _SECRET_MARKERS)


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not _is_secret_name(k)}


_withheld_logged = False


def _log_withheld_env() -> None:
    """Once per process, name (never the values) what Bash does not get."""
    global _withheld_logged
    names = sorted(k for k in os.environ if _is_secret_name(k))
    if names and not _withheld_logged:
        _withheld_logged = True
        config.log(f"Bash environment: withheld {', '.join(names)}")


def run_process(argv: list, *, timeout_s: float = SHELL_TIMEOUT_S, max_output: int = SHELL_MAX_OUTPUT,
                cwd: str | None = None, cancel: threading.Event | None = None) -> dict:
    """Run a program directly (no shell), capping each stream at max_output bytes.
    Output past the cap is drained and dropped so the process can finish."""
    argv = [str(a) for a in argv]
    start = time.monotonic()
    try:
        proc = subprocess.Popen(argv, cwd=cwd, env=_clean_env(), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True)
    except FileNotFoundError:
        raise ValueError(f"command not found: {argv[0]}")
    sel = selectors.DefaultSelector()
    bufs = {"stdout": bytearray(), "stderr": bytearray()}
    truncated = timed_out = cancelled = False
    try:
        for stream, label in ((proc.stdout, "stdout"), (proc.stderr, "stderr")):
            os.set_blocking(stream.fileno(), False)
            sel.register(stream, selectors.EVENT_READ, label)
        while sel.get_map():
            if time.monotonic() - start >= timeout_s:
                timed_out = True
                break
            if cancel is not None and cancel.is_set():
                cancelled = True
                break
            for key, _ in sel.select(timeout=0.05):
                try:
                    chunk = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    chunk = b""
                if not chunk:
                    sel.unregister(key.fileobj)
                    key.fileobj.close()
                    continue
                buf = bufs[key.data]
                room = max_output - len(buf)
                buf.extend(chunk[:room])
                if len(chunk) > room:
                    truncated = True
        if not timed_out and not cancelled:
            while proc.poll() is None:
                if time.monotonic() - start >= timeout_s:
                    timed_out = True
                    break
                if cancel is not None and cancel.is_set():
                    cancelled = True
                    break
                time.sleep(0.05)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        sel.close()
        for stream in (proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                stream.close()
        rc = proc.wait()
    return {"exit_code": rc, "stdout": bufs["stdout"].decode("utf-8", "replace"),
            "stderr": bufs["stderr"].decode("utf-8", "replace"), "truncated": truncated,
            "timed_out": timed_out, "cancelled": cancelled,
            "seconds": round(time.monotonic() - start, 2)}


_SNAPSHOT_SKIP_DIRS = {diffstore.DIFF_DIR, ".git", "__pycache__", ".venv", "node_modules"}
_SNAPSHOT_MAX_FILE = 10_000_000
_SNAPSHOT_MAX_TOTAL = 100_000_000


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_roots():
    return (config.DATA / ".snapshots", Path(tempfile.gettempdir()) / f"toolbelt-snapshots-{os.getuid()}")


@contextlib.contextmanager
def _snapshot_root(root):
    """Serialize creation and cleanup in a private staging directory."""
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError(f"Snapshot directory must be private: {root}")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def cleanup_snapshots():
    """Only remove Toolbelt staging directories whose owner lock is gone."""
    for root in _snapshot_roots():
        try:
            with _snapshot_root(root) as parent:
                for name in os.listdir(parent):
                    if not re.fullmatch(r"bash-[0-9a-f]{32}", name):
                        continue
                    try:
                        fd = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=parent)
                        try:
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            shutil.rmtree(root / name)
                        finally:
                            os.close(fd)
                    except (BlockingIOError, FileNotFoundError, NotADirectoryError):
                        continue
        except FileNotFoundError:
            continue
        except OSError as exc:
            config.log(f"Snapshot cleanup skipped: {exc}")


def _new_staging(ctx):
    visible = _allowed_roots(ctx)
    for root in _snapshot_roots():
        if sandbox.is_within(root.resolve(), visible):
            continue
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _snapshot_root(root) as parent:
            name = f"bash-{secrets.token_hex(16)}"
            os.mkdir(name, mode=0o700, dir_fd=parent)
            fd = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=parent)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return root / name, fd
            except BaseException:
                os.close(fd)
                raise
    raise OSError("No private staging directory outside the workspace")


def _copy_snapshot(source, target, size):
    """FICLONE creates independent inodes sharing extents until a write."""
    try:
        fcntl.ioctl(target.fileno(), getattr(fcntl, "FICLONE", 0x40049409), source.fileno())
        return True
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL,
                             errno.ENOSYS, errno.EPERM):
            raise
    remaining = size
    while remaining:
        chunk = source.read(min(1024 * 1024, remaining))
        if not chunk:
            raise OSError("File shortened while snapshotting")
        target.write(chunk)
        remaining -= len(chunk)
    return False


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass
class _Snapshot:
    staging: Path | None
    lock: int | None
    entries: dict = field(default_factory=dict)
    env: list = field(default_factory=list)
    started: int = field(default_factory=time.time_ns)
    total: int = 0
    skipped: int = 0
    clones: int = 0
    error: str = ""

    def add(self, path, rel):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            return
        if info.st_size > _SNAPSHOT_MAX_FILE:
            self.skipped += 1
            return
        self.total += info.st_size
        if self.total > _SNAPSHOT_MAX_TOTAL:
            raise OSError("workspace size limit exceeded")
        dest = self.staging / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
            if _identity(info) != _identity(os.fstat(source.fileno())):
                raise OSError(f"File changed before snapshot: {rel}")
            with dest.open("xb") as target:
                self.clones += _copy_snapshot(source, target, info.st_size)
            if _identity(info) != _identity(os.fstat(source.fileno())):
                raise OSError(f"File changed during snapshot: {rel}")
        self.entries[rel] = info

    def close(self):
        if self.staging is not None:
            try:
                shutil.rmtree(self.staging, ignore_errors=True)
            finally:
                os.close(self.lock)
                self.staging = self.lock = None
                self.entries.clear()


def _snapshot_workspace(ctx):
    try:
        snapshot = _Snapshot(*_new_staging(ctx))
    except OSError as exc:
        snapshot = _Snapshot(None, None, error=str(exc))
    try:
        snapshot.env = _scan_roots(ctx, snapshot)
        return snapshot
    except BaseException:
        snapshot.close()
        raise


def _changed(workspace, current, original, before, started):
    try:
        after = current.lstat()
    except FileNotFoundError:
        return True
    if not stat.S_ISREG(after.st_mode) or before.st_size != after.st_size:
        return True
    # Changes with a restored mtime still advance ctime. Compare recent or
    # coarse timestamps byte-for-byte in case both writes share one tick.
    if (_identity(before) == _identity(after) and before.st_ctime_ns < started - 2_000_000_000
            and before.st_ctime_ns % 1_000_000):
        return False
    diffstore._require_inside(workspace, current)
    with original.open("rb") as old, current.open("rb") as new:
        while True:
            chunk = old.read(1024 * 1024)
            if chunk != new.read(1024 * 1024):
                return True
            if not chunk:
                return False


def _capture_bash_changes(ctx, snapshot) -> list[str]:
    if not snapshot or snapshot.error:
        reason = snapshot.error if snapshot else "snapshot error"
        return [f"[warning: Bash backup unavailable ({reason})]"]
    warnings = []
    if snapshot.skipped:
        warnings.append(f"[warning: Bash backup skipped {snapshot.skipped} oversized file(s)]")
    try:
        for rel, before in snapshot.entries.items():
            current = ctx.workspace / rel
            try:
                source = snapshot.staging / rel
                if _changed(ctx.workspace, current, source, before, snapshot.started):
                    dest = diffstore.diff_path(ctx.workspace, current)
                    diffstore.atomic_write(dest, source, before.st_mode & 0o777)
            except OSError as exc:
                if len(warnings) < 5:
                    warnings.append(f"[warning: Bash backup failed for {rel}: {exc}]")
    finally:
        snapshot.close()
    return warnings


_READ_ONLY_COMMANDS = {
    "cat", "df", "du", "echo", "file", "grep", "head", "hostname",
    "id", "ls", "printenv", "printf", "pwd", "rg", "stat", "tail",
    "type", "uname", "wc", "which", "whoami",
}
_READ_ONLY_GIT = {"branch", "diff", "log", "ls-files", "rev-parse", "show", "status"}


def _bash_may_mutate(command: str) -> bool:
    """Conservative: snapshot unless every segment is clearly read-only."""
    command = str(command)
    if "&" in command.replace("&&", "") or any(c in command for c in ("$(", "`", ">")):
        return True
    for segment in re.split(r"&&|\|\||[;|\n]", command):
        segment = segment.strip().strip("()")
        if not segment:
            continue
        try:
            words = shlex.split(segment)
        except ValueError:
            return True
        while words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0]):
            words.pop(0)
        if not words:
            continue
        cmd = words[0]
        args = words[1:]
        if cmd == "git":
            sub = next((a for a in args if not a.startswith("-")), None)
            if sub not in _READ_ONLY_GIT or any(a.startswith("--output") for a in args):
                return True
            if sub == "branch" and any(not a.startswith("-") for a in args[args.index(sub) + 1:]):
                return True
            continue
        if cmd == "rg" and any(a.startswith("--pre") for a in args):
            return True
        if cmd not in _READ_ONLY_COMMANDS:
            return True
    return False


def bash(ctx, command: str, timeout_s=None, cancel=None) -> str:
    if not str(command or "").strip():
        raise ValueError("command is empty")
    t = min(float(timeout_s or SHELL_TIMEOUT_S), SHELL_MAX_TIMEOUT_S)
    if not ctx.write_roots:
        raise ToolDenied("no writable workspace is configured for this project; Bash is off.")
    snapshot_needed = _bash_may_mutate(command)
    snapshot = _snapshot_workspace(ctx) if snapshot_needed else None
    started = False
    try:
        mask = _mask_paths(ctx, snapshot.env if snapshot else None)
        argv = sandbox.bwrap_argv(["bash", "-c", str(command)], ctx.write_roots, ctx.workspace,
                                  network=True, mask=mask, visible_roots=_allowed_roots(ctx))
        _log_withheld_env()
        started = True
        if snapshot_needed:
            ctx.tree_changed = True
        r = run_process(argv, timeout_s=t, cwd=str(ctx.workspace), cancel=cancel)
    except sandbox.SandboxUnavailable as exc:
        raise ToolDenied(str(exc))
    finally:
        if not started and snapshot:
            snapshot.close()
        bits = _capture_bash_changes(ctx, snapshot) if started and snapshot_needed else []
    if r["stdout"]:
        bits.append(r["stdout"].rstrip())
    if r["stderr"]:
        bits.append("[stderr]\n" + r["stderr"].rstrip())
    if r["timed_out"]:
        bits.append(f"[timed out after {r['seconds']}s; process killed]")
    if r["cancelled"]:
        bits.append("[cancelled; process killed]")
    if r["truncated"]:
        bits.append(f"[output past {SHELL_MAX_OUTPUT:,} bytes per stream was dropped]")
    if r["exit_code"]:
        bits.append(f"[exit {r['exit_code']}]")
    return "\n".join(bits) or "(no output)"


# --- web ----------------------------------------------------------------------------

def web_search(ctx, query: str, count: int = 5) -> str:
    try:
        from ddgs import DDGS
    except ImportError:
        raise RuntimeError("WebSearch needs the ddgs package (pip install ddgs)")
    q = str(query or "").strip()
    if not q:
        raise ValueError("query is empty")
    n = max(1, min(int(count or 5), 10))
    with DDGS() as d:
        rows = list(d.text(q, max_results=n))
    if not rows:
        return "(no results)"
    return "\n\n".join(
        f"- {(r.get('title') or '').strip()}\n  {(r.get('href') or r.get('url') or '').strip()}\n"
        f"  {(r.get('body') or r.get('snippet') or '').strip()[:420]}" for r in rows[:n])


_WEB_CACHE: dict = {}
_WEB_LOCK = threading.Lock()


def _validate_public_url(u: str) -> list[str]:
    """The addresses of u's host, all checked to be public. The caller must connect
    to one of these: resolving the name again could give a different answer."""
    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("url must be http(s) with a host")
    if parsed.username or parsed.password:
        raise ToolDenied("URLs with embedded credentials are refused.")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or
                                   (443 if parsed.scheme == "https" else 80),
                                   type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"could not resolve {parsed.hostname}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise ToolDenied(f"refused: {parsed.hostname} resolves to non-public address {ip}.")
    return list(dict.fromkeys(info[4][0] for info in infos))


@contextlib.contextmanager
def _pinned_get(u: str):
    """Streaming GET of u over a checked address. Host header, TLS SNI and
    certificate check still use the host name."""
    import httpx
    url = httpx.URL(u)
    # validate the host httpx parsed, not a second parser's reading of the string
    addresses = _validate_public_url(str(url))
    headers = {"user-agent": "Mozilla/5.0 (X11; Linux x86_64) toolbelt/1.0",
               "host": url.netloc.decode("ascii")}
    with httpx.Client(timeout=15, follow_redirects=False) as client:
        for n, address in enumerate(addresses, 1):
            request = client.build_request("GET", url.copy_with(host=address), headers=headers,
                                           extensions={"sni_hostname": url.raw_host.decode("ascii")})
            try:
                response = client.send(request, stream=True)
                break
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if n == len(addresses):
                    raise
        try:
            yield response
        finally:
            response.close()


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "nav", "header", "footer", "noscript", "iframe"}
    _BREAK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "pre"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self.skip += 1
        elif tag in self._BREAK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in self._BREAK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def _html_text(markup: str) -> str:
    p = _TextExtractor()
    p.feed(markup)
    return "".join(p.out)


def _web_text(u: str, cancel=None) -> str:
    now = time.time()
    with _WEB_LOCK:
        hit = _WEB_CACHE.get(u)
        if hit and now - hit[0] < 300:
            return hit[1]
    current = u
    for _ in range(6):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("WebFetch cancelled")
        with _pinned_get(current) as r:
            if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                current = urljoin(current, r.headers["location"])
                continue
            r.raise_for_status()
            declared = r.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > WEB_FETCH_MAX_BYTES:
                raise ValueError(f"response too large ({int(declared):,} bytes)")
            chunks, total = [], 0
            for chunk in r.iter_bytes():
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("WebFetch cancelled")
                total += len(chunk)
                if total > WEB_FETCH_MAX_BYTES:
                    raise ValueError(f"response too large (over {WEB_FETCH_MAX_BYTES:,} bytes)")
                chunks.append(chunk)
            ctype = (r.headers.get("content-type") or "").lower()
            encoding = r.encoding or "utf-8"
            raw_text = b"".join(chunks).decode(encoding, "replace")
            break
    else:
        raise ValueError("too many redirects")
    if not any(t in ctype for t in ("html", "text", "xml", "json")):
        return f"[non-text content-type {ctype!r}]"
    text = raw_text
    if "html" in ctype or "xml" in ctype:
        text = _html_text(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(ln.strip() for ln in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text).strip() or raw_text
    with _WEB_LOCK:
        _WEB_CACHE[u] = (now, text)
        while len(_WEB_CACHE) > 8:
            _WEB_CACHE.pop(min(_WEB_CACHE, key=lambda k: _WEB_CACHE[k][0]))
    return text


def web_fetch(ctx, url: str, max_chars: int = 12000, start: int = 0, cancel=None) -> str:
    u = str(url or "").strip()
    if not u.startswith(("http://", "https://")):
        raise ValueError("url must be http(s)")
    cap = max(800, min(int(max_chars or 12000), ctx.page_chars - PAGE_FOOTER_RESERVE))
    text = _web_text(u, cancel)
    total, begin = len(text), max(0, int(start or 0))
    if begin >= total > 0:
        return f"(page text is only {total:,} chars; start={begin} is past the end)"
    end = min(total, begin + cap)
    if end < total:
        floor = begin + cap * 4 // 5
        for sep in ("\n\n", "\n", " "):
            cut = text.rfind(sep, floor, end)
            if cut > begin:
                end = cut + len(sep)
                break
    body = text[begin:end]
    if begin > 0 or end < total:
        body += (f"\n[showing chars {begin:,}-{end:,} of {total:,}"
                 + (f"; call WebFetch with start={end} to continue]" if end < total else "; end of page]"))
    return body


# --- logs -----------------------------------------------------------------------------

def _store(ctx):
    if ctx.store is None:
        raise RuntimeError("log search is unavailable (no project store open)")
    return ctx.store


def log_search(ctx, query: str, limit: int = 5) -> str:
    hits = _store(ctx).search(query, max(1, min(int(limit or 5), 20)))
    return logmem.render_hits(hits) or "No matching log entries."


def date_search(ctx, date_from: str, date_to: str | None = None, query: str | None = None,
                limit: int = 8, start: int = 0) -> str:
    d0 = logmem.check_date(date_from, "date_from")
    if d0 is None:
        raise ValueError("date_from is required (YYYY-MM-DD)")
    d1 = logmem.check_date(date_to, "date_to") or d0
    if d1 < d0:
        d0, d1 = d1, d0
    limit = max(1, min(int(limit or 8), 20))
    span = d0 if d0 == d1 else f"{d0}..{d1}"
    if query and str(query).strip():
        hits = _store(ctx).search(str(query), limit, d0, d1)
        return logmem.render_hits(hits) or f"No matches for {query!r} in {span}."
    page, total = _store(ctx).chunks_between(d0, d1, int(start or 0), limit)
    if not page:
        return f"No log entries in {span}." if not total else f"start={start} is past the end ({total} chunks)."
    body = logmem.render_hits(page, trim=4000)
    end = int(start or 0) + len(page)
    footer = (f"[chunks {int(start or 0) + 1}-{end} of {total} in {span}"
              + (f"; call date_search with start={end} to continue]" if end < total else "; end]"))
    return f"{body}\n\n{footer}"


def log_dates(ctx) -> str:
    rows = _store(ctx).dates()
    if not rows:
        return "No logs yet."
    return "\n".join(f"{d}  {n} entries  ({b:,} bytes)" for d, b, n in rows)


def log_read(ctx, ref: str, start: int = 0) -> str:
    """A search hit in full ('2026-12-04#3'), or a whole day ('2026-12-04'), paged."""
    ref = str(ref or "").strip()
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})#(\d+)", ref)
    if m:
        hit = _store(ctx).chunk(f"{m[1]}.log", int(m[2]))
        if hit is None:
            return f"No chunk {ref}."
        return f"ref={ref} at {hit['stamp']}\n{hit['text']}"
    directory = ctx.project_root / "logs" if ctx.project_root else _store(ctx).logs_dir
    cap = min(ctx.page_chars, prompt_context.TOOL_OUTPUT_MAX) - 100
    return logfiles.read_page(directory, ref, max(0, int(start)), max(1, cap))


# --- schemas and dispatch -------------------------------------------------------------

def _obj(props: dict, required: list) -> dict:
    return {"type": "object", "properties": props, "required": required}


_S, _I, _B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}

SCHEMAS: dict[str, dict] = {
    "Read": {"description": "Read a file as numbered lines (PDFs as text). Relative paths are "
                            "inside the workspace. Page long files with offset.",
             "parameters": _obj({"path": _S, "offset": {**_I, "description": "First line (1-based)"},
                                 "limit": {**_I, "description": "Max lines (default 2000)"}}, ["path"])},
    "Write": {"description": "Create or overwrite a file inside the workspace. An existing file "
                             "must be Read first. Write a long file in parts: the first with Write, "
                             "the rest with Append.",
              "parameters": _obj({"path": _S, "content": _S}, ["path", "content"])},
    "Append": {"description": "Add text to the end of an existing file, exactly as given (start a new "
                              "line yourself if the file does not end with one).",
               "parameters": _obj({"path": _S, "content": _S}, ["path", "content"])},
    "Edit": {"description": "Replace an exact string in a file (must be unique unless replace_all). "
                            "Read the file first.",
             "parameters": _obj({"path": _S, "old": {**_S, "description": "Exact text to replace"},
                                 "new": _S, "replace_all": _B}, ["path", "old", "new"])},
    "Glob": {"description": "Find files by glob pattern (e.g. **/*.py), newest first. "
                            "Defaults to the workspace.",
             "parameters": _obj({"pattern": _S, "path": {**_S, "description": "Directory to search"}},
                                ["pattern"])},
    "Grep": {"description": "Search file contents. Use pattern for regex or literal=true for exact text. "
                            "path is a file or directory (default workspace), glob filters files, e.g. *.py. "
                            "offset counts result lines from zero. no_ignore=true includes ignored files.",
             "parameters": _obj({
                 "pattern": _S, "path": _S, "glob": {**_S, "description": "File filter, e.g. *.py"},
                 "output_mode": {"type": "string", "enum": ["content", "files_with_matches", "count"]},
                 "literal": _B, "no_ignore": _B, "ignore_case": _B, "line_numbers": _B, "after": _I, "before": _I, "context": _I,
                 "multiline": _B, "type": {**_S, "description": "ripgrep file type, e.g. py"},
                 "head_limit": {**_I, "description": "Max lines returned (default 250)"},
                 "offset": _I}, ["pattern"])},
    "Bash": {"description": "Run a command with bash -c in a sandbox: the workspace is the working "
                            "directory and the only writable place; network is available. Pipes, "
                            "redirects and && work. No state carries between calls. Default timeout "
                            "120 s, max 600. Environment variables with " + ", ".join(_SECRET_MARKERS) +
                            " in their names are not passed in.",
             "parameters": _obj({"command": _S, "timeout_s": {"type": "number"}}, ["command"])},
    "WebSearch": {"description": "Search the web. Returns titles, URLs and snippets.",
                  "parameters": _obj({"query": _S, "count": {**_I, "description": "Max results (default 5)"}},
                                     ["query"])},
    "WebFetch": {"description": "Fetch a URL as cleaned text, one window at a time; a long page "
                                "ends with the `start` to pass for the next window.",
                 "parameters": _obj({"url": _S, "max_chars": _I, "start": _I}, ["url"])},
    "log_search": {"description": "Search this project's full conversation logs (meaning and exact "
                                  "strings: errors, paths, names). Use before saying you don't know "
                                  "what was said or decided earlier.",
                   "parameters": _obj({"query": _S, "limit": {**_I, "description": "Max hits (default 5)"}},
                                      ["query"])},
    "date_search": {"description": "Pull this project's logs for a date or date range. With a query, "
                                   "searches only that range; without one, returns the entries in "
                                   "time order (page with start).",
                    "parameters": _obj({"date_from": {**_S, "description": "YYYY-MM-DD"},
                                        "date_to": {**_S, "description": "YYYY-MM-DD (default: date_from)"},
                                        "query": _S, "limit": _I, "start": _I}, ["date_from"])},
    "log_dates": {"description": "List the days that have conversation logs.",
                  "parameters": _obj({}, [])},
    "log_read": {"description": "Read a tool result reference, search hit (2026-12-04#3) "
                                "or a whole day's log (2026-12-04), paged with start.",
                 "parameters": _obj({"ref": _S, "start": _I}, ["ref"])},
}

_IMPL = {
    "Read": lambda c, a, _: fs_read(c, a["path"], a.get("offset") or 1, a.get("limit")),
    "Write": lambda c, a, _: fs_write(c, a["path"], a["content"]),
    "Append": lambda c, a, _: fs_append(c, a["path"], a["content"]),
    "Edit": lambda c, a, _: fs_edit(c, a["path"], a["old"], a["new"], bool(a.get("replace_all"))),
    "Glob": lambda c, a, _: fs_glob(c, a["pattern"], a.get("path")),
    "Grep": lambda c, a, _: fs_grep(
        c, a["pattern"], a.get("path"), a.get("glob"),
        literal=a.get("literal", False), no_ignore=a.get("no_ignore", False),
        output_mode=a.get("output_mode") or "content", ignore_case=bool(a.get("ignore_case")),
        line_numbers=a.get("line_numbers") is not False, after=a.get("after"),
        before=a.get("before"), context=a.get("context"), multiline=bool(a.get("multiline")),
        type=a.get("type"), head_limit=int(a.get("head_limit") or 250), offset=int(a.get("offset") or 0)),
    "Bash": lambda c, a, cancel: bash(c, a["command"], a.get("timeout_s"), cancel),
    "WebSearch": lambda c, a, _: web_search(c, a["query"], a.get("count") or 5),
    "WebFetch": lambda c, a, cancel: web_fetch(c, a["url"], a.get("max_chars") or 12000,
                                               a.get("start") or 0, cancel),
    "log_search": lambda c, a, _: log_search(c, a["query"], a.get("limit") or 5),
    "date_search": lambda c, a, _: date_search(c, a["date_from"], a.get("date_to"), a.get("query"),
                                               a.get("limit") or 8, a.get("start") or 0),
    "log_dates": lambda c, a, _: log_dates(c),
    "log_read": lambda c, a, _: log_read(c, a["ref"], a.get("start") or 0),
}

_MUTATING = {"Write", "Append", "Edit"}
_MUTATION_LOCK = threading.Lock()
# Models trained on other harnesses reach for these names; accept them.
_ARG_ALIASES = {"file_path": "path", "old_string": "old", "new_string": "new", "cmd": "command"}


def schemas() -> list[dict]:
    return [{"type": "function", "function": {"name": n, **s}} for n, s in SCHEMAS.items()]


_GREP_ALIASES = {
    "-i": "ignore_case", "-n": "line_numbers", "-A": "after", "-B": "before",
    "-C": "context", "-F": "literal", "fixed_strings": "literal", "include": "glob",
    "limit": "head_limit", "query": "pattern",
}


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate argument {key!r}")
        result[key] = value
    return result


def parse_args(raw):
    args = json.loads(raw, object_pairs_hook=_unique_fields)
    if not isinstance(args, dict):
        raise ValueError("expected an argument object")
    return args


def validate_args(name, args):
    """Check the exact values sent to a tool, including legacy aliases."""
    if not isinstance(args, dict):
        raise ValueError("arguments must be a JSON object")
    schema = SCHEMAS[name]["parameters"]
    normalized = {}
    for key, value in args.items():
        key = _ARG_ALIASES.get(key, key)
        if name == "Grep":
            key = _GREP_ALIASES.get(key, key)
        if key in normalized:
            raise ValueError(f"duplicate argument {key!r}")
        rule = schema["properties"].get(key)
        if rule is None:
            raise ValueError(f"unknown argument {key!r}")
        kind = rule["type"]
        types = {"string": (str,), "boolean": (bool,), "integer": (int,), "number": (int, float)}
        if type(value) not in types[kind]:
            raise ValueError(f"{key} must be a {kind}")
        if "enum" in rule and value not in rule["enum"]:
            raise ValueError(f"{key} must be one of {', '.join(rule['enum'])}")
        if kind in ("integer", "number"):
            minimum = 1 if key in ("limit", "count", "max_chars", "head_limit") or (
                name == "Read" and key == "offset") else 0
            if (value < minimum or value > 2**63 - 1 or not math.isfinite(value)
                    or (key == "timeout_s" and value <= 0)):
                raise ValueError(f"{key} is out of range")
        elif kind == "string":
            value.encode("utf-8")
            if key in ("path", "command", "url") and (not value.strip() or "\0" in value):
                raise ValueError(f"invalid {key}")
        normalized[key] = value
    for key in schema["required"]:
        if key not in normalized:
            raise ValueError(f"missing required argument {key!r}")
    return normalized


async def dispatch(ctx: ToolContext, name: str, args: dict) -> str:
    """Run one tool call; always returns text for the tool message."""
    if name == "grep":
        name = "Grep"
    if not isinstance(name, str) or name not in _IMPL:
        return f"ERROR: unknown tool {name!r}. Available: {', '.join(SCHEMAS)}"
    try:
        args = validate_args(name, args)
    except ValueError as exc:
        return f"ERROR: {name}: {exc}. Tool was not run."
    cancel = threading.Event()

    def call():
        if cancel.is_set():
            raise InterruptedError(f"{name} cancelled before it started")
        if name in _MUTATING:
            with _MUTATION_LOCK:
                if cancel.is_set():
                    raise InterruptedError(f"{name} cancelled before it started")
                return _IMPL[name](ctx, args, cancel)
        return _IMPL[name](ctx, args, cancel)

    worker = asyncio.ensure_future(asyncio.to_thread(call))
    try:
        return str(await asyncio.shield(worker))
    except asyncio.CancelledError:
        cancel.set()
        # Do not let a thread tool land side effects after the turn/project
        # has moved on. Bash/WebFetch stop cooperatively; quick local tools
        # are waited out.
        try:
            await asyncio.shield(worker)
        except Exception:
            pass
        raise
    except ToolDenied as exc:
        return f"DENIED: {exc}"
    except KeyError as exc:
        return f"ERROR: missing required argument {exc}"
    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"


def partial_write_args(name: str, raw: str) -> dict | None:
    """Path and content of a Write/Append whose JSON arguments stop inside `content`,
    cut back to the last whole line. None when there is nothing safe to save."""
    if name not in ("Write", "Append"):
        return None
    for end in range(len(raw), max(0, len(raw) - 12), -1):      # the end may be half an escape
        try:
            args = parse_args(raw[:end] + '"}')
            break
        except ValueError:
            continue
    else:
        return None
    try:
        args = validate_args(name, args)
    except ValueError:
        return None
    path, content = args.get("path"), args.get("content")
    # content must be the value that was cut: a path cut short names another file
    if list(args)[-1] != "content" or not isinstance(content, str) or not isinstance(path, str) or not path:
        return None
    content = content[:content.rfind("\n") + 1] or content.encode("utf-8", "ignore").decode("utf-8")
    return {"path": path, "content": content} if content.strip() else None


async def save_partial(ctx: ToolContext, name: str, args: dict) -> tuple[str, bool]:
    """Run a cut-off Write/Append with the part that arrived: (tool output, saved?).
    An existing file is never replaced by half a new one."""
    if name == "Write":
        try:
            exists = _resolve(ctx, args["path"], for_write=True).exists()
        except Exception as exc:
            return f"ERROR: {type(exc).__name__}: {exc}", False
        if exists:
            return (f"ERROR: {args['path']} already exists, and half a new version must not replace it. "
                    "Change it with Edit, or add to its end with Append."), False
    out = await dispatch(ctx, name, args)
    return out, not out.startswith(("ERROR", "DENIED"))


def args_summary(name: str, args: dict, limit: int = 160) -> str:
    """One line for logs and the UI."""
    if name == "Bash":
        s = str(args.get("command", ""))
    elif name in ("Read", "Write", "Append", "Edit"):
        s = str(args.get("path") or args.get("file_path") or "")
    else:
        s = json.dumps(args, ensure_ascii=False)
    s = s.replace("\n", " ")
    return s if len(s) <= limit else s[:limit] + "…"
