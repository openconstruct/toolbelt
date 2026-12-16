"""Projects: create, list, open, delete.

A project is one folder under data/projects/<slug>/:
  project.json  active context (wire), display messages, settings, token stats
  project.backup.json  independent conversation checkpoint
  logs/         YYYY-MM-DD.log, the full append-only transcript
  logs.db       search index over logs/ (rebuildable from logs/)
  spill/        legacy standalone tool results
  workspace/    the only place the agent may write (unless a custom path is set)
"""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import re
import shutil
import stat
import zlib
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import config
import context
import diffstore
import logfiles
import sandbox

DISPLAY_KEEP = 300   # chat bubbles kept for the UI; the logs keep everything


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:48] or "project"


def _counter(value):
    try:
        return min(2**63 - 1, max(0, int(value)))
    except (ValueError, TypeError, OverflowError):
        return 0


def _sanitize(data) -> dict:
    if not isinstance(data, dict):
        return {}
    out = dict(data)
    for key in ("name", "workspace", "model", "created", "updated"):
        if not isinstance(out.get(key), str):
            out.pop(key, None)
    if type(out.get("chars_per_token")) not in (float, int) or not 1 <= out["chars_per_token"] <= 12:
        out.pop("chars_per_token", None)
    if out.get("thinking") not in ("off", "low", "medium", "high"):
        out["thinking"] = None
    for key in ("context_tokens", "tokens_in", "tokens_out", "calls"):
        out[key] = _counter(out.get(key))
    trimmed = out.pop("trimmed", None)
    if isinstance(trimmed, dict):
        dates = trimmed.get("dates")
        out["trimmed"] = {"count": _counter(trimmed.get("count")),
                          "dates": sorted({d for d in dates if isinstance(d, str)})
                          if isinstance(dates, list) else []}
    # A new turn keeps completed chat text only. Never replay saved tool calls.
    wire = data.get("wire")
    out["wire"] = []
    for msg in wire if isinstance(wire, list) else []:
        if (isinstance(msg, dict) and msg.get("role") in ("user", "assistant")
                and isinstance(msg.get("content"), str)):
            out["wire"].append({k: msg[k] for k in ("role", "content", "_ts")
                                if isinstance(msg.get(k), str)})
    messages = data.get("messages")
    out["messages"] = ([m for m in messages if isinstance(m, dict)
                        and m.get("role") in ("user", "assistant")
                        and isinstance(m.get("text"), str)][-DISPLAY_KEEP:]
                       if isinstance(messages, list) else [])
    return out


def _chat_from_logs(root):
    """Last resort for pre-checkpoint projects with a known local workspace."""
    if not (root / "workspace").is_dir() or (root / "workspace").is_symlink():
        return None
    header = re.compile(r"^### \[(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\] (.*)$")
    messages = deque(maxlen=DISPLAY_KEEP)
    for path in reversed(logfiles.daily_files(root / "logs").values()):
        day = deque(maxlen=DISPLAY_KEEP - len(messages))
        with logfiles.open_log(path, "rt") as log:
            entry = None
            for line in log:
                match = header.match(line)
                if match:
                    entry = None
                    stamp, label = match.groups()
                    if label in ("[chat] user", "[chat] assistant"):
                        entry = {"role": label.split()[-1], "ts": stamp.replace(" ", "T"), "text": []}
                        day.append(entry)
                elif entry is not None:
                    entry["text"].append(line)
        messages.extendleft(reversed(day))
        if len(messages) == DISPLAY_KEEP:
            break
    if not messages:
        return None
    wire = []
    for msg in messages:
        msg["text"] = "".join(msg["text"]).rstrip()
        wire.append({"role": msg["role"], "content": msg["text"], "_ts": msg["ts"]})
    wire, _ = context.trim(context.strip_completed_turns(wire), context.KEEP_TURNS)
    return {"name": root.name, "updated": messages[-1]["ts"], "messages": list(messages), "wire": wire}


def _load(root):
    for name in ("project.json", "project.backup.json"):
        try:
            raw = (root / name).read_text(encoding="utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict) or not all(
                    isinstance(data.get(k), list) for k in ("messages", "wire")):
                continue
            ws = data.get("workspace")
            if ws is not None and (not isinstance(ws, str) or "\0" in ws or not Path(ws).is_absolute()):
                continue
            json.dumps(data, ensure_ascii=False).encode()
            return data, "checkpoint" if name != "project.json" else None
        except (FileNotFoundError, ValueError, RecursionError):
            continue
    try:
        chat = _chat_from_logs(root)
    except (EOFError, zlib.error) as exc:
        raise ValueError(f"Damaged compressed transcript in {root}") from exc
    if chat:
        return chat, "daily logs"
    raise ValueError(f"No usable project state in {root}. Check project.json and logs/.")


def _stamp(root, name="project.json"):
    try:
        st = (root / name).stat()
        return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    except FileNotFoundError:
        return None


class Project:
    def __init__(self, root: Path, data: dict):
        self.root = root
        self.data = _sanitize(data)
        self._fd = None
        self._stamp = _stamp(root)
        self._saved_digest = None
        self._backup_stamp = None
        self.recovered = False

    def acquire(self):
        if self._fd is not None:
            raise RuntimeError("Project already open")
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.path.samestat(os.fstat(fd), self.root.stat()):
                raise OSError("Project moved. Refresh the project list.")
        except BlockingIOError:
            os.close(fd)
            raise OSError(f"{self.name} is open in another instance. Close it there first.") from None
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd

    def release(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def check_current(self):
        if self._stamp != _stamp(self.root):
            raise OSError("Project state changed on disk. Reopen before saving.")

    def _cleanup_staging(self):
        # Only while holding the exclusive project lock. Never scan the
        # workspace, where matching names could belong to the user.
        for name in os.listdir(self._fd):
            if not re.fullmatch(r"\.project(?:\.backup)?\.json\.tmp-[a-f0-9]{16}", name):
                continue
            try:
                info = os.stat(name, dir_fd=self._fd, follow_symlinks=False)
                if stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1:
                    os.unlink(name, dir_fd=self._fd)
            except OSError as exc:
                config.log(f"Project temp cleanup skipped: {exc}")

    @contextmanager
    def _writing(self):
        temporary = self._fd is None
        if temporary:
            self.acquire()
        try:
            self.check_current()
            yield
        finally:
            if temporary:
                self.release()

    def open(self):
        self.acquire()
        try:
            stamp = _stamp(self.root)
            data, recovered = _load(self.root)
            self.data, self.recovered, self._stamp = _sanitize(data), recovered, stamp
            if not self.write_roots():
                raise ValueError(f"Invalid workspace: {self.workspace}")
            if self.data.get("workspace") and not self.workspace.is_dir():
                raise OSError(f"Imported workspace unavailable: {self.workspace}. Check its location or mount.")
            for directory in (self.workspace, self.logs_dir, self.spill_dir):
                directory.mkdir(parents=True, exist_ok=True)
            if not os.access(self.workspace, os.R_OK | os.W_OK | os.X_OK):
                raise PermissionError(f"Cannot read and write workspace: {self.workspace}")
            self._backup_stamp = _stamp(self.root, "project.backup.json")
            self._saved_digest = None
            if recovered:
                self.save()
            elif self._backup_stamp and not any(m.get("tool_calls") for m in data["wire"] if isinstance(m, dict)):
                self._saved_digest = diffstore.digest(self._serialize())
            self._cleanup_staging()
            return recovered
        except BaseException:
            self.release()
            raise

    # paths
    @property
    def slug(self) -> str:
        return self.root.name

    @property
    def name(self) -> str:
        return self.data.get("name") or self.slug

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def index_path(self) -> Path:
        return self.root / "logs.db"

    @property
    def spill_dir(self) -> Path:
        return self.root / "spill"

    @property
    def workspace(self) -> Path:
        ws = self.data.get("workspace")
        return Path(ws) if ws else self.root / "workspace"

    def write_roots(self) -> list[Path]:
        """Where Write/Edit/Bash may write. Broken config -> nothing writable."""
        try:
            return sandbox.resolve_roots([self.workspace], base=self.root,
                                         protected=[config.CONFIG_PATH])
        except sandbox.SandboxConfigError:
            return []

    # state
    @property
    def wire(self) -> list:
        return self.data.setdefault("wire", [])

    @wire.setter
    def wire(self, value: list) -> None:
        self.data["wire"] = value

    @property
    def messages(self) -> list:
        return self.data.setdefault("messages", [])

    def add_message(self, role: str, text: str) -> None:
        if role not in ("user", "assistant"):
            return          # kept UI turns are chat only; tools live in the logs
        self.messages.append({"role": role, "text": text, "ts": _now()})
        del self.messages[:-DISPLAY_KEEP]

    def _serialize(self):
        return json.dumps(self.data, ensure_ascii=False, default=str, separators=(",", ":")).encode()

    def save(self) -> None:
        with self._writing():
            if (self._saved_digest is not None and not self.recovered
                    and self._backup_stamp == _stamp(self.root, "project.backup.json")
                    and self._saved_digest == diffstore.digest(self._serialize())):
                return
            self.data["updated"] = _now()
            path = self.root / "project.json"
            raw = self._serialize()
            if self.recovered and path.exists():
                damaged = self.root / f"project.damaged-{dt.datetime.now():%Y%m%d-%H%M%S-%f}.json"
                diffstore.atomic_write(damaged, path, 0o600)
            diffstore.atomic_write(path, raw, 0o600)
            self._stamp = _stamp(self.root)
            self._saved_digest = None
            self.recovered = False
            # Skip transient tool output. Keep an independent copy even if a
            # different program truncates project.json in place.
            if not any(m.get("tool_calls") or m.get("role") == "tool" for m in self.wire):
                diffstore.atomic_write(self.root / "project.backup.json", raw, 0o600)
                self._backup_stamp = _stamp(self.root, "project.backup.json")
                self._saved_digest = diffstore.digest(raw)


def list_projects(errors=None) -> list[Project]:
    out = []
    if not config.PROJECTS_DIR.exists():
        return out
    for d in config.PROJECTS_DIR.iterdir():
        try:
            if d.is_symlink() or not d.is_dir():
                continue
            stamp = _stamp(d)
            data, recovered = _load(d)
            project = Project(d, data)
            project._stamp = stamp
            project.recovered = recovered
            out.append(project)
        except (OSError, ValueError) as exc:
            if errors is not None:
                errors.append(f"{d.name}: {exc}")
    out.sort(key=lambda p: p.data.get("updated", ""), reverse=True)
    return out


def create(name: str, workspace: str = "") -> Project:
    name = name.strip()
    if not name:
        raise ValueError("a project needs a name")
    base = slugify(name)
    slug, n = base, 2
    while (config.PROJECTS_DIR / slug).exists():
        slug, n = f"{base}-{n}", n + 1
    root = config.PROJECTS_DIR / slug
    data = {"name": name, "created": _now(), "updated": _now(),
            "wire": [], "messages": [], "thinking": None, "model": None}
    if workspace.strip():
        ws = Path(workspace.strip()).expanduser().resolve()
        sandbox.resolve_roots([ws], base=root, protected=[config.CONFIG_PATH])  # raises if too broad
        if ws.exists() and not ws.is_dir():
            raise ValueError(f"workspace is not a directory: {ws}")
        data["workspace"] = str(ws)
    root.mkdir(parents=True)
    try:
        for sub in ("logs", "spill"):
            (root / sub).mkdir()
        proj = Project(root, data)
        proj.workspace.mkdir(parents=True, exist_ok=True)
        proj.save()
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return proj


def import_dir(path: str) -> Project:
    """Import an existing directory as a project's workspace."""
    selected = Path(str(path or "").strip()).expanduser().resolve()
    if not selected.is_dir():
        raise ValueError(f"not a directory: {selected}")
    for project in list_projects():
        if project.root.resolve() == selected or project.workspace.resolve() == selected:
            return project
    return create(selected.name or "project", str(selected))


def delete(project: Project) -> Path:
    """Move a project to data/trash/ (recoverable). A custom workspace outside the
    project folder is left where it is."""
    config.TRASH_DIR.mkdir(parents=True, exist_ok=True)
    base = f"{project.slug}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    dest, n = config.TRASH_DIR / base, 2
    while dest.exists():
        dest, n = config.TRASH_DIR / f"{base}-{n}", n + 1
    project.acquire()
    try:
        if project._stamp != _stamp(project.root):
            raise OSError("Project changed. Refresh before deleting.")
        shutil.move(str(project.root), dest)
    finally:
        project.release()
    return dest
