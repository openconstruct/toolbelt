"""Projects: create, list, open, delete.

A project is one folder under data/projects/<slug>/:
  project.json  active context (wire), display messages, settings, token stats
  logs/         YYYY-MM-DD.log, the full append-only transcript
  logs.db       search index over logs/ (rebuildable from logs/)
  spill/        full copies of tool outputs trimmed in context
  workspace/    the only place the agent may write (unless a custom path is set)
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import config
import sandbox

DISPLAY_KEEP = 300   # chat bubbles kept for the UI; the logs keep everything


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:48] or "project"


def _sanitize(data) -> dict:
    if not isinstance(data, dict):
        return {}
    out = dict(data)
    for key in ("name", "workspace", "model", "thinking", "created", "updated"):
        if out.get(key) is not None and not isinstance(out.get(key), str):
            out[key] = None
    wire = out.get("wire")
    out["wire"] = [m for m in wire if isinstance(m, dict)] if isinstance(wire, list) else []
    messages = out.get("messages")
    out["messages"] = ([m for m in messages if isinstance(m, dict)
                        and m.get("role") in ("user", "assistant")
                        and isinstance(m.get("text"), str)][-DISPLAY_KEEP:]
                       if isinstance(messages, list) else [])
    if not isinstance(out.get("trimmed"), dict):
        out.pop("trimmed", None)
    for key in ("context_tokens", "tokens_in", "tokens_out", "calls"):
        try:
            out[key] = int(out.get(key) or 0)
        except (TypeError, ValueError):
            out[key] = 0
    return out


class Project:
    def __init__(self, root: Path, data: dict):
        self.root = root
        self.data = _sanitize(data)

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

    def save(self) -> None:
        self.data["updated"] = _now()
        path = self.root / "project.json"
        fd, tmp_name = tempfile.mkstemp(dir=self.root, prefix=".project-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(self.data, ensure_ascii=False, indent=1, default=str))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)


def list_projects() -> list[Project]:
    out = []
    if not config.PROJECTS_DIR.exists():
        return out
    for d in config.PROJECTS_DIR.iterdir():
        f = d / "project.json"
        if not f.is_file():
            continue
        try:
            data = json.loads(f.read_text())
            if isinstance(data, dict):
                out.append(Project(d, data))
        except (OSError, ValueError):
            continue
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
    shutil.move(str(project.root), dest)
    return dest
