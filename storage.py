"""Storage accounting and user-initiated maintenance for closed projects."""

import hashlib
import os
import re
import shutil
from pathlib import Path

import config
import logfiles
import logmem
import projects


def _size(path):
    if path.is_symlink():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for folder, _, files in os.walk(path):
        for name in files:
            item = Path(folder) / name
            try:
                if not item.is_symlink() and item.is_file():
                    total += item.stat().st_size
            except FileNotFoundError:
                continue
    return total


def _units(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:,.1f} {unit}"
        n /= 1024


def report(project):
    rows = []
    if project:
        backups = _size(project.workspace / ".diff")
        rows.extend([
            ("Workspace excluding backups", max(0, _size(project.workspace) - backups)),
            ("Previous file versions", backups),
            ("Daily logs", _size(project.logs_dir)),
            ("Search index", sum(_size(p) for p in project.root.glob("logs.db*"))),
            ("Legacy tool outputs", _size(project.spill_dir)),
            ("Project state", sum(_size(p) for p in project.root.glob("project*.json"))),
        ])
        rows.append(("Project total", sum(size for _, size in rows)))
    rows.extend([
        ("All projects · trash", _size(config.TRASH_DIR)),
        ("Application diagnostics", sum(_size(p) for p in config.DATA.glob("toolbelt.log*"))),
    ])
    return "\n".join(f"{label:<29} {_units(size):>12}" for label, size in rows)


_SPILL = re.compile(rb"[A-Za-z0-9_.-]{1,60}-[a-f0-9]{10}\.txt")


def _remove_spills(project):
    folder = project.spill_dir
    if folder.is_symlink() or not folder.is_dir():
        return 0
    candidates = {}
    for p in folder.iterdir():
        if p.is_symlink() or not p.is_file() or not _SPILL.fullmatch(os.fsencode(p.name)):
            continue
        stat = p.stat()
        digest = hashlib.sha1()
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(logfiles.BLOCK), b""):
                digest.update(block)
        if p.stem.endswith("-" + digest.hexdigest()[:10]):
            candidates[os.fsencode(p.name)] = (p, stat)
    if not candidates:
        return 0
    # Keep references in old checkpoints, damaged originals and both log
    # formats. A read failure aborts the scan before any removal.
    paths = list(project.root.glob("project*.json"))
    paths.extend(p for p in project.logs_dir.iterdir() if logfiles.DAY.fullmatch(p.name))
    for path in paths:
        if path.is_symlink():
            raise OSError(f"Cannot verify references through {path}")
        with logfiles.open_log(path) as stream:
            tail = b""
            for block in iter(lambda: stream.read(logfiles.BLOCK), b""):
                buf = tail + block
                for found in _SPILL.finditer(buf):
                    candidates.pop(found[0], None)
                tail = buf[-80:]
        if not candidates:
            return 0
    count = 0
    for p, before in candidates.values():
        after = p.lstat()
        if os.path.samestat(before, after) and before.st_ctime_ns == after.st_ctime_ns:
            p.unlink()
            count += 1
    return count


def maintain(project, action):
    project.acquire()
    try:
        project.check_current()
        if action == "compress":
            return f"Archived {logfiles.archive_logs(project.logs_dir)} daily logs."
        if action == "spills":
            return f"Removed {_remove_spills(project)} unreferenced tool outputs."
        if action == "compact":
            store = logmem.LogStore(project.logs_dir, project.index_path)
            try:
                store.index()
                store.db.execute("INSERT INTO chunks(chunks) VALUES('optimize')")
                store.db.commit()
                store.db.execute("VACUUM")
            finally:
                store.close()
            return "Search index compacted."
        raise ValueError("Unknown maintenance operation")
    finally:
        project.release()


def trash_items():
    root = config.TRASH_DIR
    if root.is_symlink() or not root.is_dir():
        return {}
    return {p: p.stat() for p in root.iterdir()
            if re.fullmatch(r"[a-z0-9-]+-\d{8}-\d{6}(?:-\d+)?", p.name)
            and not p.is_symlink() and p.is_dir() and (p / "project.json").is_file()}


def empty_trash(reviewed):
    errors = []
    active = projects.list_projects(errors)
    if errors:
        raise OSError("Resolve project loading errors before emptying trash.")
    current = trash_items()
    for path, info in reviewed.items():
        if path not in current or not os.path.samestat(current[path], info):
            raise OSError("Trash changed. Review it again.")
        if any(p.workspace.resolve().is_relative_to(path.resolve()) for p in active):
            raise OSError(f"An active project uses a workspace in {path.name}.")
    for path in reviewed:
        shutil.rmtree(path)
    return f"Removed {len(reviewed)} trashed projects."
