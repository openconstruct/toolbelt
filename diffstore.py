"""One-version-back file store under workspace/.diff/."""

from __future__ import annotations

import os
import secrets
import shutil
from pathlib import Path

DIFF_DIR = ".diff"


def diff_path(workspace: Path, path: Path) -> Path:
    workspace = Path(workspace).resolve()
    path = Path(path).resolve()
    rel = path.relative_to(workspace)
    if rel.parts and rel.parts[0] == DIFF_DIR:
        return path
    return workspace / DIFF_DIR / rel


def is_diff_path(workspace: Path, path: Path) -> bool:
    try:
        rel = Path(path).resolve().relative_to(Path(workspace).resolve())
    except ValueError:
        return False
    return bool(rel.parts and rel.parts[0] == DIFF_DIR)


def _require_inside(workspace: Path, path: Path) -> None:
    """An OSError, which every save/delete caller already reports."""
    if not Path(path).resolve().is_relative_to(Path(workspace).resolve()):
        raise PermissionError(f"{path} points outside the workspace; left unchanged")


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    parent_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) |
                        getattr(os, "O_NOFOLLOW", 0))
    tmp_name = None
    try:
        for _ in range(100):
            tmp_name = f".{path.name}.tmp-{secrets.token_hex(8)}"
            try:
                fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666,
                             dir_fd=parent_fd)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(f"could not create a temp file in {path.parent}")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            if path.exists():
                shutil.copymode(path, path.parent / tmp_name, follow_symlinks=False)
            os.replace(tmp_name, path.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            tmp_name = None
            os.fsync(parent_fd)
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
    finally:
        os.close(parent_fd)


def backup(workspace: Path, path: Path) -> Path | None:
    """Copy the current version into .diff/, replacing the older backup."""
    path = Path(path)
    if is_diff_path(workspace, path) or not path.is_file():
        return None
    dest = diff_path(workspace, path)
    atomic_write(dest, path.read_bytes())
    shutil.copymode(path, dest, follow_symlinks=False)
    return dest


def save_with_backup(workspace: Path, path: Path, data: bytes) -> None:
    _require_inside(workspace, path)
    if Path(path).exists():
        backup(workspace, path)
    atomic_write(Path(path), data)


def delete_with_backup(workspace: Path, path: Path) -> Path | None:
    path = Path(path)
    if path.is_symlink():       # removing a link loses no content
        _require_inside(workspace, path.parent)
        path.unlink()
        return None
    _require_inside(workspace, path)
    dest = backup(workspace, path)
    path.unlink()
    return dest


def switch_versions(workspace: Path, path: Path, previous_text: str, current_text: str) -> Path:
    """REVERT: current file gets the previous text and vice versa."""
    dest = diff_path(workspace, path)
    atomic_write(Path(path), previous_text.encode("utf-8"))
    atomic_write(dest, current_text.encode("utf-8"))
    return dest
