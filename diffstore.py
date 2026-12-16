"""One-version-back file store under workspace/.diff/."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import secrets
import stat
from contextlib import contextmanager
from pathlib import Path

import config

DIFF_DIR = ".diff"
MAX_WRITE_BYTES = 5_000_000
_UNCHECKED = object()


class Conflict(OSError):
    """An operation would replace a different version than the one reviewed."""


def check_size(size):
    if size > MAX_WRITE_BYTES:
        raise ValueError(f"file too large ({size:,} bytes, limit {MAX_WRITE_BYTES:,})")


def regular_size(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"{path} is not a regular file")
    return info.st_size


def read_bounded(path, limit=MAX_WRITE_BYTES):
    if regular_size(path) > limit:
        raise ValueError(f"file too large (limit {limit:,} bytes)")
    with path.open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"file too large (limit {limit:,} bytes)")
    return data


def digest(data):
    return hashlib.sha256(data).hexdigest()


def version(path):
    """None means absent. A link is identified by its target, never dereferenced."""
    try:
        if path.is_symlink():
            return "link:" + os.readlink(path)
        regular_size(path)
        with path.open("rb") as source:
            hasher = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                hasher.update(chunk)
            return hasher.hexdigest()
    except FileNotFoundError:
        return None


def verify(path, expected):
    if expected is not _UNCHECKED and version(path) != expected:
        raise Conflict(f"{path} changed on disk")


def _require_inside(workspace, path):
    root = workspace.resolve()
    if not path.resolve().is_relative_to(root):
        raise PermissionError(f"{path} points outside the workspace; left unchanged")
    try:
        parts = path.absolute().relative_to(root).parts
    except ValueError:
        raise PermissionError(f"{path} is outside the workspace") from None
    for part in parts:
        root /= part
        if part == ".." or root.is_symlink():
            raise PermissionError(f"Unsafe path component: {root}")


def diff_path(workspace: Path, path: Path) -> Path:
    _require_inside(workspace, path)
    rel = path.absolute().relative_to(workspace.resolve())
    if not rel.parts or rel.parts[0] == DIFF_DIR:
        raise PermissionError("A backup cannot have its own previous version")
    dest = workspace.resolve() / DIFF_DIR / rel
    _require_inside(workspace, dest)
    return dest


def is_diff_path(workspace: Path, path: Path) -> bool:
    return path.resolve().is_relative_to(workspace.resolve() / DIFF_DIR)


@contextmanager
def _directory(path):
    """Open/create one component at a time without following redirected parents."""
    path = path.absolute()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            if part == "..":
                raise PermissionError("Unexpected parent traversal")
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                os.mkdir(part, dir_fd=fd)
                os.fsync(fd)
                child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _stage(path, data, mode=None):
    """Flush a replacement before publishing it. A Path source is streamed."""
    with _directory(path.parent) as parent:
        try:
            existing = regular_size(path)
        except FileNotFoundError:
            existing = None
        if mode is None and existing is not None:
            mode = path.lstat().st_mode & 0o777
        for _ in range(100):
            name = f".{path.name}.tmp-{secrets.token_hex(8)}"
            try:
                fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                             0o600 if mode is not None else 0o666, dir_fd=parent)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(f"Cannot stage {path}")
        try:
            with os.fdopen(fd, "wb") as out:
                if isinstance(data, Path):
                    with data.open("rb") as source:
                        while chunk := source.read(1024 * 1024):
                            out.write(chunk)
                else:
                    out.write(data)
                out.flush()
                if mode is not None:
                    os.fchmod(fd, mode)
                os.fsync(fd)

            def commit():
                nonlocal name
                os.replace(name, path.name, src_dir_fd=parent, dst_dir_fd=parent)
                name = None
                os.fsync(parent)

            yield commit
        finally:
            if name is not None:
                os.unlink(name, dir_fd=parent)


def atomic_write(path, data, mode=None):
    with _stage(path, data, mode) as commit:
        commit()


@contextmanager
def _with_backup(workspace, path, expected, prior=_UNCHECKED):
    """Keep the old backup inode until the new save or deletion succeeds."""

    _require_inside(workspace, path)
    if is_diff_path(workspace, path) or not path.exists():
        yield None
        return
    if expected is None:
        raise Conflict(f"{path} appeared on disk")
    regular_size(path)
    dest = diff_path(workspace, path)
    with _stage(dest, path, path.stat().st_mode & 0o777) as commit:
        verify(path, expected)
        verify(dest, prior)
        # Only rename the backup. No writes through either link.
        with _directory(dest.parent) as parent:
            rollback = f".rollback-{secrets.token_hex(12)}"
            try:
                os.link(dest.name, rollback, src_dir_fd=parent, dst_dir_fd=parent,
                        follow_symlinks=False)
            except FileNotFoundError:
                rollback = None
            except OSError as exc:
                if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.EMLINK):
                    raise
                # Some imported workspaces do not support hard links.
                atomic_write(dest.parent / rollback, dest, dest.stat().st_mode & 0o777)
            try:
                commit()
                try:
                    yield dest
                except OSError:
                    # A failed directory sync can occur after the live rename.
                    # In that case the new backup is already the correct one.
                    if rollback and expected is not _UNCHECKED and version(path) == expected:
                        retained, rollback = rollback, None
                        os.replace(retained, dest.name, src_dir_fd=parent, dst_dir_fd=parent)
                        os.fsync(parent)
                    raise
            finally:
                if rollback:
                    os.unlink(rollback, dir_fd=parent)


def backup(workspace, path):
    with _with_backup(workspace, path, version(path)) as dest:
        return dest


def save_with_backup(workspace, path, data, *, expected=_UNCHECKED, prior=_UNCHECKED):
    check_size(len(data))
    _require_inside(workspace, path)
    if expected is _UNCHECKED:
        expected = version(path)
    with _stage(path, data) as commit:
        with _with_backup(workspace, path, expected, prior):
            verify(path, expected)
            commit()


def delete_with_backup(workspace, path, *, expected=_UNCHECKED):
    _require_inside(workspace, path.parent)
    if expected is _UNCHECKED:
        expected = version(path)
    if path.is_symlink():
        verify(path, expected)
        path.unlink()
        return None
    with _with_backup(workspace, path, expected) as dest:
        verify(path, expected)
        path.unlink()
        return dest


def _journal(workspace):
    key = digest(os.fsencode(workspace.resolve()))
    return config.DATA / "recovery" / (key + ".swap")


@contextmanager
def _swap_lock(workspace):
    # Recovery must never race an in-progress swap in another instance.
    with _directory(workspace) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _clear_journal(journal):
    with _directory(journal.parent) as parent:
        os.unlink(journal.name, dir_fd=parent)
        os.fsync(parent)


def recover(workspace):
    if not _journal(workspace).exists():
        return False
    with _swap_lock(workspace):
        return _recover(workspace)


def _recover(workspace):
    """Roll back a half swap. Never overwrite a later external edit."""
    journal = _journal(workspace)
    if not journal.exists():
        return False
    raw = read_bounded(journal, MAX_WRITE_BYTES + 65536)
    header, original = raw.split(b"\n", 1)
    rel, before, prior, after, final = json.loads(header)
    path = workspace / rel
    dest = diff_path(workspace, path)
    if digest(original) != before:
        raise OSError(f"Damaged recovery copy: {journal}")
    state = version(path), version(dest)
    if state == (after, final) or state == (before, prior):
        pass  # Both writes landed, or neither did.
    elif state == (after, prior):
        atomic_write(path, original)
    else:
        raise Conflict(f"Files changed during recovery. Original retained in {journal}")
    _clear_journal(journal)
    return True


def switch_versions(workspace, path, previous_text, current_text, *,
                    expected=_UNCHECKED, prior=_UNCHECKED):
    with _swap_lock(workspace):
        return _switch(workspace, path, previous_text, current_text, expected, prior)


def _switch(workspace, path, previous_text, current_text, expected, prior):
    dest = diff_path(workspace, path)
    journal = _journal(workspace)
    if journal.exists():
        raise OSError("Pending recovery. Reopen this project before reverting.")
    left, right = previous_text.encode(), current_text.encode()
    check_size(len(left))
    check_size(len(right))
    original = read_bounded(path)
    before = digest(original)
    old = version(dest)
    if expected is not _UNCHECKED and before != expected:
        raise Conflict(f"{path} changed on disk")
    if prior is not _UNCHECKED and old != prior:
        raise Conflict(f"{dest} changed on disk")
    header = [str(path.relative_to(workspace)), before, old, digest(left), digest(right)]
    with _stage(path, left) as first, _stage(dest, right) as second:
        atomic_write(journal, json.dumps(header).encode() + b"\n" + original, 0o600)
        try:
            verify(path, before)
            verify(dest, old)
        except OSError:
            journal.unlink()  # Neither file has been published.
            raise
        try:
            first()
            verify(dest, old)
            second()
        except OSError:
            _recover(workspace)
            raise
        _clear_journal(journal)
    return dest
