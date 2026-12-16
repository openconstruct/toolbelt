import errno
import os
from pathlib import Path

import pytest

import config
import diffstore
import tools


@pytest.fixture
def ctx(project, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path / "state")
    monkeypatch.setattr(tools, "_snapshot_roots", lambda: (config.DATA / ".snapshots",))
    return tools.ToolContext(project.workspace, project.write_roots(), project_root=project.root)


def test_single_walk_keeps_masks_in_skipped_dirs(ctx, monkeypatch):
    root = ctx.workspace
    secret = root / "node_modules" / "deep" / ".env.local"
    secret.parent.mkdir(parents=True)
    secret.write_text("hidden")
    (root / "a").write_text("text")
    walks = []
    walk = os.walk

    def counted(path, **kw):
        walks.append(path)
        return walk(path, **kw)

    def sandbox(*args, **kw):
        assert secret in kw["mask"]
        return ["true"]

    monkeypatch.setattr(os, "walk", counted)
    monkeypatch.setattr(tools.sandbox, "bwrap_argv", sandbox)
    assert tools.bash(ctx, "touch a") == "(no output)"
    assert walks == [ctx.project_root]
    assert ctx.tree_changed
    assert not list((config.DATA / ".snapshots").iterdir())


@pytest.mark.parametrize("fallback", [True, False])
def test_independent_snapshots_preserve_restored_mtime_and_deletions(ctx, monkeypatch, fallback):
    path = ctx.workspace / "a"
    path.write_bytes(b"abc")
    path.chmod(0o751)
    before = path.stat()
    removed = ctx.workspace / "removed"
    removed.write_bytes(b"keep")
    same = ctx.workspace / "same"
    same.write_bytes(b"same")
    if fallback:
        def unsupported(*args):
            raise OSError(errno.EXDEV, "different filesystem")
        monkeypatch.setattr(tools.fcntl, "ioctl", unsupported)
    snapshot = tools._snapshot_workspace(ctx)
    assert not snapshot.error
    staging = snapshot.staging
    assert not (staging / "a").samefile(path)
    path.write_bytes(b"xyz")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    removed.unlink()
    same.write_bytes(b"same")
    assert (staging / "a").read_bytes() == b"abc"
    assert not tools._capture_bash_changes(ctx, snapshot)
    assert not staging.exists()
    backup = ctx.workspace / ".diff"
    assert (backup / "a").read_bytes() == b"abc"
    assert (backup / "a").stat().st_mode & 0o777 == 0o751
    assert (backup / "removed").read_bytes() == b"keep"
    assert not (backup / "same").exists()


def test_stable_metadata_avoids_open_and_hash(ctx, monkeypatch):
    path = ctx.workspace / "a"
    path.write_bytes(b"hello")
    snapshot = tools._snapshot_workspace(ctx)
    snapshot.started += 5_000_000_000
    info = path.stat()
    if info.st_ctime_ns % 1_000_000 == 0:
        snapshot.close()
        pytest.skip("coarse timestamps must be compared")

    def fail(*args, **kwargs):
        pytest.fail("unchanged stable file was read again")

    monkeypatch.setattr(Path, "open", fail)
    monkeypatch.setattr(tools, "_file_hash", fail)
    monkeypatch.setattr(diffstore, "version", fail)
    assert not tools._capture_bash_changes(ctx, snapshot)


def test_cleanup_preserves_active_staging_and_unrelated_files(ctx, tmp_path):
    active = tools._snapshot_workspace(ctx)
    abandoned = tools._snapshot_workspace(ctx)
    os.close(abandoned.lock)  # simulate process exit
    other = active.staging.parent / "other"
    other.mkdir()
    link = other.parent / ("bash-" + "a" * 32)
    link.symlink_to(other)
    try:
        tools.cleanup_snapshots()
        assert active.staging.is_dir() and other.is_dir() and link.is_symlink()
        assert not abandoned.staging.exists()
    finally:
        active.close()


def test_snapshot_failure_keeps_masks_and_closes_staging(ctx, monkeypatch):
    (ctx.workspace / "big").write_bytes(b"large")
    secret = ctx.workspace / ".env"
    secret.write_bytes(b"hidden")
    monkeypatch.setattr(tools, "_SNAPSHOT_MAX_TOTAL", 1)
    snap = tools._snapshot_workspace(ctx)
    assert secret in snap.env and not snap.staging
    assert "size limit" in tools._capture_bash_changes(ctx, snap)[0]
    assert not list((config.DATA / ".snapshots").iterdir())


def test_project_cleanup_and_noop_save(project, monkeypatch):
    temp = project.root / (".project.json.tmp-" + "1" * 16)
    temp.write_bytes(b"old")
    user = project.workspace / temp.name
    user.write_bytes(b"keep")
    link = project.root / (".project.backup.json.tmp-" + "2" * 16)
    link.symlink_to(user)
    project.open()
    try:
        assert not temp.exists() and link.is_symlink() and user.read_bytes() == b"keep"
        calls = []
        write = diffstore.atomic_write

        def record(path, *args):
            calls.append(path.name)
            write(path, *args)

        monkeypatch.setattr(diffstore, "atomic_write", record)
        project.save()
        assert not calls
        project.data["show_stats"] = True
        project.save()
        project.save()
        assert calls == ["project.json", "project.backup.json"]
        (project.root / "project.backup.json").unlink()
        project.save()
        assert (project.root / "project.backup.json").is_file()
    finally:
        project.release()
