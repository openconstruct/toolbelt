import asyncio
import os
from pathlib import Path

import pytest
from textual.widgets import Button, TextArea

import diffstore as ds
import editor
import toolbelt
import tools


@pytest.fixture
def pair(project):
    root = project.workspace
    current = root / "a"
    current.write_text("before")
    current.chmod(0o750)
    ds.save_with_backup(root, current, b"after")
    return root, current, ds.diff_path(root, current)


def fail_replace(monkeypatch, count, error):
    replace = os.replace

    def injected(src, dest, **kwargs):
        nonlocal count
        if dest == "a":
            count -= 1
            if count == 0:
                raise error
        return replace(src, dest, **kwargs)

    monkeypatch.setattr(os, "replace", injected)


def test_failed_revert_rolls_back(pair, monkeypatch):
    root, current, previous = pair
    fail_replace(monkeypatch, 2, OSError("disk full"))
    with pytest.raises(OSError, match="disk full"):
        ds.switch_versions(root, current, "before", "after")
    assert current.read_text() == "after"
    assert previous.read_text() == "before"
    assert not ds.recover(root)


@pytest.mark.parametrize("external", [True, False])
def test_interrupted_revert(pair, monkeypatch, external):
    root, current, previous = pair
    fail_replace(monkeypatch, 2, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        ds.switch_versions(root, current, "edited left", "edited right")
    assert current.read_text() == "edited left"
    if external:
        current.write_text("external")
        with pytest.raises(ds.Conflict):
            ds.recover(root)
        assert current.read_text() == "external"
        assert ds._journal(root).exists()
    else:
        assert ds.recover(root)
        assert current.read_text() == "after"
        assert previous.read_text() == "before"
        assert not ds.recover(root)


def test_permissions_and_backup_failure(pair, monkeypatch):
    root, current, previous = pair
    assert current.stat().st_mode & 0o777 == previous.stat().st_mode & 0o777 == 0o750
    fail_replace(monkeypatch, 1, OSError("disk full"))
    with pytest.raises(OSError):
        ds.save_with_backup(root, current, b"third")
    assert current.read_text() == "after"
    assert previous.read_text() == "before"


@pytest.mark.parametrize("level", [".diff", ".diff/pkg", ".diff/pkg/a"])
def test_redirected_backups(project, tmp_path, level):
    root = project.workspace
    target = root / "pkg/a"
    target.parent.mkdir()
    target.write_text("keep")
    redirect = root / level
    redirect.parent.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    redirect.symlink_to(outside)
    with pytest.raises(OSError):
        ds.save_with_backup(root, target, b"replacement")
    with pytest.raises(OSError):
        ds.delete_with_backup(root, target)
    assert target.read_text() == "keep"
    assert not list(outside.iterdir())


def test_stale_delete_and_revert(pair):
    root, current, previous = pair
    expected, prior = ds.version(current), ds.version(previous)
    previous.write_text("external")
    with pytest.raises(ds.Conflict):
        ds.switch_versions(root, current, "before", "after", expected=expected, prior=prior)
    current.write_text("more")
    with pytest.raises(ds.Conflict):
        ds.delete_with_backup(root, current, expected=expected)
    assert current.read_text() == "more"
    assert previous.read_text() == "external"


def test_size_checks(project, monkeypatch):
    ctx = tools.ToolContext(project.workspace, project.write_roots())
    tools.fs_write(ctx, "a", "a" * 5001)
    with pytest.raises(ValueError, match="too large"):
        tools.fs_edit(ctx, "a", "a", "é" * 500, True)
    p = project.workspace / "a"
    assert p.stat().st_size == 5001
    with p.open("wb") as f:
        f.truncate(ds.MAX_WRITE_BYTES + 1)

    def unexpected(*args, **kwargs):
        pytest.fail("read oversized file")

    monkeypatch.setattr(Path, "open", unexpected)
    with pytest.raises(ValueError):
        tools.fs_append(ctx, "a", "!")
    with pytest.raises(ValueError):
        editor.read_text(p)
    with pytest.raises(ValueError):
        tools.fs_write(ctx, "a", "x")


def test_bash_coverage(pair, monkeypatch):
    root, current, previous = pair
    ctx = tools.ToolContext(root, [root])
    assert tools._bash_may_mutate("sed -n --in-place s/a/b/p a")
    assert tools._bash_may_mutate("find . -fprintf out %p")
    assert tools._capture_bash_changes(ctx, None)
    monkeypatch.setattr(tools, "_SNAPSHOT_MAX_FILE", 1)
    assert "oversized" in tools._capture_bash_changes(ctx, tools._snapshot_workspace(ctx))[0]
    monkeypatch.setattr(tools, "_SNAPSHOT_MAX_FILE", 100)
    snapshot = tools._snapshot_workspace(ctx)
    current.write_text("changed")
    previous.unlink()
    previous.symlink_to(current)
    assert "failed" in tools._capture_bash_changes(ctx, snapshot)[0]
    assert current.read_text() == "changed"


def test_editor_conflicts_and_empty_revert(pair):
    root, current, previous = pair
    app = toolbelt.Toolbelt()

    async def run():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = editor.EditorScreen(current, root)
            app.push_screen(screen)
            await pilot.pause()
            area = screen.query_one("#editor-text", TextArea)
            area.text = "local"
            current.write_text("external")
            screen.action_save()
            await pilot.pause()
            assert isinstance(app.screen, editor.FileConflict)
            await pilot.click("#compare")
            assert app.screen.query_one("#compare-files").display
            current.write_text("again")
            await pilot.click("#overwrite")
            await pilot.pause()
            assert isinstance(app.screen, editor.FileConflict)
            assert current.read_text() == "again"
            await pilot.click("#reload")
            await pilot.pause()
            assert area.text == "again"
            area.text = "mine"
            current.write_text("another change")
            screen.action_save()
            await pilot.pause()
            await pilot.click("#overwrite")
            await pilot.pause()
            assert current.read_text() == "mine"
            assert previous.read_text() == "another change"
            previous.write_text("")
            diff = editor.DiffScreen(current, root)
            app.push_screen(diff)
            await pilot.pause()
            assert not diff.query_one("#diff-revert", Button).disabled
            await pilot.click("#diff-revert")
            assert current.read_text() == ""
            assert previous.read_text() == "mine"
            previous.write_text("new backup")
            diff._save("right")
            await pilot.pause()
            assert isinstance(app.screen, editor.FileConflict)
            await pilot.click("#cancel")
            assert previous.read_text() == "new backup"

    asyncio.run(run())


def test_failed_final_save_keeps_previous_backup(pair, monkeypatch):
    root, current, previous = pair
    fail_replace(monkeypatch, 2, OSError("rename failed"))
    with pytest.raises(OSError, match="rename failed"):
        ds.save_with_backup(root, current, b"third")
    assert current.read_text() == "after"
    assert previous.read_text() == "before"
    assert list(previous.parent.iterdir()) == [previous]
