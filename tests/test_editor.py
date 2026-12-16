import asyncio

import pytest
from textual.widgets import Button, Checkbox, DirectoryTree, TextArea

import diffstore
import editor
import toolbelt
import tools


def test_diffstore_keeps_one_version_back(tmp_path):
    path = tmp_path / "pkg" / "a.py"
    path.parent.mkdir()
    path.write_text("x = 0\n")
    diffstore.save_with_backup(tmp_path, path, b"x = 1\n")
    assert (tmp_path / ".diff" / "pkg" / "a.py").read_text() == "x = 0\n"
    diffstore.save_with_backup(tmp_path, path, b"x = 2\n")
    assert (tmp_path / ".diff" / "pkg" / "a.py").read_text() == "x = 1\n"
    diffstore.switch_versions(tmp_path, path, "x = 1\n", "x = 2\n")
    assert path.read_text() == "x = 1\n"
    assert (tmp_path / ".diff" / "pkg" / "a.py").read_text() == "x = 2\n"
    diffstore.delete_with_backup(tmp_path, path)
    assert not path.exists()
    assert (tmp_path / ".diff" / "pkg" / "a.py").read_text() == "x = 1\n"


def test_write_edit_and_bash_feed_diff(project):
    ctx = tools.ToolContext(workspace=project.workspace, write_roots=project.write_roots())
    path = project.workspace / "a.py"
    path.write_text("x = 0\n")
    assert "x = 0" in asyncio.run(tools.dispatch(ctx, "Read", {"path": "a.py"}))
    assert "Edited" in asyncio.run(tools.dispatch(
        ctx, "Edit", {"path": "a.py", "old": "x = 0", "new": "x = 1"}))
    assert (project.workspace / ".diff" / "a.py").read_text() == "x = 0\n"
    out = asyncio.run(tools.dispatch(
        ctx, "Bash", {"command": "printf 'x = 2\\n' > a.py && rm -f gone.py"}))
    assert "exit" not in out
    assert path.read_text() == "x = 2\n"
    assert (project.workspace / ".diff" / "a.py").read_text() == "x = 1\n"


def test_bash_snapshot_only_for_mutating_commands(project, monkeypatch):
    ctx = tools.ToolContext(workspace=project.workspace, write_roots=project.write_roots())
    calls = []
    monkeypatch.setattr(tools, "_snapshot_workspace", lambda ctx: calls.append(1))
    assert tools.bash(ctx, "echo hi") == "hi"
    assert tools.bash(ctx, "ls && git status") is not None
    assert calls == []
    tools.bash(ctx, "printf 'x = 1\\n' > a.py")
    assert calls == [1]
    assert not tools._bash_may_mutate("grep -r needle . | head")
    assert tools._bash_may_mutate("find . -delete")
    assert tools._bash_may_mutate("python3 script.py")


def test_file_popup_editor_diff_revert_and_delete(project):
    code = project.workspace / "code.py"
    code.write_text("x = 1\n")
    previous = project.workspace / ".diff" / "code.py"
    previous.parent.mkdir()
    previous.write_text("x = 0\n")
    app = toolbelt.Toolbelt()

    async def go():
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            app.open_project(project)
            await pilot.pause()
            scr = app.screen
            assert isinstance(scr, toolbelt.ChatScreen)
            assert not scr.query_one("#show-hidden", Checkbox).value
            tree = scr.query_one("#file-tree", toolbelt.FileTree)
            assert [p.name for p in tree.filter_paths(
                [project.workspace / ".diff", project.workspace / "code.py"])] == ["code.py"]

            scr._file_selected(DirectoryTree.FileSelected(None, code))
            await pilot.pause()
            assert isinstance(app.screen, editor.FileAction)
            assert [str(b.label) for b in app.screen.query(Button)] == [
                "Edit", "Diff", "Cancel", "Delete"]
            buttons = list(app.screen.query(Button))
            assert len({b.region.y for b in buttons}) == 1
            assert all(b.region.height == 1 and b.region.width == 8 for b in buttons)
            await pilot.click("#file-edit")
            await pilot.pause()
            assert isinstance(app.screen, editor.EditorScreen)
            area = app.screen.query_one("#editor-text", TextArea)
            assert area.language == "python"
            area.text = "x = 2\n"
            await pilot.pause()
            assert all(b.region.height == 1 and b.region.width == 8 for b in app.screen.query(Button))
            assert app.screen.query_one("#editor-save", Button).variant == "warning"
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert code.read_text() == "x = 2\n"
            assert previous.read_text() == "x = 1\n"
            assert app.screen.query_one("#editor-save", Button).variant == "success"
            await pilot.click("#editor-exit")
            await pilot.pause()
            assert app.screen is scr

            scr._file_selected(DirectoryTree.FileSelected(None, code))
            await pilot.pause()
            await pilot.click("#file-diff")
            await pilot.pause()
            assert isinstance(app.screen, editor.DiffScreen)
            assert app.screen.query_one("#diff-left", TextArea).text == "x = 1\n"
            assert app.screen.query_one("#diff-right", TextArea).text == "x = 2\n"
            assert app.screen.query_one("#diff-left", editor.DiffTextArea).changed_lines == {0}
            assert app.screen.query_one("#diff-right", editor.DiffTextArea).changed_lines == {0}
            assert all(b.region.height == 1 for b in app.screen.query(Button))
            assert app.screen.query_one("#diff-revert").region.width == 24
            await pilot.click("#diff-revert")
            await pilot.pause()
            assert code.read_text() == "x = 1\n"
            assert previous.read_text() == "x = 2\n"
            await pilot.click("#diff-exit")
            await pilot.pause()
            assert app.screen is scr

            scr._file_selected(DirectoryTree.FileSelected(None, code))
            await pilot.pause()
            await pilot.click("#file-delete")
            await pilot.pause()
            assert isinstance(app.screen, toolbelt.Confirm)
            assert all(b.region.height == 1 and b.region.width == 8 for b in app.screen.query(Button))
            await pilot.click("#c-yes")
            await pilot.pause()
            assert not code.exists()
            assert previous.read_text() == "x = 1\n"

    asyncio.run(go())


def test_diff_revert_disabled_on_empty_and_scrolls_sync(project):
    code = project.workspace / "long.py"
    code.write_text("\n".join(f"x = {i}" for i in range(100)) + "\n")
    app = toolbelt.Toolbelt()

    async def go():
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            app.open_project(project)
            await pilot.pause()
            app.push_screen(editor.DiffScreen(code, project.workspace))
            await pilot.pause()
            assert app.screen.query_one("#diff-revert", Button).disabled
            left = app.screen.query_one("#diff-left", editor.DiffTextArea)
            right = app.screen.query_one("#diff-right", editor.DiffTextArea)
            right.scroll_to(y=20, animate=False)
            await pilot.pause(0.15)
            assert left.scroll_y == right.scroll_y == 20

    asyncio.run(go())


def test_links_leading_outside_the_workspace(tmp_path):
    ws, out = tmp_path / "ws", tmp_path / "out"
    ws.mkdir()
    out.mkdir()
    (out / "f").write_text("keep")
    (ws / "link").symlink_to(out / "f")
    (ws / "dir").symlink_to(out)
    for path in (ws / "link", ws / "dir" / "f"):
        with pytest.raises(OSError, match="outside the workspace"):
            diffstore.save_with_backup(ws, path, b"new")
    with pytest.raises(OSError, match="outside the workspace"):
        diffstore.delete_with_backup(ws, ws / "dir" / "f")
    assert diffstore.delete_with_backup(ws, ws / "link") is None
    assert not (ws / "link").is_symlink() and (out / "f").read_text() == "keep"
