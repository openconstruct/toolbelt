import asyncio

import pytest
from textual.widgets import Collapsible, LoadingIndicator, Markdown

import projects
import toolbelt
from fake_server import FakeServer, text_reply, tool_reply


@pytest.fixture
def app(project, monkeypatch):
    srv = FakeServer([
        tool_reply("Bash", {"command": "echo hi"}),
        text_reply("All done.", reasoning="secret plan"),
        text_reply("Second project answer."),
    ])
    a = toolbelt.Toolbelt()

    async def connect():
        a.provider = toolbelt.Provider()
        srv.install(a.provider)
        a.provider.models, a.provider.windows = ["m1"], {"m1": 65536}
    monkeypatch.setattr(a, "connect", connect)
    a.fake = srv
    return a


async def _wait(pilot, cond, timeout=10):
    for _ in range(int(timeout / 0.05)):
        if cond():
            return
        await pilot.pause(0.05)
    raise AssertionError("condition not reached")


def test_full_flow(app, project):
    async def go():
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, toolbelt.ProjectsScreen)
            await pilot.press("enter")                       # open the fixture project
            await _wait(pilot, lambda: isinstance(app.screen, toolbelt.ChatScreen))
            scr = app.screen
            assert not scr.query_one("#files").has_class("collapsed")
            assert scr.query_one("#side").has_class("collapsed")
            scr.query_one("#chat-input").text = "run echo"
            await pilot.press("enter")
            await _wait(pilot, lambda: not scr.busy and len(scr.project.messages) >= 2)
            texts = [m["text"] for m in scr.project.messages]
            assert texts[0] == "run echo" and texts[-1] == "All done."
            assert not any(t.startswith("⚙ Bash") for t in texts)   # kept UI turns are chat only
            panes = list(scr.query(Collapsible))
            assert len(panes) == 1 and panes[0].collapsed
            assert not list(scr.query(LoadingIndicator))   # spinner stopped with the tool
            assert any(isinstance(w, Markdown) for w in scr.query("Markdown.assistant"))
            await pilot.press("f6")
            assert scr.project.data["thinking"] == "off"
            assert "think:off" in str(scr.query_one("#think-badge").render())
            await pilot.press("ctrl+b")
            assert scr.query_one("#files").has_class("collapsed")
            await pilot.press("ctrl+t")
            assert not scr.query_one("#side").has_class("collapsed")

            await pilot.press("escape")                      # back to projects: store closed
            await _wait(pilot, lambda: isinstance(app.screen, toolbelt.ProjectsScreen))
            assert app.store is None and app.project is None

            other = projects.create("Second")
            app.screen.action_refresh()
            app.open_project(other)                          # hotswap
            await _wait(pilot, lambda: isinstance(app.screen, toolbelt.ChatScreen))
            assert app.store.logs_dir == other.logs_dir
            assert app.tool_ctx.workspace == other.workspace
            await asyncio.to_thread(app.store.index)
            assert not app.store.search("run echo") or all(
                "run echo" not in h["text"] for h in app.store.search("run echo"))
    asyncio.run(go())


def test_new_project_modal(app):
    async def go():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("n")
            await _wait(pilot, lambda: isinstance(app.screen, toolbelt.NewProject))
            await pilot.press(*"Fresh one")
            await pilot.press("enter", "enter")
            await _wait(pilot, lambda: isinstance(app.screen, toolbelt.ChatScreen))
            assert app.project.name == "Fresh one" and app.project.workspace.is_dir()
    asyncio.run(go())


def test_import_project_modal(app, tmp_path):
    repo = tmp_path / "imported-repo"
    repo.mkdir()

    async def go():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("i")
            await _wait(pilot, lambda: isinstance(app.screen, toolbelt.ImportProject))
            app.screen.query_one("#import-path").value = str(repo)
            await pilot.press("ctrl+enter")
            await _wait(pilot, lambda: isinstance(app.screen, toolbelt.ChatScreen))
            assert app.project.name == "imported-repo"
            assert app.project.workspace == repo.resolve()
    asyncio.run(go())
