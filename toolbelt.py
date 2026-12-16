#!/usr/bin/env python3
"""Toolbelt: a lean terminal coding harness.

Projects screen: create, open, delete. Chat screen: one project's conversation,
with the side panel (system specs, context, tokens) and the thinking control.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

from rich.markup import escape
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen, Screen
from textual.widgets import (Button, Checkbox, Collapsible, DirectoryTree, Footer, Header, Input, Label,
                             ListItem, ListView, LoadingIndicator, Markdown, Static, TextArea)

import config
import diffstore
import logmem
import projects
import storage
import tools
from editor import DiffScreen, EditorScreen, FileAction
from panel import SidePanel, k
from settings import ContextSettings
from provider import THINK_LEVELS, Provider

THINK_CYCLE = [None] + THINK_LEVELS          # None = auto: send nothing
THINK_COLORS = {None: "dim", "off": "dim", "low": "cyan", "medium": "magenta", "high": "bold magenta"}


# --- widgets and modals ---------------------------------------------------------------

class ChatInput(TextArea):
    """Multi-line input. Enter sends; ctrl+j / shift+enter insert a newline."""

    class Send(TextArea.Changed):
        pass

    def _box(self):
        try:
            return self.screen.query_one("#messages", VerticalScroll)
        except NoMatches:
            return None

    async def _on_key(self, event) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Send(self))
            return
        if event.key in ("ctrl+j", "shift+enter"):
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        if event.key in ("pageup", "pagedown") and (box := self._box()) is not None:
            event.stop()
            event.prevent_default()
            (box.scroll_page_up if event.key == "pageup" else box.scroll_page_down)(animate=False)
            return
        if event.key in ("up", "down") and not self.text and (box := self._box()) is not None:
            event.stop()
            event.prevent_default()
            box.scroll_relative(y=-3 if event.key == "up" else 3, animate=False)
            return
        await super()._on_key(event)


class NewProject(ModalScreen):
    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box"):
            yield Label("New project", classes="modal-title")
            yield Input(placeholder="name", id="np-name")
            yield Input(placeholder="workspace dir (blank = inside the project)", id="np-ws")
            yield Label("enter to create, esc to cancel", classes="dim")

    def on_mount(self) -> None:
        self.query_one("#np-name", Input).focus()

    @on(Input.Submitted)
    def _submit(self, event: Input.Submitted) -> None:
        if event.input.id == "np-name":
            self.query_one("#np-ws", Input).focus()
            return
        name = self.query_one("#np-name", Input).value.strip()
        if name:
            self.dismiss((name, self.query_one("#np-ws", Input).value.strip()))

    def on_key(self, event) -> None:
        if event.key == "escape":
            event.stop()
            self.dismiss(None)


class ImportProject(ModalScreen):
    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False),
                Binding("ctrl+enter", "import", "Import", show=False)]

    def compose(self) -> ComposeResult:
        home = str(Path.home())
        with Vertical(id="import-box"):
            yield Label("Import directory", classes="modal-title")
            yield Input(value=home, placeholder="directory to import", id="import-path")
            yield FileTree(home, id="import-tree")
            with Horizontal(id="import-btns"):
                yield Button("Import", id="import-go", variant="primary")
                yield Button("Cancel", id="import-cancel")
            yield Label("select a directory, then Import or ctrl+enter · esc cancels",
                        classes="dim")

    def on_mount(self) -> None:
        self.query_one("#import-tree", DirectoryTree).focus()

    @on(DirectoryTree.DirectorySelected)
    def _selected(self, event: DirectoryTree.DirectorySelected) -> None:
        self.query_one("#import-path", Input).value = str(event.path)

    @on(Input.Submitted, "#import-path")
    def _submitted(self, event: Input.Submitted) -> None:
        self.action_import()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "import-go":
            self.action_import()
        else:
            self.action_cancel()

    def action_import(self) -> None:
        path = self.query_one("#import-path", Input).value.strip()
        if path:
            self.dismiss(path)

    def action_cancel(self) -> None:
        self.dismiss(None)


class Confirm(ModalScreen):
    AUTO_FOCUS = "#c-no"
    BINDINGS = [Binding("y", "yes", show=False), Binding("n,escape", "no", show=False)]

    def __init__(self, question: str):
        super().__init__()
        self.question = question

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-box"):
            yield Label(self.question, id="confirm-q")
            with Horizontal(id="confirm-btns"):
                yield Button("Yes", id="c-yes", variant="error")
                yield Button("No", id="c-no", variant="primary")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "c-yes")

    def action_yes(self) -> None:
        self.dismiss(True)

    def action_no(self) -> None:
        self.dismiss(False)


# --- projects screen --------------------------------------------------------------------

class StorageScreen(ModalScreen):
    BINDINGS = [Binding("escape", "back", "Back")]
    DEFAULT_CSS = """
    StorageScreen { align: center middle; }
    StorageScreen > Vertical { width: 64; height: auto; max-height: 100%;
        overflow-y: auto; padding: 0 2; background: $surface; border: round $primary; }
    StorageScreen Horizontal { height: 3; }
    StorageScreen Button { width: 1fr; min-width: 10; }
    StorageScreen #usage { margin: 1 0; }
    """

    def __init__(self, project):
        super().__init__()
        self.project = project
        self.running = False

    def compose(self):
        with Vertical():
            name = self.project.name if self.project else "Toolbelt"
            yield Static(f"Storage · {name}", markup=False, classes="modal-title")
            yield Static("Calculating sizes…", id="usage", markup=False)
            if self.project:
                with Horizontal():
                    yield Button("Archive logs", id="compress")
                    yield Button("Compact index", id="compact")
                    yield Button("Clean spills", id="spills")
            with Horizontal():
                yield Button("Refresh", id="sizes")
                yield Button("Empty trash", id="trash", variant="error")
                yield Button("Back", id="back")
            yield Static("", id="maintenance-status", markup=False)

    def on_mount(self):
        self.maintain("sizes")

    def action_back(self):
        if not self.running:
            self.dismiss()

    def on_button_pressed(self, event):
        action = event.button.id
        if self.running:
            return
        if action == "back":
            self.action_back()
        elif action == "trash":
            try:
                reviewed = storage.trash_items()
            except OSError as exc:
                self.notify(str(exc), severity="error")
                return
            if not reviewed:
                self.notify("No trashed projects to remove.")
                return
            self.app.push_screen(Confirm(f"Permanently delete {len(reviewed)} trashed projects "
                                         "and their local workspaces?"),
                                 lambda yes: self.maintain(action, reviewed) if yes else None)
        elif action == "spills":
            self.app.push_screen(Confirm("Delete unreferenced legacy tool outputs for this project?"),
                                 lambda yes: self.maintain(action) if yes else None)
        else:
            self.maintain(action)

    @work(exclusive=True)
    async def maintain(self, action, reviewed=None):
        self.running = True
        status = self.query_one("#maintenance-status", Static)
        status.update("Working…")
        try:
            message = ""
            if action == "trash":
                message = await asyncio.to_thread(storage.empty_trash, reviewed)
            elif action != "sizes":
                message = await asyncio.to_thread(storage.maintain, self.project, action)
            report = await asyncio.to_thread(storage.report, self.project)
            self.query_one("#usage", Static).update(report)
            status.update(message)
        except Exception as exc:
            status.update(f"Storage operation failed: {exc}")
        finally:
            self.running = False


class ProjectsScreen(Screen):
    BINDINGS = [Binding("n", "new", "New"), Binding("i", "import", "Import"),
                Binding("s", "storage", "Storage"), Binding("d,delete", "delete", "Delete"),
                Binding("r", "refresh", "Refresh"), Binding("q", "app.quit", "Quit")]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True, icon="•")
        yield Static("", id="pj-status")
        yield ListView(id="pj-list")
        yield Footer()

    def on_mount(self) -> None:
        self.sub_title = "projects"
        self.action_refresh()

    def on_screen_resume(self) -> None:
        self.action_refresh()

    def action_refresh(self) -> None:
        lv = self.query_one("#pj-list", ListView)
        lv.clear()
        errors = []
        try:
            self._items = projects.list_projects(errors)
        except OSError as exc:
            self._items = []
            errors.append(str(exc))
        if errors:
            self.notify(f"Could not load {len(errors)} project(s). {errors[0]}", severity="error", timeout=12)
        for p in self._items:
            d = p.data
            upd = (d.get("updated") or "")[:16].replace("T", " ")
            ctx = d.get("context_tokens") or 0
            lv.append(ListItem(Static(
                f"[b]{escape(p.name)}[/b]  [dim]{escape(upd)}   ctx {k(ctx)}   "
                f"{len(d.get('messages') or [])} msgs   {escape(str(p.workspace))}[/dim]")))
        status = self.query_one("#pj-status", Static)
        status.update("[dim]enter open · n new · i import · s storage · d delete · q quit[/dim]" if self._items
                      else "No projects yet. Press [b]n[/b] to create one or [b]i[/b] to import a directory.")
        if self._items:
            self.call_after_refresh(setattr, lv, "index", 0)
        lv.focus()

    def _selected(self):
        lv = self.query_one("#pj-list", ListView)
        if lv.index is None or not (0 <= lv.index < len(self._items)):
            return None
        return self._items[lv.index]

    @on(ListView.Selected)
    def _open(self, event: ListView.Selected) -> None:
        p = self._selected()
        if p is not None:
            self.app.open_project(p)

    def action_new(self) -> None:
        def made(result):
            if not result:
                return
            try:
                p = projects.create(*result)
            except Exception as exc:
                self.notify(f"Could not create: {exc}", severity="error", timeout=8)
                return
            self.app.open_project(p)
        self.app.push_screen(NewProject(), made)

    def action_import(self) -> None:
        def imported(path):
            if not path:
                return
            try:
                p = projects.import_dir(path)
            except Exception as exc:
                self.notify(f"Could not import: {exc}", severity="error", timeout=8)
                return
            if self.app.open_project(p):
                self.app.notify(f"Imported {p.name} from {p.workspace}")
        self.app.push_screen(ImportProject(), imported)

    def action_storage(self):
        self.app.push_screen(StorageScreen(self._selected()))

    def action_delete(self) -> None:
        p = self._selected()
        if p is None:
            return

        def go(yes):
            if yes:
                try:
                    dest = projects.delete(p)
                    self.notify(f"Moved to {dest}")
                except Exception as exc:
                    self.notify(f"Delete failed: {exc}", severity="error")
                self.action_refresh()
        self.app.push_screen(Confirm(f"Delete project '{p.name}'?\n(moved to data/trash)"), go)


class FileTree(DirectoryTree):
    # emoji icons render as tofu boxes without an emoji font; use plain glyphs
    ICON_NODE = "▸ "
    ICON_NODE_EXPANDED = "▾ "
    ICON_FILE = "  "

    def __init__(self, *args, show_hidden: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.show_hidden = show_hidden

    def filter_paths(self, paths):
        if self.show_hidden:
            return paths
        return [path for path in paths if not path.name.startswith(".")]


# --- chat screen ---------------------------------------------------------------------------

class ChatScreen(Screen):
    BINDINGS = [
        Binding("escape", "back", "Projects"),
        # priority: TextArea binds F6 (select line) and would swallow it
        Binding("f3", "cycle_model", "Model", priority=True),
        Binding("f6", "cycle_thinking", "Think", priority=True),
        Binding("f8", "context_settings", "Limits", priority=True),
        Binding("f7", "toggle_reasoning", "Show thinking", priority=True),
        Binding("ctrl+b", "toggle_files", "Files", priority=True),
        Binding("ctrl+t", "toggle_panel", "Stats", priority=True),
    ]

    def __init__(self, project: projects.Project):
        super().__init__()
        self.project = project
        self.busy = False
        self.show_reasoning = bool(project.data.get("show_reasoning", False))
        self.show_files = bool(project.data.get("show_files", True))
        self.show_stats = bool(project.data.get("show_stats", False))
        self.show_hidden_files = bool(project.data.get("show_hidden_files", False))
        self._thinking_panes: list[Collapsible] = []
        self._turn_worker = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True, icon="•")
        with Horizontal(id="chat-body"):
            with Vertical(id="files", classes="" if self.show_files else "collapsed"):
                yield Static("files", classes="pane-title")
                yield Static(str(self.project.workspace), id="files-path", markup=False)
                yield Checkbox("Show hidden", value=self.show_hidden_files, id="show-hidden")
                yield FileTree(self.project.workspace, id="file-tree",
                               show_hidden=self.show_hidden_files)
            yield VerticalScroll(id="messages")
            yield SidePanel(self, id="side", classes="" if self.show_stats else "collapsed")
        yield ChatInput(id="chat-input")
        with Horizontal(id="footer-bar"):
            yield Footer()
            yield Static("", id="think-badge")
            yield Static("", id="ctx-badge")

    def on_mount(self) -> None:
        box = self.query_one("#messages", VerticalScroll)
        for m in self.project.messages:
            box.mount(self._bubble(m["role"], m["text"]))
        box.scroll_end(animate=False)
        self.refresh_badges()
        self.query_one("#chat-input", ChatInput).focus()

    @on(Checkbox.Changed, "#show-hidden")
    def _show_hidden_changed(self, event: Checkbox.Changed) -> None:
        if self.show_hidden_files == event.value:
            return
        self.show_hidden_files = event.value
        self.project.data["show_hidden_files"] = event.value
        self.app.save_project()
        tree = self.query_one("#file-tree", FileTree)
        tree.show_hidden = event.value
        tree.reload()

    @on(DirectoryTree.FileSelected, "#file-tree")
    def _file_selected(self, event: DirectoryTree.FileSelected) -> None:
        if self.busy:
            self.notify("Turn in progress", severity="warning")
            return
        path = Path(event.path)

        def chosen(action):
            if action in ("edit", "diff"):
                screen = EditorScreen if action == "edit" else DiffScreen
                try:
                    self.app.push_screen(screen(path, self.project.workspace))
                except (OSError, ValueError, UnicodeDecodeError) as exc:
                    self.notify(f"Cannot open {path.name}: {exc}", severity="error", timeout=8)
            elif action == "delete":
                try:
                    reviewed = diffstore.version(path)
                except OSError as exc:
                    self.notify(f"Cannot check file: {exc}", severity="error")
                    return
                def go(yes):
                    if not yes:
                        return
                    try:
                        backup = diffstore.delete_with_backup(self.project.workspace, path, expected=reviewed)
                    except OSError as exc:
                        self.notify(f"Delete failed: {exc}", severity="error", timeout=8)
                        return
                    self.query_one("#file-tree", FileTree).reload()
                    self.notify(f"Deleted {path.name}" +
                                (f" (previous version in {backup})" if backup else ""))
                self.app.push_screen(Confirm(f"Delete '{path.name}'?"), go)

        self.app.push_screen(FileAction(path, self.project.workspace), chosen)

    # display helpers
    def _bubble(self, role: str, text: str):
        if role == "tool":
            w = Static(text, markup=False)
            w.add_class("tool")
            return w
        md = Markdown(text)
        md.add_class("user" if role == "user" else "assistant")
        return md

    def add_bubble(self, role: str, text: str) -> None:
        box = self.query_one("#messages", VerticalScroll)
        box.mount(self._bubble(role, text))
        box.scroll_end(animate=False)

    def action_context_settings(self):
        if self.busy:
            self.notify("Wait for the turn to finish before changing limits.")
            return
        self.app.push_screen(ContextSettings(), lambda _: self.refresh_badges())

    def refresh_badges(self) -> None:
        prov = self.app.provider
        model = prov.model_for(self.project) if prov else "?"
        self.sub_title = f"{self.project.name}  ({model or 'no model'})" + ("  [working…]" if self.busy else "")
        level = self.project.data.get("thinking")
        c = THINK_COLORS.get(level, "dim")
        try:
            self.query_one("#think-badge", Static).update(f"[{c}]think:{level or 'auto'}[/{c}]")
            window = prov.limits_for(self.project).total if prov else 0
            used = self.project.data.get("context_tokens") or 0
            pct = used / window if window else 0
            col = "red" if pct >= 0.8 else "yellow" if pct >= 0.6 else "dim"
            self.query_one("#ctx-badge", Static).update(
                f"[{col}]{k(used)}/{k(window)} ctx[/{col}]" if used else "[dim]ctx –[/dim]")
            side = self.query_one("#side", SidePanel)
            side.refresh_project()
            side.refresh_graph()
        except NoMatches:
            pass

    # actions
    def action_back(self) -> None:
        if self.busy and self._turn_worker is not None:
            self._turn_worker.cancel()
            self.notify("Interrupting the turn…")
            return
        self.app.close_project()

    def action_toggle_files(self) -> None:
        self.show_files = not self.show_files
        self.project.data["show_files"] = self.show_files
        self.app.save_project()
        self.query_one("#files", Vertical).toggle_class("collapsed")
        if self.show_files:
            self.query_one("#file-tree", FileTree).reload()

    def action_toggle_panel(self) -> None:
        self.show_stats = not self.show_stats
        self.project.data["show_stats"] = self.show_stats
        self.app.save_project()
        side = self.query_one("#side", SidePanel)
        side.toggle_class("collapsed")
        if self.show_stats:
            side.refresh_all(force=True)

    def action_toggle_reasoning(self) -> None:
        self.show_reasoning = not self.show_reasoning
        self.project.data["show_reasoning"] = self.show_reasoning
        self.app.save_project()
        for pane in self._thinking_panes:
            pane.collapsed = not self.show_reasoning
        self.notify(f"Thinking pane: {'expanded' if self.show_reasoning else 'collapsed'}")

    def action_cycle_thinking(self) -> None:
        if self.busy:
            self.notify("Turn in progress", severity="warning")
            return
        cur = self.project.data.get("thinking")
        new = THINK_CYCLE[(THINK_CYCLE.index(cur) + 1) % len(THINK_CYCLE)] if cur in THINK_CYCLE else None
        self.project.data["thinking"] = new
        self.app.provider and setattr(self.app.provider, "think_rejected", False)
        self.app.save_project()
        self.refresh_badges()
        self.notify(f"Thinking: {new or 'auto'}")

    def action_cycle_model(self) -> None:
        prov = self.app.provider
        if self.busy or prov is None or not prov.models:
            self.notify("No model list from the server" if not self.busy else "Turn in progress",
                        severity="warning")
            return
        cur = prov.model_for(self.project)
        i = prov.models.index(cur) if cur in prov.models else -1
        self.project.data["model"] = prov.models[(i + 1) % len(prov.models)]
        self.app.save_project()
        self.refresh_badges()
        self.notify(f"Model: {self.project.data['model']}")

    # sending
    @on(ChatInput.Send)
    def _send(self, event) -> None:
        inp = self.query_one("#chat-input", ChatInput)
        text = inp.text.strip()
        if not text:
            return
        if self.busy:
            self.notify("Still working on the last message (esc interrupts)")
            return
        inp.text = ""
        self.project.add_message("user", text)
        self.add_bubble("user", text)
        self._turn_worker = self.run_turn(text)

    @work(exclusive=True, group="turn")
    async def run_turn(self, text: str) -> None:
        app = self.app
        self.busy = True
        app.tool_ctx.tree_changed = app.tool_ctx.backup_changed = False
        self.refresh_badges()
        box = self.query_one("#messages", VerticalScroll)
        thinking_text = Static("", markup=False)
        thinking_text.add_class("reasoning")
        thinking = Collapsible(thinking_text, title="Thinking",
                               collapsed=not self.show_reasoning)
        thinking.add_class("thinking-pane")
        thinking.display = False
        self._thinking_panes.append(thinking)
        live = Markdown("*…*")
        live.add_class("assistant")
        box.mount(thinking)
        box.mount(live)
        box.scroll_end(animate=False)
        screen = self
        last = [0.0, 0.0]
        tool_rows = []

        class UI:
            def on_text(self, full):
                now = time.monotonic()
                if now - last[0] > 0.05:
                    last[0] = now
                    live.update(full)
                    box.scroll_end(animate=False)

            def on_reasoning(self, full):
                thinking.display = True
                now = time.monotonic()
                if now - last[1] > 0.1:
                    last[1] = now
                    thinking_text.update(full)
                    box.scroll_end(animate=False)

            def on_tool(self, name, summary):
                # Live activity only: kept UI turns are chat, tools are in the logs.
                label = Static(f"⚙ {name}  {summary}", markup=False)
                label.add_class("tool")
                spinner = LoadingIndicator()
                spinner.add_class("tool-spinner")
                row = Horizontal(label, spinner)
                row.add_class("tool-row")
                tool_rows.append((label, spinner))
                box.mount(row, before=live)
                box.scroll_end(animate=False)

            def on_warning(self, message):
                screen.notify(message, severity="warning", timeout=10)

            def on_tool_done(self, name):
                if tool_rows:
                    label, spinner = tool_rows.pop(0)
                    spinner.remove()
                    label.update(str(label.render()).replace("⚙", "✓", 1))

            def on_trim(self, rep):
                screen.notify(f"Context trimmed: moved {rep['dropped_msgs']} older messages to the "
                              f"logs (~{k(rep['before'])} → ~{k(rep['after'])} tokens)", timeout=8)

            def on_usage(self):
                screen.refresh_badges()

        try:
            async with app.turn_lock:
                if app.provider is None:
                    await app.connect()
                if app.provider is None:
                    reply, status = f"**Error:** cannot reach the inference server: {app.connect_error}", "error"
                else:
                    if not app.provider.models:
                        try:
                            await app.provider.refresh_models()
                        except Exception as exc:
                            config.log(f"models refresh failed: {exc}")
                    reply, status = await app.provider.run_turn(
                        self.project, text, app.tool_ctx, UI(), defer_save=True)
            if not thinking_text.render():
                thinking.remove()
                if thinking in self._thinking_panes:
                    self._thinking_panes.remove(thinking)
            live.remove()
            self.project.add_message("assistant", reply)
            self.app.save_project()
            self.add_bubble("assistant", reply)
        finally:
            self.busy = False
            self._turn_worker = None
            self.refresh_badges()
            try:
                ctx = app.tool_ctx
                if self.show_files and ctx and (ctx.tree_changed or (self.show_hidden_files and ctx.backup_changed)):
                    self.query_one("#file-tree", FileTree).reload()
            except NoMatches:
                pass
            app.index_in_background()


# --- app ---------------------------------------------------------------------------------

class Toolbelt(App):
    TITLE = "toolbelt"
    BINDINGS = [Binding("ctrl+q", "quit", "Quit", show=False)]
    CSS = """
    #pj-status { padding: 1 2; }
    #pj-list { border: round $primary; margin: 0 1; }
    #chat-body { height: 1fr; }
    #files { width: 34; border-right: solid $primary; }
    #files.collapsed { display: none; }
    #files .pane-title { color: $accent; text-style: bold; padding: 0 1; margin-top: 1; }
    #files-path { color: $text-muted; padding: 0 1; }
    #show-hidden { height: 1; padding: 0 1; }
    #file-tree { height: 1fr; }
    #messages { width: 1fr; border: round $primary; padding: 0 1; }
    #chat-input { height: 5; border: round $secondary; }
    Markdown.user { margin: 1 0 0 8; padding: 0 1; background: $boost; border-left: thick $success; }
    Markdown.assistant { margin: 1 8 0 0; padding: 0 1; border-left: thick $primary; }
    Static.tool { color: $text-muted; margin: 0 1 0 2; width: auto; }
    Horizontal.tool-row { height: 1; margin: 0 8 0 0; }
    LoadingIndicator.tool-spinner { width: 3; height: 1; }
    Collapsible.thinking-pane { margin: 1 8 0 2; }
    Static.reasoning { color: $text-muted; text-style: italic; }
    #footer-bar { dock: bottom; height: 1; }
    #footer-bar Footer { dock: none; width: 1fr; }
    #think-badge { width: 16; padding: 0 1; content-align: center middle; }
    #ctx-badge { width: 18; padding: 0 1; content-align: right middle; }
    NewProject, ImportProject, Confirm, FileAction { align: center middle; }
    #file-action-box, #confirm-box {
        width: 40; max-width: 100%; height: auto; padding: 1;
        border: round $primary; background: $surface;
    }
    #file-actions, #confirm-btns, #diff-actions { height: 1; align-horizontal: center; }
    #file-actions Button, #confirm-btns Button, .editor-bar Button, #diff-revert {
        width: 8; min-width: 0; height: 1; border: none !important;
    }
    #file-diff, #file-cancel, #file-delete { margin-left: 1; }
    .editor-bar { height: 1; }
    .editor-path { width: 1fr; padding: 0 1; text-style: bold; text-wrap: nowrap; text-overflow: ellipsis; }
    .editor-bar Button { margin: 0 1 0 0; }
    #editor-text { height: 1fr; border: round $primary; }
    #diff-docs { height: 1fr; }
    .diff-doc { width: 1fr; }
    #diff-left, #diff-right { height: 1fr; border: round $primary; }
    #diff-revert { width: 24; text-style: bold; }
    #modal-box { width: 70; height: auto; padding: 1 2; border: round $primary; background: $surface; }
    #modal-box Input { margin: 1 0 0 0; }
    #import-box { width: 90; height: 80%; padding: 1 2; border: round $primary; background: $surface; }
    #import-path { margin: 1 0; }
    #import-tree { height: 1fr; border: round $secondary; }
    #import-btns { height: auto; align-horizontal: center; margin-top: 1; }
    #import-btns Button { margin: 0 2; }
    .modal-title { text-style: bold; }
    .dim { color: $text-muted; margin-top: 1; }
    #confirm-box { width: 36; border: round $warning; }
    #file-action-box .modal-title, #confirm-q { width: 1fr; text-align: center; text-style: bold; margin-bottom: 1; }
    #confirm-btns Button { margin: 0 1; }
    """

    def __init__(self):
        super().__init__()
        self.provider: Provider | None = None
        self.connect_error = ""
        self.turn_lock = asyncio.Lock()
        self.project: projects.Project | None = None
        self.store: logmem.LogStore | None = None
        self.tool_ctx: tools.ToolContext | None = None

    async def on_mount(self) -> None:
        self.push_screen(ProjectsScreen())
        self.run_worker(tools.cleanup_snapshots, thread=True, group="snapshot-cleanup")
        await self.connect()

    async def connect(self) -> None:
        self.connect_error = ""
        try:
            self.provider = Provider()
        except Exception as exc:
            self.provider = None
            self.connect_error = f"{type(exc).__name__}: {exc}"
        if self.provider is not None:
            try:
                await self.provider.refresh_models()
            except Exception as exc:    # keep the provider; the next turn retries /models
                self.connect_error = f"{type(exc).__name__}: {exc}"
        if self.connect_error:
            config.log(f"connect: {self.connect_error}")
            self.notify(f"Inference server: {self.connect_error}\n(config: {config.CONFIG_PATH})",
                        severity="warning", timeout=10)

    # project hotswap
    def open_project(self, p: projects.Project) -> bool:
        if self.project is not None:
            self.notify("Close the current project before opening another.", severity="warning")
            return False
        store = None
        try:
            restored = p.open()
        except (OSError, ValueError, RuntimeError) as exc:
            self.notify(f"Cannot open {p.name}: {exc}", severity="error", timeout=12)
            return False
        try:
            if diffstore.recover(p.workspace):
                self.notify("Recovered an interrupted file swap")
            try:
                store = logmem.LogStore(p.logs_dir, p.index_path)
            except Exception as exc:
                self.notify(f"Log search unavailable: {exc}", severity="error", timeout=10)
            ctx = tools.ToolContext(workspace=p.workspace, write_roots=p.write_roots(),
                                    store=store, project_root=p.root)
            screen = ChatScreen(p)
            self.project, self.store, self.tool_ctx = p, store, ctx
            self.push_screen(screen)
        except Exception as exc:
            self.project = self.store = self.tool_ctx = None
            p.release()
            if store is not None:
                store.close()
            self.notify(f"Cannot initialize {p.name}: {exc}", severity="error", timeout=12)
            return False
        if restored:
            self.notify(f"Recovered chat from {restored}. Review settings and recent entries before continuing.",
                        severity="warning", timeout=12)
        self.index_in_background()
        return True

    def save_project(self) -> bool:
        if self.project is None:
            return True
        try:
            self.project.save()
            return True
        except (OSError, ValueError) as exc:
            config.log(f"project save failed: {exc}")
            self.notify(f"Save failed: {exc}. Changes remain in memory. Check storage and permissions.",
                        severity="error", timeout=12)
            return False

    def close_project(self) -> None:
        if not self.save_project():
            return
        self.close_store()
        if self.project is not None:
            self.project.release()
        self.project = None
        self.tool_ctx = None
        self.pop_screen()

    def close_store(self) -> None:
        if self.store is not None:
            try:
                self.store.close()
            except Exception as exc:
                config.log(f"Log index close failed: {exc}")
            self.store = None

    @work(thread=True, exclusive=True, group="index")
    def index_in_background(self) -> None:
        store = self.store
        if store is None:
            return
        try:
            try:
                archived = store.maintain()
                if archived:
                    config.log(f"Archived {archived} daily logs")
            except Exception as exc:
                config.log(f"Archive maintenance failed: {exc}")
            n = store.index()
            if n:
                config.log(f"indexed {n} new log chunks")
        except Exception as exc:
            config.log(f"index failed: {type(exc).__name__}: {exc}")

    async def on_unmount(self) -> None:
        try:
            self.save_project()
            self.close_store()
        finally:
            if self.project is not None:
                self.project.release()
        if self.provider is not None:
            await self.provider.aclose()


def main() -> int:
    try:
        config.load()
    except config.ConfigError as exc:
        print(f"toolbelt: {exc}", file=sys.stderr)
        return 1
    config.DATA.mkdir(parents=True, exist_ok=True)
    Toolbelt().run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
