"""Fullscreen file editor and split diff screens."""

from __future__ import annotations

import difflib
from pathlib import Path

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.geometry import Size
from textual.screen import ModalScreen, Screen
from rich.style import Style
from textual.strip import Strip
from textual.widgets import Button, Label, Static, TextArea

import diffstore

MAX_EDIT_BYTES = diffstore.MAX_WRITE_BYTES
_LANGUAGES = {
    ".py": "python", ".js": "javascript", ".mjs": "javascript", ".ts": "javascript",
    ".tsx": "javascript", ".sh": "bash", ".bash": "bash", ".md": "markdown",
    ".json": "json", ".toml": "toml", ".yaml": "yaml", ".yml": "yaml",
    ".html": "html", ".htm": "html", ".css": "css", ".xml": "xml",
    ".rs": "rust", ".go": "go", ".java": "java", ".sql": "sql",
}


def language_for(path: Path) -> str | None:
    return _LANGUAGES.get(path.suffix.lower())


def read_text(path: Path) -> str:
    data = diffstore.read_bounded(path, MAX_EDIT_BYTES)
    if b"\0" in data:
        raise ValueError("file looks binary")
    return data.decode("utf-8")


def _editor(text: str, path: Path, editor_id: str) -> TextArea:
    return TextArea(text, language=language_for(path), id=editor_id,
                    show_line_numbers=True, tab_behavior="indent", soft_wrap=False)


class DiffTextArea(TextArea):
    """Editable diff side with red/green line backgrounds."""

    def __init__(self, *args, diff_background: str, **kwargs):
        self.diff_background = diff_background
        self.changed_lines: set[int] = set()
        self.min_virtual_height = 1
        super().__init__(*args, **kwargs)

    def _rewrap_and_refresh_virtual_size(self) -> None:
        super()._rewrap_and_refresh_virtual_size()
        if self.virtual_size.height < self.min_virtual_height:
            self.virtual_size = Size(self.virtual_size.width, self.min_virtual_height)

    def render_line(self, y: int) -> Strip:
        strip = super().render_line(y)
        line = int(self.scroll_offset.y) + y
        if line in self.changed_lines:
            return strip.apply_style(Style(bgcolor=self.diff_background))
        return strip


def _diff_editor(text: str, path: Path, editor_id: str, background: str) -> DiffTextArea:
    return DiffTextArea(text, language=language_for(path), id=editor_id,
                        show_line_numbers=True, tab_behavior="indent", soft_wrap=False,
                        diff_background=background)


class FileAction(ModalScreen):
    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]

    def __init__(self, path: Path, workspace: Path):
        super().__init__()
        self.path = path
        self.workspace = workspace

    def compose(self) -> ComposeResult:
        try:
            label = str(self.path.relative_to(self.workspace))
        except ValueError:
            label = str(self.path)
        with Vertical(id="file-action-box"):
            yield Label(label, classes="modal-title")
            with Horizontal(id="file-actions"):
                yield Button("Edit", id="file-edit", variant="primary")
                yield Button("Diff", id="file-diff")
                yield Button("Cancel", id="file-cancel")
                yield Button("Delete", id="file-delete", variant="error")

    def on_mount(self) -> None:
        self.query_one("#file-edit", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        action = event.button.id.removeprefix("file-")
        self.dismiss(None if action == "cancel" else action)

    def action_cancel(self) -> None:
        self.dismiss(None)


class FileConflict(ModalScreen):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]
    DEFAULT_CSS = """
    FileConflict { align: center middle; }
    FileConflict > Vertical { width: 94%; height: auto; max-height: 95%;
        padding: 1; background: $surface; border: round $warning; }
    FileConflict Horizontal { height: auto; }
    FileConflict #compare-files { height: 60vh; }
    FileConflict TextArea { width: 1fr; }
    FileConflict Button { min-width: 10; height: 1; border: none !important; margin-right: 1; }
    """

    def __init__(self, path, local, disk):
        super().__init__()
        self.path, self.local, self.disk = path, local, disk

    def compose(self):
        with Vertical():
            yield Static(f"{self.path} changed on disk. Reload discards your edits. "
                         "Overwrite replaces the disk version.", markup=False)
            yield Static("Your buffer (left)     •     Disk (right)" if self.disk is not None
                         else "File deleted on disk. Overwrite will recreate it.")
            with Horizontal(id="compare-files"):
                yield TextArea(self.local, read_only=True)
                yield TextArea(self.disk or "", read_only=True)
            with Horizontal():
                yield Button("Compare", id="compare")
                yield Button("Reload", id="reload", disabled=self.disk is None)
                yield Button("Overwrite", id="overwrite", variant="error")
                yield Button("Cancel", id="cancel")

    def on_mount(self):
        self.query_one("#compare-files").display = False
        self.query_one("#cancel").focus()

    def on_button_pressed(self, event):
        if event.button.id == "compare":
            self.query_one("#compare-files").display = True
        else:
            self.dismiss(event.button.id)

    def action_cancel(self):
        self.dismiss("cancel")


def _resolve_conflict(screen, path, area, reload, retry):
    try:
        disk = read_text(path)
    except FileNotFoundError:
        disk = None
    except (OSError, ValueError) as exc:
        screen.notify(f"Cannot review changed file: {exc}", severity="error")
        return
    reviewed = diffstore.digest(disk.encode()) if disk is not None else None

    def chosen(action):
        if action == "reload":
            reload(disk)
            area.text = disk
        elif action == "overwrite":
            retry(reviewed)

    screen.app.push_screen(FileConflict(path, area.text, disk), chosen)


class EditorScreen(Screen):
    BINDINGS = [Binding("ctrl+s", "save", "Save", priority=True),
                Binding("escape", "exit", "Exit", priority=True)]

    def __init__(self, path: Path, workspace: Path):
        super().__init__()
        self.path = path
        self.workspace = workspace
        diffstore._require_inside(workspace, path)
        self.saved_text = read_text(path)

    @property
    def dirty(self) -> bool:
        return self.query_one("#editor-text", TextArea).text != self.saved_text

    def compose(self) -> ComposeResult:
        with Horizontal(classes="editor-bar"):
            yield Static(str(self.path), classes="editor-path", markup=False)
            yield Button("Save", id="editor-save", variant="success")
            yield Button("Exit", id="editor-exit")
        yield _editor(self.saved_text, self.path, "editor-text")

    def on_mount(self) -> None:
        self.query_one("#editor-text", TextArea).focus()
        self._refresh_save()

    def _refresh_save(self) -> None:
        button = self.query_one("#editor-save", Button)
        dirty = self.dirty
        button.variant = "warning" if dirty else "success"
        button.label = "Save •" if dirty else "Save"

    @on(TextArea.Changed, "#editor-text")
    def _changed(self, event: TextArea.Changed) -> None:
        self._refresh_save()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "editor-save":
            self.action_save()
        elif event.button.id == "editor-exit":
            self.action_exit()

    def action_save(self) -> None:
        self._save(diffstore.digest(self.saved_text.encode()))

    def _save(self, expected):
        area = self.query_one("#editor-text", TextArea)
        text = area.text
        try:
            diffstore.save_with_backup(self.workspace, self.path, text.encode(), expected=expected)
        except diffstore.Conflict:
            _resolve_conflict(self, self.path, area,
                              lambda disk: setattr(self, "saved_text", disk), self._save)
            return
        except (OSError, ValueError) as exc:
            self.notify(f"Save failed: {exc}", severity="error", timeout=8)
            return
        self.saved_text = text
        self._refresh_save()
        self.notify(f"Saved {self.path.name}")

    def action_exit(self) -> None:
        if not self.dirty:
            self.app.pop_screen()
            return
        from toolbelt import Confirm

        def go(yes):
            if yes:
                self.app.pop_screen()
        self.app.push_screen(Confirm("Exit without saving changes?"), go)


class DiffScreen(Screen):
    BINDINGS = [Binding("ctrl+s", "save_focused", "Save", priority=True),
                Binding("escape", "exit", "Exit", priority=True)]

    def __init__(self, path: Path, workspace: Path):
        super().__init__()
        self.path = path
        self.workspace = workspace
        self.previous_path = diffstore.diff_path(workspace, path)
        self.has_previous = self.previous_path.exists()
        self.saved_previous = read_text(self.previous_path) if self.has_previous else ""
        self.saved_current = read_text(path)
        self._last_scroll = {"left": (0, 0), "right": (0, 0)}

    def compose(self) -> ComposeResult:
        with Horizontal(id="diff-docs"):
            with Vertical(classes="diff-doc"):
                with Horizontal(classes="editor-bar"):
                    yield Static(f"previous · {self.previous_path}", classes="editor-path",
                                 markup=False)
                    yield Button("Save", id="diff-save-left", variant="success")
                yield _diff_editor(self.saved_previous, self.path, "diff-left", "#5a1f1f")
            with Vertical(classes="diff-doc"):
                with Horizontal(classes="editor-bar"):
                    yield Static(f"current · {self.path}", classes="editor-path", markup=False)
                    yield Button("Save", id="diff-save-right", variant="success")
                    yield Button("Exit", id="diff-exit")
                yield _diff_editor(self.saved_current, self.path, "diff-right", "#1f4d2e")
        with Horizontal(id="diff-actions"):
            yield Button("Revert — switch files", id="diff-revert", variant="error")

    def on_mount(self) -> None:
        self.query_one("#diff-right", TextArea).focus()
        self._refresh_saves()
        self._refresh_diff_highlighting()
        self.set_interval(0.05, self._sync_scroll)

    def _sync_scroll(self) -> None:
        left = self.query_one("#diff-left", DiffTextArea)
        right = self.query_one("#diff-right", DiffTextArea)
        left_pos = (left.scroll_x, left.scroll_y)
        right_pos = (right.scroll_x, right.scroll_y)
        if left_pos != self._last_scroll["left"] and left_pos != right_pos:
            right.scroll_to(x=left_pos[0], y=left_pos[1], animate=False)
        elif right_pos != self._last_scroll["right"] and right_pos != left_pos:
            left.scroll_to(x=right_pos[0], y=right_pos[1], animate=False)
        self._last_scroll = {
            "left": (left.scroll_x, left.scroll_y),
            "right": (right.scroll_x, right.scroll_y),
        }

    def _refresh_diff_highlighting(self) -> None:
        left = self.query_one("#diff-left", DiffTextArea)
        right = self.query_one("#diff-right", DiffTextArea)
        matcher = difflib.SequenceMatcher(
            None, left.text.splitlines(), right.text.splitlines(), autojunk=False)
        left.changed_lines = set()
        right.changed_lines = set()
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag in ("delete", "replace"):
                left.changed_lines.update(range(i1, i2))
            if tag in ("insert", "replace"):
                right.changed_lines.update(range(j1, j2))
        height = max(len(left.text.splitlines()), len(right.text.splitlines()), 1)
        for area in (left, right):
            area.min_virtual_height = height
            area._rewrap_and_refresh_virtual_size()
            area.refresh()

    def _dirty(self, side: str) -> bool:
        saved = self.saved_previous if side == "left" else self.saved_current
        return self.query_one(f"#diff-{side}", TextArea).text != saved

    def _refresh_saves(self) -> None:
        for side in ("left", "right"):
            button = self.query_one(f"#diff-save-{side}", Button)
            dirty = self._dirty(side)
            button.variant = "warning" if dirty else "success"
            button.label = "Save •" if dirty else "Save"
        self.query_one("#diff-revert", Button).disabled = not self.has_previous

    @on(TextArea.Changed)
    def _changed(self, event: TextArea.Changed) -> None:
        self._refresh_saves()
        self._refresh_diff_highlighting()

    def _versions(self):
        return {"left": diffstore.digest(self.saved_previous.encode()) if self.has_previous else None,
                "right": diffstore.digest(self.saved_current.encode())}

    def _conflict(self, versions, retry):
        for side, path in (("right", self.path), ("left", self.previous_path)):
            if side not in versions or diffstore.version(path) == versions[side]:
                continue

            def reload(text):
                if side == "left":
                    self.has_previous = True
                    self.saved_previous = text
                else:
                    self.saved_current = text

            area = self.query_one(f"#diff-{side}", TextArea)
            _resolve_conflict(self, path, area, reload,
                              lambda reviewed: retry({**versions, side: reviewed}))
            return
        self.notify("Files changed during save. Please retry.", severity="warning")

    def _save(self, side: str, versions=None) -> None:
        text = self.query_one(f"#diff-{side}", TextArea).text
        target = self.previous_path if side == "left" else self.path
        versions = versions or self._versions()
        try:
            if side == "left":
                diffstore.save_with_backup(self.workspace, target, text.encode(),
                                           expected=versions["left"])
                self.has_previous = True
            else:
                diffstore.save_with_backup(self.workspace, target, text.encode(),
                                           expected=versions["right"], prior=versions["left"])
                # Saving current refreshes .diff from the pre-save current file.
                # Refresh the left editor only if it has no unsaved edits.
                if self.previous_path.is_file():
                    self.has_previous = True
                    left_dirty = self._dirty("left")
                    self.saved_previous = read_text(self.previous_path)
                    if not left_dirty:
                        self.query_one("#diff-left", TextArea).text = self.saved_previous
        except diffstore.Conflict:
            if side == "left":
                versions = {"left": versions["left"]}
            self._conflict(versions, lambda v: self._save(side, v))
            return
        except (OSError, ValueError) as exc:
            self.notify(f"Save failed: {exc}", severity="error", timeout=8)
            return
        if side == "left":
            self.saved_previous = text
        else:
            self.saved_current = text
        self._refresh_saves()
        self.notify(f"Saved {target.name}")

    def action_save_focused(self) -> None:
        focused = self.focused
        if focused is not None and focused.id == "diff-left":
            self._save("left")
        elif focused is not None and focused.id == "diff-right":
            self._save("right")
        else:
            if self._dirty("left"):
                self._save("left")
            if self._dirty("right"):
                self._save("right")

    def _revert(self, versions=None) -> None:
        versions = versions or self._versions()
        previous = self.query_one("#diff-left", TextArea).text
        if not self.has_previous:
            self.notify("No previous version to revert to", severity="warning")
            return
        current = self.query_one("#diff-right", TextArea).text
        try:
            diffstore.switch_versions(self.workspace, self.path, previous, current,
                                      expected=versions["right"], prior=versions["left"])
        except diffstore.Conflict:
            self._conflict(versions, self._revert)
            return
        except (OSError, ValueError) as exc:
            self.notify(f"Revert failed: {exc}", severity="error", timeout=8)
            return
        self.saved_previous, self.saved_current = current, previous
        self.query_one("#diff-left", TextArea).text = current
        self.query_one("#diff-right", TextArea).text = previous
        self._refresh_saves()
        self._refresh_diff_highlighting()
        self.notify("Reverted — files switched")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "diff-save-left":
            self._save("left")
        elif event.button.id == "diff-save-right":
            self._save("right")
        elif event.button.id == "diff-revert":
            self._revert()
        elif event.button.id == "diff-exit":
            self.action_exit()

    def action_exit(self) -> None:
        if not self._dirty("left") and not self._dirty("right"):
            self.app.pop_screen()
            return
        from toolbelt import Confirm

        def go(yes):
            if yes:
                self.app.pop_screen()
        self.app.push_screen(Confirm("Exit without saving changes?"), go)
