"""Project context limits editor."""
from textual import on
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Select, Static

import limits
from provider import SCHEMA_CHARS, SYSTEM_PROMPT


class ContextSettings(ModalScreen):
    BINDINGS = [Binding("ctrl+s", "save", priority=True), ("escape", "cancel", "Cancel")]
    DEFAULT_CSS = """
    ContextSettings { align: center middle; }
    ContextSettings > Vertical { width: 94; max-width: 100%; height: 96%; border: round $accent;
        background: $surface; padding: 0 1; }
    ContextSettings Horizontal { height: 3; align-vertical: middle; }
    ContextSettings Label { width: 26; }
    ContextSettings Input, ContextSettings Select { width: 1fr; }
    ContextSettings .resolved { width: 26; padding-left: 1; color: $text-muted; }
    ContextSettings .heading { color: $accent; text-style: bold; margin-top: 1; }
    ContextSettings #summary { height: 2; }
    ContextSettings #buttons { align-horizontal: right; }
    ContextSettings Button { margin-left: 1; }
    """

    def compose(self):
        self.ready_to_edit = False
        values = limits.saved(self.app.project.data)
        with Vertical():
            yield Static("Context limits  •  Blank uses Auto  •  Effective values on right", classes="heading")
            yield Static("Values are estimated tokens unless labeled. Each project saves its own overrides.")
            yield Static(id="summary", markup=False)
            with VerticalScroll():
                with Horizontal():
                    yield Label("Inference API")
                    yield Select([(v, k) for k, v in limits.PROFILES.items()],
                                 value=values.get("profile", "auto"), allow_blank=False, id="profile")
                    yield Static(classes="resolved", id="effective-profile")
                for group, title in [(limits.FIELDS, "Prompt and generation"),
                                     (limits.API_FIELDS, "API request fields"),
                                     (limits.RESULTS, "Per-tool results")]:
                    yield Static(title, classes="heading")
                    if group is limits.API_FIELDS:
                        yield Static("Use dotted paths for custom APIs. Only explicit context and thinking "
                                     "budgets are sent. Local thinking limits stop the stream. F6 off skips the budget.")
                    if group is limits.RESULTS:
                        yield Static("Each result shares the batch budget. Minimum 128 tokens per call.")
                    for key, label in group.items():
                        with Horizontal():
                            yield Label(label)
                            yield Input(str(values.get(key, "")), placeholder="Auto", id="limit-" + key)
                            yield Static(classes="resolved", id="effective-" + key, markup=False)
            with Horizontal(id="buttons"):
                yield Button("Reset to Auto", id="reset")
                yield Button("Cancel (Esc)", id="cancel")
                yield Button("Save (Ctrl+S)", variant="primary", id="save")

    def on_mount(self):
        self.inputs = {w.id[6:]: w for w in self.query(Input) if w.id and w.id.startswith("limit-")}
        self.outputs = {w.id[10:]: w for w in self.query(".resolved")}
        self.ready_to_edit = True
        self.review()

    @on(Input.Changed)
    @on(Select.Changed)
    def review(self):
        if not self.ready_to_edit:
            return
        summary = self.query_one("#summary", Static)
        try:
            raw = {key: w.value.strip() for key, w in self.inputs.items()}
            values = limits.parse(dict(raw, profile=self.query_one(Select).value))
            provider, project = self.app.provider, self.app.project
            policy = provider.limits_for(project, values) if provider else limits.Limits(values)
            overhead = int((provider.overhead_chars(project) if provider else
                            SCHEMA_CHARS + len(SYSTEM_PROMPT)) / policy.cpt)
            self.outputs["profile"].update(limits.PROFILES[policy.profile])
            for key in limits.FIELDS:
                self.outputs[key].update(f"{getattr(policy, key):,}")
            for key, path in policy.fields.items():
                self.outputs[key].update(path or "Local only")
            for key, name in limits.RESULTS.items():
                self.outputs[key].update(f"{policy.result_tokens(name):,}")
            policy.validate(overhead)
            window = f"{policy.reported:,}" if policy.reported else "unknown"
            summary.update(f"Detected {limits.PROFILES[policy.detected]}  •  Reported window {window}\n"
                           f"Prompt {policy.prompt:,} incl. ~{overhead:,} fixed  •  Reply up to {policy.response:,}")
        except ValueError as exc:
            summary.update(str(exc))
            return None
        return values

    @on(Button.Pressed, "#reset")
    def reset_draft(self):
        for w in self.inputs.values():
            w.value = ""
        self.query_one(Select).value = "auto"
        self.review()

    @on(Button.Pressed, "#cancel")
    def action_cancel(self):
        self.dismiss()

    @on(Button.Pressed, "#save")
    def action_save(self):
        values = self.review()
        if values is None:
            return
        data = self.app.project.data
        previous = data.pop("context_limits", None)
        if values:
            data["context_limits"] = values
        if self.app.save_project():
            self.dismiss()
        else:
            data.pop("context_limits", None)
            if previous is not None:
                data["context_limits"] = previous
