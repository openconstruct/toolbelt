"""Resolve project overrides against the selected model on each request."""

import re

import context

PROFILES = {"auto": "Auto", "strata": "PolyStrata", "llama": "llama.cpp",
            "vllm": "vLLM", "generic": "OpenAI compatible"}
THINK_FIELDS = {"strata": "reasoning_budget_tokens", "llama": "reasoning_budget_tokens",
                "vllm": "thinking_token_budget"}
FIELDS = {
    "total": "Total context", "prompt": "Prompt maximum", "chat": "Previous chat",
    "response": "Response incl. thinking", "reserve": "Reply space reserved",
    "margin": "Safety margin", "thinking": "Thinking maximum",
    "answer": "Visible answer", "tool_call": "Arguments per call",
    "tool_result": "Result per call", "batch": "All results per reply",
    "calls": "Calls per reply (count)", "rounds": "Tool rounds (count)",
    "trim_at": "Trim trigger (%)", "keep_turns": "Keep turns after trim",
    "older": "Older result after trim", "cpt": "Characters per token",
}
API_FIELDS = {"api_total": "Context field", "api_thinking": "Thinking field",
              "api_response": "Response field"}
# Defaults for a 32K window. Smaller and larger windows scale automatically.
TOOLS = {"Read": 3000, "Grep": 1500, "Glob": 750, "Bash": 2000,
         "Write": 1024, "Edit": 1024, "Append": 1024, "WebFetch": 2500,
         "WebSearch": 1500, "log_read": 3000, "log_search": 1500,
         "log_dates": 750, "date_search": 1500}
RESULTS = {"result_" + name: name for name in TOOLS}


def detect(row, server=""):
    """Identify the server by metadata, not the model's name or family."""
    tag = " ".join(str(row.get(k, "")) for k in ("owned_by", "service", "backend"))
    tag = (tag + " " + server).lower()
    if "strata" in tag:
        return "strata"
    if "vllm" in tag:
        return "vllm"
    if "llamacpp" in tag or "llama.cpp" in tag or "llama-server" in tag:
        return "llama"
    meta = row.get("meta")
    if (isinstance(meta, dict) and meta.get("n_ctx") and "status" in row
            and "architecture" in row and all(k in row for k in
            ("max_model_len", "context_length", "max_context_length"))):
        return "strata"
    return "generic"


def advertised(row):
    params = row.get("supported_parameters")
    if not isinstance(params, list):
        return {}
    fields = {}
    for kind, candidates in (("api_thinking", ("reasoning_budget_tokens", "thinking_token_budget",
                                               "thinking_budget_tokens", "thinking_budget")),
                             ("api_total", ("context_length", "n_ctx", "num_ctx", "context_window")),
                             ("api_response", ("max_completion_tokens", "max_tokens"))):
        for name in candidates:
            if name in params:
                fields[kind] = name
                break
    return fields


def parse(raw):
    """Blank entries inherit defaults. Reject ambiguous or reserved API paths."""
    values = {}
    for key, label in {**FIELDS, **RESULTS, **API_FIELDS}.items():
        value = raw.get(key, "")
        if value == "":
            continue
        if key in API_FIELDS:
            if (not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*){0,3}", value)
                    or value.split(".")[0] in {"messages", "model", "tools", "stream", "stream_options",
                                               "reasoning_effort", "enable_thinking"}
                    or value == "chat_template_kwargs"
                    or value.startswith(("chat_template_kwargs.enable_thinking",
                                         "chat_template_kwargs.reasoning_effort"))):
                raise ValueError(f"{label} needs a request field name or dotted path.")
            values[key] = value
            continue
        if key == "cpt":
            try:
                value = float(value)
            except (ValueError, TypeError, OverflowError):
                value = 0
            if not 1 <= value <= 12:
                raise ValueError("Characters per token must be between 1 and 12.")
        else:
            digits = str(value)
            if not re.fullmatch("[0-9]{1,10}", digits):
                raise ValueError(f"{label} needs a whole number.")
            value = int(value)
            minimum = 0 if key in ("margin", "chat") else 1
            if key in RESULTS or key in ("tool_result", "batch"):
                minimum = 128
            maximum = 100 if key == "trim_at" else 2**31 - 1
            if not minimum <= value <= maximum:
                raise ValueError(f"{label} must be between {minimum} and {maximum:,}.")
        values[key] = value
    profile = raw.get("profile", "auto")
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError("Unknown API profile.")
    if profile != "auto":
        values["profile"] = profile
    return values


def saved(data):
    raw = data.get("context_limits")
    if not isinstance(raw, dict):
        return {}
    try:
        return parse(raw)
    except ValueError:
        return {}


class Limits:
    def __init__(self, values, window=None, detected="generic", advertised_fields=None,
                 cpt=context.CHARS_PER_TOKEN, rounds=200):
        self.values = values
        self.detected = detected
        self.profile = values.get("profile", detected)
        self.reported = window
        fields = {"api_response": "max_tokens", "api_thinking": THINK_FIELDS.get(self.profile, ""),
                  "api_total": ""}
        if "profile" not in values:
            fields.update(advertised_fields or {})
        self.fields = {k: values.get(k, v) for k, v in fields.items()}
        self.cpt = values.get("cpt", cpt)
        total = values.get("total", window or context.DEFAULT_WINDOW)
        if window and not self.fields["api_total"]:
            total = min(total, window)
        self.total = total
        self.margin = values.get("margin", 64)
        self.response = min(values.get("response", max(16384, total // 2)), max(1, total - self.margin))
        self.reserve = min(values.get("reserve", min(1024, max(1, total // 4))), self.response)
        self.prompt = min(values.get("prompt", total), total - self.margin - self.reserve)
        self.chat = min(values.get("chat", max(0, self.prompt // 2)), max(0, self.prompt))
        self.trim_at = values.get("trim_at", int(context.TRIM_AT * 100))
        self.keep_turns = values.get("keep_turns", context.KEEP_TURNS)
        self.rounds = values.get("rounds", rounds)
        self.older = values.get("older", max(1, int(context.OLD_TOOL_OUTPUT_MAX / self.cpt)))
        self.thinking = min(values.get("thinking", self.response), self.response)
        self.answer = min(values.get("answer", self.response), self.response)
        self.tool_call = min(values.get("tool_call", self.response), self.response)
        self.batch = min(values.get("batch", max(512, total // 4)), max(128, self.prompt))
        self.calls = min(values.get("calls", 128), self.batch // 128)
        self.tool_result = min(values.get("tool_result", max(256, min(8192, total // 8))), self.batch)

    def validate(self, overhead=0):
        if self.values.get("total", 0) > self.total:
            raise ValueError("Total exceeds the advertised window. Set a supported API context field to override.")
        if self.prompt <= overhead:
            raise ValueError(f"Leave more than {overhead:,} prompt tokens for instructions and tools.")
        for key in ("response", "prompt", "reserve", "chat", "thinking", "answer",
                    "tool_call", "tool_result", "batch", "calls"):
            if self.values.get(key, 0) > getattr(self, key):
                raise ValueError(f"{FIELDS[key]} exceeds its available limit of {getattr(self, key):,}.")
        for key, tool in RESULTS.items():
            if self.values.get(key, 0) > self.tool_result:
                raise ValueError(f"{tool} exceeds the per-result limit of {self.tool_result:,}.")
        self.validate_fields()

    def validate_fields(self):
        paths = [p for p in self.fields.values() if p]
        if any((b + ".").startswith(a + ".") for i, a in enumerate(paths)
               for j, b in enumerate(paths) if i != j):
            raise ValueError("API field paths must be distinct and cannot contain one another.")

    def result_tokens(self, name):
        auto = max(128, TOOLS.get(name, 2000) * self.total // 32768)
        return min(self.tool_result, self.values.get("result_" + name, auto))

    def apply_api(self, request, maximum, level):
        settings = {"api_response": maximum}
        if "total" in self.values:
            settings["api_total"] = self.total
        if "thinking" in self.values and level != "off":
            settings["api_thinking"] = min(self.thinking, maximum)
        for key, value in settings.items():
            path = self.fields[key]
            if not path:
                continue
            target = request
            *parents, field = path.split(".")
            for parent in parents:
                target = target.setdefault(parent, {})
            target[field] = value
        return request
