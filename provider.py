"""The one inference backend: an OpenAI-compatible endpoint from config.json.

Runs a turn: streams text and reasoning, executes tool calls in-process, loops
until the model stops calling tools, records usage, and appends every step to
the project's daily log. Talks to the endpoint with plain httpx (SSE), no SDK.
"""

from __future__ import annotations

import asyncio
import csv
import datetime as dt
import hashlib
import json
import math
import random
from collections import deque
from itertools import chain
from contextlib import aclosing

import httpx

import config
import context
import logmem
import limits
import logfiles
import tools

MAX_TOOL_ROUNDS = 200
MAX_TOKENS = 16_384        # one reply, thinking and tool calls included; a larger window gets half of itself
CUT_OFF = ("ERROR: this call was NOT run. Your reply hit its {limit:,}-token limit (thinking included) "
           "before the arguments were complete, so nothing was changed. Do not resend the same call. "
           "Work in smaller pieces: for a long file, Write a short first part, then add the rest "
           "with several Append calls, or split it into several files.")
PARTLY_SAVED = ("NOT FINISHED: your reply hit its {limit:,}-token limit (thinking included) inside this call. "
                "Everything up to the last whole line was saved. The file now ends with:\n{tail}\n"
                "Continue right after that with Append, sending only the text that is still missing, "
                "in parts of at most about 300 lines. Do not start the file again.")
BAD_ARGUMENTS = ("ERROR: this call was NOT run. Its arguments were incomplete or not a valid JSON object, "
                 "so nothing was changed. Send the call again with complete arguments.")
RATE_LIMIT_BACKOFF = (8.0, 22.0, 45.0)
CONNECTION_BACKOFF = (1.0, 4.0)
# Not the read/write timeouts: after minutes of silence, a retry only repeats the wait.
RETRY_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError,
                httpx.WriteError, httpx.RemoteProtocolError)


class LimitReached(RuntimeError):
    """A local stream guard stopped the response before any calls ran."""


class InvalidStream(RuntimeError):
    """A malformed stream cannot be trusted for partial writes."""


class APIError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status = status

SCHEMAS_JSON = json.dumps(tools.schemas(), ensure_ascii=False, indent=1)
SCHEMA_CHARS = len(SCHEMAS_JSON)
SCHEMA_HASH = hashlib.sha256(SCHEMAS_JSON.encode()).hexdigest()
THINK_LEVELS = ["off", "low", "medium", "high"]   # plus None = auto (send nothing)

SYSTEM_PROMPT = """You are a coding agent working inside one project of Toolbelt, a terminal harness.

Project: {name}
Workspace: {workspace}  (your working directory; the only place you can write)
Reads and Bash are confined to the project directory.
Today: {today}

Tools: Read, Write, Append, Edit, Glob, Grep and Bash work on files; Bash runs `bash -c` in a sandbox \
with network access. WebSearch and WebFetch reach the web. log_search, date_search, log_dates \
and log_read search this project's complete conversation history, which is kept in daily logs \
and never summarised. Completed turns keep only the user message and final assistant text in \
active context; tool calls, tool results and reasoning are trimmed out to save local-model \
context, but they are logged in full with source tags such as [tool call], [tool result], \
[websearch query] and [webfetch result]. Search those logs when you need them.

ONLY edit existing files with the Edit tool, so every change is mirrored to .diff/. Do not edit files through Bash or Write; Write is for creating new files.

Each reply has a token limit, thinking included. Break large writes into split sessions: for a \
file longer than about 300 lines, Write the first part and end the reply there, wait for the \
result, then add one part of at most about 300 lines per reply with Append until it is complete.

You have limited tokens, use them well.

Correctness, then maintainability. Delete deadweight; prefer boring, but do not specialize \
endlessly either. Consider performance, NEVER allocate or copy if not needed, do not compute \
if avoidable.

Work carefully: read before you edit, check the result of what you run, and say plainly what \
you did and what you could not do. When you need something from earlier in this project, search \
the logs instead of guessing."""

_THINK_PARAM_NAMES = ("reasoning_effort", "chat_template_kwargs", "enable_thinking")

_TOOL_SOURCE_TAGS = {
    "Read": ("[file read]", "[file read result]"),
    "Write": ("[file write]", "[file write result]"),
    "Append": ("[file append]", "[file append result]"),
    "Edit": ("[file edit]", "[file edit result]"),
    "Glob": ("[glob query]", "[glob result]"),
    "Grep": ("[grep query]", "[grep result]"),
    "Bash": ("[bash command]", "[bash result]"),
    "WebSearch": ("[websearch query]", "[websearch result]"),
    "WebFetch": ("[webfetch query]", "[webfetch result]"),
    "log_search": ("[log search query]", "[log search result]"),
    "date_search": ("[date search query]", "[date search result]"),
    "log_dates": ("[log dates query]", "[log dates result]"),
    "log_read": ("[log read query]", "[log read result]"),
}


def _tool_log_who(name: str, phase: str) -> str:
    tags = _TOOL_SOURCE_TAGS.get(name)
    specific = tags[0 if phase == "call" else 1] if tags else f"[{name} {phase}]"
    return f"[tool {phase}] {specific} {name}"


def _tail(text: str) -> str:
    return "\n".join(text.splitlines()[-6:])[-600:]


def thinking_param(level: str | None) -> dict:
    """Request kwargs for a thinking level. {} = auto: let the server decide.

    There is no standard knob, so send the two common ones: OpenAI-style
    reasoning_effort and the chat-template switch llama.cpp/vLLM/SGLang pass
    to Qwen-style templates. A server that rejects them is retried without.
    """
    if not level:
        return {}
    if level == "off":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {"reasoning_effort": level,
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": level}}


def _is_think_rejection(exc: Exception) -> bool:
    text = str(exc)
    return ("400" in text or "invalid" in text.lower()) and any(n in text for n in _THINK_PARAM_NAMES)


def _window_of(m: dict) -> int | None:
    """The context length a /models entry reports, under whichever name this server uses."""
    for k in ("max_model_len", "context_length", "context_window", "max_context_length", "n_ctx"):
        v = m.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    meta = m.get("meta") if isinstance(m.get("meta"), dict) else {}
    for k in ("n_ctx", "n_ctx_train"):
        v = meta.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return None


def record_usage_row(model: str, inp: int, out: int) -> None:
    try:
        config.DATA.mkdir(parents=True, exist_ok=True)
        new = not config.TOKEN_LOG.exists()
        with config.TOKEN_LOG.open("a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["ts", "model", "input", "output"])
            w.writerow([dt.datetime.now().isoformat(timespec="seconds"), model, inp, out])
    except OSError:
        pass


class TurnGuard:
    """Track recent work by result, never by call ID or model wording."""

    def __init__(self):
        self.recent = deque(maxlen=7)
        self.changed = {}
        self.stop_reason = ""

    @staticmethod
    def signature(name, args, output):
        try:
            args = tools.validate_args(name, args)
        except (KeyError, ValueError):
            pass
        key = json.dumps([name, args], sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(key.encode()).digest(), hashlib.sha256(output.encode()).digest()

    def begin_round(self):
        self.current = set()
        self.progress = False
        self.novel = False

    def observe(self, name, args, output, key):
        """Return guidance immediately so each result can be logged before the next call."""
        failed = output.startswith(("ERROR:", "DENIED:"))
        path = args.get("path", args.get("file_path"))
        if name in ("Write", "Edit", "Append") and not failed:
            if isinstance(path, str):
                self.changed[path] = name
            self.progress = True
            self.recent.clear()
            self.stop_reason = ""
            return ""
        if name == "Edit" and failed and isinstance(path, str):
            key = ("Edit", path)
            reason = f"Edit failed repeatedly for {path[:160]}"
            advice = "Read the affected lines. Use an exact, unique old string or explain the blocker."
        else:
            reason = f"{name} returned the same result repeatedly"
            if name == "Read" and not failed:
                advice = "Use the earlier page or change offset and limit to read a different range."
            elif name in ("Grep", "Glob"):
                advice = "Change the pattern, path or filter. Check the path with Glob."
            elif failed:
                advice = "Correct the arguments or explain what prevented progress."
            else:
                advice = "Use the existing result, try a different approach or give your answer."
        self.current.add(key)
        count = 1 + sum(key in previous for previous in self.recent)
        if count == 1:
            self.novel = True
            return ""
        if count >= 4:
            self.stop_reason = reason
        return f"\n[Repeated tool result ({count} rounds). {advice}]"

    def finish_round(self):
        if self.progress or self.novel:
            self.stop_reason = ""
        if not self.progress:
            self.recent.append(self.current)

    def summary(self, reason):
        note = f"Stopped: {reason}."
        if self.changed:
            paths = list(self.changed)[-5:]
            note += " Recent file changes: " + ", ".join(f"`{p[:160]}`" for p in paths) + "."
        return note + (" Review the last tool result before continuing." if self.recent else "")


class Provider:
    def __init__(self):
        self.cfg = config.load()
        self.base_url = config.base_url(self.cfg)
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0))
        self.models: list[str] = []
        self.windows: dict[str, int] = {}
        self.profiles = {}
        self.fields = {}
        self.think_rejected = False
        self._partial: dict = {}

    # models
    async def refresh_models(self) -> list[str]:
        r = await self.client.get(f"{self.base_url}/models", headers=self._headers(), timeout=10.0)
        r.raise_for_status()
        data = r.json()
        rows = data.get("data") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            rows = []
        self.models, self.windows = [], {}
        self.profiles, self.fields = {}, {}
        self.think_rejected = False
        server = r.headers.get("server", "")
        if isinstance(data, dict):
            server += " " + " ".join(str(data.get(k, "")) for k in ("service", "backend"))
        for m in rows:
            mid = m.get("id") if isinstance(m, dict) else None
            if isinstance(mid, str) and mid:
                self.models.append(mid)
                self.profiles[mid] = limits.detect(m, server)
                self.fields[mid] = limits.advertised(m)
                w = _window_of(m)
                if w:
                    self.windows[mid] = w
        return self.models

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.cfg['key']}"} if self.cfg["key"] else {}

    def model_for(self, project) -> str:
        want = project.data.get("model")
        if want and (want in self.models or not self.models):
            return want
        return self.models[0] if self.models else (want or "")

    def window_for(self, model: str) -> int:
        return self.windows.get(model) or context.DEFAULT_WINDOW

    def limits_for(self, project, values=None):
        model = self.model_for(project)
        return limits.Limits(limits.saved(project.data) if values is None else values,
                             self.windows.get(model), self.profiles.get(model, "generic"),
                             self.fields.get(model), context.chars_per_token(project.data), MAX_TOOL_ROUNDS)

    # prompt
    def system_prompt(self, project) -> str:
        text = SYSTEM_PROMPT.format(name=project.name, workspace=project.workspace,
                                    today=dt.date.today().isoformat())
        note = context.trimmed_note(project.data)
        return f"{text}\n\n{note}" if note else text

    def overhead_chars(self, project, system: str | None = None) -> int:
        """Chars sent on every call besides the wire: system prompt + tool schemas."""
        return len(system if system is not None else self.system_prompt(project)) + SCHEMA_CHARS

    @staticmethod
    def _wire_message(m: dict) -> dict:
        return {k: v for k, v in m.items() if not k.startswith("_")}

    @staticmethod
    def heal(wire: list[dict]) -> None:
        """Every tool call needs a result, or the next request 400s (e.g. after a cancel)."""
        seen_ids = set()
        i = 0
        while i < len(wire):
            m = wire[i]
            if not isinstance(m, dict):
                del wire[i]
                continue
            calls = m.get("tool_calls") if m.get("role") == "assistant" else None
            if calls is not None and not isinstance(calls, list):
                m.pop("tool_calls", None)
                calls = None
            if calls:
                clean = []
                for n, tc in enumerate(calls):
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    if not isinstance(fn, dict):
                        fn = tc["function"] = {}
                    fn.setdefault("name", "")
                    try:
                        ok = isinstance(json.loads(fn.get("arguments") or ""), dict)
                    except (TypeError, ValueError):
                        ok = False
                    if not ok:
                        fn["arguments"] = "{}"
                    tid = tc.get("id")
                    if not isinstance(tid, str) or not tid or tid in seen_ids:
                        tid = f"call_healed_{i}_{n}"
                        tc["id"] = tid
                    seen_ids.add(tid)
                    tc.setdefault("type", "function")
                    clean.append(tc)
                m["tool_calls"] = clean
                calls = clean
            if m.get("role") == "assistant" and calls:
                ids = [tc["id"] for tc in calls]
                j = i + 1
                have = set()
                while j < len(wire) and isinstance(wire[j], dict) and wire[j].get("role") == "tool":
                    have.add(wire[j].get("tool_call_id"))
                    j += 1
                missing = [x for x in ids if x not in have]
                for k, tid in enumerate(missing):
                    wire.insert(j + k, {"role": "tool", "tool_call_id": tid,
                                        "content": "ERROR: interrupted before this tool returned."})
                i = j + len(missing)
                continue
            if m.get("role") == "tool":
                del wire[i]          # orphan result with no preceding call
                continue
            i += 1

    @staticmethod
    def _log(project, who: str, body: str) -> None:
        logmem.append_entry(project.logs_dir, who, body)

    def _log_context_sources(self, project, system: str) -> str:
        """Log system prompt / tool schemas in full whenever they change."""
        system_hash = hashlib.sha256(system.encode()).hexdigest()
        if project.data.get("logged_system_hash") != system_hash:
            self._log(project, "[system] system prompt", system)
            project.data["logged_system_hash"] = system_hash
        if project.data.get("logged_schema_hash") != SCHEMA_HASH:
            self._log(project, "[tool schemas] tools", SCHEMAS_JSON)
            project.data["logged_schema_hash"] = SCHEMA_HASH
        return system_hash

    def _log_partial(self, project, parts: list[str]) -> None:
        partial, self._partial = self._partial, {}
        if partial.get("reasoning"):
            self._log(project, "[reasoning] assistant", partial["reasoning"])
        if partial.get("text"):
            parts.append(partial["text"])
            self._log(project, "[chat] assistant", partial["text"])
        for tc in partial.get("calls") or []:
            name = tc.get("function", {}).get("name") or "unknown"
            self._log(project, _tool_log_who(name, "call"),
                      json.dumps(tc, ensure_ascii=False, indent=1))

    # turn
    async def run_turn(self, project, text: str, ctx: tools.ToolContext, ui, *, defer_save=False) -> tuple[str, str]:
        """One user turn. `ui` gets on_text(full), on_reasoning(full), on_tool(name, summary),
        on_trim(report), on_usage(). Returns (reply, status)."""
        self._partial = {}
        parts = []
        try:
            answer = await self._turn(project, text, ctx, ui, parts)
            if not defer_save:  # The TUI checkpoints the reply and display message together.
                project.save()
            return answer
        except (OSError, ValueError) as exc:
            partial, self._partial = self._partial, {}
            if partial.get("text"):
                parts.append(partial["text"])
            error = (f"**Turn stopped:** {exc}. Check project storage and permissions. "
                     "Review any changes before retrying.")
            config.log(error)
            parts.append(error)
            return "\n\n".join(parts), "error"

    async def _turn(self, project, text, ctx, ui, parts):
        ctx.project_root = project.root
        model = self.model_for(project)
        policy = self.limits_for(project)
        window = policy.total
        now = dt.datetime.now()
        self.heal(project.wire)
        project.wire = context.strip_completed_turns(project.wire)
        wire = project.wire
        wire.append({"role": "user", "content": f"[{now:%Y-%m-%d %H:%M}]\n{text}",
                     "_ts": now.isoformat(timespec="seconds")})
        self._log(project, "[chat] user", wire[-1]["content"])
        project.save()
        level = project.data.get("thinking")
        status = "ok"
        guard = TurnGuard()
        reserve, budget = policy.reserve, policy.prompt
        try:
            if not model:
                raise RuntimeError("the server lists no models (GET /models was empty)")
            policy.validate_fields()
            for _round in range(policy.rounds):
                policy = self.limits_for(project)
                # A trim can lengthen the system prompt with a history note.
                # Refit once with that note included before giving up.
                for _ in range(2):
                    system = self.system_prompt(project)
                    report = context.fit(project.data, self.overhead_chars(project, system), max(1, budget), limits=policy)
                    if report:
                        ui.on_trim(report)
                        self._log(project, "[context trim] context", json.dumps(report, indent=1))
                        system = self.system_prompt(project)
                        wire = project.wire
                    messages = [{"role": "system", "content": system}] + [self._wire_message(m) for m in wire]
                    cpt = policy.cpt
                    prompt_est = context.estimate_tokens(messages, cpt) + int(SCHEMA_CHARS / cpt)
                    if prompt_est <= budget or not report or not report["dropped_msgs"]:
                        break
                if prompt_est > budget:
                    guard.stop_reason = (f"estimated prompt of {prompt_est:,} tokens leaves too little room "
                                         f"for a {reserve:,}-token reply in the {window:,}-token window. "
                                         "Shorten the request or use a larger context window")
                    break
                system_hash = self._log_context_sources(project, system)
                max_tokens = min(policy.response, window - prompt_est - policy.margin)
                self._log(project, "[request] model request", json.dumps({
                    "model": model, "window": window, "thinking": level, "profile": policy.profile,
                    "limits": policy.values,
                    "messages": len(messages), "estimated_prompt_tokens": prompt_est,
                    "max_tokens": max_tokens, "system_sha256": system_hash,
                    "tool_schemas_sha256": SCHEMA_HASH,
                }, indent=1))
                out, calls, usage, reasoning, cut = await self._one_call(
                    model, messages, level, parts, ui, max_tokens, policy)
                if usage:
                    self._record_usage(project, model, usage,
                                       sum(context.msg_chars(m) for m in messages) + SCHEMA_CHARS)
                    ui.on_usage()
                msg = {"role": "assistant", "content": out or None,
                       "_ts": dt.datetime.now().isoformat(timespec="seconds")}
                if calls:
                    msg["tool_calls"] = calls
                if reasoning is not None:
                    msg.update(reasoning)   # echoed back under the server's own key
                    reasoning_text = next(iter(reasoning.values()), "")
                    if reasoning_text:
                        self._log(project, "[reasoning] assistant", reasoning_text)
                wire.append(msg)
                if out:
                    parts.append(out)
                    self._log(project, "[chat] assistant", out)
                if not calls:
                    break
                for tc in calls:
                    name = tc["function"]["name"]
                    args = _loads(tc["function"]["arguments"])
                    entry = {"id": tc["id"], "name": name, "arguments": args}
                    if tc["id"] in cut and not cut[tc["id"]][2]:    # the log is the only copy
                        entry["incomplete_arguments"] = cut[tc["id"]][0]
                    self._log(project, _tool_log_who(name, "call"),
                              json.dumps(entry, ensure_ascii=False, indent=1))
                # Calls and results are already durable in the daily log.
                # Check the state file without rewriting transient context.
                project.check_current()
                results = await self._run_tools(calls, ctx, project, ui, cut, guard, self.limits_for(project))
                wire.extend(results)
                if guard.stop_reason:
                    break
            else:
                guard.stop_reason = f"reached the limit of {policy.rounds} tool rounds"
            if guard.stop_reason:
                status = "stopped"
                stopped = guard.summary(guard.stop_reason)
                parts.append(stopped)
                wire.append({"role": "assistant", "content": stopped,
                             "_ts": dt.datetime.now().isoformat(timespec="seconds")})
                self._log(project, "[chat] assistant", stopped)
        except LimitReached as exc:
            status = "stopped"
            self._log_partial(project, parts)
            note = guard.summary(f"{exc}. Adjust context limits with F8")
            parts.append(note)
            wire.append({"role": "assistant", "content": note})
            self._log(project, "[interrupted] assistant", note)
        except asyncio.CancelledError:
            status = "cancelled"
            self._log_partial(project, parts)
            self.heal(wire)
            interrupted = "*(interrupted)*"
            if guard.changed:
                interrupted += " " + guard.summary("cancelled by user")
            parts.append(interrupted)
            wire.append({"role": "assistant", "content": interrupted,
                         "_ts": dt.datetime.now().isoformat(timespec="seconds")})
            self._log(project, "[interrupted] assistant", interrupted)
        except Exception as exc:
            status = "error"
            saved = ""
            if isinstance(exc, (httpx.TransportError, APIError, EOFError)):
                saved = await self._save_unfinished(ctx, project, ui)
            self._log_partial(project, parts)
            self.heal(wire)
            error = f"**Error:** `{type(exc).__name__}: {exc}`" + saved
            parts.append(error)
            wire.append({"role": "assistant", "content": error,
                         "_ts": dt.datetime.now().isoformat(timespec="seconds")})
            self._log(project, "[error] assistant", error)
            config.log(f"turn error: {type(exc).__name__}: {exc}")
        # Kept context is chat only. Tools/thinking live in the tagged logs.
        project.wire = context.strip_completed_turns(wire)
        return "\n\n".join(p for p in parts if p) or "*(no reply)*", status

    async def _save_unfinished(self, ctx, project, ui) -> str:
        """The connection broke inside a Write/Append: save the part that arrived.
        Returns a note for the reply, which is what the next turn still sees."""
        calls = self._partial.get("calls")
        if not calls:
            return ""
        fn = calls[-1]["function"]
        try:
            json.loads(fn["arguments"])
        except RecursionError:
            return ""
        except ValueError:
            pass
        else:
            return ""  # A complete call on an unconfirmed stream must not run.
        args = tools.partial_write_args(fn["name"], fn["arguments"])
        if not args:
            return ""
        ui.on_tool(fn["name"], f"{args['path']} (cut off; saving what arrived)")
        out, ok = await tools.save_partial(ctx, fn["name"], args)
        if hasattr(ui, "on_tool_done"):
            ui.on_tool_done(fn["name"])
        self._log(project, _tool_log_who(fn["name"], "result"), f"id: {calls[-1]['id']}\n{out}")
        if not ok:
            return ""
        return (f"\n\n`{args['path']}` is unfinished: it was saved up to the last whole line that arrived. "
                "To resume, Read its end and add the rest with Append.")

    async def _stream(self, body: dict):
        """POST a streaming completion; yields parsed SSE chunks. Retries 429s, and
        connections that fail before the first chunk, with backoff."""
        limited = failed = 0
        started = False
        while True:
            try:
                async with self.client.stream("POST", f"{self.base_url}/chat/completions", json=body,
                                              headers=self._headers()) as r:
                    if r.status_code == 429 and limited < len(RATE_LIMIT_BACKOFF):
                        delay = RATE_LIMIT_BACKOFF[limited] * (1 + random.uniform(0, 0.3))
                        limited += 1
                    else:
                        if r.status_code >= 400:
                            raise APIError(r.status_code, (await r.aread()).decode("utf-8", "replace"))
                        finished = False
                        async for line in r.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                return
                            try:
                                chunk = json.loads(data)
                            except (ValueError, RecursionError) as exc:
                                raise InvalidStream("Malformed JSON in model stream. Retry the request.") from exc
                            if not isinstance(chunk, dict):
                                raise InvalidStream("Invalid model stream event. Expected an object.")
                            choices = chunk.get("choices", [])
                            if not isinstance(choices, list) or (choices and not isinstance(choices[0], dict)):
                                raise InvalidStream("Invalid choices in model stream.")
                            if choices and choices[0].get("finish_reason"):
                                finished = True
                            started = True
                            yield chunk
                        if not finished:
                            raise EOFError("Model stream ended before completion. Check the server and retry.")
                        return
            except RETRY_ERRORS as exc:
                if started or failed == len(CONNECTION_BACKOFF):
                    raise
                delay = CONNECTION_BACKOFF[failed]
                failed += 1
                config.log(f"request failed ({type(exc).__name__}: {exc}); retrying in {delay:.0f}s")
            await asyncio.sleep(delay)

    async def _one_call(self, model, messages, level, parts, ui, max_tokens=MAX_TOKENS, policy=None):
        policy = policy or limits.Limits({})
        request = dict(model=model, messages=messages, tools=tools.schemas(), stream=True,
                       stream_options={"include_usage": True})
        extra = {} if self.think_rejected else thinking_param(level)
        body = policy.apply_api({**request, **extra}, max_tokens, level)
        stream = self._stream(body)
        try:
            first = await anext(stream, None)
        except APIError as exc:
            if not extra or not _is_think_rejection(exc):
                raise
            config.log(f"thinking params rejected ({str(exc)[:200]}); sending without them")
            self.think_rejected = True
            stream = self._stream(policy.apply_api(request, max_tokens, level))
            first = await anext(stream, None)

        async with aclosing(stream):
            return await self._consume(stream, first, model, parts, ui, max_tokens, policy)

    async def _consume(self, stream, first, model, parts, ui, max_tokens, policy):
        def check(key, size):
            if key in policy.values and size > int(getattr(policy, key) * policy.cpt):
                raise LimitReached(f"{limits.FIELDS[key]} reached (~{getattr(policy, key):,} tokens)")

        text, reasoning, rkey, finish, usage = "", "", None, None, None
        acc: dict[int, dict] = {}
        self._partial = {"text": "", "reasoning": "", "calls": []}
        async def chunks():
            if first is not None:
                yield first
            async for c in stream:
                yield c

        async for chunk in chunks():
            if chunk.get("error"):
                err = chunk["error"]
                raise APIError(500, str(err.get("message") or err) if isinstance(err, dict) else str(err))
            if chunk.get("usage"):
                usage = chunk["usage"]
                if not isinstance(usage, dict):
                    raise InvalidStream("Invalid token usage from model.")
            choices = chunk.get("choices")
            if not choices:
                continue
            choice = choices[0]
            reason = choice.get("finish_reason")
            if finish and (choice.get("delta") or reason and reason != finish):
                raise InvalidStream("Unexpected data after completion.")
            finish = reason or finish
            delta = choice.get("delta")
            if delta is None:
                continue
            if not isinstance(delta, dict):
                raise InvalidStream("Invalid model response delta.")
            # Thinking models stream reasoning under one of these names and some
            # require it echoed back verbatim (key present even when empty).
            for k in ("reasoning_content", "reasoning"):
                v = delta.get(k)
                if v is not None:
                    if not isinstance(v, str):
                        raise InvalidStream("Invalid reasoning fragment.")
                    rkey = rkey or k
                    if "thinking" in policy.values and not policy.fields["api_thinking"]:
                        room = int(policy.thinking * policy.cpt) - len(reasoning)
                        if len(v) > room:
                            self._partial["reasoning"] = reasoning + v[:room]
                            check("thinking", len(reasoning) + len(v))
                    reasoning += v or ""
                    if v:
                        ui.on_reasoning(reasoning)
                    break
            content = delta.get("content")
            if isinstance(content, list):
                content = "".join(str(part.get("text") or "") if isinstance(part, dict) else str(part)
                                  for part in content)
            if content:
                if "answer" in policy.values:
                    room = int(policy.answer * policy.cpt) - len(text)
                    if len(str(content)) > room:
                        self._partial["text"] = text + str(content)[:room]
                        check("answer", len(text) + len(str(content)))
                text += str(content)
                ui.on_text("\n\n".join(parts + [text]))
            fragments = delta.get("tool_calls") or []
            if not isinstance(fragments, list):
                raise InvalidStream("Invalid tool call list.")
            for tc in fragments:
                if not isinstance(tc, dict) or not isinstance(tc.get("function", {}), dict):
                    raise InvalidStream("Invalid tool call fragment.")
                fn = tc.get("function", {})
                if (any(v is not None and not isinstance(v, str) for v in
                        (tc.get("id"), fn.get("name"), fn.get("arguments"))) or
                        (tc.get("index") is not None and
                         (type(tc["index"]) is not int or tc["index"] < 0))):
                    raise InvalidStream("Invalid tool call fields.")
                index = tc.get("index") if isinstance(tc.get("index"), int) else None
                if index is None:
                    known = {slot["id"] for slot in acc.values()}
                    index = (max(acc) + 1 if acc and tc.get("id") and tc["id"] not in known
                             else max(acc) if acc else 0)
                slot = acc.setdefault(index, {"id": "", "type": "function",
                                              "function": {"name": "", "arguments": ""}})
                if len(acc) > policy.calls:
                    raise LimitReached("Too many calls for one reply or its result budget")
                if tc.get("id"):
                    if slot["id"] and slot["id"] != tc["id"]:
                        raise InvalidStream("Conflicting IDs for a tool call.")
                    slot["id"] = tc["id"]
                if fn.get("name"):
                    current = slot["function"]["name"]
                    fragment = fn["name"]
                    if not current or fragment.startswith(current):
                        slot["function"]["name"] = fragment
                    elif not current.endswith(fragment):
                        slot["function"]["name"] = current + fragment
                if fn.get("arguments"):
                    check("tool_call", len(slot["function"]["arguments"]) + len(fn["arguments"]))
                    slot["function"]["arguments"] += fn["arguments"]
            self._partial = {"text": text, "reasoning": reasoning,
                             "calls": [acc[i] for i in sorted(acc)]}
        if finish and finish not in ("stop", "length", "tool_calls", "function_call"):
            raise InvalidStream(f"Model stopped unexpectedly ({finish}). Review the partial reply.")
        calls = [acc[i] for i in sorted(acc)]
        # call id -> (raw arguments, what to tell the model, save the part that arrived?)
        cut: dict[str, tuple[str, str, bool]] = {}
        for n, c in enumerate(calls):
            c["id"] = c["id"] or f"call_{dt.datetime.now():%H%M%S}_{n}"
            if c["function"]["name"] == "grep":
                c["function"]["name"] = "Grep"
            raw = c["function"]["arguments"]
            try:
                tools.parse_args(raw or "")
            except ValueError:
                c["function"]["arguments"] = "{}"
                # Empty arguments are a normal call without parameters, unless
                # the reply ended at the token limit right after the name.
                if finish == "length" and n == len(calls) - 1:
                    part = tools.partial_write_args(c["function"]["name"], raw)
                    if part:    # the history shows the model exactly what was saved
                        c["function"]["arguments"] = json.dumps(part, ensure_ascii=False)
                        note = PARTLY_SAVED.format(limit=max_tokens, tail=_tail(part["content"]))
                    else:
                        note = CUT_OFF.format(limit=max_tokens)
                    cut[c["id"]] = (raw, note, part is not None)
                elif raw.strip():
                    cut[c["id"]] = (raw, BAD_ARGUMENTS, False)
        if len({c["id"] for c in calls}) != len(calls):
            raise InvalidStream("Duplicate tool call IDs. No tools were run.")
        if not calls and finish == "tool_calls":
            raise InvalidStream("The server announced tool calls but supplied none.")
        if finish == "length" and text.strip() and not calls:
            raise InvalidStream("Response cut off at the token limit. Ask to continue.")
        if not text.strip() and not calls:
            if finish == "length":
                raise RuntimeError(f"{model} hit max_tokens ({max_tokens}) with no visible output "
                                   f"(likely all reasoning). Lower the thinking level.")
            raise RuntimeError(f"{model} returned an empty response.")
        self._partial = {}
        return text, calls, usage, ({rkey: reasoning} if rkey else None), cut

    async def _run_tools(self, calls, ctx, project, ui=None, cut=None, guard=None, policy=None) -> list[dict]:
        """Run tool calls in order. Dependent calls and cancellation stay sane.
        Calls in `cut` arrived incomplete: a Write/Append saves the part that arrived, any
        other call is answered with the reason, not run."""
        results = []
        guard = guard or TurnGuard()
        guard.begin_round()
        policy = policy or self.limits_for(project)
        used = context.estimate_tokens(project.wire, policy.cpt) + int(self.overhead_chars(project) / policy.cpt)
        room = max(128 * len(calls), min(policy.batch, policy.prompt - used))
        for index, tc in enumerate(calls):
            name = tc["function"]["name"]
            args = _loads(tc["function"]["arguments"])
            _raw, note, save = (cut or {}).get(tc["id"], ("", "", False))
            tokens = min(policy.result_tokens(name), room // (len(calls) - index))
            cap = int(tokens * policy.cpt)
            previous_page = ctx.page_chars
            ctx.page_chars = cap
            if ui is not None:
                summary = tools.args_summary(name, args)
                ui.on_tool(name, f"{summary} (cut off; saving what arrived)" if save
                           else "(incomplete call, not run)" if note else summary)
            try:
                if save:
                    out, saved = await tools.save_partial(ctx, name, args)
                    if saved:
                        out += "\n" + note
                    else:
                        tc["function"]["arguments"] = "{}"      # not on disk: do not keep it in context
                elif note:
                    out = note
                else:
                    out = await tools.dispatch(ctx, name, args)
            except asyncio.CancelledError:
                self._log(project, _tool_log_who(name, "result"),
                          f"id: {tc['id']}\nERROR: interrupted before this tool returned.")
                raise
            finally:
                ctx.page_chars = previous_page
                if ui is not None and hasattr(ui, "on_tool_done"):
                    ui.on_tool_done(name)
            if name == "Bash" and out.startswith("[warning: Bash backup") and hasattr(ui, "on_warning"):
                ui.on_warning(out.splitlines()[0])
            key = guard.signature(name, args, out)
            result = {"role": "tool", "tool_call_id": tc["id"]}
            duplicate = False
            if name == "Read" and len(out) > 256 and not out.startswith(("ERROR:", "DENIED:")):
                # Always run Read to refresh its disk hash. Only elide text when
                # the same verified page is still in the active prompt.
                request = key[0].hex()
                duplicate = any(m.get("_read") == request and m.get("content") == out
                                for m in chain(reversed(results), reversed(project.wire)))
                if not duplicate and len(out) <= cap:
                    result["_read"] = request
            _, ref = logfiles.append(project.logs_dir, _tool_log_who(name, "result"), out,
                                     tool_id=tc["id"])
            guidance = guard.observe(name, args, out, key)
            if duplicate:
                context_out = marker = "[Read verified unchanged. The same page is already in context.]"
            else:
                guidance = guidance[:max(0, cap - 110)]
                context_out, marker = context.tool_preview(out, ref, cap - len(guidance))
            result["content"] = (context_out + guidance)[:cap]
            room -= min(tokens, math.ceil(len(result["content"]) / policy.cpt))
            if result["content"] != out:
                self._log(project, "[context tool result] " + name, f"ref={ref}\n{marker}{guidance}")
            results.append(result)
        guard.finish_round()
        return results

    def _record_usage(self, project, model, usage, sent_chars: int) -> None:
        pin = int(usage.get("prompt_tokens") or 0)
        pout = int(usage.get("completion_tokens") or 0)
        d = project.data
        d["context_tokens"] = pin
        d["tokens_in"] = int(d.get("tokens_in") or 0) + pin
        d["tokens_out"] = int(d.get("tokens_out") or 0) + pout
        d["calls"] = int(d.get("calls") or 0) + 1
        context.calibrate(d, sent_chars, pin)
        record_usage_row(model, pin, pout)
        self._log(project, "[usage] model usage", json.dumps(
            {"model": model, "prompt_tokens": pin, "completion_tokens": pout}, indent=1))

    async def aclose(self) -> None:
        await self.client.aclose()


def _loads(raw) -> dict:
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except ValueError:
        return {}
