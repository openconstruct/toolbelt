"""Context management: estimate, trim at the cap, spill long tool output.

There is no summarizer. Every exchange is already in the daily log, so when the
active context reaches TRIM_AT of the model's window, every turn except the last
KEEP_TURNS is dropped from the wire and the system prompt says which dates the
dropped turns are filed under. A turn starts at a user message and runs to the
next one, so tool calls are never separated from their results.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

KEEP_TURNS = 4
TRIM_AT = 0.80             # fraction of the window that triggers a trim
DEFAULT_WINDOW = 32_768    # when the server does not report one
CHARS_PER_TOKEN = 3.6      # starting guess; calibrated from real usage per project
TOOL_OUTPUT_MAX = 32_000   # chars of one tool result kept in context
TOOL_OUTPUT_HEAD = 24_000
OLD_TOOL_OUTPUT_MAX = 1_500   # when the kept turns alone are still too big


# --- estimates -------------------------------------------------------------------

def msg_chars(m: dict) -> int:
    n = 0
    c = m.get("content")
    if isinstance(c, str):
        n += len(c)
    elif c:
        n += len(json.dumps(c, ensure_ascii=False))
    for tc in m.get("tool_calls") or []:
        n += len(json.dumps(tc, ensure_ascii=False))
    for k in ("reasoning_content", "reasoning"):
        if isinstance(m.get(k), str):
            n += len(m[k])
    return n + 8


def estimate_tokens(messages: list[dict], chars_per_token: float = CHARS_PER_TOKEN) -> int:
    return int(sum(msg_chars(m) for m in messages) / max(1.0, chars_per_token))


def chars_per_token(data: dict) -> float:
    try:
        value = float(data.get("chars_per_token") or CHARS_PER_TOKEN)
    except (TypeError, ValueError):
        return CHARS_PER_TOKEN
    return value if 1.0 <= value <= 12.0 else CHARS_PER_TOKEN


def calibrate(project_data: dict, chars: int, prompt_tokens: int) -> None:
    """Learn chars-per-token from a real prompt_tokens count (smoothed). `chars` must
    cover everything the request sent: messages, system prompt and tool schemas."""
    if prompt_tokens > 500 and chars > 2000:
        ratio = chars / prompt_tokens
        if 1.5 <= ratio <= 8:
            old = chars_per_token(project_data)
            project_data["chars_per_token"] = round(0.7 * old + 0.3 * ratio, 3)


# --- turns and trimming -------------------------------------------------------------

def turn_starts(wire: list[dict]) -> list[int]:
    return [i for i, m in enumerate(wire) if m.get("role") == "user"]


def trim(wire: list[dict], keep_turns: int = KEEP_TURNS) -> tuple[list[dict], list[dict]]:
    """(kept, dropped): keep the last `keep_turns` turns whole."""
    starts = turn_starts(wire)
    if len(starts) <= keep_turns:
        return wire, []
    cut = starts[-keep_turns]
    return wire[cut:], wire[:cut]


def dropped_dates(dropped: list[dict]) -> list[str]:
    days = []
    for m in dropped:
        d = (m.get("_ts") or "")[:10]
        if d and d not in days:
            days.append(d)
    return days


def shrink_old_tool_results(wire: list[dict], spare_last: int,
                            max_chars: int = OLD_TOOL_OUTPUT_MAX) -> int:
    """Cut tool results outside the last `spare_last` messages. Returns how many."""
    n = 0
    for m in wire[:max(0, len(wire) - spare_last)]:
        c = m.get("content")
        if m.get("role") == "tool" and isinstance(c, str) and len(c) > max_chars:
            marker = "\n… [context trim: full result in daily log] …\n"
            room = max(0, max_chars - len(marker))
            tail = room // 3
            m["content"] = c[:room-tail] + marker[:max_chars] + (c[-tail:] if tail else "")
            n += 1
    return n


def shrink_old_calls(wire: list[dict], spare_last: int, max_chars: int = OLD_TOOL_OUTPUT_MAX) -> int:
    """Drop the thinking and cut long arguments (file text already on disk) of tool-calling
    messages outside the last `spare_last` messages. Returns how many messages changed."""
    n = 0
    for m in wire[:max(0, len(wire) - spare_last)]:
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            continue
        before = msg_chars(m)
        for k in ("reasoning_content", "reasoning"):
            if m.get(k):
                m[k] = ""       # the key stays: some servers want it echoed
        for tc in m["tool_calls"]:
            fn = tc["function"]
            if len(fn["arguments"]) <= max_chars:
                continue
            args = json.loads(fn["arguments"])
            for k, v in args.items():
                if isinstance(v, str) and len(v) > max_chars and "[context trim:" not in v:
                    marker = "\n… [context trim: call ran with full text] …\n"
                    half = max(0, max_chars - len(marker)) // 2
                    args[k] = v[:half] + marker[:max_chars] + (v[-half:] if half else "")
            fn["arguments"] = json.dumps(args, ensure_ascii=False)
        n += msg_chars(m) < before
    return n


def strip_completed_turns(wire: list[dict]) -> list[dict]:
    """Keep only user + final assistant text from each completed turn.

    Tool calls/results and reasoning are logged in full with source tags, but
    they do not stay in the active context: local models need the room.
    """
    starts = turn_starts(wire)
    if not starts:
        return []
    out = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(wire)
        turn = wire[start:end]
        out.append(dict(turn[0]))
        assistants = [m for m in turn[1:] if m.get("role") == "assistant"
                      and isinstance(m.get("content"), str) and m["content"].strip()]
        if assistants:
            final = assistants[-1]
            msg = {"role": "assistant", "content": final["content"]}
            if final.get("_ts"):
                msg["_ts"] = final["_ts"]
            out.append(msg)
    return out


def fit(data: dict, system_chars: int, window: int, *, limits=None) -> dict | None:
    """Trim data['wire'] in place if it is over the cap. Returns a report or None.
    `system_chars` is the fixed overhead: system prompt plus tool schemas."""
    cpt = limits.cpt if limits else chars_per_token(data)
    cap = int(window * limits.trim_at / 100) if limits else int(window * TRIM_AT)
    keep = limits.keep_turns if limits else KEEP_TURNS
    old_chars = int(limits.older * cpt) if limits else OLD_TOOL_OUTPUT_MAX
    tight = min(500, old_chars)

    def est() -> int:
        return estimate_tokens(data.get("wire") or [], cpt) + int(system_chars / cpt)

    before = est()
    # Only whole prior turns count against the chat-history allowance.
    chat_keep = None
    if limits:
        wire = data.get("wire") or []
        starts = turn_starts(wire)
        chars = 0
        for i in range(len(starts) - 2, -1, -1):
            chars += sum(msg_chars(m) for m in wire[starts[i]:starts[i + 1]])
            if chars > limits.chat * cpt:
                chat_keep = len(starts) - i - 1
                break
    if before < cap and chat_keep is None:
        return None
    report = {"before": before, "dropped_msgs": 0, "shrunk": 0}

    def drop_to(keep_turns: int) -> None:
        kept, dropped = trim(data.get("wire") or [], keep_turns)
        if not dropped:
            return
        tr = data.setdefault("trimmed", {"count": 0, "dates": []})
        if not isinstance(tr, dict):
            tr = data["trimmed"] = {"count": 0, "dates": []}
        tr["count"] = int(tr.get("count") or 0) + len(dropped)
        dates = tr.setdefault("dates", [])
        for d in dropped_dates(dropped):
            if d not in dates:
                dates.append(d)
        dates.sort()
        data["wire"] = kept
        report["dropped_msgs"] += len(dropped)

    if chat_keep is not None:
        drop_to(chat_keep)
    if before >= cap:
        drop_to(keep)
    if est() >= cap:
        report["shrunk"] += shrink_old_tool_results(data["wire"], spare_last=6, max_chars=old_chars)
    if est() >= cap:
        # Spare the newest call and its result: the model may be continuing that file.
        report["shrunk"] += shrink_old_calls(data["wire"], spare_last=2, max_chars=old_chars)
    if est() >= window:
        # The cap is a trigger, the window is a wall: get under the wall even
        # if that means shrinking the current turn's tool results or keeping
        # only the current turn. Full results remain in the tagged logs.
        report["shrunk"] += shrink_old_calls(data["wire"], spare_last=0, max_chars=old_chars)
        report["shrunk"] += shrink_old_tool_results(data["wire"], spare_last=0, max_chars=tight)
    if est() >= window:
        drop_to(1)
        report["shrunk"] += shrink_old_tool_results(data["wire"], spare_last=0, max_chars=tight)
    report["after"] = est()
    report["over_cap"] = report["after"] >= cap
    report["over_window"] = report["after"] >= window
    return report


def trimmed_note(data: dict) -> str:
    tr = data.get("trimmed") or {}
    if not tr.get("count"):
        return ""
    dates = tr.get("dates") or []
    span = (dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}") if dates else "earlier days"
    return (f"Earlier turns of this conversation ({tr['count']} messages) were moved out of the "
            f"active context to keep it under the model's window. Nothing was summarised or lost: "
            f"they are in this project's daily logs ({span}). Use date_search, log_search and "
            f"log_read to look things up there instead of guessing.")


# --- tool output spill ---------------------------------------------------------------

def spill(spill_dir: Path, call_id: str, text: str) -> Path | None:
    try:
        spill_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(call_id or "call"))[:60]
        digest = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:10]
        path = spill_dir / f"{safe}-{digest}.txt"
        if not path.exists():
            path.write_text(text, encoding="utf-8")
        return path
    except OSError:
        return None


def tool_preview(text, ref, max_chars):
    """Keep a bounded head and tail with a retrievable full-result reference."""
    if len(text) <= max_chars:
        return text, ""
    marker = f"\n[… {len(text):,} characters trimmed. log_read ref={ref}]\n"
    room = max(0, max_chars - len(marker))
    marker = marker.replace(f"{len(text):,}", f"{len(text) - room:,}", 1)
    tail = room // 4
    return text[:room - tail] + marker + (text[-tail:] if tail else ""), marker


def cut_tool_output(spill_dir: Path, call_id: str, text: str, *, ref=None) -> str:
    """Use a durable log reference when available, otherwise keep a standalone spill."""
    if ref:
        return tool_preview(text, ref, TOOL_OUTPUT_MAX)[0]
    if len(text) <= TOOL_OUTPUT_MAX:
        return text
    path = spill(spill_dir, call_id, text)
    tail = TOOL_OUTPUT_MAX - TOOL_OUTPUT_HEAD
    cut = len(text) - TOOL_OUTPUT_MAX
    where = (f" Full output: {path} (Read it with offset, or Grep it)." if path
             else " Re-run with narrower output to see it.")
    return (text[:TOOL_OUTPUT_HEAD] + f"\n\n… [{cut:,} characters trimmed.{where}] …\n\n"
            + text[-tail:])
