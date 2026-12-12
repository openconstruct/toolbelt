import context


def _turn(day, n, tool_chars=0):
    msgs = [{"role": "user", "content": f"question {n}", "_ts": f"{day}T10:00:00"}]
    if tool_chars:
        msgs += [{"role": "assistant", "content": None,
                  "tool_calls": [{"id": f"c{n}", "type": "function",
                                  "function": {"name": "Bash", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": f"c{n}", "content": "x" * tool_chars}]
    msgs.append({"role": "assistant", "content": f"answer {n} " + "y" * 2000})
    return msgs


def test_trim_keeps_last_four_turns_whole():
    wire = []
    for n in range(10):
        wire += _turn("2026-11-0%d" % (1 + n % 3), n, tool_chars=100)
    kept, dropped = context.trim(wire)
    assert [m["content"] for m in kept if m["role"] == "user"] == [f"question {n}" for n in range(6, 10)]
    assert kept[0]["role"] == "user" and len(kept) + len(dropped) == len(wire)
    assert context.dropped_dates(dropped) == ["2026-11-01", "2026-11-02", "2026-11-03"]


def test_fit_only_trims_at_cap_and_records_dates():
    data = {"wire": sum((_turn("2026-11-02", n) for n in range(10)), [])}
    assert context.fit(data, 0, window=1_000_000) is None
    rep = context.fit(data, 0, window=4000)
    assert rep and rep["dropped_msgs"] == 12
    assert len(context.turn_starts(data["wire"])) == 4
    assert data["trimmed"] == {"count": 12, "dates": ["2026-11-02"]}
    note = context.trimmed_note(data)
    assert "2026-11-02" in note and "date_search" in note


def test_fit_shrinks_old_tool_output_when_kept_turns_are_still_too_big():
    data = {"wire": sum((_turn("2026-11-02", n, tool_chars=20_000) for n in range(4)), [])}
    rep = context.fit(data, 0, window=8000)
    assert rep["shrunk"] >= 2 and rep["after"] < 8000 and not rep["over_window"]
    assert len(data["wire"][-2]["content"]) < 20_000


def test_strip_completed_turns_keeps_chat_only():
    wire = sum((_turn("2026-11-02", n, tool_chars=100) for n in range(2)), [])
    wire[-1]["reasoning_content"] = "private thinking"
    kept = context.strip_completed_turns(wire)
    assert [m["role"] for m in kept] == ["user", "assistant", "user", "assistant"]
    assert all("tool_calls" not in m and "reasoning_content" not in m for m in kept)


def test_cut_tool_output_spills_full_text(tmp_path):
    text = "".join(f"line {i}\n" for i in range(5000))
    out = context.cut_tool_output(tmp_path, "call/1", text)
    assert len(out) < len(text) and "characters trimmed" in out
    spilled = list(tmp_path.glob("*.txt"))
    assert len(spilled) == 1 and spilled[0].read_text() == text and str(spilled[0]) in out
    assert context.cut_tool_output(tmp_path, "c2", "short") == "short"


def test_calibrate_learns_ratio():
    data = {}
    context.calibrate(data, 40_000, 10_000)
    assert context.CHARS_PER_TOKEN < data["chars_per_token"] < 4.0
