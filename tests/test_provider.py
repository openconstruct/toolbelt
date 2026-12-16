import asyncio
import json

import httpx
import pytest

import logmem
import provider as P
import tools
from fake_server import FakeServer, text_reply, tool_reply


class UI:
    def __init__(self):
        self.text, self.reasoning, self.tools, self.trims = "", "", [], []

    def on_text(self, full):
        self.text = full

    def on_reasoning(self, full):
        self.reasoning = full

    def on_tool(self, name, summary):
        self.tools.append((name, summary))

    def on_trim(self, rep):
        self.trims.append(rep)

    def on_usage(self):
        pass


def _setup(project, script):
    prov = P.Provider()
    srv = FakeServer(script)
    srv.install(prov)
    prov.models, prov.windows = ["m1", "m2"], {"m1": 65536}
    store = logmem.LogStore(project.logs_dir, project.index_path)
    ctx = tools.ToolContext(workspace=project.workspace, write_roots=project.write_roots(), store=store)
    return prov, srv, ctx


def test_tool_round_then_answer(project):
    prov, srv, ctx = _setup(project, [
        tool_reply("Write", {"path": "hello.txt", "content": "hi there"}),
        text_reply("Wrote hello.txt.", reasoning="plan: write the file"),
    ])
    ui = UI()
    reply, status = asyncio.run(prov.run_turn(project, "make hello.txt", ctx, ui))
    assert status == "ok" and reply == "Wrote hello.txt."
    assert (project.workspace / "hello.txt").read_text() == "hi there"
    assert ui.tools == [("Write", "hello.txt")] and ui.reasoning == "plan: write the file"
    roles = [m["role"] for m in project.wire]
    assert roles == ["user", "assistant"]      # kept context is chat only
    assert "reasoning_content" not in project.wire[-1]
    # second request carried the tool result and no private keys
    sent = srv.requests[1]["messages"]
    assert sent[0]["role"] == "system" and sent[-1]["role"] == "tool"
    assert all(not k.startswith("_") for m in sent for k in m)
    assert project.data["context_tokens"] == 1200 and project.data["calls"] == 2
    log = "".join(p.read_text() for p in project.logs_dir.glob("*.log"))
    for tag in ("[chat] user", "[chat] assistant", "[reasoning] assistant",
                "[system] system prompt", "[tool schemas] tools", "[request] model request",
                "[tool call] [file write] Write", "[tool result] [file write result] Write",
                "[usage] model usage"):
        assert tag in log
    assert "make hello.txt" in log and "hi there" in log and "Wrote hello.txt." in log


def test_thinking_params_sent_and_dropped_when_rejected(project):
    def reject(body):
        return httpx.Response(400, json={"error": {"message": "unknown field chat_template_kwargs",
                                                   "type": "invalid_request_error"}})
    prov, srv, ctx = _setup(project, [reject, text_reply("ok")])
    project.data["thinking"] = "high"
    reply, status = asyncio.run(prov.run_turn(project, "hi", ctx, UI()))
    assert status == "ok" and prov.think_rejected
    assert srv.requests[0]["reasoning_effort"] == "high"
    assert srv.requests[0]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "high"}
    assert "reasoning_effort" not in srv.requests[1]


def test_thinking_off_and_auto():
    assert P.thinking_param(None) == {}
    assert P.thinking_param("off") == {"chat_template_kwargs": {"enable_thinking": False}}


def test_error_keeps_wire_valid(project):
    def boom(body):
        return httpx.Response(500, json={"error": {"message": "server exploded"}})
    prov, srv, ctx = _setup(project, [tool_reply("Read", {"path": "nope.txt"}), boom])
    reply, status = asyncio.run(prov.run_turn(project, "read it", ctx, UI()))
    assert status == "error" and "Error" in reply
    assert [m["role"] for m in project.wire] == ["user", "assistant"]
    assert "Error" in project.wire[-1]["content"]


def test_heal_adds_missing_tool_results():
    wire = [{"role": "user", "content": "x"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "function": {"name": "Bash", "arguments": "not json"}},
                {"id": "b", "function": {"name": "Bash", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "done"}]
    P.Provider.heal(wire)
    assert [m.get("tool_call_id") for m in wire[2:]] == ["a", "b"]
    assert wire[1]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_trim_at_cap_during_turn(project):
    for n in range(8):
        project.wire.extend([{"role": "user", "content": f"q{n} " + "z" * 6000, "_ts": "2026-11-20T09:00:00"},
                             {"role": "assistant", "content": f"a{n}"}])
    prov, srv, ctx = _setup(project, [text_reply("fine")])
    prov.windows["m1"] = 16_000
    ui = UI()
    reply, status = asyncio.run(prov.run_turn(project, "next", ctx, ui))
    assert status == "ok" and ui.trims
    users = [m["content"] for m in project.wire if m["role"] == "user"]
    assert len(users) == 4 and users[-1].endswith("next")
    system = srv.requests[0]["messages"][0]["content"]
    assert "2026-11-20" in system and "date_search" in system


def test_models_and_window_discovery(project, monkeypatch):
    prov = P.Provider()
    srv = FakeServer([], models=[{"id": "llama", "meta": {"n_ctx_train": 131072}}, {"id": "qwen"}])
    prov.client = httpx.AsyncClient(transport=httpx.MockTransport(srv.handler))
    assert asyncio.run(prov.refresh_models()) == ["llama", "qwen"]
    assert prov.window_for("llama") == 131072 and prov.window_for("qwen") == P.context.DEFAULT_WINDOW
    assert prov.model_for(project) == "llama"


def test_web_tools_are_logged_with_source_tags_in_full(project, monkeypatch):
    prov, srv, ctx = _setup(project, [
        tool_reply("WebSearch", {"query": "local models"}),
        tool_reply("WebFetch", {"url": "https://example.com/page"}, call_id="call_2"),
        text_reply("done"),
    ])
    long_result = "x" * 5000

    async def fake_dispatch(ctx, name, args):
        return long_result if name == "WebFetch" else "search result"

    monkeypatch.setattr(P.tools, "dispatch", fake_dispatch)
    reply, status = asyncio.run(prov.run_turn(project, "look it up", ctx, UI()))
    assert status == "ok" and reply == "done"
    log = "".join(p.read_text() for p in project.logs_dir.glob("*.log"))
    assert "[tool call] [websearch query] WebSearch" in log
    assert "[tool result] [websearch result] WebSearch" in log
    assert "[tool call] [webfetch query] WebFetch" in log
    assert "[tool result] [webfetch result] WebFetch" in log
    assert long_result in log
    assert [m["role"] for m in project.wire] == ["user", "assistant"]


def test_tool_calls_run_in_order(project, monkeypatch):
    prov, srv, ctx = _setup(project, [])
    order = []

    async def fake_dispatch(ctx, name, args):
        order.append(("start", args["n"]))
        await asyncio.sleep(0.01)
        order.append(("end", args["n"]))
        return "ok"

    monkeypatch.setattr(P.tools, "dispatch", fake_dispatch)
    calls = [{"id": f"c{n}", "type": "function",
              "function": {"name": "Read", "arguments": '{"n": %d}' % n}} for n in (1, 2)]
    asyncio.run(prov._run_tools(calls, ctx, project))
    assert order == [("start", 1), ("end", 1), ("start", 2), ("end", 2)]


def test_max_tokens_is_clamped_to_window(project):
    prov, srv, ctx = _setup(project, [text_reply("ok")])
    prov.windows["m1"] = 4096
    reply, status = asyncio.run(prov.run_turn(project, "hi", ctx, UI()))
    assert status == "ok"
    assert 0 < srv.requests[0]["max_tokens"] < 4096


def test_max_tokens_grows_with_the_window(project):
    for window, want in ((32_768, 16_384), (65_536, 32_768)):
        prov, srv, ctx = _setup(project, [text_reply("ok")])
        prov.windows["m1"] = window
        asyncio.run(prov.run_turn(project, "hi", ctx, UI()))
        assert srv.requests[0]["max_tokens"] == want


def _broken_call(name, raw, finish):
    chunks = tool_reply(name, {})
    chunks[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] = raw
    del chunks[1]
    chunks[1]["choices"][0]["finish_reason"] = finish
    return chunks


def test_cut_off_call_is_not_run_and_the_model_is_told(project, monkeypatch):
    ran = []

    async def fake_dispatch(ctx, name, args):
        ran.append(name)
        return "ok"

    monkeypatch.setattr(P.tools, "dispatch", fake_dispatch)
    cases = [("Write", '{"content": "<html>KEEPME", "path": "ga', "length", "token limit"),
             ("Write", "", "length", "token limit"),
             ("Write", '{"path": "game.html", "content": "<ht', "stop", "not a valid JSON object")]
    for name, raw, finish, want in cases:
        prov, srv, ctx = _setup(project, [_broken_call(name, raw, finish), text_reply("ok")])
        ui = UI()
        reply, status = asyncio.run(prov.run_turn(project, "write it", ctx, ui))
        assert status == "ok" and ran == []
        assert ui.tools == [("Write", "(incomplete call, not run)")]
        sent = srv.requests[1]["messages"]
        assert sent[-1]["role"] == "tool" and "NOT run" in sent[-1]["content"] and want in sent[-1]["content"]
        assert sent[-2]["tool_calls"][0]["function"]["arguments"] == "{}"    # history stays valid JSON
    log = "".join(p.read_text() for p in project.logs_dir.glob("*.log"))
    assert "KEEPME" in log      # the text that did arrive is not lost


def test_complete_calls_still_run(project, monkeypatch):
    ran = []

    async def fake_dispatch(ctx, name, args):
        ran.append((name, args))
        return "ok"

    monkeypatch.setattr(P.tools, "dispatch", fake_dispatch)
    # no parameters at all; and a whole call before one that was cut off
    both = _broken_call("Edit", '{"path": "b", "old": "x', "length")
    both[0]["choices"][0]["delta"]["tool_calls"][0].update(index=1, id="call_2")
    both.insert(0, tool_reply("Read", {"path": "a"})[0])
    both[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] = '{"path": "a"}'
    for script in (_broken_call("LogDates", "", "tool_calls"), both):
        prov, srv, ctx = _setup(project, [script, text_reply("ok")])
        asyncio.run(prov.run_turn(project, "go", ctx, UI()))
    assert ran == [("LogDates", {}), ("Read", {"path": "a"})]


def test_cut_off_write_is_saved_and_can_be_continued(project):
    prov, srv, ctx = _setup(project, [
        _broken_call("Write", '{"path": "g.js", "content": "a\\nb\\nhalf a li', "length"),
        _broken_call("Append", '{"path": "g.js", "content": "c\\nd\\nhal', "length"),
        tool_reply("Append", {"path": "g.js", "content": "e\n"}),
        text_reply("done")])
    ui = UI()
    reply, status = asyncio.run(prov.run_turn(project, "write it", ctx, ui))
    assert status == "ok" and reply == "done"
    assert (project.workspace / "g.js").read_text() == "a\nb\nc\nd\ne\n"
    assert ui.tools[0] == ("Write", "g.js (cut off; saving what arrived)")
    sent = srv.requests[1]["messages"]
    assert "Created" in sent[-1]["content"] and "ends with:\na\nb\n" in sent[-1]["content"]
    assert json.loads(sent[-2]["tool_calls"][0]["function"]["arguments"]) == {"path": "g.js", "content": "a\nb\n"}


def test_cut_off_write_never_replaces_an_existing_file(project):
    prov, srv, ctx = _setup(project, [
        tool_reply("Write", {"path": "g.js", "content": "whole\n"}),
        _broken_call("Write", '{"path": "g.js", "content": "new\\nhal', "length"),
        text_reply("ok")])
    asyncio.run(prov.run_turn(project, "write it", ctx, UI()))
    assert (project.workspace / "g.js").read_text() == "whole\n"
    sent = srv.requests[2]["messages"]
    assert "already exists" in sent[-1]["content"]
    assert sent[-2]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_write_is_saved_when_the_server_goes_away(project):
    chunks = _broken_call("Write", '{"path": "g.js", "content": "a\\nb\\nhal', "length")[:1]
    chunks.append({"error": {"message": "this instance is draining"}})
    prov, srv, ctx = _setup(project, [chunks])
    reply, status = asyncio.run(prov.run_turn(project, "write it", ctx, UI()))
    assert status == "error" and (project.workspace / "g.js").read_text() == "a\nb\n"
    assert "draining" in reply and "`g.js` is unfinished" in project.wire[-1]["content"]


def test_many_cut_offs_fit_a_small_window(project):
    """Each part and its thinking would otherwise pile up until the turn dies over the window."""
    def cut(name, n):
        step = _broken_call(name, json.dumps({"path": "g.js", "content": f"part {n}\n" + "x = 1;\n" * 4000})[:-2] + "hal", "length")
        step.insert(0, {**step[0], "choices": [{"index": 0, "delta": {"reasoning_content": "hmm " * 5000}}]})
        return step
    prov, srv, ctx = _setup(project, [cut("Write", 0)] + [cut("Append", n) for n in range(1, 6)] + [text_reply("done")])
    prov.windows = {"m1": 32768}
    reply, status = asyncio.run(prov.run_turn(project, "write it", ctx, UI()))
    assert (status, reply) == ("ok", "done")
    text = (project.workspace / "g.js").read_text()
    assert [l for l in text.splitlines() if l.startswith("part")] == [f"part {n}" for n in range(6)]
    assert text.count("x = 1;\n") == 24000


@pytest.mark.parametrize("failures, ok", [(2, True), (3, False)])
def test_connection_failures_are_retried_before_the_first_chunk(monkeypatch, failures, ok):
    monkeypatch.setattr(P, "CONNECTION_BACKOFF", (0.0, 0.0))
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) <= failures:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, content=b'data: {"n": 1}\n\ndata: [DONE]\n\n')

    prov = P.Provider()
    prov.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def collect():
        return [c async for c in prov._stream({})]

    if ok:
        assert asyncio.run(collect()) == [{"n": 1}]
    else:
        with pytest.raises(httpx.ConnectError):
            asyncio.run(collect())
    assert len(calls) == 3


def _stream_response(chunks, suffix=""):
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + suffix
    return lambda request: httpx.Response(200, text=body)


@pytest.mark.parametrize("suffix", ["", "data: {broken\n\n", "data: []\n\n"])
def test_invalid_stream_does_not_commit_tools(project, suffix):
    events = tool_reply("Write", {"path": "no", "content": "wrong\n"})[:2]
    prov, srv, ctx = _setup(project, [_stream_response(events, suffix)])
    reply, status = asyncio.run(prov.run_turn(project, "go", ctx, UI()))
    assert status == "error" and "stream" in reply
    assert not (project.workspace / "no").exists()
    assert len(srv.requests) == 1


def test_finish_reason_without_done_is_valid(project):
    prov, srv, ctx = _setup(project, [_stream_response(text_reply("ok"))])
    assert asyncio.run(prov.run_turn(project, "go", ctx, UI())) == ("ok", "ok")


@pytest.mark.parametrize("finish", [None, "length", "content_filter"])
def test_partial_text_visible_on_error(project, finish):
    chunks = text_reply("partial text")[:2]
    chunks[-1]["choices"][0]["finish_reason"] = finish
    prov, srv, ctx = _setup(project, [_stream_response(chunks)])
    reply, status = asyncio.run(prov.run_turn(project, "go", ctx, UI()))
    assert status == "error" and "partial text" in reply and "Error" in reply


def test_storage_error_stops_turn(project, monkeypatch):
    prov, srv, ctx = _setup(project, [text_reply("ok")])

    def fail():
        raise OSError("disk full")

    monkeypatch.setattr(project, "save", fail)
    reply, status = asyncio.run(prov.run_turn(project, "go", ctx, UI()))
    assert status == "error" and "disk full" in reply
    assert not srv.requests and project.wire[-1]["content"].endswith("go")


def test_duplicate_argument_cannot_change_destination(project):
    bad = _broken_call("Write", '{"path":"a","path":"b","content":"x"}', "tool_calls")
    prov, srv, ctx = _setup(project, [bad, text_reply("corrected")])
    reply, status = asyncio.run(prov.run_turn(project, "go", ctx, UI()))
    assert status == "ok" and reply == "corrected"
    assert "NOT run" in srv.requests[-1]["messages"][-1]["content"]
    assert not list(project.workspace.iterdir())


def test_repeated_grep_warns_then_stops_and_retains_progress(project):
    script = [tool_reply("Write", {"path": "progress", "content": "saved"})]
    script.extend(tool_reply("Grep", {"pattern": "missing"}, f"g{i}") for i in range(4))
    prov, srv, ctx = _setup(project, script)
    reply, status = asyncio.run(prov.run_turn(project, "search", ctx, UI()))
    assert status == "stopped" and len(srv.requests) == 5
    assert "Change the pattern" in srv.requests[3]["messages"][-1]["content"]
    assert "Grep" in reply and "progress" in reply
    assert (project.workspace / "progress").read_text() == "saved"
    assert project.wire[-1]["content"] == reply
    assert [m["role"] for m in project.wire] == ["user", "assistant"]
    srv.script.append(text_reply("continued"))
    assert asyncio.run(prov.run_turn(project, "resume", ctx, UI())) == ("continued", "ok")


def test_failed_edits_group_by_file(project):
    (project.workspace / "a").write_text("original")
    script = [tool_reply("Read", {"path": "a"})]
    script.extend(tool_reply("Edit", {"path": "a", "old": f"missing{i}", "new": "x"})
                  for i in range(4))
    prov, srv, ctx = _setup(project, script)
    reply, status = asyncio.run(prov.run_turn(project, "edit", ctx, UI()))
    assert status == "stopped" and "Edit failed repeatedly for a" in reply
    assert "exact, unique" in srv.requests[3]["messages"][-1]["content"]
    assert (project.workspace / "a").read_text() == "original"


def test_read_rechecks_disk_and_does_not_repeat_visible_page(project):
    path = project.workspace / "a"
    path.write_text("x" * 500)
    read = tool_reply("Read", {"path": "a"})

    def change(body):
        from fake_server import sse
        path.write_text("y" * 500)
        return sse(read)

    prov, srv, ctx = _setup(project, [read, read, change, text_reply("done")])
    assert asyncio.run(prov.run_turn(project, "read", ctx, UI())) == ("done", "ok")
    assert "verified unchanged" in srv.requests[2]["messages"][-1]["content"]
    assert "y" * 500 in srv.requests[3]["messages"][-1]["content"]
    assert not any("_read" in msg for req in srv.requests for msg in req["messages"])


def test_successful_edits_reset_repetitions(project):
    path = project.workspace / "f"
    path.write_text("a")
    read = tool_reply("Read", {"path": "f"})
    edit = tool_reply("Edit", {"path": "f", "old": "a", "new": "b"})
    prov, srv, ctx = _setup(project, [read] * 3 + [edit] + [read] * 3 + [text_reply("done")])
    assert asyncio.run(prov.run_turn(project, "edit", ctx, UI())) == ("done", "ok")
    assert path.read_text() == "b"


def test_batch_counts_once_and_alternating_loops_stop(project):
    guard = P.TurnGuard()
    for i in range(7):
        guard.begin_round()
        for _ in range(5):
            guard.observe("Grep", {}, "same", i % 2)
        guard.finish_round()
        assert bool(guard.stop_reason) == (i == 6)


def test_response_reserve_refits_and_rejects_impossible_prompt(project):
    prov, srv, ctx = _setup(project, [text_reply("ok")])
    prov.windows["m1"] = 4096
    project.wire.extend([{"role": "user", "content": "older" * 900},
                         {"role": "assistant", "content": "answer"}])
    assert asyncio.run(prov.run_turn(project, "new", ctx, UI())) == ("ok", "ok")
    assert srv.requests[0]["max_tokens"] >= 1024
    reply, status = asyncio.run(prov.run_turn(project, "x" * 9000, ctx, UI()))
    assert status == "stopped" and "1,024-token reply" in reply
    assert len(srv.requests) == 1


def test_round_limit_reports_stop(project, monkeypatch):
    monkeypatch.setattr(P, "MAX_TOOL_ROUNDS", 1)
    prov, srv, ctx = _setup(project, [tool_reply("Read", {"path": "missing"})])
    reply, status = asyncio.run(prov.run_turn(project, "go", ctx, UI()))
    assert status == "stopped" and "limit of 1" in reply


def test_model_grep_aliases_use_native_search(project):
    (project.workspace / "main.py").write_text("First\nCall(1)\n")
    script = [tool_reply("grep", {"pattern": "call(", "include": "*.py",
                                  "-i": True, "-F": True, "-B": 1, "-n": True}),
              text_reply("found")]
    prov, srv, ctx = _setup(project, script)
    ui = UI()
    assert asyncio.run(prov.run_turn(project, "search", ctx, ui)) == ("found", "ok")
    result = srv.requests[1]["messages"][-1]["content"]
    assert "main.py:2:Call(1)" in result and "main.py-1-First" in result
    assert [name for name, _ in ui.tools] == ["Grep"]


def test_tool_rounds_checkpoint_only_at_boundaries(project, monkeypatch):
    prov, srv, ctx = _setup(project, [
        tool_reply("Write", {"path": "a", "content": "a"}),
        tool_reply("Read", {"path": "a"}),
        tool_reply("Edit", {"path": "a", "old": "a", "new": "b"}),
        text_reply("done"),
    ])
    calls = []
    save = project.save

    def record():
        calls.append([m["role"] for m in project.wire])
        save()

    monkeypatch.setattr(project, "save", record)
    assert asyncio.run(prov.run_turn(project, "go", ctx, UI())) == ("done", "ok")
    assert calls == [["user"], ["user", "assistant"]]
    assert (project.workspace / "a").read_text() == "b"
    transcript = next(project.logs_dir.glob("*.log")).read_text()
    headers = [line for line in transcript.splitlines() if line.startswith("### [")]
    assert sum("[tool result]" in line for line in headers) == 3


def test_long_output_logged_once_and_readable(project, monkeypatch):
    import re
    output = "unique-left-marker" + "x" * 40000 + "unique-right-marker\n"
    prov, srv, ctx = _setup(project, [tool_reply("Read", {"path": "a"}), text_reply("done")])

    async def fake(*args):
        return output

    monkeypatch.setattr(tools, "dispatch", fake)
    assert asyncio.run(prov.run_turn(project, "read", ctx, UI())) == ("done", "ok")
    content = srv.requests[-1]["messages"][-1]["content"]
    ref = re.search(r"ref=([0-9@+-]+)", content)[1]
    assert tools.log_read(ctx, ref).startswith("unique-left-marker")
    assert tools.log_read(ctx, ref, 40000).endswith("unique-right-marker\n")
    assert not list(project.spill_dir.iterdir())
    assert next(project.logs_dir.glob("*.log")).read_text().count("unique-left-marker") == 1


def test_api_profiles(project):
    prov, srv, ctx = _setup(project, [text_reply("ok") for _ in range(4)])
    srv.models = [
        dict(id="s", meta={"n_ctx": 8192}, status={}, architecture={}, max_model_len=8192,
             context_length=8192, max_context_length=8192),
        dict(id="l", owned_by="llamacpp"), dict(id="v", owned_by="vllm"),
        dict(id="other", supported_parameters=["num_ctx", "max_completion_tokens"]),
    ]
    asyncio.run(prov.refresh_models())
    project.data["context_limits"] = dict(total=8192, thinking=256, response=1024)
    for model, profile, field in [("s", "strata", "reasoning_budget_tokens"),
                                  ("l", "llama", "reasoning_budget_tokens"),
                                  ("v", "vllm", "thinking_token_budget"),
                                  ("other", "generic", None)]:
        project.data["model"] = model
        assert prov.limits_for(project).profile == profile
        assert asyncio.run(prov.run_turn(project, "hi", ctx, UI()))[1] == "ok"
        body = srv.requests[-1]
        if field:
            assert body[field] == 256 and body["max_tokens"] == 1024
        else:
            assert body["num_ctx"] == 8192 and body["max_completion_tokens"] == 1024
            assert "max_tokens" not in body and "reasoning_budget_tokens" not in body


def test_custom_fork_limits(project):
    prov, srv, ctx = _setup(project, [text_reply("ok")])
    project.data.update(thinking="off", context_limits=dict(total=100000, thinking=300,
                        api_total="options.num_ctx", api_thinking="options.thinking"))
    asyncio.run(prov.run_turn(project, "hello", ctx, UI()))
    assert srv.requests[0]["options"] == {"num_ctx": 100000}


def test_call_limit_blocks_write(project):
    prov, srv, ctx = _setup(project, [tool_reply("Write", dict(path="bad", content="x"*500))])
    project.data["context_limits"] = {"tool_call": 10}
    reply, status = asyncio.run(prov.run_turn(project, "write", ctx, UI()))
    assert status == "stopped" and "F8" in reply and not (project.workspace / "bad").exists()


def test_adaptive_results(project, monkeypatch):
    async def dispatch(*args):
        return "x" * 40000
    monkeypatch.setattr(tools, "dispatch", dispatch)
    prov, srv, ctx = _setup(project, [tool_reply("Grep", {}), text_reply("ok")])
    project.data["context_limits"] = {"result_Grep": 256, "cpt": 3}
    assert asyncio.run(prov.run_turn(project, "find", ctx, UI()))[1] == "ok"
    result = srv.requests[1]["messages"][-1]["content"]
    assert "log_read ref=" in result and len(result) <= 768


@pytest.mark.parametrize("key", ["answer", "thinking"])
def test_local_stream_cap(project, key):
    prov, srv, ctx = _setup(project, [text_reply("abcdefghijk", reasoning="abcdefghijk")])
    project.data["context_limits"] = {key: 2, "cpt": 2}
    reply, status = asyncio.run(prov.run_turn(project, "test", ctx, UI()))
    assert status == "stopped" and "F8" in reply
    if key == "answer":
        assert reply.startswith("abcd\n")
    assert "abcde" not in reply


def test_zero_chat_keeps_current_request(project):
    prov, srv, ctx = _setup(project, [text_reply("ok")])
    project.wire.extend([{"role": "user", "content": "old"}, {"role": "assistant", "content": "old"}])
    project.data["context_limits"] = {"chat": 0}
    asyncio.run(prov.run_turn(project, "new", ctx, UI()))
    msgs = srv.requests[0]["messages"]
    assert len(msgs) == 2 and msgs[-1]["content"].endswith("new")
