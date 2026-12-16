import json
import asyncio
import os
import shutil

import pytest

import config
import diffstore
import sandbox
import tools


@pytest.fixture
def ctx(project):
    return tools.ToolContext(workspace=project.workspace, write_roots=project.write_roots())


def run(ctx, name, **args):
    return asyncio.run(tools.dispatch(ctx, name, args))


def test_write_read_edit_in_workspace(ctx):
    assert "Created" in run(ctx, "Write", path="a.py", content="x = 0\n")
    (ctx.workspace / "a.py").write_text("x = 1\n")                        # changed behind our back
    assert "DENIED" in run(ctx, "Write", path="a.py", content="x = 2\n")
    (ctx.workspace / "b.py").write_text("never read\n")
    assert "DENIED" in run(ctx, "Edit", path="b.py", old="never", new="now")
    assert "x = 1" in run(ctx, "Read", file_path="a.py")                  # alias accepted
    assert "Edited" in run(ctx, "Edit", path="a.py", old="x = 1", new="x = 3")
    assert (ctx.workspace / "a.py").read_text() == "x = 3\n"


def test_writes_outside_workspace_are_refused(ctx, tmp_path):
    out = run(ctx, "Write", path=str(tmp_path / "outside.txt"), content="no")
    assert out.startswith("DENIED") and not (tmp_path / "outside.txt").exists()


def test_config_is_unreadable(ctx):
    assert "DENIED" in run(ctx, "Read", path=str(config.CONFIG_PATH))


def test_glob_and_grep(ctx):
    (ctx.workspace / "pkg").mkdir()
    (ctx.workspace / "pkg" / "m.py").write_text("def needle():\n    pass\n")
    (ctx.workspace / "n.md").write_text("nothing\n")
    assert "m.py" in run(ctx, "Glob", pattern="**/*.py")
    assert "n.md" not in run(ctx, "Glob", pattern="**/*.py")
    assert "needle" in run(ctx, "Grep", pattern="def need")
    assert "m.py" in run(ctx, "Grep", pattern="needle", output_mode="files_with_matches")
    (ctx.workspace / ".diff" / "pkg").mkdir(parents=True)
    (ctx.workspace / ".diff" / "pkg" / "m.py").write_text("def oldneedle():\n    pass\n")
    assert ".diff" not in run(ctx, "Glob", pattern="**/*.py")
    assert "oldneedle" not in run(ctx, "Grep", pattern="oldneedle")


def test_unknown_tool_and_missing_arg(ctx):
    assert run(ctx, "Nope").startswith("ERROR: unknown tool")
    assert "missing required argument" in run(ctx, "Write", path="x")


bwrap_ok = shutil.which("bwrap") and sandbox.bwrap_probe()[0]


@pytest.mark.skipif(not bwrap_ok, reason="bubblewrap unavailable")
def test_bash_is_confined_to_workspace(ctx, tmp_path):
    out = run(ctx, "Bash", command="echo hi > made.txt && cat made.txt | tr a-z A-Z && pwd")
    assert "HI" in out and str(ctx.workspace) in out
    assert (ctx.workspace / "made.txt").exists()
    target = config.ROOT / "tests" / "escape-probe.txt"      # outside the workspace, not under /tmp
    out = run(ctx, "Bash", command=f"touch {target}")
    assert "[exit" in out and not target.exists()
    out = run(ctx, "Bash", command=f"cat {config.CONFIG_PATH}")
    assert "sk-test" not in out
    outside = tmp_path / "bash-outside.txt"
    outside.write_text("bash outside secret\n")
    out = run(ctx, "Bash", command=f"cat {outside}")
    assert "bash outside secret" not in out


@pytest.mark.skipif(not bwrap_ok, reason="bubblewrap unavailable")
def test_bash_timeout_kills(ctx):
    out = run(ctx, "Bash", command="sleep 5", timeout_s=1)
    assert "timed out" in out


def test_append_adds_to_a_file_already_seen(ctx):
    assert "does not exist" in run(ctx, "Append", path="a.py", content="x\n")
    run(ctx, "Write", path="a.py", content="a\n")
    assert "now 2 lines" in run(ctx, "Append", path="a.py", content="b\n")
    assert (ctx.workspace / "a.py").read_text() == "a\nb\n"
    (ctx.workspace / "b.py").write_text("unread")
    assert "DENIED" in run(ctx, "Append", path="b.py", content="x")


def test_partial_write_args():
    f = tools.partial_write_args
    whole = json.dumps({"path": "a", "content": 'x = "\\n"\nsecond \u00e9 \U0001f600 line\nthird'})
    for end in range(len(whole)):       # wherever it is cut: whole lines of the real text, or nothing
        got = f("Write", whole[:end])
        if got:
            full = json.loads(whole)["content"]
            assert got["path"] == "a" and full.startswith(got["content"])
            got["content"].encode("utf-8")
    assert f("Write", whole[:-4])["content"] == 'x = "\\n"\nsecond \u00e9 \U0001f600 line\n'
    assert f("Append", '{"file_path": "a", "content": "one\\ntw')["content"] == "one\n"
    assert f("Write", '{"content": "one\\n", "path": "src/ma') is None       # path cut short
    assert f("Write", '{"path": "src/ma') is None and f("Write", "") is None
    assert f("Edit", '{"path": "a", "old": "x", "new": "y') is None


def test_schemas_are_complete():
    names = [s["function"]["name"] for s in tools.schemas()]
    assert names == ["Read", "Write", "Append", "Edit", "Glob", "Grep", "Bash", "WebSearch", "WebFetch",
                     "log_search", "date_search", "log_dates", "log_read"]
    assert set(names) == set(tools._IMPL)


def test_config_and_env_do_not_leak_through_search(ctx, tmp_path):
    (ctx.workspace / ".env").write_text("TOKEN=env-secret\n")
    assert "DENIED" in run(ctx, "Read", path=".env")
    assert "env-secret" not in run(ctx, "Grep", pattern="env-secret", path=str(ctx.workspace))
    assert ".env" not in run(ctx, "Glob", pattern="**/*", path=str(ctx.workspace))
    out = run(ctx, "Grep", pattern="sk-test", path=str(config.CONFIG_PATH.parent))
    assert "sk-test" not in out


def test_atomic_write_does_not_follow_planted_temp_symlink(ctx, tmp_path, monkeypatch):
    victim = tmp_path / "victim.txt"
    victim.write_text("original\n")
    (ctx.workspace / ".new.txt.tmp-deadbeef").symlink_to(victim)
    tokens = iter(["deadbeef", "cafebabe"])
    monkeypatch.setattr(diffstore.secrets, "token_hex", lambda n: next(tokens))
    assert "Created" in run(ctx, "Write", path="new.txt", content="hello\n")
    assert victim.read_text() == "original\n"
    assert (ctx.workspace / "new.txt").read_text() == "hello\n"
    assert not (ctx.workspace / "new.txt").is_symlink()


def test_webfetch_refuses_non_public_addresses(ctx):
    out = run(ctx, "WebFetch", url="http://127.0.0.1:9/secret")
    assert out.startswith("DENIED") and "non-public" in out


def test_reads_are_confined_to_project_directory(ctx, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside secret\n")
    assert "DENIED" in run(ctx, "Read", path=str(outside))
    assert "outside secret" not in run(ctx, "Grep", pattern="outside secret", path=str(tmp_path))
    assert tools.SHELL_MAX_OUTPUT == 80_000


def _probe(tmp_path):
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    ctx = tools.ToolContext(workspace=ws, write_roots=[ws])
    return ws, ctx


def test_nested_env_files_are_masked(tmp_path):
    ws, ctx = _probe(tmp_path)
    (ws / "sub" / ".env").write_text("KEY=hidden-value\n")
    (ws / "sub" / "real.txt").write_text("KEY=linked-value\n")
    (ws / ".env.local").symlink_to(ws / "sub" / "real.txt")
    out = tools.bash(ctx, "cat sub/.env .env.local sub/real.txt; true")
    assert "-value" not in out


@pytest.mark.parametrize("have_rg", [True, False])
def test_grep_context_does_not_leak_env(tmp_path, monkeypatch, have_rg):
    ws, ctx = _probe(tmp_path)
    (ws / "sub" / ".env").write_text("KEY=hidden-value\nMARK\nKEY2=hidden-value\n")
    (ws / "sub" / "a:1-b").write_text("before\nMARK\nafter\n")
    if not have_rg:
        monkeypatch.setattr(tools, "_have", lambda exe: False)
    out = tools.fs_grep(ctx, "MARK", context=1)
    assert "hidden-value" not in out
    path = ws / "sub" / "a:1-b"
    assert out.splitlines() == [f"{path}-1-before", f"{path}:2:MARK", f"{path}-3-after"]
    assert tools.fs_grep(ctx, "MARK", output_mode="count") == f"{path}:1"
    assert tools.fs_grep(ctx, "MARK", output_mode="files_with_matches") == str(path)


def test_env_command_is_snapshotted():
    assert tools._bash_may_mutate("env rm f.txt")


def test_same_mtime_change_is_detected(tmp_path):
    ws, ctx = _probe(tmp_path)
    f = ws / "f.txt"
    f.write_text("one")
    tools.fs_read(ctx, "f.txt")
    before = f.stat()
    f.write_text("two")
    os.utime(f, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(tools.ToolDenied, match="changed on disk"):
        tools.fs_edit(ctx, "f.txt", "two", "three")


def test_web_fetch_connects_to_the_checked_address(monkeypatch):
    import httpx
    seen = []

    def send(self, request, **kwargs):
        seen.append(request)
        return httpx.Response(200, text="ok", request=request)

    monkeypatch.setattr(tools.socket, "getaddrinfo",
                        lambda *a, **k: [(0, 0, 0, "", ("93.184.216.34", 443))])
    monkeypatch.setattr(httpx.Client, "send", send)
    with tools._pinned_get("https://example.test:8443/x?q=1") as r:
        assert r.status_code == 200
    assert str(seen[0].url) == "https://93.184.216.34:8443/x?q=1"
    assert seen[0].headers["host"] == "example.test:8443"
    assert seen[0].extensions["sni_hostname"] == "example.test"


@pytest.mark.parametrize("name,args", [
    ("Edit", dict(path="a", old="x", new="y", replace_all="false")),
    ("Write", dict(path="a", content=None)),
    ("Write", dict(path="a", file_path="b", content="")),
    ("Read", dict(path="a", offset=True)),
    ("Read", dict(path="a", offset=-1)),
    ("Grep", dict(pattern="x", output_mode="bad")),
    ("Bash", dict(command="echo", timeout_s=float("nan"))),
    ("Bash", dict(command="echo", unexpected=True)),
    ("log_dates", []),
])
def test_invalid_args_never_enter_tool(ctx, name, args, monkeypatch):
    monkeypatch.setitem(tools._IMPL, name, lambda *_: pytest.fail("bad call ran"))
    assert "not run" in asyncio.run(tools.dispatch(ctx, name, args))


@pytest.mark.parametrize("rg", [False, True])
def test_grep_compatible_model_args_and_paging(ctx, monkeypatch, rg):
    if rg and not shutil.which("rg"):
        pytest.skip("ripgrep not installed")
    monkeypatch.setattr(tools, "_have", lambda exe: rg)
    src = ctx.workspace / "source dir"
    src.mkdir()
    code = src / "foo:1.py"
    code.write_text("Call(1)\nCall(2)\n")
    (src / "other.txt").write_text("Call(3)\n")
    args = tools.validate_args("Grep", {"query": "call(", "path": "source dir/*.py",
                                        "-i": True, "-F": True, "-n": False, "limit": 1})
    first = tools.fs_grep(ctx, **args)
    assert first.startswith(f"{code}:Call(1)") and "offset=1" in first
    assert tools.fs_grep(ctx, **args, offset=1) == f"{code}:Call(2)"
    assert "past" in tools.fs_grep(ctx, **args, offset=2)
    assert tools.fs_grep(ctx, **args, output_mode="count") == f"{code}:2"
    assert tools.fs_grep(ctx, **args, output_mode="files_with_matches") == str(code)
    with pytest.raises(ValueError, match="not a file or directory"):
        tools.fs_grep(ctx, "Call", "nonexistent")
    with pytest.raises(RuntimeError, match="literal=true"):
        tools.fs_grep(ctx, "Call(")


@pytest.mark.skipif(not shutil.which("rg"), reason="ripgrep unavailable")
def test_grep_ignored_files_and_lookaround(ctx):
    root = ctx.workspace
    (root / ".git").mkdir()
    (root / ".gitignore").write_text("hidden.py\n")
    (root / "hidden.py").write_text("match(42)\n")
    (root / ".env").write_text("match(secret)\n")
    (root / ".diff").mkdir()
    (root / ".diff" / "old.py").write_text("match(old)\n")
    assert "no_ignore=true" in tools.fs_grep(ctx, "match")
    result = tools.fs_grep(ctx, r"match(?=\()", no_ignore=True)
    assert "match(42)" in result and "secret" not in result and "old" not in result


def test_grep_reports_incomplete_output(ctx, monkeypatch):
    monkeypatch.setattr(tools, "run_process", lambda *a, **kw: {
        "stdout": str(ctx.workspace / "file") + "\x001:partial", "stderr": "",
        "timed_out": False, "truncated": True, "exit_code": 0})
    output = tools.fs_grep(ctx, "token")
    assert "Incomplete search" in output and "partial" not in output
