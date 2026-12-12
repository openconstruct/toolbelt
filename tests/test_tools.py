import json
import asyncio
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
