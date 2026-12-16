import datetime as dt

import pytest

import config
import logmem
import projects
import sandbox


def test_create_list_delete(project):
    assert project.workspace.is_dir() and project.logs_dir.is_dir()
    other = projects.create("Test Project")                # same name -> new slug
    assert other.slug == "test-project-2"
    assert {p.slug for p in projects.list_projects()} == {"test-project", "test-project-2"}
    dest = projects.delete(other)
    assert dest.parent == config.TRASH_DIR and (dest / "project.json").exists()
    assert [p.slug for p in projects.list_projects()] == ["test-project"]


def test_custom_workspace_and_refusals(project, tmp_path):
    p = projects.create("Repo", str(tmp_path / "myrepo"))
    assert p.workspace == (tmp_path / "myrepo").resolve() and p.workspace.is_dir()
    assert p.write_roots() == [p.workspace]
    with pytest.raises(sandbox.SandboxConfigError):
        projects.create("Home", "~")


def test_projects_do_not_share_memory(project):
    other = projects.create("Other")
    when = dt.datetime(2026, 11, 10, 12, 0)
    logmem.append_entry(project.logs_dir, "user", "the kubernetes ingress is broken", when)
    logmem.append_entry(other.logs_dir, "user", "baking sourdough bread", when)
    a = logmem.LogStore(project.logs_dir, project.index_path)
    b = logmem.LogStore(other.logs_dir, other.index_path)
    assert all("sourdough" not in h["text"] for h in a.search("sourdough bread"))
    assert all("kubernetes" not in h["text"] for h in b.search("kubernetes ingress"))
    assert "kubernetes" in a.search("kubernetes ingress")[0]["text"]
    a.close()
    b.close()


def test_display_messages_capped(project):
    for i in range(projects.DISPLAY_KEEP + 20):
        project.add_message("user", str(i))
    assert len(project.messages) == projects.DISPLAY_KEEP and project.messages[-1]["text"] == str(projects.DISPLAY_KEEP + 19)


def test_corrupt_project_json_does_not_break_listing(project):
    bad = config.PROJECTS_DIR / "bad"
    bad.mkdir(parents=True)
    (bad / "project.json").write_text("[]")
    assert [p.slug for p in projects.list_projects()] == [project.slug]


def test_display_messages_are_chat_only(project):
    project.add_message("tool", "⚙ Bash echo hi")
    project.add_message("user", "hi")
    assert [m["role"] for m in project.messages] == ["user"]


def test_import_dir(project, tmp_path):
    repo = tmp_path / "my-repo"
    repo.mkdir()
    imported = projects.import_dir(str(repo))
    assert imported.name == "my-repo"
    assert imported.workspace == repo.resolve()
    assert projects.import_dir(str(repo)).slug == imported.slug
    with pytest.raises(ValueError):
        projects.import_dir(str(tmp_path / "missing"))


def test_recovery_preserves_original_and_chat(project):
    project.add_message("user", "important")
    project.wire.append({"role": "user", "content": "important"})
    project.save()
    path = project.root / "project.json"
    path.write_bytes(b'{"damaged":')
    restored, = projects.list_projects()
    assert restored.recovered and path.read_bytes() == b'{"damaged":'
    assert restored.open()
    try:
        assert restored.messages[0]["text"] == restored.wire[0]["content"] == "important"
        assert next(project.root.glob("project.damaged-*")).read_bytes() == b'{"damaged":'
        assert not projects.list_projects()[0].recovered
    finally:
        restored.release()


def test_bad_fields_do_not_break_listing(project):
    projects.create("other")
    path = project.root / "project.json"
    path.write_text('{"updated":null,"tokens_in":1e999,"thinking":[],"messages":[{}],'
                    '"trimmed":{"count":{},"dates":[[],null,"2026-12-01"]},'
                    '"wire":[{"role":"tool","tool_call_id":[]},{"role":"user","content":"ok","_ts":{}}]}')
    found = {p.slug: p for p in projects.list_projects()}
    data = found[project.slug].data
    assert len(found) == 2 and data["thinking"] is None and data["tokens_in"] == 0
    assert data["trimmed"] == {"count": 0, "dates": ["2026-12-01"]}
    assert data["wire"] == [{"role": "user", "content": "ok"}]


def test_open_lock_and_stale_list(project):
    other, = projects.list_projects()
    project.open()
    try:
        for operation in (other.open, other.save, lambda: projects.delete(other)):
            with pytest.raises(OSError, match="another instance"):
                operation()
        project.add_message("user", "new")
        project.save()
    finally:
        project.release()
    with pytest.raises(OSError, match="changed"):
        other.save()
    other.open()
    try:
        assert other.messages[-1]["text"] == "new"
    finally:
        other.release()


def test_failed_open_releases_lock(project, tmp_path):
    path = tmp_path / "imported"
    other = projects.create("external", str(path))
    path.rmdir()
    with pytest.raises(OSError, match="unavailable"):
        other.open()
    assert not path.exists()
    path.mkdir()
    other.open()
    other.release()


def test_corrupt_primary_and_backup_are_reported(project):
    for name in ("project.json", "project.backup.json"):
        (project.root / name).write_text("{")
    errors = []
    assert projects.list_projects(errors) == []
    assert project.slug in errors[0]


def test_legacy_chat_recovery_excludes_tools_and_reasoning(project):
    (project.root / "project.backup.json").unlink()
    (project.root / "project.json").write_text("{")
    for label, text in (("[chat] user", "hello"), ("[reasoning] assistant", "hidden"),
                        ("[tool result] Read", "not chat"), ("[chat] assistant", "world")):
        logmem.append_entry(project.logs_dir, label, text)
    restored, = projects.list_projects()
    assert restored.open() == "daily logs"
    try:
        assert [m["text"] for m in restored.messages] == ["hello", "world"]
        assert [m["content"] for m in restored.wire] == ["hello", "world"]
    finally:
        restored.release()
