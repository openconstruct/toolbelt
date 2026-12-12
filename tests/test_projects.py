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
