import datetime as dt
import gzip
import sqlite3

import pytest

import config
import context
import logfiles
import logmem
import projects
import storage
import tools


NOW = dt.date(2026, 12, 16)
OLD = dt.datetime(2026, 12, 9, 2, 3)


def test_seven_day_archive_boundary_and_recovery(project):
    paths = [logmem.append_entry(project.logs_dir, "[chat] user", f"question {i}", OLD + dt.timedelta(days=i))
             for i in range(8)]
    data = paths[0].read_bytes()
    assert logfiles.archive_logs(project.logs_dir, NOW) == 1
    assert not paths[0].exists() and all(p.exists() for p in paths[1:])
    archive = paths[0].with_suffix(".log.gz")
    assert gzip.decompress(archive.read_bytes()) == data
    assert logfiles.archive_logs(project.logs_dir, NOW) == 0
    assert len(projects._chat_from_logs(project.root)["messages"]) == 8
    paths[0].write_bytes(data)
    assert logfiles.archive_logs(project.logs_dir, NOW) == 1
    assert not paths[0].exists()
    paths[0].write_bytes(b"newer")
    with pytest.raises(OSError, match="Conflicting"):
        logfiles.archive_logs(project.logs_dir, NOW)
    assert paths[0].read_bytes() == b"newer" and gzip.decompress(archive.read_bytes()) == data


def test_failed_archive_leaves_original(project, monkeypatch):
    path = logmem.append_entry(project.logs_dir, "user", "precious", OLD)
    data = path.read_bytes()
    real = logfiles._hash

    def mismatch(stream, dest=None):
        return real(stream, dest) if dest else b"mismatch"

    monkeypatch.setattr(logfiles, "_hash", mismatch)
    with pytest.raises(OSError, match="verification"):
        logfiles.archive_logs(project.logs_dir, NOW)
    assert list(project.logs_dir.iterdir()) == [path] and path.read_bytes() == data


def test_archive_changed_source_is_not_deleted(project, monkeypatch):
    path = logmem.append_entry(project.logs_dir, "user", "start", OLD)
    real = logfiles._hash

    def change(stream, dest=None):
        digest = real(stream, dest)
        if dest:
            with path.open("ab") as f:
                f.write(b"latest")
        return digest

    monkeypatch.setattr(logfiles, "_hash", change)
    with pytest.raises(OSError, match="changed"):
        logfiles.archive_logs(project.logs_dir, NOW)
    assert path.read_bytes().endswith(b"latest")
    assert not path.with_suffix(".log.gz").exists()


def test_rebuild_and_lookup_gzip_log(project):
    text = "alpha café 🌙\n" * 200 + "searchablekey"
    logmem.append_entry(project.logs_dir, "user", text, OLD)
    logmem.append_entry(project.logs_dir, "assistant", "recent day", OLD + dt.timedelta(days=1))
    store = logmem.LogStore(project.logs_dir, project.index_path)
    hit = store.search("searchablekey")[0]
    ref = logmem.ref(hit)
    assert store.db.execute("SELECT text FROM chunks LIMIT 1").fetchone()[0] is None
    assert logfiles.archive_logs(project.logs_dir, NOW) == 1
    assert store.index() == 0
    assert store.search("searchablekey")[0] == hit
    store.close()
    project.index_path.unlink()
    store = logmem.LogStore(project.logs_dir, project.index_path)
    ctx = tools.ToolContext(project.workspace, [project.workspace], store)
    try:
        assert hit["text"] in tools.log_read(ctx, ref)
        assert "searchablekey" in tools.log_read(ctx, "2026-12-09")
        assert "searchablekey" in tools.date_search(ctx, "2026-12-09", query="searchablekey")
        assert "2026-12-09  1 entries" in tools.log_dates(ctx)
        assert "recent day" in tools.log_search(ctx, "recent")
        assert store.index() == 0
    finally:
        store.close()


def test_result_ref_survives_archive_and_paging(project):
    text = "λ" * 1200 + "\n### [2026-01-01 01:11] user\n#\u200b## [body]\n\n"
    _, ref = logfiles.append(project.logs_dir, "result", text, OLD, tool_id="id")
    assert logfiles.read_page(project.logs_dir, ref, 0, 10000) == text
    logfiles.archive_logs(project.logs_dir, NOW)
    first = logfiles.read_page(project.logs_dir, ref, 0, 1000)
    assert "start=1000" in first
    assert first[:1000] + logfiles.read_page(project.logs_dir, ref, 1000, 1000) == text


def test_legacy_index_is_replaced_and_compacted(project):
    db = sqlite3.connect(project.index_path)
    db.executescript("""CREATE VIRTUAL TABLE chunks USING fts5(text);
        CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT);
        INSERT INTO meta VALUES('embedder','fts|chunk=512');
        INSERT INTO chunks VALUES('obsolete');""")
    db.close()
    logmem.append_entry(project.logs_dir, "user", "important", OLD)
    assert "compacted" in storage.maintain(project, "compact")
    store = logmem.LogStore(project.logs_dir, project.index_path)
    try:
        assert store.search("important") and not store.search("obsolete")
    finally:
        store.close()


def test_spill_cleanup_preserves_references_and_unrecognized_files(project):
    spill = project.spill_dir
    live = context.spill(spill, "live", "active")
    old = context.spill(spill, "old", "history")
    stale = context.spill(spill, "stale", "unused")
    other = spill / "user-deadbeef01.txt"
    other.write_text("unrecognized")
    project.add_message("user", str(live))
    project.save()
    logmem.append_entry(project.logs_dir, "user", str(old), OLD)
    logfiles.archive_logs(project.logs_dir, NOW)
    assert "Removed 1" in storage.maintain(project, "spills")
    assert live.exists() and old.exists() and other.exists() and not stale.exists()
    project.open()
    try:
        with pytest.raises(RuntimeError):
            storage.maintain(project, "spills")
    finally:
        project.release()


def test_diagnostic_rotation(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "APP_LOG", tmp_path / "toolbelt.log")
    monkeypatch.setattr(config, "LOG_LIMIT", 50)
    for i in range(10):
        config.log(f"entry {i}")
    assert "entry 9" in config.APP_LOG.read_text()
    assert "entry 6" in (tmp_path / "toolbelt.log.3").read_text()
    assert len(list(tmp_path.glob("toolbelt.log*"))) == 4


def test_trash_only_removes_confirmed_projects(project, tmp_path):
    custom = tmp_path / "external"
    first = projects.create("first", str(custom))
    first_path = projects.delete(first)
    reviewed = storage.trash_items()
    second_path = projects.delete(projects.create("second"))
    unrelated = config.TRASH_DIR / "unrelated"
    unrelated.mkdir()
    assert "1 trashed" in storage.empty_trash(reviewed)
    assert not first_path.exists()
    assert custom.exists() and second_path.exists() and unrelated.exists()
    assert "Daily logs" in storage.report(project)


def test_large_archived_result_pages_fit_context(project):
    import re
    value = ("λ" * 300001) + "\n### [2026-12-02 13:30] user\nend\n"
    _, ref = logfiles.append(project.logs_dir, "result", value, OLD, tool_id="x")
    logfiles.archive_logs(project.logs_dir, NOW)
    ctx = tools.ToolContext(project.workspace, [project.workspace], project_root=project.root)
    start, pieces = 0, []
    for _ in range(20):
        page = tools.log_read(ctx, ref, start=start)
        assert len(page) <= context.TOOL_OUTPUT_MAX
        footer = re.search(r"\n\[call log_read .* start=(\d+) to continue\]$", page)
        if not footer:
            pieces.append(page)
            break
        pieces.append(page[:footer.start()])
        start = int(footer[1])
    assert "".join(pieces) == value


def test_background_maintenance_once_per_day_and_index_reuse(project):
    old = dt.datetime.now() - dt.timedelta(days=10)
    original = logmem.append_entry(project.logs_dir, "user", "archivable", old)
    store = logmem.LogStore(project.logs_dir, project.index_path)
    try:
        assert store.index() == 1
        assert store.maintain() == 1
        assert not original.exists()
        assert store.maintain() == store.index() == 0
        assert store.search("archivable")[0]["date"] == old.date().isoformat()
    finally:
        store.close()
