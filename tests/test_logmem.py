import datetime as dt

import pytest

import logmem
import tools


def _at(day, hh=10, mm=0):
    return dt.datetime.fromisoformat(f"{day}T{hh:02d}:{mm:02d}:00")


@pytest.fixture
def store(tmp_path):
    s = logmem.LogStore(tmp_path / "logs", tmp_path / "logs.db")
    yield s
    s.close()


def test_incremental_index_and_search(store):
    logmem.append_entry(store.logs_dir, "user", "configure the nginx reverse proxy", _at("2026-11-01"))
    logmem.append_entry(store.logs_dir, "assistant", "add proxy_pass to the server block", _at("2026-11-01", 10, 1))
    assert store.index() == 1
    assert store.index() == 0                     # nothing new
    logmem.append_entry(store.logs_dir, "user", "postgres vacuum is slow", _at("2026-11-03"))
    assert store.index() == 1                     # only the appended entry
    hits = store.search("nginx proxy_pass")
    assert hits and "nginx" in hits[0]["text"] and hits[0]["date"] == "2026-11-01"


def test_partial_write_is_not_indexed_until_complete(store):
    logmem.append_entry(store.logs_dir, "user", "first entry", _at("2026-11-02"))
    path = store.logs_dir / "2026-11-02.log"
    with path.open("a") as fh:
        fh.write("### [2026-11-02 10:05] assistant\nhalf writ")
    store.index()
    assert all("half writ" not in h["text"] for h in store.chunks_between("2026-11-02", "2026-11-02")[0])
    with path.open("a") as fh:
        fh.write("ten\n\n")
    store.index()
    texts = " ".join(h["text"] for h in store.chunks_between("2026-11-02", "2026-11-02")[0])
    assert "half written" in texts and texts.count("first entry") == 1


def test_header_lookalike_in_body_does_not_split_entries(store):
    logmem.append_entry(store.logs_dir, "assistant", "### [2026-01-01 00:00] fake header", _at("2026-11-04"))
    store.index()
    page, total = store.chunks_between("2026-11-04", "2026-11-04")
    assert total == 1 and page[0]["stamp"] == "2026-11-04 10:00"


def test_date_range_and_paging(store):
    for i, day in enumerate(["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-05"]):
        logmem.append_entry(store.logs_dir, "user", f"entry {i} about deploys", _at(day))
    ctx = tools.ToolContext(workspace=store.logs_dir, write_roots=[], store=store)
    out = tools.date_search(ctx, "2026-11-02", "2026-11-03")
    assert "entry 1" in out and "entry 2" in out and "entry 0" not in out and "entry 3" not in out
    out = tools.date_search(ctx, "2026-11-01", "2026-11-05", limit=2)
    assert "start=2" in out
    out = tools.date_search(ctx, "2026-11-05", query="deploys")
    assert "entry 3" in out and "entry 0" not in out
    assert "2026-11-05" in tools.log_dates(ctx)
    assert "entry 3" in tools.log_read(ctx, "2026-11-05")
    assert "entry 0" in tools.log_read(ctx, "2026-11-01#0")
    with pytest.raises(ValueError):
        tools.date_search(ctx, "11/02/2026")


def test_recency_only_breaks_ties():
    best_old = 1 / logmem.RRF_K + logmem.recency_bonus("2000-01-01")
    second_today = 1 / (logmem.RRF_K + 1) + logmem.recency_bonus(dt.date.today().isoformat())
    assert best_old > second_today


def test_long_entry_split_on_boundaries_with_header(store):
    words = " ".join(f"word{i}" for i in range(400))            # ~3.5k chars, one entry
    logmem.append_entry(store.logs_dir, "assistant", words, _at("2026-11-06"))
    store.index()
    page, total = store.chunks_between("2026-11-06", "2026-11-06", limit=20)
    assert total > 5
    for h in page:
        assert len(h["text"]) <= logmem.CHUNK_CHARS
        assert h["text"].startswith("### [2026-11-06 10:00] assistant")
        assert h["stamp"] == "2026-11-06 10:00"
        body = h["text"].split("\n", 1)[1]
        assert all(w.startswith("word") and w[4:].isdigit() for w in body.split())   # no cut words
    assert page[1]["text"].split("\n", 1)[0].endswith("(cont.)")


def test_short_entries_are_grouped(store):
    for i in range(6):
        logmem.append_entry(store.logs_dir, "user", f"short note {i}", _at("2026-11-07", 9, i))
    store.index()
    page, total = store.chunks_between("2026-11-07", "2026-11-07")
    assert total == 1 and page[0]["text"].count("### [") == 6


def test_chunk_size_change_rebuilds(tmp_path, monkeypatch):
    s = logmem.LogStore(tmp_path / "logs", tmp_path / "logs.db")
    logmem.append_entry(s.logs_dir, "user", "x " * 400, _at("2026-11-01"))
    n_small = s.index()
    s.close()
    monkeypatch.setattr(logmem, "CHUNK_CHARS", 2000)
    s2 = logmem.LogStore(tmp_path / "logs", tmp_path / "logs.db")
    assert s2.db.execute("select count(*) from chunks").fetchone()[0] == 0
    assert 0 < s2.index() < n_small
    s2.close()


def test_same_size_log_rewrite_is_reindexed(store):
    logmem.append_entry(store.logs_dir, "user", "alpha entry", _at("2026-11-01"))
    store.index()
    path = store.logs_dir / "2026-11-01.log"
    text = path.read_text().replace("alpha", "omega")
    assert len(text) == len(path.read_text())
    path.write_text(text)
    store.index()
    page, _total = store.chunks_between("2026-11-01", "2026-11-01")
    assert "omega" in page[0]["text"] and "alpha" not in page[0]["text"]
