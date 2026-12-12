"""Every test runs against a throwaway data dir and config."""

import json
import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="toolbelt-test-"))
os.environ["TOOLBELT_DATA"] = str(_TMP / "data")
os.environ["TOOLBELT_CONFIG"] = str(_TMP / "config.json")
(_TMP / "config.json").write_text(json.dumps({"ip": "127.0.0.1:9", "endpoint": "/v1", "key": "sk-test"}))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402


@pytest.fixture
def project(tmp_path, monkeypatch):
    import config
    import projects
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(config, "TRASH_DIR", tmp_path / "trash")
    return projects.create("Test Project")
