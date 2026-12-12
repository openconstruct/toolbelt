"""Paths and config.json. config.json holds only ip, endpoint and key."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = (Path(os.environ["TOOLBELT_DATA"]).expanduser().resolve()
        if os.environ.get("TOOLBELT_DATA") else ROOT / "data")
CONFIG_PATH = Path(os.environ.get("TOOLBELT_CONFIG") or ROOT / "config.json")
PROJECTS_DIR = DATA / "projects"
TRASH_DIR = DATA / "trash"
TOKEN_LOG = DATA / "token_usage.csv"
APP_LOG = DATA / "toolbelt.log"

DEFAULTS = {"ip": "127.0.0.1:8080", "endpoint": "/v1", "key": ""}


class ConfigError(RuntimeError):
    pass


def load() -> dict:
    """The config, written with defaults on first run."""
    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(json.dumps(DEFAULTS, indent=2) + "\n")
        os.chmod(CONFIG_PATH, 0o600)
    try:
        cfg = json.loads(CONFIG_PATH.read_text())
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{CONFIG_PATH} is not valid JSON: {exc}") from exc
    if not isinstance(cfg, dict) or not str(cfg.get("ip") or "").strip():
        raise ConfigError(f"{CONFIG_PATH} needs an \"ip\" (host:port of the inference server).")
    return {k: str(cfg.get(k) or DEFAULTS[k]).strip() if k != "key"
            else str(cfg.get("key") or "").strip() for k in DEFAULTS}


def base_url(cfg: dict | None = None) -> str:
    """http://ip/endpoint. ip may carry its own scheme."""
    cfg = cfg or load()
    host = cfg["ip"].rstrip("/")
    if "://" not in host:
        host = "http://" + host
    path = "/" + cfg["endpoint"].strip("/") if cfg["endpoint"].strip("/") else ""
    return host + path


def log(line: str) -> None:
    """Append-only breadcrumb. Never raises."""
    try:
        import time
        DATA.mkdir(parents=True, exist_ok=True)
        with APP_LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {line}\n")
    except Exception:
        pass
