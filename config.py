"""Paths and config.json. config.json holds only ip, endpoint and key."""

from __future__ import annotations

import fcntl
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
LOG_LIMIT = 2 * 1024 * 1024
LOG_BACKUPS = 3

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
    """Bounded diagnostic history. Never raises."""
    try:
        import time
        DATA.mkdir(parents=True, exist_ok=True)
        msg = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {line}\n".encode("utf-8", "replace")
        with (DATA / ".diagnostics.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if APP_LOG.exists() and APP_LOG.stat().st_size + len(msg) > LOG_LIMIT:
                for i in reversed(range(LOG_BACKUPS)):
                    source = APP_LOG if not i else APP_LOG.with_suffix(f".log.{i}")
                    if source.is_file():
                        source.replace(APP_LOG.with_suffix(f".log.{i + 1}"))
            with APP_LOG.open("ab") as fh:
                fh.write(msg[:LOG_LIMIT])
    except Exception:
        pass
