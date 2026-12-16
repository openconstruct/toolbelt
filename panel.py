"""The side panel: system specs, endpoint health, context gauge, token usage.

Ported from Domicile's expression pane, minus the expression buffer.
"""

from __future__ import annotations

import csv
import socket
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

from textual.containers import Vertical
from textual.widgets import Static

import config
import context
import limits

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

try:
    from textual_plotext import PlotextPlot
except Exception:  # pragma: no cover
    PlotextPlot = None


def bar(label: str, pct: float, width: int = 14) -> str:
    pct = max(0.0, min(100.0, pct))
    fill = int(round(pct / 100 * width))
    colour = "red" if pct >= 90 else "yellow" if pct >= 70 else "green"
    return f"{label:<4}[{colour}]{'█' * fill}{'░' * (width - fill)}[/{colour}] {pct:>3.0f}%"


def cpu_temp():
    if psutil is not None:
        try:
            temps = psutil.sensors_temperatures()
            for key in ("coretemp", "k10temp", "zenpower", "acpitz", "cpu_thermal", "cpu-thermal"):
                if temps.get(key):
                    return max(t.current for t in temps[key] if t.current)
        except Exception:
            pass
    try:
        for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
            raw = (zone / "temp").read_text().strip()
            if raw:
                return int(raw) / 1000.0
    except Exception:
        pass
    return None


def gpu_line() -> str | None:
    """One line per NVIDIA GPU, if nvidia-smi is present. Cheap enough at 2 s."""
    import shutil
    import subprocess
    if not shutil.which("nvidia-smi"):
        return None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
        rows = []
        for i, ln in enumerate(r.stdout.strip().splitlines()):
            util, used, total = (float(x) for x in ln.split(","))
            rows.append(bar(f"gpu{i}" if i else "gpu", util) + f"  [dim]vram[/dim] {used / 1024:.1f}/{total / 1024:.0f}G")
        return "\n".join(rows) or None
    except Exception:
        return None


def endpoint_health() -> tuple[str, str, str]:
    """(colour, label, host) from a TCP connect to the configured ip."""
    try:
        url = urlparse(config.base_url())
        host, port = url.hostname, url.port or (443 if url.scheme == "https" else 80)
    except Exception as exc:
        return "red", f"config: {exc}", "?"
    t0 = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=2.5):
            pass
        ms = (time.monotonic() - t0) * 1000
        return ("yellow" if ms > 1200 else "green"), f"{ms:.0f}ms", f"{host}:{port}"
    except Exception:
        return "red", "down", f"{host}:{port}"


_TOKEN_CACHE = (None, None)


def token_series():
    """Hourly input+output totals over the last 24 h, from data/token_usage.csv."""
    global _TOKEN_CACHE
    try:
        st = config.TOKEN_LOG.stat()
    except OSError:
        return None
    stamp = (st.st_mtime_ns, st.st_size, int(time.time() // 300))
    if _TOKEN_CACHE[0] == stamp:
        return _TOKEN_CACHE[1]
    now = time.time()
    buckets = defaultdict(lambda: [0, 0])
    try:
        with config.TOKEN_LOG.open(newline="") as fh:
            for row in csv.reader(fh):
                if len(row) < 4 or row[0] == "ts":
                    continue
                try:
                    ts = time.mktime(time.strptime(row[0][:19], "%Y-%m-%dT%H:%M:%S"))
                    inp, out = int(row[2]), int(row[3])
                except ValueError:
                    continue
                if now - ts <= 24 * 3600:
                    b = buckets[int(ts // 3600)]
                    b[0] += inp
                    b[1] += out
    except OSError:
        return None
    hours = sorted(buckets)
    data = None if not hours else (
        [time.strftime("%H", time.localtime(h * 3600)) for h in hours],
        [buckets[h][0] for h in hours], [buckets[h][1] for h in hours])
    _TOKEN_CACHE = (stamp, data)
    return data


def k(n: int) -> str:
    return f"{n / 1_000_000:.1f}M" if n >= 1_000_000 else f"{n / 1000:.1f}k" if n >= 1000 else str(n)


class SidePanel(Vertical):
    DEFAULT_CSS = """
    SidePanel { width: 46; border-left: solid $primary; }
    SidePanel.collapsed { display: none; }
    SidePanel #tb-graph { height: 12; min-height: 8; }
    SidePanel Static { padding: 0 1; }
    SidePanel .section { color: $accent; text-style: bold; margin-top: 1; }
    """

    def __init__(self, screen_ref, *a, **kw):
        super().__init__(*a, **kw)
        self.chat = screen_ref          # the ChatScreen: project, provider, model
        self._health = ("dim", "?", "")
        self._gpu = None
        self._tick = 0
        self._proc = psutil.Process() if psutil is not None else None

    def compose(self):
        yield Static("system", classes="section")
        yield Static(id="tb-sys")
        yield Static("model", classes="section")
        yield Static(id="tb-model")
        yield Static("context", classes="section")
        yield Static(id="tb-ctx")
        yield Static("tokens", classes="section")
        yield Static(id="tb-tokens")
        if PlotextPlot is not None:
            yield PlotextPlot(id="tb-graph")

    def on_mount(self) -> None:
        self.set_interval(2.0, self.refresh_all)
        self.run_worker(self._probe, thread=True, group="health")
        self.refresh_all(force=True)

    def _probe(self) -> None:
        self._health = endpoint_health()
        self._gpu = gpu_line()

    def refresh_all(self, force: bool = False) -> None:
        if self.has_class("collapsed") and not force:
            return
        self._tick += 1
        if self._tick % 5 == 0:
            self.run_worker(self._probe, thread=True, exclusive=True, group="health")
        self.refresh_sys()
        self.refresh_project()
        if force or self._tick % 5 == 0:
            self.refresh_graph()

    def refresh_sys(self) -> None:
        lines = []
        if psutil is not None:
            lines.append(bar("cpu", psutil.cpu_percent()) + f"  [dim]{psutil.cpu_count()} cores[/dim]")
            vm = psutil.virtual_memory()
            lines.append(bar("ram", vm.percent) + f"  [dim]{vm.used / 2**30:.1f}/{vm.total / 2**30:.0f}G[/dim]")
            lines.append(bar("dsk", psutil.disk_usage(str(config.DATA if config.DATA.exists() else Path.home())).percent))
            extras = []
            t = cpu_temp()
            if t is not None:
                extras.append(f"[dim]temp[/dim] {t:.0f}°C")
            if self._proc is not None:
                try:
                    extras.append(f"[dim]toolbelt[/dim] {self._proc.memory_info().rss / 2**20:.0f}MB")
                except Exception:
                    pass
            if extras:
                lines.append("  ".join(extras))
        else:
            lines.append("[dim]install psutil for system stats[/dim]")
        if self._gpu:
            lines.append(self._gpu)
        c, lat, host = self._health
        lines.append(f"[{c}]●[/{c}] {host} [dim]{lat}[/dim]")
        self.query_one("#tb-sys", Static).update("\n".join(lines))

    def refresh_project(self) -> None:
        scr = self.chat
        prov, proj = scr.app.provider, scr.project
        model = prov.model_for(proj) if prov else (proj.data.get("model") or "?")
        policy = prov.limits_for(proj) if prov else limits.Limits(limits.saved(proj.data))
        window = policy.total
        known = policy.reported or "total" in policy.values
        think = proj.data.get("thinking") or "auto"
        if prov and prov.think_rejected:
            think += " [red](rejected by server)[/red]"
        self.query_one("#tb-model", Static).update(
            f"{model or '[red]none[/red]'}\n[dim]window[/dim] {k(window)}"
            f"{'' if known else ' [dim](default)[/dim]'}   [dim]think[/dim] {think}")

        d = proj.data
        cpt = policy.cpt
        used = d.get("context_tokens") or 0
        est = context.estimate_tokens(proj.wire, cpt) + (
            int(prov.overhead_chars(proj) / cpt) if prov else 0)
        cap = int(policy.prompt * policy.trim_at / 100)
        pct = 100 * used / window if window else 0
        turns = len(context.turn_starts(proj.wire))
        tr = d.get("trimmed") or {}
        lines = [bar("ctx", pct),
                 f"[dim]last call[/dim] {k(used)}  [dim]est. now[/dim] ~{k(est)}",
                 f"[dim]trim at[/dim] {k(cap)}  [dim]keeps[/dim] {policy.keep_turns} turns",
                 f"[dim]in context[/dim] {turns} turns, {len(proj.wire)} msgs"]
        if tr.get("count"):
            ds = tr.get("dates") or []
            span = f"{ds[0]}..{ds[-1]}" if len(ds) > 1 else (ds[0] if ds else "")
            lines.append(f"[dim]in logs[/dim] {tr['count']} msgs {span}")
        self.query_one("#tb-ctx", Static).update("\n".join(lines))

        self.query_one("#tb-tokens", Static).update(
            f"[dim]project[/dim] in {k(int(d.get('tokens_in') or 0))}  "
            f"out {k(int(d.get('tokens_out') or 0))}  [dim]calls[/dim] {d.get('calls') or 0}")

    def refresh_graph(self) -> None:
        if PlotextPlot is None:
            return
        try:
            w = self.query_one("#tb-graph", PlotextPlot)
        except Exception:
            return
        plt = w.plt
        plt.clear_data()
        plt.clear_figure()
        w.border_title = "tokens / 24h"
        data = token_series()
        if data is None:
            plt.text("no usage yet", 0.5, 0.5)
        else:
            labels, inp, out = data
            xs = list(range(len(labels)))
            plt.plot(xs, inp, label="in", marker="braille")
            plt.plot(xs, out, label="out", marker="braille")
            plt.xticks(xs, labels)
        w.refresh()
