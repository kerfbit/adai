#!/usr/bin/env python3
"""Walk the Roku app on the TV, step by step, and write down what was seen (TD-615).

    roku-metrics-app/tools/test_server.sh start          # a throwaway metrics_api_server with four sessions
    python3 roku-metrics-app/tools/ecp_walk.py --console # the walk; answer each step from what the TV shows

The script drives the TV over ECP (Roku's External Control Protocol, port 8060): it launches the installed
developer app, presses remote keys (`/keypress/...`) and reads which app is in front (`/query/active-app`). It asks
you after each step whether the TV showed what the step describes, and writes the answers to a Markdown report
for TD-615. It never needs the developer password.

The steps: the device and its ECP setting; the launch; Settings (where you point the app at the test server); the
session picker; the chatbot layout, with the text each card should show worked out off the TV by the app's own
logic (the number-formatting comparison); moving the focus; refresh; Sample Quality and its lowest-scoring pairs;
OK on Session Totals; the samples-mode chart on a 300-sample session (its redraw time comes from the debug console
with --console); the LeJEPA layouts; the server stopped (offline) and back (recovery); a session the server drops
(404: the picker opens); and Back leaving the app. --list prints them; --only runs some.

The offline, recovery and eviction steps stop, start and end sessions on the test server through test_server.sh,
so they run only when --server is on this machine (the default) and are skipped otherwise: the walk never stops a
real server.

The TV's "Control by mobile apps" setting (Settings > System > Advanced system settings) decides what ECP may do.
The owner's TV is on "Limited", which accepted the launch for TD-608; if it refuses key presses, the walk stops
and says so.

Standard library only. The expected card text needs the pinned brs-cli (`npm ci` in tests/roku/); without it, or
with --no-expected, the walk goes on without it. Exit codes: 0 the walk finished (whatever the answers); 1 the TV
couldn't be reached or refused a command; 2 a usage error.
"""
from __future__ import annotations

import argparse
import datetime
import ipaddress
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

APP_DIR = Path(__file__).resolve().parent.parent
REPO = APP_DIR.parent
LOGIC_DIR = APP_DIR / "source" / "logic"
TEST_SERVER = APP_DIR / "tools" / "test_server.sh"
DEFAULT_SERVER = "http://127.0.0.1:18081"
REFUSED_HELP = ("The Roku refused the command (HTTP 403). On the TV, Settings > System > Advanced system settings > "
                "Control by mobile apps decides what ECP may do: set it to Enabled (or Permissive) for the walk, and "
                "back afterwards if you like.")


class WalkError(Exception):
    """Something that stops the walk: the TV or server unreachable, a refused command, a bad argument."""


def brs_cli_path() -> Path:
    return REPO / "tests" / "roku" / "node_modules" / ".bin" / "brs-cli"


def default_roku_ip() -> str:
    if os.environ.get("ROKU_IP"):
        return os.environ["ROKU_IP"]
    m = re.search(r'ROKU_IP="\$\{ROKU_IP:-([^}]+)\}"', (APP_DIR / "roku_target.sh").read_text())
    return m.group(1) if m else ""


# --- The session picker ----------------------------------------------------------------------------------------

def picker_rows(listing) -> list[str]:
    """The picker's row order (source/logic/picker.brs's sessionRows): training sessions first, then idle ones,
    each in the server's order."""
    if not isinstance(listing, dict) or not isinstance(listing.get("sessions"), list):
        return []
    training, idle = [], []
    for s in listing["sessions"]:
        if isinstance(s, dict) and s.get("key") is not None:
            (training if s.get("is_training") is True else idle).append(s["key"])
    return training + idle


def picker_keys(rows: list[str], target: str) -> list[str]:
    """Keys that move the picker's focus to target and choose it. Up once per row reaches the top from anywhere
    (the list doesn't wrap), so this doesn't depend on where the focus starts."""
    if target not in rows:
        raise WalkError(f"the server doesn't list a session {target!r} (it lists {', '.join(rows) or 'none'})")
    return ["Up"] * len(rows) + ["Down"] * rows.index(target) + ["Select"]


# --- ECP ---------------------------------------------------------------------------------------------------------

def parse_device_info(xml_text: str) -> dict:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return {}
    return {child.tag: (child.text or "").strip() for child in root}


class Ecp:
    def __init__(self, host: str, port: int = 8060, timeout: float = 5, key_gap: float = 0.6):
        self.host, self.port, self.timeout, self.key_gap = host, port, timeout, key_gap

    def _request(self, method: str, path: str) -> tuple[int, str]:
        url = f"http://{self.host}:{self.port}{path}"
        req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, ""
        except (urllib.error.URLError, OSError) as e:
            raise WalkError(f"couldn't reach the Roku's ECP at {self.host}:{self.port} ({e}). Is the TV on, at that "
                            "address, and on the same network?") from None

    def _checked(self, method: str, path: str) -> str:
        status, body = self._request(method, path)
        if status == 403:
            raise WalkError(f"{method} {path}: {self._refused_why()}")
        if status not in (200, 204):
            raise WalkError(f"{method} {path}: the Roku answered HTTP {status}")
        return body

    def _refused_why(self) -> str:
        """Why a command was refused. TD-615, on the owner's TV: in permissive mode a key was still refused once an
        earlier Back had left the app, so the setting isn't always the reason."""
        try:
            status, body = self._request("GET", "/query/device-info")
            mode = parse_device_info(body).get("ecp-setting-mode", "") if status == 200 else ""
            status, body = self._request("GET", "/query/active-app")
            app = ET.fromstring(body).find("app") if status == 200 else None
        except (WalkError, ET.ParseError):
            return REFUSED_HELP
        if mode not in ("permissive", "enabled") or app is None or app.get("id") == "dev":
            return REFUSED_HELP
        return (f"The Roku refused the command (HTTP 403) although its ECP setting is {mode}: the app isn't in front "
                f"(the TV shows {(app.text or '').strip() or 'something else'}). An earlier Back may have left it. "
                "Rerun from this step with --only.")

    def device_info(self) -> dict:
        return parse_device_info(self._checked("GET", "/query/device-info"))

    def active_app(self) -> dict:
        try:
            app = ET.fromstring(self._checked("GET", "/query/active-app")).find("app")
        except ET.ParseError:
            return {}
        if app is None:
            return {}
        return {"id": app.get("id", ""), "name": (app.text or "").strip()}

    def launch_dev(self) -> None:
        self._checked("POST", "/launch/dev")

    def keys(self, keys: list[str]) -> None:
        for k in keys:
            self._checked("POST", "/keypress/" + urllib.parse.quote(k, safe=""))
            if self.key_gap:
                time.sleep(self.key_gap)


# --- The debug console (port 8085): the chart's redraw time ----------------------------------------------------

CHART_LINE = re.compile(r"LossChart: redrew (\d+) nodes in (\d+) ms")


def chart_timing(lines: list[str]) -> Optional[dict]:
    """Summarize LossChart's "redrew N nodes in M ms" console lines, or None if there are none."""
    found = [(int(m.group(1)), int(m.group(2))) for m in (CHART_LINE.search(l) for l in lines) if m]
    if not found:
        return None
    most = max(n for n, _ in found)
    return {"count": len(found), "max_ms": max(ms for _, ms in found),
            "median_ms": statistics.median(ms for _, ms in found), "max_nodes": most,
            "max_ms_at_max_nodes": max(ms for n, ms in found if n == most)}


class Console:
    """Reads the Roku's BrightScript console (one client at a time) into lines, in the background."""

    def __init__(self, host: str, port: int = 8085):
        self.lines: list[str] = []
        self.error = ""
        self._stop = threading.Event()
        self._host, self._port = host, port
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            with socket.create_connection((self._host, self._port), timeout=5) as s:
                s.settimeout(0.5)
                buf = b""
                while not self._stop.is_set():
                    try:
                        data = s.recv(4096)
                    except socket.timeout:
                        continue
                    if not data:
                        break
                    buf += data
                    *done, buf = buf.split(b"\n")
                    self.lines.extend(l.decode("utf-8", "replace").rstrip("\r") for l in done)
        except OSError as e:
            self.error = f"couldn't read the debug console at {self._host}:{self._port} ({e})"

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)


# --- The metrics server ------------------------------------------------------------------------------------------

class Server:
    """The metrics_api_server the TV watches, as this machine reaches it. tool is test_server.sh, or None when the
    server isn't the local test server (then the steps that stop, start or end sessions are skipped)."""

    def __init__(self, url: str, tool: Optional[Path]):
        self.url = url.rstrip("/")
        self.tool = tool

    def get(self, path: str):
        try:
            with urllib.request.urlopen(self.url + path, timeout=5) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            return None

    def rows(self) -> list[str]:
        listing = self.get("/api/sessions")
        if listing is None:
            raise WalkError(f"couldn't list the sessions at {self.url}. Is the test server running "
                            f"(roku-metrics-app/tools/test_server.sh start)?")
        return picker_rows(listing)

    def run(self, *args: str) -> str:
        r = subprocess.run(["bash", str(self.tool), *args], capture_output=True, text=True)
        if r.returncode != 0:
            raise WalkError(f"test_server.sh {' '.join(args)} failed: {(r.stderr or r.stdout).strip()}")
        return r.stdout.strip()


def is_local(url: str) -> bool:
    host = urllib.parse.urlparse(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# --- What the cards should show --------------------------------------------------------------------------------

def _brs_string(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def expected_screen(current, lejepa, sample_quality, key: str, brs_cli: Optional[Path] = None) -> list[str]:
    """Each visible card's title, value, sub line, stats and table, as the app's own logic (source/logic/, run by
    brs-cli off the TV) works them out from these responses. Time-based fields (ETA, elapsed, throughput) move
    on, so they won't match the TV exactly."""
    cli = brs_cli or brs_cli_path()
    if not cli.exists():
        raise WalkError(f"brs-cli isn't installed ({cli}); run `npm ci` in tests/roku/")
    lit = lambda v: _brs_string(json.dumps(v))  # noqa: E731
    main = "\n".join([
        "sub Main()",
        f"    current = ParseJson({lit(current)})",
        f"    lj = ParseJson({lit(lejepa)})",
        f"    sq = ParseJson({lit(sample_quality)})",
        f"    key = {_brs_string(key)}",
        "    isL = isLejepaSession(current, key)",
        "    d = cardsDisplay(current, lj, isL, key)",
        "    d.sampleQuality = sampleQualityDisplay(latestSampleQuality(sq))",
        "    layout = cardLayout(isL)",
        '    print "@@ " + d.badge.text',
        "    for each card in dashboardCards()",
        "        if layout[card.id].visible",
        "            c = cardContent(card.id, d)",
        "            line = c.title",
        '            if c.value <> invalid then line = line + ": " + c.value.text',
        '            if c.hint <> "" then line = line + "   [" + c.hint + "]"',
        '            print "@@ " + line',
        '            if c.sub <> "" then print "@@     " + c.sub',
        "            for each s in c.stats",
        '                print "@@     " + s.label + ": " + s.text',
        "            end for",
        "            if c.table <> invalid",
        "                for each r in c.table.rows",
        "                    cells = []",
        "                    for i = 0 to r.cells.count() - 1",
        '                        cells.push(c.table.head[i] + " " + r.cells[i].text)',
        "                    end for",
        '                    print "@@     " + r.label + ": " + cells.join("   ")',
        "                end for",
        "            end if",
        "        end if",
        "    end for",
        "end sub",
        "",
    ])
    with tempfile.TemporaryDirectory(prefix="adai_roku_expected_") as work:
        main_path = Path(work) / "expected_main.brs"
        main_path.write_text(main)
        files = sorted(str(p) for p in LOGIC_DIR.rglob("*.brs")) + [str(main_path)]
        r = subprocess.run([str(cli), "-c", "0", *files], cwd=work, capture_output=True, text=True, timeout=120)
    lines = [l[3:] for l in r.stdout.splitlines() if l.startswith("@@ ")]
    if r.returncode != 0 or not lines:
        raise WalkError(f"brs-cli couldn't work out the expected screen: {(r.stderr or r.stdout).strip()[-800:]}")
    return lines


# --- The report --------------------------------------------------------------------------------------------------

@dataclass
class Report:
    device: dict = field(default_factory=dict)
    entries: list = field(default_factory=list)
    chart: Optional[dict] = None
    notes: list = field(default_factory=list)

    def add(self, step_id: str, title: str, result: str, note: str) -> None:
        self.entries.append({"id": step_id, "title": title, "result": result, "note": note})

    def markdown(self) -> str:
        cell = lambda s: str(s).replace("|", "\\|").replace("\n", " ")  # noqa: E731
        d = self.device
        out = [f"# Roku app walk-through, {datetime.date.today().isoformat()}", "",
               f"- TV: {d.get('model-name', '?')}, Roku OS {d.get('software-version', '?')}, developer mode "
               f"{d.get('developer-enabled', '?')}, ECP setting {d.get('ecp-setting-mode', '?')}", ""]
        out += ["| Step | Check | Result | Note |", "|---|---|---|---|"]
        out += [f"| {e['id']} | {cell(e['title'])} | {e['result']} | {cell(e['note'])} |" for e in self.entries]
        count = lambda r: sum(1 for e in self.entries if e["result"] == r)  # noqa: E731
        out += ["", f"{count('pass')} passed, {count('fail')} failed, {count('not checked')} not checked, "
                    f"{count('skipped')} skipped."]
        if self.chart:
            c = self.chart
            out += ["", f"Chart redraws (debug console): {c['count']}, the slowest {c['max_ms']} ms, median "
                        f"{c['median_ms']} ms; the largest {c['max_nodes']} nodes, at most {c['max_ms_at_max_nodes']} ms."]
        out += [f"\n{n}" for n in self.notes]
        return "\n".join(out) + "\n"


# --- The steps ---------------------------------------------------------------------------------------------------

@dataclass
class Step:
    id: str
    title: str
    look_for: str
    run: Callable  # run(ctx) -> None (then ask), or (result, note) when the step checks for itself
    needs_tool: bool = False
    unattended_keys: list = field(default_factory=list)  # what a person would press before answering


class Context:
    def __init__(self, ecp: Ecp, server: Server, report: Report, settle: float, expected: bool,
                 console: Optional[Console], tv_server: str, out: Callable[[str], None]):
        self.ecp, self.server, self.report = ecp, server, report
        self.settle, self.expected, self.console, self.tv_server, self.out = settle, expected, console, tv_server, out

    def wait(self, seconds: float) -> None:
        if seconds and self.settle:
            time.sleep(seconds)

    def pick(self, key: str) -> None:
        """Open the picker (Rewind; it does nothing while the picker is already open) and choose key."""
        self.ecp.keys(["Rev"])
        self.wait(self.settle)
        self.ecp.keys(picker_keys(self.server.rows(), key))
        self.wait(self.settle)

    def show_expected(self, key: str) -> None:
        if not self.expected:
            return
        current = self.server.get(f"/api/sessions/{key}/metrics/current")
        lejepa = self.server.get(f"/api/sessions/{key}/metrics/lejepa")
        quality = self.server.get(f"/api/sessions/{key}/metrics/sample-quality")
        try:
            lines = expected_screen(current, lejepa, quality, key)
        except WalkError as e:
            self.out(f"  (no expected text: {e})")
            return
        self.out("  Each card should show (worked out off the TV; time-based fields move on):")
        for l in lines:
            self.out("    " + l)


def _probe(ctx: Context):
    info = ctx.ecp.device_info()
    ctx.report.device = info
    app = ctx.ecp.active_app()
    note = (f"{info.get('model-name', '?')}, Roku OS {info.get('software-version', '?')}, ECP setting "
            f"{info.get('ecp-setting-mode', '?')}, in front: {app.get('name') or app.get('id') or '?'}")
    if info.get("developer-enabled") != "true":
        return "fail", note + "; developer mode is off (deploy.sh can't install)"
    return "pass", note


def _launch(ctx: Context):
    ctx.ecp.launch_dev()
    for _ in range(10):
        ctx.wait(ctx.settle)
        if ctx.ecp.active_app().get("id") == "dev":
            return "pass", "the developer app is in front"
        if not ctx.settle:
            break
    return "fail", f"in front: {ctx.ecp.active_app() or 'nothing'} (is the app installed? run deploy.sh)"


def _keys(*keys: str, after: float = 1.0):
    def run(ctx: Context):
        ctx.ecp.keys(list(keys))
        ctx.wait(after * ctx.settle)
    return run


def _settings(ctx: Context):
    ctx.ecp.keys(["Info"])
    ctx.wait(ctx.settle)


def _chatbot(ctx: Context):
    ctx.pick("walk-chatbot")
    ctx.wait(2 * ctx.settle)
    ctx.show_expected("walk-chatbot")


def _sample_quality(ctx: Context):
    # walk-long's report has the pairs panel's cases. To the right-hand column, its bottom card (Sample Quality),
    # OK; then scroll the pairs.
    ctx.pick("walk-long")
    ctx.ecp.keys(["Right"] * 3 + ["Down"] * 8 + ["Select"])
    ctx.wait(ctx.settle)
    ctx.ecp.keys(["Down", "Down", "Up"])


def _session_totals(ctx: Context):
    # Back closes the pairs panel; Session Totals is two cards above Sample Quality.
    ctx.ecp.keys(["Back", "Up", "Up", "Select"])
    ctx.wait(ctx.settle)


def _chart_samples(ctx: Context):
    ctx.ecp.keys(["Back"])  # close the picker Session Totals opened
    ctx.pick("walk-long")
    ctx.ecp.keys(["Fwd"])
    ctx.wait(3 * ctx.settle)
    if ctx.console:
        t = chart_timing(ctx.console.lines)
        if t:
            ctx.out(f"  Chart redraws so far: {t['count']}, slowest {t['max_ms']} ms, largest {t['max_nodes']} nodes.")
        elif ctx.console.error:
            ctx.out(f"  ({ctx.console.error})")


def _chart_epochs(ctx: Context):
    ctx.ecp.keys(["Fwd"])
    ctx.wait(2 * ctx.settle)


def _lejepa(ctx: Context):
    ctx.pick("lejepa-walk")
    ctx.wait(2 * ctx.settle)
    ctx.show_expected("lejepa-walk")


def _lejepa_first(ctx: Context):
    ctx.pick("lejepa-walk-first")
    ctx.wait(2 * ctx.settle)
    ctx.show_expected("lejepa-walk-first")


def _big_numbers(ctx: Context):
    ctx.pick("walk-big")
    ctx.wait(2 * ctx.settle)
    ctx.show_expected("walk-big")


def _bad_port(ctx: Context):
    ctx.ecp.keys(["Info"])
    ctx.wait(ctx.settle)


def _offline(ctx: Context):
    ctx.out("  " + ctx.server.run("stop"))
    ctx.wait(15 * ctx.settle)


def _recovery(ctx: Context):
    ctx.out("  Starting the test server again (about 15 s)...")
    ctx.server.run("start")
    ctx.wait(15 * ctx.settle)


def _evicted(ctx: Context):
    ctx.pick("walk-long")
    ctx.out("  " + ctx.server.run("end", "walk-long"))
    ctx.wait(40 * ctx.settle)


def _leave(ctx: Context):
    rows = ctx.server.rows()
    if rows:
        ctx.pick(rows[0])  # Back can't leave the picker without a session
    ctx.ecp.keys(["Back"])
    for _ in range(5):
        ctx.wait(ctx.settle)
        app = ctx.ecp.active_app()
        if app.get("id") != "dev":
            return "pass", f"left the app; in front: {app.get('name') or app.get('id') or 'the home screen'}"
        if not ctx.settle:
            break
    return "fail", "the app is still in front after Back on the dashboard"


def steps() -> list[Step]:
    return [
        Step("probe", "The TV, its Roku OS and its ECP setting", "", _probe),
        Step("launch", "The installed app launches over ECP",
             "The splash, then the dashboard (or the picker, with no session chosen yet).", _launch),
        Step("settings", "Settings opens on * and saves the server",
             "Settings opens. Point the app at the test server: OK on Server opens the keyboard, type the address "
             "below; the same for Port; OK on Save. The dialog closes and the picker (or dashboard) loads from the "
             "test server. Check the keyboard dialog draws properly and the rows move with Up/Down.", _settings,
             unattended_keys=["Back"]),
        Step("bad-port", "Settings refuses a port that isn't a number (TD-617)",
             "Settings opens again. OK on Port, type abc, OK: the address line turns red and reads \"Port must be "
             "a number from 1 to 65535\". Down to Save, OK: the dialog stays open and the focus goes back to Port. "
             "Then set Port back to the test server's (18081) and Save: the dialog closes.", _bad_port,
             unattended_keys=["Back"]),
        Step("picker", "The session picker (Rewind)",
             "The picker lists six sessions: walk-chatbot, lejepa-walk, lejepa-walk-first, walk-long and walk-big as "
             "training, then 0-default as idle. Each row shows its key, epoch and loss, nothing clipped.",
             _keys("Rev")),
        Step("chatbot", "The chatbot layout, and its numbers against the off-TV results",
             "The chatbot layout: Validation Loss, Perplexity, Generation Quality and Sample Quality cards, the "
             "three dial gauges and the chart in epochs mode. Compare every card with the text printed above; "
             "number formatting is where a Roku can differ from the simulator.", _chatbot),
        Step("focus", "Moving the focus between cards (arrows)",
             "The focus ring moves right, down twice, left and up, one card each time, never onto a hidden card.",
             _keys("Right", "Down", "Down", "Left", "Up")),
        Step("refresh", "Refresh now (Play/Pause)", "The cards update at once (the updated time changes).",
             _keys("Play")),
        Step("sample-quality", "Sample Quality and its lowest-scoring pairs (OK)",
             "On walk-long, Sample Quality shows LOSS · EPOCH 3, Train 62.0 / 31.0 / 66.0 and Val 55.0 / 28.0 / "
             "57.0, the label clear of the MEAN heading. OK opened the lowest-scoring pairs of the validation "
             "split: eight two-line rows, lowest first; the long input cut short with an ellipsis; <script> and <b> as plain text; café, "
             "naïve, über and the dash drawn properly. Down, Down, Up moved through them.",
             _sample_quality),
        Step("session-totals", "OK on Session Totals opens the picker",
             "Back closed the pairs panel; Up twice reached Session Totals; OK opened the picker with walk-long "
             "focused.", _session_totals),
        Step("chart-samples", "The chart in samples mode (Fast-forward), on 300 samples",
             "walk-long, chart switched to samples: 200 points with lines and markers, the y labels readable, and "
             "the switch takes no visible pause (the redraw time is in the report with --console). If the chart "
             "was already in samples mode it switched to epochs: press Fast-forward on the remote.", _chart_samples),
        Step("chart-epochs", "The chart back in epochs mode", "Three epoch points, train and validation lines.",
             _chart_epochs),
        Step("lejepa", "The LeJEPA layout",
             "SIGReg Loss and Projection Variance in place of Validation Loss and Perplexity; Predictor Loss as the "
             "loss card's title; no Generation Quality or Sample Quality. Compare the cards with the text above.",
             _lejepa),
        Step("lejepa-first", "A LeJEPA session in its first epoch",
             "Epoch 1 of 5, the LeJEPA cards with dashes where no epoch has ended yet, and the chart's empty text.",
             _lejepa_first),
        Step("big-numbers", "Numbers past 2^31 at their decimals (TD-616)",
             "walk-big: Training Loss 250000.5000, Validation Loss 214749.5000, Gradient Norm 1234567.8750, "
             "Sample Progress 1 / 2,000,000,000 and Gradient Variance 4294967296.000000: every value keeps its "
             "decimals, none in exponent form (1.23457e+06) or stuck at 2,147,483,647. Compare the cards with the "
             "text above.", _big_numbers),
        Step("offline", "The server stopped: the app shows it's offline",
             "Within a few polls the app shows the server can't be reached, keeps the last values, and doesn't "
             "crash or leave.", _offline, needs_tool=True),
        Step("recovery", "The server back: the app recovers",
             "The app reconnects by itself and shows lejepa-walk-first again, with no key pressed.", _recovery,
             needs_tool=True),
        Step("evicted", "A session the server drops (404) opens the picker",
             "Watching walk-long, the server ended and dropped it: the picker opened by itself and walk-long is no "
             "longer listed.", _evicted, needs_tool=True),
        Step("leave", "Back on the dashboard leaves the app",
             "The app closes to the Roku home screen.", _leave),
    ]


def select_steps(all_steps: list[Step], only: Optional[str]) -> list[Step]:
    if not only:
        return all_steps
    wanted = [s.strip() for s in only.split(",") if s.strip()]
    ids = {s.id for s in all_steps}
    unknown = [w for w in wanted if w not in ids]
    if unknown:
        raise WalkError(f"no step {', '.join(unknown)} (the steps: {', '.join(s.id for s in all_steps)})")
    return [s for s in all_steps if s.id in wanted]


def ask_on_terminal(step: Step) -> tuple[str, str]:
    while True:
        a = input("  Result: [p]ass, [f]ail, [s]kip? ").strip().lower()
        if a[:1] in ("p", "f", "s"):
            break
    note = input("  Note (Enter for none): ").strip()
    return {"p": "pass", "f": "fail", "s": "skipped"}[a[:1]], note


def run_walk(ecp: Ecp, server: Server, chosen: list[Step], ask: Optional[Callable[[Step], tuple[str, str]]],
             settle: float = 2.0, expected: bool = True, console: Optional[Console] = None,
             tv_server: str = "", out: Callable[[str], None] = print) -> Report:
    """Run the chosen steps. ask(step) gives (result, note) from what the TV showed; None runs unattended, each
    asked step then recorded as "not checked"."""
    report = Report()
    ctx = Context(ecp, server, report, settle, expected, console, tv_server, out)
    if not any(s.id == "probe" for s in chosen):
        # The report names the TV even when --only leaves the probe out; the probe step itself checks it.
        try:
            report.device = ecp.device_info()
        except WalkError:
            pass
    try:
        _run_steps(ctx, chosen, ask)
    except WalkError as e:
        e.report = report  # what was recorded before the walk stopped
        raise
    finally:
        if console:
            report.chart = chart_timing(console.lines)
            if console.error and console.error not in report.notes:
                report.notes.append(console.error)
    return report


def _run_steps(ctx: Context, chosen: list[Step], ask) -> None:
    report, server, out = ctx.report, ctx.server, ctx.out
    for n, step in enumerate(chosen, 1):
        out(f"\n[{n}/{len(chosen)}] {step.id}: {step.title}")
        if step.needs_tool and server.tool is None:
            report.add(step.id, step.title, "skipped", "needs test_server.sh: run the walk against the local test server")
            out("  skipped: needs the local test server (test_server.sh)")
            continue
        if step.id == "settings" and ctx.tv_server:
            out(f"  The test server, as the TV reaches it: {ctx.tv_server}")
        auto = step.run(ctx)
        if auto is not None:
            result, note = auto
            out(f"  {result}: {note}")
        elif ask is None:
            result, note = "not checked", ""
            out(f"  Look for: {step.look_for}")
            if step.unattended_keys:
                ctx.ecp.keys(step.unattended_keys)
                ctx.wait(ctx.settle)
        else:
            out(f"  Look for: {step.look_for}")
            result, note = ask(step)
        report.add(step.id, step.title, result, note)


def tv_address(server_url: str, roku_ip: str) -> str:
    """The test server as the TV reaches it: this machine's address on the route to the TV, and the port."""
    u = urllib.parse.urlparse(server_url)
    host = u.hostname or ""
    if is_local(server_url):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((roku_ip, 8060))  # no packet is sent; this only picks the route
                host = s.getsockname()[0]
        except OSError:
            pass
    return f"Server {host}, Port {u.port or 80}"


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roku", default=default_roku_ip(), help="the TV's address (default: roku_target.sh's ROKU_IP)")
    p.add_argument("--server", default=os.environ.get("ADAI_ROKU_WALK_SERVER", DEFAULT_SERVER),
                   help=f"the metrics server as this machine reaches it (default {DEFAULT_SERVER}, test_server.sh's)")
    p.add_argument("--only", help="comma-separated step ids to run (see --list)")
    p.add_argument("--list", action="store_true", help="list the steps and exit")
    p.add_argument("--unattended", action="store_true", help="don't ask; record each asked step as not checked")
    p.add_argument("--settle", type=float, default=2.0, help="seconds to let the TV catch up after keys (default 2)")
    p.add_argument("--key-gap", type=float, default=0.6, help="seconds between key presses (default 0.6)")
    p.add_argument("--console", action="store_true", help="read the debug console (port 8085) for the chart timing")
    p.add_argument("--no-expected", action="store_true", help="don't work out each card's expected text")
    p.add_argument("--report", default="roku_walk_report.md", help="where to write the report (default ./roku_walk_report.md)")
    args = p.parse_args(argv)

    if args.list:
        for s in steps():
            print(f"{s.id:15} {s.title}{'  (needs the local test server)' if s.needs_tool else ''}")
        return 0
    try:
        chosen = select_steps(steps(), args.only)
    except WalkError as e:
        print(e, file=sys.stderr)
        return 2
    if not args.roku:
        print("No Roku address: pass --roku or set ROKU_IP.", file=sys.stderr)
        return 2

    ecp = Ecp(args.roku, key_gap=args.key_gap)
    server = Server(args.server, TEST_SERVER if is_local(args.server) else None)
    console = Console(args.roku) if args.console else None
    report = Report()
    code = 0
    try:
        report = run_walk(ecp, server, chosen, None if args.unattended else ask_on_terminal, settle=args.settle,
                          expected=not args.no_expected, console=console, tv_server=tv_address(args.server, args.roku))
    except WalkError as e:
        print(f"\nThe walk stopped: {e}", file=sys.stderr)
        report = getattr(e, "report", report)
        report.notes.append(f"The walk stopped: {e}")
        code = 1
    except KeyboardInterrupt:
        print("\nThe walk was interrupted.", file=sys.stderr)
        report.notes.append("The walk was interrupted.")
        code = 1
    finally:
        if console:
            console.stop()
    Path(args.report).write_text(report.markdown())
    print(f"\nWrote {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
