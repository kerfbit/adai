#!/usr/bin/env python3
"""Walk the Roku app on the TV, step by step, and check what it shows (TD-615, TD-619).

    roku-metrics-app/tools/test_server.sh start          # a throwaway metrics_api_server with the walk's sessions
    python3 roku-metrics-app/tools/ecp_walk.py --console # the walk

The script drives the TV over ECP (Roku's External Control Protocol, port 8060): it launches the installed
developer app, presses remote keys (`/keypress/...`) and reads which app is in front (`/query/active-app`). It never
needs the developer password.

TD-619: after a step's keys it reads the screen itself, from `/query/sgnodes/all` (read-only; the TV answers it in
developer mode), and compares every card's text with what the app's own logic (source/logic/, run by brs-cli off the
TV) works out from the server's responses, the focus with focusMap(), and the overlays with the server's sessions.
It asks you only what the screen's text can't show: how something looks (a step checked on the screen may add that
question), and the two Settings steps, where you type. The report says how each step was checked: ECP, screen
(with "+ eyes" when you were also asked) or eyes. If the TV doesn't answer the query, every step is asked.

The steps: the device and its ECP setting; the launch; Settings (where you point the app at the test server); the
session picker; the chatbot layout, with the text each card should show worked out off the TV by the app's own
logic (the number-formatting comparison); moving the focus; refresh; Sample Quality and its lowest-scoring pairs;
OK on Session Totals; the samples-mode chart on a 300-sample session (its redraw time comes from the debug console
with --console); the LeJEPA layouts; the server stopped (offline) and back (recovery); a session the server drops
(404: the picker opens); large numbers (TD-616) and precision (TD-619); and Back leaving the app. --list prints
them; --only runs some. With --console it also counts the OKs a list passed on to the scene (MainScene says so on
the debug console when it swallows one), which tells whether a Roku echoes them as the simulator does.

The offline, recovery and eviction steps stop, start and end sessions on the test server through test_server.sh,
so they run only when --server is on this machine (the default) and are skipped otherwise: the walk never stops a
real server.

The TV's "Control by mobile apps" setting (Settings > System > Advanced system settings) decides what ECP may do.
Its default, Limited, refuses key presses; the walk needs Permissive, and if a key is refused it stops and says
why.

Standard library only. The expected card text needs the pinned brs-cli (`npm ci` in tests/roku/); without it, or
with --no-expected, the steps that compare cards are asked instead. Exit codes: 0 the walk finished (whatever the
results); 1 the TV couldn't be reached or refused a command; 2 a usage error.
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
import struct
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
from decimal import ROUND_HALF_UP, Decimal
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

    def _request(self, method: str, path: str, timeout: Optional[float] = None) -> tuple[int, str]:
        url = f"http://{self.host}:{self.port}{path}"
        req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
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

    def screen(self) -> Optional["Screen"]:
        """What the app shows (TD-619), or None when the TV doesn't answer query/sgnodes/all."""
        status, body = self._request("GET", "/query/sgnodes/all", timeout=max(self.timeout, 20))
        return parse_screen(body) if status == 200 else None

    def launch_dev(self) -> None:
        self._checked("POST", "/launch/dev")

    def keys(self, keys: list[str]) -> None:
        for k in keys:
            self._checked("POST", "/keypress/" + urllib.parse.quote(k, safe=""))
            if self.key_gap:
                time.sleep(self.key_gap)


# --- The screen (TD-619): ECP's query/sgnodes/all -------------------------------------------------------------------

FOCUS_COLOR = "#58a6ffff"  # a focused card's or picker row's border (MetricCard.brs, SessionRow.brs)
OVERLAYS = (("picker", "picker"), ("settingsDialog", "settings"), ("pairs", "pairs"))


@dataclass
class Card:
    title: str
    hint: str
    value: Optional[str]  # None when the card shows no value
    sub: str
    stats: list  # [(label, text)]
    table: list  # Sample Quality's table: the heads, then each row's label and cells
    focused: bool


@dataclass
class Screen:
    cards: list  # the visible cards, in the app's order
    badge: str = ""
    connection: str = ""
    status: str = ""
    overlay: str = ""  # "", "picker", "settings" or "pairs"
    overlay_texts: list = field(default_factory=list)
    picker_rows: list = field(default_factory=list)  # the keys of the picker's rows, while it's open
    picker_focus: Optional[str] = None
    pair_rows: list = field(default_factory=list)  # [(score, input, target)], while the pairs panel is open
    pairs_subtitle: str = ""
    chart_texts: list = field(default_factory=list)
    chart_x_labels: list = field(default_factory=list)  # [(text, rotation in radians)]
    chart_x_positions: list = field(default_factory=list)  # each x label's translation x

    def card(self, title: str) -> Optional[Card]:
        return next((c for c in self.cards if c.title == title), None)

    @property
    def focused(self) -> Optional[str]:
        return next((c.title for c in self.cards if c.focused), None)


def _shown(e) -> bool:
    return e.get("visible") != "false"


def _named(e, name: str):
    return next((c for c in e if c.get("name") == name), None) if e is not None else None


def _texts(e) -> list[str]:
    """The non-empty text of every visible Label under e, in the tree's order."""
    out = []
    for c in e:
        if not _shown(c):
            continue
        if c.tag == "Label" and c.get("text"):
            out.append(c.get("text"))
        out.extend(_texts(c))
    return out


def _shown_descendants(e, tag: str) -> list:
    out = []
    for c in e:
        if _shown(c):
            if c.tag == tag:
                out.append(c)
            out.extend(_shown_descendants(c, tag))
    return out


def _label(e, name: str, hidden=None):
    label = _named(e, name)
    if label is None or not _shown(label):
        return hidden
    return label.get("text", "")


def _card(e) -> Card:
    stats_node = _named(e, "stats")
    stats = [c.get("text", "") for c in stats_node if c.tag == "Label" and _shown(c)] if stats_node is not None else []
    table_node = _named(e, "table")
    table = _texts(table_node) if table_node is not None and _shown(table_node) else []
    border = _named(e, "border")
    return Card(title=_label(e, "title", ""), hint=_label(e, "hint", ""), value=_label(e, "value"),
                sub=_label(e, "sub", ""), stats=list(zip(stats[0::2], stats[1::2])), table=table,
                focused=border is not None and border.get("color", "").lower() == FOCUS_COLOR)


def parse_screen(xml_text: str) -> Optional[Screen]:
    """The app's screen from a query/sgnodes/all answer, or None if it isn't the app's."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    nodes = root.find("All_Nodes")
    scene = next((c for c in nodes if c.tag == "MainScene" or c.get("extends") == "Scene"), None) \
        if nodes is not None else None
    cards = _named(scene, "cards")
    if scene is None or cards is None:
        return None
    screen = Screen(cards=[_card(c) for c in cards if c.tag == "MetricCard" and _shown(c)],
                    badge=_label(scene, "badge", ""), connection=_label(scene, "connectionLabel", ""),
                    status=_label(scene, "status", ""))
    for name, overlay in OVERLAYS:
        node = _named(scene, name)
        if node is not None and _shown(node) and not screen.overlay:
            screen.overlay, screen.overlay_texts = overlay, _texts(node)
            if overlay == "picker":
                for row in _shown_descendants(node, "SessionRow"):
                    key = _label(row, "key", "")
                    screen.picker_rows.append(key)
                    border = _named(row, "border")
                    if border is not None and border.get("color", "").lower() == FOCUS_COLOR:
                        screen.picker_focus = key
            elif overlay == "pairs":
                screen.pairs_subtitle = _label(node, "subtitle", "")
                screen.pair_rows = [(_label(r, "score", ""), _label(r, "input", ""), _label(r, "target", ""))
                                    for r in _shown_descendants(node, "PairRow")]
    chart = _named(scene, "chart")
    if chart is not None and _shown(chart):
        screen.chart_texts = _texts(chart)
        xl = _named(chart, "xLabels")
        if xl is not None:
            shown = [c for c in xl if c.tag == "Label" and _shown(c)]
            screen.chart_x_labels = [(c.get("text", ""), float(c.get("rotation", "0") or 0)) for c in shown]
            screen.chart_x_positions = [float((c.get("translation", "{0, 0}").strip("{}").split(",") + ["0"])[0])
                                        for c in shown]
    return screen


# Fields that move on between the server's response and the screen: not compared.
TIME_BASED = {"eta": None, "throughput": None, "session": {"Total Time"}}  # None: the whole card


def compare_cards(expected: list[dict], screen: Screen) -> list[str]:
    """How the screen's cards differ from expected (expected_view()'s cards); [] when they match."""
    diffs = []
    titles = {e["title"] for e in expected}
    for e in expected:
        card = screen.card(e["title"])
        if card is None:
            diffs.append(f"{e['title']}: not shown")
            continue
        skip = TIME_BASED.get(e["id"], set())
        if skip is None:
            continue
        for name in ("value", "sub", "hint"):
            if getattr(card, name) != e[name]:
                diffs.append(f"{e['title']}: the {name} shows {getattr(card, name)!r}, expected {e[name]!r}")
        want = [tuple(x) for x in e["stats"] if x[0] not in skip]
        got = [x for x in card.stats if x[0] not in skip]
        if len(want) != len(got):
            diffs.append(f"{e['title']}: {len(got)} stats shown, expected {len(want)}")
        for (wl, wt), (gl, gt) in zip(want, got):
            if (wl, wt) != (gl, gt):
                diffs.append(f"{e['title']}: {wl} shows {gl} {gt!r}, expected {wt!r}")
        if card.table != list(e["table"]):
            diffs.append(f"{e['title']}: the table shows {card.table}, expected {list(e['table'])}")
    for c in screen.cards:
        if c.title not in titles:
            diffs.append(f"{c.title}: shown, but this layout shouldn't show it")
    return diffs


def compare_values(want: dict, screen: Screen) -> list[str]:
    """How the named cards' values differ from want ({title: text})."""
    diffs = []
    for title, text in want.items():
        card = screen.card(title)
        if card is None:
            diffs.append(f"{title}: not shown")
        elif card.value != text:
            diffs.append(f"{title} shows {card.value!r}, expected {text!r}")
    return diffs


def check_focus(focus_map: Optional[dict], titles: Optional[dict], keys: list[str], seen: list) -> list[str]:
    """Whether the focused card (seen: its title before the keys, then after each) moved as focusMap() says. With
    no map, each key must move the focus to another card."""
    by_title = {t: i.lower() for i, t in (titles or {}).items()}
    fmap = {k.lower(): {d: (v.lower() if v else None) for d, v in n.items()} for k, n in (focus_map or {}).items()}
    for i, key in enumerate(keys):
        before, after = seen[i], seen[i + 1]
        if after is None:
            return [f"after {key} no card has the focus"]
        if not fmap:
            if after == before:
                return [f"after {key} the focus stayed on {after}"]
            continue
        cur = by_title.get(before)
        if cur is None or cur not in fmap:
            return [f"before {key} the focus is on {before}, which this layout doesn't have"]
        nxt = fmap[cur].get(key.lower()) or cur
        want = {v: t for t, v in by_title.items()}.get(nxt, nxt)
        if after != want:
            return [f"after {key} the focus is on {after}, expected {want}"]
    return []


def js_to_fixed(x: float, digits: int) -> str:
    """JavaScript's Number.prototype.toFixed (the Tizen app's formatting) below 1e21: the exact double, rounded half
    away from zero."""
    return str(Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


# The precision step (TD-619): walk-precise's values, which metrics_api_server sends as six decimals ending in 50. A
# Roku's ParseJson (like brs-cli's) reads the text back into the stored 32-bit float, and the Roku shows that rounded:
# the right digits, by the owner's decision (December 23, 2026). The Tizen app rounds the text as a double, a last
# digit higher here (TD-620).
PRECISE_FIELDS = {"TRAINING LOSS": "current_loss", "VALIDATION LOSS": "current_validation_loss",
                  "GRADIENT NORM": "current_gradient_norm"}


def as_float32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def precise_expected(current) -> dict:
    """What walk-precise's cards should show: the stored float each response value stands for, rounded."""
    if not isinstance(current, dict):
        return {}
    return {t: js_to_fixed(as_float32(current[f]), 4) for t, f in PRECISE_FIELDS.items()
            if isinstance(current.get(f), (int, float))}


def tizen_shows(x: float) -> str:
    """What the Tizen app shows for a value at four decimals until TD-620: the server's text rounded as a double."""
    return js_to_fixed(x, 4)


# --- The debug console (port 8085): the chart's redraw time ----------------------------------------------------

CHART_LINE = re.compile(r"LossChart: redrew (\d+) nodes in (\d+) ms")
ECHO_LINE = "MainScene: swallowed an echoed OK"


def echoed_oks(lines: list[str]) -> int:
    """TD-619: how many OKs MainScene swallowed because a list had passed them on after closing an overlay."""
    return sum(1 for l in lines if ECHO_LINE in l)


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


def expected_view(current, lejepa, sample_quality, key: str, brs_cli: Optional[Path] = None) -> dict:
    """What the screen should show, as the app's own logic (source/logic/, run by brs-cli off the TV) works it out
    from these responses: {badge, cards [{id, title, hint, value, sub, stats [[label, text]], table}] (the visible
    ones, in order), focus (focusMap()), pairs (pairsView())}. Time-based fields (ETA, elapsed, throughput) move on, so
    they won't match the TV exactly."""
    cli = brs_cli or brs_cli_path()
    if not cli.exists():
        raise WalkError(f"brs-cli isn't installed ({cli}); run `npm ci` in tests/roku/")
    lit = lambda v: _brs_string(json.dumps(v))  # noqa: E731
    main = "\n".join([
        "sub Main()",
        # ParseJson, as the app reads them: a number with a fraction is a Float on a Roku as in brs-cli (TD-619).
        f"    current = ParseJson({lit(current)})",
        f"    lj = ParseJson({lit(lejepa)})",
        f"    sq = ParseJson({lit(sample_quality)})",
        f"    key = {_brs_string(key)}",
        "    isL = isLejepaSession(current, key)",
        "    d = cardsDisplay(current, lj, isL, key)",
        "    latest = latestSampleQuality(sq)",
        "    d.sampleQuality = sampleQualityDisplay(latest)",
        "    layout = cardLayout(isL)",
        "    view = { badge: d.badge.text, cards: [], focus: focusMap(layout), pairs: pairsView(latest) }",
        "    for each card in dashboardCards()",
        "        if layout[card.id].visible",
        "            c = cardContent(card.id, d)",
        "            value = invalid",
        "            if c.value <> invalid then value = c.value.text",
        "            stats = []",
        "            for each s in c.stats",
        "                stats.push([s.label, s.text])",
        "            end for",
        "            table = []",
        "            if c.table <> invalid",
        "                for each h in c.table.head",
        "                    table.push(h)",
        "                end for",
        "                for each r in c.table.rows",
        "                    table.push(r.label)",
        "                    for each cell in r.cells",
        "                        table.push(cell.text)",
        "                    end for",
        "                end for",
        "            end if",
        "            view.cards.push({ id: card.id, title: c.title, hint: c.hint, value: value, sub: c.sub, stats: stats, table: table })",
        "        end if",
        "    end for",
        '    print "@@ " + FormatJson(view)',
        "end sub",
        "",
    ])
    with tempfile.TemporaryDirectory(prefix="adai_roku_expected_") as work:
        main_path = Path(work) / "expected_main.brs"
        main_path.write_text(main)
        files = sorted(str(p) for p in LOGIC_DIR.rglob("*.brs")) + [str(main_path)]
        r = subprocess.run([str(cli), "-c", "0", *files], cwd=work, capture_output=True, text=True, timeout=120)
    lines = [l[3:] for l in r.stdout.splitlines() if l.startswith("@@ ")]
    try:
        if r.returncode != 0 or len(lines) != 1:
            raise ValueError
        return json.loads(lines[0])
    except ValueError:
        raise WalkError(f"brs-cli couldn't work out the expected screen: {(r.stderr or r.stdout).strip()[-800:]}") \
            from None


def view_lines(view: dict) -> list[str]:
    """expected_view() as text to read: the badge, then each card's title, value, sub line, stats and table."""
    out = [view["badge"]]
    for c in view["cards"]:
        line = c["title"]
        if c["value"] is not None:
            line += ": " + c["value"]
        if c["hint"]:
            line += "   [" + c["hint"] + "]"
        out.append(line)
        if c["sub"]:
            out.append("    " + c["sub"])
        out += [f"    {label}: {text}" for label, text in c["stats"]]
        if c["table"]:
            out.append("    " + "   ".join(c["table"]))
    return out


def expected_screen(current, lejepa, sample_quality, key: str, brs_cli: Optional[Path] = None) -> list[str]:
    """Each visible card's title, value, sub line, stats and table, as text (expected_view())."""
    return view_lines(expected_view(current, lejepa, sample_quality, key, brs_cli))


# --- The report --------------------------------------------------------------------------------------------------

@dataclass
class Report:
    device: dict = field(default_factory=dict)
    entries: list = field(default_factory=list)
    chart: Optional[dict] = None
    echo: Optional[dict] = None  # {"closes": picker choices made with OK, "echoed": OKs MainScene swallowed}
    notes: list = field(default_factory=list)

    def add(self, step_id: str, title: str, result: str, note: str, how: str = "eyes") -> None:
        self.entries.append({"id": step_id, "title": title, "result": result, "note": note, "how": how})

    def markdown(self) -> str:
        cell = lambda s: str(s).replace("|", "\\|").replace("\n", " ")  # noqa: E731
        d = self.device
        out = [f"# Roku app walk-through, {datetime.date.today().isoformat()}", "",
               f"- TV: {d.get('model-name', '?')}, Roku OS {d.get('software-version', '?')}, developer mode "
               f"{d.get('developer-enabled', '?')}, ECP setting {d.get('ecp-setting-mode', '?')}", ""]
        out += ["| Step | Check | How | Result | Note |", "|---|---|---|---|---|"]
        out += [f"| {e['id']} | {cell(e['title'])} | {e['how']} | {e['result']} | {cell(e['note'])} |"
                for e in self.entries]
        count = lambda r: sum(1 for e in self.entries if e["result"] == r)  # noqa: E731
        out += ["", f"{count('pass')} passed, {count('fail')} failed, {count('not checked')} not checked, "
                    f"{count('skipped')} skipped."]
        if self.chart:
            c = self.chart
            out += ["", f"Chart redraws (debug console): {c['count']}, the slowest {c['max_ms']} ms, median "
                        f"{c['median_ms']} ms; the largest {c['max_nodes']} nodes, at most {c['max_ms_at_max_nodes']} ms."]
        if self.echo:
            e = self.echo
            out += ["", f"Echoed OKs (debug console): after {e['echoed']} of {e['closes']} picker choices made with OK, "
                        "the list passed the OK on to the scene, which swallowed it (okEchoed())."]
        out += [f"\n{n}" for n in self.notes]
        return "\n".join(out) + "\n"


# --- The steps ---------------------------------------------------------------------------------------------------

@dataclass
class Step:
    id: str
    title: str
    look_for: str  # what to look for when the step is asked
    run: Callable  # run(ctx) -> (result, note) when the step checked for itself, or None to ask
    needs_tool: bool = False
    unattended_keys: list = field(default_factory=list)  # what a person would press before answering
    how: str = "eyes"  # how the step is checked: "ECP", "screen" (falling back to eyes without one) or "eyes"
    eyes: str = ""  # for a screen step: what only eyes can check, asked once the screen passed
    after: Optional[Callable] = None  # for an asked step: after(ctx) -> (result, note) from the screen, or None


class Context:
    def __init__(self, ecp: Ecp, server: Server, report: Report, settle: float, expected: bool,
                 console: Optional[Console], tv_server: str, out: Callable[[str], None],
                 prompt: Optional[Callable[[str], None]] = None):
        self.ecp, self.server, self.report = ecp, server, report
        self.settle, self.expected, self.console, self.tv_server, self.out = settle, expected, console, tv_server, out
        self.prompt = prompt  # waits for you (Enter) when attended; None unattended
        m = re.match(r"Server (\S+), Port (\d+)$", tv_server or "")
        self.tv_url = f"http://{m.group(1)}:{m.group(2)}" if m else ""
        self.views: dict = {}
        self.ok_closes = 0  # picker choices made with OK (Select), for the echoed-OK count

    def wait(self, seconds: float) -> None:
        if seconds and self.settle:
            time.sleep(seconds)

    def screen(self) -> Optional[Screen]:
        return self.ecp.screen()

    def pick(self, key: str) -> None:
        """Open the picker (Rewind; it does nothing while the picker is already open) and choose key. TD-619, on the
        owner's TV: a picker just opened after Settings still listed the old server's sessions, so the keys chose
        something else. With the screen, the walk waits for the server's rows and checks the pick landed, trying once
        more if it didn't."""
        for attempt in (1, 2):
            self.ecp.keys(["Rev"])
            self.wait(self.settle)
            rows = self.server.rows()
            self._wait_for_rows(rows)
            self.ecp.keys(picker_keys(rows, key))
            self.ok_closes += 1
            self.wait(self.settle)
            s = self.screen()
            if s is None or (not s.overlay and s.badge.split(" ")[0] == key):
                return
            if attempt == 1:
                self.out(f"  The pick of {key} didn't land (on screen: {s.overlay or s.badge}); trying again.")

    def _wait_for_rows(self, rows: list[str]) -> None:
        for _ in range(5):
            s = self.screen()
            if s is None or (s.overlay == "picker" and s.picker_rows and set(s.picker_rows) <= set(rows)):
                return
            if not self.settle:
                return
            self.wait(self.settle)

    def view(self, key: str) -> Optional[dict]:
        """expected_view() for a session, from the server's responses now (kept for the walk: the offline step
        compares with it once the server is gone); None without brs-cli or the session."""
        if not self.expected:
            return None
        if key in self.views:
            return self.views[key]
        current = self.server.get(f"/api/sessions/{key}/metrics/current")
        if current is None:
            return None
        lejepa = self.server.get(f"/api/sessions/{key}/metrics/lejepa")
        quality = self.server.get(f"/api/sessions/{key}/metrics/sample-quality")
        try:
            self.views[key] = expected_view(current, lejepa, quality, key)
        except WalkError as e:
            self.out(f"  (no expected text: {e})")
            self.expected = False
            return None
        return self.views[key]

    def show_expected(self, key: str) -> None:
        v = self.view(key)
        if v is None:
            return
        self.out("  Each card should show (worked out off the TV; time-based fields move on):")
        for l in view_lines(v):
            self.out("    " + l)

    def check_cards(self, key: str, overlay: str = "") -> Optional[tuple[str, str]]:
        """Compare the screen with the session's expected view: the badge, every card, no other overlay."""
        screen, view = self.screen(), self.view(key)
        if screen is None or view is None:
            return None
        diffs = [] if screen.overlay == overlay else [f"on screen: {screen.overlay or 'the dashboard'}, expected "
                                                      f"{overlay or 'the dashboard'}"]
        if screen.badge != view["badge"]:
            diffs.append(f"the badge shows {screen.badge!r}, expected {view['badge']!r}")
        diffs += compare_cards(view["cards"], screen)
        return verdict(diffs, f"{len(screen.cards)} cards as expected")


def verdict(diffs: list[str], passed: str) -> tuple[str, str]:
    return ("fail", "; ".join(diffs)) if diffs else ("pass", passed)


def _join(*notes: str) -> str:
    return "; ".join(n for n in notes if n)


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


def _settings(ctx: Context):
    ctx.ecp.keys(["Info"])
    ctx.wait(ctx.settle)


def _settings_after(ctx: Context):
    """After you answered a Settings step: Settings closed, and the app on the test server (TD-619: the first walk
    on the TV went on with Settings open, then on the real server)."""
    screen = ctx.screen()
    if screen is None:
        return None
    if screen.overlay == "settings" and ctx.prompt:
        ctx.prompt("  Settings is still open on the TV: Save it (or Cancel), then press Enter. ")
        screen = ctx.screen()
        if screen is None:
            return None
    if screen.overlay == "settings":
        return "fail", "Settings is still open"
    shown = next((t[len("Sessions on "):] for t in screen.overlay_texts if t.startswith("Sessions on ")), "")
    if ctx.tv_url and shown and shown != ctx.tv_url:
        return "fail", f"the app is on {shown}, not the test server {ctx.tv_url}"
    return "pass", f"Settings closed{', the app on ' + shown if shown else ''}"


def _picker(ctx: Context):
    ctx.ecp.keys(["Rev"])
    ctx.wait(ctx.settle)
    screen = ctx.screen()
    if screen is None:
        return None
    if screen.overlay != "picker":
        return "fail", f"the picker isn't open (on screen: {screen.overlay or 'the dashboard'})"
    rows, shown = ctx.server.rows(), screen.picker_rows
    # The list draws at most six rows and reuses its row nodes, so their order in the tree isn't the list's.
    if not shown or len(set(shown)) != len(shown) or not set(shown) <= set(rows) or len(shown) < min(len(rows), 6):
        return "fail", f"the picker lists {', '.join(shown) or 'nothing'}; the server has {', '.join(rows)}"
    return "pass", f"{len(shown)} of the server's {len(rows)} sessions listed"


def _chatbot(ctx: Context):
    ctx.pick("walk-chatbot")
    ctx.wait(2 * ctx.settle)
    ctx.show_expected("walk-chatbot")
    return ctx.check_cards("walk-chatbot")


FOCUS_KEYS = ["Right", "Down", "Down", "Left", "Up"]


def _focus(ctx: Context):
    first = ctx.screen()
    if first is None:
        ctx.ecp.keys(FOCUS_KEYS)
        ctx.wait(ctx.settle)
        return None
    seen = [first.focused]
    for k in FOCUS_KEYS:
        ctx.ecp.keys([k])
        ctx.wait(0.25 * ctx.settle)
        s = ctx.screen()
        seen.append(s.focused if s else None)
    key = first.badge.split()[0] if first.badge else ""
    view = ctx.view(key) if key else None
    fmap = view["focus"] if view else None
    titles = {c["id"]: c["title"] for c in view["cards"]} if view else None
    return verdict(check_focus(fmap, titles, FOCUS_KEYS, seen), " → ".join(t or "?" for t in seen))


def _refresh(ctx: Context):
    ctx.ecp.keys(["Play"])
    ctx.wait(ctx.settle)
    screen = ctx.screen()
    if screen is None:
        return None
    diffs = [] if screen.connection == "Connected" else [f"the connection shows {screen.connection!r}"]
    if screen.overlay:
        diffs.append(f"the {screen.overlay} opened")
    return verdict(diffs, "connected after Play")


def _sample_quality(ctx: Context):
    # walk-long's report has the pairs panel's cases. To the right-hand column, its bottom card (Sample Quality),
    # OK; then scroll the pairs.
    ctx.pick("walk-long")
    ctx.ecp.keys(["Right"] * 3 + ["Down"] * 8 + ["Select"])
    ctx.wait(ctx.settle)
    ctx.ecp.keys(["Down", "Down", "Up"])
    ctx.wait(ctx.settle)
    result = ctx.check_cards("walk-long", overlay="pairs")
    if result is None:
        return None
    screen, pairs = ctx.screen(), ctx.view("walk-long")["pairs"]
    diffs = [] if result[0] == "pass" else [result[1]]
    if screen.pairs_subtitle != pairs["subtitle"]:
        diffs.append(f"the pairs' subtitle shows {screen.pairs_subtitle!r}, expected {pairs['subtitle']!r}")
    want = [(r["score"], r["input"], r["target"]) for r in pairs["rows"]]
    shown = screen.pair_rows
    odd = [r for r in shown if r not in want]
    if odd or len(shown) < min(len(want), 4):
        diffs.append(f"the pairs shown ({len(shown)}) aren't the report's: {odd[:1] or 'too few'}")
    return verdict(diffs, f"the card as expected; {len(shown)} of the {len(want)} pairs drawn, as reported")


def _session_totals(ctx: Context):
    # Back closes the pairs panel; Session Totals is two cards above Sample Quality.
    ctx.ecp.keys(["Back", "Up", "Up", "Select"])
    ctx.wait(ctx.settle)
    screen = ctx.screen()
    if screen is None:
        return None
    if screen.overlay != "picker":
        return "fail", f"the picker didn't open (on screen: {screen.overlay or 'the dashboard'})"
    if screen.picker_focus != "walk-long":
        return "fail", f"the picker's focus is on {screen.picker_focus or 'no row'}, expected walk-long"
    return "pass", "the picker opened on walk-long"


def _chart_mode(ctx: Context, mode: str) -> Optional[tuple[str, str]]:
    ctx.ecp.keys(["Fwd"])
    screen = ctx.screen()
    if screen is None:
        return None
    if screen.status == f"Chart: by {'epochs' if mode == 'samples' else 'samples'}":
        ctx.out("  The chart was already in that mode: Fast-forward again.")
        ctx.ecp.keys(["Fwd"])
        screen = ctx.screen()
    if screen is None:
        return None
    return verdict([] if screen.status == f"Chart: by {mode}" else [f"the status line shows {screen.status!r}"],
                   f"Chart: by {mode}")


def _chart_samples(ctx: Context):
    ctx.ecp.keys(["Back"])  # close the picker Session Totals opened
    ctx.pick("walk-long")
    result = _chart_mode(ctx, "samples")
    ctx.wait(3 * ctx.settle)
    screen = ctx.screen() if result is not None else None
    if screen is not None and result[0] == "pass" and len(screen.chart_x_labels) > 1:
        # The chart's rule (chartGeometry()): slanted when the longest label (10 px a character) won't fit between
        # two neighbours with 6 px to spare. The slant moves every label by the same amount, so the spacing holds.
        texts = [t for t, _ in screen.chart_x_labels]
        spacing = screen.chart_x_positions[1] - screen.chart_x_positions[0]
        want = max(len(t) for t in texts) * 10 > spacing - 6
        slanted = [abs(r - 0.7853982) < 0.001 for _, r in screen.chart_x_labels]
        how = f"{len(texts)} x labels {spacing:.0f} px apart, the longest {max(texts, key=len)}"
        if all(slanted) and want:
            result = ("pass", f"Chart: by samples; {how}, slanted")
        elif not any(slanted) and not want:
            result = ("pass", f"Chart: by samples; {how}, flat (they fit)")
        else:
            result = ("fail", f"{how}: {'should slant' if want else 'should be flat'}, but "
                              f"{sum(slanted)} of {len(slanted)} are slanted")
    if ctx.console:
        t = chart_timing(ctx.console.lines)
        if t:
            ctx.out(f"  Chart redraws so far: {t['count']}, slowest {t['max_ms']} ms, largest {t['max_nodes']} nodes.")
        elif ctx.console.error:
            ctx.out(f"  ({ctx.console.error})")
    return result


def _chart_epochs(ctx: Context):
    result = _chart_mode(ctx, "epochs")
    ctx.wait(2 * ctx.settle)
    return result


def _session_cards(key: str):
    def run(ctx: Context):
        ctx.pick(key)
        ctx.wait(2 * ctx.settle)
        ctx.show_expected(key)
        return ctx.check_cards(key)
    return run


def _lejepa_first(ctx: Context):
    result = _session_cards("lejepa-walk-first")(ctx)
    if result is None:
        return None
    screen = ctx.screen()
    if screen is not None and "No epoch data yet" not in screen.chart_texts:
        return "fail", _join(result[1] if result[0] == "fail" else "",
                             f"the chart doesn't say No epoch data yet (it shows {', '.join(screen.chart_texts[:4])})")
    return result


def _precision(ctx: Context):
    ctx.pick("walk-precise")
    ctx.wait(2 * ctx.settle)
    current = ctx.server.get("/api/sessions/walk-precise/metrics/current")
    want = precise_expected(current)
    ctx.out("  Each card should show (the stored float, rounded): " + ", ".join(f"{t} {v}" for t, v in want.items()))
    if isinstance(current, dict):
        ctx.out("  (The Tizen app shows " + ", ".join(f"{t} {tizen_shows(current[f])}" for t, f in PRECISE_FIELDS.items()
                                                    if isinstance(current.get(f), (int, float))) + " until TD-620.)")
    screen = ctx.screen()
    if screen is None:
        return None
    if not want:
        return "fail", "the server has no walk-precise (restart tools/test_server.sh)"
    diffs = compare_values(want, screen)
    if diffs:
        return "fail", _join(*diffs)
    return "pass", "the stored float's digits (the Tizen app shows a last digit higher here, TD-620)"


def _offline(ctx: Context):
    # TD-619: on lejepa-walk-first, which the restarted server pushes early (recovery expects it). Watching the last
    # one pushed, the app got a 404 for it at first and rightly opened the picker.
    ctx.pick("lejepa-walk-first")
    key = "lejepa-walk-first"
    view = ctx.view(key)  # before the server goes
    ctx.out("  " + ctx.server.run("stop"))
    ctx.wait(15 * ctx.settle)
    screen = ctx.screen()
    if screen is None:
        return None
    diffs = [] if screen.connection.startswith(("Offline", "Reconnecting")) else \
        [f"the connection shows {screen.connection!r}"]
    if view:
        diffs += compare_cards(view["cards"], screen)
    return verdict(diffs, f"{screen.connection}, the last values kept")


def _recovery(ctx: Context):
    ctx.out("  Starting the test server again (about 15 s)...")
    ctx.server.run("start")
    ctx.wait(15 * ctx.settle)
    screen = ctx.screen()
    if screen is None:
        return None
    diffs = [] if screen.connection == "Connected" else [f"the connection shows {screen.connection!r}"]
    if screen.overlay == "picker" and "lejepa-walk-first" in screen.picker_rows:
        # The restarted server restores sessions as idle and answers 404 until they're pushed again; a poll in that
        # window finds the session lost, and the app opens the picker, as for any lost session (TD-619).
        return verdict(diffs, "reconnected; the picker opened, since a poll found the session gone while the server "
                              "pushed it again, and it lists lejepa-walk-first")
    if not screen.badge.startswith("lejepa-walk-first"):
        diffs.append(f"the badge shows {screen.badge!r}")
    if screen.overlay:
        diffs.append(f"the {screen.overlay} is open")
    return verdict(diffs, "reconnected on lejepa-walk-first")


def _evicted(ctx: Context):
    ctx.pick("walk-long")
    ctx.out("  " + ctx.server.run("end", "walk-long"))
    ctx.wait(40 * ctx.settle)
    screen = ctx.screen()
    if screen is None:
        return None
    if screen.overlay != "picker":
        return "fail", f"the picker didn't open (on screen: {screen.overlay or 'the dashboard'}, {screen.connection})"
    if "walk-long" in screen.picker_rows:
        return "fail", "the picker still lists walk-long"
    return "pass", "the picker opened without walk-long"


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
        Step("probe", "The TV, its Roku OS and its ECP setting", "", _probe, how="ECP"),
        Step("launch", "The installed app launches over ECP",
             "The splash, then the dashboard (or the picker, with no session chosen yet).", _launch, how="ECP"),
        Step("settings", "Settings opens on * and saves the server",
             "Settings opens. Point the app at the test server: OK on Server opens the keyboard, type the address "
             "below; the same for Port; OK on Save. The dialog closes and the picker (or dashboard) loads from the "
             "test server. Check the keyboard dialog draws properly and the rows move with Up/Down.", _settings,
             unattended_keys=["Back"], after=_settings_after),
        Step("bad-port", "Settings refuses a port that isn't a number (TD-617)",
             "Settings opens again. OK on Port, type abc, OK: the address line turns red and reads \"Port must be "
             "a number from 1 to 65535\". Down to Save, OK: the dialog stays open and the focus goes back to Port. "
             "Then set Port back to the test server's (18081) and Save: the dialog closes.", _settings,
             unattended_keys=["Back"], after=_settings_after),
        Step("picker", "The session picker (Rewind)",
             "The picker lists seven sessions: walk-chatbot, lejepa-walk, lejepa-walk-first, walk-long, walk-big and "
             "walk-precise as training, then 0-default as idle. Each row shows its key, epoch and loss, nothing "
             "clipped.", _picker, how="screen",
             eyes="Each row's key, badges, epoch and loss fit their row: nothing clipped or overlapping."),
        Step("chatbot", "The chatbot layout, and its numbers against the off-TV results",
             "The chatbot layout: Validation Loss, Perplexity, Generation Quality and Sample Quality cards, the "
             "three dial gauges and the chart in epochs mode. Compare every card with the text printed above; "
             "number formatting is where a Roku can differ from the simulator.", _chatbot, how="screen",
             eyes="The three dial gauges and the chart (epochs mode) draw properly, and no card's text is clipped."),
        Step("focus", "Moving the focus between cards (arrows)",
             "The focus ring moves right, down twice, left and up, one card each time, never onto a hidden card.",
             _focus, how="screen"),
        Step("refresh", "Refresh now (Play/Pause)", "The cards update at once (the updated time changes).",
             _refresh, how="screen"),
        Step("sample-quality", "Sample Quality and its lowest-scoring pairs (OK)",
             "On walk-long, Sample Quality shows LOSS · EPOCH 3, Train 62.0 / 31.0 / 66.0 and Val 55.0 / 28.0 / "
             "57.0, the label clear of the MEAN heading. OK opened the lowest-scoring pairs of the validation "
             "split: eight two-line rows, lowest first; the long input cut short with an ellipsis; <script> and <b> "
             "as plain text; café, naïve, über and the dash drawn properly. Down, Down, Up moved through them.",
             _sample_quality, how="screen",
             eyes="Sample Quality's label is clear of the MEAN heading; the long input ends in an ellipsis within "
                  "two lines; café, naïve, über and the dash are drawn properly."),
        Step("session-totals", "OK on Session Totals opens the picker",
             "Back closed the pairs panel; Up twice reached Session Totals; OK opened the picker with walk-long "
             "focused.", _session_totals, how="screen"),
        Step("chart-samples", "The chart in samples mode (Fast-forward), on 300 samples",
             "walk-long, chart switched to samples: 200 points with lines and markers, the y labels readable, and "
             "the switch takes no visible pause (the redraw time is in the report with --console). If the chart "
             "was already in samples mode it switched to epochs: press Fast-forward on the remote.", _chart_samples,
             how="screen",
             eyes="200 points a series with lines and markers, the y labels readable, the x labels neither "
                  "overlapping nor cut off, and no visible pause."),
        Step("chart-epochs", "The chart back in epochs mode", "Three epoch points, train and validation lines.",
             _chart_epochs, how="screen", eyes="Three epoch points, with the train and validation lines."),
        Step("lejepa", "The LeJEPA layout",
             "SIGReg Loss and Projection Variance in place of Validation Loss and Perplexity; Predictor Loss as the "
             "loss card's title; no Generation Quality or Sample Quality. Compare the cards with the text above.",
             _session_cards("lejepa-walk"), how="screen"),
        Step("lejepa-first", "A LeJEPA session in its first epoch",
             "Epoch 1 of 5, the LeJEPA cards with dashes where no epoch has ended yet, and the chart's empty text.",
             _lejepa_first, how="screen"),
        Step("big-numbers", "Numbers past 2^31 at their decimals (TD-616)",
             "walk-big: Training Loss 250000.5000, Validation Loss 214749.5000, Gradient Norm 1234567.8750, "
             "Sample Progress 1 / 2,000,000,000 and Gradient Variance 4294967296.000000: every value keeps its "
             "decimals, none in exponent form (1.23457e+06) or stuck at 2,147,483,647. Compare the cards with the "
             "text above.", _session_cards("walk-big"), how="screen"),
        Step("precision", "A number's last digit: the stored float, rounded (TD-619)",
             "walk-precise: Training Loss 2.3456, Validation Loss 1.2345 and Gradient Norm 0.9876. The server sends "
             "2.345650, 1.234550 and 0.987650, a 32-bit float's values just under 2.34565 and so on rounded to six "
             "decimals; the Tizen app rounds that text up (TD-620).", _precision, how="screen"),
        Step("offline", "The server stopped: the app shows it's offline",
             "Within a few polls the app shows the server can't be reached, keeps the last values, and doesn't "
             "crash or leave.", _offline, needs_tool=True, how="screen"),
        Step("recovery", "The server back: the app recovers",
             "The app reconnects by itself and shows lejepa-walk-first again, with no key pressed (or, if a poll found "
             "the session gone while the server pushed it again, the picker opens listing it).", _recovery,
             needs_tool=True, how="screen"),
        Step("evicted", "A session the server drops (404) opens the picker",
             "Watching walk-long, the server ended and dropped it: the picker opened by itself and walk-long is no "
             "longer listed.", _evicted, needs_tool=True, how="screen"),
        Step("leave", "Back on the dashboard leaves the app",
             "The app closes to the Roku home screen.", _leave, how="ECP"),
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
             tv_server: str = "", out: Callable[[str], None] = print,
             prompt: Optional[Callable[[str], None]] = None) -> Report:
    """Run the chosen steps. ask(step) gives (result, note) from what the TV showed; None runs unattended, each
    asked step then recorded as "not checked"."""
    report = Report()
    ctx = Context(ecp, server, report, settle, expected, console, tv_server, out, prompt)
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
            if ctx.ok_closes:
                report.echo = {"closes": ctx.ok_closes, "echoed": echoed_oks(console.lines)}
            if console.error and console.error not in report.notes:
                report.notes.append(console.error)
    return report


def _ask(ctx: Context, step: Step, ask, look_for: str) -> tuple[str, str]:
    out(ctx, f"  Look for: {look_for}")
    if ask is None:
        if step.unattended_keys:
            ctx.ecp.keys(step.unattended_keys)
            ctx.wait(ctx.settle)
        return "not checked", ""
    return ask(step)


def out(ctx: Context, text: str) -> None:
    ctx.out(text)


def _run_steps(ctx: Context, chosen: list[Step], ask) -> None:
    report, server = ctx.report, ctx.server
    for n, step in enumerate(chosen, 1):
        out(ctx, f"\n[{n}/{len(chosen)}] {step.id}: {step.title}")
        if step.needs_tool and server.tool is None:
            report.add(step.id, step.title, "skipped", "needs test_server.sh: run the walk against the local test "
                       "server", how=step.how)
            out(ctx, "  skipped: needs the local test server (test_server.sh)")
            continue
        if step.id == "settings" and ctx.tv_server:
            out(ctx, f"  The test server, as the TV reaches it: {ctx.tv_server}")
        auto = step.run(ctx)
        how = step.how
        if auto is None:
            # Asked: an eyes step, or a screen step without the screen (or without brs-cli's expected text).
            how = "eyes"
            result, note = _ask(ctx, step, ask, step.look_for)
            if step.after and ask is not None and result != "skipped":
                checked = step.after(ctx)
                if checked is not None:
                    how = "eyes + screen"
                    note = _join(note, checked[1])
                    if checked[0] == "fail":
                        result = "fail"
        else:
            result, note = auto
            out(ctx, f"  {result}: {note}")
            if result == "pass" and step.eyes:
                if ask is None:
                    note = _join(note, "the look wasn't checked (unattended)")
                else:
                    how += " + eyes"
                    looked, said = _ask(ctx, step, ask, step.eyes)
                    note = _join(note, said)
                    if looked == "fail":
                        result = "fail"
                    elif looked == "skipped":
                        note = _join(note, "the look was skipped")
        report.add(step.id, step.title, result, note, how=how)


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
                          expected=not args.no_expected, console=console, tv_server=tv_address(args.server, args.roku),
                          prompt=None if args.unattended else input)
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
