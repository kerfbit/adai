#!/usr/bin/env python3
"""Tests for roku-metrics-app/tools/ecp_walk.py, the on-TV walk-through (TD-615).

Runnable standalone: `python3 tests/scripts/test_roku_walk.py`. Standard library only; the expected-screen test
also needs the pinned brs-cli (`npm ci` in tests/roku/) and skips without it.

Never talks to a real Roku: a stand-in ECP server on loopback records what the walk sends, and a stand-in metrics
server answers the session list.
"""
from __future__ import annotations

import http.server
import importlib.util
import json
import re
import sys
import threading
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TOOL = REPO_ROOT / "roku-metrics-app" / "tools" / "ecp_walk.py"
RESPONSES = REPO_ROOT / "tests" / "fixtures" / "metrics_dashboard" / "responses"
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "metrics_dashboard"
WALK_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "roku_walk"
TEST_SERVER = REPO_ROOT / "roku-metrics-app" / "tools" / "test_server.sh"


def load_tool():
    spec = importlib.util.spec_from_file_location("ecp_walk", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ecp_walk"] = mod  # dataclasses look the module up by name
    spec.loader.exec_module(mod)
    return mod


walk = load_tool()

DEVICE_INFO = """<?xml version="1.0" encoding="UTF-8" ?>
<device-info>
    <model-name>55R6A5R</model-name>
    <software-version>16.0.4</software-version>
    <developer-enabled>true</developer-enabled>
    <ecp-setting-mode>limited</ecp-setting-mode>
    <is-tv>true</is-tv>
</device-info>"""


def response(name: str):
    return json.loads((RESPONSES / f"{name}.json").read_text())


class Stub:
    """A loopback HTTP server answering from a routes dict; records every request as (method, path)."""

    def __init__(self, routes):
        self.routes = routes
        self.requests = []
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def answer(self):
                stub.requests.append((self.command, self.path))
                for (method, prefix), (code, body) in stub.routes.items():
                    if method == self.command and self.path.startswith(prefix):
                        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
                        self.send_response(code)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = answer
            do_POST = answer

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def session(key: str, training: bool = True) -> dict:
    return {"key": key, "is_training": training, "session_id": 1, "current_epoch": 1, "total_epochs": 2}


class PickerTests(unittest.TestCase):
    def test_rows_put_training_sessions_first_in_server_order(self):
        listing = {"sessions": [session("a", False), session("b"), session("c", False), session("d")]}
        self.assertEqual(walk.picker_rows(listing), ["b", "d", "a", "c"])

    def test_rows_of_a_bad_listing_are_empty(self):
        self.assertEqual(walk.picker_rows(None), [])
        self.assertEqual(walk.picker_rows({"sessions": "x"}), [])

    def test_keys_go_to_the_top_then_down_to_the_target(self):
        # Up as many times as there are rows reaches the top from anywhere (the list doesn't wrap).
        self.assertEqual(walk.picker_keys(["a", "b", "c"], "c"), ["Up", "Up", "Up", "Down", "Down", "Select"])
        self.assertEqual(walk.picker_keys(["a", "b", "c"], "a"), ["Up", "Up", "Up", "Select"])

    def test_keys_for_a_session_not_listed_is_an_error(self):
        with self.assertRaises(walk.WalkError):
            walk.picker_keys(["a"], "zzz")


class DeviceInfoTests(unittest.TestCase):
    def test_parses_the_fields_the_walk_reports(self):
        info = walk.parse_device_info(DEVICE_INFO)
        self.assertEqual(info["model-name"], "55R6A5R")
        self.assertEqual(info["ecp-setting-mode"], "limited")
        self.assertEqual(info["developer-enabled"], "true")

    def test_bad_xml_gives_an_empty_dict(self):
        self.assertEqual(walk.parse_device_info("not xml"), {})


class ConsoleTimingTests(unittest.TestCase):
    def test_summarizes_the_chart_redraw_lines(self):
        lines = ["------ Compiling dev 'ADAI Metrics' ------",
                 "LossChart: redrew 412 nodes in 180 ms",
                 "LossChart: redrew 20 nodes in 9 ms",
                 "LossChart: redrew 412 nodes in 240 ms",
                 "something else"]
        t = walk.chart_timing(lines)
        self.assertEqual(t["count"], 3)
        self.assertEqual(t["max_ms"], 240)
        self.assertEqual(t["max_nodes"], 412)
        self.assertEqual(t["max_ms_at_max_nodes"], 240)

    def test_no_lines_gives_none(self):
        self.assertIsNone(walk.chart_timing(["hello"]))


class StepTests(unittest.TestCase):
    def test_the_steps_cover_every_check_td615_lists(self):
        ids = [s.id for s in walk.steps()]
        self.assertEqual(len(ids), len(set(ids)), "step ids are unique")
        for needed in ["probe", "launch", "settings", "picker", "chatbot", "focus", "refresh", "sample-quality",
                       "session-totals", "chart-samples", "lejepa", "lejepa-first", "offline", "evicted", "leave"]:
            self.assertIn(needed, ids)

    def test_td616_and_td617_have_steps_on_the_tv(self):
        ids = [s.id for s in walk.steps()]
        self.assertIn("big-numbers", ids)
        self.assertIn("bad-port", ids)
        self.assertEqual(ids.index("bad-port"), ids.index("settings") + 1, "right after the server is set")
        bad_port = [s for s in walk.steps() if s.id == "bad-port"][0]
        self.assertEqual(bad_port.unattended_keys, ["Back"], "unattended, it closes the Settings it opened")

    def test_every_step_says_what_to_look_for(self):
        for s in walk.steps():
            self.assertTrue(s.title, s.id)
            self.assertTrue(s.look_for or s.id == "probe", s.id)

    def test_only_selects_steps_in_order(self):
        chosen = walk.select_steps(walk.steps(), "picker,launch")
        self.assertEqual([s.id for s in chosen], ["launch", "picker"])
        with self.assertRaises(walk.WalkError):
            walk.select_steps(walk.steps(), "launch,nope")


class ReportTests(unittest.TestCase):
    def test_markdown_lists_each_result(self):
        r = walk.Report(device={"model-name": "55R6A5R", "software-version": "16.0.4"})
        r.add("picker", "The session picker", "pass", "four sessions")
        r.add("chatbot", "The chatbot layout", "fail", "a | pipe in the note")
        r.add("lejepa", "The LeJEPA layout", "not checked", "")
        md = r.markdown()
        self.assertIn("55R6A5R", md)
        self.assertIn("| picker | The session picker | eyes | pass | four sessions |", md)
        self.assertIn("a \\| pipe", md)
        self.assertIn("1 passed, 1 failed, 1 not checked", md)


class EcpTests(unittest.TestCase):
    def setUp(self):
        self.roku = Stub({
            ("GET", "/query/device-info"): (200, DEVICE_INFO),
            ("GET", "/query/active-app"): (200, '<active-app><app id="dev" type="appl">ADAI Metrics</app></active-app>'),
            ("POST", "/launch/dev"): (200, ""),
            ("POST", "/keypress/"): (200, ""),
        })
        self.ecp = walk.Ecp("127.0.0.1", self.roku.port, key_gap=0)

    def tearDown(self):
        self.roku.close()

    def test_queries_and_keypresses(self):
        self.assertEqual(self.ecp.device_info()["software-version"], "16.0.4")
        self.assertEqual(self.ecp.active_app()["id"], "dev")
        self.ecp.launch_dev()
        self.ecp.keys(["Rev", "Up", "Select"])
        self.assertIn(("POST", "/launch/dev"), self.roku.requests)
        self.assertEqual([p for m, p in self.roku.requests if p.startswith("/keypress/")],
                         ["/keypress/Rev", "/keypress/Up", "/keypress/Select"])

    def test_a_refused_keypress_explains_the_tv_setting(self):
        self.roku.routes[("POST", "/keypress/")] = (403, "")
        with self.assertRaises(walk.WalkError) as e:
            self.ecp.keys(["Rev"])
        self.assertIn("Control by mobile apps", str(e.exception))

    def test_a_key_refused_in_permissive_mode_says_the_app_left(self):
        # TD-615, on the owner's TV: permissive, yet a Back was refused once an earlier Back had left the app.
        self.roku.routes[("GET", "/query/device-info")] = (200, DEVICE_INFO.replace("limited", "permissive"))
        self.roku.routes[("GET", "/query/active-app")] = (200, '<active-app><app>Roku</app></active-app>')
        self.roku.routes[("POST", "/keypress/")] = (403, "")
        with self.assertRaises(walk.WalkError) as e:
            self.ecp.keys(["Back"])
        message = str(e.exception)
        self.assertIn("permissive", message)
        self.assertIn("isn't in front", message)
        self.assertIn("Roku", message)
        self.assertNotIn("set it to", message)

    def test_an_unreachable_roku_is_a_walk_error(self):
        dead = walk.Ecp("127.0.0.1", 9, timeout=1, key_gap=0)
        with self.assertRaises(walk.WalkError):
            dead.device_info()


class WalkRunTests(unittest.TestCase):
    """A short unattended run against both stand-ins."""

    def setUp(self):
        listing = {"sessions": [session("walk-chatbot"), session("lejepa-walk"), session("lejepa-walk-first"),
                                session("walk-long")]}
        self.roku = Stub({
            ("GET", "/query/device-info"): (200, DEVICE_INFO),
            ("GET", "/query/active-app"): (200, '<active-app><app id="dev">ADAI Metrics</app></active-app>'),
            ("POST", "/launch/dev"): (200, ""),
            ("POST", "/keypress/"): (200, ""),
        })
        self.metrics = Stub({("GET", "/api/sessions"): (200, listing)})

    def tearDown(self):
        self.roku.close()
        self.metrics.close()

    def test_unattended_run_sends_the_picker_keys_and_reports_not_checked(self):
        ecp = walk.Ecp("127.0.0.1", self.roku.port, key_gap=0)
        server = walk.Server(f"http://127.0.0.1:{self.metrics.port}", tool=None)
        report = walk.run_walk(ecp, server, walk.select_steps(walk.steps(), "probe,launch,picker,chatbot"),
                               ask=None, settle=0, expected=False, out=lambda s: None)
        keys = [p[len("/keypress/"):] for m, p in self.roku.requests if p.startswith("/keypress/")]
        # The picker step opens it with Rewind; the chatbot step opens it again and picks walk-chatbot (row 0).
        self.assertEqual(keys[0], "Rev")
        self.assertEqual(keys[-6:], ["Rev", "Up", "Up", "Up", "Up", "Select"])
        results = {e["id"]: e["result"] for e in report.entries}
        self.assertEqual(results["probe"], "pass")
        self.assertEqual(results["launch"], "pass")
        self.assertEqual(results["picker"], "not checked")

    def test_a_run_without_the_probe_still_names_the_tv(self):
        # TD-615, on the owner's TV: an --only run after the first walk had "TV: ?" in its report.
        ecp = walk.Ecp("127.0.0.1", self.roku.port, key_gap=0)
        server = walk.Server(f"http://127.0.0.1:{self.metrics.port}", tool=None)
        report = walk.run_walk(ecp, server, walk.select_steps(walk.steps(), "refresh"), ask=None, settle=0,
                               expected=False, out=lambda s: None)
        self.assertIn("55R6A5R", report.markdown())

    def test_the_big_numbers_step_picks_walk_big(self):
        listing = {"sessions": [session("walk-chatbot"), session("walk-big")]}
        self.metrics.routes[("GET", "/api/sessions")] = (200, listing)
        ecp = walk.Ecp("127.0.0.1", self.roku.port, key_gap=0)
        server = walk.Server(f"http://127.0.0.1:{self.metrics.port}", tool=None)
        walk.run_walk(ecp, server, walk.select_steps(walk.steps(), "big-numbers"), ask=None, settle=0,
                      expected=False, out=lambda s: None)
        keys = [p[len("/keypress/"):] for m, p in self.roku.requests if p.startswith("/keypress/")]
        self.assertEqual(keys, ["Rev", "Up", "Up", "Down", "Select"])

    def test_answers_are_recorded(self):
        ecp = walk.Ecp("127.0.0.1", self.roku.port, key_gap=0)
        server = walk.Server(f"http://127.0.0.1:{self.metrics.port}", tool=None)
        answers = iter([("pass", "four rows"), ("fail", "row 2 clipped")])
        report = walk.run_walk(ecp, server, walk.select_steps(walk.steps(), "launch,picker,refresh"),
                               ask=lambda step: next(answers), settle=0, expected=False, out=lambda s: None)
        results = {e["id"]: (e["result"], e["note"]) for e in report.entries}
        self.assertEqual(results["picker"], ("pass", "four rows"))
        self.assertEqual(results["refresh"], ("fail", "row 2 clipped"))

    def test_unattended_settings_closes_the_dialog_it_opened(self):
        # Left open, Settings would take the keys meant for the picker.
        ecp = walk.Ecp("127.0.0.1", self.roku.port, key_gap=0)
        server = walk.Server(f"http://127.0.0.1:{self.metrics.port}", tool=None)
        walk.run_walk(ecp, server, walk.select_steps(walk.steps(), "settings"), ask=None, settle=0, expected=False,
                      out=lambda s: None)
        keys = [p[len("/keypress/"):] for m, p in self.roku.requests if p.startswith("/keypress/")]
        self.assertEqual(keys, ["Info", "Back"])

    def test_a_walk_that_stops_keeps_what_it_recorded(self):
        ecp = walk.Ecp("127.0.0.1", self.roku.port, key_gap=0)
        server = walk.Server(f"http://127.0.0.1:{self.metrics.port}", tool=None)
        self.roku.routes[("POST", "/keypress/")] = (403, "")
        with self.assertRaises(walk.WalkError) as e:
            walk.run_walk(ecp, server, walk.select_steps(walk.steps(), "probe,launch,picker"), ask=None, settle=0,
                          expected=False, out=lambda s: None)
        self.assertEqual([x["id"] for x in e.exception.report.entries], ["probe", "launch"])

    def test_a_step_needing_the_server_tool_is_skipped_without_one(self):
        ecp = walk.Ecp("127.0.0.1", self.roku.port, key_gap=0)
        server = walk.Server(f"http://127.0.0.1:{self.metrics.port}", tool=None)
        report = walk.run_walk(ecp, server, walk.select_steps(walk.steps(), "offline"), ask=None, settle=0, out=lambda s: None,
                               expected=False)
        self.assertEqual(report.entries[0]["result"], "skipped")
        self.assertIn("test_server.sh", report.entries[0]["note"])


def recorded_dump() -> str:
    """The owner's TV showing a LeJEPA session's dashboard (tests/fixtures/roku_walk/README.md)."""
    return (WALK_FIXTURES / "sgnodes_lejepa_dashboard.xml").read_text()


def with_overlay(dump: str, component: str) -> str:
    """The recorded dump with one overlay (SessionPicker, SettingsDialog, LowestPairsPanel) shown."""
    out, n = re.subn(r'(<%s [^>]*?)visible="false" ' % component, r"\1", dump, count=1)
    assert n == 1, component
    return out


def lejepa_expected() -> list[dict]:
    """What the recorded screen's visible cards show, as expected_view() gives them."""
    return [
        {"id": "epoch", "title": "EPOCH PROGRESS", "hint": "", "value": "5 / 20", "sub": "23%  complete",
         "stats": [], "table": []},
        {"id": "sample", "title": "SAMPLE PROGRESS", "hint": "", "value": "2,700,992 / 4,319,436",
         "sub": "63% — total: 19,979,126", "stats": [], "table": []},
        {"id": "eta", "title": "TIME REMAINING", "hint": "", "value": "2161h 58m 00s", "sub": "Elapsed: 650h 25m 19s",
         "stats": [], "table": []},
        {"id": "throughput", "title": "THROUGHPUT", "hint": "", "value": "8.611", "sub": "samples / second",
         "stats": [], "table": []},
        {"id": "advanced", "title": "ADVANCED DIAGNOSTICS", "hint": "", "value": None, "sub": "",
         "stats": [["Gradient Variance", "—"], ["Compute Ratio", "98.5%"], ["Weight Update", "—"],
                   ["Act. Saturation", "0.7%"], ["Attn Entropy", "0.5000"], ["Gates (world/mem)", "—"],
                   ["Padding Eff.", "—"], ["Grad Clip", "—"], ["Clip Spikes", "0"]], "table": []},
        {"id": "loss", "title": "PREDICTOR LOSS", "hint": "", "value": "0.0001", "sub": "",
         "stats": [["RUNNING AVG", "0.0017"], ["BEST EPOCH", "0"]], "table": []},
        {"id": "sigreg", "title": "SIGREG LOSS", "hint": "", "value": "0.0082", "sub": "",
         "stats": [["PRED/TARGET COS", "0.9966"], ["MASKING RATIO", "25.1%"]], "table": []},
        {"id": "chart", "title": "LOSS HISTORY", "hint": "", "value": None, "sub": "", "stats": [], "table": []},
        {"id": "lr", "title": "LEARNING RATE", "hint": "", "value": "0.00016", "sub": "", "stats": [], "table": []},
        {"id": "variance", "title": "SIGREG PROJECTION VARIANCE", "hint": "", "value": "0.9869", "sub": "",
         "stats": [["STDDEV ACROSS DIRECTIONS", "0.3434"]], "table": []},
        {"id": "gradNorm", "title": "GRADIENT NORM", "hint": "", "value": "0.2231", "sub": "", "stats": [],
         "table": []},
        {"id": "session", "title": "SESSION TOTALS", "hint": "OK ▸ Switch", "value": None, "sub": "",
         "stats": [["Total Samples", "19,979,126"], ["Session ID", "1"], ["Total Time", "650h 25m 19s"],
                   ["Best Epoch", "0"]], "table": []},
    ]


class ScreenTests(unittest.TestCase):
    """TD-619: reading the TV's screen from ECP's query/sgnodes/all, recorded on the owner's TV."""

    def test_the_visible_cards_in_order(self):
        screen = walk.parse_screen(recorded_dump())
        self.assertEqual([c.title for c in screen.cards], [c["title"] for c in lejepa_expected()])
        self.assertNotIn("VALIDATION LOSS", [c.title for c in screen.cards], "a hidden card isn't on the screen")

    def test_a_cards_fields(self):
        screen = walk.parse_screen(recorded_dump())
        loss = screen.card("PREDICTOR LOSS")
        self.assertEqual(loss.value, "0.0001")
        self.assertEqual(loss.sub, "", "a hidden sub line reads as empty")
        self.assertEqual(loss.stats, [("RUNNING AVG", "0.0017"), ("BEST EPOCH", "0")], "the gauge's ticks aren't stats")
        advanced = screen.card("ADVANCED DIAGNOSTICS")
        self.assertIsNone(advanced.value, "a hidden value reads as None")
        self.assertEqual(advanced.stats[0], ("Gradient Variance", "—"))
        self.assertEqual(len(advanced.stats), 9)
        self.assertEqual(screen.card("SESSION TOTALS").hint, "OK ▸ Switch")
        self.assertIsNone(screen.card("NO SUCH CARD"))

    def test_the_header_focus_and_overlay(self):
        screen = walk.parse_screen(recorded_dump())
        self.assertEqual(screen.badge, "lejepa-bodacious-badger  ACTIVE")
        self.assertEqual(screen.connection, "Connected")
        self.assertEqual(screen.status, "")
        self.assertEqual(screen.focused, "EPOCH PROGRESS")
        self.assertEqual(screen.overlay, "")
        self.assertEqual(screen.chart_texts[-2:], ["● Predictor", "● SIGReg"])

    def test_the_charts_x_labels_and_their_slant(self):
        screen = walk.parse_screen(recorded_dump())
        self.assertEqual(screen.chart_x_labels, [("E1", 0.0), ("E2", 0.0), ("E3", 0.0), ("E4", 0.0)])
        slanted = recorded_dump().replace('text="E2" color', 'rotation="0.7853982" text="E2" color')
        self.assertEqual(walk.parse_screen(slanted).chart_x_labels[1], ("E2", 0.7853982))

    def test_hidden_overlays_show_nothing(self):
        # The hidden picker still holds its rows on the TV; they aren't on the screen.
        screen = walk.parse_screen(recorded_dump())
        self.assertEqual(screen.picker_rows, [])
        self.assertEqual(screen.overlay_texts, [])

    def test_the_picker_when_open(self):
        screen = walk.parse_screen(with_overlay(recorded_dump(), "SessionPicker"))
        self.assertEqual(screen.overlay, "picker")
        self.assertEqual(screen.picker_rows, ["lejepa-bodacious-badger", "0-default"])
        self.assertEqual(screen.picker_focus, "lejepa-bodacious-badger")
        self.assertIn("SELECT SESSION", screen.overlay_texts)

    def test_settings_when_open(self):
        screen = walk.parse_screen(with_overlay(recorded_dump(), "SettingsDialog"))
        self.assertEqual(screen.overlay, "settings")
        self.assertIn("Address: http://192.0.2.16:8081", screen.overlay_texts)

    def test_a_dump_that_isnt_the_app_is_an_empty_screen(self):
        self.assertIsNone(walk.parse_screen("not xml"))
        self.assertIsNone(walk.parse_screen("<sgnodes><All_Nodes/></sgnodes>"))


class CompareCardsTests(unittest.TestCase):
    """TD-619: a step passes when every card shows what the app's logic works out off the TV."""

    def test_the_same_cards_pass(self):
        self.assertEqual(walk.compare_cards(lejepa_expected(), walk.parse_screen(recorded_dump())), [])

    def test_time_based_fields_are_not_compared(self):
        # lejepa_expected()'s time remaining, throughput and total time differ from the recording's.
        exp = lejepa_expected()
        self.assertNotEqual(exp[2]["value"], walk.parse_screen(recorded_dump()).card("TIME REMAINING").value)
        self.assertEqual(walk.compare_cards(exp, walk.parse_screen(recorded_dump())), [])

    def test_a_different_value_fails_and_says_where(self):
        dump = recorded_dump().replace('text="0.0082"', 'text="8.2e-03"')
        diffs = walk.compare_cards(lejepa_expected(), walk.parse_screen(dump))
        self.assertEqual(len(diffs), 1)
        self.assertIn("SIGREG LOSS", diffs[0])
        self.assertIn("0.0082", diffs[0])
        self.assertIn("8.2e-03", diffs[0])

    def test_a_different_stat_fails(self):
        dump = recorded_dump().replace('text="0.3434"', 'text="0.343"')
        diffs = walk.compare_cards(lejepa_expected(), walk.parse_screen(dump))
        self.assertEqual(len(diffs), 1)
        self.assertIn("STDDEV ACROSS DIRECTIONS", diffs[0])

    def test_a_missing_or_extra_card_fails(self):
        exp = lejepa_expected()
        extra = exp[:6] + [{"id": "validation", "title": "VALIDATION LOSS", "hint": "", "value": "1.0000", "sub": "",
                            "stats": [], "table": []}] + exp[6:]
        self.assertTrue(any("VALIDATION LOSS" in d and "not shown" in d
                            for d in walk.compare_cards(extra, walk.parse_screen(recorded_dump()))))
        fewer = [c for c in exp if c["id"] != "variance"]
        self.assertTrue(any("SIGREG PROJECTION VARIANCE" in d and "shouldn't" in d
                            for d in walk.compare_cards(fewer, walk.parse_screen(recorded_dump()))))

    def test_named_values_only(self):
        # The precision step checks a few cards against fixed text.
        screen = walk.parse_screen(recorded_dump())
        self.assertEqual(walk.compare_values({"PREDICTOR LOSS": "0.0001", "SIGREG LOSS": "0.0082"}, screen), [])
        diffs = walk.compare_values({"PREDICTOR LOSS": "0.00012"}, screen)
        self.assertEqual(len(diffs), 1)
        self.assertIn("0.00012", diffs[0])


class FocusCheckTests(unittest.TestCase):
    """TD-619: each arrow moves the focus to the card focusMap() gives."""

    MAP = {"epoch": {"up": None, "down": "sample", "left": None, "right": "loss"},
           "sample": {"up": "epoch", "down": None, "left": None, "right": "loss"},
           "loss": {"up": None, "down": None, "left": "epoch", "right": None}}
    TITLES = {"epoch": "EPOCH PROGRESS", "sample": "SAMPLE PROGRESS", "loss": "TRAINING LOSS"}

    def test_the_expected_moves_pass(self):
        seen = ["EPOCH PROGRESS", "TRAINING LOSS", "EPOCH PROGRESS", "SAMPLE PROGRESS"]
        self.assertEqual(walk.check_focus(self.MAP, self.TITLES, ["Right", "Left", "Down"], seen), [])

    def test_a_missed_key_fails(self):
        seen = ["EPOCH PROGRESS", "TRAINING LOSS", "TRAINING LOSS", "TRAINING LOSS"]
        diffs = walk.check_focus(self.MAP, self.TITLES, ["Right", "Left", "Down"], seen)
        self.assertIn("after Left", diffs[0])
        self.assertIn("EPOCH PROGRESS", diffs[0])

    def test_an_edge_keeps_the_focus(self):
        self.assertEqual(walk.check_focus(self.MAP, self.TITLES, ["Up"], ["EPOCH PROGRESS", "EPOCH PROGRESS"]), [])

    def test_no_focused_card_fails(self):
        self.assertTrue(walk.check_focus(self.MAP, self.TITLES, ["Down"], ["EPOCH PROGRESS", None]))


class EchoedOkTests(unittest.TestCase):
    """TD-619: whether the TV passes a list's OK on to the scene, from MainScene's console line."""

    def test_counts_the_swallowed_oks(self):
        lines = ["MainScene: swallowed an echoed OK", "LossChart: redrew 20 nodes in 9 ms",
                 "MainScene: swallowed an echoed OK"]
        self.assertEqual(walk.echoed_oks(lines), 2)
        self.assertEqual(walk.echoed_oks([]), 0)

    def test_the_report_says_what_was_seen(self):
        r = walk.Report()
        r.echo = {"closes": 4, "echoed": 0}
        self.assertIn("0 of 4", r.markdown())


class PrecisionTests(unittest.TestCase):
    """TD-619: the precision step. metrics_api_server keeps metrics as 32-bit floats and sends six decimals
    (std::fixed). A Roku's ParseJson reads that text back into the stored float, and the Roku shows it rounded: the
    right digits (the owner's decision, December 23, 2026), as the Tizen app does since TD-620. Rounding the text as a
    double, as the Tizen app did before, differs at four decimals when the text ends in 50."""

    PUSHED = {"TRAINING LOSS": 2.34565, "VALIDATION LOSS": 1.23455, "GRADIENT NORM": 0.98765}

    @staticmethod
    def f32(v: float) -> float:
        import struct
        return struct.unpack("f", struct.pack("f", v))[0]

    def test_js_to_fixed_rounds_the_exact_double_half_up(self):
        self.assertEqual(walk.js_to_fixed(2.34565, 4), "2.3457")
        self.assertEqual(walk.js_to_fixed(1.03125, 4), "1.0313", "a true tie rounds up, as toFixed does")
        self.assertEqual(walk.js_to_fixed(-0.5, 0), "-1")
        self.assertEqual(walk.js_to_fixed(250000.5, 4), "250000.5000")

    def test_the_pushed_values_tell_a_double_from_a_float(self):
        for title, v in self.PUSHED.items():
            text = f"{self.f32(v):.6f}"  # what the server sends
            tizen = walk.js_to_fixed(float(text), 4)
            as_float = walk.js_to_fixed(self.f32(float(text)), 4)
            self.assertNotEqual(tizen, as_float, title)

    def test_the_expected_text_is_the_stored_float_rounded(self):
        # The server's text, as parsed: 2.34565 here stands for its "2.345650".
        current = {"current_loss": 2.34565, "current_validation_loss": 1.23455, "current_gradient_norm": 0.98765}
        self.assertEqual(walk.precise_expected(current),
                         {"TRAINING LOSS": "2.3456", "VALIDATION LOSS": "1.2345", "GRADIENT NORM": "0.9876"})
        self.assertEqual(walk.precise_expected(None), {})
        self.assertFalse(hasattr(walk, "tizen_shows"), "TD-620: both apps show the stored float's digits")

    def test_the_test_server_pushes_those_values(self):
        text = TEST_SERVER.read_text()
        self.assertIn("push_precise walk-precise", text)
        for v in self.PUSHED.values():
            self.assertIn(str(v), text)

    def test_the_step_comes_after_big_numbers(self):
        ids = [s.id for s in walk.steps()]
        self.assertEqual(ids.index("precision"), ids.index("big-numbers") + 1)


class StepKindTests(unittest.TestCase):
    """TD-619: the report says how each step was checked; only what needs eyes or hands is asked."""

    def test_every_step_names_how_it_is_checked(self):
        for s in walk.steps():
            self.assertIn(s.how, ("ECP", "screen", "eyes"), s.id)

    def test_only_typing_steps_are_eyes_only(self):
        eyes = [s.id for s in walk.steps() if s.how == "eyes"]
        self.assertEqual(eyes, ["settings", "bad-port"])

    def test_the_screen_steps(self):
        by_id = {s.id: s for s in walk.steps()}
        for sid in ("picker", "chatbot", "focus", "refresh", "sample-quality", "session-totals", "chart-samples",
                    "chart-epochs", "lejepa", "lejepa-first", "big-numbers", "precision", "offline", "recovery",
                    "evicted"):
            self.assertEqual(by_id[sid].how, "screen", sid)

    def test_the_report_has_a_how_column(self):
        r = walk.Report()
        r.add("picker", "The session picker", "pass", "", how="screen")
        self.assertIn("| Step | Check | How | Result | Note |", r.markdown())
        self.assertIn("| picker | The session picker | screen | pass |", r.markdown())


class ScreenWalkTests(unittest.TestCase):
    """TD-619: steps that read the screen, against a stand-in TV answering query/sgnodes/all."""

    def setUp(self):
        self.dump = recorded_dump()
        listing = {"sessions": [session("walk-chatbot"), session("walk-long"), session("0-default", False)]}
        self.roku = Stub({
            ("GET", "/query/device-info"): (200, DEVICE_INFO),
            ("GET", "/query/active-app"): (200, '<active-app><app id="dev">ADAI Metrics</app></active-app>'),
            ("GET", "/query/sgnodes/all"): (200, self.dump),
            ("POST", "/keypress/"): (200, ""),
        })
        self.metrics = Stub({("GET", "/api/sessions"): (200, listing)})
        self.ecp = walk.Ecp("127.0.0.1", self.roku.port, key_gap=0)
        self.server = walk.Server(f"http://127.0.0.1:{self.metrics.port}", tool=None)

    def tearDown(self):
        self.roku.close()
        self.metrics.close()

    def run_steps(self, only, ask=None):
        return walk.run_walk(self.ecp, self.server, walk.select_steps(walk.steps(), only), ask=ask, settle=0,
                             expected=False, out=lambda s: None)

    def result(self, report, sid):
        return [(e["result"], e["note"], e["how"]) for e in report.entries if e["id"] == sid][0]

    def test_refresh_passes_on_a_connected_dashboard(self):
        self.assertEqual(self.result(self.run_steps("refresh"), "refresh")[:1], ("pass",))

    def test_refresh_fails_when_disconnected(self):
        self.roku.routes[("GET", "/query/sgnodes/all")] = (200, self.dump.replace('text="Connected"',
                                                                                  'text="Reconnecting (2)"'))
        result, note, how = self.result(self.run_steps("refresh"), "refresh")
        self.assertEqual((result, how), ("fail", "screen"))
        self.assertIn("Reconnecting (2)", note)

    def test_the_picker_step_fails_when_the_picker_is_closed(self):
        result, note, _ = self.result(self.run_steps("picker"), "picker")
        self.assertEqual(result, "fail")
        self.assertIn("picker", note)

    def test_the_picker_step_checks_the_rows_against_the_server(self):
        self.roku.routes[("GET", "/query/sgnodes/all")] = (200, with_overlay(self.dump, "SessionPicker"))
        result, note, _ = self.result(self.run_steps("picker"), "picker")
        self.assertEqual(result, "fail", "the TV lists other sessions than the server")
        self.assertIn("walk-chatbot", note)

    def test_a_screen_pass_still_asks_what_only_eyes_see(self):
        # The picker step's rows can't show clipping; the person is asked about that, and a fail there counts.
        dump = with_overlay(self.dump, "SessionPicker")
        dump = dump.replace('text="lejepa-bodacious-badger"', 'text="walk-chatbot"', 1)
        dump = dump.replace('text="0-default"', 'text="walk-long"', 1)
        self.metrics.routes[("GET", "/api/sessions")] = (200, {"sessions": [session("walk-chatbot"), session("walk-long")]})
        self.roku.routes[("GET", "/query/sgnodes/all")] = (200, dump)
        asked = []
        report = self.run_steps("picker", ask=lambda step: asked.append(step.id) or ("fail", "a row clipped"))
        self.assertEqual(asked, ["picker"])
        result, note, how = self.result(report, "picker")
        self.assertEqual((result, how), ("fail", "screen + eyes"))
        self.assertIn("a row clipped", note)

    def test_unattended_a_screen_pass_says_the_look_wasnt_checked(self):
        dump = with_overlay(self.dump, "SessionPicker")
        dump = dump.replace('text="lejepa-bodacious-badger"', 'text="walk-chatbot"', 1)
        dump = dump.replace('text="0-default"', 'text="walk-long"', 1)
        self.metrics.routes[("GET", "/api/sessions")] = (200, {"sessions": [session("walk-chatbot"), session("walk-long")]})
        self.roku.routes[("GET", "/query/sgnodes/all")] = (200, dump)
        result, note, _ = self.result(self.run_steps("picker"), "picker")
        self.assertEqual(result, "pass")
        self.assertIn("look", note)

    def test_without_a_screen_the_step_is_asked(self):
        # A TV that doesn't answer query/sgnodes/all (developer mode off): the walk asks, as before TD-619.
        del self.roku.routes[("GET", "/query/sgnodes/all")]
        report = self.run_steps("refresh", ask=lambda step: ("pass", "seen"))
        self.assertEqual(self.result(report, "refresh"), ("pass", "seen", "eyes"))

    def chart_dump(self, labels, slanted):
        """The recorded dump in samples mode, its x labels replaced: (text, x) each."""
        status = re.search(r'<Label name="status"[^>]*>', self.dump).group(0)
        dump = self.dump.replace(status, status.replace('text=""', 'text="Chart: by samples"'))
        group = re.search(r'(<RenderableNode children="4" name="xLabels"[^>]*>)(.*?)(</RenderableNode>)', dump, re.S)
        rot = ' rotation="0.7853982"' if slanted else ""
        body = "".join(f'<Label translation="{{{x}, 308}}"{rot} text="{t}" />' for t, x in labels)
        return dump[:group.start(2)] + body + dump[group.end(2):]

    def test_chart_samples_checks_the_slant_by_the_charts_rule(self):
        # The chart slants its x labels when the longest (10 px a character) won't fit between two with 6 px to spare.
        # The second TV walk: walk-long's E2:3 ... E3:82 (five characters, 56.5 px apart) rightly stayed flat.
        short = [(f"E3:{i}", 19 + 56.5 * i) for i in range(10)]
        long = [(f"E5:27118{i:02d}", 19 + 56.5 * i) for i in range(10)]
        for labels, slanted, want in [(short, False, "pass"), (short, True, "fail"), (long, True, "pass"),
                                      (long, False, "fail")]:
            self.roku.routes[("GET", "/query/sgnodes/all")] = (200, self.chart_dump(labels, slanted))
            result, note, _ = self.result(self.run_steps("chart-samples"), "chart-samples")
            self.assertEqual(result, want, (labels[0][0], slanted, note))

    def test_focus_reads_the_screen_after_every_key(self):
        report = self.run_steps("focus")
        reads = [p for m, p in self.roku.requests if p == "/query/sgnodes/all"]
        self.assertEqual(len(reads), 6, "once before the five keys and once after each")
        result, note, _ = self.result(report, "focus")
        self.assertEqual(result, "fail", "the recorded screen never moves its focus")
        self.assertIn("after Right", note)



class WalkFixTests(unittest.TestCase):
    """TD-619: what the first walk on the TV showed about the walk itself."""

    def setUp(self):
        self.dump = recorded_dump()
        listing = {"sessions": [session("walk-chatbot"), session("lejepa-walk-first"), session("walk-long")]}
        self.roku = Stub({
            ("GET", "/query/device-info"): (200, DEVICE_INFO),
            ("GET", "/query/active-app"): (200, '<active-app><app id="dev">ADAI Metrics</app></active-app>'),
            ("GET", "/query/sgnodes/all"): (200, self.dump),
            ("POST", "/keypress/"): (200, ""),
        })
        self.metrics = Stub({("GET", "/api/sessions"): (200, listing)})
        self.ecp = walk.Ecp("127.0.0.1", self.roku.port, key_gap=0)
        self.server = walk.Server(f"http://127.0.0.1:{self.metrics.port}", tool=None)

    def tearDown(self):
        self.roku.close()
        self.metrics.close()

    def keys(self):
        return [p[len("/keypress/"):] for m, p in self.roku.requests if p.startswith("/keypress/")]

    def test_a_pick_that_doesnt_land_is_tried_again(self):
        # The recorded screen watches another session, so the first try didn't land.
        ctx = walk.Context(self.ecp, self.server, walk.Report(), 0, False, None, "", lambda s: None)
        ctx.pick("walk-chatbot")
        once = ["Rev", "Up", "Up", "Up", "Select"]
        self.assertEqual(self.keys(), once + once)

    def test_a_pick_that_lands_is_not_repeated(self):
        dump = self.dump.replace('text="lejepa-bodacious-badger  ACTIVE"', 'text="walk-chatbot  ACTIVE"')
        self.roku.routes[("GET", "/query/sgnodes/all")] = (200, dump)
        ctx = walk.Context(self.ecp, self.server, walk.Report(), 0, False, None, "", lambda s: None)
        ctx.pick("walk-chatbot")
        self.assertEqual(self.keys(), ["Rev", "Up", "Up", "Up", "Select"])

    def test_settings_still_open_after_the_answer_fails_the_step(self):
        # The first TV walk: the picker step found Settings still open after the two Settings steps.
        self.roku.routes[("GET", "/query/sgnodes/all")] = (200, with_overlay(self.dump, "SettingsDialog"))
        prompts = []
        report = walk.run_walk(self.ecp, self.server, walk.select_steps(walk.steps(), "bad-port"),
                               ask=lambda step: ("pass", ""), settle=0, expected=False, out=lambda s: None,
                               prompt=prompts.append)
        self.assertEqual(len(prompts), 1, "asked once to close it")
        self.assertIn("Settings", prompts[0])
        e = report.entries[0]
        self.assertEqual(e["result"], "fail")
        self.assertIn("Settings is still open", e["note"])

    def test_settings_on_the_wrong_server_fails_the_step(self):
        dump = with_overlay(self.dump, "SessionPicker")  # its subtitle names the real server
        self.roku.routes[("GET", "/query/sgnodes/all")] = (200, dump)
        report = walk.run_walk(self.ecp, self.server, walk.select_steps(walk.steps(), "settings"),
                               ask=lambda step: ("pass", ""), settle=0, expected=False, out=lambda s: None,
                               tv_server="Server 192.168.1.20, Port 18081", prompt=lambda t: None)
        e = report.entries[0]
        self.assertEqual(e["result"], "fail")
        self.assertIn("192.0.2.16", e["note"])

    def test_settings_on_the_test_server_passes(self):
        dump = with_overlay(self.dump, "SessionPicker").replace("http://192.0.2.16:8081", "http://192.168.1.20:18081")
        self.roku.routes[("GET", "/query/sgnodes/all")] = (200, dump)
        report = walk.run_walk(self.ecp, self.server, walk.select_steps(walk.steps(), "settings"),
                               ask=lambda step: ("pass", ""), settle=0, expected=False, out=lambda s: None,
                               tv_server="Server 192.168.1.20, Port 18081", prompt=lambda t: None)
        self.assertEqual(report.entries[0]["result"], "pass")

    def test_recovery_accepts_the_picker_a_restarts_404_opens(self):
        # The restarted server restores sessions as idle and answers 404 until they are pushed again, so the app may
        # find its session lost and open the picker, as for any lost session (the second TV walk).
        import tempfile
        dump = with_overlay(self.dump, "SessionPicker").replace('text="lejepa-bodacious-badger"', 'text="lejepa-walk-first"', 1)
        self.roku.routes[("GET", "/query/sgnodes/all")] = (200, dump)
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "test_server.sh"
            fake.write_text("echo done\n")
            server = walk.Server(f"http://127.0.0.1:{self.metrics.port}", tool=fake)
            report = walk.run_walk(self.ecp, server, walk.select_steps(walk.steps(), "recovery"), ask=None, settle=0,
                                   expected=False, out=lambda s: None)
            e = report.entries[0]
            self.assertEqual(e["result"], "pass", e["note"])
            self.assertIn("picker", e["note"])
            # A picker without the session isn't a recovery.
            self.roku.routes[("GET", "/query/sgnodes/all")] = (200, with_overlay(self.dump, "SessionPicker"))
            report = walk.run_walk(self.ecp, server, walk.select_steps(walk.steps(), "recovery"), ask=None, settle=0,
                                   expected=False, out=lambda s: None)
            self.assertEqual(report.entries[0]["result"], "fail")

    def test_offline_and_recovery_watch_a_session_the_server_pushes_early(self):
        # Watching walk-precise (pushed last), the restarted server answered 404 for it at first and the app opened
        # the picker. The offline step picks lejepa-walk-first, which recovery expects.
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "test_server.sh"
            fake.write_text("echo done\n")
            server = walk.Server(f"http://127.0.0.1:{self.metrics.port}", tool=fake)
            walk.run_walk(self.ecp, server, walk.select_steps(walk.steps(), "offline"), ask=None, settle=0,
                          expected=False, out=lambda s: None)
        self.assertEqual(self.keys()[:6], ["Rev", "Up", "Up", "Up", "Down", "Select"])


@unittest.skipUnless(walk.brs_cli_path().exists(), "needs brs-cli (npm ci in tests/roku/)")
class ExpectedFloatsTests(unittest.TestCase):
    def test_the_expected_view_reads_numbers_as_a_roku_does(self):
        # The second walk on the TV: a Roku's ParseJson gives a Float for 2.345650, as brs-cli's does, and shows 2.3456
        # (the first walk's 2.3457 came from TD-616's Int() rounding through a float).
        current = dict(response("chatbot/metrics_current"))
        current["current_loss"] = 2.34565
        v = walk.expected_view(current, None, None, "walk-precise")
        loss = [c for c in v["cards"] if c["id"] == "loss"][0]
        self.assertEqual(loss["value"], "2.3456")


@unittest.skipUnless(walk.brs_cli_path().exists(), "needs brs-cli (npm ci in tests/roku/)")
class ExpectedScreenTests(unittest.TestCase):
    """What each card should show, worked out off the TV by the app's own logic, for comparing with the screen."""

    def fixture_case(self, name: str, arg):
        f = json.loads((FIXTURES / f"{name}.json").read_text())
        for c in f["cases"]:
            if c["args"] == [arg]:
                return c["expected"]
        self.fail(f"{name} has no case for {arg!r}")

    def test_chatbot_screen_matches_the_shared_fixtures(self):
        current = response("chatbot/metrics_current")
        lines = walk.expected_screen(current, None, response("chatbot/metrics_sample-quality"), "walk-chatbot")
        text = "\n".join(lines)
        self.assertIn("TRAINING LOSS", text)
        self.assertIn("VALIDATION LOSS", text)
        self.assertIn("SAMPLE QUALITY", text)
        self.assertNotIn("SIGREG LOSS", text)
        lr = [l for l in lines if l.startswith("LEARNING RATE")]
        self.assertEqual(len(lr), 1)
        self.assertTrue(lr[0].endswith(self.fixture_case("fmt_lr", current["current_learning_rate"])), lr[0])

    def test_lejepa_screen_uses_the_lejepa_layout(self):
        lines = walk.expected_screen(response("lejepa-later/metrics_current"), response("lejepa-later/metrics_lejepa"),
                                     None, "lejepa-walk")
        text = "\n".join(lines)
        self.assertIn("PREDICTOR LOSS", text)
        self.assertIn("SIGREG LOSS", text)
        self.assertNotIn("VALIDATION LOSS", text)
        self.assertNotIn("SAMPLE QUALITY", text)

    def test_the_view_gives_the_cards_focus_map_and_pairs(self):
        # TD-619: the structured view the screen checks compare with.
        v = walk.expected_view(response("chatbot/metrics_current"), None,
                               response("chatbot/metrics_sample-quality"), "walk-chatbot")
        ids = [c["id"] for c in v["cards"]]
        self.assertIn("validation", ids)
        self.assertNotIn("sigreg", ids)
        sq = [c for c in v["cards"] if c["id"] == "sampleQuality"][0]
        self.assertEqual(sq["table"][:3], ["MEAN", "P10", "MEDIAN"], "the heads, then each row's label and cells")
        self.assertEqual(sq["table"][3], "Train")
        self.assertEqual(v["focus"]["epoch"]["right"], "loss")
        self.assertIsNone(v["focus"]["epoch"]["up"])
        self.assertIn("rows", v["pairs"])
        self.assertTrue(v["badge"].startswith("walk-chatbot"))

    def test_odd_characters_in_the_response_survive(self):
        current = dict(response("chatbot/metrics_current"))
        current["label"] = 'a "quoted" label\nwith a newline'
        self.assertTrue(walk.expected_screen(current, None, None, "k"))


if __name__ == "__main__":
    unittest.main()
