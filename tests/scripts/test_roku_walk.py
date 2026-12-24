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
import sys
import threading
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TOOL = REPO_ROOT / "roku-metrics-app" / "tools" / "ecp_walk.py"
RESPONSES = REPO_ROOT / "tests" / "fixtures" / "metrics_dashboard" / "responses"
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "metrics_dashboard"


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
        self.assertIn("| picker | The session picker | pass | four sessions |", md)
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

    def test_odd_characters_in_the_response_survive(self):
        current = dict(response("chatbot/metrics_current"))
        current["label"] = 'a "quoted" label\nwith a newline'
        self.assertTrue(walk.expected_screen(current, None, None, "k"))


if __name__ == "__main__":
    unittest.main()
