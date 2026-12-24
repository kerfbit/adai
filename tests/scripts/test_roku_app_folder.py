#!/usr/bin/env python3
"""Tests for roku-metrics-app/'s package contents and its git hygiene (TD-608).

Runnable standalone: `python3 tests/scripts/test_roku_app_folder.py`.
Standard library plus the `git` command.

A Roku installs a zip with a `manifest` at its root. These checks are what can be verified without a Roku or
BrightScript tools (those come with TD-609): the manifest's keys and the images it names, every SceneGraph
component's XML and the scripts it loads, and that the developer password file and built zips can't be committed
(the Tizen app's signing secrets took TD-602 to TD-606 to clean up).
"""
from __future__ import annotations

import re
import shutil
import struct
import subprocess
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
APP_NAME = "roku-metrics-app"
APP = REPO_ROOT / APP_NAME


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)


def read_manifest() -> dict[str, str]:
    entries = {}
    for line in (APP / "manifest").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            entries[key.strip()] = value.strip()
    return entries


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[:24]
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError(f"{path} is not a PNG")
    return struct.unpack(">II", data[16:24])


def pkg_path(uri: str) -> Path:
    if not uri.startswith("pkg:/"):
        raise ValueError(f"{uri!r} is not a pkg:/ path")
    return APP / uri[len("pkg:/"):]


class ManifestTests(unittest.TestCase):
    def test_manifest_has_the_required_keys(self):
        m = read_manifest()
        self.assertEqual(m.get("title"), "ADAI Training Metrics")
        for key in ("major_version", "minor_version", "build_version"):
            self.assertRegex(m.get(key, ""), r"^\d+$", key)
        self.assertEqual(m.get("ui_resolutions"), "fhd")

    def test_icons_and_splash_exist_at_roku_sizes(self):
        m = read_manifest()
        for key, size in (("mm_icon_focus_fhd", (540, 405)), ("mm_icon_focus_hd", (290, 218)),
                          ("splash_screen_fhd", (1920, 1080))):
            path = pkg_path(m[key])
            self.assertTrue(path.is_file(), f"{key}: {path}")
            self.assertEqual(png_size(path), size, key)

    def test_main_brs_starts_the_main_scene(self):
        main = (APP / "source" / "main.brs").read_text()
        self.assertRegex(main, r"(?im)^\s*sub\s+main\s*\(")
        self.assertIn('CreateScene("MainScene")', main)

    def test_main_keeps_the_screen_awake(self):
        # The event loop wakes on a timeout (not wait(0), which would block forever) and reports activity to the
        # TV through the app manager, so the screensaver never starts while the app is open.
        main = (APP / "source" / "main.brs").read_text()
        self.assertIn('CreateObject("roAppManager")', main)
        self.assertIn("keepScreenAwake(", main)
        self.assertRegex(main, r"wait\(\s*keepAwakeSeconds\(\)\s*\*\s*1000")
        self.assertNotRegex(main, r"wait\(\s*0\s*,")


class ChartTimingTests(unittest.TestCase):
    def test_chart_redraw_time_goes_to_the_console(self):
        # TD-615: the walk-through reads the redraw time of a full samples-mode chart from the debug console (port
        # 8085), in the line ecp_walk.py's chart_timing() parses.
        chart = (APP / "components" / "LossChart.brs").read_text()
        self.assertIn('CreateObject("roTimespan")', chart)
        self.assertRegex(chart, r'print\s+"LossChart: redrew "\s*\+')
        self.assertIn('" nodes in "', chart)
        self.assertIn("TotalMilliseconds()", chart)


class SettingsFocusTests(unittest.TestCase):
    # TD-615, on the owner's TV: after Settings, the hidden SettingsDialog still had the focus (ECP query/sgnodes),
    # so it swallowed every remote key and the app looked frozen.
    def test_a_hidden_settings_dialog_passes_keys_on(self):
        dialog = (APP / "components" / "SettingsDialog.brs").read_text()
        key_event = dialog[dialog.index("function onKeyEvent"):]
        key_event = key_event[:key_event.index("end function")]
        self.assertRegex(key_event, r"if\s+not\s+m\.top\.visible\s+then\s+return\s+false")

    def test_the_keyboard_closing_refocuses_only_a_showing_dialog(self):
        dialog = (APP / "components" / "SettingsDialog.brs").read_text()
        closed = dialog[dialog.index("sub onKeyboardClosed"):]
        closed = closed[:closed.index("end sub")]
        self.assertRegex(closed, r"if\s+m\.top\.visible\s+then\s+m\.top\.setFocus\(true\)")
        self.assertNotRegex(closed, r"(?m)^\s*m\.top\.setFocus\(true\)")


class DashboardFocusTests(unittest.TestCase):
    # TD-615, on the owner's TV: after the picker closed, its hidden MarkupList still had the focus (ECP
    # query/sgnodes), although hidePicker() had called m.top.setFocus(true). A Roku doesn't move the focus to the scene
    # from one of its own descendants, so the hidden list took Up/Down (the dashboard "missed" presses) and OK (it
    # switched sessions). The dashboard keeps the focus on a focusable child of the scene instead.
    def test_the_scene_has_a_focusable_key_holder(self):
        root = ET.parse(APP / "components" / "MainScene.xml").getroot()
        holder = [n for n in root.iter() if n.get("id") == "keys"]
        self.assertEqual(len(holder), 1, "MainScene.xml needs one node with id keys")
        self.assertEqual(holder[0].get("focusable"), "true")

    def test_the_dashboard_never_focuses_the_scene_itself(self):
        scene = (APP / "components" / "MainScene.brs").read_text()
        self.assertEqual(scene.count("m.top.setFocus("), 0, "MainScene.brs focuses the scene itself")
        self.assertIn("m.keys.setFocus(true)", scene)

    def test_closing_an_overlay_gives_the_focus_to_the_key_holder(self):
        scene = (APP / "components" / "MainScene.brs").read_text()
        for sub in ("sub hidePicker", "sub closePairs", "sub onSettingsAction"):
            body = scene[scene.index(sub):]
            body = body[:body.index("end sub")]
            self.assertIn("focusDashboard()", body, sub)


class EchoedOkTests(unittest.TestCase):
    # TD-619: whether a Roku passes a list's OK on to the scene is unknown (okEchoed() handles both). MainScene says
    # on the debug console when it swallows one, so the walk can count them on the TV.
    def test_mainscene_says_when_it_swallows_an_echoed_ok(self):
        scene = (APP / "components" / "MainScene.brs").read_text()
        body = scene[scene.index("function onKeyEvent"):]
        body = body[:body.index("end function")]
        swallow = body[body.index("if okEchoed("):]
        swallow = swallow[:swallow.index("end if")]
        self.assertIn('print "MainScene: swallowed an echoed OK"', swallow)
        self.assertIn("return true", swallow)


class ComponentTests(unittest.TestCase):
    def components(self) -> list[Path]:
        found = sorted((APP / "components").glob("*.xml"))
        self.assertTrue(found, "no components")
        return found

    def test_every_component_parses_and_loads_scripts_that_exist(self):
        names = set()
        for xml_path in self.components():
            root = ET.parse(xml_path).getroot()
            self.assertEqual(root.tag, "component", xml_path.name)
            self.assertEqual(root.get("name"), xml_path.stem, "a component's file is named after it")
            names.add(root.get("name"))
            scripts = [s.get("uri") for s in root.iter("script")]
            self.assertTrue(scripts, f"{xml_path.name} loads no script")
            for uri in scripts:
                self.assertTrue(pkg_path(uri).is_file(), f"{xml_path.name}: {uri}")
        self.assertIn("MainScene", names)

    def test_main_scene_extends_scene(self):
        root = ET.parse(APP / "components" / "MainScene.xml").getroot()
        self.assertEqual(root.get("extends"), "Scene")

    def test_every_brs_file_is_loaded_by_something(self):
        # A component loads it, or (for source/logic/) main.brs calls one of its functions: everything under source/
        # is in the main thread's scope without being listed.
        loaded = {pkg_path(s.get("uri")).resolve()
                  for xml_path in self.components() for s in ET.parse(xml_path).getroot().iter("script")}
        main = (APP / "source" / "main.brs").read_text()
        for brs in sorted(APP.glob("components/**/*.brs")) + sorted(APP.glob("source/logic/**/*.brs")):
            if brs.resolve() in loaded:
                continue
            names = re.findall(r"(?im)^\s*(?:function|sub)\s+(\w+)", brs.read_text())
            self.assertTrue(any(re.search(r"\b" + n + r"\(", main) for n in names),
                            f"{brs.relative_to(APP)} is never loaded")


@unittest.skipUnless(shutil.which("git") and git("rev-parse", "--git-dir").returncode == 0,
                     "needs a git checkout")
class GitHygieneTests(unittest.TestCase):
    SECRET_OR_BUILD = re.compile(r"(^|/)(\.roku_dev_password|[^/]*\.zip)$")

    def test_no_password_file_or_zip_is_tracked(self):
        tracked = git("ls-files", "--", APP_NAME).stdout.splitlines()
        self.assertEqual([p for p in tracked if self.SECRET_OR_BUILD.search(p)], [])

    def test_password_file_and_zips_are_ignored(self):
        for name in (".roku_dev_password", "adai-roku.zip", "out/adai-roku.zip"):
            path = f"{APP_NAME}/{name}"
            self.assertEqual(git("check-ignore", "--no-index", "-q", path).returncode, 0, path)

    def test_the_app_itself_is_not_ignored(self):
        for name in ("manifest", "source/main.brs", "components/MainScene.xml", "components/MainScene.brs",
                     "images/icon_focus_fhd.png", "deploy.sh", "roku_target.sh", "README.md"):
            path = f"{APP_NAME}/{name}"
            self.assertTrue((APP / name).exists(), path)
            self.assertNotEqual(git("check-ignore", "--no-index", "-q", path).returncode, 0, path)


if __name__ == "__main__":
    unittest.main()
