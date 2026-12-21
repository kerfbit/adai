#!/usr/bin/env python3
"""Tests that tizen-metrics-app/ carries no signing output (TD-606).

Runnable standalone: `python3 tests/scripts/test_tizen_app_folder.py`.
Standard library plus the `git` command.

Running `tizen package` on the folder itself, rather than on deploy.sh's staged copy,
leaves author-signature.xml, signature*.xml and .manifest.tmp in it. They list and
digest every file there, private keys and password files included, so they must be
neither tracked nor addable by accident.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
APP = "tizen-metrics-app"
SIGNING_OUTPUT = re.compile(r"(^|/)(author-signature\.xml|signature\d*\.xml|\.manifest\.tmp)$")


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)


@unittest.skipUnless(shutil.which("git") and git("rev-parse", "--git-dir").returncode == 0,
                     "needs a git checkout")
class TizenAppFolderTests(unittest.TestCase):
    def test_no_signing_output_is_tracked(self):
        tracked = git("ls-files", "--", APP).stdout.splitlines()
        self.assertIn(f"{APP}/config.xml", tracked)
        self.assertEqual([p for p in tracked if SIGNING_OUTPUT.search(p)], [])

    def test_signing_output_is_ignored(self):
        for name in ("author-signature.xml", "signature1.xml", "signature2.xml", ".manifest.tmp"):
            path = f"{APP}/{name}"
            self.assertEqual(git("check-ignore", "--no-index", "-q", path).returncode, 0, path)

    def test_the_app_itself_is_not_ignored(self):
        for name in ("config.xml", "index.html", "icon.png", "js/app.js", "css/style.css", "deploy.sh"):
            path = f"{APP}/{name}"
            self.assertNotEqual(git("check-ignore", "--no-index", "-q", path).returncode, 0, path)


if __name__ == "__main__":
    unittest.main()
