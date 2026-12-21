#!/usr/bin/env python3
"""Tests for tizen-metrics-app/get_samsung_dist_cert.py: the Samsung CA call (TD-604) and
where the distributor key is written (TD-605).

Runnable standalone: `python3 tests/scripts/test_get_samsung_dist_cert.py`.
Standard library plus the `openssl` command.

`call_samsung_ca()` posts a CSR with the Samsung account's OAuth access token. It must
verify the server's certificate and hostname before sending anything. Each test runs a
real HTTPS server on 127.0.0.1 with a throwaway certificate made by `openssl`, and
records what that server received, so a test can tell whether the token left the
client.

The TD-605 tests run the real key, CSR and PKCS#12 steps with `openssl` in a scratch
directory, and check after every `openssl` call that no unencrypted private key is on
disk there or in the temp directory. They also check that `.gitignore` covers every
file the script writes under `certs/`.
"""
from __future__ import annotations

import http.server
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tizen-metrics-app"))
import get_samsung_dist_cert as gsdc  # noqa: E402

TEST_DUID = "TESTDUID00001"
TEST_PASSWORD = "throwaway-test-password"

TOKEN = "test-access-token-not-real"
CERT_REPLY = "-----BEGIN CERTIFICATE-----\nTEST\n-----END CERTIFICATE-----\n"


def make_cert(directory: Path, name: str, san: str) -> tuple[Path, Path]:
    """A self-signed certificate (and its key) whose subjectAltName is `san`."""
    cert, key = directory / f"{name}.crt", directory / f"{name}.key"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
         "-subj", f"/CN={name}", "-addext", f"subjectAltName={san}",
         "-keyout", str(key), "-out", str(cert)],
        check=True, capture_output=True)
    return cert, key


class RecordingHandler(http.server.BaseHTTPRequestHandler):
    received: list[bytes] = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        RecordingHandler.received.append(self.rfile.read(length))
        body = CERT_REPLY.encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


class TlsServer:
    """An HTTPS server on 127.0.0.1 presenting `cert`."""

    def __init__(self, cert: Path, key: Path):
        RecordingHandler.received = []
        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), RecordingHandler)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(str(cert), str(key))
        self.httpd.socket = ctx.wrap_socket(self.httpd.socket, server_side=True)
        self.url = f"https://127.0.0.1:{self.httpd.server_address[1]}/apis/v1/distributors"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


@unittest.skipUnless(shutil.which("openssl"), "needs the openssl command")
class CallSamsungCaTlsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.csr = self.dir / "distributor.csr"
        self.csr.write_text("-----BEGIN CERTIFICATE REQUEST-----\nTEST\n-----END CERTIFICATE REQUEST-----\n")
        self.out = self.dir / "distributor.crt"
        self.good_cert, self.good_key = make_cert(self.dir, "local", "IP:127.0.0.1")

    def tearDown(self):
        self.tmp.cleanup()

    def call(self, url, context=None):
        kwargs = {} if context is None else {"context": context}
        return gsdc.call_samsung_ca(url, TOKEN, "user-1", self.csr, self.out, **kwargs)

    def test_context_verifies_certificate_and_hostname(self):
        ctx = gsdc.samsung_ca_context()
        self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(ctx.check_hostname)

    def test_untrusted_certificate_is_refused_before_the_token_is_sent(self):
        with TlsServer(self.good_cert, self.good_key) as server:
            with self.assertRaises(RuntimeError) as caught:
                self.call(server.url)
        self.assertIn("certificate", str(caught.exception).lower())
        self.assertEqual(RecordingHandler.received, [], "the token reached an unverified server")
        self.assertFalse(self.out.exists())

    def test_trusted_certificate_succeeds(self):
        ctx = gsdc.samsung_ca_context(cafile=str(self.good_cert))
        with TlsServer(self.good_cert, self.good_key) as server:
            self.assertTrue(self.call(server.url, ctx))
        self.assertEqual(self.out.read_text(), CERT_REPLY)
        self.assertEqual(len(RecordingHandler.received), 1)
        self.assertIn(TOKEN.encode(), RecordingHandler.received[0])

    def test_trusted_certificate_for_another_host_is_refused(self):
        cert, key = make_cert(self.dir, "other", "DNS:other.example")
        ctx = gsdc.samsung_ca_context(cafile=str(cert))
        with TlsServer(cert, key) as server:
            with self.assertRaises(RuntimeError):
                self.call(server.url, ctx)
        self.assertEqual(RecordingHandler.received, [])
        self.assertFalse(self.out.exists())


def unencrypted_keys(*directories: Path) -> list[str]:
    """Files under `directories` holding a private key that isn't encrypted."""
    found = []
    for d in directories:
        for f in d.rglob("*"):
            if not f.is_file():
                continue
            try:
                text = f.read_text(errors="ignore")
            except OSError:
                continue
            if "PRIVATE KEY-----" in text and "ENCRYPTED" not in text:
                found.append(str(f))
    return found


@unittest.skipUnless(shutil.which("openssl"), "needs the openssl command")
class DistributorKeyOnDiskTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.out = root / "samsung_dist"
        self.temp = root / "tmp"
        self.temp.mkdir()
        self.saved_tempdir = tempfile.tempdir
        tempfile.tempdir = str(self.temp)
        self.real_run = gsdc.run
        self.leaks = []

        def checked_run(cmd, check=True, capture=False):
            result = self.real_run(cmd, check=check, capture=capture)
            self.leaks += unencrypted_keys(self.temp, self.out)
            return result

        gsdc.run = checked_run

    def tearDown(self):
        gsdc.run = self.real_run
        tempfile.tempdir = self.saved_tempdir
        self.tmp.cleanup()

    def test_key_is_never_on_disk_unencrypted(self):
        pri, csr = gsdc.generate_key_and_csr(self.out, TEST_DUID, TEST_PASSWORD)
        self.assertEqual(self.leaks, [])
        self.assertIn("ENCRYPTED PRIVATE KEY", pri.read_text())
        self.assertEqual([p.name for p in self.out.glob("*.raw.key")], [])
        self.assertTrue(csr.exists())

    def test_key_directory_and_key_are_private(self):
        pri, _ = gsdc.generate_key_and_csr(self.out, TEST_DUID, TEST_PASSWORD)
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        self.assertEqual(pri.stat().st_mode & 0o077, 0)

    def test_failed_encryption_leaves_no_unencrypted_key(self):
        # An openssl failure part-way must not leave a plain key behind either.
        calls = []

        def failing_after_first(cmd, check=True, capture=False):
            calls.append(cmd)
            if len(calls) > 1:
                raise subprocess.CalledProcessError(1, cmd)
            return self.real_run(cmd, check=check, capture=capture)

        gsdc.run = failing_after_first
        with self.assertRaises(subprocess.CalledProcessError):
            gsdc.generate_key_and_csr(self.out, TEST_DUID, TEST_PASSWORD)
        self.assertEqual(unencrypted_keys(self.temp, self.out), [])

    def test_p12_is_built_without_an_unencrypted_copy(self):
        pri, _ = gsdc.generate_key_and_csr(self.out, TEST_DUID, TEST_PASSWORD)
        crt = self.out / "distributor.crt"
        os.environ["ADAI_KEYSTORE_PW"] = TEST_PASSWORD
        subprocess.run(["openssl", "req", "-x509", "-new", "-key", str(pri), "-passin", "env:ADAI_KEYSTORE_PW",
                        "-subj", "/CN=test", "-days", "1", "-out", str(crt)], check=True, capture_output=True)
        p12 = self.out / "samsung-distributor.p12"
        gsdc.build_p12(crt, pri, str(crt), str(p12), TEST_PASSWORD)
        self.assertEqual(self.leaks, [])
        self.assertTrue(p12.exists())
        self.assertEqual(p12.stat().st_mode & 0o077, 0)


@unittest.skipUnless(shutil.which("git"), "needs git")
class GitignoreCoversDistributorFilesTests(unittest.TestCase):
    def test_everything_the_script_writes_is_ignored(self):
        out = Path(gsdc.OUTPUT_DIR).relative_to("/home/rodney/Repos/adai")
        paths = [out / name for name in ("distributor.raw.key", "distributor.pri", "distributor.csr",
                                         "distributor.crt", "san.cnf", "samsung-distributor.p12",
                                         "samsung-distributor.p12.pwd")]
        paths += [Path("tizen-metrics-app/certs/elsewhere/distributor.pri"),
                  Path("tizen-metrics-app/certs/some.raw.key"),
                  Path("tizen-metrics-app/certs/nested/dir/x.p12")]
        result = subprocess.run(["git", "check-ignore", "--no-index", *map(str, paths)],
                                cwd=REPO_ROOT, capture_output=True, text=True)
        ignored = set(result.stdout.split())
        self.assertEqual(sorted(str(p) for p in paths if str(p) not in ignored), [])

    def test_public_files_stay_tracked(self):
        for path in ("tizen-metrics-app/certs/adai-author.crt", "tizen-metrics-app/certs/tv_duid.txt",
                     "tizen-metrics-app/certs/rekey_live_keystores.sh"):
            result = subprocess.run(["git", "check-ignore", "--no-index", "-q", path], cwd=REPO_ROOT)
            self.assertNotEqual(result.returncode, 0, path)


if __name__ == "__main__":
    unittest.main()
