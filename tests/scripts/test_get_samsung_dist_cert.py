#!/usr/bin/env python3
"""Tests for tizen-metrics-app/get_samsung_dist_cert.py's Samsung CA call (TD-604).

Runnable standalone: `python3 tests/scripts/test_get_samsung_dist_cert.py`.
Standard library plus the `openssl` command.

`call_samsung_ca()` posts a CSR with the Samsung account's OAuth access token. It must
verify the server's certificate and hostname before sending anything. Each test runs a
real HTTPS server on 127.0.0.1 with a throwaway certificate made by `openssl`, and
records what that server received, so a test can tell whether the token left the
client.
"""
from __future__ import annotations

import http.server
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


if __name__ == "__main__":
    unittest.main()
