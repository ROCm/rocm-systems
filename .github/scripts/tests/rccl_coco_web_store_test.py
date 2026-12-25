# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for rccl_coco_web_store.py."""

import http.server
import inspect
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import rccl_coco_permanent
import rccl_coco_web_store as web_store

# A real, self-signed certificate: the check loads the file as a CA bundle.
PEM = """-----BEGIN CERTIFICATE-----
MIIBezCCASGgAwIBAgIUXNTC//LGMUvzcCzilVCozE3RgjowCgYIKoZIzj0EAwIw
EjEQMA4GA1UEAwwHdGVzdC1jYTAgFw0yNjEyMTUyMTMzNDhaGA8yMTI2MTEyMTIx
MzM0OFowEjEQMA4GA1UEAwwHdGVzdC1jYTBZMBMGByqGSM49AgEGCCqGSM49AwEH
A0IABHlOEO77GvLUE0CB9K55ZX9oT/zC8MaTi9Ir27kW18XaL6GTgdprIQNQCkkT
jnFwhf/7JzkIx6qp6I9PcaOSV+2jUzBRMB0GA1UdDgQWBBQz3TxjwEqRqojaisN4
g6Vf7MIkajAfBgNVHSMEGDAWgBQz3TxjwEqRqojaisN4g6Vf7MIkajAPBgNVHRMB
Af8EBTADAQH/MAoGCCqGSM49BAMCA0gAMEUCIB/0+ysBeWqWFt+IMSCRgxCPwRXW
mqZKYXTIU7y6wE+wAiEA/OMIZY1jZlo2uFopEajFJDL+nwoQG0z881I7eKWuzMY=
-----END CERTIFICATE-----"""


class _Handler(http.server.BaseHTTPRequestHandler):
    status = 200
    body = None
    location = None
    seen = []

    def do_GET(self):
        type(self).seen.append((self.path, self.headers.get("Authorization")))
        body = type(self).body
        if body is None:
            body = json.dumps(
                {
                    "token_prefix": "coco_abc",
                    "owner_email": "a@b.c",
                    "run_as_user": "z1_coco",
                    "label": "",
                }
            )
        body = body.encode()
        self.send_response(type(self).status)
        if type(self).location:
            self.send_header("Location", type(self).location)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


RUNNER = "test-linux-slurm-scale-runner"


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.work = Path(self._tmp.name)
        self.root = self.work / "install"
        self.root.mkdir()
        self.env_file = self.root / "env"
        self.ca_file = self.root / "coco-ca.pem"
        self.ca_file.write_text(PEM + "\n")
        self.checkout = self.work / "tRCCL"
        self.checkout.mkdir()
        self.dotenv = self.checkout / ".env"
        self.github_env = self.work / "github_env"
        self.summary = self.work / "summary"
        self._write_env()
        _Handler.status = 200
        _Handler.body = None
        _Handler.location = None
        _Handler.seen = []

    def _write_env(self, **over):
        """Write the cluster env file; a value of None leaves its key out."""
        values = {
            "COCO_WEB_URL": "https://127.0.0.1:1",
            "COCO_WEB_TOKEN": "secret-token",
            "COCO_WEB_CA_FILE": os.fspath(self.ca_file),
        }
        values.update(over)
        text = "".join(f"{k}={v}\n" for k, v in values.items() if v is not None)
        self.env_file.write_text(text, newline="")

    def _run(self, runs_on=RUNNER):
        env = {
            "RUNS_ON": runs_on,
            "COCO_CHECKOUT": os.fspath(self.checkout),
            "GITHUB_ENV": os.fspath(self.github_env),
            "GITHUB_STEP_SUMMARY": os.fspath(self.summary),
        }
        return web_store.prepare(env, roots={RUNNER: os.fspath(self.root)})

    def _exported(self):
        return self.github_env.read_text() if self.github_env.exists() else ""

    def _summary(self):
        return self.summary.read_text() if self.summary.exists() else ""

    def _assert_unchanged(self, warnings):
        self.assertEqual(len(warnings), 1)
        self.assertTrue(warnings[0].startswith("::warning::"))
        self.assertNotIn("secret-token", warnings[0])
        self.assertFalse(os.path.lexists(self.dotenv))
        self.assertEqual(self._exported(), "")


class ReadEnvFileTest(unittest.TestCase):
    def test_keys_quotes_export_and_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "env"
            path.write_text(
                "# COCO_WEB_URL=https://commented.example\n"
                "\n"
                "COCO_WEB_URL=https://coco.example\n"
                "export COCO_WEB_TOKEN = 'tok'\n"
                'COCO_WEB_CA_FILE="/a/b.pem"\r\n'
                "not a pair\n"
            )
            self.assertEqual(
                web_store.read_env_file(path),
                {
                    "COCO_WEB_URL": "https://coco.example",
                    "COCO_WEB_TOKEN": "tok",
                    "COCO_WEB_CA_FILE": "/a/b.pem",
                },
            )


class WebStoreTest(_Base):
    """The cases that need no server."""

    def test_a_runner_with_no_install_root_changes_nothing(self):
        warnings = self._run(runs_on="tw-linux-slurm-scale-runner")
        self._assert_unchanged(warnings)
        self.assertIn("tw-linux-slurm-scale-runner", warnings[0])
        self.assertEqual(_Handler.seen, [])

    def test_the_roots_are_those_of_the_permanent_install(self):
        roots = inspect.signature(web_store.prepare).parameters["roots"].default
        self.assertIs(roots, rccl_coco_permanent.INSTALL_ROOTS)

    def test_a_missing_env_file_warns_and_changes_nothing(self):
        self.env_file.unlink()
        warnings = self._run()
        self._assert_unchanged(warnings)
        self.assertIn(os.fspath(self.env_file), warnings[0])
        self.assertIn("FileNotFoundError", warnings[0])

    @unittest.skipIf(os.geteuid() == 0, "root reads a mode 000 file")
    def test_an_unreadable_env_file_warns_and_changes_nothing(self):
        self.env_file.chmod(0)
        self.addCleanup(self.env_file.chmod, 0o600)
        warnings = self._run()
        self._assert_unchanged(warnings)
        self.assertIn("PermissionError", warnings[0])

    def test_a_missing_or_empty_key_warns_by_name(self):
        for key in ("COCO_WEB_URL", "COCO_WEB_TOKEN", "COCO_WEB_CA_FILE"):
            for value in (None, ""):
                with self.subTest(key=key, value=value):
                    self._write_env(**{key: value})
                    warnings = self._run()
                    self._assert_unchanged(warnings)
                    self.assertIn(key, warnings[0])
        self.assertEqual(_Handler.seen, [])

    def test_a_line_break_in_a_value_is_refused(self):
        # Only "\r" can stay in a value; each has text after it.
        for key, value in (
            ("COCO_WEB_TOKEN", "a\r COCO_X=1"),
            ("COCO_WEB_URL", "https://127.0.0.1:1\r COCO_X=1"),
        ):
            with self.subTest(key=key):
                self._write_env(**{key: value})
                warnings = self._run()
                self._assert_unchanged(warnings)
                self.assertIn("line break", warnings[0])
        self.assertEqual(_Handler.seen, [])

    def test_a_url_that_is_not_https_warns_and_changes_nothing(self):
        urls = ("coco.example.com", "ftp://coco.example.com", "/x", "http://x.example")
        for url in urls:
            with self.subTest(url=url):
                self._write_env(COCO_WEB_URL=url)
                warnings = self._run()
                self._assert_unchanged(warnings)
                self.assertIn("COCO_WEB_URL", warnings[0])
                self.assertIn("https", warnings[0])
        self.assertEqual(_Handler.seen, [])

    def test_a_malformed_url_fails_the_check_without_raising(self):
        for url in ("https://127.0.0.1:abc", "https://exa mple.com"):
            with self.subTest(url=url):
                self._write_env(COCO_WEB_URL=url)
                self._assert_unchanged(self._run())

    def test_an_unreachable_server_changes_nothing_and_warns(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.close()
        self._write_env(COCO_WEB_URL=f"https://127.0.0.1:{port}")
        warnings = self._run()
        self._assert_unchanged(warnings)
        self.assertIn("ConnectionRefusedError", warnings[0])
        self.assertIn("ConnectionRefusedError", self._summary())

    def test_an_existing_dotenv_is_not_replaced(self):
        # The permanent install has one; a link or a file must stay as it is.
        other = self.work / "other.env"
        other.write_text("COCO_DATABASE_URL=x\n")
        for make in (
            lambda: self.dotenv.write_text("KEEP=1\n"),
            lambda: self.dotenv.symlink_to(other),
            lambda: self.dotenv.symlink_to(self.work / "missing"),
        ):
            with self.subTest(make=make):
                make()
                before = os.readlink(self.dotenv) if self.dotenv.is_symlink() else None
                warnings = self._run()
                self.assertEqual(len(warnings), 1)
                self.assertIn("not replaced", warnings[0])
                self.assertEqual(self._exported(), "")
                if before is None:
                    self.assertEqual(self.dotenv.read_text(), "KEEP=1\n")
                else:
                    self.assertEqual(os.readlink(self.dotenv), before)
                self.dotenv.unlink()
        self.assertEqual(_Handler.seen, [])


def _openssl(*args, cwd):
    subprocess.run(["openssl", *args], cwd=cwd, check=True, capture_output=True)


@unittest.skipUnless(shutil.which("openssl"), "needs the openssl command")
class HttpsTest(_Base):
    """The check against a real TLS server and a generated CA."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.certs = Path(cls._tmp.name)
        d = cls.certs
        for name in ("good", "evil"):
            _openssl(
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "2",
                "-keyout",
                f"{name}-ca.key",
                "-out",
                f"{name}-ca.pem",
                "-subj",
                f"/CN={name}-ca",
                "-addext",
                "basicConstraints=critical,CA:TRUE",
                "-addext",
                "keyUsage=critical,keyCertSign,cRLSign",
                cwd=d,
            )
        (d / "san.cnf").write_text(
            "subjectAltName=DNS:localhost,IP:127.0.0.1\n"
            "basicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth\n"
        )
        (d / "other.cnf").write_text(
            "subjectAltName=DNS:elsewhere.invalid\n"
            "basicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth\n"
        )
        _openssl(
            "req",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            "srv.key",
            "-out",
            "srv.csr",
            "-subj",
            "/CN=localhost",
            cwd=d,
        )
        for cert, ext in (("srv", "san"), ("srv-other", "other")):
            _openssl(
                "x509",
                "-req",
                "-in",
                "srv.csr",
                "-CA",
                "good-ca.pem",
                "-CAkey",
                "good-ca.key",
                "-CAcreateserial",
                "-days",
                "2",
                "-extfile",
                f"{ext}.cnf",
                "-out",
                f"{cert}.pem",
                cwd=d,
            )

    def _serve(self):
        server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(self.certs / self.cert, self.certs / "srv.key")
        server.socket = context.wrap_socket(server.socket, server_side=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"https://127.0.0.1:{server.server_port}"

    def _check(self, cert="srv.pem", ca="good-ca.pem", url=lambda u: u, **over):
        """Serve ``cert``, trust ``ca``, and run with ``url`` of the server URL."""
        self.cert = cert
        self._serve()
        self.ca_file.write_text((self.certs / ca).read_text())
        over.setdefault("COCO_WEB_URL", url(self.url))
        self._write_env(**over)
        return self._run()

    def test_a_passed_check_links_the_env_file_and_exports_no_value(self):
        self.assertEqual(self._check(), [])
        self.assertTrue(self.dotenv.is_symlink())
        self.assertEqual(os.readlink(self.dotenv), os.fspath(self.env_file))
        self.assertEqual(self._exported(), "WEB_STORE_USED=true\n")
        self.assertNotIn("secret-token", self._summary())

    def test_token_check_sends_bearer_and_names_user_and_prefix(self):
        self._check()
        self.assertEqual(
            _Handler.seen, [("/api/data/auth/token", "Bearer secret-token")]
        )
        text = self._summary()
        self.assertIn("z1_coco", text)
        self.assertIn("coco_abc", text)
        self.assertNotIn("secret-token", text)

    def test_trailing_slash_on_the_url_is_dropped(self):
        self.assertEqual(self._check(url=lambda u: u + "/"), [])
        self.assertEqual(_Handler.seen[0][0], "/api/data/auth/token")

    def test_any_failed_check_changes_nothing_and_warns_with_the_reason(self):
        for status in (401, 403, 502, 503, 504):
            with self.subTest(status=status):
                _Handler.status = status
                warnings = self._check()
                self._assert_unchanged(warnings)
                self.assertIn(f"HTTP {status}", warnings[0])
                self.assertIn("database URL", warnings[0])

    def test_a_redirect_is_a_failed_check_and_is_not_followed(self):
        # A followed redirect would send the token to the http:// target.
        plain = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=plain.serve_forever, daemon=True).start()
        self.addCleanup(plain.server_close)
        self.addCleanup(plain.shutdown)
        _Handler.status = 302
        _Handler.location = f"http://127.0.0.1:{plain.server_port}/leak"
        warnings = self._check()
        self._assert_unchanged(warnings)
        self.assertIn("HTTP 302", warnings[0])
        self.assertEqual(
            _Handler.seen, [("/api/data/auth/token", "Bearer secret-token")]
        )

    def test_a_200_with_a_bad_body_changes_nothing_and_warns_once(self):
        for body in ("<html>login</html>", '{"a":1}', "[]"):
            with self.subTest(body=body):
                _Handler.body = body
                warnings = self._check()
                self._assert_unchanged(warnings)
                self.assertIn("database URL", warnings[0])

    def test_another_ca_is_a_certificate_failure_and_changes_nothing(self):
        self._assert_unchanged(self._check(ca="evil-ca.pem"))
        self.assertIn("SSLCertVerificationError", self._summary())
        self.assertEqual(_Handler.seen, [])

    def test_a_certificate_for_another_name_changes_nothing(self):
        self._assert_unchanged(self._check(cert="srv-other.pem"))
        self.assertIn("SSLCertVerificationError", self._summary())

    def test_a_missing_ca_file_changes_nothing(self):
        warnings = self._check(COCO_WEB_CA_FILE=os.fspath(self.root / "missing.pem"))
        self._assert_unchanged(warnings)
        self.assertIn("FileNotFoundError", warnings[0])
        self.assertEqual(_Handler.seen, [])

    def test_plain_http_to_a_tls_server_is_refused_without_a_request(self):
        warnings = self._check(url=lambda u: u.replace("https://", "http://"))
        self._assert_unchanged(warnings)
        self.assertEqual(_Handler.seen, [])

    def test_a_failed_link_is_a_warning_and_exports_nothing(self):
        self.checkout.rmdir()
        warnings = self._check()
        self.assertEqual(len(warnings), 1)
        self.assertIn("cannot link", warnings[0])
        self.assertIn("database URL", self._summary())
        self.assertEqual(self._exported(), "")


if __name__ == "__main__":
    unittest.main()
