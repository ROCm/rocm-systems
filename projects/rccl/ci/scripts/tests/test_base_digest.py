#!/usr/bin/env python3
"""The base digest comes from the registry, without pulling the image."""

import http.client
import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_madengine as tm  # noqa: E402

DIGEST = "sha256:" + "a" * 64


class Response(io.BytesIO):
    def __init__(self, headers: dict | None = None, body: bytes = b""):
        super().__init__(body)
        self.headers = headers or {}


class TruncatedBody(io.BytesIO):
    """A token reply that stops short of its advertised Content-Length."""

    headers: dict = {}

    def read(self, *args, **kwargs):
        raise http.client.IncompleteRead(b'{"tok')


def rate_limited(retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError(
        "url", 429, "Too Many Requests", headers, None)


def unauthorized(scope: str) -> urllib.error.HTTPError:
    challenge = (f'Bearer realm="https://auth.docker.io/token",'
                 f'service="registry.docker.io",scope="{scope}"')
    return urllib.error.HTTPError(
        "url", 401, "Unauthorized", {"WWW-Authenticate": challenge}, None)


class RegistryDigestTest(unittest.TestCase):
    def test_docker_hub_token_flow(self):
        calls = []

        def urlopen(req, timeout):
            calls.append(req)
            if isinstance(req, str):
                return Response(body=json.dumps({"token": "t"}).encode())
            if "Authorization" not in req.headers:
                raise unauthorized("repository:rocm/primus:pull")
            return Response({"Docker-Content-Digest": DIGEST})

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            self.assertEqual(tm.registry_digest("rocm/primus:v26.4"),
                             f"rocm/primus@{DIGEST}")
        head = calls[0]
        self.assertEqual(head.get_method(), "HEAD")
        self.assertEqual(head.full_url,
                         "https://registry-1.docker.io/v2/rocm/primus/manifests/v26.4")
        self.assertIn("manifest.list.v2+json", head.headers["Accept"])
        self.assertIn("scope=repository%3Arocm%2Fprimus%3Apull", calls[1])
        self.assertEqual(calls[2].headers["Authorization"], "Bearer t")

    def test_reference_forms(self):
        urls = []

        def urlopen(req, timeout):
            urls.append(req.full_url)
            return Response({"Docker-Content-Digest": DIGEST})

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            self.assertEqual(tm.registry_digest("ubuntu"), f"ubuntu@{DIGEST}")
            tm.registry_digest("ghcr.io/rocm/x:1")
            tm.registry_digest("localhost:5000/x")
        self.assertEqual(urls, [
            "https://registry-1.docker.io/v2/library/ubuntu/manifests/latest",
            "https://ghcr.io/v2/rocm/x/manifests/1",
            "https://localhost:5000/v2/x/manifests/latest",
        ])
        self.assertEqual(tm.registry_digest(f"rocm/primus@{DIGEST}"),
                         f"rocm/primus@{DIGEST}")

    def test_failure_fails_instead_of_using_the_tag(self):
        def urlopen(req, timeout):
            raise urllib.error.HTTPError("url", 404, "Not Found", {}, None)

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen), \
                mock.patch.object(tm.subprocess, "run") as run:
            self.assertEqual(tm.registry_digest("rocm/primus:gone"), "")
            with self.assertRaisesRegex(RuntimeError, "no digest for rocm/primus:gone"):
                tm.resolve_base_digest("rocm/primus:gone")
        run.assert_not_called()


class RateLimitRetryTest(unittest.TestCase):
    """Docker Hub meters anonymous manifest requests per source IP, and the
    cluster shares one. The budget refills, so a 429 is worth waiting out."""

    def setUp(self):
        self.slept = []
        patches = [
            mock.patch.object(tm.time, "sleep", self.slept.append),
            # Pin the jitter so the assertions below are about the backoff.
            mock.patch.object(tm.random, "uniform", lambda a, b: 0.0),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_rate_limit_is_waited_out(self):
        replies = [rate_limited(), rate_limited(),
                   Response({"Docker-Content-Digest": DIGEST})]

        def urlopen(req, timeout):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            self.assertEqual(tm.registry_digest("rocm/primus:v26.4"),
                             f"rocm/primus@{DIGEST}")
        self.assertEqual(self.slept, [30.0, 60.0])

    def test_gives_up_after_a_bounded_number_of_attempts(self):
        attempts = []

        def urlopen(req, timeout):
            attempts.append(req)
            raise rate_limited()

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            self.assertEqual(tm.registry_digest("rocm/primus:v26.4"), "")
        self.assertEqual(len(attempts), tm.REGISTRY_RETRIES + 1)
        self.assertEqual(self.slept, [30.0, 60.0, 120.0, 240.0])
        # Bounded well under the job's own timeout, which is hours.
        self.assertLess(sum(self.slept), 15 * 60)

    def test_retry_after_outranks_the_backoff(self):
        replies = [rate_limited("600"),
                   Response({"Docker-Content-Digest": DIGEST})]

        def urlopen(req, timeout):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            tm.registry_digest("rocm/primus:v26.4")
        self.assertEqual(self.slept, [600.0])

    def test_an_http_date_retry_after_leaves_the_backoff(self):
        replies = [rate_limited("Wed, 21 Oct 2026 07:28:00 GMT"),
                   Response({"Docker-Content-Digest": DIGEST})]

        def urlopen(req, timeout):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            tm.registry_digest("rocm/primus:v26.4")
        self.assertEqual(self.slept, [30.0])

    def test_server_errors_and_transport_failures_are_retried(self):
        for failure in (urllib.error.HTTPError("url", 503, "x", {}, None),
                        urllib.error.URLError("connection reset")):
            with self.subTest(failure=failure):
                self.slept.clear()
                replies = [failure, Response({"Docker-Content-Digest": DIGEST})]

                def urlopen(req, timeout):
                    reply = replies.pop(0)
                    if isinstance(reply, Exception):
                        raise reply
                    return reply

                with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
                    self.assertEqual(tm.registry_digest("rocm/primus:v26.4"),
                                     f"rocm/primus@{DIGEST}")
                self.assertEqual(self.slept, [30.0])

    def test_permanent_failures_are_not_retried(self):
        for code in (404, 403):
            with self.subTest(code=code):
                attempts = []

                def urlopen(req, timeout):
                    attempts.append(req)
                    raise urllib.error.HTTPError("url", code, "x", {}, None)

                with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
                    self.assertEqual(tm.registry_digest("rocm/primus:gone"), "")
                self.assertEqual(len(attempts), 1)
                self.assertEqual(self.slept, [])

    def test_retry_after_longer_than_the_budget_is_refused(self):
        """Honouring it would eat the job's own time budget before the
        workload starts, so give up and let the job report instead."""
        attempts = []

        def urlopen(req, timeout):
            attempts.append(req)
            raise rate_limited("3600")

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            self.assertEqual(tm.registry_digest("rocm/primus:v26.4"), "")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(self.slept, [])

    def test_the_total_wait_is_capped_by_the_budget(self):
        def urlopen(req, timeout):
            raise rate_limited("600")

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            self.assertEqual(tm.registry_digest("rocm/primus:v26.4"), "")
        # 600 fits; a second 600 would not, so it stops rather than sleeping.
        self.assertEqual(self.slept, [600.0])
        self.assertLessEqual(sum(self.slept), tm.REGISTRY_WAIT_BUDGET_S)

    def test_a_truncated_token_reply_is_retried(self):
        """IncompleteRead is an HTTPException, not an OSError, so it has to be
        caught by name or it aborts setup instead of retrying."""
        replies = [unauthorized("repository:rocm/primus:pull"), TruncatedBody(),
                   unauthorized("repository:rocm/primus:pull"),
                   Response(body=json.dumps({"token": "t"}).encode()),
                   Response({"Docker-Content-Digest": DIGEST})]

        def urlopen(req, timeout):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            self.assertEqual(tm.registry_digest("rocm/primus:v26.4"),
                             f"rocm/primus@{DIGEST}")
        self.assertEqual(self.slept, [30.0])

    def test_jitter_spreads_concurrent_jobs(self):
        """Without it, every job rate-limited in the same burst comes back at
        the same instant and collides again."""
        draws = []

        def urlopen(req, timeout):
            raise rate_limited()

        with mock.patch.object(tm.random, "uniform",
                               lambda a, b: draws.append((a, b)) or b), \
                mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            tm.registry_digest("rocm/primus:v26.4")
        self.assertEqual(draws, [(0, 15.0), (0, 30.0), (0, 60.0), (0, 120.0)])
        self.assertEqual(self.slept, [45.0, 90.0, 180.0, 360.0])


if __name__ == "__main__":
    unittest.main()
