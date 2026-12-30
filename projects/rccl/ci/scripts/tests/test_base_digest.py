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


def scripted_urlopen(replies: list):
    """urlopen giving *replies* in turn, raising the ones that are exceptions."""
    def urlopen(req, timeout):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
    return urlopen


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
    """Docker Hub rate-limits anonymous pulls per source address, and the
    cluster shares one. Part of the window can free up, so a 429 is worth
    waiting out for a while."""

    def setUp(self):
        self.slept = []
        self.now = 0.0

        def sleep(seconds):
            self.slept.append(seconds)
            self.now += seconds

        patches = [
            mock.patch.object(tm.time, "sleep", sleep),
            # The budget is on the clock, so the sleeps have to move it.
            mock.patch.object(tm.time, "monotonic", lambda: self.now),
            # Pin the jitter so the assertions below are about the backoff.
            mock.patch.object(tm.random, "uniform", lambda a, b: 0.0),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_rate_limit_is_waited_out(self):
        replies = [rate_limited(), rate_limited(),
                   Response({"Docker-Content-Digest": DIGEST})]
        with mock.patch.object(tm.urllib.request, "urlopen",
                               scripted_urlopen(replies)):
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

    def test_retries_0_makes_one_attempt(self):
        """What the repro bundle asks for: the digest is only a record
        there, and must not hold up the run."""
        attempts = []

        def urlopen(req, timeout):
            attempts.append(req)
            raise rate_limited()

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            self.assertEqual(
                tm.registry_digest("rocm/primus:v26.4", retries=0), "")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(self.slept, [])

    def test_retry_after_outranks_the_backoff(self):
        replies = [rate_limited("600"),
                   Response({"Docker-Content-Digest": DIGEST})]
        with mock.patch.object(tm.urllib.request, "urlopen",
                               scripted_urlopen(replies)):
            tm.registry_digest("rocm/primus:v26.4")
        self.assertEqual(self.slept, [600.0])

    def test_an_http_date_retry_after_leaves_the_backoff(self):
        replies = [rate_limited("Wed, 21 Oct 2026 07:28:00 GMT"),
                   Response({"Docker-Content-Digest": DIGEST})]
        with mock.patch.object(tm.urllib.request, "urlopen",
                               scripted_urlopen(replies)):
            tm.registry_digest("rocm/primus:v26.4")
        self.assertEqual(self.slept, [30.0])

    def test_server_errors_and_transport_failures_are_retried(self):
        for failure in (urllib.error.HTTPError("url", 503, "x", {}, None),
                        urllib.error.URLError("connection reset")):
            with self.subTest(failure=failure):
                self.slept.clear()
                replies = [failure, Response({"Docker-Content-Digest": DIGEST})]
                with mock.patch.object(tm.urllib.request, "urlopen",
                                       scripted_urlopen(replies)):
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

    def test_a_malformed_challenge_is_not_retried(self):
        """A KeyError still means a malformed reply; only a token reply cut
        short is let through as retryable."""
        no_realm = urllib.error.HTTPError(
            "url", 401, "Unauthorized",
            {"WWW-Authenticate": 'Bearer service="registry.docker.io"'}, None)
        with mock.patch.object(tm.urllib.request, "urlopen",
                               scripted_urlopen([no_realm])):
            self.assertEqual(tm.registry_digest("rocm/primus:v26.4"), "")
        self.assertEqual(self.slept, [])

    def test_retry_after_longer_than_the_budget_is_refused(self):
        """Honouring it would eat the job's own time budget before the
        workload starts, so give up and let the job report instead."""
        attempts = []

        def urlopen(req, timeout):
            attempts.append(req)
            raise rate_limited("3600")

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            with self.assertLogs(tm.log, "WARNING") as logs:
                self.assertEqual(tm.registry_digest("rocm/primus:v26.4"), "")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(self.slept, [])
        # One message for one failure, saying why it stopped.
        self.assertEqual(len(logs.output), 1)
        self.assertIn("Could not get the registry digest", logs.output[0])
        self.assertIn("overrun the 900 s budget", logs.output[0])

    def test_the_total_wait_is_capped_by_the_budget(self):
        def urlopen(req, timeout):
            raise rate_limited("600")

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            self.assertEqual(tm.registry_digest("rocm/primus:v26.4"), "")
        # 600 fits; a second 600 would not, so it stops rather than sleeping.
        self.assertEqual(self.slept, [600.0])
        self.assertLessEqual(sum(self.slept), tm.REGISTRY_WAIT_BUDGET_S)

    def test_the_budget_counts_time_spent_in_requests(self):
        """An attempt can be three requests at timeout=60. Counting only the
        sleeps would let those run on past the budget."""
        attempts = []

        def urlopen(req, timeout):
            attempts.append(req)
            self.now += 3 * timeout
            raise urllib.error.URLError("timed out")

        with mock.patch.object(tm.urllib.request, "urlopen", urlopen):
            self.assertEqual(tm.registry_digest("rocm/primus:v26.4"), "")
        # 180 s in requests each time: the 240 s backoff would start at
        # 930 s, so it is not slept and no fifth attempt is made.
        self.assertEqual(self.slept, [30.0, 60.0, 120.0])
        self.assertEqual(len(attempts), 4)

    def test_whether_to_retry_does_not_depend_on_the_jitter(self):
        """Retry-After: 700 fits the budget whatever the draw; the jitter is
        clamped to what is left of it rather than tipping it over."""
        for draw, slept in (("low", 700.0), ("high", 900.0)):
            with self.subTest(draw=draw):
                self.slept.clear()
                self.now = 0.0
                replies = [rate_limited("700"),
                           Response({"Docker-Content-Digest": DIGEST})]
                uniform = (lambda a, b: a) if draw == "low" else (lambda a, b: b)
                with mock.patch.object(tm.random, "uniform", uniform), \
                        mock.patch.object(tm.urllib.request, "urlopen",
                                          scripted_urlopen(replies)):
                    self.assertEqual(tm.registry_digest("rocm/primus:v26.4"),
                                     f"rocm/primus@{DIGEST}")
                self.assertEqual(self.slept, [slept])

    def test_a_truncated_token_reply_is_retried(self):
        """IncompleteRead is an HTTPException, not an OSError, so it has to be
        caught by name or it aborts setup instead of retrying."""
        replies = [unauthorized("repository:rocm/primus:pull"), TruncatedBody(),
                   unauthorized("repository:rocm/primus:pull"),
                   Response(body=json.dumps({"token": "t"}).encode()),
                   Response({"Docker-Content-Digest": DIGEST})]
        with mock.patch.object(tm.urllib.request, "urlopen",
                               scripted_urlopen(replies)):
            self.assertEqual(tm.registry_digest("rocm/primus:v26.4"),
                             f"rocm/primus@{DIGEST}")
        self.assertEqual(self.slept, [30.0])

    def test_a_token_reply_cut_short_by_the_connection_is_retried(self):
        """With no length and no chunking, a cut-short body just ends, and
        json.load raises a JSONDecodeError, a ValueError."""
        replies = [unauthorized("repository:rocm/primus:pull"),
                   Response(body=b'{"tok'),
                   unauthorized("repository:rocm/primus:pull"),
                   Response(body=json.dumps({"token": "t"}).encode()),
                   Response({"Docker-Content-Digest": DIGEST})]
        with mock.patch.object(tm.urllib.request, "urlopen",
                               scripted_urlopen(replies)):
            self.assertEqual(tm.registry_digest("rocm/primus:v26.4"),
                             f"rocm/primus@{DIGEST}")
        self.assertEqual(self.slept, [30.0])

    def test_a_refusal_logs_the_rate_limit_state(self):
        """So a failing night shows whether waiting freed anything. The
        source address stays out: these logs are public."""
        refused = urllib.error.HTTPError(
            "url", 429, "Too Many Requests",
            {"ratelimit-limit": "100;w=3600", "ratelimit-remaining": "0;w=3600",
             "docker-ratelimit-source": "203.0.113.7"}, None)
        replies = [refused, Response({"Docker-Content-Digest": DIGEST})]
        with mock.patch.object(tm.urllib.request, "urlopen",
                               scripted_urlopen(replies)), \
                self.assertLogs(tm.log, "WARNING") as logs:
            tm.registry_digest("rocm/primus:v26.4")
        self.assertIn("(ratelimit-limit 100;w=3600, ratelimit-remaining 0;w=3600)",
                      logs.output[0])
        self.assertNotIn("203.0.113.7", logs.output[0])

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
