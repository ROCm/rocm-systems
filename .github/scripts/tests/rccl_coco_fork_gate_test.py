# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for rccl_coco_fork_gate.py and the workflow that uses it."""

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import rccl_coco_fork_gate as gate

WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows"
FORK_WORKFLOW = (WORKFLOWS / "rccl-coco-pr-fork.yml").read_text(encoding="utf-8")
# Comments may name any of these words.
FORK_CODE = "\n".join(
    line for line in FORK_WORKFLOW.splitlines() if not line.lstrip().startswith("#")
)
SHA = "a" * 40
HOSTILE = [
    "",
    "1; rm -rf /",
    "$(id)",
    "`id`",
    "12\n13",
    "-1",
    "0",
    "1" * 11,
    "abc'; curl evil #",
    " 12",
]


def http_error(code):
    return urllib.error.HTTPError("https://x", code, "err", {}, None)


class ParseTest(unittest.TestCase):
    def test_a_number_and_a_sha_pass(self):
        self.assertEqual(gate.parse_pr_number("17224"), "17224")
        self.assertEqual(gate.parse_head_sha(SHA.upper()), SHA)

    def test_hostile_strings_are_refused(self):
        for text in HOSTILE:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    gate.parse_pr_number(text)
        for text in HOSTILE + ["a" * 39, "g" * 40, SHA + "\n", SHA + " x"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    gate.parse_head_sha(text)
        for text in ["", "a b", "a/b/c", "a/b;id", "$(id)/x", "a/b\n"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    gate.parse_repo(text)
        for text in ["", "a b", "-a", "a;id", "$(id)", "a\nb", "a" * 40]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    gate.parse_login(text)

    def test_real_logins_pass(self):
        for text in ["alex-mckinley", "a", "dependabot[bot]", "A1-b2", "jane_acme"]:
            self.assertEqual(gate.parse_login(text), text)


class DecisionTest(unittest.TestCase):
    def test_outcome(self):
        ok = "success"
        self.assertEqual(gate.run_outcome(ok, ok, ok), "passed")
        self.assertEqual(gate.run_outcome(ok, ok, "failure"), "failed")
        self.assertEqual(gate.run_outcome(ok, ok, "skipped"), "failed")
        self.assertEqual(gate.run_outcome(ok, ok, "cancelled"), "cancelled")
        self.assertEqual(gate.run_outcome(ok, "cancelled", "skipped"), "cancelled")
        self.assertEqual(gate.run_outcome("failure", "skipped", "skipped"), "not_started")
        self.assertEqual(gate.run_outcome(ok, "failure", "skipped"), "not_started")
        self.assertEqual(gate.run_outcome("", "", ""), "not_started")

    def test_the_gate_reads_the_outcome_back_from_the_check(self):
        for outcome, (conclusion, title) in gate.OUTCOMES.items():
            with self.subTest(outcome):
                check = good_check(conclusion=conclusion, output={"title": title})
                self.assertEqual(gate.check_outcome(check), outcome)
        self.assertEqual(gate.check_outcome(good_check(conclusion="timed_out")), "failed")
        self.assertEqual(gate.check_outcome(good_check(conclusion="failure", output="x")), "failed")

    def test_the_payload_names_the_required_check_on_the_sha(self):
        payload = gate.check_run_payload(
            sha=SHA, outcome="passed", details_url="https://u", approver="lead", failures=[]
        )
        self.assertEqual(payload["name"], "RCCL coco (approved)")
        self.assertNotEqual(payload["name"], "RCCL PR gate")
        self.assertEqual(payload["head_sha"], SHA)
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["conclusion"], "success")
        self.assertEqual(payload["output"]["title"], "coco passed")
        self.assertEqual(payload["details_url"], "https://u")

    def test_a_run_that_did_not_start_fails_the_check_with_its_own_title(self):
        payload = gate.check_run_payload(
            sha=SHA, outcome="not_started", details_url="https://u", approver="lead",
            failures=["- **Setup** failed."],
        )
        self.assertEqual(payload["conclusion"], "failure")
        self.assertEqual(payload["output"]["title"], "coco did not start")
        self.assertIn("- **Setup** failed.", payload["output"]["summary"])
        self.assertNotIn("Open the linked run", payload["output"]["summary"])


def good_check(**changes):
    check = {
        "name": "RCCL coco (approved)",
        "head_sha": SHA,
        "status": "completed",
        "conclusion": "success",
        "app": {"slug": "github-actions"},
    }
    check.update(changes)
    return check


class ApprovalStateTest(unittest.TestCase):
    def state(self, checks, sha=SHA):
        return gate.approval_state(checks, sha)[0]

    def test_the_fork_workflow_check_counts(self):
        self.assertEqual(self.state([good_check()]), "approved")

    def test_the_newest_check_decides(self):
        old_green = good_check(id=1)
        new_red = good_check(id=2, conclusion="failure")
        new_running = good_check(id=3, status="in_progress", conclusion=None)
        self.assertEqual(self.state([old_green, new_red]), "failed")
        self.assertEqual(self.state([new_red, old_green]), "failed")
        self.assertEqual(self.state([old_green, new_running]), "running")
        self.assertEqual(self.state([new_running, good_check(id=4)]), "approved")

    def test_a_check_that_is_not_done_is_running(self):
        for status in ["in_progress", "queued"]:
            with self.subTest(status):
                self.assertEqual(
                    self.state([good_check(status=status, conclusion=None)]), "running"
                )

    def test_a_done_check_that_is_not_green_is_failed(self):
        for conclusion in ["failure", "cancelled", "neutral", "skipped", "timed_out"]:
            with self.subTest(conclusion):
                self.assertEqual(self.state([good_check(conclusion=conclusion)]), "failed")

    def test_hostile_or_wrong_checks_are_missing(self):
        cases = {
            "another app": good_check(app={"slug": "evil-app"}),
            "no app": good_check(app=None),
            "app is a string": good_check(app="github-actions"),
            "no app key": {k: v for k, v in good_check().items() if k != "app"},
            "wrong name": good_check(name="RCCL PR gate"),
            "name with a space": good_check(name="RCCL coco (approved) "),
            "name in other case": good_check(name="rccl coco (approved)"),
            "stale sha": good_check(head_sha="b" * 40),
            "not a dict": "success",
        }
        for label, check in cases.items():
            with self.subTest(label):
                self.assertEqual(self.state([check]), "missing")

    def test_a_foreign_check_cannot_hide_or_replace_the_real_one(self):
        fake = good_check(id=99, app={"slug": "evil-app"}, conclusion="failure")
        self.assertEqual(self.state([fake, good_check(id=1)]), "approved")

    def test_a_malformed_answer_is_missing(self):
        for answer in [None, {}, "x", 5, [None], [[]]]:
            with self.subTest(answer=answer):
                self.assertEqual(self.state(answer), "missing")

    def test_a_check_for_a_newer_sha_does_not_approve_this_one(self):
        self.assertEqual(self.state([good_check(head_sha="c" * 40)]), "missing")


def run_entry(**changes):
    entry = {"id": 5, "run_number": 3, "head_sha": SHA, "event": "pull_request",
             "status": "completed", "conclusion": "failure"}
    entry.update(changes)
    return entry


class RerunTest(unittest.TestCase):
    def rerun(self, runs, post_error=None, head=SHA, live=(), read_error=None):
        """Run rerun_gate against a fake GitHub.

        *runs* are the gate runs of the sha, *head* is the head of the pull
        request, *live* the live runs of the workflow; *read_error* is raised
        by the reads that only a cancelled run makes.
        """
        calls = []

        def request(method, url, body):
            calls.append((method, url))
            if method == "POST" and post_error:
                raise post_error
            if read_error and (url.endswith("/pulls/7") or "?status=" in url):
                raise read_error
            if url.endswith("/pulls/7"):
                return {"head": {"sha": head}}
            if "?status=" in url:
                return {"workflow_runs": list(live)}
            return {"workflow_runs": runs}

        return gate.rerun_gate("o/r", "7", SHA, request, sleep=lambda _: None), calls

    def test_a_run_that_ends_during_the_wait_is_re_run(self):
        answers = iter([
            [run_entry(status="in_progress", conclusion=None)],
            [run_entry(status="in_progress", conclusion=None)],
            [run_entry()],
        ])
        calls = []

        def request(method, url, body):
            calls.append(method)
            return None if method == "POST" else {"workflow_runs": next(answers)}

        _, message, _ = gate.rerun_gate("o/r", "7", SHA, request, sleep=lambda _: None)
        self.assertIn("Re-ran", message)
        self.assertEqual(calls, ["GET", "GET", "GET", "POST"])

    def test_the_newest_run_is_chosen(self):
        run = gate.newest_run([run_entry(id=1, run_number=1), run_entry(id=9, run_number=4)], SHA)
        self.assertEqual(run["id"], 9)

    def test_other_events_and_shas_are_ignored(self):
        runs = [run_entry(event="push"), run_entry(head_sha="b" * 40), run_entry(id="x")]
        self.assertIsNone(gate.newest_run(runs, SHA))
        self.assertIsNone(gate.newest_run("nope", SHA))

    def test_a_failed_run_is_re_run(self):
        (level, message, held), calls = self.rerun([run_entry(id=77)])
        self.assertEqual((level, held), ("notice", False))
        self.assertIn("Re-ran", message)
        self.assertEqual(calls[-1], ("POST", "https://api.github.com/repos/o/r/actions/runs/77/rerun-failed-jobs"))
        self.assertIn("head_sha=" + SHA, calls[0][1])

    def test_no_run_yet_is_not_an_error(self):
        (level, message, held), calls = self.rerun([])
        self.assertEqual((level, held), ("notice", False))
        self.assertIn("No rccl-coco-pr.yml run", message)
        self.assertEqual([m for m, _ in calls], ["GET"])

    def test_a_run_that_stays_in_progress_is_left_alone(self):
        (level, message, held), calls = self.rerun([run_entry(status="in_progress", conclusion=None)])
        self.assertEqual((level, held), ("warning", False))
        self.assertIn("still going", message)
        self.assertEqual([m for m, _ in calls], ["GET"] * gate.RERUN_WAIT_TRIES)

    def test_a_cancelled_run_is_re_run_as_a_failed_one_is(self):
        # A manual run of the same workflow cancels the waiting gate run.
        (level, message, held), calls = self.rerun([run_entry(id=78, conclusion="cancelled")])
        self.assertEqual((level, held), ("notice", False))
        self.assertIn("Re-ran the failed jobs of run 78, which ended as 'cancelled'.", message)
        self.assertEqual(calls[-1], ("POST", "https://api.github.com/repos/o/r/actions/runs/78/rerun-failed-jobs"))
        reads = [url for _, url in calls[:-1]]
        self.assertIn("https://api.github.com/repos/o/r/pulls/7", reads)
        for status in ["in_progress", "queued"]:
            self.assertIn(
                f"https://api.github.com/repos/o/r/actions/workflows/rccl-coco-pr.yml/runs?status={status}&per_page=1",
                reads,
            )

    def test_a_cancelled_run_is_not_re_run_while_a_run_of_the_workflow_is_live(self):
        # The re-run would join the concurrency group and cancel that run.
        (level, message, held), calls = self.rerun(
            [run_entry(id=78, conclusion="cancelled")], live=[run_entry(id=90, status="in_progress")]
        )
        self.assertEqual((level, held), ("warning", False))
        self.assertEqual(
            message, "A run of this workflow is live, so the gate was not re-run. Re-run it by hand when that run ends."
        )
        self.assertNotIn("POST", [m for m, _ in calls])

    def test_a_cancelled_run_of_an_older_commit_is_not_re_run(self):
        (level, message, _), calls = self.rerun([run_entry(id=78, conclusion="cancelled")], head="b" * 40)
        self.assertEqual(level, "notice")
        self.assertIn("is no longer the head of the pull request", message)
        self.assertEqual([m for m, _ in calls], ["GET", "GET"])
        self.assertFalse(any("?status=" in url for _, url in calls))

    def test_a_cancelled_run_is_not_re_run_when_github_cannot_be_read(self):
        for error in [http_error(502), urllib.error.URLError("x")]:
            with self.subTest(error=type(error).__name__):
                (level, message, _), calls = self.rerun([run_entry(id=78, conclusion="cancelled")], read_error=error)
                self.assertEqual(level, "warning")
                self.assertIn("Could not read the pull request or the live runs", message)
                self.assertNotIn("POST", [m for m, _ in calls])

    def test_a_cancelled_run_is_not_re_run_after_a_bad_answer(self):
        cancelled = run_entry(id=78, conclusion="cancelled")
        for pulls, lists in [(None, {"workflow_runs": []}), ({"head": {"sha": SHA}}, {"workflow_runs": "x"}),
                             ({"head": {"sha": SHA}}, [])]:
            with self.subTest(pulls=pulls, lists=lists):
                calls = []

                def request(method, url, body):
                    calls.append(method)
                    if url.endswith("/pulls/7"):
                        return pulls
                    return lists if "?status=" in url else {"workflow_runs": [cancelled]}

                level, message, _ = gate.rerun_gate("o/r", "7", SHA, request, sleep=lambda _: None)
                self.assertEqual(level, "warning")
                self.assertIn("Could not read the pull request or the live runs", message)
                self.assertNotIn("POST", calls)

    def test_a_failed_run_is_re_run_without_the_checks_of_a_cancelled_one(self):
        _, calls = self.rerun([run_entry(id=77)], live=[run_entry(id=90, status="in_progress")])
        self.assertEqual([m for m, _ in calls], ["GET", "POST"])

    def test_only_a_failed_or_cancelled_run_is_re_run(self):
        for conclusion in ["success", "skipped", "timed_out", "neutral", None]:
            with self.subTest(conclusion=conclusion):
                (level, message, held), calls = self.rerun([run_entry(conclusion=conclusion)])
                self.assertEqual((level, held), ("notice", False))
                self.assertIn("Not re-running", message)
                self.assertEqual([m for m, _ in calls], ["GET"])

    def test_a_run_that_github_holds_is_a_warning_that_asks_for_the_click(self):
        (level, message, held), calls = self.rerun([run_entry(id=8, conclusion="action_required")])
        self.assertEqual((level, held), ("warning", True))
        self.assertIn("Approve workflows to run", message)
        self.assertEqual([m for m, _ in calls], ["GET"])

    def test_a_refusal_is_reported_not_raised(self):
        (level, message, _), _ = self.rerun([run_entry()], post_error=http_error(403))
        self.assertEqual(level, "warning")
        self.assertIn("HTTP 403", message)

    def test_a_server_error_is_raised(self):
        with self.assertRaises(urllib.error.HTTPError):
            self.rerun([run_entry()], post_error=http_error(500))


class ApprovedMainTest(unittest.TestCase):
    def run_main(self, answer=None, answers=None, env=None, monotonic=None):
        """Run the gate job. The API gives *answer* each time, or *answers* in turn; an error is raised.

        *env* is added to the environment, and *monotonic* gives the clock. The
        mock of ``time.sleep`` is kept as ``self.sleep``.
        """
        replies = iter(answers) if answers is not None else None

        def api(*args, **kwargs):
            reply = next(replies) if replies is not None else answer
            if isinstance(reply, Exception):
                raise reply
            return reply

        out = io.StringIO()
        clock = (
            mock.patch.object(gate.time, "monotonic", side_effect=monotonic)
            if monotonic is not None
            else contextlib.nullcontext()
        )
        with (
            mock.patch.dict(os.environ, {"REPO": "o/r", "HEAD_SHA": SHA, "GH_TOKEN": "t", **(env or {})}, clear=True),
            mock.patch.object(gate, "api_request", side_effect=api) as get,
            mock.patch.object(gate.time, "sleep") as self.sleep,
            clock,
            contextlib.redirect_stdout(out),
        ):
            try:
                gate.main(["approved"])
                code = 0
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), get

    def test_a_green_check_passes_the_gate(self):
        code, _, get = self.run_main({"check_runs": [good_check()]})
        self.assertEqual(code, 0)
        self.assertIn("check_name=RCCL%20coco%20%28approved%29", get.call_args.args[1])
        self.assertIn("filter=all", get.call_args.args[1])

    def test_no_check_fails_with_the_comment_message(self):
        code, out, _ = self.run_main({"check_runs": []})
        self.assertEqual(code, 1)
        self.assertEqual(out.count("::error::"), 1)
        self.assertIn("::error::coco did not run. This pull request comes from a fork", out)
        self.assertIn("The author does not have to do anything.", out)
        self.assertIn("Guide: " + gate.GUIDE_URL, out)

    def test_a_check_that_is_done_and_red_fails_with_its_link_and_who_acts(self):
        cases = {
            "failed": ("failure", "coco failed", "the author pushes a fix"),
            "cancelled": ("cancelled", "coco was cancelled", "posts the line again"),
            "not_started": ("failure", "coco did not start", "The cluster jobs did not run"),
        }
        for outcome, (conclusion, title, words) in cases.items():
            with self.subTest(outcome):
                check = good_check(
                    conclusion=conclusion, details_url="https://run/9", output={"title": title}
                )
                code, out, _ = self.run_main({"check_runs": [check]})
                self.assertEqual(code, 1)
                self.assertEqual(out.count("::error::"), 1)
                self.assertIn(f"::error::{title} on this commit: https://run/9. ", out)
                self.assertIn(words, out)

    def test_a_check_that_is_running_waits_and_then_passes(self):
        running = good_check(status="in_progress", conclusion=None, details_url="https://run/9")
        code, out, _ = self.run_main(
            answers=[{"check_runs": [running]}, {"check_runs": [running]}, {"check_runs": [good_check()]}]
        )
        self.assertEqual(code, 0)
        self.assertEqual(self.sleep.call_count, 2)
        self.assertIn("https://run/9", out)
        self.assertNotIn("::error::", out)

    def test_a_run_that_outlasts_the_wait_fails_with_its_link(self):
        running = good_check(status="in_progress", conclusion=None, details_url="https://run/9")
        ticks = iter(range(0, 100000, 4000))
        code, out, _ = self.run_main(
            {"check_runs": [running]}, env={"APPROVAL_WAIT_MINUTES": "100"}, monotonic=lambda: next(ticks)
        )
        self.assertEqual(code, 1)
        self.assertIn("::error::coco did not end in 100 min: https://run/9.", out)
        self.assertIn("someone with write access opens the run", out)
        self.assertNotIn("This job restarts", out)
        self.assertEqual(out.count("::error::"), 1)

    def test_a_foreign_app_check_fails_the_gate(self):
        code, _, _ = self.run_main({"check_runs": [good_check(app={"slug": "x"})]})
        self.assertEqual(code, 1)

    def test_an_api_error_fails_with_its_own_message_not_the_approval_one(self):
        errors = [urllib.error.URLError("x"), http_error(502), TimeoutError(), ValueError("j")]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                code, out, _ = self.run_main(error)
                self.assertEqual(code, 1)
                self.assertIn("Could not read the check runs", out)
                self.assertIn("Someone with write access must re-run this job.", out)
                self.assertNotIn("add", out.lower().replace("re-run", ""))
                self.assertEqual(out.count("::error::"), 1)


def pull(state="open", fork=True, base="develop", head=SHA):
    return {
        "state": state,
        "head": {"sha": head, "repo": {"fork": fork}},
        "base": {"ref": base},
    }


class AuthorizeTest(unittest.TestCase):
    def run_authorize(
        self, member="active", error=None, frozen="", sender="alice", body=None,
        pr=None, pr_error=None,
    ):
        calls, team_calls = [], []
        body = f"/run-coco {SHA}" if body is None else body

        def request(method, url, data):
            calls.append((method, url))
            if pr_error:
                raise pr_error
            return pr if pr is not None else pull()

        def team_request(method, url, data):
            team_calls.append((method, url))
            if error:
                raise error
            return {"state": member}

        try:
            result = gate.authorize(
                repo="ROCm/rocm-systems", number="7", body=body, sender=sender,
                frozen=frozen, request=request, team_request=team_request,
            )
        except (gate.Rejected, gate.ReadError) as exc:
            result = exc
        return result, calls, team_calls

    def test_a_member_who_names_the_head_gets_the_sha(self):
        result, calls, team_calls = self.run_authorize()
        self.assertEqual(result, SHA)
        self.assertEqual(
            calls,
            [
                ("GET", "https://api.github.com/repos/ROCm/rocm-systems/pulls/7"),
                ("GET", gate.check_runs_url("ROCm/rocm-systems", SHA)),
            ],
        )
        self.assertEqual(
            team_calls,
            [("GET", "https://api.github.com/orgs/ROCm/teams/rccl-leads/memberships/alice")],
        )

    def test_a_commit_that_already_passed_is_not_run_again(self):
        def request(method, url, data=None):
            if "/check-runs" in url:
                return {"check_runs": [good_check(id=3, details_url="https://run/9")]}
            return pull()

        with self.assertRaises(gate.Rejected) as ctx:
            gate.authorize(repo="o/r", number="1", body=f"/run-coco {SHA}", sender="lead",
                           frozen="", request=request, team_request=lambda *a: {"state": "active"})
        self.assertIn("already passed", str(ctx.exception))
        self.assertIn("https://run/9", str(ctx.exception))

    def test_a_commit_that_failed_may_be_run_again(self):
        def request(method, url, data=None):
            if "/check-runs" in url:
                return {"check_runs": [good_check(id=3, conclusion="failure")]}
            return pull()

        self.assertEqual(
            gate.authorize(repo="o/r", number="1", body=f"/run-coco {SHA}", sender="lead",
                           frozen="", request=request, team_request=lambda *a: {"state": "active"}),
            SHA,
        )

    def authorize_with_a_running_check(self, run, details_url="https://github.com/o/r/actions/runs/55"):
        """Authorize a line while the newest check is in progress; *run* is the run answer or an error."""
        calls = []

        def request(method, url, data=None):
            calls.append(url)
            if "/check-runs" in url:
                return {"check_runs": [good_check(status="in_progress", conclusion=None, details_url=details_url)]}
            if "/actions/runs/" in url:
                if isinstance(run, Exception):
                    raise run
                return run
            return pull()

        try:
            result = gate.authorize(repo="o/r", number="1", body=f"/run-coco {SHA}", sender="lead",
                                    frozen="", request=request, team_request=lambda *a: {"state": "active"})
        except gate.Rejected as exc:
            result = exc
        return result, calls

    def test_a_line_while_the_run_is_live_is_refused_with_the_link(self):
        for status in gate.LIVE_RUN_STATUSES:
            with self.subTest(status=status):
                result, calls = self.authorize_with_a_running_check({"status": status})
                self.assertIsInstance(result, gate.Rejected)
                self.assertIn("coco already runs on", str(result))
                self.assertIn("https://github.com/o/r/actions/runs/55", str(result))
                self.assertIn("Wait for that run to end, or cancel it.", str(result))
                self.assertEqual(result.marker, gate.RUN_LIVE_MARKER.format("55"))
                self.assertIn("https://api.github.com/repos/o/r/actions/runs/55", calls)

    def test_a_line_whose_run_ended_is_accepted(self):
        # The check stays in progress when the job that finishes it failed.
        result, _ = self.authorize_with_a_running_check({"status": "completed", "conclusion": "failure"})
        self.assertEqual(result, SHA)

    def test_a_line_whose_run_cannot_be_read_is_accepted(self):
        for run in [http_error(404), urllib.error.URLError("x"), None, ["x"]]:
            with self.subTest(run=run):
                result, _ = self.authorize_with_a_running_check(run)
                self.assertEqual(result, SHA)

    def test_a_check_that_links_elsewhere_does_not_block_a_run(self):
        for url in ["https://evil/actions/runs/55", "https://github.com/x/y/actions/runs/55", None]:
            with self.subTest(url=url):
                result, calls = self.authorize_with_a_running_check({"status": "queued"}, details_url=url)
                self.assertEqual(result, SHA)
                self.assertFalse([c for c in calls if "/actions/runs/" in c])

    def test_a_failed_read_of_the_checks_names_the_reason(self):
        for answer, reason in [(http_error(502), "HTTP 502"), ([], "unexpected answer")]:
            with self.subTest(reason=reason):
                def request(method, url, data=None):
                    if "/check-runs" not in url:
                        return pull()
                    if isinstance(answer, Exception):
                        raise answer
                    return answer

                with self.assertRaises(gate.ReadError) as ctx:
                    gate.authorize(repo="o/r", number="1", body=f"/run-coco {SHA}", sender="lead",
                                   frozen="", request=request, team_request=lambda *a: {"state": "active"})
                self.assertEqual(str(ctx.exception), reason)

    def test_the_check_list_asks_for_every_check(self):
        self.assertIn("filter=all", gate.check_runs_url("o/r", SHA))

    def test_a_non_member_is_rejected_with_the_team_name(self):
        result, _, _ = self.run_authorize(error=http_error(404))
        self.assertIsInstance(result, gate.Rejected)
        text = str(result)
        self.assertTrue(text.startswith("coco did not start."))
        self.assertIn("Only a member of `@ROCm/rccl-leads` can start coco", text)
        self.assertIn("and alice is not a member", text)
        self.assertIn("**Author:** you do not have to post the line.", text)
        self.assertIn(f"[Guide]({gate.GUIDE_URL})", text)

    def test_no_rejection_notifies_the_whole_team(self):
        cases = [
            self.run_authorize(error=http_error(404))[0],
            self.run_authorize(frozen="Release.")[0],
            self.run_authorize(pr=pull(head="b" * 40))[0],
            self.run_authorize(body=f"/run-coco {SHA[:7]}")[0],
        ]
        for result in cases:
            with self.subTest(str(result)[:40]):
                self.assertIsInstance(result, gate.Rejected)
                text = str(result).replace("`@ROCm/rccl-leads`", "")
                self.assertNotIn("@ROCm/rccl-leads", text)

    def test_a_pending_member_is_not_a_member(self):
        for state in ["pending", "", None, "ACTIVE"]:
            with self.subTest(state=state):
                result, _, _ = self.run_authorize(member=state)
                self.assertIsInstance(result, gate.Rejected)

    def test_a_sha_that_is_no_longer_the_head_is_rejected(self):
        result, _, _ = self.run_authorize(pr=pull(head="b" * 40))
        self.assertIsInstance(result, gate.Rejected)
        self.assertIn("The pull request head is now `" + "b" * 12 + "`", str(result))
        self.assertIn(SHA[:12], str(result))

    def test_a_non_member_is_told_nothing_about_the_head(self):
        result, _, _ = self.run_authorize(error=http_error(404), pr=pull(head="b" * 40))
        self.assertIn("is not a member", str(result))

    def test_comments_that_do_not_start_with_the_command_are_skipped_without_a_read(self):
        bodies = ["", "LGTM", "/run-coco", f"please\n/run-coco {SHA}", f"//run-coco {SHA}",
                  f" /run-coco {SHA[:7]}"]
        for body in bodies:
            with self.subTest(body=body):
                result, calls, team_calls = self.run_authorize(body=body)
                self.assertIsNone(result)
                self.assertEqual((calls, team_calls), ([], []))

    MALFORMED = [
        f"/run-coco {SHA[:7]}", f"/run-coco {SHA.upper()}", f"/run-coco {SHA} extra",
        f"/run-coco  {SHA}", f"/run-coco {SHA}0", f"/RUN-COCO {SHA}", "/run-coco <sha>",
    ]

    def test_a_line_that_is_not_exact_gets_the_reason(self):
        for body in self.MALFORMED:
            with self.subTest(body=body):
                result, _, _ = self.run_authorize(body=body)
                self.assertIsInstance(result, gate.Rejected)
                self.assertIn("The first line of the comment must be exactly", str(result))
                self.assertIn("Copy the line from the newest comment of the bot.", str(result))

    def test_a_line_that_is_not_exact_on_another_pull_request_is_skipped(self):
        for body in self.MALFORMED:
            with self.subTest(body=body):
                result, _, team_calls = self.run_authorize(body=body, pr=pull(fork=False))
                self.assertIsNone(result)
                self.assertEqual(team_calls, [])

    def test_a_non_member_with_a_line_that_is_not_exact_is_told_about_the_team(self):
        result, _, _ = self.run_authorize(body=f"/run-coco {SHA[:7]}", error=http_error(404))
        self.assertIn("is not a member", str(result))

    def test_the_command_may_be_followed_by_more_lines_and_trailing_blanks(self):
        for body in [f"/run-coco {SHA}\nthanks", f"  /run-coco {SHA}  \r\nthanks", f"/run-coco {SHA}\n"]:
            with self.subTest(body=body):
                result, _, _ = self.run_authorize(body=body)
                self.assertEqual(result, SHA)

    def test_pull_requests_that_are_not_open_fork_prs_to_a_listed_base_are_skipped(self):
        cases = {
            "closed": pull(state="closed"),
            "not a fork": pull(fork=False),
            "fork deleted": {"state": "open", "head": {"sha": SHA, "repo": None}, "base": {"ref": "develop"}},
            "other base": pull(base="release/7.0"),
            "no answer": {},
        }
        for name, pr in cases.items():
            with self.subTest(name):
                result, _, team_calls = self.run_authorize(pr=pr)
                self.assertIsNone(result)
                self.assertEqual(team_calls, [])

    def test_every_listed_base_branch_is_in_the_workflow_trigger(self):
        match = re.search(r"pull_request_target:\n    branches: \[([^\]]*)\]", FORK_WORKFLOW)
        self.assertEqual(tuple(b.strip() for b in match.group(1).split(",")), gate.BASE_BRANCHES)

    def test_a_read_error_fails_closed(self):
        errors = [http_error(403), http_error(500), urllib.error.URLError("x"),
                  TimeoutError(), ValueError("j"), RuntimeError("TEAM_TOKEN is not set.")]
        for error in errors:
            with self.subTest(team=type(error).__name__):
                result, _, _ = self.run_authorize(error=error)
                self.assertIsInstance(result, gate.ReadError)
        for error in [http_error(404), http_error(502), urllib.error.URLError("x"), TimeoutError()]:
            with self.subTest(pull=type(error).__name__):
                result, _, _ = self.run_authorize(pr_error=error)
                self.assertIsInstance(result, gate.ReadError)

    def test_a_freeze_rejects(self):
        result, _, team_calls = self.run_authorize(frozen="Release freeze.")
        self.assertIsInstance(result, gate.Rejected)
        self.assertEqual(team_calls, [])
        self.assertIn("frozen. Reason: Release freeze.", str(result))
        self.assertIn("Post the line again after the freeze ends.", str(result))

    def test_a_hostile_sender_never_reaches_the_api(self):
        for sender in ["a/../../b", "a;id", "$(id)", "a b", "", "a\n"]:
            with self.subTest(sender=sender):
                with self.assertRaises(ValueError):
                    self.run_authorize(sender=sender)

    def test_a_login_with_a_bot_suffix_or_underscore_is_quoted_into_the_url(self):
        _, _, team_calls = self.run_authorize(sender="jane_acme")
        self.assertTrue(team_calls[0][1].endswith("/memberships/jane_acme"))
        _, _, team_calls = self.run_authorize(sender="x[bot]")
        self.assertTrue(team_calls[0][1].endswith("/memberships/x%5Bbot%5D"))


class RequestCommentTest(unittest.TestCase):
    def test_the_comment_holds_the_exact_line_in_a_code_block(self):
        body = gate.request_body(SHA)
        self.assertIn(f"```\n/run-coco {SHA}\n```", body)
        self.assertIn(gate.REQUEST_MARKER, body)
        self.assertIn(f"`{SHA}`", body)
        self.assertEqual(gate.parse_command(f"/run-coco {SHA}"), SHA)

    def test_the_comment_starts_with_who_acts_and_notifies_the_team(self):
        lines = gate.request_body(SHA).splitlines()
        self.assertEqual(lines[0], gate.REQUEST_MARKER)
        self.assertTrue(lines[1].startswith("**Author:** you do not have to do anything."))
        self.assertTrue(lines[3].startswith("**@ROCm/rccl-leads:** one of you must start coco"))
        # A real mention, not code: the team gets a notification.
        self.assertNotIn("`@ROCm/rccl-leads`", gate.request_body(SHA))

    def test_the_comment_names_the_click_and_links_the_guide(self):
        body = gate.request_body(SHA)
        self.assertIn('"Approve workflows to run"', body)
        self.assertIn(f"[Guide]({gate.GUIDE_URL})", body)
        self.assertTrue(gate.GUIDE_URL.endswith(gate.GUIDE))

    def test_the_line_in_the_comment_is_a_valid_command(self):
        block = gate.request_body(SHA).split("```\n")[1].split("\n```")[0]
        self.assertEqual(gate.parse_command(block), SHA)

    RCCL_FILE = {"filename": "projects/rccl/src/init.cc"}

    def post(self, comments, files=(RCCL_FILE,), teams=("rccl-leads",), delete_error=None):
        """Run post_request against a fake GitHub; *comments* maps a page number to its comments."""
        calls = []

        def request(method, url, data):
            calls.append((method, url, data))
            page = int(url.rsplit("page=", 1)[1]) if "page=" in url else 0
            if method == "GET" and url.endswith("/pulls/7"):
                return {"base": {"ref": "develop"}, "requested_teams": [{"slug": t} for t in teams]}
            if method == "GET" and "/pulls/7/files" in url:
                return list(files) if page == 1 else []
            if method == "GET":
                return comments.get(page, [])
            if method == "DELETE" and delete_error:
                raise delete_error
            return None

        posted = gate.post_request("o/r", "7", SHA, request)
        return posted, calls

    def bot(self, id, marker=True):
        return {"id": id, "user": {"login": gate.BOT_LOGIN},
                "body": gate.REQUEST_MARKER if marker else "other"}

    def writes(self, calls):
        return [(m, u.rsplit("/", 1)[-1]) for m, u, _ in calls if m != "GET"]

    def test_the_old_comments_of_the_bot_are_deleted_and_a_new_one_posted(self):
        existing = [
            self.bot(1),
            self.bot(2, marker=False),
            {"id": 3, "user": {"login": "alice"}, "body": gate.REQUEST_MARKER},
            self.bot(4),
            {"id": 5, "user": {"login": gate.BOT_LOGIN}, "body": gate.held_body("b" * 40)},
        ]
        posted, calls = self.post({1: existing})
        self.assertTrue(posted)
        self.assertEqual(
            self.writes(calls), [("POST", "comments"), ("DELETE", "1"), ("DELETE", "4"), ("DELETE", "5")]
        )
        self.assertIn(SHA, [call for call in calls if call[0] == "POST"][0][2]["body"])

    def test_a_request_that_cannot_be_posted_keeps_the_old_comment(self):
        calls = []

        def request(method, url, data):
            calls.append(method)
            if method == "POST":
                raise http_error(502)
            if url.endswith("/pulls/7"):
                return {"base": {"ref": "develop"}, "requested_teams": []}
            if "/files" in url:
                return [{"filename": "projects/rccl/src/init.cc"}] if "page=1" in url else []
            return [self.bot(1)] if "page=1" in url else []

        with self.assertRaises(urllib.error.HTTPError):
            gate.post_request("o/r", "7", SHA, request)
        self.assertNotIn("DELETE", calls)

    def test_a_comment_that_is_already_gone_is_fine(self):
        posted, _ = self.post({1: [self.bot(1)]}, delete_error=http_error(404))
        self.assertTrue(posted)

    def test_comments_on_a_later_page_are_found(self):
        _, calls = self.post({1: [self.bot(9, marker=False)] * 100, 2: [self.bot(5)]})
        self.assertIn(("DELETE", "comments/5"), [(m, "/".join(u.rsplit("/", 2)[-2:])) for m, u, _ in calls])

    def test_the_team_is_notified_only_when_it_is_a_requested_reviewer(self):
        _, calls = self.post({}, teams=("rccl-reviewers", "rccl-leads"))
        body = calls[-1][2]["body"]
        self.assertIn("**@ROCm/rccl-leads:** one of you", body)
        self.assertNotIn("no open review request", body)

    def test_a_team_that_is_not_a_reviewer_is_named_in_code_and_asked_for(self):
        for teams in [(), ("rccl-reviewers",)]:
            with self.subTest(teams=teams):
                posted, calls = self.post({}, teams=teams)
                self.assertTrue(posted)
                body = calls[-1][2]["body"]
                self.assertIn("**`@ROCm/rccl-leads`:** one of you", body)
                self.assertNotIn(" @ROCm/rccl-leads", body)
                self.assertNotIn("*@ROCm/rccl-leads", body)
                self.assertIn("has no open review request on this pull request", body)
                self.assertIn("must request a review from the team, again if the team already reviewed", body)

    def test_a_pull_request_without_rccl_changes_gets_no_comment_and_loses_the_old_one(self):
        files = ({"filename": "projects/rocminfo/rocminfo.cc"}, {"filename": "projects/rccl/docs/x.md"})
        posted, calls = self.post({1: [self.bot(1)]}, files=files)
        self.assertFalse(posted)
        self.assertEqual(self.writes(calls), [("DELETE", "1")])

    def test_a_file_moved_out_of_rccl_counts_as_an_rccl_change(self):
        files = ({"filename": "projects/other/x.cc", "previous_filename": "projects/rccl/src/x.cc"},)
        posted, _ = self.post({}, files=files)
        self.assertTrue(posted)

    def test_every_page_of_changed_files_is_read(self):
        many = [{"filename": f"projects/other/{i}.cc"} for i in range(100)]
        calls = []

        def request(method, url, data):
            calls.append((method, url))
            if url.endswith("/pulls/7"):
                return {"base": {"ref": "develop"}, "requested_teams": []}
            if method != "GET":
                return None
            page = int(url.rsplit("page=", 1)[1])
            if "/files" in url:
                return {1: many, 2: [self.RCCL_FILE]}.get(page, [])
            return []

        self.assertTrue(gate.post_request("o/r", "7", SHA, request))

    def test_a_full_file_list_counts_as_an_rccl_change(self):
        # The files API stops at 3000 files, so an RCCL file can be missing from the list.
        page = [{"filename": f"projects/other/{i}.cc"} for i in range(100)]

        def request(method, url, data):
            if url.endswith("/pulls/7"):
                return {"base": {"ref": "develop"}, "requested_teams": []}
            if method != "GET":
                return None
            return page if "/files" in url else []

        self.assertTrue(gate.post_request("o/r", "7", SHA, request))

    def test_a_bad_pull_request_answer_is_a_read_error(self):
        with self.assertRaises(gate.ReadError):
            gate.post_request("o/r", "7", SHA, lambda *a: None)


class RequestTeamTest(unittest.TestCase):
    RCCL = ["projects/rccl/src/init.cc"]

    def test_the_three_cases(self):
        self.assertIsNone(gate.request_team(["projects/clr/x.cc"], ["rccl-leads"], "develop"))
        self.assertIsNone(gate.request_team([], ["rccl-leads"], "develop"))
        self.assertIs(gate.request_team(self.RCCL, ["rccl-leads"], "develop"), True)
        self.assertIs(gate.request_team(self.RCCL, [], "develop"), False)

    def test_an_incomplete_file_list_gets_a_comment(self):
        self.assertIs(gate.request_team(None, ["rccl-leads"], "develop"), True)
        self.assertIs(gate.request_team(None, [], "develop"), False)

    def test_it_uses_the_change_filter_of_the_gate(self):
        # Docs and paths that another workflow covers on this branch do not need coco.
        self.assertIsNone(gate.request_team(["projects/rccl/docs/a.md"], ["rccl-leads"], "develop"))
        self.assertIsNone(gate.request_team(["projects/rccl/test/host/a.cc"], ["rccl-leads"], "develop"))
        self.assertIsNotNone(gate.request_team(["projects/rccl/test/host/a.cc"], ["rccl-leads"], "main"))
        self.assertIsNotNone(gate.request_team([".github/workflows/rccl-coco-run.yml"], [], "develop"))


class SupersedeTest(unittest.TestCase):
    OLD = "1" * 40

    def run_supersede(self, runs, own="100", fail=None, head=SHA):
        cancelled = []

        def request(method, url, data):
            if method == "GET" and "/pulls/" in url:
                return {"head": {"sha": head}}
            if method == "GET":
                status = re.search(r"status=([a-z_]+)", url).group(1)
                return {"workflow_runs": runs.get(status, [])}
            if fail:
                raise fail
            cancelled.append(url.rsplit("/", 2)[-2])
            return None

        return gate.supersede("o/r", "7", own, request), cancelled

    def mk(self, id, title):
        return {"id": id, "display_title": title}

    def title(self, number="7", sha=None):
        return f"{gate.run_title(number)}: /run-coco {sha or self.OLD}"

    def test_only_unfinished_runs_of_this_pull_request_are_cancelled(self):
        runs = {
            "in_progress": [self.mk(1, self.title()), self.mk(2, self.title("8"))],
            "queued": [self.mk(3, self.title()), self.mk(100, self.title())],
            "waiting": [self.mk(4, "coco fork request for PR #7")],
        }
        count, cancelled = self.run_supersede(runs)
        self.assertEqual((count, sorted(cancelled)), (2, ["1", "3"]))

    def test_a_run_approved_for_the_current_head_is_kept(self):
        runs = {
            "in_progress": [self.mk(1, self.title(sha=SHA)), self.mk(2, self.title())],
            "queued": [self.mk(3, self.title(sha=SHA))],
        }
        count, cancelled = self.run_supersede(runs)
        self.assertEqual((count, cancelled), (1, ["2"]))

    def test_a_delayed_job_of_an_older_push_keeps_the_newer_approval(self):
        # The job started by push A runs late. The head is now B, and a run
        # approved for B is already going. Only the run for A may be cancelled.
        newer = "2" * 40
        runs = {"in_progress": [self.mk(1, self.title(sha=newer)), self.mk(2, self.title())]}
        count, cancelled = self.run_supersede(runs, head=newer)
        self.assertEqual((count, cancelled), (1, ["2"]))

    def test_a_run_whose_commit_cannot_be_read_is_kept(self):
        runs = {"in_progress": [self.mk(1, gate.run_title("7"))]}
        self.assertEqual(self.run_supersede(runs), (0, []))

    def test_a_run_that_just_ended_is_not_an_error(self):
        runs = {"in_progress": [self.mk(1, self.title())]}
        for code in (404, 409):
            with self.subTest(code=code):
                count, _ = self.run_supersede(runs, fail=http_error(code))
                self.assertEqual(count, 0)

    def test_the_title_matches_the_workflow_run_name(self):
        self.assertIn(
            "format('coco fork run for PR #{0}: {1}', github.event.issue.number, github.event.comment.body)",
            FORK_WORKFLOW,
        )
        self.assertIn("startsWith(github.event.comment.body, '/run-coco ')", FORK_WORKFLOW)
        self.assertIsNone(gate.run_sha("coco fork comment on PR #7", "7"))
        self.assertEqual(gate.run_title("7"), "coco fork run for PR #7")


class WaitTest(unittest.TestCase):
    RUNNING = [good_check(status="in_progress", conclusion=None)]

    def wait(self, answers, max_wait=10000):
        feed = iter(answers)

        def fetch():
            answer = next(feed)
            if isinstance(answer, Exception):
                raise answer
            return answer

        ticks = iter(range(0, 10**7, 100))
        return gate.wait_for_approval(
            fetch, SHA, max_wait=max_wait, interval=1,
            sleep=lambda _: None, clock=lambda: next(ticks), say=lambda _: None,
        )

    def test_a_bad_read_in_the_middle_of_a_wait_is_tried_again(self):
        state, _ = self.wait([self.RUNNING, gate.ReadError("HTTP 502"), [good_check()]])
        self.assertEqual(state, "approved")

    def test_a_bad_read_at_the_start_is_tried_again(self):
        state, _ = self.wait([gate.ReadError("HTTP 502"), [good_check()]])
        self.assertEqual(state, "approved")

    def test_too_many_bad_reads_in_a_row_fail(self):
        errors = [gate.ReadError("HTTP 502")] * (gate.MAX_READ_ERRORS + 1)
        with self.assertRaises(gate.ReadError):
            self.wait([self.RUNNING] + errors)

    def test_a_good_read_resets_the_count_of_bad_reads(self):
        e = gate.ReadError("HTTP 502")
        state, _ = self.wait([self.RUNNING, e, e, e, self.RUNNING, e, e, e, [good_check()]])
        self.assertEqual(state, "approved")

    def test_a_missing_check_ends_the_wait_at_once(self):
        self.assertEqual(self.wait([[]])[0], "missing")

    def test_a_run_that_outlasts_the_wait_ends_as_running(self):
        self.assertEqual(self.wait([self.RUNNING] * 1000, max_wait=500)[0], "running")


class StatusTest(unittest.TestCase):
    STATES = ["running", *gate.OUTCOMES]

    def test_every_state_names_the_commit_the_run_and_keeps_the_marker(self):
        for state in self.STATES:
            with self.subTest(state):
                body = gate.status_body(SHA, state, "https://run/9", "lead")
                self.assertIn(gate.REQUEST_MARKER, body)
                self.assertIn(f"`{SHA}`", body)
                self.assertIn("https://run/9", body)
                self.assertIn("Approved by lead.", body)
                # The team only in code format: no notification to the team.
                self.assertNotIn(" @ROCm/rccl-leads", body)

    def test_running_says_what_the_gate_does_and_that_the_author_waits(self):
        body = gate.status_body(SHA, "running", "https://run/9", "lead")
        self.assertIn("**coco started** on the clusters: https://run/9", body)
        self.assertIn("turns green or red", body)
        self.assertIn("The author does not have to do anything.", body)
        self.assertNotIn("```", body)
        self.assertNotIn("re-run its failed jobs", body)

    def test_each_result_leads_with_its_title(self):
        for state, (_, title) in gate.OUTCOMES.items():
            with self.subTest(state):
                body = gate.status_body(SHA, state, "https://run/9", "lead")
                self.assertIn(f"\n**{title}** on this commit: https://run/9", body)

    def test_a_bad_run_offers_the_line_again(self):
        for state in ["failed", "cancelled", "not_started"]:
            with self.subTest(state):
                body = gate.status_body(SHA, state, "https://run/9", "lead")
                self.assertIn(f"```\n/run-coco {SHA}\n```", body)
                self.assertTrue(gate.parse_command(body.split("```\n")[1].split("\n```")[0]))

    def test_a_failure_says_who_acts_for_which_cause(self):
        body = gate.status_body(SHA, "failed", "https://run/9", "lead")
        self.assertIn("If the change caused the failure, the author pushes a fix.", body)
        self.assertIn("If a cluster caused it, a member of `@ROCm/rccl-leads` posts this line", body)

    def test_did_not_start_is_not_blamed_on_the_change(self):
        body = gate.status_body(SHA, "not_started", "https://run/9", "lead")
        self.assertIn("**coco did not start**", body)
        self.assertIn("not a result of the change", body)
        self.assertNotIn("did not pass", body)

    def test_the_failed_jobs_are_listed(self):
        lines = ['- **Ruby / ruby64-rccl-pr-smoke** failed in the step "Launch coco".']
        body = gate.status_body(SHA, "failed", "https://run/9", "lead", lines)
        self.assertIn("What did not pass:\n\n" + lines[0], body)

    def test_a_stuck_check_says_how_to_free_it(self):
        body = gate.status_body(SHA, "passed", "https://run/9", "lead", warnings=[gate.STUCK_CHECK])
        self.assertIn('"RCCL coco (approved)" did not get this result', body)
        self.assertIn("clicks \"Re-run failed jobs\"", body)
        self.assertNotIn("did not get", gate.status_body(SHA, "passed", "https://run/9", "lead"))

    def test_a_good_run_does_not_ask_for_the_line(self):
        self.assertNotIn("```", gate.status_body(SHA, "passed", "https://run/9", "lead"))

    def comments(self, *texts):
        return [
            {"id": i, "user": {"login": gate.BOT_LOGIN}, "body": text}
            for i, text in enumerate(texts, start=1)
        ]

    def test_the_comment_of_the_bot_for_the_sha_is_replaced(self):
        calls = []

        def request(method, url, data=None):
            calls.append((method, url, data))
            return self.comments(gate.request_body(SHA)) if method == "GET" else None

        self.assertTrue(gate.update_status("o/r", "1", SHA, "new", request))
        self.assertEqual(
            calls[-1],
            ("PATCH", "https://api.github.com/repos/o/r/issues/comments/1", {"body": "new"}),
        )

    def test_a_comment_for_another_commit_is_left_alone(self):
        calls = []

        def request(method, url, data=None):
            calls.append(method)
            return self.comments(gate.request_body("b" * 40)) if method == "GET" else None

        self.assertFalse(gate.update_status("o/r", "1", SHA, "new", request))
        self.assertNotIn("PATCH", calls)

    def test_a_person_cannot_pose_as_the_bot(self):
        comments = [{"id": 1, "user": {"login": "evil"}, "body": gate.request_body(SHA)}]
        calls = []

        def request(method, url, data=None):
            calls.append(method)
            if url.endswith("/pulls/1"):
                return {"head": {"sha": SHA}}
            return comments if method == "GET" else None

        # The comment of the person is not the comment of the bot: the bot posts its own.
        self.assertTrue(gate.update_status("o/r", "1", SHA, "new", request))
        self.assertEqual([m for m in calls if m != "GET"], ["POST"])

    def test_a_result_is_a_new_comment_so_github_sends_a_notification(self):
        calls = []

        def request(method, url, data=None):
            calls.append((method, url, data))
            return self.comments(gate.request_body(SHA)) if method == "GET" else None

        self.assertTrue(gate.repost_status("o/r", "1", SHA, "result", request))
        self.assertEqual(
            [call[:2] for call in calls if call[0] != "GET"],
            [
                ("POST", "https://api.github.com/repos/o/r/issues/1/comments"),
                ("DELETE", "https://api.github.com/repos/o/r/issues/comments/1"),
            ],
        )
        self.assertEqual([c[2] for c in calls if c[0] == "POST"], [{"body": "result"}])

    def test_a_result_that_cannot_be_posted_keeps_the_old_comment(self):
        calls = []

        def request(method, url, data=None):
            calls.append(method)
            if method == "POST":
                raise http_error(502)
            return self.comments(gate.request_body(SHA)) if method == "GET" else None

        with self.assertRaises(urllib.error.HTTPError):
            gate.repost_status("o/r", "1", SHA, "result", request)
        self.assertNotIn("DELETE", calls)

    def test_a_result_for_an_older_commit_posts_nothing(self):
        calls = []

        def request(method, url, data=None):
            calls.append(method)
            return self.comments(gate.request_body("b" * 40)) if method == "GET" else None

        self.assertFalse(gate.repost_status("o/r", "1", SHA, "result", request))
        self.assertEqual(set(calls), {"GET"})

    def github(self, calls, texts=("other",), head=SHA):
        """A fake GitHub: the comments hold *texts*, and the head of the pull request is *head*."""

        def request(method, url, data=None):
            calls.append((method, url, data))
            if method != "GET":
                return None
            return {"head": {"sha": head}} if url.endswith("/pulls/1") else self.comments(*texts)

        return request

    def test_with_no_comment_of_the_bot_the_status_for_the_head_is_a_new_comment(self):
        # The request comment was deleted, is too far back to read, or was never posted.
        for show in [gate.update_status, gate.repost_status]:
            with self.subTest(show.__name__):
                calls = []
                self.assertTrue(show("o/r", "1", SHA, "status", self.github(calls)))
                self.assertEqual(
                    [call for call in calls if call[0] != "GET"],
                    [("POST", "https://api.github.com/repos/o/r/issues/1/comments", {"body": "status"})],
                )

    def test_with_no_comment_of_the_bot_the_status_for_an_older_commit_is_not_posted(self):
        # A push that changes no RCCL path deletes the request and cancels this run.
        for show in [gate.update_status, gate.repost_status]:
            with self.subTest(show.__name__):
                calls, out = [], io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertFalse(show("o/r", "1", SHA, "status", self.github(calls, head="b" * 40)))
                self.assertEqual([call[0] for call in calls], ["GET", "GET"])
                self.assertIn("::notice::This run is for commit " + SHA[:12], out.getvalue())
                self.assertIn("The bot posts no comment for an older commit.", out.getvalue())

    def test_a_bad_answer_for_the_pull_request_is_a_read_error(self):
        def request(method, url, data=None):
            return None if url.endswith("/pulls/1") else []

        with self.assertRaises(gate.ReadError):
            gate.repost_status("o/r", "1", SHA, "status", request)

    def test_the_left_alone_line_shows_only_for_a_comment_of_another_commit(self):
        for texts, shown in [((), False), ((gate.request_body("b" * 40),), True)]:
            with self.subTest(shown=shown):
                out = io.StringIO()
                with (
                    mock.patch.object(gate, "api_request", side_effect=self.github([], texts=texts)),
                    contextlib.redirect_stdout(out),
                ):
                    gate.show_status({"PR_NUMBER": "1"}, "o/r", SHA, "status")
                self.assertEqual("names another commit" in out.getvalue(), shown)

    def held(self, existing, held):
        calls = []

        def request(method, url, data=None):
            calls.append((method, url, data))
            return existing if method == "GET" else None

        gate.show_held("o/r", "1", SHA, held, request)
        return [call for call in calls if call[0] != "GET"]

    def test_a_held_run_gets_one_comment(self):
        writes = self.held([], True)
        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0][0], "POST")
        self.assertIn('click "Approve workflows to run"', writes[0][2]["body"])
        self.assertIn(f"`{SHA}`", writes[0][2]["body"])
        self.assertEqual(self.held(self.comments(gate.held_body(SHA)), True), [])

    def test_the_held_comment_goes_when_github_no_longer_holds_the_run(self):
        writes = self.held(self.comments(gate.held_body(SHA)), False)
        self.assertEqual([w[:2] for w in writes],
                         [("DELETE", "https://api.github.com/repos/o/r/issues/comments/1")])
        self.assertEqual(self.held(self.comments(gate.held_body("b" * 40)), False), [])

    def test_fork_text_with_a_marker_cannot_make_a_comment_look_like_another(self):
        # A fork can print a marker into an error annotation, which the result quotes.
        line = f"- **Ruby / ruby64-rccl-pr-smoke** failed. Errors: `{gate.HELD_MARKER}`"
        result = gate.status_body(SHA, "failed", "https://run/9", "lead", [line])
        self.assertEqual(self.held(self.comments(result), False), [])
        self.assertEqual(len(self.held(self.comments(result), True)), 1)
        self.assertEqual(gate.bot_comments(lambda *a: self.comments(f"x {gate.REQUEST_MARKER} `{SHA}`"),
                                           "o/r", "1", (gate.REQUEST_MARKER,), SHA), [])

    def test_a_quoted_error_loses_its_markers(self):
        self.assertNotIn("<!--", gate.quote(f"boom {gate.HELD_MARKER} {gate.REQUEST_MARKER}"))


def job(**changes):
    entry = {
        "id": 11,
        "name": "Ruby / ruby64-rccl-pr-smoke",
        "conclusion": "failure",
        "html_url": "https://github.com/o/r/actions/runs/99/job/11",
        "steps": [
            {"name": "Install coco", "conclusion": "skipped"},
            {"name": "Launch coco", "conclusion": "failure"},
        ],
    }
    entry.update(changes)
    return entry


class FailuresTest(unittest.TestCase):
    NOTES = [
        {"annotation_level": "failure", "message": "Process completed with exit code 1."},
        {"annotation_level": "failure", "message": "The test pass (ruby64-rccl-pr-smoke) of coco failed (exit 3)."},
        {"annotation_level": "warning", "message": "a warning"},
    ]

    def describe(self, jobs, notes=None):
        calls = []

        def request(method, url, data=None):
            calls.append(url)
            if url.endswith("/annotations"):
                return self.NOTES if notes is None else notes
            return {"jobs": jobs}

        return gate.describe_failures("o/r", "99", request), calls

    def test_a_failed_cluster_job_names_the_cluster_the_step_the_pass_and_the_log(self):
        lines, calls = self.describe([job(), job(id=12, name="OCI / oci-rccl-pr-smoke", conclusion="success")])
        self.assertEqual(
            lines,
            [
                '- **Ruby / ruby64-rccl-pr-smoke** failed in the step "Launch coco". Errors: '
                "`The test pass (ruby64-rccl-pr-smoke) of coco failed (exit 3).` "
                "[Log of the job](https://github.com/o/r/actions/runs/99/job/11)"
            ],
        )
        self.assertEqual(
            calls,
            [
                "https://api.github.com/repos/o/r/actions/runs/99/jobs?per_page=100",
                "https://api.github.com/repos/o/r/check-runs/11/annotations",
            ],
        )

    def test_cancelled_and_timed_out_jobs_are_listed(self):
        lines, _ = self.describe([job(conclusion="cancelled"), job(conclusion="timed_out")], notes=[])
        self.assertIn("was cancelled", lines[0])
        self.assertIn("timed out", lines[1])

    def test_only_the_coco_jobs_are_listed(self):
        names = ["Setup", "Show the run on the pull request", "OCI / oci-rccl-pr-smoke",
                 "Post coco summaries / Post each cluster summary", "Restart the fork gate",
                 "Re-run the fork gate", "Cancel older runs"]
        lines, _ = self.describe([job(name=name) for name in names], notes=[])
        self.assertEqual([line.split("**")[1] for line in lines], names[:3])

    def test_the_listed_job_names_are_the_names_in_the_workflow(self):
        self.assertIn("    name: Setup\n", FORK_WORKFLOW)
        self.assertIn("    name: Show the run on the pull request\n", FORK_WORKFLOW)
        self.assertIn("    name: ${{ matrix.name }}\n", FORK_WORKFLOW)
        self.assertIn("job: ${{ matrix.prefix }}-rccl-pr-smoke", FORK_WORKFLOW)
        self.assertIn("Ruby / ruby64-rccl-pr-smoke", gate.COCO_JOBS)
        self.assertIn("OCI / oci-rccl-pr-smoke", gate.COCO_JOBS)

    def test_error_text_from_the_fork_cannot_mention_or_link(self):
        notes = [{"annotation_level": "failure", "message": "@ROCm/rccl-leads `x` [a](https://evil)\nnext" + "y" * 400}]
        lines, _ = self.describe([job()], notes=notes)
        errors = lines[0].split("Errors: ", 1)[1].split(" [Log", 1)[0]
        self.assertTrue(errors.startswith("`@ROCm/rccl-leads 'x' [a](https://evil) next"))
        self.assertEqual(errors.count("`"), 2)
        self.assertLessEqual(len(errors), gate.MAX_ERROR_CHARS + 2)

    def test_unreadable_annotations_still_list_the_job(self):
        def request(method, url, data=None):
            if url.endswith("/annotations"):
                raise http_error(404)
            return {"jobs": [job()]}

        [line] = gate.describe_failures("o/r", "99", request)
        self.assertIn('failed in the step "Launch coco".', line)
        self.assertNotIn("Errors", line)

    def test_a_link_to_another_place_is_dropped(self):
        lines, _ = self.describe([job(html_url="https://evil/x")], notes=[])
        self.assertNotIn("evil", lines[0])

    def test_a_malformed_answer_gives_no_lines(self):
        for answer in [None, {}, {"jobs": "x"}, {"jobs": [None, 5]}]:
            with self.subTest(answer=answer):
                self.assertEqual(gate.describe_failures("o/r", "99", lambda *a: answer), [])


class StartReportTest(unittest.TestCase):
    ENV = {"REPO": "o/r", "PR_NUMBER": "1", "HEAD_SHA": SHA, "RUN_ID": "99", "APPROVER": "lead",
           "START_RESULT": "success"}

    def run_main(self, command, extra=None, api=None):
        env = {**self.ENV, **(extra or {})}
        calls = []

        def request(method, url, data=None):
            calls.append((method, url, data))
            if api is not None:
                return api(method, url, data)
            if method == "GET":
                return [{"id": 7, "user": {"login": gate.BOT_LOGIN}, "body": gate.request_body(SHA)}]
            return {"id": 42}

        out = io.StringIO()
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(gate, "api_request", side_effect=request),
            mock.patch.object(gate, "set_github_output") as output,
            contextlib.redirect_stdout(out),
        ):
            gate.main([command])
        return calls, output, out.getvalue()

    def test_start_posts_an_in_progress_check_linked_to_the_run(self):
        calls, output, _ = self.run_main("start")
        method, url, payload = calls[0]
        self.assertEqual((method, url), ("POST", "https://api.github.com/repos/o/r/check-runs"))
        self.assertEqual(payload["status"], "in_progress")
        self.assertNotIn("conclusion", payload)
        self.assertEqual(payload["name"], "RCCL coco (approved)")
        self.assertEqual(payload["head_sha"], SHA)
        self.assertEqual(payload["details_url"], "https://github.com/o/r/actions/runs/99")
        self.assertEqual(payload["output"]["title"], "coco started. Cluster jobs can wait in a queue.")
        self.assertIn("Approved by lead.", payload["output"]["summary"])
        output.assert_called_once_with({"check_id": "42"})

    def test_start_fails_with_an_error_line_when_the_check_cannot_be_posted(self):
        def api(method, url, data):
            raise http_error(403)

        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            with mock.patch.dict(os.environ, self.ENV, clear=True):
                with mock.patch.object(gate, "api_request", side_effect=lambda *a: api(*a)):
                    gate.main(["start"])
        self.assertIn("::error::Could not post the check 'RCCL coco (approved)'", out.getvalue())
        self.assertIn("so coco does not start", out.getvalue())

    def test_start_shows_who_approved_in_the_comment_of_the_bot(self):
        calls, _, _ = self.run_main("start")
        patch = [call for call in calls if call[0] == "PATCH"][0]
        self.assertEqual(patch[1], "https://api.github.com/repos/o/r/issues/comments/7")
        self.assertIn("Approved by lead", patch[2]["body"])

    def test_start_fails_when_github_gives_no_check_id(self):
        with self.assertRaises(SystemExit):
            self.run_main("start", api=lambda m, u, d: None)

    def test_a_comment_that_cannot_be_updated_does_not_fail_start(self):
        def api(method, url, data):
            if method == "POST":
                return {"id": 42}
            raise http_error(502)

        _, output, out = self.run_main("start", api=api)
        output.assert_called_once_with({"check_id": "42"})
        self.assertIn("::warning::Could not update the comment", out)

    def comment_posts(self, calls):
        return [
            call[2]["body"]
            for call in calls
            if call[0] == "POST" and call[1].endswith("/issues/1/comments")
        ]

    def test_report_finishes_the_check_that_start_posted(self):
        extra = {"CHECK_ID": "42", "SETUP_RESULT": "success", "RUN_RESULT": "success"}
        calls, _, _ = self.run_main("report", extra)
        method, url, payload = calls[0]
        self.assertEqual((method, url), ("PATCH", "https://api.github.com/repos/o/r/check-runs/42"))
        self.assertEqual(payload["conclusion"], "success")
        self.assertEqual(payload["status"], "completed")
        self.assertNotIn("head_sha", payload)
        self.assertIn(("DELETE", "https://api.github.com/repos/o/r/issues/comments/7"),
                      [call[:2] for call in calls])
        [body] = self.comment_posts(calls)
        self.assertIn("**coco passed** on this commit", body)

    def failing_api(self, method, url, data):
        if url.endswith("/jobs?per_page=100"):
            return {"jobs": [job()]}
        if url.endswith("/annotations"):
            return FailuresTest.NOTES
        if method == "GET":
            return [{"id": 7, "user": {"login": gate.BOT_LOGIN}, "body": gate.request_body(SHA)}]
        return {"id": 42}

    def test_report_posts_a_new_check_when_start_did_not(self):
        extra = {"SETUP_RESULT": "success", "RUN_RESULT": "failure"}
        calls, _, _ = self.run_main("report", extra, api=self.failing_api)
        check = [call for call in calls if call[1].endswith("/check-runs")][0]
        self.assertEqual(check[0], "POST")
        self.assertEqual(check[2]["conclusion"], "failure")
        self.assertEqual(check[2]["output"]["title"], "coco failed")
        self.assertIn("Ruby / ruby64-rccl-pr-smoke", check[2]["output"]["summary"])
        [body] = self.comment_posts(calls)
        self.assertIn("**coco failed** on this commit", body)
        self.assertIn('**Ruby / ruby64-rccl-pr-smoke** failed in the step "Launch coco"', body)
        self.assertIn("The test pass (ruby64-rccl-pr-smoke) of coco failed", body)

    def test_report_says_coco_did_not_start_when_start_or_setup_failed(self):
        for start, setup in [("failure", "skipped"), ("success", "failure")]:
            with self.subTest(start=start, setup=setup):
                extra = {"START_RESULT": start, "SETUP_RESULT": setup, "RUN_RESULT": "skipped"}
                calls, _, _ = self.run_main("report", extra, api=self.failing_api)
                check = [call for call in calls if call[1].endswith("/check-runs")][0]
                self.assertEqual(check[2]["output"]["title"], "coco did not start")
                [body] = self.comment_posts(calls)
                self.assertIn("**coco did not start** on this commit", body)

    def test_a_check_that_cannot_be_finished_is_in_the_result_comment(self):
        calls = []

        def api(method, url, data=None):
            calls.append((method, url, data))
            if "/check-runs/" in url:
                raise http_error(502)
            return self.failing_api(method, url, data)

        env = {**self.ENV, "CHECK_ID": "42", "SETUP_RESULT": "success", "RUN_RESULT": "success"}
        out = io.StringIO()
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(gate, "api_request", side_effect=api),
            contextlib.redirect_stdout(out),
            self.assertRaises(SystemExit),
        ):
            gate.main(["report"])
        [body] = self.comment_posts(calls)
        self.assertIn("**coco passed**", body)
        self.assertIn(gate.STUCK_CHECK, body)
        self.assertIn("::error::Could not finish the check", out.getvalue())

    def test_a_failed_summaries_post_is_in_the_result_comment_even_on_a_pass(self):
        for result, shown in [("failure", True), ("cancelled", True), ("success", False), ("skipped", False)]:
            with self.subTest(result=result):
                extra = {"SETUP_RESULT": "success", "RUN_RESULT": "success", "COMMENT_RESULT": result}
                calls, _, _ = self.run_main("report", extra)
                [body] = self.comment_posts(calls)
                self.assertIn("**coco passed**", body)
                self.assertEqual(gate.NO_REPORTS in body, shown)

    def test_rerun_turns_a_read_error_into_a_warning(self):
        def api(method, url, data):
            raise http_error(502)

        calls, _, out = self.run_main("rerun", api=api)
        self.assertIn("::warning::Could not re-run the fork gate", out)
        self.assertEqual([c[0] for c in calls], ["GET"])

    def test_rerun_posts_the_held_comment_for_a_run_that_github_holds(self):
        def api(method, url, data):
            if "/runs?head_sha=" in url:
                return {"workflow_runs": [run_entry(conclusion="action_required")]}
            if method == "GET":
                return []
            return None

        calls, _, out = self.run_main("rerun", api=api)
        self.assertIn('::warning::GitHub holds run 5. Someone with write access must click "Approve workflows to run"', out)
        [body] = self.comment_posts(calls)
        self.assertIn(gate.HELD_MARKER, body)

    def test_report_refuses_a_bad_check_id(self):
        extra = {"CHECK_ID": "1; id", "SETUP_RESULT": "success", "RUN_RESULT": "success"}
        with self.assertRaises(SystemExit):
            self.run_main("report", extra)


class MainTest(unittest.TestCase):
    def test_a_bad_number_prints_one_error_and_exits_one(self):
        out = io.StringIO()
        env = {"REPO": "o/r", "PR_NUMBER": "1; id", "COMMENT_BODY": f"/run-coco {SHA}", "SENDER": "a"}
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as ctx:
                gate.main(["authorize"])
        self.assertEqual(ctx.exception.code, 1)
        self.assertEqual(out.getvalue().count("::error::"), 1)

    def test_report_posts_one_check_on_the_authorized_sha(self):
        env = {
            "REPO": "o/r", "HEAD_SHA": SHA, "RUN_ID": "99", "APPROVER": "lead",
            "START_RESULT": "success", "SETUP_RESULT": "success", "RUN_RESULT": "success",
        }
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(gate, "api_request") as post,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            gate.main(["report"])
        method, url, payload = post.call_args.args
        self.assertEqual((method, url), ("POST", "https://api.github.com/repos/o/r/check-runs"))
        self.assertEqual(payload["conclusion"], "success")
        self.assertEqual(payload["head_sha"], SHA)
        self.assertEqual(payload["details_url"], "https://github.com/o/r/actions/runs/99")

    def test_authorize_shows_the_approved_sha_in_the_job_summary(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.md"
            env = {"GITHUB_STEP_SUMMARY": os.fspath(summary)}
            with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()) as out:
                gate.write_summary(SHA)
            text = summary.read_text(encoding="utf-8")
        self.assertIn(SHA, text)
        self.assertIn("named this commit", text)
        self.assertIn(SHA, out.getvalue())

    def test_the_check_summary_names_the_approved_sha_and_the_approver(self):
        env = {"REPO": "o/r", "HEAD_SHA": SHA, "RUN_ID": "9", "APPROVER": "lead",
               "START_RESULT": "success", "SETUP_RESULT": "success", "RUN_RESULT": "success"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(gate, "api_request") as post,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            gate.main(["report"])
        summary = post.call_args.args[2]["output"]["summary"]
        self.assertIn(SHA, summary)
        self.assertIn("Approved by lead.", summary)
        self.assertIn("Open the linked run", summary)

    def authorize_main(self, side_effect, body=None):
        env = {"REPO": "o/r", "PR_NUMBER": "1", "COMMENT_BODY": body or f"/run-coco {SHA}",
               "SENDER": "a", "GITHUB_OUTPUT": ""}
        out = io.StringIO()
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(gate, "api_request", side_effect=side_effect) as api,
            mock.patch.object(gate, "set_github_output") as output,
            contextlib.redirect_stdout(out),
        ):
            try:
                gate.main(["authorize"])
                code = 0
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), api, output

    def test_a_skipped_comment_sets_run_false_and_exits_zero(self):
        code, _, api, output = self.authorize_main(None, body="LGTM")
        self.assertEqual(code, 0)
        output.assert_called_once_with({"proceed": "false"})
        api.assert_not_called()

    def test_a_rejection_posts_the_reason_as_a_comment_and_exits_one(self):
        def api(method, url, data=None):
            if url.endswith("/pulls/1"):
                return pull(head="b" * 40)
            if "/memberships/" in url:
                return {"state": "active"}
            return None

        with mock.patch.object(gate, "team_api_request", return_value={"state": "active"}):
            code, out, api_mock, output = self.authorize_main(api)
        self.assertEqual(code, 1)
        output.assert_not_called()
        method, url, data = api_mock.call_args.args
        self.assertEqual((method, url), ("POST", "https://api.github.com/repos/o/r/issues/1/comments"))
        self.assertIn("The pull request head is now", data["body"])
        self.assertEqual(out.count("::error::"), 1)

    def test_a_good_comment_sets_the_outputs(self):
        def api(method, url, data=None):
            return pull()

        with mock.patch.object(gate, "team_api_request", return_value={"state": "active"}):
            code, _, _, output = self.authorize_main(api)
        self.assertEqual(code, 0)
        output.assert_called_once_with(
            {"proceed": "true", "sha": SHA, "number": "1", "approver": "a"}
        )

    def test_the_request_command_posts_the_comment(self):
        env = {"REPO": "o/r", "PR_NUMBER": "1", "HEAD_SHA": SHA}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(gate, "post_request") as post,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            gate.main(["request"])
        post.assert_called_once_with("o/r", "1", SHA)

    def test_a_read_error_prints_its_own_message(self):
        env = {"REPO": "o/r", "PR_NUMBER": "1", "COMMENT_BODY": f"/run-coco {SHA}", "SENDER": "a"}
        out = io.StringIO()
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(gate, "api_request", side_effect=http_error(502)),
            contextlib.redirect_stdout(out),
        ):
            with self.assertRaises(SystemExit) as ctx:
                gate.main(["authorize"])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("::error::Could not read from GitHub (HTTPError), so coco did not start.", out.getvalue())
        self.assertNotIn("re-run this job", out.getvalue())
        self.assertEqual(out.getvalue().count("::error::"), 1)

    def test_a_read_error_is_told_on_the_pull_request(self):
        posts = []

        def api(method, url, data=None):
            if method == "POST":
                posts.append((url, data))
                return None
            raise http_error(502)

        code, _, _, _ = self.authorize_main(api)
        self.assertEqual(code, 1)
        self.assertEqual(
            posts,
            [("https://api.github.com/repos/o/r/issues/1/comments",
              {"body": "coco did not start, because GitHub could not be read. Post the line again."})],
        )

    MARKER = gate.NOT_A_MEMBER_MARKER.format("a")

    def non_member_main(self, comments):
        """Run authorize for the non-member "a"; *comments* are the comments on the pull request."""
        posts = []

        def api(method, url, data=None):
            if method == "POST":
                posts.append(data["body"])
                return None
            if url.endswith("/pulls/1"):
                return pull()
            if isinstance(comments, Exception):
                raise comments
            return comments if "page=1" in url else []

        with mock.patch.object(gate, "team_api_request", side_effect=http_error(404)):
            code, out, _, output = self.authorize_main(api)
        self.assertEqual(code, 1)
        output.assert_not_called()
        return posts, out

    def test_a_non_member_gets_the_reason_with_a_marker(self):
        posts, _ = self.non_member_main([])
        self.assertEqual(len(posts), 1)
        self.assertTrue(posts[0].startswith(self.MARKER + "\ncoco did not start."))
        self.assertIn("and a is not a member", posts[0])

    def test_a_non_member_gets_the_reason_once_on_a_pull_request(self):
        told = {"id": 1, "user": {"login": gate.BOT_LOGIN}, "body": self.MARKER + "\ncoco did not start."}
        posts, out = self.non_member_main([told])
        self.assertEqual(posts, [])
        self.assertIn("::error::coco did not start.", out)
        self.assertIn("already gave this reason", out)

    def test_only_the_same_reason_from_the_bot_to_the_same_person_counts(self):
        others = [
            {"id": 1, "user": {"login": gate.BOT_LOGIN}, "body": gate.NOT_A_MEMBER_MARKER.format("b") + "\nx"},
            {"id": 2, "user": {"login": "a"}, "body": self.MARKER},
            {"id": 3, "user": {"login": gate.BOT_LOGIN}, "body": f"quote {self.MARKER}"},
            {"id": 4, "user": {"login": gate.BOT_LOGIN}, "body": "coco did not start. Only a member"},
        ]
        posts, _ = self.non_member_main(others)
        self.assertEqual(len(posts), 1)

    def test_a_failed_read_of_the_comments_still_replies(self):
        posts, _ = self.non_member_main(http_error(502))
        self.assertEqual(len(posts), 1)

    def test_a_line_while_the_run_is_live_gets_the_reason_once(self):
        marker = gate.RUN_LIVE_MARKER.format("55")
        running = good_check(status="in_progress", conclusion=None,
                             details_url="https://github.com/o/r/actions/runs/55")
        for told, expected in [([], 1), ([{"id": 1, "user": {"login": gate.BOT_LOGIN}, "body": marker}], 0)]:
            with self.subTest(told=bool(told)):
                posts = []

                def api(method, url, data=None):
                    if method == "POST":
                        posts.append(data["body"])
                        return None
                    if url.endswith("/pulls/1"):
                        return pull()
                    if "/check-runs" in url:
                        return {"check_runs": [running]}
                    if url.endswith("/actions/runs/55"):
                        return {"status": "in_progress"}
                    return told if "page=1" in url else []

                with mock.patch.object(gate, "team_api_request", return_value={"state": "active"}):
                    code, _, _, output = self.authorize_main(api)
                self.assertEqual(code, 1)
                output.assert_not_called()
                self.assertEqual(len(posts), expected)
                if posts:
                    self.assertTrue(posts[0].startswith(marker + "\ncoco did not start, because coco already runs"))

    def test_an_unknown_command_exits(self):
        with self.assertRaises(SystemExit):
            gate.main(["bogus"])


class WorkflowSafetyTest(unittest.TestCase):
    """The fork workflow runs with a write token: keep fork data out of shells and code."""

    def test_it_runs_on_pull_request_target_and_created_comments_only(self):
        self.assertRegex(FORK_WORKFLOW, r"(?m)^  pull_request_target:$")
        self.assertRegex(FORK_WORKFLOW, r"types: \[opened, reopened, synchronize\]")
        self.assertRegex(FORK_WORKFLOW, r"(?m)^  issue_comment:\n    types: \[created\]$")
        self.assertNotRegex(FORK_WORKFLOW, r"(?m)^  pull_request:$")

    def test_no_run_line_interpolates_an_expression(self):
        for line in FORK_WORKFLOW.splitlines():
            if re.match(r"\s*(- )?run:", line):
                self.assertNotIn("${{", line)
                self.assertNotRegex(line, r"run:\s*[|>]", "block run: add it to this test")

    def test_no_step_checks_out_the_pull_request_head(self):
        self.assertNotRegex(FORK_CODE, r"(?m)^\s+ref:")
        self.assertNotRegex(FORK_CODE, r"(?m)^\s+repository:")
        for text in ["head.ref", "head_ref", "head.repo.full_name"]:
            self.assertNotIn(text, FORK_CODE)

    def test_no_secret_goes_to_the_cluster_job(self):
        run_job = FORK_CODE.split("\n  run:\n")[1].split("\n  report:\n")[0]
        self.assertNotIn("secrets", run_job)
        self.assertNotIn("inherit", FORK_CODE)

    def test_the_command_and_check_names_match_the_other_files(self):
        self.assertIn(f"startsWith(github.event.comment.body, '{gate.COMMAND} ')", FORK_WORKFLOW)
        pr = (WORKFLOWS / "rccl-coco-pr.yml").read_text(encoding="utf-8")
        self.assertIn("name: RCCL PR gate\n", pr)
        self.assertIn(gate.COMMAND, pr)
        self.assertIn(gate.APPROVED_CHECK_NAME, pr)
        self.assertEqual(gate.GATE_WORKFLOW, "rccl-coco-pr.yml")
        self.assertTrue((WORKFLOWS / gate.GATE_WORKFLOW).is_file())
        self.assertIn("checks: read", pr)
        self.assertIn("rccl_coco_fork_gate.py approved", pr)
        self.assertRegex(gate.GUIDE, r"^projects/rccl/docs/dev/[a-z0-9-]+\.md$")
        # The allowlist CI job checks out .github only, so the guide may be absent.
        repo = Path(__file__).resolve().parents[3]
        if (repo / "projects").is_dir():
            self.assertTrue((repo / gate.GUIDE).is_file())

    def test_the_legs_are_the_gate_legs(self):
        self.assertIn("rccl_coco_matrix.py pr-clusters", FORK_WORKFLOW)
        self.assertIn("-rccl-pr-smoke", FORK_WORKFLOW)

    def test_the_app_token_reaches_only_the_authorize_step(self):
        self.assertEqual(FORK_CODE.count("steps.token.outputs.token"), 1)
        self.assertEqual(FORK_CODE.count("secrets."), 2)
        step = FORK_CODE.split("- name: Check who commented")[1].split("\n\n")[0]
        self.assertIn("TEAM_TOKEN: ${{ steps.token.outputs.token }}", step)
        mint = FORK_CODE.split("- name: Mint a token")[1].split("\n\n")[0]
        self.assertIn("permission-members: read", mint)

    def test_the_old_role_word_is_not_used_in_the_new_files(self):
        word = "maint" + "ainer"
        root = Path(__file__).resolve().parents[2]
        for path in [
            root / "workflows" / "rccl-coco-pr-fork.yml",
            root / "scripts" / "rccl_coco_fork_gate.py",
            root / "scripts" / "rccl_coco_permanent.py",
            Path(__file__),
            root.parent / "projects/rccl/docs/dev/coco-fork-pr-approval.md",
            root.parent / "projects/rccl/docs/dev/coco-permanent-install.md",
        ]:
            if path.is_file():
                self.assertNotIn(word, path.read_text(encoding="utf-8").lower(), path.name)

    def test_the_start_and_report_jobs_alone_hold_checks_write(self):
        self.assertEqual(FORK_WORKFLOW.count("checks: write"), 2)
        for name in ["start", "report"]:
            job = FORK_CODE.split(f"\n  {name}:\n")[1].split("\n\n")[0]
            self.assertIn("checks: write", job)

    def test_the_gate_restarts_only_after_the_check_is_posted(self):
        job = FORK_CODE.split("\n  wake:\n")[1].split("\n\n")[0]
        self.assertIn("needs: [authorize, start]", job)
        self.assertIn("needs.start.result == 'success'", job)
        report = FORK_CODE.split("\n  report:\n")[1].split("\n  rerun:\n")[0]
        self.assertIn("needs: [authorize, start, setup, run, comment]", report)
        self.assertIn("CHECK_ID: ${{ needs.start.outputs.check_id }}", report)
        self.assertIn("START_RESULT: ${{ needs.start.result }}", report)
        self.assertIn("actions: read", report)

    def test_both_workflows_post_the_cluster_summaries_with_the_same_workflow(self):
        pr = (WORKFLOWS / "rccl-coco-pr.yml").read_text(encoding="utf-8")
        for text in (pr, FORK_WORKFLOW):
            job = text.split("\n  comment:\n")[1].split("\n\n")[0]
            self.assertIn("uses: ./.github/workflows/rccl-coco-pr-summaries.yml", job)
            self.assertIn("needs.setup.result == 'success'", job)
        self.assertNotIn("summaries/*/reports.md", pr)

    def test_the_summaries_workflow_keeps_inputs_out_of_shells_and_checks_out_nothing(self):
        text = (WORKFLOWS / "rccl-coco-pr-summaries.yml").read_text(encoding="utf-8")
        self.assertIn("workflow_call:", text)
        self.assertNotIn("actions/checkout", text)
        self.assertNotIn("secrets.", text)
        script = text.split("run: |")[1]
        self.assertNotIn("${{", script)
        self.assertIn("untrusted: true", FORK_CODE.split("\n  comment:\n")[1].split("\n\n")[0])
        pr = (WORKFLOWS / "rccl-coco-pr.yml").read_text(encoding="utf-8")
        pr_comment = pr.split("\n  comment:\n")[1].split("\n\n")[0]
        self.assertIn("untrusted: ${{ github.event_name != 'pull_request' }}", pr_comment)

    def post_summaries(self, untrusted, curl_exit=0, reports=("@ROCm/rccl-leads failed",)):
        """Run the posting step of rccl-coco-pr-summaries.yml with a fake curl; return (exit, bodies, out)."""
        if shutil.which("bash") is None:
            self.skipTest("no bash")
        text = (WORKFLOWS / "rccl-coco-pr-summaries.yml").read_text(encoding="utf-8")
        script = textwrap.dedent(text.split("run: |\n", 1)[1])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bin").mkdir()
            (root / "bin" / "python3").symlink_to(sys.executable)
            curl = root / "bin" / "curl"
            # The fake reads the body from the file that the last argument names.
            # Only the first post exits with CURL_EXIT; every later one succeeds.
            curl.write_text(
                '#!/usr/bin/env bash\n[[ "${@: -2:1}" == --data-binary ]] || exit 99\n'
                'last="${@: -1}"\ncat "${last#@}" >> "$CURL_LOG"\n'
                '(( $(wc -l < "$CURL_LOG") > 1 )) && exit 0\nexit "$CURL_EXIT"\n'
            )
            curl.chmod(0o755)
            for i, report in enumerate(reports):
                (root / "summaries" / f"leg{i}").mkdir(parents=True)
                (root / "summaries" / f"leg{i}" / "reports.md").write_text(report, encoding="utf-8")
            env = {
                "PATH": f"{root / 'bin'}:{os.environ.get('PATH', '')}", "GH_TOKEN": "t",
                "PR_REPO": "o/r", "PR_NUMBER": "1", "UNTRUSTED": str(untrusted).lower(),
                "CURL_LOG": os.fspath(root / "curl.log"), "CURL_EXIT": str(curl_exit),
            }
            done = subprocess.run(["bash", "-c", script], cwd=root, env=env, capture_output=True, text=True)
            log = (root / "curl.log").read_text() if (root / "curl.log").exists() else ""
        bodies = [json.loads(line)["body"] for line in log.splitlines()]
        return done.returncode, bodies, done.stdout

    def test_a_fork_report_cannot_mention_anyone(self):
        code, bodies, _ = self.post_summaries(untrusted=True)
        self.assertEqual(code, 0)
        self.assertEqual(bodies, ["@\u200bROCm/rccl-leads failed"])

    def test_a_report_of_this_repository_is_posted_as_it_is(self):
        _, bodies, _ = self.post_summaries(untrusted=False)
        self.assertEqual(bodies, ["@ROCm/rccl-leads failed"])

    def test_a_failed_post_fails_the_job_even_when_a_later_one_works(self):
        # The first post fails and the second works: the job must still fail.
        code, bodies, out = self.post_summaries(untrusted=False, curl_exit=22, reports=("a", "b"))
        self.assertEqual(code, 1)
        self.assertEqual(bodies, ["a", "b"])
        self.assertEqual(out.count("::error::Could not post the coco summary"), 1)
        self.assertIn("::error::Could not post the coco summary summaries/leg0/reports.md", out)

    def test_good_posts_of_every_report_end_the_job_green(self):
        code, bodies, out = self.post_summaries(untrusted=False, reports=("a", "b"))
        self.assertEqual(code, 0)
        self.assertEqual(bodies, ["a", "b"])
        self.assertNotIn("::error::", out)

    def test_a_large_report_with_non_ascii_text_is_posted(self):
        # JSON writes each "é" as 6 bytes; as an argument the body would pass the size limit.
        code, bodies, _ = self.post_summaries(untrusted=True, reports=("é" * 50000,))
        self.assertEqual(code, 0)
        self.assertEqual(bodies, ["é" * 50000])

    def test_the_comment_jobs_hold_pull_requests_write(self):
        for name in ["wake", "rerun", "comment", "report"]:
            job = FORK_CODE.split(f"\n  {name}:\n")[1].split("\n\n")[0]
            self.assertIn("pull-requests: write", job)
            if name in ("wake", "rerun"):
                self.assertIn("PR_NUMBER: ${{ needs.authorize.outputs.number }}", FORK_CODE.split(f"\n  {name}:\n")[1])

    def test_the_gate_job_can_wait_as_long_as_the_script_does(self):
        pr = (WORKFLOWS / "rccl-coco-pr.yml").read_text(encoding="utf-8")
        wait = int(re.search(r"APPROVAL_WAIT_MINUTES: '(\d+)'", pr).group(1))
        self.assertEqual(wait, gate.DEFAULT_WAIT_MINUTES)
        job = pr.split("\n  pr-gate:\n")[1]
        timeout = int(re.search(r"timeout-minutes: (\d+)", job).group(1))
        self.assertGreater(timeout, wait + 10)
        self.assertLessEqual(timeout, 360)

    def test_the_start_rerun_and_supersede_jobs_alone_hold_actions_write(self):
        self.assertEqual(FORK_WORKFLOW.count("actions: write"), 3)
        for name in ["rerun", "supersede", "wake"]:
            job = FORK_CODE.split(f"\n  {name}:\n")[1].split("\n\n")[0]
            self.assertIn("actions: write", job)

    def test_a_comment_cannot_cancel_a_run(self):
        # A workflow-level concurrency group would let any commenter cancel a
        # run before authorize ran. Older runs are cancelled by the supersede job.
        self.assertNotRegex(FORK_CODE, r"(?m)^concurrency:")
        self.assertNotIn("cancel-in-progress: true", FORK_CODE)

    def test_the_request_and_supersede_jobs_run_for_fork_pushes_only(self):
        for name in ["request", "supersede"]:
            job = FORK_CODE.split(f"\n  {name}:\n")[1].split("\n\n")[0]
            self.assertIn("github.event.pull_request.head.repo.fork == true", job)
            self.assertIn("pull_request_target", job)
        job = FORK_CODE.split("\n  supersede:\n")[1].split("\n\n")[0]
        self.assertIn("github.event.action == 'synchronize'", job)

    def test_the_comment_text_reaches_the_script_only_through_env(self):
        # The `if:` test, the run-name (two uses, a title that supersede reads) and the env.
        self.assertEqual(FORK_CODE.count("github.event.comment.body"), 4)
        self.assertIn("COMMENT_BODY: ${{ github.event.comment.body }}", FORK_CODE)

    def test_every_later_job_waits_for_a_run_decision(self):
        for name in ["setup", "run"]:
            job = FORK_CODE.split(f"\n  {name}:\n")[1].split("\n\n")[0]
            self.assertIn("needs.authorize.outputs.proceed == 'true'", job)

    def test_no_cluster_time_is_spent_unless_the_pull_request_shows_the_run(self):
        job = FORK_CODE.split("\n  setup:\n")[1].split("\n\n")[0]
        self.assertIn("needs: [authorize, start]", job)
        self.assertIn("needs.start.result == 'success'", job)

    def test_the_allowlist_names_the_workflow(self):
        allowlist = (
            Path(__file__).resolve().parents[1] / "allowlist" / "rccl-cluster-runners.allowlist"
        ).read_text(encoding="utf-8")
        self.assertIn(".github/workflows/rccl-coco-pr-fork.yml", allowlist)


if __name__ == "__main__":
    unittest.main()
