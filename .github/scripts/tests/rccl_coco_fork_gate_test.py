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
    def test_conclusion(self):
        self.assertEqual(gate.check_conclusion("success", "success"), "success")
        self.assertEqual(gate.check_conclusion("success", "failure"), "failure")
        self.assertEqual(gate.check_conclusion("success", "skipped"), "failure")
        self.assertEqual(gate.check_conclusion("success", "cancelled"), "cancelled")
        self.assertEqual(gate.check_conclusion("failure", "cancelled"), "cancelled")
        self.assertEqual(gate.check_conclusion(), "failure")

    def test_the_payload_names_the_required_check_on_the_sha(self):
        payload = gate.check_run_payload(
            sha=SHA, conclusion="success", details_url="https://u", run_summary="s"
        )
        self.assertEqual(payload["name"], "RCCL coco (approved)")
        self.assertNotEqual(payload["name"], "RCCL PR gate")
        self.assertEqual(payload["head_sha"], SHA)
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["details_url"], "https://u")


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
    def rerun(self, runs, post_error=None):
        calls = []

        def request(method, url, body):
            calls.append((method, url))
            if method == "POST" and post_error:
                raise post_error
            return {"workflow_runs": runs}

        return gate.rerun_gate("o/r", SHA, request, sleep=lambda _: None), calls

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

        message = gate.rerun_gate("o/r", SHA, request, sleep=lambda _: None)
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
        message, calls = self.rerun([run_entry(id=77)])
        self.assertIn("Re-ran", message)
        self.assertEqual(calls[-1], ("POST", "https://api.github.com/repos/o/r/actions/runs/77/rerun-failed-jobs"))
        self.assertIn("head_sha=" + SHA, calls[0][1])

    def test_no_run_yet_is_not_an_error(self):
        message, calls = self.rerun([])
        self.assertIn("No rccl-coco-pr.yml run", message)
        self.assertEqual([m for m, _ in calls], ["GET"])

    def test_a_run_that_stays_in_progress_is_left_alone(self):
        message, calls = self.rerun([run_entry(status="in_progress", conclusion=None)])
        self.assertIn("still going", message)
        self.assertEqual([m for m, _ in calls], ["GET"] * gate.RERUN_WAIT_TRIES)

    def test_only_a_failed_run_is_re_run(self):
        for conclusion in ["success", "action_required", "cancelled", "skipped",
                           "timed_out", "neutral", None]:
            with self.subTest(conclusion=conclusion):
                message, calls = self.rerun([run_entry(conclusion=conclusion)])
                self.assertIn("Not re-running", message)
                self.assertEqual([m for m, _ in calls], ["GET"])

    def test_a_refusal_is_reported_not_raised(self):
        message, _ = self.rerun([run_entry()], post_error=http_error(403))
        self.assertIn("HTTP 403", message)

    def test_a_server_error_is_raised(self):
        with self.assertRaises(urllib.error.HTTPError):
            self.rerun([run_entry()], post_error=http_error(500))


class ApprovedMainTest(unittest.TestCase):
    def run_main(self, answer):
        out = io.StringIO()
        env = {"REPO": "o/r", "HEAD_SHA": SHA, "GH_TOKEN": "t"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(gate, "api_request", return_value=answer) as get,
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
        self.assertIn("/run-coco", out) if False else self.assertIn("posting the line", out)

    def test_a_check_that_is_done_and_red_fails_with_its_link(self):
        check = good_check(conclusion="failure", details_url="https://run/9")
        code, out, _ = self.run_main({"check_runs": [check]})
        self.assertEqual(code, 1)
        self.assertEqual(out.count("::error::"), 1)
        self.assertIn("https://run/9", out)
        self.assertIn("posts the line again", out)

    def test_a_check_that_is_running_waits_and_then_passes(self):
        running = good_check(status="in_progress", conclusion=None, details_url="https://run/9")
        answers = iter([{"check_runs": [running]}, {"check_runs": [running]}, {"check_runs": [good_check()]}])
        out = io.StringIO()
        env = {"REPO": "o/r", "HEAD_SHA": SHA, "GH_TOKEN": "t"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(gate, "api_request", side_effect=lambda *a, **k: next(answers)),
            mock.patch.object(gate.time, "sleep") as sleep,
            contextlib.redirect_stdout(out),
        ):
            gate.main(["approved"])
        self.assertEqual(sleep.call_count, 2)
        self.assertIn("https://run/9", out.getvalue())
        self.assertNotIn("::error::", out.getvalue())

    def test_a_run_that_outlasts_the_wait_fails_with_its_link(self):
        running = good_check(status="in_progress", conclusion=None, details_url="https://run/9")
        ticks = iter(range(0, 100000, 4000))
        out = io.StringIO()
        env = {"REPO": "o/r", "HEAD_SHA": SHA, "GH_TOKEN": "t", "APPROVAL_WAIT_MINUTES": "100"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(gate, "api_request", return_value={"check_runs": [running]}),
            mock.patch.object(gate.time, "sleep"),
            mock.patch.object(gate.time, "monotonic", side_effect=lambda: next(ticks)),
            contextlib.redirect_stdout(out),
        ):
            with self.assertRaises(SystemExit) as ctx:
                gate.main(["approved"])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("still running after 100 min: https://run/9", out.getvalue())
        self.assertEqual(out.getvalue().count("::error::"), 1)

    def test_a_foreign_app_check_fails_the_gate(self):
        code, _, _ = self.run_main({"check_runs": [good_check(app={"slug": "x"})]})
        self.assertEqual(code, 1)

    def test_an_api_error_fails_with_its_own_message_not_the_approval_one(self):
        errors = [urllib.error.URLError("x"), http_error(502), TimeoutError(), ValueError("j")]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                out = io.StringIO()
                with mock.patch.object(gate, "api_request", side_effect=error), mock.patch.object(gate.time, "sleep"):
                    with mock.patch.dict(os.environ, {"REPO": "o/r", "HEAD_SHA": SHA}, clear=True):
                        with contextlib.redirect_stdout(out):
                            with self.assertRaises(SystemExit) as ctx:
                                gate.main(["approved"])
                self.assertEqual(ctx.exception.code, 1)
                self.assertIn("Could not read the check runs", out.getvalue())
                self.assertNotIn("add", out.getvalue().lower().replace("re-run", ""))
                self.assertEqual(out.getvalue().count("::error::"), 1)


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
        self.assertIn("`@ROCm/rccl-leads`", body)
        self.assertNotIn(" @ROCm/rccl-leads", body.replace("`@ROCm/rccl-leads`", ""))
        self.assertEqual(gate.parse_command(f"/run-coco {SHA}"), SHA)

    def test_the_line_in_the_comment_is_a_valid_command(self):
        block = gate.request_body(SHA).split("```\n")[1].split("\n```")[0]
        self.assertEqual(gate.parse_command(block), SHA)

    def post(self, existing):
        calls = []

        def request(method, url, data):
            calls.append((method, url, data))
            if method == "GET":
                return existing if "page=1" in url else []
            return None

        gate.post_request("o/r", "7", SHA, request)
        return calls

    def bot(self, id, marker=True):
        return {"id": id, "user": {"login": gate.BOT_LOGIN},
                "body": gate.REQUEST_MARKER if marker else "other"}

    def test_the_old_comment_of_the_bot_is_deleted_and_a_new_one_posted(self):
        existing = [
            self.bot(1),
            self.bot(2, marker=False),
            {"id": 3, "user": {"login": "alice"}, "body": gate.REQUEST_MARKER},
            self.bot(4),
        ]
        calls = self.post(existing)
        methods = [(m, u.rsplit("/", 1)[-1]) for m, u, _ in calls if m != "GET"]
        self.assertEqual(methods, [("DELETE", "1"), ("DELETE", "4"), ("POST", "comments")])
        self.assertIn(SHA, calls[-1][2]["body"])

    def test_a_comment_that_is_already_gone_is_fine(self):
        def request(method, url, data):
            if method == "GET":
                return [self.bot(1)] if "page=1" in url else []
            if method == "DELETE":
                raise http_error(404)
            return None

        gate.post_request("o/r", "7", SHA, request)

    def test_comments_on_a_later_page_are_found(self):
        pages = {1: [self.bot(9, marker=False)] * 100, 2: [self.bot(5)]}
        calls = []

        def request(method, url, data):
            calls.append((method, url))
            if method == "GET":
                return pages.get(int(url.rsplit("page=", 1)[1]), [])
            return None

        gate.post_request("o/r", "7", SHA, request)
        self.assertIn(("DELETE", "https://api.github.com/repos/o/r/issues/comments/5"), calls)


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
    def test_every_state_names_the_commit_the_run_and_keeps_the_marker(self):
        for state in ["running", "success", "failure", "cancelled"]:
            with self.subTest(state):
                body = gate.status_body(SHA, state, "https://run/9", "lead")
                self.assertIn(gate.REQUEST_MARKER, body)
                self.assertIn(f"`{SHA}`", body)
                self.assertIn("https://run/9", body)

    def test_running_says_who_approved_and_what_the_gate_does(self):
        body = gate.status_body(SHA, "running", "https://run/9", "lead")
        self.assertIn("Approved by lead", body)
        self.assertIn("turns green or red", body)
        self.assertNotIn("```", body)

    def test_a_bad_run_offers_the_line_again(self):
        for state, words in [("failure", "did not pass"), ("cancelled", "was cancelled")]:
            with self.subTest(state):
                body = gate.status_body(SHA, state, "https://run/9", "lead")
                self.assertIn(words, body)
                self.assertIn(f"```\n/run-coco {SHA}\n```", body)
                self.assertTrue(gate.parse_command(body.split("```\n")[1].split("\n```")[0]))

    def test_a_good_run_does_not_ask_for_the_line(self):
        self.assertNotIn("```", gate.status_body(SHA, "success", "https://run/9", "lead"))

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
            return comments if method == "GET" else None

        self.assertFalse(gate.update_status("o/r", "1", SHA, "new", request))
        self.assertNotIn("PATCH", calls)


class StartReportTest(unittest.TestCase):
    ENV = {"REPO": "o/r", "PR_NUMBER": "1", "HEAD_SHA": SHA, "RUN_ID": "99", "APPROVER": "lead"}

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
        self.assertIn("lead approved", payload["output"]["summary"])
        output.assert_called_once_with({"check_id": "42"})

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

    def test_report_finishes_the_check_that_start_posted(self):
        extra = {"CHECK_ID": "42", "SETUP_RESULT": "success", "RUN_RESULT": "success"}
        calls, _, _ = self.run_main("report", extra)
        method, url, payload = calls[0]
        self.assertEqual((method, url), ("PATCH", "https://api.github.com/repos/o/r/check-runs/42"))
        self.assertEqual(payload["conclusion"], "success")
        self.assertEqual(payload["status"], "completed")
        self.assertNotIn("head_sha", payload)
        body = [call for call in calls if call[0] == "PATCH"][1][2]["body"]
        self.assertIn("coco passed on this commit", body)

    def test_report_posts_a_new_check_when_start_did_not(self):
        extra = {"SETUP_RESULT": "success", "RUN_RESULT": "failure"}
        calls, _, _ = self.run_main("report", extra)
        self.assertEqual(calls[0][:2], ("POST", "https://api.github.com/repos/o/r/check-runs"))
        self.assertEqual(calls[0][2]["conclusion"], "failure")
        body = [call for call in calls if call[0] == "PATCH"][0][2]["body"]
        self.assertIn("did not pass", body)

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
            "REPO": "o/r", "HEAD_SHA": SHA, "RUN_ID": "99",
            "SETUP_RESULT": "success", "RUN_RESULT": "success",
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

    def test_the_check_summary_names_the_approved_sha(self):
        env = {"REPO": "o/r", "HEAD_SHA": SHA, "RUN_ID": "9",
               "SETUP_RESULT": "success", "RUN_RESULT": "success"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(gate, "api_request") as post,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            gate.main(["report"])
        summary = post.call_args.args[2]["output"]["summary"]
        self.assertIn(SHA, summary)
        self.assertIn("named this commit", summary)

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
