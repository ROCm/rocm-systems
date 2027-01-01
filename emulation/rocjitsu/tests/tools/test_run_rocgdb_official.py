#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the gdb.rocm runner's own logic; none of them needs ROCgdb."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SCRIPT = Path(__file__).parents[2] / "tools" / "run_rocgdb_official.py"
FIXTURES = Path(__file__).parents[1] / "rocgdb" / "runner"
SPEC = importlib.util.spec_from_file_location("run_rocgdb_official", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def combined() -> dict:
    return runner.parse_sum((FIXTURES / "combined.gdb.sum").read_text())


def baseline() -> dict:
    return json.loads((FIXTURES / "baseline.json").read_text())


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="rj-rocgdb-runner-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)


class ParseTest(unittest.TestCase):
    def test_counts_and_tracked_cases(self):
        alpha = combined()["alpha.exp"]
        self.assertEqual(alpha.counts["FAIL"], 3)
        self.assertEqual(alpha.counts["XFAIL"], 1)
        self.assertEqual(alpha.counts["WARNING"], 1)
        self.assertEqual(alpha.passed, {"fine": 1})
        # Expected outcomes and warnings are not tracked as non-passing.
        self.assertEqual(
            sorted(alpha.non_pass),
            [
                ("FAIL", "brand new"),
                ("FAIL", "steady failure"),
                ("FAIL", "was fixed"),
                ("UNSUPPORTED", "no clusters"),
            ],
        )

    def test_timeout_suffix_is_dropped_from_the_name(self):
        self.assertIn(("FAIL", "was fixed"), combined()["alpha.exp"].non_pass)

    def test_combined_file_is_split_by_exp_and_bare_errors_are_attributed(self):
        results = combined()
        self.assertEqual(sorted(results), ["alpha.exp", "beta.exp", "gamma.exp"])
        self.assertIn(
            ("ERROR", "breakpoints not deleted"), results["beta.exp"].non_pass
        )
        self.assertNotIn("breakpoints not deleted", results["alpha.exp"].passed)

    def test_summary_marks_every_file_complete(self):
        self.assertTrue(all(result.complete for result in combined().values()))

    def test_file_without_summary_is_incomplete(self):
        results = runner.parse_sum((FIXTURES / "killed.gdb.sum").read_text())
        self.assertFalse(results["alpha.exp"].complete)

    def test_parse_sum_files_merges_files(self):
        results = runner.load_results(
            [FIXTURES / "killed.gdb.sum", FIXTURES / "combined.gdb.sum"], None
        )
        self.assertEqual(sorted(results), ["alpha.exp", "beta.exp", "gamma.exp"])

    def test_duplicate_names_are_counted(self):
        text = "Running /x/gdb.rocm/a.exp ...\n" + "FAIL: gdb.rocm/a.exp: t\n" * 2
        self.assertEqual(runner.parse_sum(text)["a.exp"].non_pass[("FAIL", "t")], 2)

    def test_non_pass_by_status_is_sorted_and_repeats_duplicates(self):
        result = runner.ExpResult()
        result.non_pass.update({("FAIL", "b"): 2, ("FAIL", "a"): 1, ("ERROR", "e"): 1})
        self.assertEqual(
            result.non_pass_by_status(), {"ERROR": ["e"], "FAIL": ["a", "b", "b"]}
        )


class CompareTest(unittest.TestCase):
    def test_new_fixed_flaky_and_missing(self):
        comparison = runner.compare(combined(), baseline())
        self.assertEqual(
            comparison.new,
            {
                "alpha.exp": ["FAIL: brand new"],
                "beta.exp": ["ERROR: breakpoints not deleted"],
                # A changed status is NEW under its new status, not FIXED.
                "gamma.exp": ["UNRESOLVED: changes status"],
            },
        )
        self.assertEqual(comparison.fixed, {"gamma.exp": ["FAIL: was fixed"]})
        self.assertEqual(comparison.flaky_failed, {"beta.exp": ["timing sensitive"]})
        # delta.exp did not run, so the files that did are all there is to miss.
        self.assertEqual(comparison.missing, {})

    def test_flaky_case_is_never_new_or_fixed(self):
        flaky = {"flaky": {"a.exp": ["t"]}, "non_pass": {"a.exp": {"FAIL": ["t"]}}}
        for line, expected in (("FAIL", {"a.exp": ["t"]}), ("PASS", {})):
            with self.subTest(state=line):
                text = (
                    f"Running /x/gdb.rocm/a.exp ...\n{line}: gdb.rocm/a.exp: t\n"
                    "=== gdb Summary ===\n"
                )
                comparison = runner.compare(runner.parse_sum(text), flaky)
                self.assertEqual((comparison.new, comparison.fixed), ({}, {}))
                self.assertEqual(comparison.flaky_failed, expected)

    def test_baseline_entry_that_vanished_is_missing(self):
        text = "Running /x/gdb.rocm/a.exp ...\nPASS: gdb.rocm/a.exp: other\n=== gdb Summary ===\n"
        comparison = runner.compare(
            runner.parse_sum(text), {"non_pass": {"a.exp": {"FAIL": ["gone"]}}}
        )
        self.assertEqual(comparison.missing, {"a.exp": ["FAIL: gone"]})
        self.assertEqual(comparison.fixed, {})

    def test_duplicate_names_are_matched_by_occurrence(self):
        text = (
            "Running /x/gdb.rocm/a.exp ...\nPASS: gdb.rocm/a.exp: t\n"
            "FAIL: gdb.rocm/a.exp: t\n=== gdb Summary ===\n"
        )
        known = {"non_pass": {"a.exp": {"FAIL": ["t", "t", "t"]}}}
        comparison = runner.compare(runner.parse_sum(text), known)
        # The remaining FAIL matches one known failure and the PASS fixes one;
        # the third is not accounted for.
        self.assertEqual(comparison.fixed, {"a.exp": ["FAIL: t"]})
        self.assertEqual(comparison.missing, {"a.exp": ["FAIL: t"]})
        self.assertEqual(comparison.new, {})

    def compare_text(self, known: dict, *lines: str):
        text = "Running /x/gdb.rocm/a.exp ...\n" + "".join(
            f"{line.split(':')[0]}: gdb.rocm/a.exp: t\n" for line in lines
        )
        comparison = runner.compare(
            runner.parse_sum(text + "=== gdb Summary ===\n"),
            {"non_pass": {"a.exp": known}},
        )
        return comparison.new, comparison.fixed, comparison.missing

    def test_pass_and_changed_status_account_for_a_known_failure_each(self):
        # One known FAIL, now a PASS and an UNRESOLVED.
        self.assertEqual(
            self.compare_text({"FAIL": ["t"]}, "PASS", "UNRESOLVED"),
            ({"a.exp": ["UNRESOLVED: t"]}, {"a.exp": ["FAIL: t"]}, {}),
        )
        # Two known FAILs: the PASS fixes one, the UNRESOLVED replaces the other.
        self.assertEqual(
            self.compare_text({"FAIL": ["t", "t"]}, "PASS", "UNRESOLVED"),
            ({"a.exp": ["UNRESOLVED: t"]}, {"a.exp": ["FAIL: t"]}, {}),
        )

    def test_one_pass_fixes_only_one_known_status_of_a_name(self):
        new, fixed, missing = self.compare_text(
            {"FAIL": ["t"], "UNRESOLVED": ["t"]}, "PASS"
        )
        self.assertEqual((new, fixed), ({}, {"a.exp": ["FAIL: t"]}))
        self.assertEqual(missing, {"a.exp": ["UNRESOLVED: t"]})

    def test_changed_status_takes_the_place_of_a_known_occurrence(self):
        text = (
            "Running /x/gdb.rocm/a.exp ...\nUNRESOLVED: gdb.rocm/a.exp: t\n"
            "=== gdb Summary ===\n"
        )
        known = {"non_pass": {"a.exp": {"FAIL": ["t", "t"]}}}
        comparison = runner.compare(runner.parse_sum(text), known)
        self.assertEqual(comparison.new, {"a.exp": ["UNRESOLVED: t"]})
        self.assertEqual(comparison.missing, {"a.exp": ["FAIL: t"]})

    def test_incomplete_files_are_not_compared(self):
        results = runner.parse_sum((FIXTURES / "killed.gdb.sum").read_text())
        comparison = runner.compare(results, baseline())
        self.assertEqual((comparison.new, comparison.fixed), ({}, {}))

    def test_empty_baseline_makes_every_failure_new(self):
        comparison = runner.compare(combined(), {"non_pass": {}})
        self.assertIn("alpha.exp", comparison.new)

    def test_environment_drift_lists_only_sensitive_differences(self):
        recorded = {"ptrace_scope": "1", "rocm_version": "7.3.0", "profile": "mi350x"}
        current = {"ptrace_scope": "0", "rocm_version": "7.3.0", "profile": "mi300x"}
        self.assertEqual(
            runner.environment_drift(current, recorded),
            ["ptrace_scope: baseline '1', now '0'"],
        )


class ProvenanceTest(TempDirTestCase):
    def fake_cli(self, body: str) -> Path:
        cli = self.root / "rocjitsu"
        cli.write_text(f"#!/bin/sh\n{body}\n")
        cli.chmod(0o755)
        return cli

    def test_rocjitsu_revision_comes_from_the_cli_version(self):
        cli = self.fake_cli(f"cat {FIXTURES / 'version.txt'}")
        self.assertEqual(runner.rocjitsu_revision(cli), "4cf052f69c0")

    def test_rocjitsu_revision_unknown_without_revision_line(self):
        self.assertEqual(
            runner.rocjitsu_revision(self.fake_cli("echo rocjitsu 0.3.0")), "unknown"
        )
        self.assertEqual(runner.rocjitsu_revision(self.fake_cli("exit 3")), "unknown")
        self.assertEqual(runner.rocjitsu_revision(self.root / "missing"), "unknown")

    def test_gdb_version_is_the_first_line_of_the_driven_gdb(self):
        gdb = self.root / "gdb"
        gdb.write_text("#!/bin/sh\necho 'GNU gdb (GDB) 19.0.50'\necho Copyright\n")
        gdb.chmod(0o755)
        self.assertEqual(runner.gdb_version(gdb), "GNU gdb (GDB) 19.0.50")
        self.assertEqual(runner.gdb_version(None), "unknown")

    def test_environment_describes_the_driven_gdb_and_cli(self):
        build = self.root / "gdb" / "testsuite"
        build.mkdir(parents=True)
        gdb = self.root / "gdb" / "gdb"
        gdb.write_text("#!/bin/sh\necho 'GNU gdb (GDB) 1.2'\n")
        gdb.chmod(0o755)
        cli = self.root / "rocjitsu"
        cli.write_text(f"#!/bin/sh\ncat {FIXTURES / 'version.txt'}\n")
        cli.chmod(0o755)
        args = argparse.Namespace(
            profile="mi350x",
            rocm_path=self.root,
            gdb=None,
            rocjitsu=cli,
            gdb_test_timeout=180,
            note="why",
        )
        environment = runner.describe_environment(args, None, build)
        self.assertEqual(environment["gdb_version"], "GNU gdb (GDB) 1.2")
        self.assertEqual(environment["rocjitsu_commit"], "4cf052f69c0")
        self.assertEqual(environment["arch"], "gfx950")
        self.assertEqual(environment["note"], "why")
        other = self.root / "other-gdb"
        other.write_text("#!/bin/sh\necho 'GNU gdb (GDB) 9.9'\n")
        other.chmod(0o755)
        args.gdb = other
        self.assertEqual(
            runner.describe_environment(args, None, build)["gdb_version"],
            "GNU gdb (GDB) 9.9",
        )


class JobWrapperTest(TempDirTestCase):
    """Run the generated wrapper with a stand-in rocjitsu and runtest."""

    def setUp(self):
        super().setUp()
        self.jobs = self.root / "jobs"
        self.jobs.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        cli = self.bin / "rocjitsu"
        # With FAKE_PIDS set it leaves a detached daemon and memory keeper
        # behind, as the real launcher does, and records their pids.
        cli.write_text(
            '#!/bin/bash\necho "rocjitsu $*" >&2\n'
            'while [ "$1" != -- ]; do shift; done; shift\n'
            'if [ -n "$FAKE_PIDS" ]; then\n'
            "  setsid sleep 300 >/dev/null 2>&1 & daemon=$!\n"
            "  env -i PATH=\"$PATH\" setsid bash -c 'exec -a rocjitsu-memory sleep \"$0\"' "
            '"$daemon" >/dev/null 2>&1 &\n'
            '  echo "$daemon $!" >> "$FAKE_PIDS"\n'
            "fi\n"
            'exec "$@"\n'
        )
        runtest = self.bin / "runtest"
        runtest.write_text(
            '#!/bin/sh\necho "runtest $* HCC=$HCC_AMDGPU_TARGET HOT=${HSA_HOTSWAP_ENABLE:-}"\n'
            'if [ -n "$FAKE_PIDS" ]; then\n'
            '  setsid sleep 300 >/dev/null 2>&1 & echo "$!" >> "$FAKE_PIDS"\n'
            "fi\n"
            '[ -z "$FAKE_RUNTEST_HANG" ] || sleep 300\n'
            'exit "${FAKE_RUNTEST_STATUS:-0}"\n'
        )
        for tool in (cli, runtest):
            tool.chmod(0o755)

    def write_wrapper(self, profile: str, timeout: int = 60) -> Path:
        args = argparse.Namespace(
            timeout=timeout,
            rocjitsu=self.bin / "rocjitsu",
            profile=profile,
            threads_per_job=4,
            rocm_path=self.root,
        )
        wrapper = self.root / f"wrapper-{timeout}"
        wrapper.write_text(runner.render_job_wrapper(args, self.jobs))
        wrapper.chmod(0o755)
        return wrapper

    def run_wrapper(self, profile: str, exp: str, status: int = 0):
        env = {**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}"}
        env["FAKE_RUNTEST_STATUS"] = str(status)
        done = subprocess.run(
            [
                str(self.write_wrapper(profile)),
                "--status",
                "GDB_PARALLEL=yes",
                f"gdb.rocm/{exp}.exp",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return done, self.jobs / exp

    def test_job_gets_its_own_daemon_and_records_its_exit_status(self):
        done, job = self.run_wrapper("mi350x", "simple")
        self.assertEqual(done.returncode, 0)
        self.assertIn("HCC=gfx950 HOT=", done.stdout)
        self.assertIn(f"GDB_LOCK_DIR={job}/lock", done.stdout)
        self.assertTrue((job / "lock").is_dir())
        self.assertEqual((job / "exit-status").read_text().strip(), "0")
        stderr = (job / "rocjitsu.stderr").read_text()
        self.assertIn("--profile mi350x --cpu-thread-budget 4", stderr)
        self.assertNotIn("--gpus-per-node", stderr)

    def test_multi_gpu_files_get_two_gpus(self):
        _, job = self.run_wrapper("mi350x", "multi-gpu-peer")
        self.assertIn("--gpus-per-node 2", (job / "rocjitsu.stderr").read_text())

    def test_mi450x_disables_hotswap(self):
        done, _ = self.run_wrapper("mi450x", "simple")
        self.assertIn("HCC=gfx1250 HOT=0", done.stdout)

    def test_exit_status_of_failing_runtest_is_kept_and_returned(self):
        done, job = self.run_wrapper("mi350x", "simple", status=1)
        self.assertEqual(done.returncode, 1)
        self.assertEqual((job / "exit-status").read_text().strip(), "1")

    def start_job(self, exp: str, timeout: int = 60, hang: bool = False):
        """Start a job in the background; return its process and its pid file."""
        token = f"tok-{self.root.name}"
        pids = self.root / f"{exp}.pids"
        env = {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "FAKE_PIDS": str(pids),
            runner.RUN_TOKEN_ENV: token,
        }
        if hang:
            env["FAKE_RUNTEST_HANG"] = "1"
        job = subprocess.Popen(
            [str(self.write_wrapper("mi350x", timeout)), f"gdb.rocm/{exp}.exp"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Whatever a failing test leaves running dies with it.
        self.addCleanup(runner.reap_run_leftovers, token, 0.1)
        self.addCleanup(job.wait)
        self.addCleanup(job.kill)
        return job, pids

    def job_pids(self, pids: Path, count: int = 3, wait: bool = True) -> list[int]:
        """The daemon, keeper and debugger stand-ins a job started."""
        deadline = time.monotonic() + 30
        while wait and time.monotonic() < deadline:
            if len(pids.read_text().split() if pids.exists() else []) >= count:
                break
            time.sleep(0.1)
        return [int(pid) for pid in pids.read_text().split()]

    def test_descendants_of_ended_and_timed_out_jobs_are_swept_but_not_a_running_one(
        self,
    ):
        running, running_pids = self.start_job("running", hang=True)
        alive = self.job_pids(running_pids)
        ended, ended_pids = self.start_job("ended")
        timed_out, timed_out_pids = self.start_job("timed-out", timeout=1, hang=True)
        for job, pids, status in (
            (ended, ended_pids, 0),
            (timed_out, timed_out_pids, 124),
        ):
            started = self.job_pids(pids)
            self.assertEqual(job.wait(timeout=60), status)
            # The daemon, keeper and debugger stand-ins are all gone.
            self.assertEqual(len(started), 3)
            self.assertEqual([pid for pid in started if runner.is_running(pid)], [])
        # The job that is still running keeps all of its processes.
        self.assertIsNone(running.poll())
        self.assertTrue(all(runner.is_running(pid) for pid in alive))

    def test_job_without_exp_argument_is_rejected(self):
        wrapper = self.write_wrapper("mi350x")
        done = subprocess.run([str(wrapper), "--status"], capture_output=True)
        self.assertEqual(done.returncode, 2)


class JobExitStatusTest(TempDirTestCase):
    def status_of(self, content: str | None) -> bool:
        job = self.root / "job"
        job.mkdir(exist_ok=True)
        status = job / "exit-status"
        status.unlink(missing_ok=True)
        if content is not None:
            status.write_text(content)
        return runner.job_ended_normally(job)

    def test_runtest_exit_codes_0_1_and_2_are_normal(self):
        # 2 is an error in an .exp file, which is recorded in the summary.
        for content in ("0\n", "1\n", "2\n"):
            with self.subTest(status=content):
                self.assertTrue(self.status_of(content))

    def test_timeout_kill_or_missing_status_is_not_normal(self):
        for content in ("124\n", "137\n", "143\n", "130\n", "127\n", "", None):
            with self.subTest(status=content):
                self.assertFalse(self.status_of(content))


@unittest.skipUnless(Path("/proc/self/environ").exists(), "needs /proc")
class ReapTest(TempDirTestCase):
    def spawn(self, argv: list[str], **env: str) -> subprocess.Popen:
        process = subprocess.Popen(
            argv, env={**os.environ, **env}, start_new_session=True
        )
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def reap(self, marker: str) -> list[str]:
        return runner.reap_run_leftovers(marker, patience=0.2)

    def test_processes_carrying_the_run_token_are_killed(self):
        token = "test-token-7"
        marked = self.spawn(["sleep", "60"], **{runner.RUN_TOKEN_ENV: token})
        other_run = self.spawn(["sleep", "60"], **{runner.RUN_TOKEN_ENV: "other"})
        unrelated = self.spawn(["sleep", "60"])
        leftovers = self.reap(token)
        self.assertEqual(leftovers, ["sleep"])
        marked.wait(timeout=10)
        self.assertIsNotNone(marked.returncode)
        self.assertIsNone(other_run.poll())
        self.assertIsNone(unrelated.poll())

    def test_keepers_are_killed_only_with_their_marked_owner(self):
        daemon = self.spawn(["sleep", "60"], **{runner.RUN_TOKEN_ENV: "tok"})
        other_run = self.spawn(["sleep", "60"], **{runner.RUN_TOKEN_ENV: "tok2"})
        keeper = self.keeper(daemon.pid)
        # The owner is alive, but it belongs to another run.
        of_other_run = self.keeper(other_run.pid)
        # Nothing alive carries the marker of this owner pid: it may be reused.
        stale = self.keeper(2999993)
        self.assertEqual(self.reap("tok:job"), [])
        self.assertEqual(sorted(self.reap("tok")), ["rocjitsu-memory", "sleep"])
        keeper.wait(timeout=10)
        for survivor in (other_run, of_other_run, stale):
            self.assertIsNone(survivor.poll())

    def keeper(self, owner: int) -> subprocess.Popen:
        return self.spawn(["bash", "-c", f"exec -a rocjitsu-memory sleep {owner}"])

    def test_nothing_left_behind_means_nothing_reported(self):
        self.assertEqual(self.reap("quiet-token"), [])

    def test_a_jobs_marker_reaches_only_that_job(self):
        first = self.spawn(["sleep", "60"], **{runner.RUN_TOKEN_ENV: "tok:first"})
        # Job names are prefixes of each other: simple, simple-outside-debugger.
        longer = self.spawn(
            ["sleep", "60"], **{runner.RUN_TOKEN_ENV: "tok:first-extra"}
        )
        second = self.spawn(["sleep", "60"], **{runner.RUN_TOKEN_ENV: "tok:second"})
        self.assertEqual(self.reap("tok:first"), ["sleep"])
        first.wait(timeout=10)
        self.assertIsNone(longer.poll())
        self.assertIsNone(second.poll())
        # The run's own marker covers every job of the run.
        self.assertEqual(self.reap("tok"), ["sleep", "sleep"])
        longer.wait(timeout=10)
        second.wait(timeout=10)


class MainTestCase(TempDirTestCase):
    def run_main(self, *argv: str) -> tuple[int, str]:
        output = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["run_rocgdb_official.py", *argv]),
            contextlib.redirect_stdout(output),
        ):
            return runner.main(), output.getvalue()

    def runner_output(self, name: str, **statuses: str | None) -> Path:
        """A runner output dir: every job ran; those with a status wrote a gdb.sum."""
        out = self.root / name
        (out / "jobs").mkdir(parents=True)
        (out / runner.SELECTION_FILE).write_text(
            json.dumps([f"{e}.exp" for e in statuses])
        )
        for exp, status in statuses.items():
            (out / "jobs" / exp).mkdir()
            if status is not None:
                (out / "tests" / exp).mkdir(parents=True)
                (out / "tests" / exp / "gdb.sum").write_text(
                    f"Running /x/gdb.rocm/{exp}.exp ...\nPASS: gdb.rocm/{exp}.exp: ok\n"
                    "=== gdb Summary ===\n"
                )
                (out / "jobs" / exp / "exit-status").write_text(status)
        return out


class MainFromResultsTest(MainTestCase):
    def summarize(self, name: str, *extra: str) -> tuple[int, str]:
        return self.run_main(
            "--from-results",
            str(FIXTURES / "combined.gdb.sum"),
            "--rocjitsu",
            str(self.root / "none"),
            "--output",
            str(self.root / name),
            *extra,
        )

    def test_report_lists_new_fixed_and_flaky_and_exits_nonzero(self):
        status, report = self.summarize(
            "report", "--baseline", str(FIXTURES / "baseline.json")
        )
        self.assertEqual(status, 1)
        self.assertIn("NEW    alpha.exp: FAIL: brand new", report)
        self.assertIn("FIXED  gamma.exp: FAIL: was fixed", report)
        self.assertEqual(
            report.count(
                "flaky cases that failed (tolerated): beta.exp: timing sensitive"
            ),
            1,
        )
        summary = json.loads((self.root / "report" / "summary.json").read_text())
        self.assertEqual(summary["flaky_failed"], {"beta.exp": ["timing sensitive"]})
        self.assertEqual(summary["tests"]["alpha.exp"]["counts"]["FAIL"], 3)

    def test_clean_run_exits_zero(self):
        written = self.root / "written.json"
        self.assertEqual(
            self.summarize(
                "write", "--tests", "alpha", "beta", "gamma",
                "--write-baseline", str(written),
            )[0],
            0,
        )  # fmt: skip
        status, report = self.summarize("again", "--baseline", str(written))
        self.assertEqual(status, 0)
        self.assertNotRegex(report, r"(?m)^(NEW|FIXED|INCOMPLETE)")

    def test_write_baseline_keeps_flaky_and_leaves_flaky_cases_out(self):
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        status, _ = self.summarize(
            "write",
            "--tests",
            "alpha",
            "beta",
            "gamma",
            "--write-baseline",
            str(target),
        )
        self.assertEqual(status, 0)
        written = json.loads(target.read_text())
        self.assertEqual(written["flaky"], baseline()["flaky"])
        self.assertEqual(
            written["non_pass"]["beta.exp"], {"ERROR": ["breakpoints not deleted"]}
        )
        self.assertIn("delta.exp", written["non_pass"])
        self.assertEqual(list(written), ["environment", "flaky", "non_pass"])

    def test_partial_rewrite_replaces_only_the_files_it_ran(self):
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        status, _ = self.summarize(
            "partial", "--tests", "gamma.exp", "--write-baseline", str(target)
        )
        self.assertEqual(status, 0)
        written = json.loads(target.read_text())
        original = baseline()
        self.assertEqual(written["environment"], original["environment"])
        self.assertEqual(written["flaky"], original["flaky"])
        self.assertEqual(
            written["non_pass"]["alpha.exp"], original["non_pass"]["alpha.exp"]
        )
        self.assertEqual(
            written["non_pass"]["delta.exp"], original["non_pass"]["delta.exp"]
        )
        self.assertEqual(
            written["non_pass"]["gamma.exp"], {"UNRESOLVED": ["changes status"]}
        )

    def test_baseline_without_flaky_section_is_written_without_one(self):
        target = self.root / "fresh.json"
        self.summarize(
            "fresh",
            "--tests",
            "alpha",
            "beta",
            "gamma",
            "--write-baseline",
            str(target),
        )
        self.assertNotIn("flaky", json.loads(target.read_text()))

    def test_incomplete_results_are_not_written_as_a_baseline(self):
        target = self.root / "killed.json"
        status, _ = self.run_main(
            "--from-results",
            str(FIXTURES / "killed.gdb.sum"),
            "--tests",
            "alpha",
            "--output",
            str(self.root / "killed"),
            "--write-baseline",
            str(target),
        )
        self.assertEqual(status, 1)
        self.assertFalse(target.exists())

    def assert_rejected_and_baseline_untouched(self, name: str, *argv: str):
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        before = target.read_text()
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            self.run_main(
                "--from-results", *argv,
                "--output", str(self.root / name),
                "--write-baseline", str(target),
            )  # fmt: skip
        self.assertEqual(raised.exception.code, 2)
        self.assertFalse((self.root / name).exists())
        self.assertEqual(target.read_text(), before)
        return stderr.getvalue()

    def test_missing_path_and_empty_results_are_rejected_before_output_is_created(self):
        empty = self.root / "empty"
        empty.mkdir()
        self.assertIn(
            "missing:",
            self.assert_rejected_and_baseline_untouched("a", str(self.root / "none")),
        )
        self.assertIn(
            "no gdb.rocm results",
            self.assert_rejected_and_baseline_untouched("b", str(empty)),
        )
        self.assertIn(
            "no gdb.rocm results",
            self.assert_rejected_and_baseline_untouched(
                "c", str(FIXTURES / "combined.gdb.sum"), "--tests", "nothing.exp"
            ),
        )

    def test_requested_file_without_results_is_incomplete(self):
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        before = target.read_text()
        status, report = self.summarize(
            "absent", "--tests", "alpha", "nothing", "--write-baseline", str(target)
        )
        self.assertEqual(status, 1)
        self.assertRegex(report, r"(?m)^INCOMPLETE  nothing\.exp")
        self.assertEqual(target.read_text(), before)

    def test_runner_output_directory_honours_its_job_exit_statuses(self):
        for status, expected in (("1", 0), ("124", 1)):
            with self.subTest(status=status):
                out = self.runner_output(f"run-{status}", gamma=status)
                for source in (out, out / "tests", out / "tests/gamma/gdb.sum"):
                    code, report = self.run_main(
                        "--from-results",
                        str(source),
                        "--output",
                        str(self.root / f"o{status}-{source.name}"),
                    )
                    self.assertEqual(code, expected, source)
                    self.assertEqual("INCOMPLETE  gamma.exp" in report, bool(expected))

    def test_job_that_never_wrote_a_summary_is_incomplete_and_blocks_a_baseline(self):
        out = self.runner_output("run", gamma="1", alpha=None)
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        before = target.read_text()
        code, report = self.run_main(
            "--from-results", str(out), "--output", str(self.root / "o"),
            "--write-baseline", str(target),
        )  # fmt: skip
        self.assertEqual(code, 1)
        self.assertRegex(report, r"(?m)^INCOMPLETE  alpha\.exp")
        self.assertEqual(target.read_text(), before)

    def test_killed_runner_gdb_sum_cannot_rewrite_a_baseline(self):
        out = self.runner_output("run", gamma="124")
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        before = target.read_text()
        code, _ = self.run_main(
            "--from-results", str(out / "tests/gamma/gdb.sum"), "--tests", "gamma",
            "--output", str(self.root / "o"), "--write-baseline", str(target),
        )  # fmt: skip
        self.assertEqual(code, 1)
        self.assertEqual(target.read_text(), before)

    def test_relative_path_into_runner_output_honours_the_job_status(self):
        out = self.runner_output("run", gamma="124")
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        before = target.read_text()
        previous = os.getcwd()
        self.addCleanup(os.chdir, previous)
        os.chdir(out / "tests")
        code, report = self.run_main(
            "--from-results", "gamma/gdb.sum", "--tests", "gamma",
            "--output", str(self.root / "o"), "--write-baseline", str(target),
        )  # fmt: skip
        self.assertEqual(code, 1)
        self.assertRegex(report, r"(?m)^INCOMPLETE  gamma\.exp")
        self.assertEqual(target.read_text(), before)

    def test_write_baseline_from_a_single_gdb_sum_needs_tests(self):
        message = self.assert_rejected_and_baseline_untouched(
            "d", str(FIXTURES / "combined.gdb.sum")
        )
        self.assertIn("--write-baseline from a single gdb.sum needs --tests", message)

    def test_runner_options_are_not_abbreviated(self):
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        before = target.read_bytes()
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            self.run_main(
                "--from-res", str(FIXTURES / "combined.gdb.sum"),
                "--tests", "alpha", "beta", "gamma",
                "--write-base", str(target), "--output", str(self.root / "o"),
            )  # fmt: skip
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("unrecognized arguments", stderr.getvalue())
        self.assertFalse((self.root / "o").exists())
        self.assertEqual(target.read_bytes(), before)

    def test_missing_explicit_baseline_is_a_usage_error(self):
        with self.assertRaises(SystemExit) as raised:
            self.summarize("nobase", "--baseline", str(self.root / "absent.json"))
        self.assertEqual(raised.exception.code, 2)


class FakeBuildTestCase(MainTestCase):
    """A fake ROCgdb checkout and configured testsuite build dir, side by side."""

    def setUp(self):
        super().setUp()
        self.suite = self.root / "rocgdb"
        self.exp_dir = self.suite / "gdb/testsuite/gdb.rocm"
        self.exp_dir.mkdir(parents=True)
        for name in ("alpha", "beta", "gamma"):
            (self.exp_dir / f"{name}.exp").touch()
        self.build = self.root / "build/gdb/testsuite"
        self.build.mkdir(parents=True)
        (self.build / "Makefile").write_text("all:\n")
        (self.build / "config.status").write_text("#!/bin/sh\n")
        (self.build / "site.exp").write_text(
            f"set tool gdb\nset srcdir {self.suite}/gdb/testsuite\n"
            "## All variables above are generated by configure. Do Not Edit ##\n"
            "set gdb_test_timeout 99\n"
        )

    def args(self, **overrides) -> argparse.Namespace:
        values = dict(tests=None, expect_tests=None, from_results=None)
        return argparse.Namespace(**{**values, **overrides})


class ImportWithCheckoutTest(FakeBuildTestCase):
    def test_runner_output_is_judged_by_its_own_selection_not_the_checkout(self):
        # The run selected alpha only; the checkout also holds beta and gamma.
        out = self.runner_output("run", alpha="0")
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        code, report = self.run_main(
            "--from-results", str(out), "--testsuite-build", str(self.build),
            "--output", str(self.root / "o"), "--write-baseline", str(target),
        )  # fmt: skip
        self.assertEqual(code, 0)
        self.assertNotIn("INCOMPLETE", report)
        # A partial update: alpha passed; the files the run did not select stay.
        written, original = json.loads(target.read_text()), baseline()
        self.assertEqual(
            written["non_pass"],
            {exp: original["non_pass"][exp] for exp in ("delta.exp", "gamma.exp")},
        )
        self.assertEqual(written["environment"], original["environment"])
        self.assertEqual(written["flaky"], original["flaky"])

    def test_runner_output_without_a_known_checkout_is_a_partial_update(self):
        out = self.runner_output("run", alpha="0")
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        code, _ = self.run_main(
            "--from-results", str(out), "--output", str(self.root / "o"),
            "--write-baseline", str(target),
        )  # fmt: skip
        self.assertEqual(code, 0)
        written, original = json.loads(target.read_text()), baseline()
        self.assertEqual(
            written["non_pass"],
            {exp: original["non_pass"][exp] for exp in ("delta.exp", "gamma.exp")},
        )
        self.assertEqual(written["environment"], original["environment"])
        self.assertEqual(written["flaky"], original["flaky"])

    def test_runner_output_of_the_whole_checkout_replaces_the_baseline(self):
        out = self.runner_output("run", alpha="0", beta="0", gamma="0")
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        code, _ = self.run_main(
            "--from-results", str(out), "--testsuite-build", str(self.build),
            "--output", str(self.root / "o"), "--write-baseline", str(target),
        )  # fmt: skip
        self.assertEqual(code, 0)
        written = json.loads(target.read_text())
        # delta.exp is not in the checkout, so a full rewrite drops it.
        self.assertEqual(written["non_pass"], {})
        self.assertIn("testsuite_commit", written["environment"])

    def test_manual_results_tree_is_judged_by_the_checkout(self):
        tree = self.root / "manual"
        for exp in ("alpha", "beta"):
            (tree / exp).mkdir(parents=True)
            (tree / exp / "gdb.sum").write_text(
                f"Running /x/gdb.rocm/{exp}.exp ...\nPASS: gdb.rocm/{exp}.exp: ok\n"
                "=== gdb Summary ===\n"
            )
        target = self.root / "baseline.json"
        shutil.copy(FIXTURES / "baseline.json", target)
        before = target.read_bytes()
        code, report = self.run_main(
            "--from-results", str(tree), "--testsuite-build", str(self.build),
            "--output", str(self.root / "o"), "--write-baseline", str(target),
        )  # fmt: skip
        # The checkout has gamma.exp too, which the tree lacks.
        self.assertEqual(code, 1)
        self.assertRegex(report, r"(?m)^INCOMPLETE  gamma\.exp")
        self.assertEqual(target.read_bytes(), before)


class SelectTestsTest(FakeBuildTestCase):
    def test_suite_is_found_from_the_build_dir(self):
        self.assertEqual(runner.suite_from_build(self.build), self.suite)
        (self.build / "site.exp").write_text("set tool gdb\n")
        self.assertIsNone(runner.suite_from_build(self.build))

    def test_trailing_whitespace_in_site_exp_is_tolerated(self):
        (self.build / "site.exp").write_text(
            f"set srcdir   {self.suite}/gdb/testsuite \t \nset tool gdb\n"
        )
        self.assertEqual(runner.suite_from_build(self.build), self.suite)

    def test_all_files_by_default_and_suffix_added_to_names(self):
        self.assertEqual(
            runner.select_tests(self.args(), self.suite),
            ["alpha.exp", "beta.exp", "gamma.exp"],
        )
        self.assertEqual(
            runner.select_tests(self.args(tests=["gamma", "alpha.exp"]), self.suite),
            ["alpha.exp", "gamma.exp"],
        )

    def assert_rejected(self, args: argparse.Namespace, suite, message: str):
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            runner.select_tests(args, suite)
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(message, stderr.getvalue())

    def test_unknown_names_and_count_mismatch_are_rejected(self):
        self.assert_rejected(
            self.args(tests=["alpha", "nope", "nada.exp"]),
            self.suite,
            "nada.exp, nope.exp",
        )
        self.assert_rejected(
            self.args(expect_tests=4), self.suite, "expected 4 gdb.rocm files, found 3"
        )
        self.assertEqual(
            len(runner.select_tests(self.args(expect_tests=3), self.suite)), 3
        )

    def test_checkout_without_tests_or_without_a_known_location_is_rejected(self):
        empty = self.root / "empty"
        (empty / "gdb/testsuite/gdb.rocm").mkdir(parents=True)
        self.assert_rejected(self.args(), empty, "no gdb.rocm .exp files")
        self.assert_rejected(self.args(), None, "pass --rocgdb-suite")

    def test_summarizing_needs_no_checkout(self):
        results = self.args(from_results=Path("gdb.sum"), tests=["alpha"])
        self.assertEqual(runner.select_tests(results, None), ["alpha.exp"])


class PrepareTestsuiteTest(FakeBuildTestCase):
    def test_copy_is_a_sibling_with_the_timeout_appended(self):
        before = (self.build / "site.exp").read_text()
        copy = runner.prepare_testsuite(self.build, 321)
        self.addCleanup(shutil.rmtree, copy)
        self.assertEqual(copy.parent, self.build.parent)
        self.assertEqual(
            sorted(path.name for path in copy.iterdir()),
            ["Makefile", "config.status", "site.exp"],
        )
        self.assertEqual(
            (copy / "site.exp").read_text(), before + "\nset gdb_test_timeout 321\n"
        )
        self.assertEqual((self.build / "site.exp").read_text(), before)
        self.assertEqual((copy / "Makefile").read_text(), "all:\n")

    def test_copy_is_removed_when_a_step_fails_or_sigterm_lands_inside(self):
        for failure in (OSError("disk full"), SystemExit(143)):
            with self.subTest(failure=failure):
                with (
                    mock.patch.object(runner.shutil, "copy2", side_effect=failure),
                    self.assertRaises(type(failure)),
                ):
                    runner.prepare_testsuite(self.build, 1)
                self.assertEqual(
                    sorted(path.name for path in self.build.parent.iterdir()),
                    ["testsuite"],
                )

    def test_a_copy_that_already_exists_is_not_removed(self):
        existing = self.build.with_name(f"testsuite.rocjitsu-{os.getpid()}")
        existing.mkdir()
        with self.assertRaises(FileExistsError):
            runner.prepare_testsuite(self.build, 1)
        self.assertTrue(existing.is_dir())


class RunMakeTest(FakeBuildTestCase):
    def run_make(self, make: mock.Mock, should_stop, **overrides) -> mock.Mock:
        args = argparse.Namespace(**{"jobs": 7, "gdb": None, **overrides})
        with (
            mock.patch.object(runner.subprocess, "Popen", return_value=make) as popen,
            mock.patch.object(runner.os, "killpg") as killpg,
        ):
            interrupted = runner.run_make(
                args,
                "tok",
                self.build,
                Path("/w/wrapper"),
                ["a.exp", "b.exp"],
                self.root / "make.log",
                should_stop,
            )
        self.killpg = killpg
        self.interrupted = interrupted
        return popen

    def test_command_line_and_environment(self):
        make = mock.Mock(pid=4242, **{"wait.return_value": 0, "poll.return_value": 0})
        popen = self.run_make(make, lambda: False, gdb=Path("/some/gdb"))
        command = popen.call_args.args[0]
        self.assertEqual(command[:5], ["make", "-C", str(self.build), "-j7", "check"])
        self.assertIn("FORCE_PARALLEL=1", command)
        self.assertIn(f"abs_builddir={self.build}", command)
        self.assertIn("RUNTEST=/w/wrapper", command)
        self.assertIn(
            "RUNTESTFLAGS=CC_FOR_TARGET=gcc CXX_FOR_TARGET=g++ GDB=/some/gdb", command
        )
        self.assertIn("TESTS=gdb.rocm/a.exp gdb.rocm/b.exp", command)
        kwargs = popen.call_args.kwargs
        self.assertEqual(kwargs["env"][runner.RUN_TOKEN_ENV], "tok")
        self.assertTrue(kwargs["start_new_session"])
        self.killpg.assert_not_called()

    def test_gdb_path_with_a_shell_metacharacter_reaches_make_as_one_word(self):
        make = mock.Mock(pid=1, **{"wait.return_value": 0, "poll.return_value": 0})
        gdb = self.root / "Ian's-gdb"
        command = self.run_make(make, lambda: False, gdb=gdb).call_args.args[0]
        flags = next(c for c in command if c.startswith("RUNTESTFLAGS="))
        self.assertIn(f"GDB={gdb}", shlex.split(flags.removeprefix("RUNTESTFLAGS=")))

    def test_gdb_flag_is_omitted_by_default(self):
        make = mock.Mock(pid=1, **{"wait.return_value": 0, "poll.return_value": 0})
        command = self.run_make(make, lambda: False).call_args.args[0]
        self.assertIn("RUNTESTFLAGS=CC_FOR_TARGET=gcc CXX_FOR_TARGET=g++", command)

    def test_stop_request_terminates_make_and_then_kills_it(self):
        timeout = subprocess.TimeoutExpired("make", 10)
        # Polling times out, then make ignores SIGTERM for the grace period.
        make = mock.Mock(pid=4242, **{"poll.return_value": None})
        make.wait.side_effect = [timeout, timeout, 0]
        self.run_make(make, lambda: True)
        self.assertTrue(self.interrupted)
        self.assertEqual(
            [call.args for call in self.killpg.call_args_list],
            [(4242, runner.signal.SIGTERM), (4242, runner.signal.SIGKILL)],
        )

    def test_make_that_exits_before_the_stop_decision_was_not_interrupted(self):
        # The poll timed out, then make exited while should_stop() ran.
        make = mock.Mock(pid=4242, **{"poll.return_value": 0})
        make.wait.side_effect = subprocess.TimeoutExpired("make", 10)
        self.run_make(make, lambda: True)
        self.assertFalse(self.interrupted)
        self.killpg.assert_not_called()

    def test_make_that_finishes_by_itself_was_not_interrupted(self):
        make = mock.Mock(pid=1, **{"wait.return_value": 0, "poll.return_value": 0})
        self.run_make(make, lambda: True)
        self.assertFalse(self.interrupted)


class RunModeTest(FakeBuildTestCase):
    """main() in run mode, with `make check` replaced by files written the way jobs do."""

    def setUp(self):
        super().setUp()
        self.output = self.root / "out"
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.cli = self.root / "rocjitsu"
        self.cli.write_text("#!/bin/sh\n")
        self.cli.chmod(0o755)
        self.baseline = self.root / "baseline.json"
        self.baseline.write_text(
            json.dumps(
                {"environment": {}, "non_pass": {"alpha.exp": {"FAIL": ["known"]}}}
            )
        )
        self.signal_calls: list = []
        self.copies_seen: list[Path] = []
        for patcher in (
            mock.patch.object(runner.shutil, "which", return_value="/bin/true"),
            mock.patch.object(
                runner.signal, "signal", lambda *call: self.signal_calls.append(call)
            ),
            mock.patch.object(
                runner.tempfile, "mkdtemp", return_value=str(self.scratch)
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def job(self, make_args, exp: str, body: str | None, status: str | None = "1"):
        """Write what a job leaves behind: gdb.sum/gdb.log and its exit-status."""
        testsuite, log = make_args[2], make_args[5]
        if body is not None:
            out = testsuite / "outputs/gdb.rocm" / exp
            out.mkdir(parents=True)
            (out / "gdb.sum").write_text(
                f"Running /x/gdb.rocm/{exp}.exp ...\n{body}\n"
                + "\t\t=== gdb Summary ===\n"
            )
            (out / "gdb.log").write_text("log\n")
        job_dir = log.parent / "jobs" / exp
        job_dir.mkdir(parents=True, exist_ok=True)
        if status is not None:
            (job_dir / "exit-status").write_text(status)

    def run_with(self, fake_make, *extra: str) -> tuple[int, str]:
        def run_make(*make_args):
            self.copies_seen.append(make_args[2])
            self.assertTrue(make_args[2].is_dir())
            self.assertTrue(self.signal_calls, "SIGTERM handler comes first")
            return bool(fake_make(make_args))

        with mock.patch.object(runner, "run_make", run_make):
            return self.run_main(
                "--testsuite-build",
                str(self.build),
                "--rocjitsu",
                str(self.cli),
                "--rocm-path",
                str(self.root),
                "--baseline",
                str(self.baseline),
                "--output",
                str(self.output),
                *extra,
            )

    def assert_cleaned_up_copy(self):
        self.assertEqual(
            sorted(path.name for path in self.build.parent.iterdir()), ["testsuite"]
        )

    def assert_cleaned_up(self):
        self.assert_cleaned_up_copy()
        self.assertFalse(self.scratch.exists())

    def test_finished_and_killed_jobs(self):
        def make(args):
            self.job(
                args,
                "alpha",
                "PASS: gdb.rocm/alpha.exp: ok\nFAIL: gdb.rocm/alpha.exp: known (timeout)",
            )
            # DejaGnu printed its summary, but `timeout` had killed the job.
            self.job(args, "beta", "PASS: gdb.rocm/beta.exp: ok", status="124")
            # Nothing was written at all.
            self.job(args, "gamma", None, status=None)

        status, report = self.run_with(make)
        self.assertEqual(status, 1)
        self.assertIn("3 file(s) on mi350x (gfx950) with 8 jobs", report)
        self.assertRegex(report, r"(?m)^INCOMPLETE  beta\.exp")
        self.assertRegex(report, r"(?m)^INCOMPLETE  gamma\.exp")
        self.assertNotRegex(report, r"(?m)^(NEW|INCOMPLETE  alpha)")
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(summary["incomplete"], ["beta.exp", "gamma.exp"])
        self.assertFalse(summary["stopped_early"])
        self.assertEqual((self.output / "tests/alpha/gdb.sum").exists(), True)
        self.assertEqual((self.output / "tests/beta/gdb.log").read_text(), "log\n")
        self.assertFalse((self.output / "tests/gamma").exists())
        self.assert_cleaned_up()

    def test_clean_run_exits_zero_and_selects_tests(self):
        def make(args):
            self.assertEqual(args[4], ["beta.exp"])
            self.job(args, "beta", "PASS: gdb.rocm/beta.exp: ok")

        status, report = self.run_with(make, "--tests", "beta")
        self.assertEqual(status, 0)
        self.assertIn("1/1 files finished", report)
        self.assert_cleaned_up()

    def test_stop_after_failure_stops_on_the_first_new_entry(self):
        stops = []

        def make(args):
            should_stop = args[6]
            self.job(args, "alpha", "FAIL: gdb.rocm/alpha.exp: fresh")
            stops.append(should_stop())
            if not stops[-1]:
                self.job(args, "beta", "PASS: gdb.rocm/beta.exp: ok")
            return stops[-1]

        status, report = self.run_with(make, "--stop-after-failure")
        self.assertEqual((status, stops), (1, [True]))
        self.assertIn("NEW    alpha.exp: FAIL: fresh", report)
        # Files that never ran are not INCOMPLETE when the run was cut short.
        self.assertNotIn("INCOMPLETE", report)
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertTrue(summary["stopped_early"])
        self.assert_cleaned_up()

    def test_without_the_flag_a_new_entry_does_not_stop_the_run(self):
        stops = []

        def make(args):
            self.job(args, "alpha", "FAIL: gdb.rocm/alpha.exp: fresh")
            stops.append(args[6]())

        self.run_with(make, "--tests", "alpha")
        self.assertEqual(stops, [False])

    def test_stop_after_failure_ignores_known_entries(self):
        stops = []

        def make(args):
            self.job(args, "alpha", "FAIL: gdb.rocm/alpha.exp: known")
            stops.append(args[6]())

        self.run_with(make, "--stop-after-failure", "--tests", "alpha")
        self.assertEqual(stops, [False])

    def test_copy_and_scratch_are_removed_when_make_fails(self):
        def make(args):
            raise RuntimeError("make blew up")

        with self.assertRaisesRegex(RuntimeError, "blew up"):
            self.run_with(make)
        self.assert_cleaned_up()

    def test_copy_is_removed_when_terminated_before_make_starts(self):
        started = []
        with (
            mock.patch.object(runner.tempfile, "mkdtemp", side_effect=SystemExit(143)),
            self.assertRaises(SystemExit) as raised,
        ):
            self.run_with(started.append)
        self.assertEqual((raised.exception.code, started), (143, []))
        self.assertEqual(
            sorted(path.name for path in self.build.parent.iterdir()), ["testsuite"]
        )

    def killed_job_with_a_new_failure(self, status: str | None):
        """A job that wrote a NEW failure and a summary but did not end by itself."""
        self.output = self.root / f"out-{status}"
        stops = []

        def make(args):
            self.job(args, "alpha", "FAIL: gdb.rocm/alpha.exp: fresh", status=status)
            stops.append(args[6]())

        code, report = self.run_with(make, "--stop-after-failure", "--tests", "alpha")
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual((code, stops, summary["stopped_early"]), (1, [False], False))
        self.assertRegex(report, r"(?m)^INCOMPLETE  alpha\.exp")
        self.assertNotRegex(report, r"(?m)^NEW ")
        self.assertEqual(summary["incomplete"], ["alpha.exp"])

    def test_job_killed_by_timeout_never_gives_a_green_run(self):
        self.killed_job_with_a_new_failure("124")

    def test_job_without_exit_status_never_gives_a_green_run(self):
        self.killed_job_with_a_new_failure(None)

    def test_cli_bounds_are_checked_before_anything_is_set_up(self):
        for flag, value in (
            ("--jobs", "0"),
            ("--timeout", "0"),
            ("--gdb-test-timeout", "0"),
            ("--threads-per-job", "-1"),
        ):
            with self.subTest(flag=flag):
                stderr = io.StringIO()
                with (
                    contextlib.redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as raised,
                ):
                    self.run_with(lambda args: None, flag, value)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("must be at least", stderr.getvalue())
        self.assertFalse(self.output.exists())
        self.assert_cleaned_up_copy()

    def test_zero_threads_per_job_is_allowed(self):
        def make(args):
            self.job(args, "alpha", "PASS: gdb.rocm/alpha.exp: ok")

        self.run_with(make, "--threads-per-job", "0", "--tests", "alpha")
        self.assertTrue((self.output / "summary.json").exists())

    def test_gdb_must_be_an_executable_file(self):
        for gdb in (self.root / "no-gdb", self.root):
            with self.subTest(gdb=gdb), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    self.run_with(lambda args: None, "--gdb", str(gdb))
                self.assertEqual(raised.exception.code, 2)
        self.assertFalse(self.output.exists())
        self.assert_cleaned_up_copy()

    def test_gdb_path_with_whitespace_is_rejected(self):
        gdb = self.root / "dir with space" / "gdb"
        gdb.parent.mkdir()
        gdb.write_text("#!/bin/sh\n")
        gdb.chmod(0o755)
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            self.run_with(lambda args: None, "--gdb", str(gdb))
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("cannot run a path with whitespace", stderr.getvalue())
        self.assertFalse(self.output.exists())

    def test_build_dir_must_have_all_its_files_before_any_setup(self):
        (self.build / "Makefile").unlink()
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            self.run_with(lambda args: None)
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("Makefile, site.exp, config.status", stderr.getvalue())
        self.assertFalse(self.output.exists())
        self.assert_cleaned_up_copy()

    def test_rocgdb_suite_must_be_the_configured_checkout(self):
        other = self.root / "other-rocgdb"
        (other / "gdb/testsuite/gdb.rocm").mkdir(parents=True)
        (other / "gdb/testsuite/gdb.rocm/alpha.exp").touch()
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            self.run_with(lambda args: None, "--rocgdb-suite", str(other))
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("is not the checkout configured", stderr.getvalue())
        self.assertFalse(self.output.exists())

        def make(args):
            self.job(args, "alpha", "PASS: gdb.rocm/alpha.exp: ok")

        # Naming the configured checkout is fine.
        self.run_with(make, "--rocgdb-suite", str(self.suite), "--tests", "alpha")

    def test_whitespace_in_site_exp_does_not_let_another_checkout_through(self):
        (self.build / "site.exp").write_text(
            f"set srcdir {self.suite}/gdb/testsuite  \n"
        )
        other = self.root / "other-rocgdb"
        (other / "gdb/testsuite/gdb.rocm").mkdir(parents=True)
        (other / "gdb/testsuite/gdb.rocm/alpha.exp").touch()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_with(lambda args: None, "--rocgdb-suite", str(other))

    def test_explicit_checkout_that_cannot_be_verified_is_rejected(self):
        (self.build / "site.exp").write_text("set tool gdb\n")
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            self.run_with(lambda args: None, "--rocgdb-suite", str(self.suite))
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("is not the checkout configured", stderr.getvalue())

    def test_files_finished_after_make_exits_do_not_make_the_run_stopped(self):
        def make(args):
            # Seen only by the final collection, after make has exited.
            self.job(args, "alpha", "FAIL: gdb.rocm/alpha.exp: fresh")
            self.job(args, "gamma", "PASS: gdb.rocm/gamma.exp: ok", status="124")

        code, report = self.run_with(
            make, "--stop-after-failure", "--tests", "alpha", "gamma"
        )
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual((code, summary["stopped_early"]), (1, False))
        self.assertEqual(summary["incomplete"], ["gamma.exp"])
        self.assertRegex(report, r"(?m)^INCOMPLETE  gamma\.exp")

    def import_with_baseline(self) -> tuple[int, bytes, bytes]:
        """Import self.output with --write-baseline; return status and baseline."""
        before = self.baseline.read_bytes()
        code, _ = self.run_main(
            "--from-results", str(self.output), "--output", str(self.root / "import"),
            "--write-baseline", str(self.baseline),
        )  # fmt: skip
        return code, before, self.baseline.read_bytes()

    def test_importing_a_stopped_run_cannot_rewrite_the_baseline(self):
        self.baseline.write_text(
            json.dumps({"environment": {}, "non_pass": {"gamma.exp": {"FAIL": ["x"]}}})
        )

        def make(args):
            self.job(args, "alpha", "FAIL: gdb.rocm/alpha.exp: fresh")
            return args[6]()

        self.run_with(make, "--stop-after-failure")
        # beta and gamma were selected but never started: no job directory.
        code, before, after = self.import_with_baseline()
        self.assertEqual((code, after), (1, before))

    def test_importing_a_sigtermed_run_cannot_rewrite_the_baseline(self):
        def make(args):
            # DejaGnu traps SIGTERM and still writes its summary.
            for exp in ("alpha", "beta", "gamma"):
                self.job(args, exp, f"PASS: gdb.rocm/{exp}.exp: ok", status="143")
            raise SystemExit(143)

        with self.assertRaises(SystemExit):
            self.run_with(make)
        self.assertFalse((self.output / "summary.json").exists())
        code, before, after = self.import_with_baseline()
        self.assertEqual((code, after), (1, before))

    def test_stopped_run_never_rewrites_the_baseline(self):
        self.baseline.write_text(
            json.dumps(
                {
                    "environment": {},
                    "non_pass": {
                        "alpha.exp": {"FAIL": ["known"]},
                        "gamma.exp": {"FAIL": ["never runs"]},
                    },
                }
            )
        )
        before = self.baseline.read_bytes()

        def make(args):
            self.job(args, "alpha", "FAIL: gdb.rocm/alpha.exp: fresh")
            return args[6]()

        code, _ = self.run_with(
            make,
            "--stop-after-failure",
            "--tests", "alpha", "gamma",
            "--write-baseline", str(self.baseline),
        )  # fmt: skip
        self.assertEqual(code, 1)
        self.assertEqual(self.baseline.read_bytes(), before)

    def test_write_baseline_refuses_an_incomplete_run(self):
        def make(args):
            self.job(args, "alpha", "PASS: gdb.rocm/alpha.exp: ok")

        target = self.root / "written.json"
        status, _ = self.run_with(make, "--write-baseline", str(target))
        self.assertEqual(status, 1)
        self.assertFalse(target.exists())

    def test_run_mode_validation(self):
        common = ["--output", str(self.output)]
        for argv, message in (
            ([], "--testsuite-build must be"),
            (["--testsuite-build", str(self.root)], "--testsuite-build must be"),
            (
                [
                    "--testsuite-build",
                    str(self.build),
                    "--rocjitsu",
                    str(self.root / "x"),
                ],
                "not an executable file",
            ),
            (
                ["--testsuite-build", str(self.build), "--rocjitsu", str(self.cli)]
                + ["--rocm-path", str(self.root / "no-rocm")],
                "missing:",
            ),
        ):
            with self.subTest(argv=argv):
                stderr = io.StringIO()
                with (
                    contextlib.redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as raised,
                ):
                    self.run_main(*argv, *common)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
        with (
            mock.patch.object(runner.shutil, "which", return_value=None),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            self.run_main(
                "--testsuite-build",
                str(self.build),
                "--rocjitsu",
                str(self.cli),
                "--rocm-path",
                str(self.root),
                *common,
            )


class SigtermDuringCleanupTest(FakeBuildTestCase):
    HELPER = """
import argparse, importlib.util, os, pathlib, subprocess, sys, time
spec = importlib.util.spec_from_file_location("runner", sys.argv[1])
runner = importlib.util.module_from_spec(spec)
sys.modules["runner"] = runner
spec.loader.exec_module(runner)
root, build = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
args = argparse.Namespace(
    stop_after_failure=False, profile="mi350x", jobs=1, timeout=5, threads_per_job=1,
    rocjitsu=root / "rocjitsu", rocm_path=root, gdb=None, gdb_test_timeout=1,
)

def run_make(args, token, *rest):
    # A daemon the job left behind.
    env = {**os.environ, runner.RUN_TOKEN_ENV: token}
    sleeper = subprocess.Popen(["sleep", "60"], env=env, start_new_session=True)
    (root / "sleeper.pid").write_text(str(sleeper.pid))

real_reap = runner.reap_run_leftovers

def slow_reap(token, patience=5.0):
    (root / "teardown").touch()
    time.sleep(2)
    return real_reap(token, 0.2)

runner.run_make, runner.reap_run_leftovers = run_make, slow_reap
(root / "out").mkdir()
runner.run_suite(args, build, ["alpha.exp"], {"environment": {}, "non_pass": {}}, root / "out")
"""

    def test_cleanup_finishes_before_exit_143(self):
        (self.root / "tmp").mkdir()
        helper = subprocess.Popen(
            [
                sys.executable,
                "-c",
                self.HELPER,
                str(SCRIPT),
                str(self.root),
                str(self.build),
            ],
            env={**os.environ, "TMPDIR": str(self.root / "tmp")},
            stdout=subprocess.DEVNULL,
        )
        self.addCleanup(helper.kill)
        deadline = time.monotonic() + 30
        while not (self.root / "teardown").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        helper.terminate()
        self.assertEqual(helper.wait(timeout=30), 143)
        sleeper = int((self.root / "sleeper.pid").read_text())
        self.addCleanup(
            lambda: os.kill(sleeper, 9) if runner.is_running(sleeper) else None
        )
        self.assertFalse(runner.is_running(sleeper))
        self.assertEqual(list((self.root / "tmp").iterdir()), [])
        self.assertEqual(
            sorted(path.name for path in self.build.parent.iterdir()), ["testsuite"]
        )


@unittest.skipUnless(shutil.which("flock"), "needs flock")
class RepeatScriptTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        tools = self.root / "tools"
        tools.mkdir()
        shutil.copy(SCRIPT.with_name("repeat_rocgdb_test.sh"), tools)
        (tools / "run_rocgdb_official.py").write_text(
            "import argparse, os, pathlib, time\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--output')\n"
            "parser.add_argument('--tests', nargs='+')\n"
            "args, _ = parser.parse_known_args()\n"
            "out = pathlib.Path(args.output)\n"
            "out.mkdir(parents=True)\n"
            "time.sleep(float(os.environ.get('FAKE_SLEEP', '0')))\n"
            "(out / 'owner').write_text(os.environ['OWNER'])\n"
            "(out / 'tests').write_text(' '.join(args.tests))\n"
            "if not os.environ.get('FAKE_NO_SUMMARY'):\n"
            "    (out / 'summary.json').write_text('{}')\n"
        )
        self.script = tools / "repeat_rocgdb_test.sh"
        self.out = self.root / "out"

    def repeat(
        self, owner: str, sleep: str = "0", *forwarded: str, env_extra=None, **kwargs
    ):
        env = {**os.environ, "OWNER": owner, "FAKE_SLEEP": sleep, **(env_extra or {})}
        return subprocess.Popen(
            [str(self.script), "1", str(self.out), "a.exp", "--", *forwarded],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **kwargs,
        )

    def test_a_second_run_on_the_same_output_directory_fails_fast(self):
        first = self.repeat("first", sleep="3")
        self.addCleanup(first.kill)
        deadline = time.monotonic() + 30
        while not (self.out / "iter-001").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        second = self.repeat("second")
        _, error = second.communicate(timeout=30)
        self.assertEqual(second.returncode, 2)
        self.assertIn("another repeat_rocgdb_test.sh holds", error)
        first.communicate(timeout=60)
        self.assertEqual(first.returncode, 0)
        # The first run's iteration was not deleted or rewritten by the second.
        self.assertEqual((self.out / "iter-001/owner").read_text(), "first")

    def test_forwarded_output_and_tests_cannot_override_the_scripts_own(self):
        elsewhere = self.root / "elsewhere"
        run = self.repeat(
            "first", "0", "--output", str(elsewhere), "--tests", "other.exp"
        )
        run.communicate(timeout=60)
        self.assertEqual(run.returncode, 0)
        self.assertFalse(elsewhere.exists())
        self.assertEqual((self.out / "iter-001/tests").read_text(), "a.exp")

    def test_options_that_would_change_what_a_run_means_are_rejected(self):
        for forwarded in (
            ["--from-results", "x"],
            ["--from-results=x"],
            ["--write-baseline", "f"],
            ["--write-baseline=f"],
            ["--help"],
            ["-h"],
            ["--reap", "tok"],
            ["--reap=tok"],
        ):
            with self.subTest(forwarded=forwarded):
                run = self.repeat("first", "0", *forwarded)
                _, error = run.communicate(timeout=30)
                self.assertEqual(run.returncode, 2)
                self.assertIn("cannot be forwarded", error)
                self.assertFalse(self.out.exists())

    def test_exit_zero_without_a_summary_is_not_a_clean_iteration(self):
        run = self.repeat("first", "0", env_extra={"FAKE_NO_SUMMARY": "1"})
        output, _ = run.communicate(timeout=60)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("iter 1: FAIL (rc=0)", output)
        self.assertIn("clean iterations: 0/1", output)

    def test_runs_on_different_output_directories_do_not_conflict(self):
        self.out = self.root / "one"
        first = self.repeat("first", sleep="1")
        self.out = self.root / "two"
        second = self.repeat("second", sleep="1")
        for process in (first, second):
            process.communicate(timeout=60)
            self.assertEqual(process.returncode, 0)


if __name__ == "__main__":
    unittest.main()
