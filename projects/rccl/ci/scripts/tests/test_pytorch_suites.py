"""Tests for the PyTorch distributed suite registry and verdict in test_pytorch_c10d.py.

Run from projects/rccl/ci/scripts:  python3 -m unittest discover -s tests
"""

import fnmatch
import json
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.fspath(SCRIPTS))
import test_pytorch_c10d as tp  # noqa: E402
from rccl_ci_utils import parse_junit_xml  # noqa: E402
from test_pytorch_c10d_targets import case  # noqa: E402

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

WORKFLOW = (SCRIPTS.parents[3] / ".github" / "workflows"
            / "therock-rccl-test-pytorch-distributed.yml")

FSDP = tp.SUITES["fsdp_dtensor"]
C10D = tp.SUITES["c10d_nccl"]


def all_files_pass(suite):
    """As many passing testcases in each file as its floor, classname as
    pytest writes it."""
    counts = suite.floors()
    return [
        case(f"test_{f}_{i}",
             cls="test.distributed." + f.removesuffix(".py").replace("/", ".") + ".T")
        for f in suite.files for i in range(counts[f])
    ]


class Registry(unittest.TestCase):
    def test_known_failure_files_exist_and_parse(self):
        for s in tp.SUITES.values():
            with open(SCRIPTS / s.known_failures_file) as f:
                self.assertIsInstance(json.load(f)["tests"], dict, s.name)

    def test_known_failure_entries_are_categorised(self):
        for s in tp.SUITES.values():
            with open(SCRIPTS / s.known_failures_file) as f:
                d = json.load(f)
            for test, cat in d["tests"].items():
                self.assertIn(cat, d.get("categories", {}), f"{s.name}: {test}")
                # Names repeat across files; only known_failures.json keeps
                # its bare names. Parametrized names go on past \w.
                if s is not C10D:
                    self.assertRegex(test, r"^\w+\.test_", s.name)

    def test_artifact_stems_are_unique(self):
        stems = [s.artifact_stem for s in tp.SUITES.values()]
        self.assertEqual(len(stems), len(set(stems)))

    def test_c10d_nccl_keeps_its_names(self):
        # The CI dashboard reads known_failures.json and the pytorch_c10d_*
        # artifacts; reports keep their subject.
        self.assertEqual(C10D.artifact_stem, "pytorch_c10d")
        self.assertEqual(C10D.known_failures_file, "known_failures.json")
        self.assertEqual(C10D.report_subject, tp.REPORT_SUBJECT)

    def test_c10d_nccl_runs_the_default_backend_targets(self):
        self.assertEqual(C10D.targets, tp.ALL_TARGETS)
        self.assertEqual(C10D.targets_for("smoke"), tp.SMOKE_TARGETS)
        self.assertEqual(C10D.floors(), tp.ALL_MIN_RAN)

    def test_every_file_must_run_a_test(self):
        for s in tp.SUITES.values():
            self.assertEqual(set(s.floors()), set(s.files), s.name)
            self.assertTrue(all(n >= 1 for n in s.floors().values()), s.name)

    def test_every_floor_names_a_file_of_the_suite(self):
        # floors() reads min_ran only for the suite's files, so a misspelt or
        # moved file would quietly drop to a floor of 1.
        for s in tp.SUITES.values():
            self.assertLessEqual(set(s.min_ran), set(s.files), s.name)

    def test_workflow_all_scope_runs_every_suite(self):
        text = WORKFLOW.read_text()
        m = re.search(r"inputs\.test_scope == 'all' && '(\[[^']*\])'", text)
        self.assertIsNotNone(m, "matrix expression not found in workflow")
        self.assertEqual(sorted(json.loads(m.group(1))), sorted(tp.SUITES))

    def test_workflow_keeps_c10d_nccl_dashboard_names(self):
        # The CI dashboard classifies jobs by name and reads c10d results from
        # the pytorch-c10d-results-<family> artifact.
        text = WORKFLOW.read_text()
        self.assertIn("matrix.suite == 'c10d_nccl' && 'Test PyTorch c10d NCCL'", text)
        self.assertIn("matrix.suite == 'c10d_nccl' && 'pytorch-c10d' || "
                      "format('pytorch-{0}', matrix.suite) }}-results-", text)

    def smoke_tier_suites(self):
        return sorted(s.name for s in tp.SUITES.values() if s.smoke_tests is not None)

    def test_workflow_smoke_scope_runs_the_suites_with_a_smoke_tier(self):
        m = re.search(r"inputs\.test_scope == 'all' && '\[[^']*\]' \|\| '(\[[^']*\])'",
                      WORKFLOW.read_text())
        self.assertIsNotNone(m, "matrix expression not found in workflow")
        self.assertEqual(sorted(json.loads(m.group(1))), self.smoke_tier_suites())

    def test_workflow_gives_suites_without_a_smoke_tier_the_full_time_limit(self):
        # They run in full under the smoke scope too.
        m = re.search(r"inputs\.test_scope == 'all' \|\| !contains\(fromJSON\('(\[[^']*\])'\), "
                      r"matrix\.suite\)\) && 150", WORKFLOW.read_text())
        self.assertIsNotNone(m, "timeout expression not found in workflow")
        self.assertEqual(sorted(json.loads(m.group(1))), self.smoke_tier_suites())

    def test_smoke_tiers_are_unique_known_good_tests_in_the_suite(self):
        for s in tp.SUITES.values():
            if s.smoke_tests is None:
                continue
            self.assertEqual(len(s.smoke_tests), len(set(s.smoke_tests)), s.name)
            self.assertLessEqual(set(map(tp.target_file, s.targets_for("smoke"))),
                                 set(s.files), s.name)
            with open(SCRIPTS / s.known_failures_file) as f:
                known = {k.rsplit(".", 1)[-1] for k in json.load(f)["tests"]}
            self.assertFalse(set(s.smoke_tests) & known, s.name)

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_workflow_passes_inputs_to_the_script_as_env(self):
        # ${{ }} in a run script is pasted in before bash parses it, so a
        # crafted dispatch input would run as shell.
        steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["test_pytorch_distributed"]["steps"]
        run = next(s["run"] for s in steps if "test_pytorch_c10d.py" in s.get("run", ""))
        self.assertNotIn("${{ matrix.", run)
        self.assertNotIn("${{ inputs.", run)
        self.assertIn('--suite "$SUITE"', run)

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_workflow_writes_and_uploads_results_inside_the_workspace(self):
        # In this container job ${{ github.workspace }} is the host's path:
        # results written there miss the workspace mount.
        job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["test_pytorch_distributed"]
        self.assertEqual(job["env"]["PYTORCH_SRC"], "pytorch-src")
        run = next(s["run"] for s in job["steps"] if "test_pytorch_c10d.py" in s.get("run", ""))
        self.assertIn('--pytorch-src "$GITHUB_WORKSPACE/$PYTORCH_SRC"', run)
        upload = next(s for s in job["steps"] if "upload-artifact" in s.get("uses", ""))
        prefix = "${{ env.PYTORCH_SRC }}/"
        paths = [p.strip() for p in upload["with"]["path"].splitlines() if p.strip()]
        self.assertTrue(all(p.startswith(prefix) for p in paths), paths)
        patterns = [p.removeprefix(prefix) for p in paths]
        for s in tp.SUITES.values():
            for out in (f"{s.artifact_stem}_results.log", f"{s.artifact_stem}_results.xml",
                        f"{s.artifact_stem}_summary.txt"):
                self.assertTrue(any(fnmatch.fnmatch(out, p) for p in patterns), out)

    def test_workflow_leaves_torch_nccl_settings_at_their_defaults(self):
        # TORCH_NCCL_BLOCKING_WAIT=1 turns off nccl2's timeout watchdog.
        text = "\n".join(line for line in WORKFLOW.read_text().splitlines()
                         if not line.lstrip().startswith("#"))
        self.assertNotIn("TORCH_NCCL_", text)

    def test_workflow_does_not_share_host_ipc(self):
        text = "\n".join(line for line in WORKFLOW.read_text().splitlines()
                         if not line.lstrip().startswith("#"))
        self.assertNotIn("--ipc", text)
        self.assertIn("--shm-size=10g", text)
        self.assertIn("--expect-shm-gib 10", text)


class FileOf(unittest.TestCase):
    def test_longest_module_wins(self):
        # "test_composability" is a file and a directory name.
        pp = case("t", cls="test.distributed._composable.test_composability"
                           ".test_pp_composability.ComposabilityTest")
        top = case("t", cls="test.distributed.test_composability.ComposabilityTest")
        self.assertEqual(tp.file_of(pp, FSDP.files[::-1]),
                         "_composable/test_composability/test_pp_composability.py")
        self.assertEqual(tp.file_of(top, FSDP.files), "test_composability.py")

    def test_rootdir_prefix_does_not_matter(self):
        c = case("t", cls="tensor.test_utils.UtilTest")
        self.assertEqual(tp.file_of(c, FSDP.files), "tensor/test_utils.py")

    def test_file_attribute_preferred(self):
        c = case("t", cls="whatever", file="test/distributed/test_composability.py")
        self.assertEqual(tp.file_of(c, FSDP.files), "test_composability.py")
        c = case("t", cls="whatever",
                 file="distributed/_composable/test_composability/test_pp_composability.py")
        self.assertEqual(tp.file_of(c, FSDP.files),
                         "_composable/test_composability/test_pp_composability.py")

    def test_foreign_file_is_none(self):
        self.assertIsNone(tp.file_of(case("t", cls="test.distributed.test_other.T"), FSDP.files))

    def test_inherited_method_counts_for_the_file_of_its_class(self):
        # xunit1's file is where the method is defined.
        c = case("t", cls="test.distributed.tensor.test_view_ops.TestViewOpsWithLocalTensor",
                 file="/venv/lib/python3.12/site-packages/torch/testing/_internal/"
                      "distributed/_tensor/common_dtensor.py")
        self.assertEqual(tp.file_of(c, FSDP.files), "tensor/test_view_ops.py")


class Judge(unittest.TestCase):
    def test_full_suite_passes(self):
        cases = all_files_pass(FSDP)
        v = tp.judge(FSDP, "all", cases, set(), 0)
        self.assertEqual(v["exit_code"], 0, v["errors"])

    def test_a_file_with_only_skips_fails(self):
        module = "." + FSDP.files[3].removesuffix(".py").replace("/", ".") + "."
        cases = all_files_pass(FSDP)
        for c in cases:
            if module in f".{c['classname']}.":
                c["outcome"] = "skipped"
        v = tp.judge(FSDP, "all", cases, set(), 0)
        self.assertEqual(v["exit_code"], 1)
        self.assertTrue(any(FSDP.files[3] in e for e in v["errors"]))

    def test_a_file_below_its_floor_fails(self):
        f = "tensor/test_view_ops.py"
        cases = [c for c in all_files_pass(FSDP) if ".tensor.test_view_ops." not in
                 f".{c['classname']}."]
        cases += [
            case(f"test_{i}", cls="test.distributed.tensor.test_view_ops.T")
            for i in range(FSDP.floors()[f] - 1)]
        v = tp.judge(FSDP, "all", cases, set(), 0)
        self.assertEqual(v["exit_code"], 1)
        self.assertTrue(any(e.startswith(f + ":") for e in v["errors"]), v["errors"])

    def test_no_junit_is_a_failure(self):
        v = tp.judge(FSDP, "all", [], set(), 0)
        self.assertEqual(v["exit_code"], 1)

    def test_known_failure_is_qualified_by_class(self):
        cases = all_files_pass(FSDP)
        cases.append(case("test_x", "failed", cls="test.distributed.tensor.test_utils.UtilTest"))
        cases.append(case("test_x", "failed", cls="test.distributed.tensor.test_view_ops.ViewTest"))
        v = tp.judge(FSDP, "all", cases, {"UtilTest.test_x"}, 1)
        self.assertEqual(v["known_failed"], ["UtilTest.test_x"])
        self.assertEqual(v["unexpected_failed"], ["ViewTest.test_x"])
        self.assertEqual(v["exit_code"], 1)

    def test_only_known_failures_pass(self):
        cases = all_files_pass(FSDP)
        cases.append(case("test_x", "failed", cls="test.distributed.tensor.test_utils.UtilTest"))
        v = tp.judge(FSDP, "all", cases, {"UtilTest.test_x"}, 1)
        self.assertEqual(v["exit_code"], 0, v["errors"])

    def test_c10d_smoke_floor_and_bare_names(self):
        cls = "test.distributed.test_c10d_nccl.T"
        cases = [case(n, cls=cls) for n in C10D.smoke_tests]
        cases.append(case("test_known", "failed", cls=cls))
        v = tp.judge(C10D, "smoke", cases, {"test_known"}, 1)
        self.assertEqual(v["exit_code"], 0, v["errors"])
        v = tp.judge(C10D, "smoke", cases[:5], set(), 0)
        self.assertEqual(v["exit_code"], 1)

    def test_c10d_all_floor(self):
        cases = [case(f"t{i}", cls="test.distributed.test_c10d_nccl.T") for i in range(10)]
        v = tp.judge(C10D, "all", cases, set(), 0)
        self.assertEqual(v["exit_code"], 1)

    def test_suite_without_smoke_tier_runs_full_checks_under_smoke(self):
        cases = all_files_pass(FSDP)[:1]
        v = tp.judge(FSDP, "smoke", cases, set(), 0)
        self.assertEqual(v["exit_code"], 1)


class NotRun(unittest.TestCase):
    CLS = "test.distributed.test_c10d_nccl2.ProcessGroupNCCL2Test"
    SUITE = tp.SUITES["c10d_nccl2"]

    SKIP = "Previous test failed, skipping test_c10d_nccl2.ProcessGroupNCCL2Test."
    TEARDOWN = ('failed on teardown with "RuntimeError: ProcessGroupNCCL2Test: '
                'ranks [0] did not exit within 300s"')

    def test_previous_test_failed_skips_are_reported_as_not_run(self):
        skip = case("test_after", "skipped", cls=self.CLS, message=self.SKIP + "test_after")
        cap = case("test_cap", "skipped", cls=self.CLS, message="requires NVSHMEM")
        cases = all_files_pass(self.SUITE) + [case("test_x", "failed", cls=self.CLS), skip, cap]
        v = tp.judge(self.SUITE, "all", cases, {"ProcessGroupNCCL2Test.test_x"}, 1)
        self.assertEqual(v["exit_code"], 0, v["errors"])
        self.assertEqual(v["not_run_after_failure"], ["ProcessGroupNCCL2Test.test_after"])

    def test_the_last_test_with_the_class_teardown_error_did_not_run(self):
        # pytest writes one testcase holding the skip and the error; the
        # error comes from workers test_x left hung, and test_x is judged.
        last = case("test_last", "failed", cls=self.CLS, message=self.TEARDOWN,
                    skip_message=self.SKIP + "test_last")
        cases = all_files_pass(self.SUITE) + [case("test_x", "failed", cls=self.CLS), last]
        v = tp.judge(self.SUITE, "all", cases, {"ProcessGroupNCCL2Test.test_x"}, 1)
        self.assertEqual(v["exit_code"], 0, v["errors"])
        self.assertEqual(v["known_failed"], ["ProcessGroupNCCL2Test.test_x"])
        self.assertEqual(v["not_run_after_failure"], ["ProcessGroupNCCL2Test.test_last"])
        v = tp.judge(self.SUITE, "all", cases, set(), 1)
        self.assertEqual(v["unexpected_failed"], ["ProcessGroupNCCL2Test.test_x"])

    def test_a_teardown_error_after_a_test_that_ran_is_judged_by_name(self):
        # Such as workers that hang at exit once the class's earlier failure
        # is fixed.
        last = case("test_last", "failed", cls=self.CLS, message=self.TEARDOWN)
        v = tp.judge(self.SUITE, "all", all_files_pass(self.SUITE) + [last], set(), 1)
        self.assertEqual(v["exit_code"], 1)
        self.assertEqual(v["unexpected_failed"], ["ProcessGroupNCCL2Test.test_last"])

    def test_the_parser_keeps_the_skip_of_a_testcase_that_also_errored(self):
        # The shape of run 48472493520's last ProcessGroupNCCL2WatchdogNoTearDownTest test.
        error = self.TEARDOWN.replace('"', "&quot;")
        xml = f"""<testsuites><testsuite tests="1" errors="1" skipped="1">
  <testcase classname="{self.CLS}" name="test_last" file="test/distributed/test_c10d_nccl2.py" time="300.4">
    <skipped message="{self.SKIP}test_last"/>
    <error message="{error}">RuntimeError</error></testcase>
</testsuite></testsuites>"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "r.xml")
            p.write_text(xml)
            (c,) = parse_junit_xml(p)["cases"]
        self.assertEqual((c["outcome"], c["message"]), ("failed", self.TEARDOWN))
        self.assertEqual(c["skip_message"], self.SKIP + "test_last")
        self.assertEqual(tp.distinct_tests([c])[0]["outcome"], "skipped")


class DevShm(unittest.TestCase):
    def statvfs(self, gib):
        st = mock.Mock(f_blocks=int(gib * 2**30) // 4096, f_frsize=4096)
        return mock.patch.object(tp.os, "statvfs", return_value=st)

    def test_the_expected_size_passes(self):
        for gib in (10, 9.6, 10.4):  # within 5%
            with self.subTest(gib=gib), self.statvfs(gib):
                self.assertAlmostEqual(tp.check_dev_shm(10), gib, places=2)

    def test_any_other_size_stops_the_job(self):
        for gib in (64, 9.4, 10.6):  # the host's, or just outside 5%
            with self.subTest(gib=gib), self.statvfs(gib), self.assertRaises(SystemExit):
                tp.check_dev_shm(10)

    def test_a_missing_dev_shm_stops_the_job(self):
        with mock.patch.object(tp.os, "statvfs", side_effect=OSError), \
                self.assertRaises(SystemExit):
            tp.check_dev_shm(10)

    def test_without_an_expected_size_it_only_reports(self):
        with self.statvfs(64):
            self.assertAlmostEqual(tp.check_dev_shm(None), 64, places=2)


class TeamsReport(unittest.TestCase):
    def summary(self, **kw):
        s = {"suite": "c10d_nccl2", "test_scope": "all", "exit_code": 1,
             "summary_line": "60 passed, 2 unexpected failures, 7 known failures",
             "passed": [("test_ok", "1.0")], "known_failed": ["T.test_known"],
             "unexpected_failed": ["T.test_new_a", "T.test_new_b"],
             "errors": ["2 unexpected failure(s)"], "expected_tests": None,
             "tests_run": 69}
        s.update(kw)
        return s

    def test_summary_and_unexpected_failures_only(self):
        text = tp.generate_teams_report(self.summary())
        self.assertIn("Results:    60 passed, 2 unexpected failures, 7 known failures", text)
        self.assertIn("  FAIL  T.test_new_a", text)
        self.assertIn("  FAIL  T.test_new_b", text)
        self.assertNotIn("test_ok", text)
        self.assertNotIn("test_known", text)

    def test_smoke_reports_how_many_smoke_tests_ran(self):
        text = tp.generate_teams_report(self.summary(
            suite="c10d_nccl", test_scope="smoke", expected_tests=19, tests_run=18))
        self.assertIn("Collected:  18/19 expected smoke tests", text)

    def test_names_the_branch(self):
        report = tp.generate_teams_report
        with mock.patch.dict(os.environ, {"GITHUB_REF_NAME": "develop", "GITHUB_HEAD_REF": ""}):
            self.assertIn("Branch:     develop", report(self.summary()))
        # A pull request run: the branch, not "<number>/merge".
        with mock.patch.dict(os.environ, {"GITHUB_REF_NAME": "15864/merge",
                                          "GITHUB_HEAD_REF": "users/someone/fix"}):
            self.assertIn("Branch:     users/someone/fix", report(self.summary()))
        with mock.patch.dict(os.environ):
            os.environ.pop("GITHUB_REF_NAME", None)
            os.environ.pop("GITHUB_HEAD_REF", None)
            self.assertNotIn("Branch:", report(self.summary()))

    def test_a_long_failure_list_is_cut_short(self):
        many = [f"T.test_{i}" for i in range(tp.TEAMS_MAX_LISTED + 5)]
        text = tp.generate_teams_report(self.summary(unexpected_failed=many))
        self.assertEqual(text.count("  FAIL  "), tp.TEAMS_MAX_LISTED)
        self.assertIn("... and 5 more in the full report", text)

    def test_main_sends_teams_the_short_report_and_email_the_full_one(self):
        names = ("find_rccl_library", "find_rocm_lib_dir", "set_github_output",
                 "find_pip_sdk_lib_dirs", "reconcile_soname_versions",
                 "quarantine_rocm_sysdeps", "override_bundled_rccl",
                 "override_bundled_hip_runtime", "override_bundled_hsa_runtime",
                 "setup_kpack_device_code", "setup_ld_library_path",
                 "clone_pytorch_test_sources", "patch_missing_torch_modules",
                 "print_environment_info", "write_github_summary",
                 "send_email_report", "send_teams_webhook")
        returns = {"find_rccl_library": Path("/build/lib/librccl.so"),
                   "find_pip_sdk_lib_dirs": [], "find_rocm_lib_dir": None}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ), \
                mock.patch.object(tp, "setup_report", tp.SetupFailureReport(tp.REPORT_SUBJECT)), \
                mock.patch.object(tp.tempfile, "mkdtemp", return_value=d), \
                mock.patch.object(tp.subprocess, "Popen") as popen, \
                mock.patch.object(tp, "generate_summary_report",
                                  return_value="FULL REPORT\n  OK    test_ok"), \
                mock.patch.object(sys, "argv", [
                    "test_pytorch_c10d.py", "--artifact-dir", d, "--pytorch-src", d,
                    "--suite", "c10d_nccl2",
                    "--notify-email", "dev@example.com",
                    "--notify-webhook", "https://webhook.example"]):
            patches = {n: mock.patch.object(tp, n, return_value=returns.get(n)) for n in names}
            mocks = {}
            for n, patcher in patches.items():
                mocks[n] = patcher.start()
                self.addCleanup(patcher.stop)
            popen.return_value.stdout = iter([])
            popen.return_value.returncode = 1
            with self.assertRaises(SystemExit):
                tp.main()
        email = mocks["send_email_report"].call_args.args[0]
        teams = mocks["send_teams_webhook"].call_args.args[0]
        self.assertIn("  OK    test_ok", email)
        self.assertNotIn("test_ok", teams)
        self.assertIn("Results:", teams)
        for channel in ("send_email_report", "send_teams_webhook"):
            self.assertEqual(mocks[channel].call_args.kwargs,
                             {"subject_prefix": "RCCL PyTorch c10d_nccl2 Test"})


class PytestEnvironment(unittest.TestCase):
    def test_only_the_gpu_variants_of_device_generic_tests_run(self):
        # As in PyTorch CI; the CPU variants don't use RCCL.
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ), \
                mock.patch.object(tp, "setup_report", tp.SetupFailureReport(tp.REPORT_SUBJECT)), \
                mock.patch.object(tp.tempfile, "mkdtemp", return_value=d), \
                mock.patch.object(tp.subprocess, "Popen") as popen:
            popen.return_value.stdout = iter([])
            popen.return_value.returncode = 0
            tp.run_tests(Path(d), Path(d, "results.log"), FSDP, "all")
        self.assertEqual(popen.call_args.kwargs["env"]["PYTORCH_TESTING_DEVICE_ONLY_FOR"], "cuda")


class KnownFailuresThatPassed(unittest.TestCase):
    """They go in the full report, not only the log."""

    def test_run_tests_puts_them_in_the_summary(self):
        # An entry of the suite's own list, so a re-baseline cannot stale this.
        suite = tp.SUITES["c10d_nccl2"]
        with open(SCRIPTS / suite.known_failures_file) as f:
            entry = next(iter(json.load(f)["tests"]))
        cls, name = entry.split(".", 1)
        xml = (f'<testsuites><testsuite tests="1"><testcase '
               f'classname="test.distributed.test_c10d_nccl2.{cls}" name="{name}" '
               f'file="test/distributed/test_c10d_nccl2.py" time="1.0"/>'
               f'</testsuite></testsuites>')
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ), \
                mock.patch.object(tp, "setup_report", tp.SetupFailureReport(tp.REPORT_SUBJECT)), \
                mock.patch.object(tp.tempfile, "mkdtemp", return_value=d), \
                mock.patch.object(tp.subprocess, "Popen") as popen:
            Path(d, f"{suite.artifact_stem}_results.xml").write_text(xml)
            popen.return_value.stdout = iter([])
            popen.return_value.returncode = 0
            _, summary = tp.run_tests(Path(d), Path(d, "results.log"), suite, "all")
        self.assertEqual(summary["now_passing"], [entry])

    def test_the_full_report_lists_them(self):
        fake_torch = types.SimpleNamespace(
            __version__="2.17", cuda=types.SimpleNamespace(device_count=lambda: 0))
        summary = {"suite": "symmetric_memory", "test_scope": "all", "exit_code": 0,
                   "summary_line": "1 passed", "passed": [("test_x", "1.00s")],
                   "now_passing": ["AsyncTPTest.test_x"]}
        with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                mock.patch.object(tp, "nccl_backend_description", return_value=""):
            report = tp.generate_summary_report(summary, Path("/build/lib/librccl.so"))
        self.assertIn("Known failures that passed in this run (1); remove from "
                      "known_failures_symmetric_memory.json once they pass consistently:",
                      report)
        self.assertIn("  PASS  AsyncTPTest.test_x", report)


if __name__ == "__main__":
    unittest.main()
