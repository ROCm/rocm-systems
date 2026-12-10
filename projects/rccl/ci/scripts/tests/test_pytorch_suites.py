"""Tests for the PyTorch distributed suite registry and verdict in test_pytorch_c10d.py.

Run from projects/rccl/ci/scripts:  python3 -m unittest discover -s tests
"""

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.fspath(SCRIPTS))
import test_pytorch_c10d as tp  # noqa: E402
from rccl_ci_utils import parse_junit_xml  # noqa: E402

WORKFLOW = (SCRIPTS.parents[3] / ".github" / "workflows"
            / "therock-rccl-test-pytorch-distributed.yml")

FSDP = tp.SUITES["fsdp_dtensor"]
C10D = tp.SUITES["c10d_nccl"]


def case(cls, name, outcome="passed", file=""):
    return {"classname": cls, "name": name, "outcome": outcome, "file": file}


def all_files_pass(suite):
    """Passing testcases, classname as pytest writes it: each file's floor,
    and enough in the last file to reach the suite's min_tests."""
    counts = suite.floors()
    last = suite.files[-1]
    counts[last] += max(0, suite.min_tests - sum(counts.values()))
    return [
        case("test.distributed." + f.removesuffix(".py").replace("/", ".") + ".T",
             f"test_{f}_{i}")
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
                # its bare names.
                if s is not C10D:
                    self.assertRegex(test, r"^\w+\.test_\w+$", s.name)

    def test_fsdp_dtensor_timeout_override_fires_before_pytest_timeout(self):
        env = dict(FSDP.env)
        self.assertLess(int(env["DISTRIBUTED_TESTS_DEFAULT_TIMEOUT"]), FSDP.timeout_s)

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

    def test_workflow_does_not_share_host_ipc(self):
        text = "\n".join(line for line in WORKFLOW.read_text().splitlines()
                         if not line.lstrip().startswith("#"))
        self.assertNotIn("--ipc", text)
        self.assertIn("--shm-size=10g", text)
        self.assertIn("--expect-shm-gib 10", text)


class FileOf(unittest.TestCase):
    def test_longest_module_wins(self):
        # "test_composability" is a file and a directory name.
        pp = case("test.distributed._composable.test_composability"
                  ".test_pp_composability.ComposabilityTest", "t")
        top = case("test.distributed.test_composability.ComposabilityTest", "t")
        self.assertEqual(tp.file_of(pp, FSDP.files),
                         "_composable/test_composability/test_pp_composability.py")
        self.assertEqual(tp.file_of(top, FSDP.files), "test_composability.py")

    def test_rootdir_prefix_does_not_matter(self):
        c = case("tensor.test_utils.UtilTest", "t")
        self.assertEqual(tp.file_of(c, FSDP.files), "tensor/test_utils.py")

    def test_file_attribute_preferred(self):
        c = case("whatever", "t", file="test/distributed/test_composability.py")
        self.assertEqual(tp.file_of(c, FSDP.files), "test_composability.py")
        c = case("whatever", "t",
                 file="distributed/_composable/test_composability/test_pp_composability.py")
        self.assertEqual(tp.file_of(c, FSDP.files),
                         "_composable/test_composability/test_pp_composability.py")

    def test_foreign_file_is_none(self):
        self.assertIsNone(tp.file_of(case("test.distributed.test_other.T", "t"), FSDP.files))


class Judge(unittest.TestCase):
    def test_full_suite_passes(self):
        cases = all_files_pass(FSDP)
        v = tp.judge(FSDP, "all", cases, set(), 0)
        self.assertEqual(v["exit_code"], 0, v["errors"])

    def test_a_file_with_only_skips_fails(self):
        cases = all_files_pass(FSDP)
        cases[3]["outcome"] = "skipped"
        v = tp.judge(FSDP, "all", cases, set(), 0)
        self.assertEqual(v["exit_code"], 1)
        self.assertTrue(any(FSDP.files[3] in e for e in v["errors"]))

    def test_fewer_testcases_than_the_suite_floor_fails(self):
        cases = all_files_pass(FSDP)[:-10]
        v = tp.judge(FSDP, "all", cases, set(), 0)
        self.assertEqual(v["exit_code"], 1)
        self.assertTrue(any("expected at least" in e for e in v["errors"]))

    def test_no_junit_is_a_failure(self):
        v = tp.judge(FSDP, "all", [], set(), 0)
        self.assertEqual(v["exit_code"], 1)

    def test_known_failure_is_qualified_by_class(self):
        cases = all_files_pass(FSDP)
        cases.append(case("test.distributed.tensor.test_utils.UtilTest", "test_x", "failed"))
        cases.append(case("test.distributed.tensor.test_view_ops.ViewTest", "test_x", "failed"))
        v = tp.judge(FSDP, "all", cases, {"UtilTest.test_x"}, 1)
        self.assertEqual(v["known_failed"], ["UtilTest.test_x"])
        self.assertEqual(v["unexpected_failed"], ["ViewTest.test_x"])
        self.assertEqual(v["exit_code"], 1)

    def test_only_known_failures_pass(self):
        cases = all_files_pass(FSDP)
        cases.append(case("test.distributed.tensor.test_utils.UtilTest", "test_x", "failed"))
        v = tp.judge(FSDP, "all", cases, {"UtilTest.test_x"}, 1)
        self.assertEqual(v["exit_code"], 0, v["errors"])

    def test_pytest_internal_error_fails_even_if_failures_known(self):
        cases = all_files_pass(FSDP)
        v = tp.judge(FSDP, "all", cases, set(), 3)
        self.assertEqual(v["exit_code"], 1)

    def test_exit_1_without_recorded_failure_fails(self):
        cases = all_files_pass(FSDP)
        v = tp.judge(FSDP, "all", cases, set(), 1)
        self.assertEqual(v["exit_code"], 1)

    def test_c10d_smoke_floor_and_bare_names(self):
        cases = [case("test.distributed.test_c10d_nccl.T", n) for n in C10D.smoke_tests]
        cases.append(case("test.distributed.test_c10d_nccl.T", "test_known", "failed"))
        v = tp.judge(C10D, "smoke", cases, {"test_known"}, 1)
        self.assertEqual(v["exit_code"], 0, v["errors"])
        v = tp.judge(C10D, "smoke", cases[:5], set(), 0)
        self.assertEqual(v["exit_code"], 1)

    def test_c10d_all_floor(self):
        cases = [case("test.distributed.test_c10d_nccl.T", f"t{i}") for i in range(10)]
        v = tp.judge(C10D, "all", cases, set(), 0)
        self.assertEqual(v["exit_code"], 1)

    def test_suite_without_smoke_tier_runs_full_checks_under_smoke(self):
        cases = all_files_pass(FSDP)[:1]
        v = tp.judge(FSDP, "smoke", cases, set(), 0)
        self.assertEqual(v["exit_code"], 1)

    def test_now_passing_reported(self):
        cases = all_files_pass(FSDP)
        cid = tp.case_key(cases[0])
        v = tp.judge(FSDP, "all", cases, {cid}, 0)
        self.assertEqual(v["now_passing"], [cid])


class NotRunAndDuplicates(unittest.TestCase):
    CLS = "test.distributed.test_c10d_nccl2.ProcessGroupNCCL2Test"
    SUITE = tp.SUITES["c10d_nccl2"]

    def test_call_failure_plus_teardown_error_counts_once(self):
        cases = all_files_pass(self.SUITE) + [
            case(self.CLS, "test_x", "failed"), case(self.CLS, "test_x", "failed")]
        v = tp.judge(self.SUITE, "all", cases, set(), 1)
        self.assertEqual(v["unexpected_failed"], ["ProcessGroupNCCL2Test.test_x"])

    def test_previous_test_failed_skips_are_reported_as_not_run(self):
        skip = dict(case(self.CLS, "test_after", "skipped"),
                    message="Previous test failed, skipping test_c10d_nccl2.ProcessGroupNCCL2Test.test_after")
        cap = dict(case(self.CLS, "test_cap", "skipped"), message="requires NVSHMEM")
        # Body skipped, teardown errored: a failure, not a not-run.
        both = dict(case(self.CLS, "test_both", "failed"), message="failed on teardown")
        both_skip = dict(case(self.CLS, "test_both", "skipped"), message="Previous test failed, skipping")
        cases = all_files_pass(self.SUITE) + [case(self.CLS, "test_x", "failed"),
                                              skip, cap, both, both_skip]
        v = tp.judge(self.SUITE, "all", cases,
                     {"ProcessGroupNCCL2Test.test_x", "ProcessGroupNCCL2Test.test_both"}, 1)
        self.assertEqual(v["exit_code"], 0, v["errors"])
        self.assertEqual(v["not_run_after_failure"], ["ProcessGroupNCCL2Test.test_after"])
        self.assertIn("ProcessGroupNCCL2Test.test_both", v["known_failed"])


class Deselect(unittest.TestCase):
    SUITE = tp.SUITES["c10d_nccl2"]
    NODE = "test_c10d_nccl2.py::ProcessGroupNCCLLazyTest::test_coalescing_window_future_result"

    def test_deselected_nodes_are_in_their_suites_files(self):
        for s in tp.SUITES.values():
            for node in s.deselect:
                self.assertIn(tp.node_key(node)[0], s.files, node)

    def pytest_cmd(self, suite, test_scope):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ), \
                mock.patch.object(tp.tempfile, "mkdtemp", return_value=d), \
                mock.patch.object(tp.subprocess, "Popen") as popen:
            popen.return_value.stdout = iter([])
            popen.return_value.returncode = 1
            tp.run_tests(Path(d), Path(d) / "r.log", suite, test_scope)
        return popen.call_args.args[0]

    def test_full_run_passes_rootdir_relative_node_ids(self):
        cmd = self.pytest_cmd(self.SUITE, "all")
        i = cmd.index("--deselect")
        self.assertEqual(cmd[i + 1], "test/distributed/" + self.NODE)

    def test_smoke_run_deselects_nothing(self):
        self.assertNotIn("--deselect", self.pytest_cmd(C10D, "smoke"))

    def test_a_deselected_test_that_ran_fails_the_run(self):
        cases = all_files_pass(self.SUITE) + [
            case("test.distributed.test_c10d_nccl2.ProcessGroupNCCLLazyTest",
                 "test_coalescing_window_future_result")]
        v = tp.judge(self.SUITE, "all", cases, set(), 0)
        self.assertEqual(v["exit_code"], 1)
        self.assertTrue(any("--deselect did not match" in e for e in v["errors"]))
        # The ProcessGroupNCCL2Test copy is not deselected.
        cases[-1] = case("test.distributed.test_c10d_nccl2.ProcessGroupNCCL2Test",
                         "test_coalescing_window_future_result")
        self.assertEqual(tp.judge(self.SUITE, "all", cases, set(), 0)["exit_code"], 0)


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
                mock.patch.object(tp.tempfile, "mkdtemp", return_value=d), \
                mock.patch.object(tp.subprocess, "Popen") as popen, \
                mock.patch.object(tp, "generate_summary_report",
                                  return_value="FULL REPORT\n  OK    test_ok"), \
                mock.patch.object(sys, "argv", [
                    "test_pytorch_c10d.py", "--artifact-dir", d, "--pytorch-src", d,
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
        self.assertEqual(mocks["send_teams_webhook"].call_args.kwargs,
                         {"subject_prefix": tp.REPORT_SUBJECT})


class JunitCases(unittest.TestCase):
    def test_cases_carry_classname_file_and_outcome(self):
        xml = """<?xml version="1.0"?>
<testsuites><testsuite tests="3" failures="1" errors="0">
  <testcase classname="test.distributed.tensor.test_utils.UtilTest" name="test_a"
            file="test/distributed/tensor/test_utils.py" time="1.0"/>
  <testcase classname="test.distributed.tensor.test_utils.UtilTest" name="test_b" time="1.0">
    <failure message="boom"/></testcase>
  <testcase classname="test.distributed.tensor.test_utils.UtilTest" name="test_c" time="0">
    <skipped/></testcase>
</testsuite></testsuites>"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.xml"
            p.write_text(xml)
            r = parse_junit_xml(p)
        self.assertEqual([c["outcome"] for c in r["cases"]], ["passed", "failed", "skipped"])
        self.assertEqual(r["cases"][0]["file"], "test/distributed/tensor/test_utils.py")
        self.assertEqual(r["failed"], ["test_b"])
        self.assertEqual(r["cases"][1]["message"], "boom")


if __name__ == "__main__":
    unittest.main()
