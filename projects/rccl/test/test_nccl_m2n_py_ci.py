"""Unit tests for the nccl.m2n Python-check CI driver and its workflow wiring.

The checks themselves are owned by
`projects/rccl/contrib/nccl_m2n/scripts/py_check.sh` and
`configs/tests/nccl-m2n-py.yaml` in tRCCL. These tests pin the driver to the
former, which is in this repo, so a change there cannot silently diverge.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
RCCL_ROOT = REPO_ROOT / "projects" / "rccl"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
PY_CHECK = RCCL_ROOT / "contrib" / "nccl_m2n" / "scripts" / "py_check.sh"

sys.path.insert(0, str(RCCL_ROOT / "ci" / "scripts"))
import test_nccl_m2n_py as driver  # noqa: E402


@pytest.fixture(scope="module")
def py_check_source() -> str:
    return PY_CHECK.read_text(encoding="utf-8")


def _checks(ranks: int = 8) -> dict[str, driver.Check]:
    return {check.name: check for check in driver.checks_for(ranks, Path("/m2n"))}


def test_driver_runs_exactly_the_three_py_check_runs():
    assert set(_checks()) == {"bench_np8", "dtensor_rccl_np8", "dtensor_pg_np8"}


@pytest.mark.parametrize(
    "name,marker",
    [
        ("bench_np8", "*** VALIDATION PASSED ***"),
        ("dtensor_rccl_np8", "RESULT PASS failures=0"),
        ("dtensor_pg_np8", "RESULT PASS failures=0"),
    ],
)
def test_pass_markers_match_py_check(name, marker, py_check_source):
    assert _checks()[name].marker == marker
    # py_check.sh greps for the markers as basic regexes; the literals must be
    # recoverable from it so the two cannot drift apart unnoticed.
    assert marker.replace("*", r"\*") in py_check_source


@pytest.mark.parametrize("ranks,half", [(8, 4), (16, 8)])
def test_bench_meshes_follow_half_world_arithmetic(ranks, half):
    args = _checks(ranks)[f"bench_np{ranks}"].args
    for flag in ("--src-mesh-dims", "--dst-mesh-dims"):
        assert args[args.index(flag) + 1] == f"1,{half}"


def test_bench_arguments_match_py_check(py_check_source):
    args = _checks()["bench_np8"].args
    assert args[:2] == ["-m", "nccl.m2n.benchmarks.reshard_bench"]
    # 8000 is deliberate: not a power of two, so a misplaced shard cannot alias
    # a correct one in the bench data pattern.
    assert args[args.index("--tensor-dims") + 1] == "8000,8000,16"
    for flag, value in [
        ("--buffer-provider", "torch"),
        ("--src-shard-dim", "0"),
        ("--dst-shard-dim", "1"),
        ("--algorithm", "direct"),
        ("--copy-algorithm", "pack"),
        ("--iterations", "10"),
        ("--warmup", "2"),
    ]:
        assert args[args.index(flag) + 1] == value
        assert f"{flag} {value}" in py_check_source
    assert "--validate" in args


@pytest.mark.parametrize("comm", ["rccl", "pg"])
def test_dtensor_checks_drive_the_in_tree_script(comm):
    args = _checks()[f"dtensor_{comm}_np8"].args
    assert args == ["/m2n/tests/rocm/xdtensor_reshard_check.py", "--comm", comm]
    checks = driver.checks_for(8, RCCL_ROOT / "bindings" / "nccl_m2n")
    assert Path(checks[1].args[0]).is_file()


def test_lane_environment_matches_py_env():
    source = (RCCL_ROOT / "contrib" / "nccl_m2n" / "scripts" / "py_env.sh").read_text()
    for name, value in driver.LANE_ENV.items():
        assert f"{name}={value}" in source


def test_mpirun_forwards_every_variable_the_driver_sets(tmp_path, monkeypatch):
    recorded: list[list[str]] = []

    def record(command, log_path, **_kwargs):
        recorded.append(command)
        return 0

    monkeypatch.setattr(driver, "run_logged", record)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "bench_np8.log").write_text("*** VALIDATION PASSED ***")

    check = _checks()["bench_np8"]
    driver.run_check(check, 8, tmp_path, {})

    command = recorded[0]
    forwarded = {command[i + 1] for i, arg in enumerate(command) if arg == "-x"}
    assert set(driver.LANE_ENV) <= forwarded
    # A rank that does not inherit these loads a different librccl than the one
    # libnccl_m2n links, or misses the sitecustomize shim entirely.
    assert {"PYTHONPATH", "LD_LIBRARY_PATH", "NCCL_M2N_RCCL_LIBRARY"} <= forwarded
    assert command[:4] == ["mpirun", "--allow-run-as-root", "-np", "8"]
    for option in driver.MPI_OPTIONS:
        assert option in command


def test_run_check_fails_when_the_marker_is_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "run_logged", lambda command, log_path, **_: 0)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "dtensor_pg_np8.log").write_text("RESULT PASS failures=2\n")

    assert driver.run_check(_checks()["dtensor_pg_np8"], 8, tmp_path, {}) is False


def test_summary_reports_overall_failure_for_one_bad_check():
    assert "Overall: FAIL" in driver.summarize({"a": True, "b": False}, 8)
    assert "Overall: PASS" in driver.summarize({"a": True}, 8)


@pytest.mark.parametrize("ranks", [4, 6, 10])
def test_driver_rejects_topologies_the_dtensor_check_cannot_fill(ranks):
    result = subprocess.run(
        [
            sys.executable,
            driver.__file__,
            "--artifact-dir",
            ".",
            "--rccl-source",
            ".",
            "--work-dir",
            ".",
            "--ranks",
            str(ranks),
        ],
        capture_output=True,
        text=True,
        env={**os.environ},
    )
    assert result.returncode != 0
    assert "--ranks" in result.stderr


@pytest.fixture(scope="module")
def ci_linux() -> dict:
    return yaml.safe_load((WORKFLOWS / "therock-rccl-ci-linux.yml").read_text())


def test_nccl_m2n_is_its_own_job_outside_the_madengine_matrix(ci_linux):
    job = ci_linux["jobs"]["therock-test-nccl-m2n"]
    assert job["needs"] == ["test-plan"]
    assert "strategy" not in job
    assert job["uses"].endswith("therock-rccl-test-nccl-m2n.yml")


@pytest.mark.parametrize(
    "job_name", ["therock-test-madengine", "therock-test-madengine-crusoe"]
)
def test_madengine_is_ordered_behind_the_short_checks(ci_linux, job_name):
    job = ci_linux["jobs"][job_name]
    assert "therock-test-nccl-m2n" in job["needs"]
    # Order only: a red or skipped m2n check must not gate the perf run.
    assert "!cancelled()" in job["if"]


def test_nccl_m2n_runs_on_a_non_exclusive_single_node_pool(ci_linux):
    runner = ci_linux["jobs"]["therock-test-nccl-m2n"]["with"]["test_runs_on"]
    assert runner == "linux-gfx950-8gpu-ccs-ossci-rocm"
    # A slurm scale runner here would put the check back in the perf queue.
    assert "slurm" not in runner


def test_nccl_m2n_suite_is_nightly_only_on_gfx950():
    sys.path.insert(0, str(RCCL_ROOT / "ci" / "scripts"))
    import plan_rccl_ci as planner

    assert planner.SUITES["nccl-m2n"] == ("gfx950-dcgpu", True)
    assert (
        planner.runnable_suites("pull_request", "auto", "gfx950-dcgpu", "success", "")
        == []
    )
    assert "nccl-m2n" in planner.runnable_suites(
        "schedule", "auto", "gfx950-dcgpu", "success", ""
    )
