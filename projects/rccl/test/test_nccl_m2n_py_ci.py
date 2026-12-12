"""Unit tests for the nccl.m2n Python-check CI driver and its workflow wiring.

The checks themselves are owned by
`projects/rccl/contrib/nccl_m2n/scripts/py_check.sh` and
`configs/tests/nccl-m2n-py.yaml` in tRCCL. These tests pin the driver to the
former, which is in this repo, so a change there cannot silently diverge.
"""

import os
import re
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


def _artifact_tree(tmp_path: Path, omit: str | None = None) -> Path:
    for relative, _flag in driver.REQUIRED_ARTIFACT_FILES:
        if relative == omit:
            continue
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(
    "missing,flag",
    [
        ("bin/hipify-perl", "--sanity"),
        ("bin/hipcc", "--rccl"),
        ("include/nccl_device.h", "--rccl --dev"),
    ],
)
def test_preflight_names_the_missing_file_and_its_fetch_flag(tmp_path, missing, flag):
    with pytest.raises(SystemExit) as excinfo:
        driver.verify_artifact_tree(_artifact_tree(tmp_path, omit=missing))
    assert missing in str(excinfo.value)
    assert flag in str(excinfo.value)


def test_preflight_accepts_a_complete_artifact_tree(tmp_path):
    driver.verify_artifact_tree(_artifact_tree(tmp_path))


def test_fetch_args_pull_every_file_the_preflight_requires():
    workflow = yaml.safe_load(
        (WORKFLOWS / "therock-rccl-test-nccl-m2n.yml").read_text()
    )
    steps = workflow["jobs"]["test_nccl_m2n_py"]["steps"]
    fetch = next(
        s for s in steps if s.get("uses", "").endswith("setup_test_environment")
    )
    args = fetch["with"]["FETCH_ARTIFACT_ARGS"].split()
    for _relative, flag in driver.REQUIRED_ARTIFACT_FILES:
        assert set(flag.split()) <= set(args)


def test_fetch_passes_only_inputs_the_action_declares():
    workflow = yaml.safe_load(
        (WORKFLOWS / "therock-rccl-test-nccl-m2n.yml").read_text()
    )
    steps = workflow["jobs"]["test_nccl_m2n_py"]["steps"]
    fetch = next(
        s for s in steps if s.get("uses", "").endswith("setup_test_environment")
    )
    declared = {
        "VENV_DIR",
        "OUTPUT_ARTIFACTS_DIR",
        "ARTIFACT_GROUP",
        "AMDGPU_TARGETS",
        "ARTIFACT_RUN_ID",
        "FETCH_ARTIFACT_ARGS",
        "RELEASE_TYPE",
    }
    assert set(fetch["with"]) <= declared


def test_workflow_seeds_pip_because_the_driver_builds_wheels_with_it():
    workflow = yaml.safe_load(
        (WORKFLOWS / "therock-rccl-test-nccl-m2n.yml").read_text()
    )
    steps = workflow["jobs"]["test_nccl_m2n_py"]["steps"]
    installs = next(s for s in steps if "Install PyTorch" in s.get("name", ""))
    # `uv venv` seeds no pip, and build_and_install_wheels shells out to it.
    assert "uv pip install pip " in installs["run"]
    assert '"-m",\n            "pip",' in Path(driver.__file__).read_text()


def test_workflow_installs_numpy_the_no_deps_wheels_need():
    workflow = yaml.safe_load(
        (WORKFLOWS / "therock-rccl-test-nccl-m2n.yml").read_text()
    )
    steps = workflow["jobs"]["test_nccl_m2n_py"]["steps"]
    installs = next(s for s in steps if "Install PyTorch" in s.get("name", ""))
    # Both wheels declare numpy and nccl.core imports it, but pip_install
    # passes --no-deps, so nothing else in this venv would pull it in.
    assert "numpy" in installs["run"].split()
    assert '"--no-deps"' in Path(driver.__file__).read_text()


def test_wheels_are_staged_outside_any_git_repository():
    workflow = yaml.safe_load(
        (WORKFLOWS / "therock-rccl-test-nccl-m2n.yml").read_text()
    )
    steps = workflow["jobs"]["test_nccl_m2n_py"]["steps"]
    run = next(s for s in steps if "Run nccl.m2n" in s.get("name", ""))
    work_dir = run["env"]["WORK_DIR"]
    # setuptools-scm's file finder walks up from the staged package to the
    # nearest repository, and under the workspace that is TheRock's checkout.
    assert "runner.temp" in work_dir
    assert "github.workspace" not in work_dir


@pytest.mark.parametrize(
    "path",
    sorted(p.name for p in WORKFLOWS.glob("therock-rccl-*.yml")),
)
def test_job_level_env_uses_no_step_only_contexts(path):
    """GitHub rejects the whole file, with no job and no useful error.

    Only `runner`, `steps`, `job` and `env` are step-scoped. A job-level `env`
    that names one makes the workflow invalid, which surfaces as a run with
    zero jobs rather than as a parse error any YAML loader would catch.
    """
    workflow = yaml.safe_load((WORKFLOWS / path).read_text())
    for name, job in (workflow.get("jobs") or {}).items():
        for key, value in (job.get("env") or {}).items():
            assert not re.search(
                r"\$\{\{\s*(runner|steps|job|env)\.", str(value)
            ), f"{path}: job {name} env {key} uses a step-only context"


def test_hip_alias_points_at_the_pip_runtime(tmp_path, monkeypatch):
    lib_dir = tmp_path / "_rocm_sdk_core" / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libamdhip64.so.7").write_text("fixture", encoding="utf-8")
    monkeypatch.setattr(driver, "find_pip_sdk_lib_dirs", lambda: [lib_dir])

    driver.link_unversioned_hip_runtime()

    alias = lib_dir / "libamdhip64.so"
    # hip-python dlopens the unversioned name; it must be the same file torch
    # already loaded, not a second HIP from the artifact tree.
    assert alias.is_symlink()
    assert alias.resolve() == (lib_dir / "libamdhip64.so.7").resolve()


def test_hip_alias_leaves_an_existing_unversioned_library_alone(tmp_path, monkeypatch):
    lib_dir = tmp_path / "_rocm_sdk_core" / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libamdhip64.so.7").write_text("fixture", encoding="utf-8")
    (lib_dir / "libamdhip64.so").write_text("already here", encoding="utf-8")
    monkeypatch.setattr(driver, "find_pip_sdk_lib_dirs", lambda: [lib_dir])

    driver.link_unversioned_hip_runtime()

    assert (lib_dir / "libamdhip64.so").read_text() == "already here"


def test_kpack_archives_are_refreshed_with_the_fetched_build():
    source = Path(driver.__file__).read_text(encoding="utf-8")
    override = source.index("override_bundled_rccl(rccl_library.parent)")
    kpack = source.index("setup_kpack_device_code(artifact_dir)")
    build = source.index("m2n_library = build_m2n_library(")
    # Swapping librccl without its device code leaves ranks on nightly kernels.
    assert override < kpack < build


def test_failures_echo_the_log_into_the_step_output(tmp_path, caplog):
    log_path = tmp_path / "build.log"
    log_path.write_text("line one\nthe real compiler error\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        driver.fail("build failed (exit 2)", log_path)
    assert "the real compiler error" in caplog.text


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
