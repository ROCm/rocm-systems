"""Unit tests for the nccl.m2n Python-check CI driver and its workflow wiring.

The checks themselves are owned by
`projects/rccl/contrib/nccl_m2n/scripts/py_check.sh` and
`configs/tests/nccl-m2n-py.yaml` in tRCCL. These tests pin the driver to the
former, which is in this repo, so a change there cannot silently diverge.
"""

import json
import os
import re
import signal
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
import test_nccl_m2n as driver  # noqa: E402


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
    assert args[args.index("--tensor-dims") + 1] == "8008,8008,17"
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


@pytest.mark.parametrize("trap_sigterm", [False, True])
def test_timeout_reaps_descendant_ranks_not_just_the_launcher(tmp_path, trap_sigterm):
    """mpirun's ranks outlive a kill aimed at mpirun, and they hold the GPUs.

    The trapping case is the one that bites: the launcher dies on SIGTERM, so
    waiting on it succeeds while the rank is still running.
    """
    marker = tmp_path / "rank.pid"
    trap = 'trap "" TERM; ' if trap_sigterm else ""
    # Stand in for mpirun: a launcher whose child outlives it, like a rank.
    script = f"sh -c '{trap}echo $$ > {marker}; sleep 120' & sleep 120"
    with pytest.raises(subprocess.TimeoutExpired):
        driver.run_logged(["sh", "-c", script], tmp_path / "run.log", timeout=3)

    pid = int(marker.read_text().strip())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    os.kill(pid, signal.SIGKILL)
    pytest.fail(f"rank {pid} survived the timeout and would hold a GPU")


def test_nccl4py_gets_an_explicit_library_path(monkeypatch, tmp_path):
    lib_dir = tmp_path / "_rocm_sdk_libraries" / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "librccl.so.1").write_text("fixture", encoding="utf-8")
    monkeypatch.setattr(driver, "find_pip_sdk_lib_dirs", lambda: [lib_dir])
    # Set it, so the assertion below proves the pop rather than the host.
    monkeypatch.setenv("ROCM_PATH", "/opt/rocm")

    env = driver.check_environment(tmp_path / "m2n")

    # nccl4py never reads NCCL_M2N_RCCL_LIBRARY, and none of its fallbacks can
    # find a wheel that ships the soname only.
    assert env["NCCL_LIBRARY"] == str(lib_dir / "librccl.so.1")
    assert env["NCCL_LIBRARY"] == env["NCCL_M2N_RCCL_LIBRARY"]
    # py_env.sh warns that a second HIP ahead of torch's aborts the process.
    assert "ROCM_PATH" not in env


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
    steps = workflow["jobs"]["test_nccl_m2n"]["steps"]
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
    steps = workflow["jobs"]["test_nccl_m2n"]["steps"]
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
    steps = workflow["jobs"]["test_nccl_m2n"]["steps"]
    installs = next(s for s in steps if "Install PyTorch" in s.get("name", ""))
    # `uv venv` seeds no pip, and build_and_install_wheels shells out to it.
    assert "uv pip install pip " in installs["run"]
    assert '"-m",\n            "pip",' in Path(driver.__file__).read_text()


def test_workflow_installs_numpy_the_no_deps_wheels_need():
    workflow = yaml.safe_load(
        (WORKFLOWS / "therock-rccl-test-nccl-m2n.yml").read_text()
    )
    steps = workflow["jobs"]["test_nccl_m2n"]["steps"]
    installs = next(s for s in steps if "Install PyTorch" in s.get("name", ""))
    # Both wheels declare numpy and nccl.core imports it, but pip_install
    # passes --no-deps, so nothing else in this venv would pull it in.
    assert "numpy" in installs["run"].split()
    assert '"--no-deps"' in Path(driver.__file__).read_text()


def test_wheels_are_staged_outside_any_git_repository():
    workflow = yaml.safe_load(
        (WORKFLOWS / "therock-rccl-test-nccl-m2n.yml").read_text()
    )
    steps = workflow["jobs"]["test_nccl_m2n"]["steps"]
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


def _cpp(ranks: int = 8) -> dict[str, driver.Check]:
    checks = driver.cpp_checks_for(ranks, Path("/bin"), Path("/m2n"))
    return {c.name: c for c in checks}


def test_cpp_lane_runs_the_eight_pr_gate_checks():
    assert set(_cpp()) == {
        "basic_api_test_local_pack",
        "basic_api_test_local_direct",
        "reshard_bench_pack_cross_dim",
        "reshard_bench_direct_cross_dim",
        "reshard_bench_pipe_cross_dim",
        "reshard_batch_bench_mixed_dims",
        "reshard_model_bench_qwen3_32b_tp4_to_tp4",
        "reshard_model_bench_qwen3_32b_tp2pp2_to_tp1dp4",
    }


@pytest.mark.parametrize("copy", ["pack", "direct"])
def test_gtests_drive_the_node_without_mpi(copy):
    check = _cpp()[f"basic_api_test_local_{copy}"]
    # basic_api_test_local takes the node's GPUs itself, so no launcher.
    assert check.under_mpi is False
    assert check.interpreted is False
    assert check.args[:3] == ["/bin/basic_api_test_local", "-N", "8"]
    assert check.args[-4:] == ["--algorithm", "direct", "--copy-algorithm", copy]


@pytest.mark.parametrize("copy", ["pack", "direct", "pipe"])
def test_each_copy_algorithm_gets_a_validated_bench(copy):
    check = _cpp()[f"reshard_bench_{copy}_cross_dim"]
    assert check.under_mpi is True
    assert check.interpreted is False
    assert "--validate" in check.args
    assert check.args[check.args.index("--copy-algorithm") + 1] == copy
    assert check.args[check.args.index("--tensor-dims") + 1] == "136,136,129"


@pytest.mark.parametrize(
    "name",
    [
        "reshard_model_bench_qwen3_32b_tp4_to_tp4",
        "reshard_model_bench_qwen3_32b_tp2pp2_to_tp1dp4",
    ],
)
def test_model_bench_points_at_configs_that_exist(name):
    m2n_dir = RCCL_ROOT / "contrib" / "nccl_m2n"
    checks = {c.name: c for c in driver.cpp_checks_for(8, Path("/bin"), m2n_dir)}
    check = checks[name]
    for flag in ("--model-config", "--system-config"):
        assert Path(check.args[check.args.index(flag) + 1]).is_file()


def test_the_replica_model_run_sends_whole_weights_to_each_replica():
    """TP1 across DP4 is the only topology here that duplicates a parameter."""
    check = _cpp()["reshard_model_bench_qwen3_32b_tp2pp2_to_tp1dp4"]
    system = json.loads(
        (
            RCCL_ROOT
            / "contrib"
            / "nccl_m2n"
            / driver.SCRIPTS_CONFIG_DIR
            / "amd-qwen3-32b-tp2pp2-to-tp1dp4-8gpus-mi355.json"
        ).read_text()
    )
    assert system["train"]["tp_size"] == 2
    assert system["train"]["pp_size"] == 2
    assert system["generation"]["tp_size"] == 1
    assert system["generation"]["dp_size"] == 4
    # Both sides together have to fill the node, or the bench stalls on a rank
    # that never joins.
    assert system["train"]["num_gpus"] + system["generation"]["num_gpus"] == 8
    assert "--validate" in check.args
    assert check.args[check.args.index("--gpus-per-node") + 1] == "8"


def test_mpi_gtest_and_two_node_stay_in_the_nightly(tmp_path, monkeypatch):
    names = " ".join(_cpp())
    assert "basic_api_test_mpi" not in names

    # The "tests" target builds it anyway, which costs a HIP link nothing runs.
    recorded: list[list[str]] = []

    def record(command, log_path, **_kwargs):
        recorded.append(command)
        return 0

    monkeypatch.setattr(driver, "run_logged", record)
    monkeypatch.setattr(driver, "verify_artifact_tree", lambda _: None)
    monkeypatch.setattr(
        driver, "find_rccl_library", lambda _: tmp_path / "lib" / "librccl.so"
    )
    bin_dir = tmp_path / "mk" / "bin"
    bin_dir.mkdir(parents=True)
    for binary in ("basic_api_test_local", "reshard_bench"):
        (bin_dir / binary).touch()
    driver.build_m2n_binaries(tmp_path, tmp_path, tmp_path, "gfx950", tmp_path)

    targets = recorded[0]
    assert "basic_api_test_local" in targets
    assert "tests" not in targets
    assert "basic_api_test_mpi" not in targets


def test_cpp_lane_uses_the_artifact_rccl_not_the_pip_one(tmp_path):
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "librccl.so").write_text("fixture", encoding="utf-8")
    env = driver.cpp_environment(tmp_path, tmp_path / "mk")
    assert str(tmp_path / "lib") in env["LD_LIBRARY_PATH"]
    assert "NCCL_LIBRARY" not in env


def test_apt_install_retries_and_refreshes_the_index():
    """A rotated archive 404s a stale index, which is transient, not a defect."""
    workflow = yaml.safe_load(
        (WORKFLOWS / "therock-rccl-test-nccl-m2n.yml").read_text()
    )
    steps = workflow["jobs"]["test_nccl_m2n"]["steps"]
    run = next(s for s in steps if "Install build" in s.get("name", ""))["run"]
    assert "--fix-missing" in run
    # Bounded, and the index is refreshed inside the loop rather than once.
    assert re.search(r"for attempt in 1 2 3", run)
    loop = run[run.index("for attempt") :]
    assert "apt-get update" in loop
    assert "exit 1" in run


def test_apt_step_is_valid_bash():
    workflow = yaml.safe_load(
        (WORKFLOWS / "therock-rccl-test-nccl-m2n.yml").read_text()
    )
    steps = workflow["jobs"]["test_nccl_m2n"]["steps"]
    run = next(s for s in steps if "Install build" in s.get("name", ""))["run"]
    result = subprocess.run(["bash", "-n"], input=run, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# Each C++ binary and the source that prints its success line. The gtests are
# absent: their marker comes from googletest, not from a file in this repo.
BENCH_SOURCES = {
    "reshard_bench": "reshard_bench.cc",
    "reshard_batch_bench_user_window": "reshard_batch_bench_user_window.cu",
    "reshard_model_bench": "reshard_model_bench.cu",
}


@pytest.mark.parametrize("check", driver.cpp_checks_for(8, Path("/bin"), Path("/m2n")))
def test_every_cpp_marker_is_a_string_its_binary_prints(check):
    """A marker the binary never prints fails every run, however healthy."""
    source = BENCH_SOURCES.get(Path(check.args[0]).name)
    if source is None:
        return
    text = (RCCL_ROOT / "contrib" / "nccl_m2n" / "benchmarks" / source).read_text()
    assert check.marker in text, f"{check.name} waits for a line {source} never prints"


def test_fork_pull_requests_do_not_start_a_run():
    workflow = yaml.safe_load((WORKFLOWS / "therock-rccl-ci.yml").read_text())
    guard = workflow["jobs"]["setup"]["if"]
    # A fork cannot push artifacts, so the build-to-test handoff cannot work.
    assert "head.repo.fork" in guard


def test_only_the_pipe_bench_opts_into_the_experimental_flag():
    by_name = {c.name: c for c in driver.cpp_checks_for(8, Path("/bin"), Path("/m2n"))}
    pipe = by_name["reshard_bench_pipe_cross_dim"]
    # ncclReshard rejects PIPE on ROCm as not yet validated without this.
    assert pipe.env == {"NCCL_M2N_ENABLE_EXPERIMENTAL": "1"}
    others = [c for n, c in by_name.items() if n != "reshard_bench_pipe_cross_dim"]
    assert all(c.env == {} for c in others)


def test_a_checks_own_env_reaches_its_ranks(tmp_path, monkeypatch):
    recorded: list[list[str]] = []
    monkeypatch.setattr(
        driver,
        "run_logged",
        lambda command, log_path, **_: recorded.append(command) or 0,
    )
    (tmp_path / "logs").mkdir()
    name = "reshard_bench_pipe_cross_dim"
    (tmp_path / "logs" / f"{name}.log").write_text("*** VALIDATION PASSED ***")
    check = {c.name: c for c in driver.cpp_checks_for(8, Path("/bin"), Path("/m2n"))}[
        name
    ]

    driver.run_check(check, 8, tmp_path, {})

    command = recorded[0]
    forwarded = {command[i + 1] for i, a in enumerate(command) if a == "-x"}
    assert "NCCL_M2N_ENABLE_EXPERIMENTAL" in forwarded


@pytest.mark.parametrize("ranks", [12, 16])
def test_cpp_lane_requires_exactly_eight_ranks(ranks):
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
            "--lane",
            "cpp",
            "--gtest-dir",
            ".",
        ],
        capture_output=True,
        text=True,
        env={**os.environ},
    )
    assert result.returncode != 0
    assert "exactly 8 ranks" in result.stderr


def test_fail_hoists_the_first_diagnostic_above_the_backtrace(tmp_path, caplog):
    log_path = tmp_path / "run.log"
    log_path.write_text(
        "starting up\n"
        "Failed, NCCL error reshard_bench.cc:353 'invalid usage'\n"
        + "\n".join(f"[host:{i}] [ 3] /lib/libc.so.6(abort)" for i in range(200)),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        driver.fail("bench failed", log_path)
    # The tail alone would be 100 lines of backtrace.
    assert "reshard_bench.cc:353" in caplog.text


@pytest.mark.parametrize(
    "ranks,fits", [(8, True), (12, False), (16, True), (24, False)]
)
def test_python_rank_counts_must_divide_the_sharded_dimension(ranks, fits):
    assert driver.py_ranks_fit_the_bench(ranks) is fits


def test_dims_whose_shards_share_a_byte_pattern_are_rejected():
    """8000,8000,16 shipped first and defeats --validate on the destination.

    Every destination shard of that tensor holds the same bytes, so the bench
    accepts a shard delivered to the wrong rank.
    """
    assert driver.shard_shifts_are_distinct((8000, 8000, 16), 1, 4) is False
    # The same tensor is fine on the source dimension, which is why this went
    # unnoticed: only the destination is compared.
    assert driver.shard_shifts_are_distinct((8000, 8000, 16), 0, 4) is True
    # A dimension the shard count does not divide is not a usable shape.
    assert driver.shard_shifts_are_distinct((8008, 8008, 17), 1, 3) is False


def test_both_sharded_dimensions_of_the_lane_tensor_stay_distinct():
    for dim in (driver.PY_BENCH_SRC_SHARD_DIM, driver.PY_BENCH_DST_SHARD_DIM):
        assert driver.shard_shifts_are_distinct(driver.PY_BENCH_TENSOR_DIMS, dim, 4)


@pytest.mark.parametrize(
    "dims,shard_dim",
    [((136, 136, 129), 1), ((136, 136), 1), ((520, 264), 1), ((1032, 1032), 1)],
)
def test_the_cpp_bench_shapes_keep_their_destination_shards_apart(dims, shard_dim):
    assert driver.shard_shifts_are_distinct(dims, shard_dim, 4)


@pytest.mark.parametrize("ranks", [12, 24])
def test_py_lane_rejects_ranks_the_bench_cannot_shard(ranks):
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
            "--lane",
            "py",
        ],
        capture_output=True,
        text=True,
        env={**os.environ},
    )
    # Rejected up front, not after the library and both wheels are built.
    assert result.returncode != 0
    assert "do not divide" in result.stderr


def test_the_bench_check_uses_the_dims_the_guard_validates():
    check = {c.name: c for c in driver.checks_for(8, Path("/m2n"))}["bench_np8"]
    dims = check.args[check.args.index("--tensor-dims") + 1]
    assert dims == ",".join(str(d) for d in driver.PY_BENCH_TENSOR_DIMS)
    shard = check.args[check.args.index("--src-shard-dim") + 1]
    assert shard == str(driver.PY_BENCH_SRC_SHARD_DIM)


@pytest.mark.parametrize(
    "output,passes",
    [
        ("worldSize=8, devices=8\n[  PASSED  ] 249 tests.\n", True),
        # A node showing fewer GPUs runs nothing and still exits zero.
        ("[  PASSED  ] 0 tests.\n", False),
        ("worldSize=4, devices=4\n[  PASSED  ] 12 tests.\n", False),
    ],
)
def test_gtest_check_requires_a_full_world_and_real_tests(
    tmp_path, monkeypatch, output, passes
):
    monkeypatch.setattr(driver, "run_logged", lambda command, log_path, **_: 0)
    (tmp_path / "logs").mkdir()
    name = "basic_api_test_local_pack"
    (tmp_path / "logs" / f"{name}.log").write_text(output, encoding="utf-8")
    check = {c.name: c for c in driver.cpp_checks_for(8, Path("/bin"), Path("/m2n"))}[
        name
    ]

    assert driver.run_check(check, 8, tmp_path, {}) is passes


@pytest.mark.parametrize("field", ["notify_email", "notify_webhook"])
def test_pull_request_notification_suppression_survives_falsy_empty_string(field):
    """`A && '' || C` falls through, because the empty string is falsy."""
    workflow = yaml.safe_load((WORKFLOWS / "therock-rccl-ci.yml").read_text())
    expr = workflow["jobs"]["therock-ci-linux"]["with"][field]
    assert "!= 'pull_request'" in expr
    # The empty string has to be the last fallback, not the true branch.
    assert expr.rstrip(" }").endswith("|| ''")


def test_the_suite_list_is_handed_from_setup_to_the_linux_workflow():
    """Reverting this to inputs.test_suites leaves the per-family planner with
    no changed files, so a pull request would select nothing and still be green."""
    workflow = yaml.safe_load((WORKFLOWS / "therock-rccl-ci.yml").read_text())
    value = workflow["jobs"]["therock-ci-linux"]["with"]["test_suites"]
    assert "needs.setup.outputs.test_suites" in value


def _run_main(tmp_path, monkeypatch, failing: set[str]) -> tuple[int, list[str]]:
    """Drive main() with the build and launch steps stubbed out."""
    order: list[str] = []

    def note(name, result=None):
        def _stub(*_a, **_k):
            order.append(name)
            return result

        return _stub

    monkeypatch.setattr(driver, "find_rccl_library", lambda d: d / "lib" / "librccl.so")
    monkeypatch.setattr(driver, "override_bundled_rccl", note("override"))
    monkeypatch.setattr(driver, "setup_kpack_device_code", note("kpack"))
    monkeypatch.setattr(driver, "link_unversioned_hip_runtime", note("hip-alias"))
    monkeypatch.setattr(
        driver,
        "build_m2n_library",
        note("build-lib", tmp_path / "mk/lib/libnccl_m2n.so"),
    )
    monkeypatch.setattr(
        driver, "build_m2n_binaries", note("build-bin", tmp_path / "mk/bin")
    )
    monkeypatch.setattr(driver, "build_and_install_wheels", note("wheels"))
    monkeypatch.setattr(driver, "cpp_environment", lambda *a: {})
    monkeypatch.setattr(driver, "check_environment", lambda *a: {})
    monkeypatch.setattr(driver, "write_github_summary", lambda report: None)
    monkeypatch.setattr(
        driver, "run_check", lambda check, *a: check.name not in failing
    )

    code = driver.main(
        [
            "--artifact-dir",
            str(tmp_path),
            "--rccl-source",
            str(tmp_path),
            "--work-dir",
            str(tmp_path / "work"),
            "--ranks",
            "8",
            "--lane",
            "all",
            "--gtest-dir",
            str(tmp_path),
        ]
    )
    return code, order


def test_main_reports_failure_when_any_check_fails(tmp_path, monkeypatch):
    code, _ = _run_main(tmp_path, monkeypatch, failing={"dtensor_pg_np8"})
    assert code == 1


def test_main_reports_success_when_every_check_passes(tmp_path, monkeypatch):
    code, _ = _run_main(tmp_path, monkeypatch, failing=set())
    assert code == 0


def test_main_refreshes_kpack_between_the_override_and_the_wheels(
    tmp_path, monkeypatch
):
    _, order = _run_main(tmp_path, monkeypatch, failing=set())
    # Swapping librccl without its device code leaves ranks on nightly kernels.
    assert order.index("override") < order.index("kpack") < order.index("wheels")
    # The C++ lane links the artifact RCCL, so it runs before the pip runtime moves.
    assert order.index("build-bin") < order.index("override")
