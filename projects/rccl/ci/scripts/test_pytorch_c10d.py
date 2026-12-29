#!/usr/bin/env python3
"""Run PyTorch distributed test suites against CI-built RCCL.

This script handles:
  1. Discovering the CI-built librccl.so in the artifact directory
  2. Replacing PyTorch's pip-bundled librccl.so with the CI-built version
  3. Cloning the matching PyTorch test sources (sparse checkout)
  4. Running pytest on one suite of PyTorch distributed tests (SUITES)

Usage from GitHub Actions:
  python projects/rccl/ci/scripts/test_pytorch_c10d.py \
      --artifact-dir ./build \
      --pytorch-src ./pytorch-src \
      --suite c10d_nccl \
      --results-log ./pytorch_c10d_results.log
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from rccl_ci_utils import (
    SetupFailureReport,
    find_pip_sdk_lib_dirs,
    find_rccl_library,
    override_bundled_hip_runtime,
    override_bundled_hsa_runtime,
    override_bundled_rccl,
    parse_junit_xml,
    quarantine_rocm_sysdeps,
    reconcile_soname_versions,
    send_email_report,
    send_teams_webhook,
    set_github_output,
    setup_kpack_device_code,
    write_github_summary,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PYTORCH_REPO = "https://github.com/pytorch/pytorch.git"

# OSS c10d tests that still reach RCCL via the default nccl backend
# (AICOMRCCL-4001); "file::Class" runs one class.
SMOKE_TARGETS = (
    "test_c10d_nccl.py",
    "test_c10d_ops_nccl.py",
)
ALL_TARGETS = SMOKE_TARGETS + (
    # The rest of the file is CPU, fake process group or compile-only.
    "test_c10d_functional_native.py::TestWithNCCL",
    "test_c10d_spawn_nccl.py",
    "test_c10d_object_collectives.py",
)

# Each must run under exactly this name; -k matches substrings, so more run.
SMOKE_TESTS = [
    # test_c10d_nccl.py
    "test_init_wo_backend_str",
    "test_init_with_idx",
    "test_set_nccl_pg_timeout_backend0",
    # test_c10d_ops_nccl.py
    "test_empty_tensors",
    "test_broadcast_ops",
    "test_allreduce_ops",
    "test_reduce_ops",
    "test_allgather_ops",
    "test_allgather_base_ops",
    "test_gather_ops",
    "test_scatter_ops",
    "test_reduce_scatter_ops",
    "test_reduce_scatter_base_ops",
    "test_all_gather_v",
    "test_reduce_scatter_v",
    "test_alltoall_ops_with_cudafree_race",
    "test_barrier",
    "test_send_recv",
    "test_reduce_op_premul_sum",
]

# Fewest tests that must run (pass or fail) per file, so a file upstream
# empties or breaks fails the all scope.
ALL_MIN_RAN = {
    "test_c10d_nccl.py": 5,
    "test_c10d_ops_nccl.py": 28,
    "test_c10d_functional_native.py": 16,
    "test_c10d_spawn_nccl.py": 9,
    "test_c10d_object_collectives.py": 13,
}

# Nightly c10d_nccl2 tier. nccl2 is the only NCCL backend in OSS PyTorch,
# and test_c10d_ops_nccl.py covers none of comm split, shrink, subgroups,
# nonblocking communicators or per-group config. Short classes that do not
# depend on each other.
NCCL2_SMOKE_TARGETS = tuple(f"test_c10d_nccl2.py::{cls}" for cls in (
    "ProcessGroupNCCL2CommPtrTest",
    "ProcessGroupNCCL2EagerNewGroupTest",
    "ProcessGroupNCCL2ShrinkTest",
    "ProcessGroupNCCL2ConfigTest",
    "ProcessGroupNCCL2NonblockingTest",
))
NCCL2_SMOKE_TESTS = (
    "test_comm_ptr",
    "test_new_group_with_nonmembers",
    "test_shrink_group",
    "test_collective_with_config",
    "test_collectives_with_nonblocking_communicator",
    "test_split_with_nonblocking_communicator",
    "test_shrink_with_nonblocking_communicator",
)

REPORT_SUBJECT = "RCCL PyTorch c10d Test"

setup_report = SetupFailureReport(REPORT_SUBJECT)


def target_file(target: str) -> str:
    """The file part of a pytest target: "f.py::Class" -> "f.py"."""
    return target.split("::", 1)[0]


@dataclass(frozen=True)
class Suite:
    """One pytest invocation over a fixed set of PyTorch distributed tests.

    Each suite runs as its own CI job, with its own known-failure list and
    its own floors on how many tests must run.
    """

    name: str
    # pytest targets under test/distributed for the full ("all") run;
    # "file::Class" runs one class.
    targets: tuple[str, ...]
    known_failures_file: str
    # Stem for the log, JUnit XML and summary written next to --results-log.
    artifact_stem: str
    # Subject of the email and Teams reports.
    report_subject: str
    # Fewest tests that must run (pass or fail) per file in the full run.
    # A file not listed must run at least one: a file that is all skips or
    # fails to import gives no coverage, and must not count as a pass.
    min_ran: dict[str, int] = field(default_factory=dict)
    # -k expression for the full run, or None for every collected test.
    k_expr: str | None = None
    # Smoke tier: the tests that must each run under exactly that name, and
    # the targets that hold them. None when the suite has no smoke tier.
    smoke_tests: tuple[str, ...] | None = None
    smoke_targets: tuple[str, ...] | None = None

    @property
    def files(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(map(target_file, self.targets)))

    def floors(self) -> dict[str, int]:
        return {f: self.min_ran.get(f, 1) for f in self.files}

    def is_smoke(self, test_scope: str) -> bool:
        """Suites with no smoke tier run in full under the smoke scope."""
        return test_scope == "smoke" and self.smoke_tests is not None

    def targets_for(self, test_scope: str) -> tuple[str, ...]:
        if self.is_smoke(test_scope):
            return self.smoke_targets or self.targets
        return self.targets


SUITES: dict[str, Suite] = {
    s.name: s
    for s in (
        # Keeps its pre-suite artifact names, report subject and bare-name
        # known_failures.json, which the CI dashboard reads.
        Suite(
            name="c10d_nccl",
            targets=ALL_TARGETS,
            known_failures_file="known_failures.json",
            artifact_stem="pytorch_c10d",
            report_subject=REPORT_SUBJECT,
            min_ran=ALL_MIN_RAN,
            k_expr="not NCCLTraceTestDumpOnTimeout",
            smoke_tests=tuple(SMOKE_TESTS),
            smoke_targets=SMOKE_TARGETS,
        ),
        # Nonblocking comms, comm split/shrink, per-collective config, the
        # enqueue re-architecture and cost simulation: newer NCCL APIs and
        # flags PyTorch is turning on. ROCM-32626, 33626, 33627 (AIPYTORCH-1369).
        Suite(
            name="c10d_nccl2",
            targets=("test_c10d_nccl2.py",),
            # Floors here and below are about 90% of the tests that ran in
            # a full run on torch 2.17 nightly 20261211, 8x MI300X: 279 of 330
            # ran, 51 skipped on ROCm, this GPU count or a missing package.
            min_ran={"test_c10d_nccl2.py": 251},
            known_failures_file="known_failures_c10d_nccl2.json",
            artifact_stem="pytorch_c10d_nccl2",
            report_subject="RCCL PyTorch c10d_nccl2 Test",
            smoke_tests=NCCL2_SMOKE_TESTS,
            smoke_targets=NCCL2_SMOKE_TARGETS,
        ),
        # Symmetric-memory allocation, import and teardown. ROCM-33022
        # (AIPYTORCH-1501).
        Suite(
            name="symmetric_memory",
            targets=("test_symmetric_memory.py",),
            # 102 of 223 ran, with the AsyncTP timeout below stopping 10
            # more; 111 skip on ROCm, this GPU count or a missing package.
            min_ran={"test_symmetric_memory.py": 91},
            known_failures_file="known_failures_symmetric_memory.json",
            artifact_stem="pytorch_symmetric_memory",
            report_subject="RCCL PyTorch symmetric_memory Test",
            # Fails in every run: Kineto records no barrier events
            # (ROCM-31102), not RCCL. It runs first in SymmetricMemoryTest, and
            # PyTorch then skips the rest of the class. PyTorch CI continues
            # past a failing test in a new process; deselecting it lets the
            # rest of the class run here too.
            k_expr="not test_alloc_rendezvous_on_current_stream",
        ),
        # Many communicators alive at once (device meshes, FSDP/HSDP groups)
        # and RCCL's INFO log read as a contract. ROCM-33640, 33092. The files
        # are those named in AIPYTORCH-1567 and changed by the PyTorch
        # /dev/shm workaround PRs (#198299, #198301, #198302, #200632,
        # #202272, #202274).
        Suite(
            name="fsdp_dtensor",
            targets=(
                "_composable/fsdp/test_fully_shard_comm.py",
                "_composable/fsdp/test_fully_shard_frozen.py",
                "_composable/fsdp/test_fully_shard_mixed_precision.py",
                "_composable/fsdp/test_fully_shard_training.py",
                "_composable/test_composability/test_pp_composability.py",
                "fsdp/test_fsdp_hybrid_shard.py",
                "fsdp/test_fsdp_tp_integration.py",
                "fsdp/test_hsdp_dtensor_state_dict.py",
                "tensor/test_redistribute.py",
                "tensor/test_utils.py",
                "tensor/test_view_ops.py",
                "test_composability.py",
            ),
            # 590 of 606 ran; the rest skip on ROCm or this GPU count.
            # PYTORCH_TESTING_DEVICE_ONLY_FOR leaves out 32 CPU variants.
            min_ran={
                "_composable/fsdp/test_fully_shard_comm.py": 84,
                "_composable/fsdp/test_fully_shard_frozen.py": 3,
                "_composable/fsdp/test_fully_shard_mixed_precision.py": 28,
                "_composable/fsdp/test_fully_shard_training.py": 62,
                "_composable/test_composability/test_pp_composability.py": 23,
                "fsdp/test_fsdp_hybrid_shard.py": 6,
                "fsdp/test_fsdp_tp_integration.py": 2,
                "fsdp/test_hsdp_dtensor_state_dict.py": 7,
                "tensor/test_redistribute.py": 117,
                "tensor/test_utils.py": 61,
                "tensor/test_view_ops.py": 115,
                "test_composability.py": 18,
            },
            known_failures_file="known_failures_fsdp_dtensor.json",
            artifact_stem="pytorch_fsdp_dtensor",
            report_subject="RCCL PyTorch fsdp_dtensor Test",
        ),
    )
}


def case_key(case: dict) -> str:
    """"Class.test" for a JUnit testcase, without the module path."""
    cls = case["classname"].rsplit(".", 1)[-1]
    return f"{cls}.{case['name']}" if cls else case["name"]


def is_known(case: dict, known_set: set[str]) -> bool:
    """Known failures are keyed by bare name, or by Class.test where a name
    occurs in more than one file."""
    return case["name"] in known_set or case_key(case) in known_set


def file_of(case: dict, files) -> str | None:
    """Which of `files` a JUnit testcase came from.

    Uses the testcase's file attribute (junit_family=xunit1), else the module
    in its dotted classname, e.g. "test.distributed.tensor.test_utils.T".
    The file attribute is where the test method is defined, which for one
    inherited from torch.testing is outside the suite; the classname still
    names the suite file. How much of that path is present depends on
    pytest's rootdir, so match on dot boundaries and take the longest:
    "test_composability" is both a file and the directory holding
    test_pp_composability.py.
    """
    by_length = sorted(files, key=len, reverse=True)
    path = case.get("file", "").replace("\\", "/")
    if path:
        hit = next((f for f in by_length if path == f or path.endswith("/" + f)), None)
        if hit:
            return hit
    dotted = f".{case['classname']}."
    return next((f for f in by_length
                 if f".{f.removesuffix('.py').replace('/', '.')}." in dotted), None)


def ran(case: dict) -> bool:
    return case["outcome"] in ("passed", "failed")


def not_run_after_failure(case: dict) -> bool:
    """Whether PyTorch skipped the test because an earlier one in its class
    failed: its persistent multi-process test classes skip every remaining
    test then ("Previous test failed, skipping"). A failed testcase can carry
    that skip too; see distinct_tests()."""
    skip = case["message"] if case["outcome"] == "skipped" else case.get("skip_message", "")
    return skip.startswith("Previous test failed")


def distinct_tests(cases: list[dict]) -> list[dict]:
    """One testcase per test.

    pytest writes two for a test whose call fails and whose teardown then
    errors; a failure in either record counts. It gives a class's teardown
    error to the class's last test, so when that test was skipped after an
    earlier failure, its one testcase holds both the skip and the error,
    typically "ranks [...] did not exit within 300s" from workers the earlier
    failure left hung. That test did not run, and the earlier failure is
    judged on its own.
    """
    tests: dict[tuple, dict] = {}
    for c in cases:
        if c["outcome"] == "failed" and not_run_after_failure(c):
            c = {**c, "outcome": "skipped", "message": c["skip_message"]}
        key = (c.get("file", ""), c["classname"], c["name"])
        if key not in tests or c["outcome"] == "failed":
            tests[key] = c
    return list(tests.values())


def missing_smoke_tests(smoke_tests, cases: list[dict]) -> list[str]:
    """Smoke tests with no testcase of exactly that name that ran; a skipped
    test gives no coverage."""
    ran_names = {c["name"] for c in cases if ran(c)}
    return [t for t in smoke_tests if t not in ran_names]


def short_files(min_ran: dict[str, int], cases: list[dict]) -> list[str]:
    """Files in which fewer tests ran than their floor."""
    counts = Counter(file_of(c, min_ran) for c in cases if ran(c))
    return [f"{f}: {counts[f]} test(s) ran, expected at least {n}"
            for f, n in min_ran.items() if counts[f] < n]


def judge(suite: Suite, test_scope: str, cases: list[dict], known_set: set[str],
          returncode: int) -> dict:
    """Turn the JUnit testcases of one run of a suite into a verdict."""
    errors: list[str] = []
    cases = distinct_tests(cases)
    failed = [c for c in cases if c["outcome"] == "failed"]
    known_failed = [case_key(c) for c in failed if is_known(c, known_set)]
    unexpected_failed = [case_key(c) for c in failed if not is_known(c, known_set)]
    # Tests skipped after an earlier failure in their class did not run.
    # Report them apart from capability skips, so a known failure cannot
    # silently hide the rest of its class.
    not_run = [case_key(c) for c in cases
               if c["outcome"] == "skipped" and not_run_after_failure(c)]

    if suite.is_smoke(test_scope):
        missing = missing_smoke_tests(suite.smoke_tests, cases)
        if missing:
            errors.append(f"{len(missing)} smoke test(s) did not run "
                          f"(missing, renamed or skipped): {', '.join(missing)}")
        smoke_ran = len(suite.smoke_tests) - len(missing)
    else:
        errors.extend(short_files(suite.floors(), cases))
        smoke_ran = None
    if unexpected_failed:
        errors.append(f"{len(unexpected_failed)} unexpected failure(s)")

    # pytest exits 1 for test failures; anything else (interrupted, internal
    # or usage error, nothing collected) fails the run on its own.
    if returncode not in (0, 1):
        errors.append(f"pytest exited {returncode}")
    elif returncode == 1 and not failed:
        errors.append("pytest exited 1 but the JUnit XML records no failure")

    passed = [c for c in cases if c["outcome"] == "passed"]
    now_passing = sorted(k for k in known_set if any(is_known(c, {k}) for c in passed))
    return {
        "exit_code": 1 if errors else 0,
        "errors": errors,
        "known_failed": known_failed,
        "unexpected_failed": unexpected_failed,
        "now_passing": now_passing,
        "not_run_after_failure": not_run,
        "smoke_ran": smoke_ran,
        "ran_per_file": Counter(file_of(c, suite.files) for c in cases if ran(c)),
    }


def find_rocm_lib_dir(artifact_dir: Path) -> Path | None:
    """Find the dist/rocm/lib directory in artifacts."""
    for d in artifact_dir.rglob("dist/rocm/lib"):
        if d.is_dir():
            log.info("Found ROCm lib dir: %s", d)
            return d
    return None


def setup_ld_library_path(rccl_lib_dir: Path, rocm_lib_dir: Path | None) -> str:
    """Prepend RCCL and ROCm lib dirs to LD_LIBRARY_PATH."""
    parts = [str(rccl_lib_dir.resolve())]
    if rocm_lib_dir:
        parts.append(str(rocm_lib_dir.resolve()))
    sysdeps_lib = rccl_lib_dir.resolve() / "rocm_sysdeps" / "lib"
    if sysdeps_lib.is_dir():
        parts.append(str(sysdeps_lib))
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    if existing:
        parts.append(existing)
    new_path = ":".join(parts)
    os.environ["LD_LIBRARY_PATH"] = new_path
    log.info("LD_LIBRARY_PATH=%s", new_path)
    return new_path


def clone_pytorch_test_sources(pytorch_src: Path, targets: tuple[str, ...]) -> None:
    """Sparse-check-out test/ at the commit the installed torch was built from.

    The date in a nightly version string is the ROCm build date, not the
    PyTorch source date, so use torch.version.git_version instead.
    """
    import re

    import torch

    commit = torch.version.git_version
    log.info("PyTorch version: %s, git_version: %s", torch.__version__, commit)
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        log.error("torch.version.git_version is not a commit SHA; "
                  "cannot match test sources to the installed torch")
        sys.exit(1)

    log.info("Fetching PyTorch test sources at %s (sparse) into %s", commit, pytorch_src)
    pytorch_src.mkdir(parents=True, exist_ok=True)
    for cmd in (
        ["git", "init", "-q"],
        ["git", "remote", "add", "origin", PYTORCH_REPO],
        ["git", "sparse-checkout", "set", "test/"],
        ["git", "fetch", "--depth=1", "--filter=blob:none", "origin", commit],
        ["git", "checkout", "-q", "FETCH_HEAD"],
    ):
        subprocess.run(cmd, cwd=pytorch_src, check=True)

    dist_dir = pytorch_src / "test" / "distributed"
    missing = [f for f in map(target_file, targets) if not (dist_dir / f).exists()]
    if missing:
        log.error("Test files not found after clone: %s", ", ".join(missing))
        sys.exit(1)
    log.info("Test sources ready: %d file(s) under %s", len(targets), dist_dir)


def patch_missing_torch_modules() -> None:
    """Create stubs for internal torch modules missing from nightly wheels."""
    import torch

    torch_dir = Path(torch.__file__).parent
    strobelight_dir = torch_dir / "_strobelight"
    profiler_file = strobelight_dir / "compile_time_profiler.py"
    if not profiler_file.exists():
        log.info("Creating stub for torch._strobelight (missing from nightly wheel)")
        strobelight_dir.mkdir(parents=True, exist_ok=True)
        (strobelight_dir / "__init__.py").write_text("")
        profiler_file.write_text(
            "class StrobelightCompileTimeProfiler:\n"
            "    def __enter__(self): return self\n"
            "    def __exit__(self, *a): pass\n"
        )



def dev_shm_gib() -> float | None:
    """Size of /dev/shm in GiB, or None if it is not mounted."""
    try:
        st = os.statvfs("/dev/shm")
    except OSError:
        return None
    return st.f_blocks * st.f_frsize / 2**30


def check_dev_shm(expect_gib: float | None) -> float | None:
    """Log /dev/shm's size; exit if it is not the size the job asked for.

    The workflow sizes /dev/shm like PyTorch CI's, so that RCCL's per-
    communicator shared-memory use (ROCM-33640) hits the same ceiling here.
    If a runner or container change drops that limit, the job would still
    pass while testing nothing about it; refuse to start instead.
    """
    size = dev_shm_gib()
    log.info("/dev/shm: %s", f"{size:.2f} GiB" if size is not None else "not mounted")
    if expect_gib is not None:
        if size is None or abs(size - expect_gib) > 0.05 * expect_gib:
            log.error("/dev/shm is %s, expected %.1f GiB; is the container started "
                      "with --shm-size and without --ipc host?",
                      "missing" if size is None else f"{size:.2f} GiB", expect_gib)
            sys.exit(1)
    return size


def nccl_backend_description() -> str:
    """What the installed torch builds the default "nccl" backend from."""
    from torch.distributed import distributed_c10d as c10d

    aliased = getattr(c10d, "ProcessGroupNCCL", None) is getattr(c10d, "ProcessGroupNCCL2", object())
    legacy = getattr(c10d, "_NCCL_LEGACY_AVAILABLE", None)
    return (f"ProcessGroupNCCL is ProcessGroupNCCL2: {aliased}, "
            f"_NCCL_LEGACY_AVAILABLE: {legacy}")


def print_environment_info() -> None:
    """Print GPU and environment details for CI logs."""
    import torch

    log.info("PyTorch: %s", torch.__version__)
    log.info("CUDA/HIP available: %s", torch.cuda.is_available())
    log.info("GPU count: %s", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        log.info("  GPU %d: %s", i, torch.cuda.get_device_name(i))
    log.info("c10d NCCL backend: %s", nccl_backend_description())
    log.info("LD_LIBRARY_PATH: %s", os.environ.get("LD_LIBRARY_PATH", ""))


def run_tests(pytorch_src: Path, results_log: Path, suite: Suite,
              test_scope: str = "smoke") -> tuple[int, dict]:
    """Run pytest on one suite's targets and return (exit_code, summary_dict)."""
    miopen_cache = tempfile.mkdtemp(prefix="miopen_cache_")
    os.environ["MIOPEN_USER_DB_PATH"] = miopen_cache

    env = os.environ.copy()
    env["PYTHONPATH"] = str(pytorch_src / "test") + ":" + env.get("PYTHONPATH", "")
    # As PyTorch CI sets for its ROCm and CUDA jobs: only the GPU variants of
    # device-generic tests. The CPU variants don't use RCCL.
    env["PYTORCH_TESTING_DEVICE_ONLY_FOR"] = "cuda"

    junit_xml = results_log.parent / f"{suite.artifact_stem}_results.xml"

    smoke = suite.is_smoke(test_scope)
    targets = suite.targets_for(test_scope)
    if smoke:
        k_expr = " or ".join(suite.smoke_tests)
        # --timeout must exceed MultiProcContinuousTest's wait for its workers, or
        # a hung test's result is reported under the next test.
        env["DISTRIBUTED_TESTS_DEFAULT_TIMEOUT"] = "120"
        timeout = "300"
        log.info("Suite %s: running smoke tests (%d tests)", suite.name, len(suite.smoke_tests))
    else:
        k_expr = suite.k_expr
        timeout = "600"
        if test_scope == "smoke":
            log.info("Suite %s has no smoke tier; running all of it", suite.name)
        log.info("Suite %s: running all tests%s", suite.name,
                 f" matching -k {k_expr!r}" if k_expr else "")

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        *(str(pytorch_src / "test" / "distributed" / t) for t in targets),
        "-v",
        f"--timeout={timeout}",
        "--tb=short",
        f"--junitxml={junit_xml}",
        # Record each testcase's file, for the per-file floors.
        "-o", "junit_family=xunit1",
        # PyTorch's conftest otherwise leaves tests skipped at collection out
        # of the report; it asks JUnit runs to turn the plugin off.
        "-p", "no:prune_skips_plugin",
        # test_c10d_nccl.py asserts at import that its five tests exist; if
        # one is renamed, the other files must still run.
        "--continue-on-collection-errors",
    ]
    if k_expr:
        cmd += ["-k", k_expr]
    log.info("Running: %s", " ".join(cmd))

    with open(results_log, "w") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=pytorch_src,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        setup_report.tests_started()
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
        proc.wait()

    log.info("Test exit code: %d", proc.returncode)
    log.info("Results written to: %s", results_log)

    junit = {"passed": [], "cases": [], "error_details": []}
    if junit_xml.exists():
        log.info("Parsing JUnit XML: %s", junit_xml)
        junit = parse_junit_xml(junit_xml)
        if junit["error_details"]:
            log.info("Failure/error details from JUnit XML:")
            for detail in junit["error_details"]:
                log.info("  %s", detail)
    else:
        # No XML means no evidence any test ran; judge() fails the run.
        log.error("JUnit XML not found at %s", junit_xml)

    known_failures_file = Path(__file__).parent / suite.known_failures_file
    known_set: set[str] = set()
    if known_failures_file.exists():
        with open(known_failures_file) as f:
            known_data = json.load(f)
        known_set = set(known_data.get("tests", {}).keys())
        log.info("Loaded %d known failures from %s", len(known_set), known_failures_file.name)
    else:
        log.info("No known-failure list for suite %s (%s)", suite.name, known_failures_file.name)

    cases = junit["cases"]
    verdict = judge(suite, test_scope, cases, known_set, proc.returncode)
    for err in verdict["errors"]:
        log.error("%s", err)
    if verdict["unexpected_failed"]:
        log.error("Unexpected failures: %s", verdict["unexpected_failed"])
    elif verdict["known_failed"] and verdict["exit_code"] == 0:
        log.info("All %d failures are known — treating as PASSED", len(verdict["known_failed"]))
    if verdict["now_passing"]:
        log.warning(
            "%d known failure(s) now PASSING — consider removing from %s: %s",
            len(verdict["now_passing"]), suite.known_failures_file, verdict["now_passing"],
        )

    passed_tests = junit["passed"]
    not_run = verdict["not_run_after_failure"]
    skipped = sum(1 for c in distinct_tests(cases) if c["outcome"] == "skipped") - len(not_run)
    parts = []
    if passed_tests:
        parts.append(f"{len(passed_tests)} passed")
    if verdict["unexpected_failed"]:
        parts.append(f"{len(verdict['unexpected_failed'])} unexpected failures")
    if verdict["known_failed"]:
        parts.append(f"{len(verdict['known_failed'])} known failures")
    if not_run:
        parts.append(f"{len(not_run)} not run after an earlier failure in their class")
    if skipped:
        parts.append(f"{skipped} skipped")
    summary_line = ", ".join(parts) or "no tests ran"

    scope_files = dict.fromkeys(map(target_file, targets))
    summary = {
        "exit_code": verdict["exit_code"],
        "suite": suite.name,
        "test_scope": "smoke" if smoke else "all",
        "passed": passed_tests,
        "known_failed": verdict["known_failed"],
        "unexpected_failed": verdict["unexpected_failed"],
        "errors": verdict["errors"],
        "not_run_after_failure": not_run,
        "now_passing": verdict["now_passing"],
        "summary_line": summary_line,
        # For smoke, how many of the smoke tests actually ran; the dashboard
        # reads it from the "Collected:" line. Otherwise distinct testcases.
        "tests_run": (verdict["smoke_ran"] if smoke
                      else len({(c["classname"], c["name"]) for c in cases})),
        "expected_tests": len(suite.smoke_tests) if smoke else None,
        "ran_per_file": {f: verdict["ran_per_file"][f] for f in scope_files},
    }
    return verdict["exit_code"], summary


def generate_summary_report(summary: dict, rccl_lib: Path,
                            shm_gib: float | None = None) -> str:
    """Generate a plain-text summary report."""
    import torch

    suite = SUITES[summary["suite"]]
    status = "PASSED" if summary["exit_code"] == 0 else "FAILED"
    gpu_info = []
    for i in range(torch.cuda.device_count()):
        gpu_info.append(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

    lines = [
        f"{suite.report_subject} Report",
        f"{'=' * 40}",
        f"Status:     {status}",
        f"Suite:      {suite.name}",
        f"Test scope: {summary['test_scope']}",
        f"Date:       {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"",
        f"PyTorch:    {torch.__version__}",
        f"RCCL:       {rccl_lib}",
        f"GPUs:       {torch.cuda.device_count()}x {torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else 'N/A'}",
        f"c10d NCCL:  {nccl_backend_description()}",
        f"/dev/shm:   {f'{shm_gib:.2f} GiB' if shm_gib is not None else 'not mounted'}",
        f"",
        f"Results:    {summary['summary_line']}",
    ]

    if summary.get("expected_tests") is not None:
        lines.append(f"Collected:  {summary['tests_run']}/{summary['expected_tests']} expected smoke tests")
    lines.append("")

    if summary.get("ran_per_file"):
        lines.append("Tests run per file:")
        for f, n in summary["ran_per_file"].items():
            lines.append(f"  {n:4d}  {f}")
        lines.append("")

    if summary.get("errors"):
        lines.append("Verdict errors:")
        for err in summary["errors"]:
            lines.append(f"  {err}")
        lines.append("")

    unexpected = summary.get("unexpected_failed", [])
    known = summary.get("known_failed", [])

    if unexpected:
        lines.append(f"UNEXPECTED failures ({len(unexpected)}):")
        for name in unexpected:
            lines.append(f"  FAIL  {name}")
        lines.append("")

    if known:
        lines.append(f"Known failures ({len(known)}) — excluded from verdict:")
        for name in known:
            lines.append(f"  KNOWN {name}")
        lines.append("")

    now_passing = summary.get("now_passing", [])
    if now_passing:
        lines.append(f"Known failures that passed in this run ({len(now_passing)}); remove "
                     f"from {suite.known_failures_file} once they pass consistently:")
        for name in now_passing:
            lines.append(f"  PASS  {name}")
        lines.append("")

    not_run = summary.get("not_run_after_failure", [])
    if not_run:
        lines.append(f"NOT RUN ({len(not_run)}): skipped by PyTorch after an earlier "
                     "failure in the same test class, so these give no coverage:")
        for name in not_run:
            lines.append(f"  NOTRUN {name}")
        lines.append("")

    if summary["passed"]:
        lines.append(f"PASSED tests ({len(summary['passed'])}):")
        for name, duration in summary["passed"]:
            lines.append(f"  OK    {name:60s} {duration}")
        lines.append("")

    run_url = os.environ.get("GITHUB_SERVER_URL", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if run_url and repo and run_id:
        lines.append(f"CI run: {run_url}/{repo}/actions/runs/{run_id}")

    return "\n".join(lines)


# Most unexpected failures listed in the Teams message; the rest are in the
# full report.
TEAMS_MAX_LISTED = 20


def generate_teams_report(summary: dict) -> str:
    """The Teams message: the branch, the summary and the unexpected failures.

    The card around it already gives the status and a link to the run. The
    full report, with every passing and known-failing test, stays in the
    step summary, the *_summary.txt artifact and the email.
    """
    lines = [f"Suite:      {summary['suite']} ({summary['test_scope']})"]
    # A pull request's GITHUB_REF_NAME is "<number>/merge"; name its branch.
    branch = os.environ.get("GITHUB_HEAD_REF") or os.environ.get("GITHUB_REF_NAME")
    if branch:
        lines.append(f"Branch:     {branch}")
    lines.append(f"Results:    {summary['summary_line']}")
    if summary.get("expected_tests") is not None:
        lines.append(f"Collected:  {summary['tests_run']}/{summary['expected_tests']} expected smoke tests")

    if summary.get("errors"):
        lines += ["", "Verdict errors:"]
        lines += [f"  {err}" for err in summary["errors"]]

    unexpected = summary.get("unexpected_failed", [])
    if unexpected:
        lines += ["", f"UNEXPECTED failures ({len(unexpected)}):"]
        lines += [f"  FAIL  {name}" for name in unexpected[:TEAMS_MAX_LISTED]]
        if len(unexpected) > TEAMS_MAX_LISTED:
            lines.append(f"  ... and {len(unexpected) - TEAMS_MAX_LISTED} more in the full report")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        required=True,
        help="Directory containing CI-built artifacts",
    )
    parser.add_argument(
        "--pytorch-src",
        type=Path,
        required=True,
        help="Directory to clone PyTorch test sources into",
    )
    parser.add_argument(
        "--results-log",
        type=Path,
        default=None,
        help="Path for the test log; the JUnit XML and summary go next to it "
             "(default: <pytorch-src>/<suite stem>_results.log)",
    )
    parser.add_argument(
        "--suite",
        choices=sorted(SUITES),
        default="c10d_nccl",
        help="Which PyTorch distributed test suite to run (default: c10d_nccl)",
    )
    parser.add_argument(
        "--test-scope",
        choices=["smoke", "all"],
        default="smoke",
        help="Run a suite's curated smoke tests or all of it (default: smoke). "
             "Suites with no smoke tier always run all of it.",
    )
    parser.add_argument(
        "--expect-shm-gib",
        type=float,
        default=None,
        help="Fail before running tests unless /dev/shm is this size (GiB)",
    )
    parser.add_argument(
        "--notify-email",
        type=str,
        default="",
        help="Send summary report to this email address",
    )
    parser.add_argument(
        "--notify-webhook",
        type=str,
        default="",
        help="Send summary report to this Teams webhook URL",
    )
    parser.add_argument(
        "--discover-only",
        action="store_true",
        help="Only discover library paths and set GITHUB_OUTPUT, then exit",
    )

    args = parser.parse_args()
    suite = SUITES[args.suite]
    if args.results_log is None:
        args.results_log = args.pytorch_src / f"{suite.artifact_stem}_results.log"
    setup_report.notify(args.notify_email, args.notify_webhook,
                        subject_prefix=suite.report_subject)

    setup_report.step("Check /dev/shm")
    shm_gib = check_dev_shm(args.expect_shm_gib)

    # Step 1: Discover RCCL library path
    setup_report.step("Discover RCCL library")
    rccl_lib = find_rccl_library(args.artifact_dir)
    rccl_lib_dir = rccl_lib.parent
    rocm_lib_dir = find_rocm_lib_dir(args.artifact_dir)

    set_github_output("RCCL_LIB_DIR", str(rccl_lib_dir))
    if rocm_lib_dir:
        set_github_output("ROCM_LIB_DIR", str(rocm_lib_dir))

    if args.discover_only:
        return

    # Step 2: Create symlinks for soname version mismatches between
    # CI-built libraries and pip-installed packages (must run before
    # quarantine so pip dirs get compatibility symlinks)
    setup_report.step("Reconcile library soname versions")
    pip_lib_dirs = find_pip_sdk_lib_dirs()
    reconcile_soname_versions([rccl_lib_dir] + pip_lib_dirs)

    # Step 3: Quarantine TheRock-bundled libamd_smi and rocm_sysdeps to
    # prevent the nl_genl destructor crash (SIGSEGV in containers).
    # After this, libamd_smi resolves from pip dirs (via symlinks above).
    setup_report.step("Quarantine TheRock amd-smi and sysdeps")
    quarantine_rocm_sysdeps(rccl_lib_dir)

    # Step 4: Replace pip-bundled librccl.so with CI-built version
    setup_report.step("Replace pip-bundled RCCL")
    override_bundled_rccl(rccl_lib_dir)

    # Step 4b: Replace pip-bundled libamdhip64.so with TheRock's version
    # so the HIP runtime matches the compiler that built RCCL's device
    # code objects (prevents findSymbol → guarantee → abort)
    setup_report.step("Replace pip-bundled HIP runtime")
    override_bundled_hip_runtime(rccl_lib_dir)

    # Step 4b-2: ROCr must be replaced as a pair with HIP above, and both
    # must complete before the first `import torch` in step 5.
    setup_report.step("Replace pip-bundled ROCr runtime")
    override_bundled_hsa_runtime(rccl_lib_dir)

    # Step 4c: Configure kpack device code loading — TheRock-built libraries
    # have device code stripped into separate .kpack archives per GPU arch
    setup_report.step("Install CI-built kpack device code")
    setup_kpack_device_code(args.artifact_dir)

    setup_report.step("Set up library paths")
    setup_ld_library_path(rccl_lib_dir, rocm_lib_dir)

    # Step 5: Clone PyTorch test sources
    setup_report.step("Clone PyTorch test sources")
    clone_pytorch_test_sources(args.pytorch_src, suite.targets_for(args.test_scope))

    # Step 6: Patch missing modules, print environment info, and run tests
    setup_report.step("Check PyTorch environment")
    patch_missing_torch_modules()
    print_environment_info()
    setup_report.step("Start pytest")
    exit_code, summary = run_tests(args.pytorch_src, args.results_log, suite, args.test_scope)

    # Step 7: Generate and distribute summary report
    report = generate_summary_report(summary, rccl_lib, shm_gib)
    log.info("\n%s", report)
    write_github_summary(report)

    summary_path = args.results_log.parent / f"{suite.artifact_stem}_summary.txt"
    summary_path.write_text(report)
    log.info("Summary written to: %s", summary_path)

    status = "PASSED" if exit_code == 0 else "FAILED"
    if args.notify_email:
        send_email_report(report, args.notify_email, status,
                          subject_prefix=suite.report_subject)
    if args.notify_webhook:
        send_teams_webhook(generate_teams_report(summary), args.notify_webhook, status,
                           subject_prefix=suite.report_subject)

    sys.exit(exit_code)


if __name__ == "__main__":
    setup_report.run(main)
