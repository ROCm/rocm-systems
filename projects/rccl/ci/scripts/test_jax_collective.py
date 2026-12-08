#!/usr/bin/env python3
"""Run JAX collective smoke tests against CI-built RCCL.

This script handles:
  1. Discovering the CI-built librccl.so in the artifact directory
  2. Checking that the installed jax, jaxlib, ROCm plugin and PJRT are the
     --jax-version release, with nightly ROCm builds of the plugin and PJRT
  3. Prepending the library's directory to LD_LIBRARY_PATH so JAX loads it
  4. Checking out JAX tests/ at the commit the installed jax was built from
  5. Running pytest on pmap_test.py and shard_map_test.py

Usage from GitHub Actions:
  python projects/rccl/ci/scripts/test_jax_collective.py \
      --artifact-dir ./build \
      --jax-src ./jax-src \
      --jax-version 0.12.0 \
      --results-log ./jax_collective_results.log
"""

import argparse
import logging
import os
import re
import subprocess
import sys
from datetime import date, datetime, timezone
from importlib import metadata
from pathlib import Path

from rccl_ci_utils import (
    SetupFailureReport,
    find_rccl_library,
    parse_junit_xml,
    send_email_report,
    send_teams_webhook,
    set_github_output,
    setup_kpack_device_code,
    verify_rccl_override,
    write_github_summary,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

JAX_REPO = "https://github.com/jax-ml/jax.git"

SMOKE_TEST_FILES = [
    "tests/pmap_test.py",
    "tests/shard_map_test.py",
]

SMOKE_TEST_KEYWORDS = [
    "PythonPmapTest and testBasic",
    "PythonPmapTest and testGather and not testGatherBool and not testGatherNeg and not testGatherTiled and not testGatherReplica",
    "PythonPmapTest and testReduceScatter and not Tiled and not Replica",
    "PythonPmapTest and testCollectivePermute and not Grad and not Cyclic",
    "PythonPmapTest and testAllToAll and not Replica and not Vmap and not Grad",
    "ShardMapTest and test_all_gather and not invariant and not axis_index",
    "ShardMapTest and test_matmul_reduce_scatter",
    "ShardMapTest and test_collective_permute and not multiple",
    "ShardMapTest and test_axis_index and not basic and not twoaxes and not eager",
    "ShardMapTest and test_all_to_all and not axis_index and not grad",
]

XLA_ENV = {
    "XLA_PYTHON_CLIENT_ALLOCATOR": "default",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    "XLA_FLAGS": (
        "--xla_gpu_force_compilation_parallelism=1 "
        "--xla_gpu_enable_nccl_comm_splitting=false "
        # Empty value disables all command buffer types (HIP graphs) on ROCm.
        "--xla_gpu_enable_command_buffer= "
        "--xla_gpu_enable_cublaslt=false"
    ),
}

# The packages a JAX_VERSION install puts in the venv. The plugin and PJRT
# must be nightly ROCm builds, versioned <release>+rocm<ROCm version>: PyPI
# publishes generic wheels under the same names without the +rocm label.
JAX_STACK = ("jax", "jaxlib", "jax-rocm10-plugin", "jax-rocm10-pjrt")
ROCM_NIGHTLY_PACKAGES = ("jax-rocm10-plugin", "jax-rocm10-pjrt")
ROCM_SDK_PACKAGE = "rocm-sdk-core"

# A nightly ROCm version, as an SDK version (10.4.0a20261204) or a plugin's
# local label (rocm10.4.0a20261204): ROCm major.minor, then the build date.
ROCM_NIGHTLY_VERSION = re.compile(r"(\d+\.\d+)\.\d+\D*(\d{8})")

# A nightly build this many days old suggests the index has stopped
# publishing it, for example because TheRock no longer builds that JAX
# release (AICOMRCCL-3071).
STALE_BUILD_DAYS = 7

REPORT_SUBJECT = "RCCL JAX Collective Test"

setup_report = SetupFailureReport(REPORT_SUBJECT)


def find_lib_dirs(artifact_dir: Path) -> list[Path]:
    """Find all directories containing .so files in the artifact tree."""
    lib_dirs: set[Path] = set()
    for so_file in artifact_dir.rglob("*.so"):
        lib_dirs.add(so_file.parent.resolve())
    for so_file in artifact_dir.rglob("*.so.*"):
        lib_dirs.add(so_file.parent.resolve())
    sorted_dirs = sorted(lib_dirs)
    for d in sorted_dirs:
        count = sum(1 for f in d.iterdir() if ".so" in f.name)
        log.info("Found lib dir: %s (%d libs)", d, count)
    return sorted_dirs


def populate_rocm_lib_dir(lib_dirs: list[Path]) -> None:
    """Populate /opt/rocm/lib with symlinks to artifact libraries.

    JAX's xla_rocm_plugin.so has RUNPATH including /opt/rocm/lib. With ELF
    RUNPATH semantics, transitive dependencies are resolved via RUNPATH
    rather than LD_LIBRARY_PATH. In a container with no system ROCm, we
    populate /opt/rocm/lib so the loader can find them.
    """
    rocm_lib = Path("/opt/rocm/lib")
    try:
        rocm_lib.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        log.warning("Cannot create %s — not running as root", rocm_lib)
        return

    count = 0
    for d in lib_dirs:
        for so_file in d.iterdir():
            if ".so" not in so_file.name:
                continue
            target = rocm_lib / so_file.name
            if target.exists() or target.is_symlink():
                continue
            target.symlink_to(so_file.resolve())
            count += 1
    log.info("Created %d symlinks in %s", count, rocm_lib)


def setup_ld_library_path(lib_dirs: list[Path]) -> str:
    """Prepend all artifact lib dirs to LD_LIBRARY_PATH."""
    parts = [str(d) for d in lib_dirs]
    rocm_lib = Path("/opt/rocm/lib")
    if rocm_lib.is_dir():
        parts.insert(0, str(rocm_lib))
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    if existing:
        parts.append(existing)
    new_path = ":".join(parts)
    os.environ["LD_LIBRARY_PATH"] = new_path
    log.info("LD_LIBRARY_PATH=%s", new_path)
    return new_path


def setup_xla_environment() -> None:
    """Set XLA environment variables required for JAX on ROCm."""
    for key, value in XLA_ENV.items():
        os.environ[key] = value
        log.info("Set %s=%s", key, value)


def rocm_nightly_build(version: str) -> tuple[str, date] | None:
    """Return (ROCm major.minor, build date) for a nightly ROCm version.

    Takes an SDK version or a plugin's local label; returns None for any
    other string, including a date that is not a real date.
    """
    match = ROCM_NIGHTLY_VERSION.search(version)
    if not match:
        return None
    try:
        built = datetime.strptime(match.group(2), "%Y%m%d").date()
    except ValueError:
        return None
    return match.group(1), built


def check_jax_stack(installed: dict[str, str], jax_version: str,
                    today: date) -> tuple[list[str], list[str]]:
    """Compare the installed JAX stack with the release the workflow pinned.

    *installed* maps package names to installed versions. Returns (errors,
    warnings). An error means the job would not be testing jax_version with
    nightly ROCm plugin builds: a package is missing, at another release,
    or is PyPI's generic plugin or PJRT wheel. A warning flags a stack that
    still runs but deserves a look: a plugin built against a different ROCm
    nightly than the SDK, or a build old enough that the nightly index has
    probably stopped publishing it.
    """
    errors: list[str] = []
    warnings: list[str] = []
    for name in JAX_STACK:
        version = installed.get(name)
        if version is None:
            errors.append(f"{name} is not installed")
        elif version.split("+", 1)[0] != jax_version:
            errors.append(f"{name} {version} is installed, expected {jax_version}")
    for name in ROCM_NIGHTLY_PACKAGES:
        version = installed.get(name)
        if version is not None and "+rocm" not in version:
            errors.append(
                f"{name} {version} is not a nightly ROCm build (no +rocm "
                "label); PyPI's generic wheel was installed in its place"
            )

    sdk_version = installed.get(ROCM_SDK_PACKAGE)
    if sdk_version is None:
        warnings.append(f"{ROCM_SDK_PACKAGE} is not installed")
    plugin = rocm_nightly_build(
        installed.get("jax-rocm10-plugin", "").partition("+")[2])
    sdk = rocm_nightly_build(sdk_version or "")
    if plugin and sdk and plugin != sdk:
        warnings.append(
            f"jax-rocm10-plugin was built for ROCm {plugin[0]} nightly "
            f"{plugin[1]:%Y%m%d}, but {ROCM_SDK_PACKAGE} is {sdk_version}"
        )
    for name, build in (("jax-rocm10-plugin", plugin), (ROCM_SDK_PACKAGE, sdk)):
        if build and (today - build[1]).days > STALE_BUILD_DAYS:
            warnings.append(
                f"{name} {installed[name]} was built {(today - build[1]).days} "
                "days ago; the nightly index may have stopped publishing it"
            )
    return errors, warnings


def installed_versions(names: tuple[str, ...]) -> dict[str, str]:
    """Return the installed version of each of *names* that is installed."""
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def verify_jax_stack(jax_version: str, today: date | None = None) -> None:
    """Stop unless the venv holds jax_version with nightly ROCm plugin builds.

    The install step pins every package, but a pin cannot tell PyPI's
    generic jax-rocm10-plugin from the nightly build of the same release,
    and upstream index changes have installed the wrong stack before without
    failing anything (AICOMRCCL-3071). Reads package metadata only; nothing
    is imported. *today* defaults to the current UTC date.
    """
    names = JAX_STACK + (ROCM_SDK_PACKAGE,)
    installed = installed_versions(names)
    log.info("JAX stack: %s", ", ".join(
        f"{name} {installed.get(name, '(not installed)')}" for name in names))
    errors, warnings = check_jax_stack(
        installed, jax_version, today or datetime.now(timezone.utc).date())
    for message in warnings:
        log.warning("%s", message)
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(f"::warning title=JAX stack::{message}", flush=True)
    if errors:
        for message in errors:
            log.error("%s", message)
        sys.exit(1)


def checked_out_commit(jax_src: Path) -> str:
    """Return the commit checked out in jax_src, or "" if there is none."""
    result = subprocess.run(
        ["git", "-C", str(jax_src), "rev-parse", "HEAD"],
        capture_output=True, text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def clone_jax_test_sources(jax_src: Path) -> None:
    """Sparse-check-out tests/ at the commit the installed jax was built from.

    jax records its source commit in jax.version._git_hash; for PyPI releases
    that is the commit of the jax-v<version> tag. Only tests/ is checked out:
    pytest runs from the clone root, which puts it on sys.path, so a
    checked-out jax/ package would shadow the installed jax wheel.
    """
    import jax

    commit = getattr(jax.version, "_git_hash", "")
    log.info("JAX version: %s, git hash: %s", jax.__version__, commit)
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        log.error("jax.version._git_hash is not a commit SHA; "
                  "cannot match test sources to the installed jax")
        sys.exit(1)

    if (jax_src / "jax").exists():
        log.error(
            "%s contains a jax/ source tree that would shadow the installed "
            "jax; remove it and rerun", jax_src,
        )
        sys.exit(1)

    if (jax_src / ".git").exists():
        existing = checked_out_commit(jax_src)
        if existing != commit:
            log.error(
                "%s holds JAX test sources at %s, but the installed jax was "
                "built from %s; remove it and rerun",
                jax_src, existing or "no commit", commit,
            )
            sys.exit(1)
        log.info("JAX test sources at %s already present in %s", commit, jax_src)
    elif jax_src.exists() and any(jax_src.iterdir()):
        log.error("%s exists and is not a git checkout; remove it and rerun", jax_src)
        sys.exit(1)
    else:
        log.info("Fetching JAX test sources at %s (sparse) into %s", commit, jax_src)
        jax_src.mkdir(parents=True, exist_ok=True)
        for cmd in (
            ["git", "init", "-q"],
            ["git", "remote", "add", "origin", JAX_REPO],
            ["git", "sparse-checkout", "set", "tests/"],
            ["git", "fetch", "--depth=1", "--filter=blob:none", "origin", commit],
            ["git", "checkout", "-q", "FETCH_HEAD"],
        ):
            subprocess.run(cmd, cwd=jax_src, check=True)

    test_file = jax_src / "tests" / "pmap_test.py"
    if not test_file.exists():
        log.error("pmap_test.py not found in %s", jax_src)
        sys.exit(1)
    log.info("JAX test sources ready: %s", jax_src)


def print_environment_info() -> None:
    """Print GPU and environment details for CI logs."""
    log.info("--- Environment Info ---")
    try:
        import jax
        log.info("JAX version: %s", jax.__version__)
        devices = jax.devices()
        log.info("Devices: %s", devices)
        log.info("Device count: %d", jax.device_count())
        log.info("Local device count: %d", jax.local_device_count())
        gpu_devices = [d for d in devices if d.platform != "cpu"]
        if not gpu_devices:
            log.error("No GPU devices found — JAX fell back to CPU only")
            log.error("Check that ROCm libraries are on LD_LIBRARY_PATH")
            sys.exit(1)
    except Exception as e:
        log.error("Failed to query JAX devices: %s", e)
        sys.exit(1)

    log.info("LD_LIBRARY_PATH: %s", os.environ.get("LD_LIBRARY_PATH", ""))
    for key in sorted(XLA_ENV):
        log.info("%s=%s", key, os.environ.get(key, "<unset>"))
    log.info("--- End Environment Info ---")


def run_tests(jax_src: Path, results_log: Path) -> tuple[int, dict]:
    """Run pytest on the 10 collective smoke tests and return (exit_code, summary)."""
    junit_xml = results_log.parent / "jax_collective_results.xml"

    k_expr = " or ".join(f"({kw})" for kw in SMOKE_TEST_KEYWORDS)
    cmd = [
        sys.executable, "-m", "pytest",
        "-sv",
        "--timeout=120",
        "--tb=short",
        f"--junitxml={junit_xml}",
        "-k", k_expr,
    ] + SMOKE_TEST_FILES

    log.info("Running: %s", " ".join(cmd))

    with open(results_log, "w") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=jax_src,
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

    exit_code = proc.returncode
    passed_tests = []
    failed_tests = []
    tests_run = 0
    summary_line = ""

    if junit_xml.exists():
        log.info("Parsing JUnit XML: %s", junit_xml)
        junit = parse_junit_xml(junit_xml)
        passed_tests = junit["passed"]
        failed_tests = junit["failed"]
        tests_run = junit["tests_run"]
        parts = []
        if passed_tests:
            parts.append(f"{len(passed_tests)} passed")
        if failed_tests:
            parts.append(f"{len(failed_tests)} failed")
        summary_line = ", ".join(parts)

        if junit["error_details"]:
            log.info("Failure/error details from JUnit XML:")
            for detail in junit["error_details"]:
                log.info("  %s", detail)
    else:
        log.warning("JUnit XML not found at %s, falling back to exit code only", junit_xml)

    if tests_run < len(SMOKE_TEST_KEYWORDS):
        log.error(
            "Expected at least %d smoke tests but only %d were collected — "
            "tests may have been skipped or deselected",
            len(SMOKE_TEST_KEYWORDS),
            tests_run,
        )
        exit_code = 1

    summary = {
        "exit_code": exit_code,
        "passed": passed_tests,
        "failed": failed_tests,
        "summary_line": summary_line,
        "tests_run": tests_run,
        "expected_tests": len(SMOKE_TEST_KEYWORDS),
    }
    return exit_code, summary


def generate_summary_report(summary: dict, rccl_lib: Path) -> str:
    """Generate a plain-text summary report."""
    import jax

    status = "PASSED" if summary["exit_code"] == 0 else "FAILED"
    devices = jax.devices()
    gpu_name = str(devices[0]) if devices else "unknown"

    lines = [
        "RCCL JAX Collective Test Report",
        "=" * 40,
        f"Status:     {status}",
        f"Date:       {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        f"JAX:        {jax.__version__}",
        f"RCCL:       {rccl_lib}",
        f"GPUs:       {len(devices)}x {gpu_name}",
        "",
        f"Results:    {summary['summary_line']}",
    ]

    if summary.get("expected_tests") is not None:
        lines.append(f"Collected:  {summary['tests_run']}/{summary['expected_tests']} expected smoke tests")
    lines.append("")

    if summary["failed"]:
        lines.append(f"FAILED tests ({len(summary['failed'])}):")
        for name in summary["failed"]:
            lines.append(f"  FAIL  {name}")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        required=True,
        help="Directory containing CI-built artifacts",
    )
    parser.add_argument(
        "--jax-src",
        type=Path,
        required=True,
        help="Directory to clone JAX test sources into",
    )
    parser.add_argument(
        "--jax-version",
        type=str,
        default="",
        help="JAX release the install step pinned (JAX_VERSION); the "
             "installed stack is checked against it before setup continues",
    )
    parser.add_argument(
        "--results-log",
        type=Path,
        default=Path("jax_collective_results.log"),
        help="Path for test results log file",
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
    if not args.discover_only and not args.jax_version:
        parser.error("--jax-version is required unless --discover-only is given")
    setup_report.notify(args.notify_email, args.notify_webhook)

    # Step 1: Discover RCCL library and all lib dirs in artifacts
    setup_report.step("Discover RCCL library")
    rccl_lib = find_rccl_library(args.artifact_dir)
    rccl_lib_dir = rccl_lib.parent
    lib_dirs = find_lib_dirs(args.artifact_dir)

    set_github_output("RCCL_LIB_DIR", str(rccl_lib_dir))

    if args.discover_only:
        return

    # Step 1b: Check the venv holds the JAX stack the install step pinned
    setup_report.step("Verify the installed JAX stack")
    verify_jax_stack(args.jax_version)

    # Step 2: Set up library paths and verify override
    setup_report.step("Set up library paths")
    populate_rocm_lib_dir(lib_dirs)
    setup_ld_library_path(lib_dirs)
    verify_rccl_override(rccl_lib_dir)

    # Step 2b: Configure kpack device code loading for TheRock-built RCCL
    setup_report.step("Install CI-built kpack device code")
    setup_kpack_device_code(args.artifact_dir)

    # Step 3: Set XLA environment variables
    setup_report.step("Set XLA environment")
    setup_xla_environment()

    # Step 4: Clone JAX test sources
    setup_report.step("Clone JAX test sources")
    clone_jax_test_sources(args.jax_src)

    # Step 5: Print environment info and run tests
    setup_report.step("Check JAX devices")
    print_environment_info()
    setup_report.step("Start pytest")
    exit_code, summary = run_tests(args.jax_src, args.results_log)

    # Step 6: Generate and distribute summary report
    report = generate_summary_report(summary, rccl_lib)
    log.info("\n%s", report)
    write_github_summary(report)

    summary_path = args.results_log.parent / "jax_collective_summary.txt"
    summary_path.write_text(report)
    log.info("Summary written to: %s", summary_path)

    status = "PASSED" if exit_code == 0 else "FAILED"
    if args.notify_email:
        send_email_report(report, args.notify_email, status,
                          subject_prefix=REPORT_SUBJECT)
    if args.notify_webhook:
        send_teams_webhook(report, args.notify_webhook, status,
                           subject_prefix=REPORT_SUBJECT)

    sys.exit(exit_code)


if __name__ == "__main__":
    setup_report.run(main)
