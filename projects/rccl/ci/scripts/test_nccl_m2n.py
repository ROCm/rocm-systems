#!/usr/bin/env python3
"""Run the nccl.m2n Python checks against the RCCL this CI run built.

This is the GitHub Actions port of the coco `nccl-m2n-py` lane. The three checks,
their arguments and their pass markers are taken verbatim from
`projects/rccl/contrib/nccl_m2n/scripts/py_check.sh`, which stays the source of
truth; this script only supplies the build and the launcher that the container
script gets from `py_env.sh`.

Build order mirrors `contrib/nccl_m2n/scripts/build.sh py`:

  1. `libnccl_m2n.so` with `Makefile.rocm`, against the fetched ROCm and the
     fetched `librccl` (never a system one).
  2. the `nccl4py` wheel (the RCCL port, which ships `nccl._hip_compat`).
  3. the `nccl-extensions` wheel, with `libnccl_m2n.so` staged into it.

Only the 1x8 topology runs here. The 2x8 cases in `configs/tests/nccl-m2n-py.yaml`
need a multi-node allocation and stay on coco.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rccl_ci_utils import (  # noqa: E402
    find_pip_sdk_lib_dirs,
    find_rccl_library,
    override_bundled_rccl,
    setup_kpack_device_code,
    write_github_summary,
)

log = logging.getLogger("nccl-m2n-py")

# Environment the lane declares for every entry (configs/tests/nccl-m2n-py.yaml).
# The reshard window path signals peers through proxy GIN on cuMem/DMA-BUF buffers.
LANE_ENV = {
    "NCCL_GIN_ENABLE": "1",
    "NCCL_GIN_TYPE": "2",
    "NCCL_CUMEM_ENABLE": "1",
    "NCCL_DMABUF_ENABLE": "1",
    "NCCL_ENV_PLUGIN": "none",
    "HSA_NO_SCRATCH_RECLAIM": "1",
}

# mpi_options from the same lane config.
MPI_OPTIONS = ["--bind-to", "none", "--mca", "pml", "ob1", "--mca", "btl", "^openib"]


@dataclass(frozen=True)
class Check:
    """One `py_check.sh` run: argv after `python`, plus the marker it must print."""

    name: str
    marker: str
    args: list[str] = field(default_factory=list)
    timeout_seconds: int = 600
    # basic_api_test_local drives the node's GPUs from one process.
    under_mpi: bool = True
    # Python runs go through the interpreter, C++ runs are the binary itself.
    interpreted: bool = True
    # Variables this check needs on top of the lane's own.
    env: dict[str, str] = field(default_factory=dict)


# The C++ PR subset: basic_api_test_local for each copy algorithm, then one
# validated reshard_bench per copy algorithm, the batch bench and the model
# bench. basic_api_test_mpi and every 2-node run stay in the nightly.
CROSS_DIM_BENCH = (
    "--src-mesh-dims 1,4 --dst-mesh-dims 1,4 --tensor-dims 136,136,129 "
    "--src-shard-dim 0 --dst-shard-dim 1 --validate --iterations 10 --warmup 2"
).split()

BENCH_CONFIG_DIR = Path("benchmarks") / "configs"


def cpp_checks_for(ranks: int, bin_dir: Path, config_dir: Path) -> list[Check]:
    """The seven 1x8 C++ runs, each invoked directly rather than through coco."""
    gtests = [
        Check(
            name=f"basic_api_test_local_{copy}",
            marker="PASSED",
            timeout_seconds=600,
            under_mpi=False,
            interpreted=False,
            # --algorithm direct is what the nccl_m2n runbook uses.
            args=[
                str(bin_dir / "basic_api_test_local"),
                "-N",
                str(ranks),
                "--algorithm",
                "direct",
                "--copy-algorithm",
                copy,
            ],
        )
        for copy in ("pack", "direct")
    ]
    benches = [
        Check(
            name=f"reshard_bench_{copy}_cross_dim",
            marker="VALIDATION PASSED",
            timeout_seconds=300,
            interpreted=False,
            # ncclReshard rejects PIPE on ROCm as not yet validated without it.
            env={"NCCL_M2N_ENABLE_EXPERIMENTAL": "1"} if copy == "pipe" else {},
            args=[
                str(bin_dir / "reshard_bench"),
                *CROSS_DIM_BENCH,
                "--copy-algorithm",
                copy,
            ],
        )
        for copy in ("pack", "direct", "pipe")
    ]
    return [
        *gtests,
        *benches,
        Check(
            name="reshard_batch_bench_mixed_dims",
            # This bench prints no VALIDATION line, and guards this one on
            # the validation result, as reshard_model_bench does.
            marker="Benchmark completed successfully!",
            timeout_seconds=300,
            interpreted=False,
            args=[
                str(bin_dir / "reshard_batch_bench_user_window"),
                *(
                    "--src-mesh-dims 1,4 --dst-mesh-dims 1,4 "
                    "--tensor-dims 136,136:520,264:1032,1032 "
                    "--src-shard-dims 0,0 --dst-shard-dims 0,1 --num-comms 2 "
                    "--num-tensors 4 --validate --iterations 5 --warmup 1"
                ).split(),
            ],
        ),
        Check(
            name="reshard_model_bench_qwen3_32b_tp4_to_tp4",
            marker="Benchmark completed successfully!",
            timeout_seconds=300,
            interpreted=False,
            args=[
                str(bin_dir / "reshard_model_bench"),
                "--model-config",
                str(config_dir / "model_configs" / "qwen3-32b.model.json"),
                "--system-config",
                str(
                    config_dir / "system_configs" / "qwen3-32b-dp1-tp4-to-dp1-tp4.json"
                ),
                "--validate",
                "--iterations",
                "3",
                "--warmup",
                "1",
            ],
        ),
    ]


def checks_for(ranks: int, m2n_py_dir: Path) -> list[Check]:
    """The three 1x8 checks, with `py_check.sh`'s half-world mesh arithmetic."""
    half = ranks // 2
    return [
        Check(
            name=f"bench_np{ranks}",
            marker="*** VALIDATION PASSED ***",
            timeout_seconds=300,
            args=[
                "-m",
                "nccl.m2n.benchmarks.reshard_bench",
                "--validate",
                "--buffer-provider",
                "torch",
                "--src-mesh-dims",
                f"1,{half}",
                "--dst-mesh-dims",
                f"1,{half}",
                "--src-shard-dim",
                "0",
                "--dst-shard-dim",
                "1",
                "--tensor-dims",
                "8000,8000,16",
                "--algorithm",
                "direct",
                "--copy-algorithm",
                "pack",
                "--iterations",
                "10",
                "--warmup",
                "2",
            ],
        ),
        *(
            Check(
                name=f"dtensor_{comm}_np{ranks}",
                marker="RESULT PASS failures=0",
                args=[
                    str(m2n_py_dir / "tests" / "rocm" / "xdtensor_reshard_check.py"),
                    "--comm",
                    comm,
                ],
            )
            for comm in ("rccl", "pg")
        ),
    ]


def signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def group_drained(pgid: int, timeout: float) -> bool:
    """Whether the group empties within `timeout`, probing with signal 0."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)


def terminate_process_group(
    process: subprocess.Popen, grace_seconds: float = 5.0
) -> None:
    """Stop the launcher and every rank it leaves behind.

    Waiting on the launcher is not enough. It reaps the group leader only, so a
    rank that ignores SIGTERM outlives it and keeps its GPU, and the next check
    then starts on a busy node. Once the leader is gone the group exists only if
    such a rank is still in it, so probe for that and SIGKILL what remains.
    """
    # start_new_session=True in run_logged makes the child its own group leader.
    pgid = process.pid
    signal_group(pgid, signal.SIGTERM)
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        signal_group(pgid, signal.SIGKILL)
        process.wait()

    # The ranks already had the SIGTERM above, so allow only a short settle.
    if group_drained(pgid, grace_seconds):
        return
    signal_group(pgid, signal.SIGKILL)
    if not group_drained(pgid, grace_seconds):
        log.error("process group %d still has members after SIGKILL", pgid)


def run_logged(
    command: list[str], log_path: Path, timeout: float | None = None, **kwargs
) -> int:
    """Run `command`, tee-ing combined output to `log_path`, and return its code.

    The child leads its own process group so a timeout can reap the whole tree.
    Killing mpirun alone leaves its ranks running, and these ranks hold all
    eight GPUs, so the next check would start on a busy node. The lane's own
    troubleshooting notes say a killed run keeps the GPUs.
    """
    log.info("+ %s", " ".join(command))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            **kwargs,
        )
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            terminate_process_group(process)
            raise


# Lines worth hoisting out of a long log. A failing MPI run ends in pages of
# backtrace, so the tail alone can bury the one line that says what went wrong.
_DIAGNOSTIC = re.compile(
    r"error|failed|fatal|abort|Traceback|not supported|invalid", re.IGNORECASE
)


def first_diagnostic(lines: list[str]) -> str | None:
    for line in lines:
        if _DIAGNOSTIC.search(line) and not line.lstrip().startswith("["):
            return line.strip()
    return None


def fail(message: str, log_path: Path) -> None:
    """Abort, echoing the log into the step output rather than only the artifact."""
    if log_path.is_file():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        first = first_diagnostic(lines)
        log.error(
            "%s\n--- %s: first diagnostic ---\n%s\n--- %s (last 100 lines) ---\n%s",
            message,
            log_path.name,
            first or "(none matched)",
            log_path.name,
            "\n".join(lines[-100:]),
        )
    raise SystemExit(message)


# Tools Makefile.rocm takes from ROCM_PATH. hipcc and nccl_device.h have their
# own $(error) guards; hipify-perl is only reached once the build has started,
# and it arrives in a separate artifact from the compiler, so check all of them
# here and name the missing one.
REQUIRED_ARTIFACT_FILES = (
    ("bin/hipcc", "--rccl"),
    ("bin/hipify-perl", "--sanity"),
    ("include/nccl_device.h", "--rccl --dev"),
)


def verify_artifact_tree(artifact_dir: Path) -> None:
    missing = [
        f"{relative} (fetch with {flag})"
        for relative, flag in REQUIRED_ARTIFACT_FILES
        if not (artifact_dir / relative).is_file()
    ]
    if missing:
        raise SystemExit(
            f"{artifact_dir} is missing files the nccl_m2n build needs:\n  "
            + "\n  ".join(missing)
        )


def build_m2n_library(
    rccl_src: Path, artifact_dir: Path, work_dir: Path, gpu_archs: str
) -> Path:
    """Build libnccl_m2n.so against the fetched ROCm and librccl."""
    verify_artifact_tree(artifact_dir)
    build_dir = work_dir / "mk"
    command = [
        "make",
        "-f",
        "Makefile.rocm",
        "lib",
        f"-j{os.cpu_count() or 8}",
        f"ROCM_PATH={artifact_dir}",
        f"NCCL_HOME={artifact_dir}",
        f"RCCL_LIBDIR={find_rccl_library(artifact_dir).parent}",
        f"OFFLOAD_ARCH={gpu_archs}",
        f"BUILDDIR={build_dir}",
    ]
    build_log = work_dir / "logs" / "build_m2n_lib.log"
    code = run_logged(command, build_log, cwd=rccl_src / "contrib" / "nccl_m2n")
    if code != 0:
        fail(f"libnccl_m2n.so build failed (exit {code})", build_log)
    library = build_dir / "lib" / "libnccl_m2n.so"
    if not library.is_file():
        raise SystemExit(f"{library} was not produced")
    return library


def build_m2n_binaries(
    rccl_src: Path, artifact_dir: Path, work_dir: Path, gpu_archs: str, gtest_dir: Path
) -> Path:
    """Build the gtest and benchmark binaries the C++ lane runs."""
    build_dir = work_dir / "mk"
    command = [
        "make",
        "-f",
        "Makefile.rocm",
        "tests",
        "reshard",
        "reshard_batch_user_window",
        "reshard_model",
        f"-j{os.cpu_count() or 8}",
        f"ROCM_PATH={artifact_dir}",
        f"NCCL_HOME={artifact_dir}",
        f"RCCL_LIBDIR={find_rccl_library(artifact_dir).parent}",
        f"OFFLOAD_ARCH={gpu_archs}",
        f"BUILDDIR={build_dir}",
        f"GTEST_DIR={gtest_dir}",
    ]
    build_log = work_dir / "logs" / "build_m2n_binaries.log"
    code = run_logged(command, build_log, cwd=rccl_src / "contrib" / "nccl_m2n")
    if code != 0:
        fail(f"nccl_m2n binaries build failed (exit {code})", build_log)
    return build_dir / "bin"


def cpp_environment(artifact_dir: Path, build_dir: Path) -> dict[str, str]:
    """Environment for the C++ runs, which use the fetched ROCm, not torch.

    These binaries link the artifact librccl directly, so unlike the Python
    lane there is no pip runtime involved and nothing to keep in step with it.
    """
    search = [
        str(build_dir / "lib"),
        str(find_rccl_library(artifact_dir).parent),
        str(artifact_dir / "lib" / "rocm_sysdeps" / "lib"),
        os.environ.get("LD_LIBRARY_PATH", ""),
    ]
    return {
        **os.environ,
        **LANE_ENV,
        "LD_LIBRARY_PATH": os.pathsep.join(p for p in search if p),
        "NCCL_DEBUG": os.environ.get("NCCL_DEBUG", "WARN"),
    }


def build_and_install_wheels(rccl_src: Path, work_dir: Path, m2n_library: Path) -> None:
    """Build and install the nccl4py and nccl-extensions wheels into this venv.

    Both are staged out of the source tree first, as build.sh does: the m2n wheel
    has to carry libnccl_m2n.so, and the checked-in tree must stay clean.
    """
    stage = work_dir / "py-build"
    wheels = work_dir / "whl"
    for path in (stage, wheels):
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)

    nccl4py = stage / "nccl4py"
    nccl_m2n = stage / "nccl_m2n"
    shutil.copytree(rccl_src / "bindings" / "nccl4py", nccl4py)
    shutil.copytree(rccl_src / "bindings" / "nccl_m2n", nccl_m2n)

    # The nccl.m2n build imports the port to find nccl._hip_compat (setup.py),
    # so nccl4py must be installed before the second wheel is built.
    nccl4py_log = work_dir / "logs" / "build_nccl4py.log"
    code = run_logged(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "-w",
            str(wheels),
            ".",
        ],
        nccl4py_log,
        cwd=nccl4py,
        env={**os.environ, "SETUPTOOLS_SCM_PRETEND_VERSION": "0.2.0+rocm"},
    )
    if code != 0:
        fail(f"nccl4py wheel build failed (exit {code})", nccl4py_log)
    pip_install(sorted(wheels.glob("nccl4py-*.whl")), work_dir, "install_nccl4py.log")

    # Ship libnccl_m2n.so, its GPU arch list and header in the wheel, and drop the
    # build-tree RUNPATH: librccl comes from the torch install, not from here.
    lib_dir = nccl_m2n / "nccl" / "m2n" / "lib" / "rocm"
    include_dir = nccl_m2n / "nccl" / "m2n" / "include"
    lib_dir.mkdir(parents=True, exist_ok=True)
    include_dir.mkdir(parents=True, exist_ok=True)
    build_dir = m2n_library.parent.parent
    shutil.copy2(m2n_library, lib_dir)
    shutil.copy2(build_dir / "lib" / "gpu_archs.txt", lib_dir)
    shutil.copy2(build_dir / "include" / "nccl_m2n.h", include_dir)
    subprocess.run(
        ["patchelf", "--set-rpath", "$ORIGIN", str(lib_dir / m2n_library.name)],
        check=True,
    )

    m2n_log = work_dir / "logs" / "build_nccl_m2n.log"
    code = run_logged(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "-w",
            str(wheels),
            ".",
        ],
        m2n_log,
        cwd=nccl_m2n,
        env={**os.environ, "NCCL_EXTENSIONS_REQUIRE_NATIVE_LIBS": "1"},
    )
    if code != 0:
        fail(f"nccl-extensions wheel build failed (exit {code})", m2n_log)
    pip_install(
        sorted(wheels.glob("nccl_extensions-*.whl")), work_dir, "install_nccl_m2n.log"
    )


def pip_install(wheel_paths: list[Path], work_dir: Path, log_name: str) -> None:
    if len(wheel_paths) != 1:
        raise SystemExit(f"expected exactly one wheel, found {wheel_paths}")
    install_log = work_dir / "logs" / log_name
    code = run_logged(
        [sys.executable, "-m", "pip", "install", "--no-deps", str(wheel_paths[0])],
        install_log,
    )
    if code != 0:
        fail(f"installing {wheel_paths[0].name} failed (exit {code})", install_log)


def link_unversioned_hip_runtime() -> None:
    """Give hip-python the unversioned libamdhip64.so it dlopens.

    nccl4py reaches HIP through hip-python, which opens the unversioned name,
    while torch's _rocm_sdk_core ships only libamdhip64.so.7. The coco image
    solves this with a symlink on LD_LIBRARY_PATH (contrib/nccl_m2n/scripts/
    Dockerfile); do the same beside the pip runtime so the alias and the
    library torch already loaded stay the same file. Deliberately not
    override_bundled_hip_runtime(): a second HIP from the artifact tree is
    what py_env.sh warns aborts the process.
    """
    for lib_dir in find_pip_sdk_lib_dirs():
        versioned = lib_dir / "libamdhip64.so.7"
        alias = lib_dir / "libamdhip64.so"
        if versioned.is_file() and not alias.exists():
            alias.symlink_to(versioned.name)
            log.info("Symlink: %s -> %s", alias, versioned.name)


def check_environment(m2n_py_dir: Path) -> dict[str, str]:
    """Environment for the ranks: the lane's variables plus one librccl.

    `override_bundled_rccl` has already replaced torch's bundled librccl with the
    CI-built one, so pointing NCCL_M2N_RCCL_LIBRARY at that same file keeps a
    single RCCL in the process. `rocm/sitecustomize.py` loads it before torch;
    it is only active while its directory is on PYTHONPATH.

    NCCL_LIBRARY names the same file for nccl4py, which does not read
    NCCL_M2N_RCCL_LIBRARY. Its fallbacks cannot find this one: the wheel ships
    the soname only, so there is no librccl.so to resolve, and ROCM_PATH is
    deliberately unset below.

    Deliberately no ROCM_PATH and no artifact directory on LD_LIBRARY_PATH: as
    py_env.sh notes, torch resolves HIP and LLVM out of _rocm_sdk_core, and a
    second copy ahead of it on the path aborts the process.
    """
    bundled = [
        path
        for lib_dir in find_pip_sdk_lib_dirs()
        for path in lib_dir.glob("librccl.so.1")
    ]
    if not bundled:
        raise SystemExit("no pip-installed librccl.so.1 found — is torch installed?")

    library_path = os.pathsep.join(
        [
            *(str(d) for d in find_pip_sdk_lib_dirs()),
            os.environ.get("LD_LIBRARY_PATH", ""),
        ]
    ).rstrip(os.pathsep)
    return {
        **os.environ,
        **LANE_ENV,
        "PYTHONPATH": os.pathsep.join(
            [str(m2n_py_dir / "rocm"), os.environ.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep),
        "NCCL_M2N_RCCL_LIBRARY": str(bundled[0]),
        "NCCL_LIBRARY": str(bundled[0]),
        "LD_LIBRARY_PATH": library_path,
        "NCCL_DEBUG": os.environ.get("NCCL_DEBUG", "WARN"),
    }


FORWARDED_ENV = (
    *LANE_ENV,
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "NCCL_M2N_RCCL_LIBRARY",
    "NCCL_LIBRARY",
    "NCCL_DEBUG",
)


def run_check(check: Check, ranks: int, work_dir: Path, env: dict[str, str]) -> bool:
    """Run one check, under mpirun unless it drives the node itself."""
    log_path = work_dir / "logs" / f"{check.name}.log"
    env = {**env, **check.env}
    launcher: list[str] = []
    if check.under_mpi:
        launcher = [
            "mpirun",
            "--allow-run-as-root",
            "-np",
            str(ranks),
            "--map-by",
            f"ppr:{ranks}:node",
            *MPI_OPTIONS,
            # Rank environment: mpirun does not forward these on its own.
            *[arg for name in (*FORWARDED_ENV, *check.env) for arg in ("-x", name)],
        ]
    command = [
        *launcher,
        *([sys.executable] if check.interpreted else []),
        *check.args,
    ]
    try:
        code = run_logged(command, log_path, env=env, timeout=check.timeout_seconds)
    except subprocess.TimeoutExpired:
        log.error("%s timed out after %ds", check.name, check.timeout_seconds)
        return False
    output = log_path.read_text(encoding="utf-8", errors="replace")
    passed = code == 0 and check.marker in output
    if not passed:
        log.error("%s FAILED (exit %d)\n%s", check.name, code, output[-4000:])
    return passed


def summarize(results: dict[str, bool], ranks: int) -> str:
    lines = [
        f"### nccl.m2n Python checks ({ranks} ranks, 1 node)",
        "",
        "| Check | Result |",
        "| --- | --- |",
        *(f"| `{name}` | {'PASS' if ok else 'FAIL'} |" for name, ok in results.items()),
        "",
        f"Overall: {'PASS' if all(results.values()) else 'FAIL'}",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        required=True,
        help="Unpacked TheRock artifacts (ROCm plus this run's RCCL)",
    )
    parser.add_argument(
        "--rccl-source",
        type=Path,
        required=True,
        help="projects/rccl checkout holding bindings/ and contrib/",
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--ranks",
        type=int,
        default=8,
        help="GPUs on this node; the DTensor check needs a multiple of 4",
    )
    parser.add_argument(
        "--gpu-archs", default="gfx950", help="OFFLOAD_ARCH for libnccl_m2n.so"
    )
    parser.add_argument(
        "--lane",
        choices=("py", "cpp", "all"),
        default="all",
        help="Which checks to run",
    )
    parser.add_argument(
        "--gtest-dir", type=Path, help="googletest tree, required by the cpp lane"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    if args.ranks % 4 or args.ranks < 8:
        raise SystemExit("--ranks must be at least 8 and a multiple of 4")

    artifact_dir = args.artifact_dir.resolve()
    rccl_src = args.rccl_source.resolve()
    work_dir = args.work_dir.resolve()
    (work_dir / "logs").mkdir(parents=True, exist_ok=True)

    lanes = ("py", "cpp") if args.lane == "all" else (args.lane,)
    if "cpp" in lanes and not args.gtest_dir:
        raise SystemExit("--gtest-dir is required by the cpp lane")
    # The C++ meshes are 1,4 to 1,4 and the model config is TP4 to TP4, so any
    # other rank count fails inside the benchmark, after the builds.
    if "cpp" in lanes and args.ranks != 8:
        raise SystemExit("the cpp lane runs on exactly 8 ranks")

    rccl_library = find_rccl_library(artifact_dir)
    log.info("Testing %s", rccl_library)
    m2n_library = build_m2n_library(rccl_src, artifact_dir, work_dir, args.gpu_archs)

    results: dict[str, bool] = {}
    # C++ first: it links the artifact librccl directly, so it reports before
    # the Python lane rewrites anything under the pip runtime.
    if "cpp" in lanes:
        bin_dir = build_m2n_binaries(
            rccl_src, artifact_dir, work_dir, args.gpu_archs, args.gtest_dir.resolve()
        )
        env = cpp_environment(artifact_dir, work_dir / "mk")
        config_dir = rccl_src / "contrib" / "nccl_m2n" / BENCH_CONFIG_DIR
        results.update(
            {
                check.name: run_check(check, args.ranks, work_dir, env)
                for check in cpp_checks_for(args.ranks, bin_dir, config_dir)
            }
        )

    if "py" in lanes:
        override_bundled_rccl(rccl_library.parent)
        # TheRock strips device code out of librccl into per-arch .kpack
        # archives, so swapping the library alone leaves nightly kernels.
        setup_kpack_device_code(artifact_dir)
        link_unversioned_hip_runtime()
        build_and_install_wheels(rccl_src, work_dir, m2n_library)

        m2n_py_dir = rccl_src / "bindings" / "nccl_m2n"
        env = check_environment(m2n_py_dir)
        results.update(
            {
                check.name: run_check(check, args.ranks, work_dir, env)
                for check in checks_for(args.ranks, m2n_py_dir)
            }
        )

    summary = summarize(results, args.ranks)
    print(summary)
    write_github_summary(summary)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
