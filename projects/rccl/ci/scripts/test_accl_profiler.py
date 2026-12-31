#!/usr/bin/env python3
"""Run the ACCL profiler against five RCCL collectives on a Slurm cluster.

The script consumes a staged TheRock install containing RCCL, rccl-tests, the
ACCL profiler, and accl_report.py. It submits one allocation, runs the five
collectives sequentially, validates every JSONL file, and writes a manifest and
human-readable decomposition report.

This driver validates CI execution and captured output, not the accuracy of
profiler timings. Profiler/report correctness fixes are owned by PR #11881 and
separate follow-ups; failed output checks remain visible here.

AllToAll is not in the sweep yet. The plugin records AlltoAll calls that RCCL
runs as per-peer Send/Recv tasks, as it does Direct AllGather, but RCCL also has
pivot, CE and GDA AlltoAll paths whose coverage on this cluster is unchecked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from rccl_ci_utils import write_github_summary

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


COLLECTIVES = {
    "all_reduce_perf": "AllReduce",
    "reduce_scatter_perf": "ReduceScatter",
    "all_gather_perf": "AllGather",
    "reduce_perf": "Reduce",
    "broadcast_perf": "Broadcast",
}

DECOMPOSITION_FIELDS = {
    "enqueue_to_kernel_us",
    "gpu_kernel_avg_us",
    "gpu_kernel_min_us",
    "gpu_kernel_max_us",
    "proxy_gpu_wait_us",
    "proxy_network_us",
    "proxy_peer_wait_us",
    "proxy_flush_us",
    "proxy_gpu_recv_wait_us",
    "n_proxy_ops",
    "n_send_ops",
    "n_recv_ops",
}

RUBY_RCCL_ENV = {
    "NCCL_NET": "IB",
    "NCCL_IB_DISABLE": "0",
    "NCCL_IB_HCA": (
        "bnxt_re0,bnxt_re1,bnxt_re2,bnxt_re3," "bnxt_re4,bnxt_re5,bnxt_re6,bnxt_re7"
    ),
    "NCCL_IB_GID_INDEX": "3",
    "NCCL_IB_TC": "104",
    "NCCL_IB_QPS_PER_CONNECTION": "4",
    "NCCL_SOCKET_IFNAME": "fenic0,enp49s0f0np0",
    "NCCL_IGNORE_CPU_AFFINITY": "1",
    "HSA_NO_SCRATCH_RECLAIM": "1",
}

# Keep this aligned with the working Ruby CVS multi-node RCCL launcher. Let
# PRRTE use its Slurm launcher inside the allocation: forcing its SSH launcher
# or constraining its control interface made remote prted startup unreliable
# on Ruby. RCCL data traffic still uses the eight bnxt_re devices above.
RUBY_MPI_ARGS = (
    "--mca",
    "pml",
    "ob1",
    "--mca",
    "btl",
    "^vader,openib",
    "--mca",
    "plm_rsh_no_tree_spawn",
    "1",
    "--mca",
    "plm_rsh_args",
    "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null",
    "--bind-to",
    "none",
)

MPI_FORWARDED_ENV = (
    "PATH",
    "LD_LIBRARY_PATH",
    "ROCM_PATH",
    "HIP_PATH",
    "NCCL_PROFILER_PLUGIN",
    "ACCL_PROFILER_MIN_SIZE_BYTES",
    "ACCL_PROFILER_OUTPUT_DIR",
    "ACCL_EXPECT_RANKS",
    "ACCL_GPUS_PER_NODE",
    *RUBY_RCCL_ENV,
    "NCCL_DEBUG",
)

SLURM_TERMINAL_STATES = frozenset(
    {
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "REVOKED",
        "TIMEOUT",
    }
)
SQUEUE_POLL_SECONDS = 10
SACCT_POLL_SECONDS = 2
SACCT_TIMEOUT_SECONDS = 300
# Match the accounting retry budget: an unavailable controller must not make
# the driver cancel a healthy allocation after only one minute.
SQUEUE_MAX_CONSECUTIVE_ERRORS = SACCT_TIMEOUT_SECONDS // SQUEUE_POLL_SECONDS


def _raise_keyboard_interrupt(signum, _frame) -> None:
    """Turn runner termination into the cancellation path for the Slurm job."""
    raise KeyboardInterrupt(f"received signal {signum}")


@dataclass(frozen=True)
class ArtifactPaths:
    root: Path
    rccl_library: Path
    profiler_plugin: Path
    report_script: Path
    binaries: dict[str, Path]
    kpack_files: tuple[Path, ...]


@dataclass(frozen=True)
class RunConfig:
    nodes: int = 2
    gpus_per_node: int = 8
    partition: str = "meta64"
    constraint: str = ""
    timeout_minutes: int = 90
    min_bytes: str = "1K"
    max_bytes: str = "256M"
    step_factor: int = 2
    iterations: int = 5
    warmup_iterations: int = 2
    mpi_root: Path = Path("/apps/sp/ompi-install")

    @property
    def ranks(self) -> int:
        return self.nodes * self.gpus_per_node


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def message_sizes(config: RunConfig, collective: str) -> set[int]:
    """Profiler descriptor bytes, not rccl-tests' aggregate send/receive bytes.

    The sweep uses float. AllGather and ReduceScatter divide the buffer by
    rank count and align each rank's contribution down to 16 bytes.
    """

    def parse_size(value: str) -> int:
        match = re.fullmatch(r"([0-9]+)([KMG]?)", value.upper())
        if not match:
            raise ValueError(f"Invalid byte size: {value!r}")
        return int(match[1]) * {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3}[match[2]]

    size, maximum = parse_size(config.min_bytes), parse_size(config.max_bytes)
    if size < 4 or maximum < size or config.step_factor != 2:
        raise ValueError(
            "The profiler sweep requires 4 <= min_bytes <= max_bytes and step_factor=2"
        )
    sizes = set()
    while size <= maximum:
        count = size // 4
        if collective in {"AllGather", "ReduceScatter"}:
            count = (count // config.ranks) & ~3
        if count == 0:
            raise ValueError("Minimum size is too small for the requested rank count")
        sizes.add(count * 4)
        size *= config.step_factor
    return sizes


def direct_allgather_max_bytes(config: RunConfig) -> int | None:
    """Largest per-rank AllGather descriptor size RCCL runs as Direct AllGather.

    Mirrors rcclUseAllGatherDirect and rcclSelectAllGather (src/rccl_wrap.cc)
    on gfx950 with no RCCL_DDA_*, RCCL_HIERARCHICAL_* or RCCL_DIRECT_ALLGATHER_*
    override and no AINIC. The copy is deliberate: if that policy changes, the
    nightly fails here with a P2P path mismatch. Direct needs a rank count that
    is a multiple of 8 and takes every call whose total buffer is at most
    nodes * 2 MiB, but only on 2 to 7 nodes: DDA AllGather comes first on one
    node, and hierarchical AllGather from 8 nodes, and each takes every size
    Direct would. Returns None when Direct is never taken. The plugin records
    those calls with coll_algo "P2P".
    """
    if config.ranks % 8 or not 2 <= config.nodes <= 7:
        return None
    return config.nodes * 2 * 1024**2 // config.ranks


def _find_artifact(root: Path, relative_path: str, name: str) -> Path:
    preferred = root / relative_path
    if preferred.is_file():
        return preferred.resolve()

    matches = sorted({path.resolve() for path in root.rglob(name) if path.is_file()})
    if not matches:
        raise FileNotFoundError(f"{name} not found under artifact tree {root}")
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous artifact {name}; expected {preferred}, found: "
            + ", ".join(str(path) for path in matches)
        )
    return matches[0]


def discover_artifacts(artifact_dir: Path) -> ArtifactPaths:
    root = artifact_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Artifact directory does not exist: {root}")

    binaries = {
        binary: _find_artifact(root, f"bin/{binary}", binary) for binary in COLLECTIVES
    }
    return ArtifactPaths(
        root=root,
        rccl_library=_find_artifact(root, "lib/librccl.so", "librccl.so"),
        profiler_plugin=_find_artifact(
            root, "lib/librccl-profiler-accl.so", "librccl-profiler-accl.so"
        ),
        report_script=_find_artifact(
            root, "share/rccl/accl/accl_report.py", "accl_report.py"
        ),
        binaries=binaries,
        kpack_files=tuple(
            sorted(path.resolve() for path in root.rglob("*.kpack") if path.is_file())
        ),
    )


def _shell_export(name: str, value: str) -> str:
    return f"export {name}={shlex.quote(value)}"


def _mpi_command(
    paths: ArtifactPaths,
    config: RunConfig,
    program: list[str] | str,
) -> str:
    """Render the Ruby Open MPI launch used by the RCCL multi-node suites."""
    mpi_root = config.mpi_root.resolve()
    mpi_launcher = mpi_root / "bin" / "mpirun"
    command = [
        str(mpi_launcher),
        "--prefix",
        str(mpi_root),
        "-np",
        str(config.ranks),
    ]
    rendered = shlex.join(command) + ' --host "$ACCL_MPI_HOSTS"'
    rendered += " " + shlex.join(RUBY_MPI_ARGS)
    rendered += " " + " ".join(f"-x {shlex.quote(name)}" for name in MPI_FORWARDED_ENV)
    if isinstance(program, list):
        inner = "ulimit -l unlimited 2>/dev/null; set -f; exec " + shlex.join(program)
    else:
        inner = program
    return rendered + " bash -c " + shlex.quote(inner)


def validate_kpack_layout(paths: ArtifactPaths) -> None:
    """Require both RCCL and rccl-tests archives in a split artifact tree.

    Each kpack-stripped ELF contains its own .rocm_kpack_ref that selects the
    matching archive. Do not combine the archives in ROCM_KPACK_PATH: that
    global override can make an architecture-compatible RCCL archive shadow
    the rccl-tests archive (or vice versa), resulting in hipErrorInvalidImage.
    """
    if not paths.kpack_files:
        return

    names = {path.name for path in paths.kpack_files}
    required = {"rccl_lib_gfx950.kpack", "rccl_test_gfx950.kpack"}
    missing = sorted(required - names)
    if missing:
        raise FileNotFoundError(
            "TheRock kpack artifact tree is incomplete; missing: " + ", ".join(missing)
        )


def render_node_preflight_script() -> str:
    """Render the compute-node payload passed to ``srun ... bash -c``."""
    return r"""set -eu
host=$(hostname -s)
resolved_rccl=$(ldd "$ACCL_PREFLIGHT_BINARY" | awk '/librccl[.]so/{print $3; exit}')
test -n "$resolved_rccl"
test "$(readlink -f "$resolved_rccl")" = "$(readlink -f "$ACCL_RCCL_LIB")"
resolved_hip=$(ldd "$ACCL_PREFLIGHT_BINARY" | awk '/libamdhip64[.]so/{print $3; exit}')
test -n "$resolved_hip"
case "$(readlink -f "$resolved_hip")" in "$ROCM_PATH"/*) ;; *) echo "unexpected HIP runtime: $resolved_hip" >&2; exit 1 ;; esac
test "$(sha256sum "$ACCL_RCCL_LIB" | awk '{print $1}')" = "$ACCL_EXPECT_RCCL_SHA256"
test "$(sha256sum "$ACCL_PLUGIN" | awk '{print $1}')" = "$ACCL_EXPECT_PLUGIN_SHA256"
sha256sum --check --strict <<< "$ACCL_EXPECT_BINARY_SHA256"
readelf -Ws "$ACCL_PLUGIN" | grep -q ' ncclProfiler_v5$'
has_kpack_ref() { readelf -SW "$1" | grep -q '[.]rocm_kpack_ref'; }
if [ "$ACCL_KPACK_COUNT" -gt 0 ]; then
  for kpack in $ACCL_KPACK_FILES; do test -s "$kpack"; done
  has_kpack_ref "$ACCL_RCCL_LIB"
  for binary in $ACCL_TEST_BINARIES; do
    has_kpack_ref "$binary"
  done
else
  if has_kpack_ref "$ACCL_RCCL_LIB"; then
    echo "librccl.so is kpack-stripped but no kpack archives were fetched" >&2
    exit 1
  fi
  for binary in $ACCL_TEST_BINARIES; do
    if has_kpack_ref "$binary"; then
      echo "$binary is kpack-stripped but no kpack archives were fetched" >&2
      exit 1
    fi
  done
fi
rocminfo_bin="$ROCM_PATH/bin/rocminfo"
python_bin=/usr/bin/python3
if [ ! -x "$python_bin" ]; then python_bin=/usr/local/bin/python3; fi
if [ ! -x "$rocminfo_bin" ] && [ -x "$python_bin" ] && [ -f "$ROCM_PATH/bin/rocm_agent_enumerator" ]; then
  archs=$("$python_bin" "$ROCM_PATH/bin/rocm_agent_enumerator" | sort -u | paste -sd, -)
else
  if [ ! -x "$rocminfo_bin" ]; then rocminfo_bin=$(command -v rocminfo); fi
  archs=$("$rocminfo_bin" 2>/dev/null | sed -n 's/.*Name:[[:space:]]*\(gfx[0-9a-f]*\).*/\1/p' | sort -u | paste -sd, -)
fi
case ",$archs," in *,gfx950,*) ;; *) echo "unexpected GPU architecture(s): $archs" >&2; exit 1 ;; esac
printf 'host=%s arch=%s rccl=%s plugin=%s hip=%s kpacks=%s\n' "$host" "$archs" "$ACCL_EXPECT_RCCL_SHA256" "$ACCL_EXPECT_PLUGIN_SHA256" "$(readlink -f "$resolved_hip")" "$ACCL_KPACK_COUNT"
"""


def render_slurm_script(
    paths: ArtifactPaths,
    work_dir: Path,
    config: RunConfig,
) -> str:
    validate_kpack_layout(paths)
    mpi_root = config.mpi_root.resolve()
    mpi_launcher = mpi_root / "bin" / "mpirun"
    if not mpi_launcher.is_file():
        raise FileNotFoundError(f"Open MPI launcher does not exist: {mpi_launcher}")
    mpi_lib_dir = mpi_root / "lib"
    if not mpi_lib_dir.is_dir():
        raise FileNotFoundError(
            f"Open MPI library directory does not exist: {mpi_lib_dir}"
        )
    raw_dir = work_dir / "raw"
    test_log_dir = work_dir / "rccl-tests"
    status_file = work_dir / "collective-status.tsv"
    preflight_log = work_dir / "preflight.log"
    lib_dir = paths.rccl_library.parent
    sysdeps_dir = paths.root / "lib" / "rocm_sysdeps" / "lib"
    ld_paths = [str(lib_dir)]
    if sysdeps_dir.is_dir():
        ld_paths.append(str(sysdeps_dir.resolve()))
    if mpi_lib_dir.resolve() != lib_dir.resolve():
        ld_paths.append(str(mpi_lib_dir.resolve()))

    # The GitHub runner and the Ruby compute nodes use different Linux
    # distributions. In particular, setup-python adds a Python toolcache to
    # PATH and LD_LIBRARY_PATH that requires a newer glibc than the compute
    # nodes provide. Keep the runner environment for this Python driver, but
    # give the Slurm payload a node-local PATH and only the fetched artifact
    # libraries it needs.
    path_entries = [
        str(mpi_root / "bin"),
        str(paths.root / "bin"),
        "/usr/bin",
        "/bin",
        "/usr/sbin",
        "/sbin",
    ]

    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        (
            "unset PYTHONHOME PYTHONPATH VIRTUAL_ENV "
            "ROCM_KPACK_PATH ROCM_KPACK_PATH_PREFIX "
            "ACTIONS_RUNTIME_TOKEN ACTIONS_ID_TOKEN_REQUEST_TOKEN "
            "ACTIONS_ID_TOKEN_REQUEST_URL ACTIONS_RUNTIME_URL "
            "ACTIONS_RESULTS_URL || true"
        ),
        _shell_export("PATH", ":".join(path_entries)),
        _shell_export("LD_LIBRARY_PATH", ":".join(ld_paths)),
        _shell_export("ROCM_PATH", str(paths.root)),
        _shell_export("HIP_PATH", str(paths.root)),
        _shell_export("NCCL_PROFILER_PLUGIN", str(paths.profiler_plugin)),
        _shell_export("ACCL_PROFILER_MIN_SIZE_BYTES", "0"),
        _shell_export("ACCL_PROFILER_OUTPUT_DIR", str(raw_dir / "mpi-preflight")),
        _shell_export("NCCL_DEBUG", "WARN"),
        _shell_export("ACCL_RCCL_LIB", str(paths.rccl_library)),
        _shell_export("ACCL_PLUGIN", str(paths.profiler_plugin)),
        _shell_export("ACCL_MPIRUN", str(mpi_launcher)),
        _shell_export("ACCL_EXPECT_NODES", str(config.nodes)),
        _shell_export("ACCL_EXPECT_RANKS", str(config.ranks)),
        _shell_export("ACCL_GPUS_PER_NODE", str(config.gpus_per_node)),
        _shell_export("ACCL_PREFLIGHT_BINARY", str(paths.binaries["all_reduce_perf"])),
        _shell_export(
            "ACCL_TEST_BINARIES",
            " ".join(str(paths.binaries[name]) for name in COLLECTIVES),
        ),
        _shell_export(
            "ACCL_KPACK_FILES", " ".join(str(path) for path in paths.kpack_files)
        ),
        _shell_export("ACCL_KPACK_COUNT", str(len(paths.kpack_files))),
        _shell_export("ACCL_EXPECT_RCCL_SHA256", sha256_file(paths.rccl_library)),
        _shell_export("ACCL_EXPECT_PLUGIN_SHA256", sha256_file(paths.profiler_plugin)),
        _shell_export(
            "ACCL_EXPECT_BINARY_SHA256",
            "\n".join(
                f"{sha256_file(path)}  {path}" for path in paths.binaries.values()
            ),
        ),
    ]
    lines.extend(_shell_export(name, value) for name, value in RUBY_RCCL_ENV.items())
    lines.extend(
        [
            f"mkdir -p {shlex.quote(str(raw_dir))} {shlex.quote(str(test_log_dir))}",
            f": > {shlex.quote(str(status_file))}",
            f": > {shlex.quote(str(preflight_log))}",
            "preflight_rc=0",
            (
                'mpi_host_lines=$(scontrol show hostnames "$SLURM_JOB_NODELIST" '
                f"2>> {shlex.quote(str(preflight_log))}) || preflight_rc=$?"
            ),
            "mpi_host_count=0",
            "mpi_hosts=",
            'if [ "$preflight_rc" -eq 0 ]; then',
            "  while IFS= read -r host; do",
            '    [ -n "$host" ] || continue',
            "    mpi_host_count=$((mpi_host_count + 1))",
            '    mpi_hosts="${mpi_hosts:+${mpi_hosts},}${host}:${ACCL_GPUS_PER_NODE}"',
            '  done <<< "$mpi_host_lines"',
            '  if [ "$mpi_host_count" -ne "$ACCL_EXPECT_NODES" ]; then',
            (
                "    printf 'expected %s Slurm hosts, found %s: %s\\n' "
                '"$ACCL_EXPECT_NODES" "$mpi_host_count" "$mpi_host_lines" >> '
                f"{shlex.quote(str(preflight_log))}"
            ),
            "    preflight_rc=1",
            "  fi",
            "fi",
            'export ACCL_MPI_HOSTS="$mpi_hosts"',
            (
                "printf 'mpi_launcher=%s mpi_hosts=%s ranks=%s\\n' "
                '"$ACCL_MPIRUN" "$ACCL_MPI_HOSTS" "$ACCL_EXPECT_RANKS" >> '
                f"{shlex.quote(str(preflight_log))}"
            ),
            'if [ "$preflight_rc" -eq 0 ]; then',
            (
                f'  "$ACCL_MPIRUN" --version >> {shlex.quote(str(preflight_log))} '
                "2>&1 || preflight_rc=$?"
            ),
            "fi",
            'if [ "$preflight_rc" -eq 0 ]; then',
            (
                f"  srun --nodes={config.nodes} --ntasks={config.nodes} --ntasks-per-node=1 "
                "--kill-on-bad-exit=1 bash -c "
                f"{shlex.quote(render_node_preflight_script())} "
                f">> {shlex.quote(str(preflight_log))} 2>&1 || preflight_rc=$?"
            ),
            "fi",
            'if [ "$preflight_rc" -eq 0 ]; then',
            "  "
            + _mpi_command(
                paths,
                config,
                (
                    'set -e; test "${OMPI_COMM_WORLD_SIZE:-}" = "$ACCL_EXPECT_RANKS"; '
                    'test "${OMPI_COMM_WORLD_LOCAL_SIZE:-}" = "$ACCL_GPUS_PER_NODE"; '
                    'test "${OMPI_COMM_WORLD_LOCAL_RANK:-}" -lt "$ACCL_GPUS_PER_NODE"; '
                    "printf 'mpi_host=%s rank=%s local_rank=%s world=%s local_size=%s\\n' "
                    '"$(hostname -s)" "$OMPI_COMM_WORLD_RANK" '
                    '"$OMPI_COMM_WORLD_LOCAL_RANK" "$OMPI_COMM_WORLD_SIZE" '
                    '"$OMPI_COMM_WORLD_LOCAL_SIZE"'
                ),
            )
            + f" >> {shlex.quote(str(preflight_log))} 2>&1 || preflight_rc=$?",
            "fi",
            'if [ "$preflight_rc" -ne 0 ]; then',
            f"  printf '%s\\t%s\\n' preflight \"$preflight_rc\" >> {shlex.quote(str(status_file))}",
        ]
    )
    for binary in COLLECTIVES:
        lines.append(
            f"  printf '%s\\t%s\\n' {shlex.quote(binary)} 125 >> "
            f"{shlex.quote(str(status_file))}"
        )
    lines.extend(
        [
            '  exit "$preflight_rc"',
            "fi",
            f"printf '%s\\t%s\\n' preflight 0 >> {shlex.quote(str(status_file))}",
            "overall_rc=0",
        ]
    )

    for index, binary in enumerate(COLLECTIVES):
        output_dir = raw_dir / binary
        log_file = test_log_dir / f"{binary}.log"
        debug_level = "INFO" if index == 0 else "WARN"
        program = [
            str(paths.binaries[binary]),
            "-b",
            config.min_bytes,
            "-e",
            config.max_bytes,
            "-f",
            str(config.step_factor),
            "-g",
            "1",
            "-d",
            "float",
            "-n",
            str(config.iterations),
            "-w",
            str(config.warmup_iterations),
        ]
        lines.extend(
            [
                f"mkdir -p {shlex.quote(str(output_dir))}",
                _shell_export("ACCL_PROFILER_OUTPUT_DIR", str(output_dir)),
                _shell_export("NCCL_DEBUG", debug_level),
                f"echo 'Running {binary} with ACCL profiler'",
                f"{_mpi_command(paths, config, program)} 2>&1 | tee {shlex.quote(str(log_file))}",
                "collective_rc=${PIPESTATUS[0]}",
                (
                    f"printf '%s\\t%s\\n' {shlex.quote(binary)} \"$collective_rc\" >> "
                    f"{shlex.quote(str(status_file))}"
                ),
                'if [ "$collective_rc" -ne 0 ]; then overall_rc=1; fi',
            ]
        )
    lines.extend(['exit "$overall_rc"', ""])
    return "\n".join(lines)


def submit_slurm_job(script_path: Path, work_dir: Path, config: RunConfig) -> str:
    command = [
        "sbatch",
        "--parsable",
        "--job-name=rccl-accl-profiler",
        f"--partition={config.partition}",
        f"--nodes={config.nodes}",
        f"--ntasks={config.ranks}",
        f"--ntasks-per-node={config.gpus_per_node}",
        "--exclusive",
        f"--time={config.timeout_minutes}:00",
        f"--output={work_dir / 'slurm' / 'accl-%j.out'}",
        f"--error={work_dir / 'slurm' / 'accl-%j.err'}",
    ]
    if config.constraint:
        command.append(f"--constraint={config.constraint}")
    command.append(str(script_path))
    log.info("Submitting: %s", shlex.join(command))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    slurm_dir = work_dir / "slurm"
    (slurm_dir / "sbatch.stdout").write_text(result.stdout, encoding="utf-8")
    (slurm_dir / "sbatch.stderr").write_text(result.stderr, encoding="utf-8")
    result.check_returncode()
    job_id = result.stdout.strip().split(";", maxsplit=1)[0]
    if not job_id.isdigit():
        raise RuntimeError(f"Could not parse Slurm job ID from: {result.stdout!r}")
    (slurm_dir / "job_id.txt").write_text(job_id + "\n", encoding="utf-8")
    return job_id


def cancel_slurm_job(job_id: str) -> None:
    if not job_id:
        return
    log.warning("Cancelling Slurm job %s", job_id)
    subprocess.run(["scancel", job_id], check=False)


def _normalize_slurm_state(state: str) -> str:
    """Return the base Slurm state without reason text or a trailing '+' suffix."""
    return state.strip().split(maxsplit=1)[0].rstrip("+") if state.strip() else ""


def wait_for_slurm_job(job_id: str, timeout_minutes: int) -> tuple[str, str]:
    run_deadline = None
    previous_state = ""
    consecutive_squeue_errors = 0
    while True:
        result = subprocess.run(
            ["squeue", "--noheader", "--jobs", job_id, "--format=%T"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            consecutive_squeue_errors += 1
            log.warning(
                "squeue failed for job %s (%d/%d): %s",
                job_id,
                consecutive_squeue_errors,
                SQUEUE_MAX_CONSECUTIVE_ERRORS,
                result.stderr.strip() or f"exit {result.returncode}",
            )
            if consecutive_squeue_errors >= SQUEUE_MAX_CONSECUTIVE_ERRORS:
                raise RuntimeError(
                    f"squeue failed {consecutive_squeue_errors} consecutive times "
                    f"for Slurm job {job_id}"
                )
            time.sleep(SQUEUE_POLL_SECONDS)
            continue

        consecutive_squeue_errors = 0
        state = result.stdout.strip().splitlines()
        if not state:
            break
        current_state = _normalize_slurm_state(state[0])
        if current_state != previous_state:
            log.info("Slurm job %s state: %s", job_id, current_state)
            previous_state = current_state
        if current_state in {"RUNNING", "COMPLETING", "STAGE_OUT"}:
            now = time.monotonic()
            if run_deadline is None:
                run_deadline = now + timeout_minutes * 60
            elif now >= run_deadline:
                cancel_slurm_job(job_id)
                raise TimeoutError(
                    f"Slurm job {job_id} exceeded {timeout_minutes} running minutes"
                )
        time.sleep(SQUEUE_POLL_SECONDS)

    accounting_deadline = time.monotonic() + SACCT_TIMEOUT_SECONDS
    last_state = ""
    last_exit_code = ""
    while time.monotonic() < accounting_deadline:
        result = subprocess.run(
            [
                "sacct",
                "--noheader",
                "--parsable2",
                "--allocations",
                "--jobs",
                job_id,
                "--format=State,ExitCode",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            log.warning(
                "sacct failed for job %s: %s",
                job_id,
                result.stderr.strip() or f"exit {result.returncode}",
            )
            time.sleep(SACCT_POLL_SECONDS)
            continue
        rows = [line for line in result.stdout.splitlines() if line.strip()]
        if rows:
            fields = rows[0].split("|")
            last_state = _normalize_slurm_state(fields[0])
            last_exit_code = fields[1] if len(fields) > 1 else ""
            if last_state in SLURM_TERMINAL_STATES:
                return last_state, last_exit_code
        time.sleep(SACCT_POLL_SECONDS)
    raise RuntimeError(
        f"Slurm accounting did not report a terminal state for job {job_id} "
        f"within {SACCT_TIMEOUT_SECONDS} seconds; "
        f"last_state={last_state or 'UNKNOWN'}, exit_code={last_exit_code}"
    )


def parse_collective_status(status_file: Path) -> dict[str, int]:
    statuses: dict[str, int] = {}
    if not status_file.is_file():
        return statuses
    for line in status_file.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) != 2:
            continue
        try:
            statuses[fields[0]] = int(fields[1])
        except ValueError:
            continue
    return statuses


def validate_collective_output(
    output_dir: Path,
    expected_collective: str,
    expected_ranks: int,
    warmup_iterations: int,
    expected_sizes: set[int] | None = None,
    p2p_max_bytes: int | None = None,
) -> dict:
    """Validate one collective's profiler output.

    p2p_max_bytes is the largest size RCCL should run as per-peer Send/Recv
    tasks, which the plugin records as coll_algo "P2P": smaller-or-equal sizes
    must be P2P and larger ones must not. None means no record may be P2P.
    """
    files = sorted(output_dir.glob("*.jsonl")) if output_dir.is_dir() else []
    if not files:
        raise ValueError(f"No profiler JSONL files in {output_dir}")

    rank_sizes: dict[int, set[int]] = {}
    sample_counts: dict[tuple[int, int], int] = {}
    wrong_path: set[tuple[int, str]] = set()
    record_count = 0

    for path in files:
        if path.stat().st_size == 0:
            raise ValueError(f"Profiler output is empty: {path}")
        objects = []
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                objects.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON in {path}:{line_number}: {exc}"
                ) from exc

        if not objects:
            raise ValueError(f"Profiler output has no JSON objects: {path}")
        summaries = [obj["summary"] for obj in objects if "summary" in obj]
        if len(summaries) != 1 or "summary" not in objects[-1]:
            raise ValueError(f"Expected one final summary in {path}")
        summary = summaries[0]
        if (
            summary.get("complete") is not True
            or summary.get("dropped_collectives", 0) != 0
            or summary.get("leaked_collectives", 0) != 0
        ):
            raise ValueError(f"Incomplete profiler summary in {path}: {summary}")

        file_records = 0
        for obj in objects:
            coll_perf = obj.get("coll_perf")
            if coll_perf is None:
                continue
            header = obj.get("header")
            if not isinstance(header, dict):
                raise ValueError(f"Missing header in collective record from {path}")
            if coll_perf.get("coll") != expected_collective:
                raise ValueError(
                    f"Unexpected collective in {path}: {coll_perf.get('coll')!r}; "
                    f"expected {expected_collective!r}"
                )
            rank = header.get("rank")
            n_ranks = header.get("n_ranks")
            size = coll_perf.get("coll_msg_size_bytes")
            if not isinstance(rank, int) or not isinstance(size, int):
                raise ValueError(f"Invalid rank or message size in {path}")
            if n_ranks != expected_ranks:
                raise ValueError(
                    f"Rank {rank} in {path} reports n_ranks={n_ranks}; "
                    f"expected {expected_ranks}"
                )
            decomposition = coll_perf.get("decomposition")
            if not isinstance(decomposition, dict) or not DECOMPOSITION_FIELDS.issubset(
                decomposition
            ):
                missing = DECOMPOSITION_FIELDS - set(decomposition or {})
                raise ValueError(
                    f"Missing decomposition fields in {path}: {sorted(missing)}"
                )
            event_trace = coll_perf.get("event_trace_ts")
            kernel_events = (
                event_trace.get("kernel_events")
                if isinstance(event_trace, dict)
                else None
            )
            if not isinstance(kernel_events, list) or not kernel_events:
                raise ValueError(f"Missing kernel events in {path}")

            algo = coll_perf.get("coll_algo")
            expect_p2p = p2p_max_bytes is not None and size <= p2p_max_bytes
            if (algo == "P2P") != expect_p2p:
                wrong_path.add((size, str(algo)))

            rank_sizes.setdefault(rank, set()).add(size)
            key = (rank, size)
            sample_counts[key] = sample_counts.get(key, 0) + 1
            file_records += 1
            record_count += 1
        if file_records == 0:
            raise ValueError(f"No collective records in {path}")

    if wrong_path:
        rule = (
            "no size may be recorded as coll_algo P2P"
            if p2p_max_bytes is None
            else f"sizes <= {p2p_max_bytes} must be recorded as coll_algo P2P "
            "and larger ones must not"
        )
        raise ValueError(
            f"P2P path mismatch in {output_dir}: {rule}; got "
            + ", ".join(f"size={size} algo={algo}" for size, algo in sorted(wrong_path))
        )

    expected_rank_set = set(range(expected_ranks))
    observed_rank_set = set(rank_sizes)
    if observed_rank_set != expected_rank_set:
        raise ValueError(
            f"Rank coverage mismatch in {output_dir}: observed={sorted(observed_rank_set)}, "
            f"expected={sorted(expected_rank_set)}"
        )

    reference_sizes = rank_sizes[0]
    if expected_sizes is not None and reference_sizes != expected_sizes:
        raise ValueError(
            f"Requested message-size coverage mismatch: observed={sorted(reference_sizes)}, "
            f"expected={sorted(expected_sizes)}"
        )
    for rank, sizes in rank_sizes.items():
        if sizes != reference_sizes:
            raise ValueError(
                f"Message-size coverage differs for rank {rank}: "
                f"observed={sorted(sizes)}, expected={sorted(reference_sizes)}"
            )
    too_short = {
        f"rank={rank},size={size}": count
        for (rank, size), count in sample_counts.items()
        if count <= warmup_iterations
    }
    if too_short:
        raise ValueError(
            "No post-warmup sample for one or more rank/size groups: "
            + json.dumps(too_short, sort_keys=True)
        )

    return {
        "files": len(files),
        "records": record_count,
        "ranks": sorted(observed_rank_set),
        "message_sizes": sorted(reference_sizes),
        "minimum_samples_per_rank_size": min(sample_counts.values()),
    }


def generate_reports(paths: ArtifactPaths, work_dir: Path, warmup: int) -> list[str]:
    errors = []
    report_dir = work_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    combined_parts = []
    for binary in COLLECTIVES:
        raw_dir = work_dir / "raw" / binary
        output = report_dir / f"{binary}.txt"
        if not raw_dir.is_dir():
            errors.append(f"{binary}: raw output directory is missing")
            continue
        result = subprocess.run(
            [
                sys.executable,
                str(paths.report_script),
                "single",
                "--input",
                str(raw_dir),
                "--warmup",
                str(warmup),
                "--output",
                str(output),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            errors.append(
                f"{binary}: accl_report.py failed with {result.returncode}: "
                f"{result.stderr.strip()}"
            )
            continue
        combined_parts.append(f"### {binary}\n\n{output.read_text(encoding='utf-8')}")
    (work_dir / "accl_report.txt").write_text(
        "\n\n".join(combined_parts), encoding="utf-8"
    )
    return errors


def build_manifest(
    paths: ArtifactPaths,
    config: RunConfig,
    statuses: dict[str, int],
    validation: dict[str, dict],
    errors: list[str],
    job_id: str,
    slurm_state: str,
    slurm_exit_code: str,
) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repository": os.environ.get("GITHUB_REPOSITORY", ""),
        "repository_sha": os.environ.get("GITHUB_SHA", ""),
        "workflow_run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "workflow_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", ""),
        "artifact_run_id": os.environ.get("ARTIFACT_RUN_ID", ""),
        "slurm": {
            "job_id": job_id,
            "state": slurm_state,
            "exit_code": slurm_exit_code,
            "partition": config.partition,
            "nodes": config.nodes,
            "gpus_per_node": config.gpus_per_node,
            "ranks": config.ranks,
        },
        "artifacts": {
            "root": str(paths.root),
            "librccl": str(paths.rccl_library),
            "librccl_sha256": sha256_file(paths.rccl_library),
            "mpi_launcher": str(config.mpi_root.resolve() / "bin" / "mpirun"),
            "profiler": str(paths.profiler_plugin),
            "profiler_sha256": sha256_file(paths.profiler_plugin),
            "report_script": str(paths.report_script),
            "kpacks": [
                {
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
                for path in paths.kpack_files
            ],
        },
        "sweep": {
            "min_bytes": config.min_bytes,
            "max_bytes": config.max_bytes,
            "step_factor": config.step_factor,
            "iterations": config.iterations,
            "warmup_iterations": config.warmup_iterations,
        },
        "collectives": {
            binary: {
                "expected_name": COLLECTIVES[binary],
                "exit_code": statuses.get(binary),
                "validation": validation.get(binary),
            }
            for binary in COLLECTIVES
        },
        "deferred": {
            "alltoall_perf": (
                "Coverage of RCCL's pivot, CE and GDA AlltoAll paths under the "
                "profiler is unchecked."
            )
        },
        "environment": RUBY_RCCL_ENV,
        "errors": errors,
    }


def render_summary(manifest: dict) -> str:
    lines = [
        "ACCL profiler decomposition",
        f"Overall: {'FAIL' if manifest['errors'] else 'PASS'}",
        f"Slurm job: {manifest['slurm']['job_id'] or 'not submitted'} ({manifest['slurm']['state']})",
        "",
        "Collective | result | process exit | profiler validation",
    ]
    for binary, result in manifest["collectives"].items():
        validated = result["validation"] is not None
        report_failed = any(
            error.startswith(f"{binary}:") for error in manifest["errors"]
        )
        passed = result["exit_code"] == 0 and validated and not report_failed
        lines.append(
            f"{binary} | {'PASS' if passed else 'FAIL'} | {result['exit_code']} | {'PASS' if validated else 'FAIL'}"
        )
    if manifest["errors"]:
        lines.extend(["", "Errors:", *manifest["errors"]])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--partition", default="meta64")
    parser.add_argument("--constraint", default="")
    parser.add_argument("--timeout-minutes", type=int, default=90)
    parser.add_argument("--min-bytes", default="1K")
    parser.add_argument("--max-bytes", default="256M")
    parser.add_argument("--step-factor", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--warmup-iterations", type=int, default=2)
    parser.add_argument(
        "--mpi-root",
        type=Path,
        default=Path("/apps/sp/ompi-install"),
        help=(
            "Shared Open MPI installation visible on the Ruby runner and compute nodes"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the Slurm script after artifact discovery without submitting it",
    )
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    signal.signal(signal.SIGINT, _raise_keyboard_interrupt)

    if args.nodes < 1 or args.gpus_per_node < 1:
        parser.error("--nodes and --gpus-per-node must be positive")
    config = RunConfig(
        nodes=args.nodes,
        gpus_per_node=args.gpus_per_node,
        partition=args.partition,
        constraint=args.constraint,
        timeout_minutes=args.timeout_minutes,
        min_bytes=args.min_bytes,
        max_bytes=args.max_bytes,
        step_factor=args.step_factor,
        iterations=args.iterations,
        warmup_iterations=args.warmup_iterations,
        mpi_root=args.mpi_root,
    )
    if (
        config.iterations < 1
        or config.warmup_iterations < 0
        or config.timeout_minutes < 1
    ):
        parser.error(
            "iterations/timeout must be positive; warmup_iterations cannot be negative"
        )
    try:
        expected_sizes = {
            name: message_sizes(config, name) for name in COLLECTIVES.values()
        }
    except ValueError as exc:
        parser.error(str(exc))

    paths = discover_artifacts(args.artifact_dir)
    work_dir = args.work_dir.resolve()
    (work_dir / "slurm").mkdir(parents=True, exist_ok=True)
    script_path = work_dir / "run-accl-profiler.sbatch"
    script_path.write_text(
        render_slurm_script(paths, work_dir, config), encoding="utf-8"
    )
    script_path.chmod(0o700)
    if args.dry_run:
        log.info("Dry run complete; Slurm script written to %s", script_path)
        return 0

    job_id = ""
    slurm_state = "NOT_SUBMITTED"
    slurm_exit_code = ""
    errors: list[str] = []
    try:
        job_id = submit_slurm_job(script_path, work_dir, config)
        log.info("Submitted Slurm job %s", job_id)
        slurm_state, slurm_exit_code = wait_for_slurm_job(
            job_id, config.timeout_minutes + 5
        )
        log.info(
            "Slurm job %s completed: state=%s exit_code=%s",
            job_id,
            slurm_state,
            slurm_exit_code,
        )
    except (KeyboardInterrupt, SystemExit):
        cancel_slurm_job(job_id)
        raise
    except (
        Exception
    ) as exc:  # Preserve artifacts and manifest on infrastructure errors.
        cancel_slurm_job(job_id)
        slurm_state = "ERROR"
        errors.append(str(exc))

    statuses = parse_collective_status(work_dir / "collective-status.tsv")
    if statuses.get("preflight") != 0:
        errors.append(f"preflight failed or did not run: {statuses.get('preflight')}")

    validation = {}
    for binary, expected_name in COLLECTIVES.items():
        if statuses.get(binary) != 0:
            errors.append(f"{binary} exit code: {statuses.get(binary)}")
        try:
            validation[binary] = validate_collective_output(
                work_dir / "raw" / binary,
                expected_name,
                config.ranks,
                config.warmup_iterations,
                expected_sizes[expected_name],
                direct_allgather_max_bytes(config)
                if expected_name == "AllGather"
                else None,
            )
        except (OSError, ValueError) as exc:
            errors.append(f"{binary}: {exc}")

    errors.extend(generate_reports(paths, work_dir, config.warmup_iterations))
    if slurm_state != "COMPLETED" or slurm_exit_code != "0:0":
        errors.append(
            f"Slurm allocation did not complete successfully: "
            f"state={slurm_state}, exit_code={slurm_exit_code}"
        )

    manifest = build_manifest(
        paths,
        config,
        statuses,
        validation,
        errors,
        job_id,
        slurm_state,
        slurm_exit_code,
    )
    (work_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_github_summary(render_summary(manifest))
    if errors:
        for error in errors:
            log.error("%s", error)
        return 1
    log.info("All five ACCL-profiler collective runs passed validation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
