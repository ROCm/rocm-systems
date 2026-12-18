#!/usr/bin/env python3

# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run ROCgdb's gdb.rocm testsuite on rocjitsu and compare it with a baseline.

DejaGnu runs one job per .exp file. Each job is wrapped in a `rocjitsu --daemon`
of its own (an emulated GPU per job), so the jobs run in parallel without
sharing GPU state. The run happens in a throw-away sibling copy of a configured
gdb/testsuite build directory, so that directory is never modified. The per-file
gdb.sum results are condensed into summary.json and compared with a checked-in
per-architecture baseline of the known non-passing test cases.
"""

from __future__ import annotations

import argparse
import collections
from collections.abc import Callable
import contextlib
import dataclasses
import datetime as dt
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import NoReturn
import uuid

PROFILE_ARCH = {"mi300x": "gfx942", "mi350x": "gfx950", "mi450x": "gfx1250"}

STATUSES = (
    "PASS",
    "FAIL",
    "XFAIL",
    "XPASS",
    "KFAIL",
    "KPASS",
    "UNRESOLVED",
    "UNTESTED",
    "UNSUPPORTED",
    "ERROR",
    "WARNING",
)
# Everything that is neither an expected outcome nor a WARNING (which only
# describes the host) is compared with the baseline.
TRACKED_STATUSES = frozenset(STATUSES) - {"PASS", "XFAIL", "KFAIL", "WARNING"}

RESULT_RE = re.compile(rf"^({'|'.join(STATUSES)}): (.*)$")
RUNNING_RE = re.compile(r"^Running .*/gdb\.rocm/([^/\s]+\.exp) \.\.\.$")
SUMMARY_MARKER = "=== gdb Summary ==="
# DejaGnu appends this to a test case that ran into its timeout. Which way a
# test case fails does not change which test case it is.
TIMEOUT_SUFFIX_RE = re.compile(r"\s*\(timeout\)$")

# Written to the output directory when a run starts: what marks it as runner
# output, and which files the run selected, whatever became of them.
SELECTION_FILE = "selection.json"

# What a configured testsuite build dir must provide for the run's copy of it.
BUILD_FILES = ("Makefile", "site.exp", "config.status")

ROCJITSU_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ROCJITSU = ROCJITSU_DIR / "build/tools/rocjitsu/rocjitsu"
BASELINE_DIR = ROCJITSU_DIR / "tests/rocgdb/baselines"

# Set on everything the run starts, so leftovers can be found by environment
# whatever process group or parent they ended up with.
RUN_TOKEN_ENV = "RJ_ROCGDB_SUITE_RUN"

# DejaGnu writes a summary even when `timeout` stops it, so the exit status is
# kept to tell a killed job from a finished one. Each job marks its processes,
# the daemon included, with its own name and sweeps them as soon as it ends, so
# that a wedged job does not leave a daemon, keeper or debugger running for the
# rest of the suite.
JOB_WRAPPER = """\
#!/bin/sh
# One DejaGnu job on an emulated GPU of its own.
for arg in "$@"; do
    case $arg in *.exp) name=$(basename "$arg" .exp) ;; esac
done
[ -n "$name" ] || {{ echo "no .exp file in: $*" >&2; exit 2; }}
job_dir={jobs_dir}/$name
mkdir -p "$job_dir/lock" || exit 1
gpu_flags=
case $name in multi-gpu-*) gpu_flags="--gpus-per-node 2" ;; esac
# A GDB_LOCK_DIR per job keeps the jobs from serializing on one GPU lock.
{token_env}="${token_env}:$name" timeout -k 10 {job_timeout} {rocjitsu} --daemon --profile {profile} \\
    --cpu-thread-budget {threads} $gpu_flags -- \\
    env ROCM_PATH={rocm_path} HCC_AMDGPU_TARGET={arch}{extra_env} \\
    runtest "GDB_LOCK_DIR=$job_dir/lock" "$@" 2> "$job_dir/rocjitsu.stderr"
status=$?
echo "$status" > "$job_dir/exit-status"
{python} {runner} --reap "${token_env}:$name"
exit $status
"""

# Environment that changes which test cases can pass.
SENSITIVE_ENVIRONMENT = (
    "rocm_version",
    "gdb_version",
    "testsuite_commit",
    "gdb_test_timeout",
    "ptrace_scope",
    "core_pattern",
    "core_ulimit",
)


def fail(message: str) -> NoReturn:
    print(message, file=sys.stderr)
    raise SystemExit(2)


@dataclasses.dataclass
class ExpResult:
    """What one .exp file reported."""

    counts: collections.Counter[str] = dataclasses.field(
        default_factory=collections.Counter
    )
    # (status, test case name) of every tracked non-pass, duplicates counted.
    non_pass: collections.Counter[tuple[str, str]] = dataclasses.field(
        default_factory=collections.Counter
    )
    passed: collections.Counter[str] = dataclasses.field(
        default_factory=collections.Counter
    )
    # False for a job that was killed before DejaGnu wrote its summary.
    complete: bool = False

    def non_pass_by_status(self) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for (status, name), count in sorted(self.non_pass.items()):
            grouped.setdefault(status, []).extend([name] * count)
        return grouped


def parse_sum(text: str) -> dict[str, ExpResult]:
    """Parse a gdb.sum: the one of a single .exp file or several combined."""
    results: dict[str, ExpResult] = {}
    current: ExpResult | None = None
    exp = ""
    for line in text.splitlines():
        if running := RUNNING_RE.match(line):
            exp = running.group(1)
            current = results.setdefault(exp, ExpResult())
        elif (result := RESULT_RE.match(line)) and current is not None:
            status, name = result.groups()
            name = TIMEOUT_SUFFIX_RE.sub("", name.removeprefix(f"gdb.rocm/{exp}: "))
            current.counts[status] += 1
            if status == "PASS":
                current.passed[name] += 1
            elif status in TRACKED_STATUSES:
                current.non_pass[(status, name)] += 1
    if SUMMARY_MARKER in text:
        for result in results.values():
            result.complete = True
    return results


def load_results(sums: list[Path], jobs_dir: Path | None) -> dict[str, ExpResult]:
    """Parse gdb.sum files. With `jobs_dir`, a file is only complete if its job
    also ended by itself: DejaGnu writes a summary even when `timeout` kills it."""
    results: dict[str, ExpResult] = {}
    for path in sums:
        results.update(parse_sum(path.read_text(errors="replace")))
    if jobs_dir:
        for exp, result in results.items():
            result.complete &= job_ended_normally(jobs_dir / exp.removesuffix(".exp"))
    return results


@dataclasses.dataclass
class Comparison:
    """How a run differs from a baseline, as "STATUS: name" entries per .exp."""

    new: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    fixed: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # In the baseline, but now neither passing nor failing: not run any more.
    missing: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # Flaky test cases that did not pass in this run; tolerated either way.
    flaky_failed: dict[str, list[str]] = dataclasses.field(default_factory=dict)


def format_entries(entries: collections.Counter[tuple[str, str]]) -> list[str]:
    return [
        f"{status}: {name}"
        for (status, name), count in sorted(entries.items())
        for _ in range(count)
    ]


def compare(results: dict[str, ExpResult], baseline: dict) -> Comparison:
    """Compare the finished files of a run with the baseline."""
    comparison = Comparison()
    for exp, result in sorted(results.items()):
        if not result.complete:
            continue
        flaky = set(baseline.get("flaky", {}).get(exp, ()))
        non_pass = collections.Counter(
            {key: n for key, n in result.non_pass.items() if key[1] not in flaky}
        )
        if flaky_failed := sorted({name for _, name in result.non_pass} & flaky):
            comparison.flaky_failed[exp] = flaky_failed
        known = collections.Counter(
            (status, name)
            for status, names in baseline["non_pass"].get(exp, {}).items()
            for name in names
            if name not in flaky
        )
        unmatched = non_pass - known
        if new := format_entries(unmatched):
            comparison.new[exp] = new
        fixed: collections.Counter[tuple[str, str]] = collections.Counter()
        missing: collections.Counter[tuple[str, str]] = collections.Counter()
        passes = result.passed.copy()
        changed = collections.Counter(name for _, name in unmatched.elements())
        for (status, name), count in sorted((known - non_pass).items()):
            # A known occurrence is matched by its status first, then by a PASS
            # line (never more fixes than there are), then by the same name now
            # failing in another status (reported as NEW); the rest is missing.
            gone = min(count, passes[name])
            passes[name] -= gone
            if gone:
                fixed[(status, name)] = gone
            moved = min(count - gone, changed[name])
            changed[name] -= moved
            if count > gone + moved:
                missing[(status, name)] = count - gone - moved
        if fixed:
            comparison.fixed[exp] = format_entries(fixed)
        if missing:
            comparison.missing[exp] = format_entries(missing)
    return comparison


def read_file(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return "unavailable"


def git_head(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short=11", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def rocjitsu_revision(rocjitsu: Path) -> str:
    """The commit the CLI under test was built from, from its `--version`."""
    try:
        output = subprocess.check_output(
            [str(rocjitsu), "--version"], text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    match = re.search(r"^git revision: ([0-9a-f]{11})", output, re.MULTILINE)
    return match.group(1) if match else "unknown"


def gdb_version(gdb: Path | None) -> str:
    """First line of `gdb --version` of the debugger the tests drive."""
    try:
        return subprocess.check_output(
            [str(gdb), "--version"], text=True, stderr=subprocess.DEVNULL
        ).splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "unknown"


def describe_environment(
    args: argparse.Namespace, suite: Path | None, build: Path | None
) -> dict[str, object]:
    # The testsuite drives ../gdb of its build directory unless told otherwise.
    gdb = args.gdb or (build.parent / "gdb" if build else None)
    core_limit = resource.getrlimit(resource.RLIMIT_CORE)[0]
    environment: dict[str, object] = {
        "profile": args.profile,
        "arch": PROFILE_ARCH[args.profile],
        "rocm_version": read_file(f"{args.rocm_path}/.info/version"),
        "gdb_version": gdb_version(gdb),
        "testsuite_commit": git_head(suite) if suite else "unknown",
        "rocjitsu_commit": rocjitsu_revision(args.rocjitsu),
        "gdb_test_timeout": args.gdb_test_timeout,
        "ptrace_scope": read_file("/proc/sys/kernel/yama/ptrace_scope"),
        "core_pattern": read_file("/proc/sys/kernel/core_pattern"),
        "core_ulimit": (
            "unlimited" if core_limit == resource.RLIM_INFINITY else core_limit
        ),
    }
    if args.note:
        environment["note"] = args.note
    return environment


def environment_drift(
    current: dict[str, object], recorded: dict[str, object]
) -> list[str]:
    return [
        f"{key}: baseline {recorded[key]!r}, now {current[key]!r}"
        for key in SENSITIVE_ENVIRONMENT
        if key in recorded and recorded[key] != current.get(key)
    ]


def list_pids() -> list[int]:
    return [int(path.name) for path in Path("/proc").iterdir() if path.name.isdigit()]


def read_process_file(pid: int, name: str) -> bytes:
    try:
        return Path(f"/proc/{pid}/{name}").read_bytes()
    except OSError:
        return b""


def is_running(pid: int) -> bool:
    stat = read_process_file(pid, "stat")
    # The state follows the parenthesized command name; a zombie is already dead.
    return bool(stat) and stat.rpartition(b")")[2].split()[0] != b"Z"


def kill_all(pids: set[int], grace: float = 5.0) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, sig)
        deadline = time.monotonic() + grace
        while (
            pids := {pid for pid in pids if is_running(pid)}
        ) and time.monotonic() < deadline:
            time.sleep(0.1)
        if not pids:
            return


def survivors(find: Callable[[], set[int]], patience: float = 5.0) -> set[int]:
    """What `find` still returns after `patience` seconds, polling in between."""
    deadline = time.monotonic() + patience
    while (found := find()) and time.monotonic() < deadline:
        time.sleep(0.2)
    return found


def reap_run_leftovers(marker: str, patience: float = 5.0) -> list[str]:
    """Kill what a run, or one job of it, left behind; return those processes' names.

    A wedged session leaves its daemon behind, and the memory keeper of a
    daemon is reparented to init when the daemon goes. Anything still running
    shortly after the job ended is such a leftover.
    """
    # Only processes seen carrying the marker now, and the keepers of those, are
    # signalled: a pid recorded earlier may belong to somebody else by now.
    owners: set[int] = set()
    key = f"{RUN_TOKEN_ENV}={marker}".encode()

    def marked() -> set[int]:
        # A job's marker extends the run's: <token>:<job>.
        return {
            pid
            for pid in list_pids()
            if pid != os.getpid()
            and any(
                entry == key or entry.startswith(key + b":")
                for entry in read_process_file(pid, "environ").split(b"\0")
            )
        }

    def keepers() -> set[int]:
        # `rocjitsu-memory <owner pid> <name>` does not inherit the environment.
        found = set()
        for pid in list_pids():
            argv = read_process_file(pid, "cmdline").rstrip(b"\0").split(b"\0")
            if (
                len(argv) >= 2
                and Path(argv[0].decode(errors="replace")).name == "rocjitsu-memory"
                and argv[1].isdigit()
                and int(argv[1]) in owners
            ):
                found.add(pid)
        return found

    leftovers = []
    for find in (marked, keepers):
        found = survivors(find, patience)
        # A keeper is owned by the daemon and by every client of it.
        owners |= found
        leftovers += [
            Path(
                read_process_file(pid, "cmdline")
                .split(b"\0")[0]
                .decode(errors="replace")
            ).name
            for pid in found
        ]
        kill_all(found)
    return leftovers


def job_ended_normally(job_dir: Path) -> bool:
    """Whether runtest ended by itself, not by a kill.

    It exits 1 on failed test cases and 2 after an error in an .exp file; both
    leave a summary. A signal gives 124 (timeout) or 128 and more."""
    try:
        return (job_dir / "exit-status").read_text().strip() in ("0", "1", "2")
    except OSError:
        return False


def prepare_testsuite(build: Path, timeout: int) -> Path:
    """Copy the build dir to a sibling: gdb and data-directory are found relative to it."""
    copy = build.with_name(f"{build.name}.rocjitsu-{os.getpid()}")
    copy.mkdir()
    try:
        for name in BUILD_FILES:
            shutil.copy2(build / name, copy / name)
        # DejaGnu 1.6.3 rejects lowercase VAR=value arguments, so the timeout
        # goes below the generated part of site.exp, where local settings belong.
        with (copy / "site.exp").open("a") as site:
            site.write(f"\nset gdb_test_timeout {timeout}\n")
    except BaseException:  # including the SystemExit of SIGTERM
        shutil.rmtree(copy)
        raise
    return copy


def run_make(
    args: argparse.Namespace,
    token: str,
    testsuite: Path,
    wrapper: Path,
    tests: list[str],
    log: Path,
    should_stop: Callable[[], bool],
) -> bool:
    """Run `make check` until it ends or `should_stop` (polled) says so.

    Return whether make was still running and had to be stopped."""
    runtestflags = ["CC_FOR_TARGET=gcc", "CXX_FOR_TARGET=g++"]
    if args.gdb:
        runtestflags.append(f"GDB={shlex.quote(str(args.gdb.resolve()))}")
    command = [
        "make",
        "-C",
        str(testsuite),
        f"-j{args.jobs}",
        "check",
        # With RUNTESTFLAGS set, the testsuite only runs in parallel when forced.
        "FORCE_PARALLEL=1",
        # The Makefile hard-codes the directory it was configured in.
        f"abs_builddir={testsuite}",
        f"RUNTEST={wrapper}",
        f"RUNTESTFLAGS={' '.join(runtestflags)}",
        "TESTS=" + " ".join(f"gdb.rocm/{test}" for test in tests),
    ]
    with log.open("w") as stream:
        make = subprocess.Popen(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={**os.environ, RUN_TOKEN_ENV: token},
            start_new_session=True,
        )
        try:
            while True:
                try:
                    make.wait(timeout=10)
                    return False
                except subprocess.TimeoutExpired:
                    if should_stop():
                        break
        finally:
            interrupted = make.poll() is None
            if interrupted:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(make.pid, signal.SIGTERM)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    make.wait(timeout=15)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(make.pid, signal.SIGKILL)
                make.wait()
    return interrupted


def render_job_wrapper(args: argparse.Namespace, jobs_dir: Path) -> str:
    return JOB_WRAPPER.format(
        jobs_dir=shlex.quote(str(jobs_dir)),
        token_env=RUN_TOKEN_ENV,
        python=shlex.quote(sys.executable),
        runner=shlex.quote(str(Path(__file__).resolve())),
        job_timeout=args.timeout,
        rocjitsu=shlex.quote(str(args.rocjitsu.resolve())),
        profile=args.profile,
        threads=args.threads_per_job,
        rocm_path=shlex.quote(str(args.rocm_path)),
        arch=PROFILE_ARCH[args.profile],
        extra_env=" HSA_HOTSWAP_ENABLE=0" if args.profile == "mi450x" else "",
    )


def run_suite(
    args: argparse.Namespace,
    build: Path,
    tests: list[str],
    baseline: dict,
    output: Path,
) -> tuple[dict[str, ExpResult], bool]:
    """Run the tests; return their results and whether the run was cut short."""
    cancelled = tearing_down = False

    def on_sigterm(*_):
        # Once teardown has started it must finish, so only record the signal.
        nonlocal cancelled
        cancelled = True
        if not tearing_down:
            sys.exit(143)

    signal.signal(signal.SIGTERM, on_sigterm)
    token = uuid.uuid4().hex
    jobs_dir = output / "jobs"
    jobs_dir.mkdir()
    (output / SELECTION_FILE).write_text(json.dumps(tests))
    testsuite = scratch = None
    results: dict[str, ExpResult] = {}
    finished: dict[str, ExpResult] = {}
    stopped = False

    def collect() -> dict[str, ExpResult]:
        """Record the files that finished since the last call and return them."""
        count = len(finished)
        unseen = [
            path
            for path in sorted((testsuite / "outputs/gdb.rocm").glob("*/gdb.sum"))
            if f"{path.parent.name}.exp" not in finished
        ]
        fresh = {
            exp: result
            for exp, result in load_results(unseen, jobs_dir).items()
            if result.complete
        }
        finished.update(fresh)
        if len(finished) != count:
            print(f"{len(finished)}/{len(tests)} files finished", flush=True)
        return fresh

    def should_stop() -> bool:
        fresh = collect()
        return bool(args.stop_after_failure and compare(fresh, baseline).new)

    try:
        testsuite = prepare_testsuite(build, args.gdb_test_timeout)
        scratch = Path(tempfile.mkdtemp(prefix="rocgdb-suite-"))
        wrapper = scratch / "runtest-in-rocjitsu"
        wrapper.write_text(render_job_wrapper(args, jobs_dir))
        wrapper.chmod(0o755)
        print(
            f"running {len(tests)} file(s) on {args.profile} ({PROFILE_ARCH[args.profile]}) "
            f"with {args.jobs} jobs; logs in {output}",
            flush=True,
        )
        stopped = run_make(
            args, token, testsuite, wrapper, tests, output / "make.log", should_stop
        )
        collect()  # the files that finished last, which are no reason to stop
    finally:
        tearing_down = True
        if leftovers := reap_run_leftovers(token):
            print(
                "killed leftover processes of this run:", ", ".join(sorted(leftovers))
            )
        if testsuite:
            outputs = testsuite / "outputs/gdb.rocm"
            results = load_results(sorted(outputs.glob("*/gdb.sum")), jobs_dir)
            for log in outputs.glob("*/gdb.*"):
                kept = output / "tests" / log.parent.name
                kept.mkdir(parents=True, exist_ok=True)
                shutil.copy2(log, kept / log.name)
            shutil.rmtree(testsuite)
        if scratch:
            shutil.rmtree(scratch)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        if cancelled:
            sys.exit(143)
    return results, stopped


def print_report(
    results: dict[str, ExpResult], comparison: Comparison, incomplete: list[str]
) -> None:
    other_statuses = TRACKED_STATUSES - {"FAIL", "UNRESOLVED"}
    header = ["test", "PASS", "FAIL", "UNRES", "other", "NEW", "FIXED"]
    rows: list[list[object]] = []
    quiet = 0
    for exp, result in sorted(results.items()):
        new = len(comparison.new.get(exp, []))
        fixed = len(comparison.fixed.get(exp, []))
        other = sum(result.counts[status] for status in other_statuses)
        if not (
            result.counts["FAIL"]
            or result.counts["UNRESOLVED"]
            or other
            or new
            or fixed
        ):
            quiet += 1
            continue
        rows.append(
            [
                exp,
                result.counts["PASS"],
                result.counts["FAIL"],
                result.counts["UNRESOLVED"],
                other,
                new,
                fixed,
            ]
        )
    rows += [[exp, *["-"] * 6] for exp in incomplete]
    table = [header, *rows]
    widths = [max(len(str(row[i])) for row in table) for i in range(len(header))]
    for row in table:
        print(
            "  ".join(
                str(cell).ljust(widths[i]) if i == 0 else str(cell).rjust(widths[i])
                for i, cell in enumerate(row)
            )
        )
    total: collections.Counter[str] = collections.Counter()
    for result in results.values():
        total.update(result.counts)
    print(
        f"{quiet} more file(s) with only PASS/XFAIL/KFAIL; total: "
        + ", ".join(f"{total[status]} {status}" for status in STATUSES if total[status])
    )
    for title, entries in (("NEW", comparison.new), ("FIXED", comparison.fixed)):
        for exp, names in entries.items():
            for name in names:
                print(f"{title:5}  {exp}: {name}")
    if comparison.flaky_failed:
        print(
            "flaky cases that failed (tolerated): "
            + "; ".join(
                f"{exp}: {', '.join(names)}"
                for exp, names in comparison.flaky_failed.items()
            )
        )
    if missing := sum(len(names) for names in comparison.missing.values()):
        print(
            f"{missing} baseline entries neither passed nor failed (see summary.json)"
        )
    for exp in incomplete:
        print(f"INCOMPLETE  {exp}: no finished gdb.sum (job killed or timed out)")


def suite_from_build(build: Path) -> Path | None:
    """The ROCgdb checkout a testsuite build dir was configured from."""
    match = re.search(
        r"^set srcdir\s+(\S+)\s*$", (build / "site.exp").read_text(), re.MULTILINE
    )
    return Path(match.group(1)).parent.parent if match else None


def select_tests(args: argparse.Namespace, suite: Path | None) -> list[str]:
    requested = sorted(
        {t if t.endswith(".exp") else f"{t}.exp" for t in args.tests or ()}
    )
    if suite is None:
        if args.from_results is None:
            fail("cannot locate the ROCgdb checkout: pass --rocgdb-suite")
        return requested
    available = sorted(
        path.name for path in (suite / "gdb/testsuite/gdb.rocm").glob("*.exp")
    )
    if not available:
        fail(f"no gdb.rocm .exp files in {suite}")
    if args.expect_tests is not None and len(available) != args.expect_tests:
        fail(f"expected {args.expect_tests} gdb.rocm files, found {len(available)}")
    if unknown := sorted(set(requested) - set(available)):
        fail("no such gdb.rocm files: " + ", ".join(unknown))
    return requested or available


def at_least(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        if int(text) < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return int(text)

    return parse


def is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], allow_abbrev=False
    )
    parser.add_argument(
        "--testsuite-build",
        type=Path,
        help="configured gdb/testsuite build dir; copied, never modified (required to run)",
    )
    parser.add_argument(
        "--rocgdb-suite",
        type=Path,
        help="ROCgdb source checkout (default: the one the testsuite build points at)",
    )
    parser.add_argument(
        "--gdb",
        type=Path,
        help="ROCgdb binary to drive (default: the testsuite build's)",
    )
    parser.add_argument(
        "--rocjitsu",
        type=Path,
        default=DEFAULT_ROCJITSU,
        help="rocjitsu CLI (default: %(default)s)",
    )
    parser.add_argument("--profile", choices=sorted(PROFILE_ARCH), default="mi350x")
    parser.add_argument("--rocm-path", type=Path, default=Path("/opt/rocm"))
    parser.add_argument(
        "--jobs",
        type=at_least(1),
        default=8,
        help="parallel .exp files, one emulated GPU each",
    )
    parser.add_argument(
        "--threads-per-job",
        type=at_least(0),
        default=8,
        help="--cpu-thread-budget of each job's rocjitsu",
    )
    parser.add_argument(
        "--timeout",
        type=at_least(1),
        default=3600,
        help="seconds before the job of one .exp file is killed",
    )
    parser.add_argument(
        "--gdb-test-timeout",
        type=at_least(1),
        default=180,
        help="DejaGnu gdb_test_timeout: seconds per test case",
    )
    parser.add_argument(
        "--tests",
        nargs="+",
        metavar="NAME.exp",
        help="run only these gdb.rocm files (default: all of them)",
    )
    parser.add_argument(
        "--expect-tests",
        type=int,
        help="fail unless the suite holds exactly this many gdb.rocm files",
    )
    parser.add_argument(
        "--stop-after-failure",
        action="store_true",
        help="stop once a finished file has an entry that is not in the baseline",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="baseline to compare with (default: tests/rocgdb/baselines/<arch>.json, if present)",
    )
    parser.add_argument(
        "--write-baseline",
        type=Path,
        metavar="FILE",
        help="write the non-passing test cases of this run as a baseline. With --tests, "
        "or from runner output, this is a partial update: it replaces only the "
        "entries of the files that ran in an existing FILE. Runner output replaces "
        "the whole baseline only without --tests and when --testsuite-build or "
        "--rocgdb-suite names a checkout whose test files the run all selected",
    )
    parser.add_argument("--note", help="free text stored in the baseline's environment")
    parser.add_argument(
        "--from-results",
        type=Path,
        metavar="PATH",
        help="summarize an existing gdb.sum, or a directory of them, instead of running (the environment recorded is this host's)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="directory for logs and summary.json (default: ./rocgdb-official-logs/run-<time>)",
    )
    parser.add_argument("--reap", metavar="MARKER", help=argparse.SUPPRESS)
    return parser.parse_args()


def import_results(
    args: argparse.Namespace, tests: list[str]
) -> tuple[dict[str, ExpResult], list[str] | None]:
    """The results --from-results points at, a gdb.sum or a tree of them, and the
    files the imported run selected (None unless it is runner output)."""
    path = args.from_results.resolve()
    if not path.exists():
        fail(f"missing: {path}")
    sums = sorted(path.rglob("gdb.sum")) if path.is_dir() else [path]
    # A runner output directory records what it selected and how its jobs ended.
    output = next(
        (
            parent
            for parent in (path, *path.parents[:3])
            if (parent / SELECTION_FILE).is_file()
        ),
        None,
    )
    jobs_dir = output / "jobs" if output else None
    results = load_results(sums, jobs_dir)
    selection = None
    if output and path.is_dir():
        # A selected file without any gdb.sum is incomplete, not absent.
        selection = json.loads((output / SELECTION_FILE).read_text())
        for exp in selection:
            results.setdefault(exp, ExpResult())
    results = {exp: r for exp, r in results.items() if not tests or exp in tests}
    return results or fail(f"no gdb.rocm results in {path}"), selection


def main() -> int:
    args = parse_args()
    if args.reap:
        if leftovers := reap_run_leftovers(args.reap):
            print("killed leftover processes of job:", ", ".join(sorted(leftovers)))
        return 0
    arch = PROFILE_ARCH[args.profile]
    args.rocm_path = args.rocm_path.resolve()
    build = args.testsuite_build.resolve() if args.testsuite_build else None
    if args.gdb and not is_executable(args.gdb):
        fail(f"not an executable file: {args.gdb}")
    if args.gdb and any(char.isspace() for char in str(args.gdb.resolve())):
        fail(f"--gdb {args.gdb}: the GDB testsuite cannot run a path with whitespace")
    if args.from_results is None:
        if build is None or not all((build / name).is_file() for name in BUILD_FILES):
            fail(
                "--testsuite-build must be a configured gdb/testsuite build dir "
                f"with {', '.join(BUILD_FILES)}"
            )
        if not is_executable(args.rocjitsu):
            fail(f"not an executable file: {args.rocjitsu}")
        if not args.rocm_path.exists():
            fail(f"missing: {args.rocm_path}")
        if not (shutil.which("runtest") and shutil.which("make")):
            fail("runtest (DejaGnu) and make must be on PATH")
    suite = args.rocgdb_suite.resolve() if args.rocgdb_suite else None
    if build and (build / "site.exp").is_file():
        # `make` runs the checkout the build was configured from, whatever is named.
        configured = suite_from_build(build)
        if suite and (configured is None or suite != configured.resolve()):
            fail(f"--rocgdb-suite {suite} is not the checkout configured: {configured}")
        suite = suite or configured
    tests = select_tests(args, suite)
    if args.write_baseline and not args.tests:
        if args.from_results and args.from_results.is_file():
            fail("--write-baseline from a single gdb.sum needs --tests")

    baseline_path = args.baseline or BASELINE_DIR / f"{arch}.json"
    baseline: dict = {"environment": {}, "non_pass": {}}
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text())
    elif args.baseline:
        fail(f"missing baseline: {baseline_path}")
    else:
        print(f"no baseline {baseline_path}: every non-passing test case counts as NEW")
    imported, selection = (
        import_results(args, tests if args.tests else [])
        if args.from_results
        else ({}, None)
    )

    output = (
        args.output
        or Path("rocgdb-official-logs") / f"run-{dt.datetime.now():%Y%m%dT%H%M%S}"
    ).resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = describe_environment(args, suite, build)
    started = time.monotonic()

    stopped = False
    if args.from_results is None:
        results, stopped = run_suite(args, build, tests, baseline, output)
    else:
        results = imported
    # Runner output expects what its run selected, unless --tests narrows it.
    expected = selection if selection and not args.tests else tests or sorted(results)
    incomplete = (
        []
        if stopped
        else [e for e in expected if e not in results or not results[e].complete]
    )
    finished = {exp: result for exp, result in results.items() if result.complete}

    comparison = compare(finished, baseline)
    for drift in environment_drift(environment, baseline["environment"]):
        print(f"note: environment differs from the baseline: {drift}")
    print_report(finished, comparison, incomplete)

    summary = {
        "environment": environment,
        "baseline": str(baseline_path) if baseline_path.is_file() else None,
        "elapsed_seconds": round(time.monotonic() - started),
        "stopped_early": stopped,
        "incomplete": incomplete,
        "tests": {
            exp: {
                "counts": dict(result.counts),
                "non_pass": result.non_pass_by_status(),
            }
            for exp, result in sorted(results.items())
        },
        "new": comparison.new,
        "fixed": comparison.fixed,
        "missing": comparison.missing,
        "flaky_failed": comparison.flaky_failed,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"output: {output}")

    if args.write_baseline:
        if incomplete or stopped:
            print("not writing a baseline from an incomplete run", file=sys.stderr)
            return 1
        existing = (
            json.loads(args.write_baseline.read_text())
            if args.write_baseline.is_file()
            else {}
        )
        flaky = existing.get("flaky", {})
        non_pass: dict[str, dict[str, list[str]]] = {}
        for exp, result in finished.items():
            # A flaky case is tolerated whatever it did, so it is not recorded.
            stable = {
                status: kept
                for status, names in result.non_pass_by_status().items()
                if (kept := [n for n in names if n not in flaky.get(exp, ())])
            }
            if stable:
                non_pass[exp] = stable
        recorded = environment
        # Runner output is partial unless it selected the whole known checkout.
        partial = args.tests or (
            selection and not (tests and set(tests) <= set(selection))
        )
        if partial and existing:
            # A partial run only replaces the files it ran.
            recorded = existing["environment"]
            non_pass |= {
                exp: entries
                for exp, entries in existing["non_pass"].items()
                if exp not in finished
            }
        content = {"environment": recorded}
        if flaky:
            content["flaky"] = flaky
        content["non_pass"] = dict(sorted(non_pass.items()))
        args.write_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.write_baseline.write_text(json.dumps(content, indent=1) + "\n")
        print(f"baseline written: {args.write_baseline}")
        return 0
    return 1 if incomplete or comparison.new else 0


if __name__ == "__main__":
    raise SystemExit(main())
