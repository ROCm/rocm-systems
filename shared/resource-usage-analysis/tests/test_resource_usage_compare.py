###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""resource_usage_compare.sh end to end, on a fake project.

The fake project lives in a throwaway monorepo-like git repository
(<repo>/projects/fake, next to an unrelated directory), so each commit gets a
sparse worktree, which the tests check. Its build config compiles nothing: it
records what the driver hands a build (its arguments, CCC_OVERRIDE_OPTIONS,
MAKEFLAGS, what the worktree holds and what rua_pre_build exported) and then
prints the remark lines committed in the project's remarks.txt, with the
worktree path in front, the way a real build's log looks. So these tests
need bash and git, not ROCm or a GPU.

The profile defines every hook the driver offers: rua_pre_build, a collector
that also writes variant CSVs (one of them only for commits that have
k_new), a call-tree hook (on a committed copy of a real assembly file) and a
report hook that also writes a file of its own for comparisons.

Tests that need two runs to overlap in a given way don't rely on timing:
the build and the report hook can wait for a "gate" file the test creates
once the other run is where it should be, and tell the test they started.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from conftest import FIXTURES, TOOLS, non_utf8_env, read_csv, utf8_env

pytestmark = pytest.mark.skipif(
    not (shutil.which("bash") and shutil.which("git")), reason="needs bash and git"
)

# Waits for $<prefix>_GATE to exist, after touching $<prefix>_STARTED; for 2
# minutes at most (Background.wait's timeout), so a run whose test is gone
# ends anyway.
GATE = r"""
_test_gate() {
  local started="$1" gate="$2" end=$((SECONDS + 120))
  [[ -n "$started" ]] && touch "$started"
  [[ -n "$gate" ]] || return 0
  until [[ -e "$gate" ]]; do
    if (( SECONDS >= end )); then
      echo "test gate $gate never opened" >&2
      return 1
    fi
    sleep 0.05
  done
}
"""

PROFILE = r"""
RUA_PROJECT_NAME=fake
RUA_DEFAULT_GPU_TARGET=gfx950
RUA_COLLECT_VERSION=test-1
# Two, so the test sees each of them get the target.
RUA_GPU_TARGET_CMAKE_VARS="GPU_TARGETS AMDGPU_TARGETS"
[[ -z "${RUA_TEST_SPARSE_PATHS:-}" ]] || RUA_SPARSE_PATHS=("$RUA_TEST_SPARSE_PATHS")
[[ -z "${RUA_TEST_CALL_TREE_ARG:-}" ]] || RUA_CALL_TREE_CMAKE_ARGS=("$RUA_TEST_CALL_TREE_ARG")

# Leaves the build config a variable to find, and a file in the build dir.
rua_pre_build() {
  export RUA_TEST_PRE_BUILD="$PWD"
  echo "$RUA_KEY" >pre_build.txt
}

rua_collect() {
  rua_default_collect
  if [[ -n "${RUA_TEST_COLLECT_FAIL:-}" ]]; then
    echo "the collector failed after writing the CSV" >&2
    return 1
  fi
  python3 "$RUA_HOME/resource_usage_to_csv.py" --log "$RUA_SUMMARY_LOG" \
    --arch "$RUA_GPU_TARGET" --build-config "$RUA_BUILD_CONFIG@extra" \
    --commit "$RUA_KEY" --strip-prefix "$RUA_SOURCE_DIR/" \
    --out "$RUA_CACHE_DIR/res-$RUA_KEY@extra.csv" --top 0
  if grep -q k_new "$RUA_SOURCE_DIR/remarks.txt"; then
    python3 "$RUA_HOME/resource_usage_to_csv.py" --log "$RUA_SUMMARY_LOG" \
      --arch "$RUA_GPU_TARGET" --build-config "$RUA_BUILD_CONFIG@newside" \
      --commit "$RUA_KEY" --out "$RUA_CACHE_DIR/res-$RUA_KEY@newside.csv" --top 0
  fi
}

rua_call_tree() {
  mkdir -p asm
  cp "$RUA_SOURCE_DIR/ct.s" asm/ct.s
  python3 "$RUA_HOME/resource_call_tree.py" tree asm/ct.s >call_tree.txt
  python3 "$RUA_HOME/resource_call_tree.py" json asm/ct.s -o call_tree.json
}

# Like RCCL's aggregate_diff.txt, profile_diff.txt is only written for a
# comparison.
rua_report() {
  _test_gate "${RUA_TEST_REPORT_STARTED:-}" "${RUA_TEST_REPORT_GATE:-}"
  echo "report hook ran in $1, reading $RUA_CACHE_DIR_1"
  [[ -z "${RUA_KEY_2:-}" ]] || echo "$RUA_KEY_1 vs $RUA_KEY_2" >profile_diff.txt
}
""" + GATE

# Records what it was given as "<what>: <value>" lines, then prints the
# committed remarks as a build would (VGPRs raised by $RUA_TEST_VGPR_OFFSET),
# after a make-style progress line and $RUA_TEST_BUILD_NOISE (printf %b);
# counts its runs. With $RUA_TEST_CXX it
# leaves a CMakeCache.txt naming that compiler, as a CMake build would.
BUILD_CONFIG = (
    r"""#!/bin/bash
set -euo pipefail
"""
    + GATE
    + r"""
echo "fake build: $*"
printf 'arg: %s\n' "$@"
echo "CCC_OVERRIDE_OPTIONS: ${CCC_OVERRIDE_OPTIONS:-}"
echo "MAKEFLAGS: ${MAKEFLAGS:-}"
echo "build dir: $PWD"
echo "rua_pre_build ran in: ${RUA_TEST_PRE_BUILD:-}"
echo "worktree: $(ls -A "$RUA_WORKTREE" | paste -sd ' ')"
[[ -n "${RUA_TEST_BUILD_COUNT:-}" ]] && echo x >>"$RUA_TEST_BUILD_COUNT"
_test_gate "${RUA_TEST_BUILD_STARTED:-}" "${RUA_TEST_BUILD_GATE:-}"
[[ -n "${RUA_TEST_BUILD_FAIL:-}" ]] && exit 3
if [[ -n "${RUA_TEST_CXX:-}" ]]; then
  echo "CMAKE_CXX_COMPILER:FILEPATH=$RUA_TEST_CXX" >CMakeCache.txt
fi
echo "[ 50%] Building HIP object $RUA_BUILD_DIR/k.o"
[[ -z "${RUA_TEST_BUILD_NOISE:-}" ]] || printf '%b\n' "$RUA_TEST_BUILD_NOISE"
awk -v src="$RUA_SOURCE_DIR/" -v off="${RUA_TEST_VGPR_OFFSET:-0}" '
  / VGPRs: [0-9]+$/ { sub(/[0-9]+$/, $NF + off) }
  { print src $0 }' "$RUA_SOURCE_DIR/remarks.txt"
echo "[100%] Built target fake"
"""
)

# What the driver's cache generation, or what it passes a build, depends on
# in the environment the tests run in; each test starts without them.
HOST_ENV = (
    "CC",
    "CXX",
    "HIPCXX",
    "HIP_PATH",
    "HIP_CLANG_PATH",
    "CFLAGS",
    "CXXFLAGS",
    "CPPFLAGS",
    "HIPFLAGS",
    "LDFLAGS",
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "HIPCC_COMPILE_FLAGS_APPEND",
    "HIPCC_LINK_FLAGS_APPEND",
    "CMAKE_BUILD_TYPE",
    "MAKEFLAGS",
)

# The fake project's two commits: HEAD~1 ("base") and HEAD ("change").
BASE_KERNELS = {
    "k_same": (10, "False"),
    "k_grow": (32, "False"),
    "k_gone": (8, "False"),
    "k_stack": (16, "False"),
}
CHANGE_KERNELS = {
    "k_same": (10, "False"),
    "k_grow": (48, "False"),
    "k_new": (4, "False"),
    "k_stack": (16, "True"),
}


def remarks(kernels: dict[str, tuple[int, str]], src: str = "src/k.hip") -> str:
    """name (as clang prints it) -> (VGPRs, Dynamic Stack) as bare remark
    lines of src (the build config puts the worktree path in front)."""
    out = []
    for i, (name, (vgprs, dyn)) in enumerate(kernels.items()):
        loc = f"{src}:{10 + i}:0:"
        out += [
            f"{loc} Function Name: {name}",
            f"{loc}     TotalSGPRs: 20",
            f"{loc}     VGPRs: {vgprs}",
            f"{loc}     AGPRs: 0",
            f"{loc}     ScratchSize [bytes/lane]: 0",
            f"{loc}     Dynamic Stack: {dyn}",
            f"{loc}     Occupancy [waves/SIMD]: 8",
            f"{loc}     SGPRs Spill: 0",
            f"{loc}     VGPRs Spill: 0",
            f"{loc}     LDS Size [bytes/block]: 0",
        ]
    return "\n".join(out) + "\n"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def git_version() -> tuple[int, int]:
    if not shutil.which("git"):
        return (0, 0)
    out = subprocess.run(
        ["git", "--version"], capture_output=True, text=True, check=True
    ).stdout
    m = re.search(r"(\d+)\.(\d+)", out)
    assert m, out
    return (int(m.group(1)), int(m.group(2)))


def executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


class FakeProject:
    """The fake project with two commits: HEAD~1 and HEAD."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.repo = root / "repo"
        self.project = self.repo / "projects" / "fake"
        self.work = root / "work"
        self.tmp = root / "tmp"
        self.builds = root / "build-count"
        self.started: list[Background] = []
        self.tmp.mkdir()
        self.project.mkdir(parents=True)
        (self.repo / "unrelated").mkdir()
        (self.repo / "unrelated" / "big.txt").write_text("not part of the project\n")
        tools = self.project / "tools" / "resource-usage-analysis"
        tools.mkdir(parents=True)
        (tools / "profile.sh").write_text(PROFILE)
        self.build_config = executable(
            tools / "build_configs" / "default", BUILD_CONFIG
        )
        subprocess.run(["git", "init", "-q", "-b", "main", str(self.repo)], check=True)
        for k, v in (("user.name", "t"), ("user.email", "t@example.com")):
            git(self.repo, "config", k, v)
        self.commit(BASE_KERNELS, ct_vgpr=27, msg="base")
        self.commit(CHANGE_KERNELS, ct_vgpr=40, msg="change")

    def commit(
        self, kernels: dict[str, tuple[int, str]], ct_vgpr: int, msg: str
    ) -> None:
        (self.project / "remarks.txt").write_text(
            remarks(kernels), encoding="utf-8", errors="surrogateescape"
        )
        asm = (FIXTURES / "sample-gfx950.s").read_text()
        # heavy() itself uses ct_vgpr VGPRs.
        asm = asm.replace(
            ".L_Z5heavyPKfi.num_vgpr, 27", f".L_Z5heavyPKfi.num_vgpr, {ct_vgpr}"
        )
        (self.project / "ct.s").write_text(asm)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", msg)

    def env(self, **extra: str) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in HOST_ENV}
        env.update(TMPDIR=str(self.tmp), RUA_TEST_BUILD_COUNT=str(self.builds))
        env.update(extra)
        return env

    def command(self, *args: str, project: Path | None = None) -> list[str]:
        return [
            "bash",
            str(TOOLS / "resource_usage_compare.sh"),
            *("--project", str(project or self.project)),
            *("--work-dir", str(self.work)),
            *args,
        ]

    def run(
        self, *args: str, project: Path | None = None, **env: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.command(*args, project=project),
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            env=self.env(**env),
            check=False,
        )

    def start(self, name: str, *args: str, **env: str) -> Background:
        """A run in the background, its output going to files under tmp. The
        fake fixture stops it when the test ends."""
        run = Background(self, name, args, env)
        self.started.append(run)
        return run

    def build_count(self) -> int:
        if not self.builds.exists():
            return 0
        return len(self.builds.read_text().split())

    def sha(self, ref: str) -> str:
        return git(self.repo, "rev-parse", "--short=12", ref)

    def reports(self) -> Path:
        return self.work / "resource-usage-analysis" / "fake" / "reports"

    def cache(self) -> Path:
        return self.work / "resource-usage-analysis" / "fake" / "cache"

    def build_log(self, key: str) -> str:
        """The build log of the one cached measurement of <key>."""
        (log,) = self.cache().glob(f"*/*-{key}/build.log")
        return log.read_text(encoding="utf-8", errors="surrogateescape")

    def build_trees(self) -> list[Path]:
        build_cache = self.work / "resource-usage-analysis" / "fake" / "build-cache"
        return list(build_cache.glob("*/*"))

    def worktrees(self) -> list[str]:
        return [
            line.removeprefix("worktree ")
            for line in git(self.repo, "worktree", "list", "--porcelain").splitlines()
            if line.startswith("worktree ")
        ]


class Background:
    """A run in a process group of its own, which stop() ends with everything
    the run started."""

    def __init__(
        self, fake: FakeProject, name: str, args: tuple[str, ...], env: dict[str, str]
    ) -> None:
        self.out = fake.tmp / f"{name}.out"
        self.err = fake.tmp / f"{name}.err"
        with open(self.out, "w") as out, open(self.err, "w") as err:
            self.proc = subprocess.Popen(
                fake.command(*args),
                stdout=out,
                stderr=err,
                env=fake.env(**env),
                start_new_session=True,
            )

    def wait(self) -> subprocess.CompletedProcess[str]:
        rc = self.proc.wait(timeout=120)
        return subprocess.CompletedProcess(
            self.proc.args,
            rc,
            self.out.read_text(encoding="utf-8", errors="surrogateescape"),
            self.err.read_text(encoding="utf-8", errors="surrogateescape"),
        )

    def stop(self) -> None:
        kill_group(self.proc)


def wait_until(condition: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.05)


def kill_group(proc: subprocess.Popen[bytes]) -> None:
    """Kill the process group proc leads, with what proc started that is
    still in it, and reap proc. Only while proc is not reaped yet (it may
    have exited): until then it holds the group's ID, which once free could
    be another process's."""
    if proc.returncode is None:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def test_kill_group_leaves_a_reaped_process_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Its group ID may be another process's by now.
    proc = subprocess.Popen(["true"], start_new_session=True)
    proc.wait()
    killed: list[int] = []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: killed.append(pgid))
    kill_group(proc)
    assert killed == []


def exited(proc: subprocess.Popen[bytes]) -> bool:
    """Whether proc has exited, without reaping it (see kill_group)."""
    return (
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    )


@pytest.fixture
def fake(tmp_path: Path) -> Iterator[FakeProject]:
    project = FakeProject(tmp_path)
    yield project
    # A test that failed before opening a gate leaves runs waiting at it.
    for run in project.started:
        run.stop()


def check(p: subprocess.CompletedProcess[str]) -> None:
    assert p.returncode == 0, f"stdout:\n{p.stdout}\nstderr:\n{p.stderr}"


def built(p: subprocess.CompletedProcess[str]) -> list[str]:
    """The keys a run built (rather than took from the cache)."""
    return re.findall(r"^  \[(\S+)\] building ", p.stderr, re.M)


def report_dir(p: subprocess.CompletedProcess[str]) -> Path:
    """Where a run says it wrote its report."""
    (out,) = re.findall(r"-> (/.*)/$", p.stdout, re.M)
    return Path(out)


def recorded(log: str, what: str) -> list[str]:
    """The values the fake build config recorded as "<what>: <value>"."""
    prefix = f"{what}: "
    return [line[len(prefix) :] for line in log.splitlines() if line.startswith(prefix)]


def vgprs(csv: Path, kernel: str) -> str:
    return {r["mangled_name"]: r["VGPRs"] for r in read_csv(csv)}[kernel]


def assert_cleaned_up(fake: FakeProject) -> None:
    """No worktree, snapshot or checkout change left behind by a run."""
    assert git(fake.repo, "status", "--porcelain") == ""
    assert fake.worktrees() == [str(fake.repo)]
    assert list(fake.tmp.glob("rua-*")) == []
    assert list(fake.cache().glob(".run-*")) == []


def test_compare_two_commits(fake: FakeProject) -> None:
    p = fake.run(
        "--commit1",
        fake.sha("HEAD~1"),
        "--commit2",
        fake.sha("HEAD"),
        "--call-tree",
        "--top",
        "5",
        # Python's syntax (an extended regular expression has no (?=...)),
        # and a leading '-' that is no option of the diff.
        "--match",
        "-?K_GR(?=OW)",
    )
    check(p)
    k1, k2 = fake.sha("HEAD~1"), fake.sha("HEAD")
    out = fake.reports() / f"gfx950-default-{k1}-vs-{k2}"
    assert out.is_dir(), p.stdout
    assert report_dir(p) == out
    assert (out / ".rua-report").exists()
    assert (
        "1 kernels matching --match '-?K_GR(?=OW)', pinned regardless of delta:\n"
        "\n  +   16 VGPRs  gfx950/default  k_grow"
    ) in p.stdout

    # Per-commit CSVs, with the worktree path stripped from source_file and
    # the build directory from the build step that printed the remarks.
    rows = read_csv(out / f"res-{k2}.csv")
    assert {r["mangled_name"] for r in rows} == {"k_same", "k_grow", "k_new", "k_stack"}
    assert {r["source_file"] for r in rows} == {"src/k.hip"}
    assert {r["origin"] for r in rows} == {"Building HIP object k.o"}
    assert {r["commit"] for r in rows} == {k2}

    # Measurements are cached per toolchain and tool version, each marked
    # complete once all of it is there.
    (entry,) = fake.cache().glob(f"*/gfx950-default-{k2}")
    assert (entry / f"res-{k2}.csv").exists()
    assert (entry / "complete").exists()
    assert (entry.parent / "meta").read_text().startswith("rua-")

    # One diff per metric.
    for col in (
        "VGPRs",
        "TotalSGPRs",
        "AGPRs",
        "ScratchBytesPerLane",
        "OccupancyWavesPerSIMD",
        "SGPRsSpill",
        "VGPRsSpill",
        "LDSBytesPerBlock",
    ):
        assert (out / f"res_diff_{col}.csv").exists(), col
    diff = {r["mangled_name"]: r for r in read_csv(out / "res_diff_VGPRs.csv")}
    assert diff["k_grow"]["VGPRs_delta"] == "16"
    assert diff["k_gone"]["status"] == "removed"
    assert diff["k_new"]["status"] == "added"
    assert diff["k_stack"]["DynamicStack_changed"] == "True"
    summary = (
        f"{k1} -> {k2}: 3 kernels on both sides, 1 added, 1 removed\n"
        "  VGPRs:                      1 kernels changed\n"
    )
    assert summary in p.stdout
    assert "  Dynamic-stack usage:        1 kernels flipped\n" in p.stdout
    # The text report on all of the columns is kept too, once.
    assert (out / "diff_summary.txt").read_text().count(summary) == 1

    # The variant CSV the collector wrote gets its own diff and dashboard...
    var = out / "variant-extra"
    assert (var / "res_diff_VGPRs.csv").exists()
    assert (var / "resource_dashboard.html").exists()
    assert summary in (var / "diff_summary.txt").read_text()
    # ...and one only the newer commit has, that commit's snapshot.
    var = out / "variant-newside"
    assert [f.name for f in var.glob("res-*.csv")] == [f"res-{k2}@newside.csv"]
    assert (var / "resource_dashboard.html").exists()
    assert not list(var.glob("res_diff_*"))
    assert f"only {k2} has variant 'newside'" in p.stderr

    # Call trees: diffed per assembly file, embedded in the dashboard.
    ct_diff = (out / "call_tree_diff.txt").read_text()
    assert "== ct" in ct_diff
    assert "k_heavy" in ct_diff and "30>40" in ct_diff
    assert (out / f"call_tree-{k1}.json").exists()
    page = (out / "resource_dashboard.html").read_text()
    assert "Call tree" in page and "k_heavy" in page
    assert (
        '  Call tree:  "Call tree" section of the dashboard;\n'
        "              call_tree_diff.txt\n"
        f"              call_tree-{k1}.txt call_tree-{k1}.json\n"
        f"              call_tree-{k2}.txt call_tree-{k2}.json\n"
    ) in p.stdout

    assert "report hook ran in" in (out / "project_report.txt").read_text()
    assert (out / "profile_diff.txt").read_text() == f"{k1} vs {k2}\n"

    assert_cleaned_up(fake)
    assert fake.build_count() == 2


def test_what_the_build_config_gets(fake: FakeProject) -> None:
    p = fake.run(
        *("--commit1", "HEAD", "--gpu-target", "gfx942"),
        *("--cmake-arg", "-DA=1 -DB=2", "--cmake-arg", "-DC=3"),
        *("--commit1-extra-args", " -DD=4  *\t-DE=5 "),
        MAKEFLAGS="-k",
    )
    check(p)
    (key,) = built(p)
    log = fake.build_log(key)
    # The GPU target in each of the profile's RUA_GPU_TARGET_CMAKE_VARS, each
    # --cmake-arg as one argument, then the extra args split at whitespace
    # and taken as they are: the "*" is not expanded, although the build dir
    # (the build's working directory) has a file by then.
    assert recorded(log, "arg") == [
        "-DGPU_TARGETS=gfx942",
        "-DAMDGPU_TARGETS=gfx942",
        "-DA=1 -DB=2",
        "-DC=3",
        "-DD=4",
        "*",
        "-DE=5",
    ]
    # Every clang invocation of the build prints its kernels' resource usage
    # (and nothing that would get in the way of reading it)...
    (ccc,) = recorded(log, "CCC_OVERRIDE_OPTIONS")
    assert ccc.split()[0] == "#"
    assert {
        "+-Rpass-analysis=kernel-resource-usage",
        "+-fno-caret-diagnostics",
        "+-Wno-unused-command-line-argument",
        "+-fdebug-compilation-dir=/",
    } <= set(ccc.split())
    # ...make prints each target's output in one piece, on top of what the
    # user's MAKEFLAGS ask for...
    assert recorded(log, "MAKEFLAGS") == ["-k -Otarget"]
    # ...and rua_pre_build ran before the build config, in the build dir.
    (build_dir,) = recorded(log, "build dir")
    assert recorded(log, "rua_pre_build ran in") == [build_dir]
    assert build_dir.endswith(f"/gfx942-default-{key}")


@pytest.mark.skipif(git_version() < (2, 35), reason="sparse worktrees need git 2.35")
def test_worktrees_check_out_only_the_project(fake: FakeProject) -> None:
    k = fake.sha("HEAD")
    check(fake.run("--commit1", k))
    assert recorded(fake.build_log(k), "worktree") == [".git projects"]
    # Plus the profile's RUA_SPARSE_PATHS.
    check(
        fake.run("--commit1", k, "--force-rebuild", RUA_TEST_SPARSE_PATHS="unrelated")
    )
    assert recorded(fake.build_log(k), "worktree") == [".git projects unrelated"]
    assert_cleaned_up(fake)


def test_cached_commits_are_not_rebuilt(fake: FakeProject) -> None:
    check(fake.run("--commit1", fake.sha("HEAD~1"), "--commit2", fake.sha("HEAD")))
    assert fake.build_count() == 2
    p = fake.run("--commit1", fake.sha("HEAD~1"), "--commit2", fake.sha("HEAD"))
    check(p)
    assert fake.build_count() == 2
    assert p.stderr.count("cached ->") == 2
    # A new extra argument is a new build; the other side stays cached.
    p = fake.run(
        "--commit1",
        fake.sha("HEAD~1"),
        "--commit2",
        fake.sha("HEAD"),
        "--commit2-extra-args",
        "-DFOO=ON",
    )
    check(p)
    assert fake.build_count() == 3
    assert "fake build:" in p.stderr and "-DFOO=ON" in p.stderr
    # --force-rebuild re-measures both.
    check(
        fake.run(
            "--commit1",
            fake.sha("HEAD~1"),
            "--commit2",
            fake.sha("HEAD"),
            "--force-rebuild",
        )
    )
    assert fake.build_count() == 5
    # The same build on both sides is measured once.
    p = fake.run("--commit1", "HEAD", "--commit2", "HEAD", "--force-rebuild")
    check(p)
    assert fake.build_count() == 6
    assert "both sides are the same build" in p.stderr


def test_a_measurement_that_failed_after_its_csv_is_not_reused(
    fake: FakeProject,
) -> None:
    k = fake.sha("HEAD")
    p = fake.run("--commit1", k, RUA_TEST_COLLECT_FAIL="1")
    assert p.returncode != 0
    assert "the collector failed after writing the CSV" in p.stderr
    (entry,) = fake.cache().glob(f"*/gfx950-default-{k}")
    assert (entry / f"res-{k}.csv").exists()
    assert not (entry / "complete").exists()
    assert_cleaned_up(fake)
    # Measured again, now with everything the collector writes.
    p = fake.run("--commit1", k)
    check(p)
    assert built(p) == [k]
    assert fake.build_count() == 2
    assert (entry / "complete").exists()
    assert (report_dir(p) / "variant-extra" / f"res-{k}@extra.csv").exists()


def test_cache_keys_keep_argument_boundaries(fake: FakeProject) -> None:
    # One cmake argument for both commits...
    p = fake.run("--commit1", "HEAD", "--cmake-arg", "-DA=1 -DB=2")
    check(p)
    (one,) = built(p)
    # ...is another build than two arguments for commit1.
    p = fake.run("--commit1", "HEAD", "--commit1-extra-args", "-DA=1 -DB=2")
    check(p)
    (two,) = built(p)
    assert one != two
    assert recorded(fake.build_log(one), "arg")[2:] == ["-DA=1 -DB=2"]
    assert recorded(fake.build_log(two), "arg")[2:] == ["-DA=1", "-DB=2"]
    # Each is cached as itself.
    p = fake.run("--commit1", "HEAD", "--commit1-extra-args", "-DA=1 -DB=2")
    check(p)
    assert built(p) == [] and f"[{two}] cached ->" in p.stderr
    assert fake.build_count() == 2


def test_config_path(fake: FakeProject) -> None:
    k = fake.sha("HEAD")
    # Two scripts whose paths differ only in characters a directory name
    # can't keep: cfg/x builds the project, cfg_x adds 100 to every VGPR count.
    cfgs = fake.tmp / "cfgs"
    executable(cfgs / "cfg" / "x", f'#!/bin/bash\nexec "{fake.build_config}" "$@"\n')
    executable(
        cfgs / "cfg_x",
        f'#!/bin/bash\nRUA_TEST_VGPR_OFFSET=100 exec "{fake.build_config}" "$@"\n',
    )
    for path, k_grow in ((cfgs / "cfg" / "x", "48"), (cfgs / "cfg_x", "148")):
        p = fake.run("--commit1", k, "--config-path", str(path))
        check(p)
        assert built(p) == [k]
        out = report_dir(p)
        assert out.name.startswith("gfx950-path-") and out.name.endswith(f"-{k}")
        assert vgprs(out / f"res-{k}.csv", "k_grow") == k_grow

    # A relative path is the commit's own script when it has one, else this
    # checkout's: a commit adds cfgs/mine (a plain build), whose copy in this
    # checkout is then changed to add 200.
    mine = fake.project / "cfgs" / "mine"
    executable(mine, f'#!/bin/bash\nexec "{fake.build_config}" "$@"\n')
    git(fake.repo, "add", "-A")
    git(fake.repo, "commit", "-q", "-m", "add cfgs/mine")
    executable(
        mine,
        f'#!/bin/bash\nRUA_TEST_VGPR_OFFSET=200 exec "{fake.build_config}" "$@"\n',
    )
    digest = hashlib.sha256(b"cfgs/mine").hexdigest()[:7]
    for ref, k_grow in (("HEAD", "48"), ("HEAD~2", "232")):
        k = fake.sha(ref)
        p = fake.run("--commit1", k, "--config-path", "cfgs/mine")
        check(p)
        out = report_dir(p)
        assert out.name == f"gfx950-path-cfgs_mine-{digest}-{k}"
        assert vgprs(out / f"res-{k}.csv", "k_grow") == k_grow


def test_a_long_config_path_makes_short_names(fake: FakeProject) -> None:
    # Longer than a file name can be, as the cache entry, its lock and the
    # report directory would be if named after all of it.
    cfg = executable(
        fake.tmp / ("d" * 200) / ("e" * 200) / "cfg",
        f'#!/bin/bash\nexec "{fake.build_config}" "$@"\n',
    )
    base, head = fake.sha("HEAD~1"), fake.sha("HEAD")
    p = fake.run("--commit1", base, "--commit2", head, "--config-path", str(cfg))
    check(p)
    # The end of the path, which names the script, and a hash of all of it.
    digest = hashlib.sha256(str(cfg).encode()).hexdigest()[:7]
    label = f"path-{'e' * 36}_cfg-{digest}"
    assert report_dir(p).name == f"gfx950-{label}-{base}-vs-{head}"
    assert {e.name for e in fake.cache().glob("*/gfx950-*")} == {
        f"gfx950-{label}-{k}" for k in (base, head)
    }


@pytest.mark.parametrize(
    "why",
    [
        "name too long",
        "path too long",
        "file in the way",
        "read-only",
        "not searchable",
    ],
)
def test_a_report_dir_that_cannot_be_made_fails_before_any_build(
    fake: FakeProject, why: str
) -> None:
    above = fake.tmp / "above"
    out = above / "reports" / "r"
    if why == "name too long":
        above.mkdir()
        # reports/ could be made, so a run that made it would leave it.
        out = above / "reports" / ("r" * 300)
        error = f"cannot make report directory {out}: the name {'r' * 300} is longer than the"
    elif why == "path too long":
        above.mkdir()
        # Each name fits, and so does the whole path, but not with
        # variant-<v>/<file> below it: 2 more names of up to NAME_MAX bytes.
        path_max = os.pathconf(above, "PC_PATH_MAX")
        room = 2 * (1 + os.pathconf(above, "PC_NAME_MAX"))
        out = above.joinpath(
            *["d" * 200] * ((path_max - room - len(str(above))) // 201 + 1)
        )
        assert path_max - room <= len(str(out)) < path_max
        error = (
            f"cannot use report directory {out}: its path leaves no room for the files"
        )
    elif why == "file in the way":
        above.write_text("")
        error = f"cannot make report directory {out}: {above} is not a directory"
    else:
        if os.geteuid() == 0:
            pytest.skip("root can write to and enter any directory")
        if why == "read-only":
            above.mkdir(mode=0o555)
            error = (
                f"cannot make report directory {out}: no permission to write to {above}"
            )
        else:
            above.mkdir(mode=0o600)
            error = (
                f"cannot reach report directory {out}: no permission to enter {above}"
            )
    p = fake.run("--commit1", "HEAD", "--output-dir", str(out))
    assert p.returncode != 0
    assert error in p.stderr
    assert fake.build_count() == 0
    # Checked, not made.
    assert not above.is_dir() or list(above.iterdir()) == []


def test_another_toolchain_is_cached_beside_the_first(fake: FakeProject) -> None:
    check(fake.run("--commit1", "HEAD"))
    # CC is one of the variables that pick the compiler a build uses.
    p = fake.run("--commit1", "HEAD", CC="cc")
    check(p)
    assert "cached ->" not in p.stderr
    p = fake.run("--commit1", "HEAD")
    check(p)
    assert "cached ->" in p.stderr
    assert fake.build_count() == 2
    assert len(list(fake.cache().glob("*/meta"))) == 2


def test_compile_flags_in_the_environment_are_cached_apart(fake: FakeProject) -> None:
    check(fake.run("--commit1", "HEAD"))
    p = fake.run("--commit1", "HEAD", CXXFLAGS="-O0")
    check(p)
    assert "cached ->" not in p.stderr
    # The generation's meta file says what it stands for.
    metas = [m.read_text().splitlines() for m in fake.cache().glob("*/meta")]
    assert sorted("CXXFLAGS=-O0" in m for m in metas) == [False, True]
    p = fake.run("--commit1", "HEAD", CXXFLAGS="-O0")
    check(p)
    assert "cached ->" in p.stderr
    assert fake.build_count() == 2


def test_a_comparison_warns_when_the_sides_used_other_compilers(
    fake: FakeProject,
) -> None:
    cxx1 = executable(fake.tmp / "bin" / "clang-1", "#!/bin/sh\necho 'clang 1'\n")
    cxx2 = executable(fake.tmp / "bin" / "clang-2", "#!/bin/sh\necho 'clang 2'\n")
    base, head = fake.sha("HEAD~1"), fake.sha("HEAD")
    check(fake.run("--commit1", base, RUA_TEST_CXX=str(cxx1)))
    # The cached base was built with the other compiler.
    p = fake.run("--commit1", base, "--commit2", head, RUA_TEST_CXX=str(cxx2))
    check(p)
    assert built(p) == [head]
    assert "the two sides were built with different compilers" in p.stderr
    assert f"< CMAKE_CXX_COMPILER {os.path.realpath(cxx1)} clang 1" in p.stderr
    assert f"> CMAKE_CXX_COMPILER {os.path.realpath(cxx2)} clang 2" in p.stderr
    p = fake.run(
        *("--commit1", base, "--commit2", head, "--force-rebuild"),
        RUA_TEST_CXX=str(cxx2),
    )
    check(p)
    assert "different compilers" not in p.stderr


def test_call_tree_on_a_cached_commit_needs_a_rebuild(fake: FakeProject) -> None:
    check(fake.run("--commit1", "HEAD"))
    p = fake.run("--commit1", "HEAD", "--call-tree")
    check(p)
    assert "no cached call tree; pass --force-rebuild" in p.stderr
    check(fake.run("--commit1", "HEAD", "--call-tree", "--force-rebuild"))
    p = fake.run("--commit1", "HEAD", "--call-tree")
    check(p)
    assert "no cached call tree" not in p.stderr
    # Another selection makes the cached tree stale.
    p = fake.run("--commit1", "HEAD", "--call-tree-match", "heavy")
    check(p)
    assert "the cached call tree is for another target, selection" in p.stderr


def test_a_call_tree_only_one_side_has_is_in_the_report(fake: FakeProject) -> None:
    base, head = fake.sha("HEAD~1"), fake.sha("HEAD")
    check(fake.run("--commit1", base))
    p = fake.run("--commit1", base, "--commit2", head, "--call-tree")
    check(p)
    assert f"no call tree for {base}" in p.stderr
    out = report_dir(p)
    assert sorted(f.name for f in out.glob("call_tree*")) == [
        f"call_tree-{head}.json",
        f"call_tree-{head}.txt",
    ]
    assert (
        '  Call tree:  "Call tree" section of the dashboard;\n'
        f"              call_tree-{head}.txt call_tree-{head}.json\n"
    ) in p.stdout


def test_snapshot(fake: FakeProject) -> None:
    p = fake.run("--commit1", "HEAD", "--call-tree")
    check(p)
    k = fake.sha("HEAD")
    out = fake.reports() / f"gfx950-default-{k}"
    assert report_dir(p) == out
    assert (out / ".rua-report").exists()
    assert (out / f"res-{k}.csv").exists()
    assert (out / "resource_dashboard.html").exists()
    assert (out / "variant-extra" / "resource_dashboard.html").exists()
    assert (out / "call-tree" / "call_tree.json").exists()
    assert not (out / "call-tree" / "asm").exists()
    assert not (out / "profile_diff.txt").exists()
    assert "Single-commit snapshot" in p.stdout


def test_a_foreign_output_dir_is_refused(fake: FakeProject) -> None:
    out = fake.tmp / "mine"
    out.mkdir()
    (out / "notes.txt").write_text("keep me\n")
    p = fake.run("--commit1", "HEAD", "--output-dir", str(out))
    assert p.returncode != 0
    assert f"{out} is not empty and has no .rua-report" in p.stderr
    # Refused before anything was built, and left as it was.
    assert fake.build_count() == 0
    assert [f.name for f in out.iterdir()] == ["notes.txt"]
    assert (out / "notes.txt").read_text() == "keep me\n"
    # Nor is a file.
    p = fake.run("--commit1", "HEAD", "--output-dir", str(out / "notes.txt"))
    assert p.returncode != 0 and "notes.txt is not a directory" in p.stderr
    assert fake.build_count() == 0
    # An empty directory becomes a report directory.
    out = fake.tmp / "empty"
    out.mkdir()
    check(fake.run("--commit1", "HEAD", "--output-dir", str(out)))
    assert (out / ".rua-report").exists()


def test_a_previous_report_dir_is_cleared(fake: FakeProject) -> None:
    base, head = fake.sha("HEAD~1"), fake.sha("HEAD")
    out = fake.tmp / "out"
    check(fake.run("--commit1", base, "--commit2", head, "--output-dir", str(out)))
    assert (out / "profile_diff.txt").exists()
    # A snapshot into it leaves nothing of the comparison, not even the file
    # the profile wrote.
    p = fake.run("--commit1", head, "--output-dir", str(out))
    check(p)
    assert report_dir(p) == out
    assert {f.name for f in out.iterdir()} == {
        ".rua-report",
        f"res-{head}.csv",
        "resource_dashboard.html",
        "variant-extra",
        "variant-newside",
        "project_report.txt",
    }
    # The default report directory, too.
    p = fake.run("--commit1", head)
    check(p)
    (report_dir(p) / "stale.txt").write_text("")
    check(fake.run("--commit1", head))
    assert not (report_dir(p) / "stale.txt").exists()


@pytest.mark.parametrize("mode", [0o555, 0o300, 0o600])
def test_a_report_dir_this_run_cannot_use_is_refused(
    fake: FakeProject, mode: int
) -> None:
    # A previous report directory (a run would clear and write it) that is
    # not writable, not listable, or not searchable (either of which makes
    # it look empty).
    if os.geteuid() == 0:
        pytest.skip("root can write to, list and enter any directory")
    out = fake.tmp / "out"
    check(fake.run("--commit1", "HEAD", "--output-dir", str(out)))
    before = sorted(f.name for f in out.iterdir())
    builds = fake.build_count()
    out.chmod(mode)
    try:
        p = fake.run("--commit1", "HEAD", "--force-rebuild", "--output-dir", str(out))
    finally:
        out.chmod(0o755)
    assert p.returncode != 0
    assert (
        f"cannot use report directory {out}: no permission to list, write to or enter it"
        in p.stderr
    )
    assert fake.build_count() == builds
    assert sorted(f.name for f in out.iterdir()) == before


def test_a_report_dir_symlink_is_the_dir_it_points_to(fake: FakeProject) -> None:
    head = fake.sha("HEAD")
    default = fake.reports() / f"gfx950-default-{head}"
    default.parent.mkdir(parents=True)
    # To a directory that is not a report directory: refused, untouched.
    foreign = fake.tmp / "foreign"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("keep me\n")
    default.symlink_to(foreign)
    p = fake.run("--commit1", head)
    assert p.returncode != 0
    assert f"{foreign} is not empty and has no .rua-report" in p.stderr
    assert fake.build_count() == 0
    assert [f.name for f in foreign.iterdir()] == ["notes.txt"]
    # To a previous report: that one is cleared and written.
    old = fake.tmp / "old"
    check(fake.run("--commit1", head, "--output-dir", str(old)))
    (old / "stale.txt").write_text("")
    default.unlink()
    default.symlink_to(old)
    p = fake.run("--commit1", head)
    check(p)
    assert report_dir(p) == old
    assert not (old / "stale.txt").exists()


@pytest.mark.parametrize("how", ["in it", "through a link"])
def test_a_report_dir_around_the_work_dir_is_refused(
    fake: FakeProject, how: str
) -> None:
    # A work directory in a previous report directory, which a run clears:
    # that would delete the builds and caches. <work-dir>/resource-usage-
    # analysis can be a link to it, too.
    reports = fake.tmp / "r"
    check(fake.run("--commit1", "HEAD", "--output-dir", str(reports)))
    if how == "in it":
        work = reports / "w"
        root = work / "resource-usage-analysis" / "fake"
    else:
        (reports / "rua").mkdir()
        work = fake.tmp / "w"
        work.mkdir()
        (work / "resource-usage-analysis").symlink_to(reports / "rua")
        root = reports / "rua" / "fake"
    before = sorted(f.name for f in reports.iterdir())
    builds = fake.build_count()
    p = fake.run(
        *("--commit1", "HEAD~1", "--commit2", "HEAD"),
        *("--work-dir", str(work), "--output-dir", str(reports)),
    )
    assert p.returncode != 0
    assert (
        f"the report directory {reports} contains the work directory {root}\n"
        in p.stderr
    )
    assert fake.build_count() == builds
    assert sorted(f.name for f in reports.iterdir()) == before


@pytest.mark.parametrize("name", ["-out", "out\n", "x\n/out"])
def test_report_dir_names_are_taken_as_they_are(fake: FakeProject, name: str) -> None:
    # Relative, starting with '-' (not an option to realpath), or with a name
    # ending in a newline (which $(...) would drop: here, x\n is not the file x).
    (fake.tmp / "x").write_text("")
    before = set(os.listdir(fake.tmp))
    p = subprocess.run(
        fake.command("--commit1", "HEAD", "--output-dir", name),
        cwd=fake.tmp,
        capture_output=True,
        encoding="utf-8",
        env=fake.env(),
        check=False,
    )
    check(p)
    assert (fake.tmp / name / ".rua-report").exists()
    assert set(os.listdir(fake.tmp)) - before == {name.split("/")[0]}


def test_dir_names_are_taken_as_they_are(fake: FakeProject) -> None:
    # A --project starting with '-' (not an option to cd), and a --work-dir
    # ending in a newline (which $(...) would drop).
    (fake.tmp / "-fake").symlink_to(fake.project)
    p = subprocess.run(
        fake.command("--commit1", "HEAD", "--work-dir", "w\n", project=Path("-fake")),
        cwd=fake.tmp,
        capture_output=True,
        encoding="utf-8",
        env=fake.env(),
        check=False,
    )
    check(p)
    assert (fake.tmp / "w\n" / "resource-usage-analysis" / "fake" / "cache").is_dir()
    assert not (fake.tmp / "w").exists()


@pytest.mark.parametrize("what", ["a NUL", "a byte that is not UTF-8"])
def test_a_build_log_that_is_not_text_keeps_its_remarks(
    fake: FakeProject, what: str
) -> None:
    # Unless told a file is text, grep takes it for binary when it has a NUL,
    # and prints none of its lines; it leaves out the lines with a byte that
    # is not in the locale's encoding (here, in the path of a remark).
    if what == "a NUL":
        env = fake.env(RUA_TEST_BUILD_NOISE="a\\0b \\xff")
        kernels = set(CHANGE_KERNELS)
    else:
        env = fake.env(LC_ALL=utf8_env()["LC_ALL"])
        (fake.project / "remarks.txt").write_text(
            remarks({"k_odd": (5, "False")}, src="src/\udcff.hip")
            + remarks(CHANGE_KERNELS),
            encoding="utf-8",
            errors="surrogateescape",
        )
        git(fake.repo, "commit", "-q", "-am", "an odd path")
        kernels = {"k_odd", *CHANGE_KERNELS}
    head = fake.sha("HEAD")
    p = subprocess.run(
        fake.command("--commit1", head),
        capture_output=True,
        encoding="utf-8",
        errors="surrogateescape",
        env=env,
        check=False,
    )
    check(p)
    rows = read_csv(report_dir(p) / f"res-{head}.csv")
    assert {r["mangled_name"] for r in rows} == kernels
    if what == "a NUL":
        assert "a\0b \udcff\n" in p.stderr
    else:
        assert {r["source_file"] for r in rows if r["mangled_name"] == "k_odd"} == {
            "src/\udcff.hip"
        }


def test_names_and_the_locale(fake: FakeProject) -> None:
    # In an ISO 8859 locale, a comparison works (the dashboard has characters
    # that locale has not), with the work directory and TMPDIR (where the
    # commits are checked out) under a name that is not ASCII: the tools
    # strip them from the paths (so the commits' kernels pair). Names keep
    # their bytes, UTF-8 or not (clang shows a byte that is not UTF-8 as
    # <0xFF>), in the CSVs, the output, the dashboard and the charts, which
    # draw them as they are ('$' too).
    loc = non_utf8_env()["LC_ALL"]
    odd = {"k_caf\u00e9": "k_caf\u00e9", "k_<0xFF>": "k_\udcff", "k$_$": "k$_$"}
    for vgprs in (6, 9):
        kernels = {**CHANGE_KERNELS, **{n: (vgprs, "False") for n in odd}}
        fake.commit(kernels, 27, f"odd names, {vgprs} VGPRs")
    odd_dir = fake.tmp / "caf\u00e9"
    (odd_dir / "tmp").mkdir(parents=True)
    env = {
        k: v
        for k, v in fake.env(LC_ALL=loc, TMPDIR=str(odd_dir / "tmp")).items()
        if k not in ("PYTHONUTF8", "PYTHONIOENCODING")
    }
    out = fake.tmp / "out"
    p = subprocess.run(
        fake.command(
            *("--commit1", "HEAD~1", "--commit2", "HEAD"),
            *("--work-dir", str(odd_dir), "--output-dir", str(out)),
        ),
        capture_output=True,
        env=env,
        check=False,
    )
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    head = fake.sha("HEAD")
    assert {r["source_file"] for r in read_csv(out / f"res-{head}.csv")} == {
        "src/k.hip"
    }
    delta = {
        r["mangled_name"]: r["VGPRs_delta"]
        for r in read_csv(out / "res_diff_VGPRs.csv")
    }
    assert [delta[n] for n in odd.values()] == ["3", "3", "3"]
    assert b"k_caf\xc3\xa9" in p.stdout and b"k_\xff" in p.stdout
    page = (out / "resource_dashboard.html").read_bytes()
    assert b'"k_caf\\u00e9"' in page and b'"k_\\udcff"' in page
    plots = subprocess.run(
        ["python3", "-c", "import matplotlib.pyplot"], capture_output=True, env=env
    )
    if plots.returncode == 0:
        assert (out / "res_diff_VGPRs.png").read_bytes().startswith(b"\x89PNG")


def test_the_cache_key_does_not_depend_on_the_locale(fake: FakeProject) -> None:
    # printf %q quotes an argument that is not ASCII in one locale, not in
    # another: neither the cache key nor the call tree's fingerprint does.
    for loc in ("C", utf8_env()["LC_ALL"]):
        p = subprocess.run(
            fake.command(
                *("--commit1", "HEAD", "--call-tree"),
                *("--cmake-arg", "-DX=/home/jos\u00e9"),
            ),
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            env=fake.env(LC_ALL=loc, RUA_TEST_CALL_TREE_ARG="-DY=jos\u00e9"),
            check=False,
        )
        check(p)
    assert "cached ->" in p.stderr
    assert "call tree" not in p.stderr
    assert fake.build_count() == 1


needs_flock = pytest.mark.skipif(not shutil.which("flock"), reason="needs flock")


@needs_flock
def test_concurrent_runs_build_a_shared_commit_once(fake: FakeProject) -> None:
    # Like two comparisons against one base commit: the measurement is shared.
    gate = fake.tmp / "build-gate"
    first = fake.start(
        "first",
        *("--commit1", "HEAD", "--output-dir", str(fake.tmp / "r1")),
        RUA_TEST_BUILD_STARTED=str(fake.tmp / "build-started"),
        RUA_TEST_BUILD_GATE=str(gate),
    )
    wait_until((fake.tmp / "build-started").exists, "the first build")
    second = fake.start(
        "second", "--commit1", "HEAD", "--output-dir", str(fake.tmp / "r2")
    )
    wait_until(
        lambda: "waiting for another run that is measuring" in second.err.read_text(),
        "the second run to wait",
    )
    gate.touch()
    for p in (first.wait(), second.wait()):
        check(p)
    assert fake.build_count() == 1
    assert_cleaned_up(fake)


@needs_flock
def test_a_rebuild_does_not_change_what_another_run_reads(fake: FakeProject) -> None:
    base, head = fake.sha("HEAD~1"), fake.sha("HEAD")
    check(fake.run("--commit1", base))
    # A comparison that has read the cached base, and is building HEAD...
    gate = fake.tmp / "build-gate"
    compare = fake.start(
        "compare",
        *("--commit1", base, "--commit2", head),
        RUA_TEST_BUILD_STARTED=str(fake.tmp / "build-started"),
        RUA_TEST_BUILD_GATE=str(gate),
    )
    wait_until((fake.tmp / "build-started").exists, "the comparison's build")
    # ...while another run re-measures the base, with other numbers.
    check(fake.run("--commit1", base, "--force-rebuild", RUA_TEST_VGPR_OFFSET="100"))
    gate.touch()
    p = compare.wait()
    check(p)
    out = fake.reports() / f"gfx950-default-{base}-vs-{head}"
    grow = {r["mangled_name"]: r for r in read_csv(out / "res_diff_VGPRs.csv")}
    assert (grow["k_grow"]["VGPRs_baseline"], grow["k_grow"]["VGPRs_delta"]) == (
        "32",
        "16",
    )
    # The cache has the new numbers.
    (entry,) = fake.cache().glob(f"*/gfx950-default-{base}")
    assert vgprs(entry / f"res-{base}.csv", "k_grow") == "132"
    assert_cleaned_up(fake)


@needs_flock
def test_runs_writing_one_report_take_turns(fake: FakeProject) -> None:
    check(fake.run("--commit1", "HEAD"))
    gate = fake.tmp / "report-gate"
    first = fake.start(
        "first",
        *("--commit1", "HEAD"),
        RUA_TEST_REPORT_STARTED=str(fake.tmp / "report-started"),
        RUA_TEST_REPORT_GATE=str(gate),
    )
    wait_until((fake.tmp / "report-started").exists, "the first report")
    second = fake.start("second", "--commit1", "HEAD")
    wait_until(
        lambda: "waiting for another run that is writing" in second.err.read_text(),
        "the second run to wait",
    )
    gate.touch()
    for p in (first.wait(), second.wait()):
        check(p)
    k = fake.sha("HEAD")
    out = fake.reports() / f"gfx950-default-{k}"
    assert (out / f"res-{k}.csv").exists()
    assert (out / "resource_dashboard.html").exists()
    assert "report hook ran in" in (out / "project_report.txt").read_text()
    assert_cleaned_up(fake)


def test_a_failed_build_names_its_log_and_cleans_up(fake: FakeProject) -> None:
    p = fake.run("--commit1", "HEAD", RUA_TEST_BUILD_FAIL="1")
    assert p.returncode != 0
    assert "the build failed (exit 3); its log:" in p.stderr
    (log,) = fake.cache().glob("*/gfx950-default-*/build.log")
    assert "fake build:" in log.read_text()
    assert_cleaned_up(fake)
    assert fake.build_trees() == []
    # Nor is there an empty report directory.
    assert not fake.reports().exists()
    # With --keep-build, the failed build's tree is kept.
    p = fake.run("--commit1", "HEAD", "--keep-build", RUA_TEST_BUILD_FAIL="1")
    assert p.returncode != 0
    assert len(fake.build_trees()) == 1
    assert_cleaned_up(fake)
    # The failed measurement isn't cached.
    check(fake.run("--commit1", "HEAD"))
    assert fake.build_count() == 3
    assert fake.build_trees() == []


def _default_sigint() -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def test_ctrl_c_stops_a_loop_of_runs(fake: FakeProject) -> None:
    # Ctrl-C sends SIGINT to the terminal's foreground process group: here a
    # shell running the tool in a loop, the tool, and its build, held at a
    # gate that never opens.
    started = fake.tmp / "build-started"
    run = shlex.join(fake.command("--commit1", "HEAD"))
    out, err = fake.tmp / "loop.out", fake.tmp / "loop.err"
    with open(out, "w") as stdout, open(err, "w") as stderr:
        loop = subprocess.Popen(
            ["bash", "-c", f"for i in 1 2; do {run}; done"],
            stdout=stdout,
            stderr=stderr,
            env=fake.env(
                RUA_TEST_BUILD_STARTED=str(started),
                RUA_TEST_BUILD_GATE=str(fake.tmp / "never"),
            ),
            start_new_session=True,
            # As in a terminal, even when whatever runs the tests ignores it.
            preexec_fn=_default_sigint,
        )
    try:
        wait_until(started.exists, "the build")
        os.killpg(loop.pid, signal.SIGINT)
        wait_until(
            lambda: exited(loop) or fake.build_count() > 1,
            "the loop to stop",
        )
    finally:
        # Also when the loop is gone but the tool is not.
        kill_group(loop)
    # The second run never started...
    assert out.read_text().count("=== fake resource usage") == 1, err.read_text()
    assert fake.build_count() == 1
    assert loop.returncode == -signal.SIGINT
    # ...and the first one cleaned up.
    assert_cleaned_up(fake)
    assert fake.build_trees() == []
    assert not list(fake.cache().glob("*/*/complete"))


def test_a_bad_commit_fails_before_any_build(fake: FakeProject) -> None:
    p = fake.run("--commit1", "HEAD", "--commit2", "no-such-ref")
    assert p.returncode != 0
    assert "--commit2 no-such-ref is not a commit of" in p.stderr
    assert fake.build_count() == 0


@pytest.mark.parametrize(
    ("option", "error"),
    [
        (("--top", "0"), "--top 0 is not a positive integer"),
        (("--top", "5x"), "--top 5x is not a positive integer"),
        (("--match", "k_(grow"), "--match k_(grow is not a valid regex: "),
    ],
)
def test_report_options_are_checked_before_any_build(
    fake: FakeProject, option: tuple[str, str], error: str
) -> None:
    p = fake.run("--commit1", "HEAD~1", "--commit2", "HEAD", *option)
    assert p.returncode != 0
    assert error in p.stderr
    assert fake.build_count() == 0


class PullRequests:
    """A remote of the fake repository with GitHub's PR refs, and a clone of
    it (the user's checkout) that last fetched before main moved on:

        main:             base - change - other
        refs/pull/1/head: ... - other - pr1    (pr1 changes no kernel)
        refs/pull/2/head: ... - other - pr2
        refs/pull/3/head: a history of its own

    "other" is someone else's change to k_grow, made after the clone's
    origin/main.
    """

    def __init__(self, fake: FakeProject) -> None:
        self.remote = fake.root / "remote.git"
        self.clone = fake.root / "clone"
        self.project = self.clone / "projects" / "fake"
        repo = fake.repo
        for args in (
            ("--bare", str(repo), str(self.remote)),
            (str(self.remote), str(self.clone)),
        ):
            subprocess.run(["git", "clone", "-q", *args], check=True)
        other = {**CHANGE_KERNELS, "k_grow": (64, "False")}
        fake.commit(other, ct_vgpr=40, msg="other")
        git(repo, "push", "-q", str(self.remote), "main")
        self.base = git(repo, "rev-parse", "HEAD")
        (fake.project / "README").write_text("docs only\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "pr1")
        self.pr1 = git(repo, "rev-parse", "HEAD")
        git(repo, "push", "-q", str(self.remote), "HEAD:refs/pull/1/head")
        git(repo, "reset", "-q", "--hard", self.base)
        fake.commit({**other, "k_same": (99, "False")}, ct_vgpr=40, msg="pr2")
        git(repo, "push", "-q", str(self.remote), "HEAD:refs/pull/2/head")
        git(repo, "reset", "-q", "--hard", self.base)
        orphan = git(repo, "commit-tree", "HEAD^{tree}", "-m", "unrelated")
        git(repo, "push", "-q", str(self.remote), f"{orphan}:refs/pull/3/head")

    def racing_fetch(self, bin_dir: Path) -> dict[str, str]:
        """Environment whose git has another fetch (of PR 2) land in the clone
        right after each fetch, as one in another terminal or an IDE could."""
        executable(
            bin_dir / "git",
            r"""#!/bin/bash
"$RUA_TEST_GIT" "$@" || exit
if [[ " $* " == *" fetch "* ]]; then
  "$RUA_TEST_GIT" -C "$RUA_TEST_CLONE" fetch -q origin refs/pull/2/head
fi
""",
        )
        git_path = shutil.which("git")
        assert git_path
        return {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "RUA_TEST_GIT": git_path,
            "RUA_TEST_CLONE": str(self.clone),
        }

    def rua_refs(self) -> str:
        return git(self.clone, "for-each-ref", "refs/rua")


def test_pr_against_the_current_base_branch(fake: FakeProject) -> None:
    prs = PullRequests(fake)
    racing = prs.racing_fetch(fake.tmp / "bin")
    p = fake.run("--pr", "1", project=prs.project, **racing)
    check(p)
    # PR 1 (although the other fetch rewrote FETCH_HEAD) against its
    # merge-base with main as the remote has it now, not with the clone's
    # outdated origin/main, which is brought up to date.
    assert f"=== fake resource usage: {prs.base} vs {prs.pr1} (" in p.stdout
    assert git(prs.clone, "rev-parse", "origin/main") == prs.base
    assert prs.rua_refs() == ""
    # So someone else's k_grow change is on both sides.
    out = report_dir(p)
    for sha in (prs.base, prs.pr1):
        assert vgprs(out / f"res-{sha[:12]}.csv", "k_grow") == "64"


def test_pr_fetch_failures_leave_no_ref_behind(fake: FakeProject) -> None:
    prs = PullRequests(fake)
    refs = git(prs.clone, "config", "--default", "files", "extensions.refStorage")
    if refs == "files":
        # Another fetch holds origin/main: the PR head is fetched, the base
        # branch can't be updated.
        lock = prs.clone / ".git" / "refs" / "remotes" / "origin" / "main.lock"
        lock.touch()
        p = fake.run("--pr", "1", project=prs.project)
        assert p.returncode != 0
        assert prs.rua_refs() == ""
        lock.unlink()
    # No merge-base.
    p = fake.run("--pr", "3", project=prs.project)
    assert p.returncode != 0
    assert "no merge-base between PR #3 and 'origin/main'" in p.stderr
    assert prs.rua_refs() == ""
    # The remote to fetch from is the base branch's.
    p = fake.run("--pr", "1", "--base-branch", "main", project=prs.project)
    assert p.returncode != 0
    assert "--base-branch main is not <remote>/<branch>" in p.stderr
    assert fake.build_count() == 0


def test_only_our_stale_worktree_records_are_dropped(fake: FakeProject) -> None:
    ours = fake.tmp / "rua-fake-0123456789ab-XXXXXX"
    users = fake.tmp / "my-own-worktree"
    for path in (ours, users):
        git(fake.repo, "worktree", "add", "-q", "--detach", str(path), "HEAD")
        shutil.rmtree(path)
    check(fake.run("--commit1", "HEAD"))
    assert fake.worktrees() == [str(fake.repo), str(users)]


def test_head_relative_refs_measure_the_named_commit(fake: FakeProject) -> None:
    fake.commit({"k_third": (99, "False")}, ct_vgpr=1, msg="third")
    p = fake.run("--commit1", "HEAD~1")
    check(p)
    k = fake.sha("HEAD~1")
    # HEAD~1 is the "change" commit: k_grow has 48 VGPRs there, 32 before.
    out = fake.reports() / f"gfx950-default-{k}"
    assert vgprs(out / f"res-{k}.csv", "k_grow") == "48"


def test_list_configs_and_errors(fake: FakeProject) -> None:
    p = fake.run("--list-configs")
    check(p)
    assert "  default" in p.stdout
    p = fake.run("--build-config", "nope", "--commit1", "HEAD")
    assert p.returncode != 0 and "no executable build config" in p.stderr
    p = fake.run("--bogus")
    assert p.returncode != 0 and "unknown option: --bogus" in p.stderr
