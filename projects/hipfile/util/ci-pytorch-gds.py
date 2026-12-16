#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# The file name uses hyphens, as STYLEGUIDE.md asks, so it isn't a valid
# Python module name. Nothing imports this script.
# pylint: disable=invalid-name

"""Run PyTorch's TestGDS against a hipFile build swapped into PyTorch's wheels.

TheRock's PyTorch wheels run on the ROCm wheels of one ROCm version, which
bundle a hipFile library. This script replaces that library with a hipFile
built from source, and runs PyTorch's TestGDS suite (test/test_cuda.py)
against it, once with only the fastpath and once with only the fallback path.

  selftest         Check the pure helpers against fixtures, offline.
  install-torch    Install the PyTorch wheel that runs on the given ROCm
                   version, and the packages its tests need.
  install-hipfile  Replace the hipFile library the ROCm wheels bundle with
                   the given file.
  fetch-tests      Check out PyTorch's tests at the commit the installed
                   wheel was built from.
  run              Run TestGDS in one mode (fastpath, fallback).

A skipped test counts as a failure, unless its skip message is one of
ALLOWED_SKIPS.
"""

import argparse
import hashlib
import http.client
import importlib.metadata
import importlib.util
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

PYTORCH_REPO = "https://github.com/pytorch/pytorch.git"
KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")

# TheRock's nightly PyTorch wheels, and the ROCm wheels they depend on, in
# PEP 503 simple repository indexes. The device-gfx* extras resolve packages
# that are published to the second index.
TORCH_INDEX_URL = "https://nightly.repo.amd.com/rocm/pytorch/whl-next/"
ROCM_INDEX_URL = "https://nightly.repo.amd.com/rocm/core/whl-next/"

# What test/test_cuda.py imports beyond torch, and what this script runs it
# with.
TEST_PACKAGES = (
    "expecttest>=0.3.0",
    "hypothesis",
    "numpy",
    "psutil",
    "pytest",
    "pytest-timeout",
)

# The environment each mode runs TestGDS under.
MODE_ENV = {
    "fastpath": {"HIPFILE_ALLOW_COMPAT_MODE": "false"},
    "fallback": {"HIPFILE_FORCE_COMPAT_MODE": "true"},
}

# Environment variables to clear that could shadow the desired ROCm or PyTorch.
ROCM_ENV_VARS = ("ROCM_PATH", "ROCM_HOME", "HIP_PATH", "LD_LIBRARY_PATH")

OUTCOME_RANK = {"passed": 0, "skipped": 1, "failed": 2}

# Skip messages that say the machine lacks hardware a test needs, rather than
# that GDS isn't working. Only an exact match is allowed; every other skip
# fails the run.
ALLOWED_SKIPS = frozenset(
    {
        # common_cuda's skip for tests that need two GPUs.
        "only one GPU detected",
    }
)

# The file fetch-tests leaves in the checkout, holding the commit it is at.
COMMIT_FILE = "COMMIT"

# What `run` writes into its results directory.
RESULT_FILES = ("result.json", "summary.md", "testgds.xml")


# --- helpers ---------------------------------------------------------------


def gfx_name(target_version: int) -> str:
    """Turn KFD's gfx_target_version (e.g. 90402) into an arch name (gfx942).

    KFD encodes major * 10000 + minor * 100 + stepping, and the arch name
    writes the minor version and stepping as one hex digit each.
    """
    major, rest = divmod(target_version, 10000)
    minor, stepping = divmod(rest, 100)
    return f"gfx{major}{minor:x}{stepping:x}"


def gfx_target_versions(properties_texts: list[str]) -> list[int]:
    """The nonzero gfx_target_version values in KFD node properties files.

    CPU nodes report 0.
    """
    versions = []
    for text in properties_texts:
        match = re.search(r"^gfx_target_version\s+(\d+)\s*$", text, re.MULTILINE)
        if match and int(match.group(1)) != 0:
            versions.append(int(match.group(1)))
    return versions


def torch_versions(index_html: str, python_tag: str) -> list[str]:
    """The torch versions a wheel index page lists for Linux and python_tag.

    index_html is the index's page for torch, and python_tag a CPython tag
    such as cp312. The index serves PEP 503's simple repository API: an HTML
    page with one link per file, whose href ends in the file's name,
    percent-encoded. A wheel's name has the five fields of PEP 427: name,
    version, Python tag, ABI tag and platform tag. Only double-quoted hrefs,
    and names without PEP 427's optional build tag, are read.
    """
    versions = set()
    for name in re.findall(r'href="([^"#]+\.whl)', index_html):
        name = urllib.parse.unquote(name.rsplit("/", 1)[-1])
        fields = name.removesuffix(".whl").split("-")
        if (
            len(fields) == 5
            and fields[0] == "torch"
            and fields[2] == python_tag
            and "linux" in fields[4]
            and fields[4].endswith("x86_64")
        ):
            versions.add(fields[1])
    return sorted(versions, key=version_key)


def version_key(version: str) -> tuple:
    """A sort key that orders the public part of PEP 440 versions.

    A pre-release sorts before the release it leads up to. The local part,
    after the "+", only breaks ties.
    """
    public, _, local = version.partition("+")
    match = re.match(r"(\d+(?:\.\d+)*)(?:(a|b|rc)(\d+))?", public)
    if match is None:
        return ((), 0, 0, version)
    release = tuple(int(part) for part in match.group(1).split("."))
    stage = {"a": 0, "b": 1, "rc": 2, None: 3}[match.group(2)]
    return (release, stage, int(match.group(3) or 0), local)


def torch_for_rocm(versions: list[str], rocm_version: str) -> str | None:
    """The build of the newest PyTorch in versions for rocm_version, or None.

    TheRock's wheels name the ROCm they need in the local part of their
    version: 2.17.0a0+rocm10.4.0a20261216 needs ROCm 10.4.0a20261216. An
    index holds several PyTorch releases for each ROCm version. When the
    newest has no build for rocm_version, an older one, with its older
    TestGDS, doesn't stand in for it.
    """
    if not versions:
        return None
    newest = version_key(max(versions, key=version_key))[0]
    matching = [
        v
        for v in versions
        if version_key(v)[0] == newest and v.partition("+")[2] == f"rocm{rocm_version}"
    ]
    return max(matching, key=version_key) if matching else None


def torch_commit(version_py: str) -> str | None:
    """The commit a torch wheel was built from, read from its torch/version.py."""
    match = re.search(r"^git_version\s*=\s*['\"]([0-9a-f]{40})['\"]", version_py, re.M)
    return match.group(1) if match else None


def without_rocm_env(env: dict[str, str]) -> dict[str, str]:
    """env without the variables that could shadow desired ROCm."""
    return {key: value for key, value in env.items() if key not in ROCM_ENV_VARS}


def mapped_paths(maps_text: str, needle: str) -> set[str]:
    """The paths of mapped files in /proc/<pid>/maps whose name has needle."""
    paths = set()
    for line in maps_text.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            path = fields[5].removesuffix(" (deleted)")
            if needle in Path(path).name:
                paths.add(path)
    return paths


def is_under(path: str, prefix: str) -> bool:
    """Whether path is prefix or inside it."""
    prefix = prefix.rstrip("/") or "/"
    return path == prefix or path.startswith(prefix.rstrip("/") + "/")


def filesystem_of(mounts_text: str, path: str) -> str | None:
    """The type of the filesystem that holds path, from /proc/<pid>/mounts.

    That is the filesystem mounted at path or at its nearest parent. path
    has to be absolute and free of symbolic links.
    """
    best, fstype = "", None
    for line in mounts_text.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        # The kernel writes a space in a mount point as \040.
        mount_point = fields[1].replace("\\040", " ")
        # Of two mounts at one path, the later one is the one that's visible.
        if is_under(path, mount_point) and len(mount_point) >= len(best):
            best, fstype = mount_point, fields[2]
    return fstype


def junit_cases(xml_text: str) -> list[dict]:
    """The testcases in a JUnit XML report, one per test.

    pytest writes two testcases for a test whose call fails and whose
    teardown then errors; the worse outcome wins.
    """
    cases: dict[tuple[str, str], dict] = {}
    for tc in ET.fromstring(xml_text).iter("testcase"):
        if tc.find("failure") is not None or tc.find("error") is not None:
            outcome, detail = "failed", tc.find("failure")
            if detail is None:
                detail = tc.find("error")
        elif tc.find("skipped") is not None:
            outcome, detail = "skipped", tc.find("skipped")
        else:
            outcome, detail = "passed", None
        # PyTorch follows a failure's message with how to run the test again.
        message = "" if detail is None else detail.get("message", "")
        message = message.split("\n\n", 1)[0]
        key = (tc.get("classname", ""), tc.get("name", ""))
        case = {"classname": key[0], "name": key[1], "outcome": outcome}
        case["message"] = message
        old = cases.get(key)
        if old is None or OUTCOME_RANK[outcome] > OUTCOME_RANK[old["outcome"]]:
            cases[key] = case
    return list(cases.values())


def verdict(case: dict) -> str:
    """How a test counts towards the run: pass, fail or skip.

    A skip only counts as one when its message is in ALLOWED_SKIPS; any other
    skip is a failure.
    """
    if case["outcome"] == "passed":
        return "pass"
    if case["outcome"] == "skipped" and case.get("message") in ALLOWED_SKIPS:
        return "skip"
    return "fail"


def judge(cases: list[dict], returncode: int | None) -> list[str]:
    """The reasons a TestGDS run failed; empty if it passed.

    returncode is None when pytest ran out of time and was killed, before it
    wrote its JUnit XML report.
    """
    errors = []
    if returncode is None:
        errors.append("pytest hung or ran out of time, and was killed")
    elif returncode < 0:
        errors.append(f"pytest was killed by signal {-returncode}")
    elif not cases:
        errors.append("no TestGDS tests were collected")
    elif not any(c["outcome"] == "passed" for c in cases):
        errors.append("no TestGDS test passed")
    for case in cases:
        if case["outcome"] == "failed":
            errors.append(f"{case['name']} failed: {case['message']}")
        elif verdict(case) == "fail":
            errors.append(f"{case['name']} was skipped: {case['message']}")
    # pytest exits 1 for test failures; anything else (interrupted, internal
    # or usage error, nothing collected) fails the run on its own.
    if returncode is not None and returncode > 1:
        errors.append(f"pytest exited {returncode}")
    elif returncode == 1 and not any(c["outcome"] == "failed" for c in cases):
        errors.append("pytest exited 1 but the JUnit XML records no failure")
    return errors


def summary_markdown(
    mode: str, info: dict, cases: list[dict], errors: list[str]
) -> str:
    """A summary of one run."""
    lines = [f"## PyTorch TestGDS ({mode})", ""]
    lines += ["| | |", "|---|---|"]
    lines += [f"| {key} | `{value}` |" for key, value in info.items()]
    lines += ["", "| Test | Outcome |", "|---|---|"]
    lines += [f"| {c['name']} | {c['outcome']} |" for c in cases]
    lines.append("")
    if errors:
        lines.append("**FAILED**")
        lines.append("")
        lines += [f"- {e}" for e in errors]
    else:
        lines.append("**PASSED**")
    return "\n".join(lines) + "\n"


# --- setup and running tests ---------------------------------------


def sha256(path: Path) -> str:
    """The SHA-256 of a file's contents."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_with_deadline(
    cmd: list[str], timeout: float, grace: float = 30, **kwargs
) -> int | None:
    """Run cmd and return its exit code, or None if it ran past timeout seconds.

    pytest-timeout can't stop a test that deadlocks in native code: its alarm
    only takes effect once control returns to the interpreter. So the command
    runs in its own process group, and when time runs out the whole group
    gets SIGABRT, on which a Python process with faulthandler enabled (pytest
    enables it) prints every thread's stack, then SIGKILL. A process stuck in
    the kernel can outlive even SIGKILL; after grace seconds this gives up
    waiting for it, rather than hang as well. kwargs go to subprocess.Popen.
    """
    # A core of a hung torch process is gigabytes. The child inherits this
    # limit.
    _, hard = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
    # Not a with block: leaving one waits for the process without a timeout.
    proc = subprocess.Popen(  # pylint: disable=consider-using-with
        cmd, start_new_session=True, **kwargs
    )
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass
    print(f"error: still running after {timeout} s; killing it", flush=True)
    for sig in (signal.SIGABRT, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
    if proc.poll() is None:
        print(f"error: pid {proc.pid} survived SIGKILL; leaving it", flush=True)
    return None


def local_gpu_archs() -> list[str]:
    """The architectures of the GPUs KFD reports on this machine."""
    nodes = sorted(KFD_NODES.glob("*/properties"))
    texts = [p.read_text(encoding="utf-8") for p in nodes]
    return sorted({gfx_name(v) for v in gfx_target_versions(texts)})


def fetch_text(url: str, attempts: int = 3) -> str:
    """The body of url, retrying a few times; raise RuntimeError if it fails."""
    error = "no attempt made"
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            error = str(getattr(e, "reason", e)) or type(e).__name__
        if attempt < attempts:
            time.sleep(10)
    raise RuntimeError(f"{url}: {error}")


def pip_install(requirements: list[str], options: list[str]) -> None:
    """Install requirements into this Python's environment with pip."""
    # The wheels are gigabytes, and a new set every night: pip mustn't keep
    # them in its cache.
    cmd = [sys.executable, "-m", "pip", "install", "--progress-bar", "off"]
    cmd += ["--no-cache-dir"] + options + requirements
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def cmd_install_torch(args: argparse.Namespace) -> int:
    """Install the torch wheel for args.rocm_version, and what its tests need."""
    python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    index = args.index_url.rstrip("/") + "/"
    try:
        # KFD refuses to show a GPU that the process may not use.
        archs = args.gpu_arch or local_gpu_archs()
        versions = torch_versions(fetch_text(index + "torch/"), python_tag)
    except (RuntimeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not archs:
        print(f"error: no GPUs under {KFD_NODES}; pass --gpu-arch", file=sys.stderr)
        return 1
    if args.rocm_version is None:
        version = versions[-1] if versions else None
    else:
        version = torch_for_rocm(versions, args.rocm_version)
    if version is None:
        print(
            f"error: {index} has no build of its newest torch for {python_tag} and "
            f"ROCm {'(any)' if args.rocm_version is None else repr(args.rocm_version)}."
            f" Its newest for {python_tag}: {versions[-1] if versions else '(none)'}",
            file=sys.stderr,
        )
        return 1

    options = ["--pre", "--index-url", index]
    for url in args.extra_index_url or [ROCM_INDEX_URL]:
        options += ["--extra-index-url", url]
    # The extras that select device code for the GPUs.
    extras = ",".join(sorted({f"device-{arch}" for arch in archs}))
    try:
        pip_install([f"torch[{extras}]=={version}"], options)
        pip_install(list(TEST_PACKAGES), [])
    except subprocess.CalledProcessError as e:
        print(f"error: pip exited {e.returncode}", file=sys.stderr)
        return 1
    print(f"installed torch {importlib.metadata.version('torch')}")
    print(f"on ROCm wheels {importlib.metadata.version('rocm')}")
    return 0


def bundled_hipfile() -> Path:
    """The libhipfile the ROCm wheels provide, the one PyTorch preloads."""
    import rocm_sdk  # pylint: disable=import-outside-toplevel,import-error

    paths = rocm_sdk.find_libraries("hipfile")
    if len(paths) != 1:
        raise RuntimeError(f"expected one bundled libhipfile, found {paths}")
    return Path(paths[0])


def cmd_install_hipfile(args: argparse.Namespace) -> int:
    """Replace the wheels' libhipfile with args.lib."""
    target = bundled_hipfile()
    print(f"bundled libhipfile: {target} (sha256 {sha256(target)})")
    staging = target.with_name(target.name + ".hipfile-ci")
    shutil.copyfile(args.lib, staging)
    staging.chmod(0o755)
    os.replace(staging, target)
    print(f"replaced with {args.lib} (sha256 {sha256(target)})")
    return 0


def installed_torch_commit() -> str:
    """The commit the installed torch wheel was built from.

    Read from the wheel's files, since importing torch loads the ROCm
    libraries.
    """
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        raise RuntimeError("torch isn't installed in this Python environment")
    version_py = Path(spec.origin).with_name("version.py")
    commit = torch_commit(version_py.read_text(encoding="utf-8"))
    if commit is None:
        raise RuntimeError(f"{version_py} doesn't name the commit torch was built from")
    return commit


def cmd_fetch_tests(args: argparse.Namespace) -> int:
    """Check out PyTorch's test/ directory at the installed wheel's commit."""
    dest = Path(args.dest)
    try:
        commit = installed_torch_commit()
        if dest.exists() and any(dest.iterdir()):
            raise RuntimeError(f"{dest} isn't empty")
        dest.mkdir(parents=True, exist_ok=True)
        for cmd in (
            ["git", "init", "-q"],
            ["git", "remote", "add", "origin", PYTORCH_REPO],
            ["git", "sparse-checkout", "set", "test/"],
            ["git", "fetch", "-q", "--depth=1", "--filter=blob:none", "origin", commit],
            ["git", "checkout", "-q", "FETCH_HEAD"],
        ):
            subprocess.run(cmd, cwd=dest, check=True)
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    # `run` only reads the files, so the repository itself isn't kept.
    shutil.rmtree(dest / ".git")
    (dest / COMMIT_FILE).write_text(commit + "\n", encoding="utf-8")
    print(f"PyTorch's tests at {commit} are in {dest}")
    return 0


def check_loaded_hipfile(expected_sha: str, forbidden_prefixes: list[str]) -> dict:
    """Import torch and check it runs on the swapped hipFile, and only it.

    Returns the versions to report. Raises RuntimeError on any mismatch.
    """
    import torch  # pylint: disable=import-outside-toplevel,import-error

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    if not torch.cuda.gds.is_available():
        raise RuntimeError("torch.cuda.gds.is_available() is False")
    torch.ones(1, device="cuda").sum().item()

    maps = Path("/proc/self/maps").read_text(encoding="utf-8")
    hipfile = {os.path.realpath(p) for p in mapped_paths(maps, "libhipfile")}
    if len(hipfile) != 1:
        raise RuntimeError(f"expected one libhipfile mapped, found {sorted(hipfile)}")
    loaded = hipfile.pop()
    bundled = os.path.realpath(bundled_hipfile())
    if loaded != bundled:
        raise RuntimeError(
            f"torch loaded {loaded}, not the wheels' libhipfile ({bundled})"
        )
    if sha256(Path(loaded)) != expected_sha:
        raise RuntimeError(
            f"the libhipfile torch loaded ({loaded}) isn't the swapped-in build"
        )

    every = {os.path.realpath(p) for p in mapped_paths(maps, "")}
    forbidden = {os.path.realpath(x) for x in forbidden_prefixes}
    leaked = sorted(p for p in every if any(is_under(p, x) for x in forbidden))
    if leaked:
        raise RuntimeError(f"torch loaded libraries from outside the wheels: {leaked}")

    return {
        "torch": torch.__version__,
        "torch commit": torch.version.git_version,
        "ROCm (wheels)": importlib.metadata.version("rocm"),
        "HIP (wheels)": torch.version.hip,
        "GPU": torch.cuda.get_device_properties(0).gcnArchName,
        "libhipfile": loaded,
        "libhipfile sha256": expected_sha,
    }


def check_tests_commit(pytorch_src: Path, commit: str) -> None:
    """Raise RuntimeError unless pytorch_src holds PyTorch's tests at commit."""
    try:
        found = (pytorch_src / COMMIT_FILE).read_text(encoding="utf-8").strip()
    except OSError as e:
        raise RuntimeError(f"{pytorch_src} isn't a fetch-tests checkout: {e}") from e
    if found != commit:
        raise RuntimeError(
            f"{pytorch_src} holds PyTorch's tests at {found}, but torch was "
            f"built from {commit}"
        )


def run_pytest(args: argparse.Namespace, workdir: Path, junit_xml: Path) -> int | None:
    """Run TestGDS under pytest in args.mode, and return pytest's exit code.

    None means pytest ran past args.run_timeout and was killed. workdir is
    the run's own directory on the storage under test.
    """
    pytorch_src = Path(args.pytorch_src)
    tmpdir = workdir / "tmp"
    tmpdir.mkdir()
    env = dict(os.environ)
    env.update(MODE_ENV[args.mode])
    env["TMPDIR"] = str(tmpdir)
    env["PYTHONPATH"] = str(pytorch_src / "test")
    # The checkout is shared by every run, and may not be writable.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "test/test_cuda.py",
        "-k",
        "TestGDS",
        "-v",
        "--tb=short",
        f"--timeout={args.timeout}",
        f"--junitxml={junit_xml}",
        "-o",
        f"cache_dir={workdir / 'pytest-cache'}",
        # PyTorch's conftest otherwise leaves skipped tests out of the JUnit
        # report, and a skip has to fail this run.
        "-p",
        "no:prune_skips_plugin",
    ]
    print("+ " + " ".join(cmd), flush=True)
    return run_with_deadline(cmd, args.run_timeout, cwd=pytorch_src, env=env)


def results_directory(args: argparse.Namespace) -> Path:
    """The directory the run writes its results into, without an earlier run's."""
    if args.results_dir:
        results = Path(args.results_dir)
        results.mkdir(parents=True, exist_ok=True)
    else:
        results = Path(tempfile.mkdtemp(prefix="hipfile-pytorch-gds-results-"))
    # An earlier run's results mustn't be taken for this one's.
    for name in RESULT_FILES:
        (results / name).unlink(missing_ok=True)
    return results


def check_and_run(
    args: argparse.Namespace, results: Path, info: dict
) -> tuple[list[dict], list[str]]:
    """Check what TestGDS is about to run on, run it, and judge it.

    Returns the tests that ran, and the reasons the run failed. Adds what the
    run ran on to info, which holds the directory to run in and its
    filesystem.
    """
    cases: list[dict] = []
    workdir = None
    try:
        if args.expect_fstype and info["filesystem"] not in args.expect_fstype:
            raise RuntimeError(
                f"{info['directory']} is on {info['filesystem']}, not "
                f"{' or '.join(args.expect_fstype)}"
            )
        lib_sha = sha256(Path(args.hipfile_lib))
        info.update(check_loaded_hipfile(lib_sha, args.forbid_prefix))
        check_tests_commit(Path(args.pytorch_src), info["torch commit"])
        workdir = Path(
            tempfile.mkdtemp(prefix="hipfile-pytorch-gds-", dir=info["directory"])
        )
        junit_xml = results / "testgds.xml"
        returncode = run_pytest(args, workdir, junit_xml)
        if junit_xml.exists():
            cases = junit_cases(junit_xml.read_text(encoding="utf-8"))
        return cases, judge(cases, returncode)
    except (RuntimeError, OSError, ImportError, AttributeError, ET.ParseError) as e:
        return cases, [f"the run stopped: {type(e).__name__}: {e}"]
    finally:
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)


def cmd_run(args: argparse.Namespace) -> int:
    """Run TestGDS in one mode and judge the result."""
    results = results_directory(args)
    tmpdir = os.path.realpath(args.tmpdir)
    mounts = Path("/proc/self/mounts").read_text(encoding="utf-8")
    info = {"mode": args.mode, "directory": tmpdir}
    info["filesystem"] = filesystem_of(mounts, tmpdir) or "(unknown)"
    # TestGDS goes by this one unless a filesystem is mounted at its TMPDIR.
    info["root filesystem"] = filesystem_of(mounts, "/") or "(unknown)"
    info["pytest time limit"] = f"{args.run_timeout} s"
    cases, errors = check_and_run(args, results, info)
    for case in cases:
        case["verdict"] = verdict(case)
    summary = summary_markdown(args.mode, info, cases, errors)
    (results / "summary.md").write_text(summary, encoding="utf-8")
    result = {"mode": args.mode, "info": info, "cases": cases, "errors": errors}
    (results / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(summary)
    print(f"results are in {results}")
    return 1 if errors else 0


# --- self-test --------------------------------------------------------------

_COMPAT_SKIP = "hipFile requires compat mode on this filesystem"
_JUNIT_FIXTURE = f"""<?xml version="1.0"?>
<testsuites><testsuite name="pytest">
<testcase classname="test_cuda.TestGDS" name="test_gds_is_available"/>
<testcase classname="test_cuda.TestGDS" name="test_gds_stream_ordered">
  <skipped message="{_COMPAT_SKIP}"/>
</testcase>
<testcase classname="test_cuda.TestGDS" name="test_gds_read_write_tensors"/>
<testcase classname="test_cuda.TestGDS" name="test_gds_read_write_tensors">
  <error message="teardown blew up&#10;&#10;To execute this test, run"/>
</testcase>
</testsuite></testsuites>
"""

_MAPS_FIXTURE = """\
7f00-7f01 r--p 00000000 103:02 1 /venv/_rocm_sdk_core/lib/libhipfile.so.0
7f01-7f02 r-xp 00001000 103:02 1 /venv/_rocm_sdk_core/lib/libhipfile.so.0
7f02-7f03 r--p 00000000 103:02 2 /opt/rocm/core/lib/libamdhip64.so.7 (deleted)
7f03-7f04 rw-p 00000000 00:00 0 [heap]
7f04-7f05 rw-p 00000000 00:00 0
"""

_MOUNTS_FIXTURE = """\
/dev/nvme0n1p2 / ext4 rw 0 0
tmpfs /dev/shm tmpfs rw 0 0
/dev/nvme1n1 /mnt/data xfs rw 0 0
overlay /mnt/data xfs rw 0 0
/dev/nvme2n1 /mnt/my\\040drive ext4 rw 0 0
"""

# Below the root, below a mount, at the later of two mounts at one path, below
# a mount point with a space in it, and beside a mount point.
_MOUNTS_PATHS = ("/tmp/gds", "/dev/shm/x", "/mnt/data", "/mnt/my drive/x", "/mnt/data2")

_ROCM_VERSIONS = ("10.4.0a20261216", "10.4.0a20261215", "10.4.0a2026121")
_PASSED = {"name": "p", "outcome": "passed", "message": ""}
_ONE_GPU = {"name": "g", "outcome": "skipped", "message": "only one GPU detected"}
_OTHER_SKIP = {"name": "s", "outcome": "skipped", "message": "only one GPU"}
_KILLED = ["pytest hung or ran out of time, and was killed"]

_INDEX_FIXTURE = """\
<a href="torch-2.16.0%2Brocm10.4.0a20261216-cp312-cp312-linux_x86_64.whl">x</a>
<a href="torch-2.17.0a0%2Brocm10.4.0a20261215-cp312-cp312-linux_x86_64.whl">x</a>
<a href="torch-2.17.0a0%2Brocm10.4.0a20261216-cp312-cp312-linux_x86_64.whl">x</a>
<a href="torch-2.17.0a0%2Brocm10.4.0a20261216-cp312-cp312-win_amd64.whl">x</a>
<a href="torch-2.17.0a0%2Brocm10.4.0a20261217-cp313-cp313-linux_x86_64.whl">x</a>
<a href="../torch-2.18.0a0%2Brocm10.4.0a20261216-cp312-cp312-linux_x86_64.whl#sha256=0">x</a>
<a href="torchvision-0.30.0-cp312-cp312-linux_x86_64.whl">x</a>
"""


def _deadline_kills_group() -> bool:
    """Whether run_with_deadline kills a hung child that ignores SIGABRT,
    and the grandchild it started, and returns None, all in a few seconds."""
    with tempfile.TemporaryDirectory() as tmp:
        pidfile = Path(tmp) / "grandchild"
        child = (
            "import signal, subprocess, sys, time\n"
            "signal.signal(signal.SIGABRT, signal.SIG_IGN)\n"
            "g = subprocess.Popen(['sleep', '60'])\n"
            "open(sys.argv[1], 'w').write(str(g.pid))\n"
            "time.sleep(60)\n"
        )
        start = time.monotonic()
        code = run_with_deadline(
            [sys.executable, "-c", child, str(pidfile)], 2, grace=2
        )
        elapsed = time.monotonic() - start
        stat = Path(f"/proc/{pidfile.read_text(encoding='utf-8')}/stat")
        # Once killed, it is gone, or a zombie its new parent has yet to reap.
        try:
            alive = stat.read_text(encoding="utf-8").split()[2] != "Z"
        except FileNotFoundError:
            alive = False
    return code is None and elapsed < 10 and not alive


def cmd_selftest(_args: argparse.Namespace) -> int:
    """Check the pure helpers against fixtures."""
    index_versions = torch_versions(_INDEX_FIXTURE, "cp312")
    checks = [
        ("gfx942", gfx_name(90402), "gfx942"),
        ("gfx90a", gfx_name(90010), "gfx90a"),
        ("gfx1201", gfx_name(120001), "gfx1201"),
        (
            "KFD nodes skip CPUs",
            gfx_target_versions(
                ["gfx_target_version 0\n", "x 1\ngfx_target_version 90402\n"]
            ),
            [90402],
        ),
        (
            "index lists this Python's Linux wheels, oldest first",
            index_versions,
            [
                "2.16.0+rocm10.4.0a20261216",
                "2.17.0a0+rocm10.4.0a20261215",
                "2.17.0a0+rocm10.4.0a20261216",
                "2.18.0a0+rocm10.4.0a20261216",
            ],
        ),
        (
            "a pre-release sorts before its release",
            sorted(["2.17.0", "2.17.0rc1", "2.17.0a0", "2.9.1"], key=version_key),
            ["2.9.1", "2.17.0a0", "2.17.0rc1", "2.17.0"],
        ),
        (
            "only the newest torch counts, for a ROCm version matched in full",
            [torch_for_rocm(index_versions, v) for v in _ROCM_VERSIONS],
            ["2.18.0a0+rocm10.4.0a20261216", None, None],
        ),
        (
            "torch commit from version.py",
            torch_commit(f"__version__ = '2.17.0a0'\ngit_version = '{'ab' * 20}'\n"),
            "ab" * 20,
        ),
        ("torch commit missing", torch_commit("git_version = 'Unknown'\n"), None),
        (
            "ROCm variables are dropped",
            without_rocm_env(
                {"LD_LIBRARY_PATH": "/opt/rocm/lib", "ROCM_PATH": "/x", "HOME": "/h"}
            ),
            {"HOME": "/h"},
        ),
        (
            "maps finds libhipfile",
            mapped_paths(_MAPS_FIXTURE, "libhipfile"),
            {"/venv/_rocm_sdk_core/lib/libhipfile.so.0"},
        ),
        (
            "maps strips (deleted)",
            mapped_paths(_MAPS_FIXTURE, "libamdhip64"),
            {"/opt/rocm/core/lib/libamdhip64.so.7"},
        ),
        ("is_under prefix", is_under("/opt/rocm/lib/x.so", "/opt/rocm"), True),
        ("is_under sibling", is_under("/opt/rocm-7.1/lib/x.so", "/opt/rocm"), False),
        ("is_under the root", is_under("/tmp/x", "/"), True),
        (
            "filesystem that holds each path",
            [filesystem_of(_MOUNTS_FIXTURE, path) for path in _MOUNTS_PATHS],
            ["ext4", "tmpfs", "xfs", "ext4", "ext4"],
        ),
        (
            "JUnit worst outcome wins, and a skip counts as a failure",
            {
                c["name"]: (c["outcome"], verdict(c), c["message"])
                for c in junit_cases(_JUNIT_FIXTURE)
            },
            {
                "test_gds_is_available": ("passed", "pass", ""),
                "test_gds_stream_ordered": ("skipped", "fail", _COMPAT_SKIP),
                "test_gds_read_write_tensors": ("failed", "fail", "teardown blew up"),
            },
        ),
        ("verdict of a hardware skip", verdict(_ONE_GPU), "skip"),
        ("judge: all passed", judge([_PASSED], 0), []),
        (
            "judge: nothing collected",
            judge([], 5),
            ["no TestGDS tests were collected", "pytest exited 5"],
        ),
        ("judge: hardware skip allowed", judge([_PASSED, _ONE_GPU], 0), []),
        (
            "judge: allowed skips alone fail",
            judge([_ONE_GPU], 0),
            ["no TestGDS test passed"],
        ),
        (
            "judge: only the exact hardware skip is allowed",
            judge([_PASSED, _OTHER_SKIP], 0),
            ["s was skipped: only one GPU"],
        ),
        ("judge: killed before any result", judge([], None), _KILLED),
        ("judge: crashed", judge([], -11), ["pytest was killed by signal 11"]),
        ("judge: killed reports no exit code", judge([_PASSED], None), _KILLED),
        (
            "deadline: passes the exit code through",
            run_with_deadline([sys.executable, "-c", "raise SystemExit(3)"], 30),
            3,
        ),
        ("deadline: kills a hang and its children", _deadline_kills_group(), True),
        (
            "judge: exit 1 without failure",
            judge([_PASSED], 1),
            ["pytest exited 1 but the JUnit XML records no failure"],
        ),
    ]
    failed = 0
    for label, actual, expected in checks:
        ok = actual == expected
        failed += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
        if not ok:
            print(f"        expected: {expected!r}\n        got:      {actual!r}")
    print(f"{len(checks) - failed}/{len(checks)} passed")
    return 1 if failed else 0


def main() -> int:
    """Parse the command line and run a subcommand."""
    # Start process again without environment variables that could shadow
    # the intended ROCm or PyTorch version.
    if any(var in os.environ for var in ROCM_ENV_VARS):
        sys.stdout.flush()
        os.execve(
            sys.executable,
            [sys.executable, *sys.argv],
            without_rocm_env(dict(os.environ)),
        )

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("selftest").set_defaults(func=cmd_selftest)

    torch = sub.add_parser("install-torch")
    torch.add_argument(
        "--rocm-version",
        help="install the torch built for this ROCm version, e.g. "
        "10.4.0a20261216 (default: the newest torch)",
    )
    torch.add_argument(
        "--gpu-arch",
        action="append",
        help="install device code for this architecture, e.g. gfx942 "
        "(default: this machine's GPUs)",
    )
    torch.add_argument(
        "--index-url", default=TORCH_INDEX_URL, help="the index holding torch"
    )
    torch.add_argument(
        "--extra-index-url",
        action="append",
        help=f"an index holding the ROCm wheels (default: {ROCM_INDEX_URL})",
    )
    torch.set_defaults(func=cmd_install_torch)

    install = sub.add_parser("install-hipfile")
    install.add_argument("lib", help="the libhipfile to install")
    install.set_defaults(func=cmd_install_hipfile)

    fetch = sub.add_parser("fetch-tests")
    fetch.add_argument("dest", help="an empty or new directory for the checkout")
    fetch.set_defaults(func=cmd_fetch_tests)

    run = sub.add_parser("run")
    run.add_argument("--mode", choices=sorted(MODE_ENV), required=True)
    run.add_argument(
        "--hipfile-lib", required=True, help="the libhipfile that was installed"
    )
    run.add_argument(
        "--tmpdir",
        required=True,
        help="a directory on the storage under test; the run does its I/O in "
        "a directory of its own inside it",
    )
    run.add_argument(
        "--pytorch-src", required=True, help="the checkout fetch-tests made"
    )
    run.add_argument(
        "--results-dir", help="where to write the results (default: a new directory)"
    )
    run.add_argument(
        "--forbid-prefix",
        action="append",
        default=[],
        help="fail if torch loads any library from under this directory",
    )
    run.add_argument(
        "--expect-fstype",
        action="append",
        default=[],
        help="fail unless --tmpdir is on a filesystem of this type, e.g. tmpfs",
    )
    run.add_argument(
        "--timeout", type=int, default=600, help="per-test timeout in seconds"
    )
    run.add_argument(
        "--run-timeout",
        type=int,
        default=1200,
        help="seconds the whole pytest run may take before it's killed",
    )
    run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
