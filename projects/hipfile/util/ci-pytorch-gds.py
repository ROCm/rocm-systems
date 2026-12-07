#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# The file name uses hyphens, as STYLEGUIDE.md asks, so it isn't a valid
# Python module name. Nothing imports this script.
# pylint: disable=invalid-name

"""Run PyTorch's TestGDS against a hipFile build swapped into nightly PyTorch.

The hipfile-pytorch-gds-nightly workflow installs TheRock's nightly PyTorch
wheels into a virtual environment, replaces the hipFile library they bundle
with one built from hipFile's develop branch, and runs PyTorch's TestGDS
suite (test/test_cuda.py) on an AIS runner, once with only the fastpath and
once with only the fallback path. Subcommands:

  selftest         Check the pure helpers against fixtures, offline.
  gpu-extras       Print the torch extras (device-gfxNNN,...) for the GPUs
                   KFD reports.
  install-hipfile  Replace the wheel's libhipfile with the given file.
  run              Check that the process really loads the swapped library,
                   fetch the PyTorch tests matching the installed wheel, run
                   TestGDS, and fail unless every test ran and passed. A run
                   that hangs is killed, after printing where it hung.
  notify-failure   Post a failed nightly's job results and each run's errors
                   to the team's Teams channel.

A skipped test counts as a failure, unless its skip message is one of
ALLOWED_SKIPS, which say the runner lacks hardware the test needs (a second
GPU). TestGDS skips itself when PyTorch was built without GDS, or when the
temporary directory's filesystem isn't one it expects to work, so a run that
only skips would otherwise pass every night without testing anything.
"""

import argparse
import hashlib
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
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

PYTORCH_REPO = "https://github.com/pytorch/pytorch.git"
KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")

# The environment each mode runs TestGDS under. HIPFILE_ALLOW_COMPAT_MODE=false
# makes an I/O that can't use the fastpath fail instead of falling back, and
# TestGDS reads it too. HIPFILE_FORCE_COMPAT_MODE=true sends every I/O down
# the fallback path.
MODE_ENV = {
    "fastpath": {"HIPFILE_ALLOW_COMPAT_MODE": "false"},
    "fallback": {"HIPFILE_FORCE_COMPAT_MODE": "true"},
}

# Variables that could point PyTorch or hipFile at a ROCm other than the
# wheel's own.
ROCM_ENV_VARS = ("ROCM_PATH", "ROCM_HOME", "HIP_PATH", "LD_LIBRARY_PATH")

OUTCOME_RANK = {"passed": 0, "skipped": 1, "failed": 2}

# Skip messages that say the runner lacks hardware a test needs, rather than
# that GDS isn't working. Only an exact match is allowed; every other skip
# fails the run.
ALLOWED_SKIPS = frozenset(
    {
        # common_cuda's skip for tests that need two GPUs.
        "only one GPU detected",
    }
)

# The environment variable holding the URL of the Teams workflow that posts
# to the team's channel. Anyone with the URL can post there, so it's a secret.
WEBHOOK_ENV = "HIPFILE_CI_TEAMS_WEBHOOK"
# Teams rejects a message over about 28 KB. These keep a card well under it,
# whatever the runs report; the run page has everything.
MAX_ERRORS_PER_RUN = 10
MAX_ERROR_CHARS = 400
MAX_CARD_BYTES = 24000
RESULTS_PREFIX = "hipfile-pytorch-gds-results-"


# --- pure helpers -----------------------------------------------------------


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


def torch_extras(versions: list[int]) -> str:
    """The torch extras that select device code for these GPUs."""
    return ",".join(sorted({f"device-{gfx_name(v)}" for v in versions}))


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


def mount_fstype(mounts_text: str, path: str) -> str | None:
    """The filesystem type mounted exactly at path, from /proc/<pid>/mounts.

    TestGDS decides what to expect from the filesystem mounted at the
    temporary directory itself, so a directory below a mount point won't do.
    """
    fstype = None
    for line in mounts_text.splitlines():
        fields = line.split()
        # The last mount at a path is the one that's visible.
        if len(fields) >= 3 and fields[1] == path:
            fstype = fields[2]
    return fstype


def is_under(path: str, prefix: str) -> bool:
    """Whether path is prefix or inside it."""
    prefix = prefix.rstrip("/")
    return path == prefix or path.startswith(prefix + "/")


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
        message = "" if detail is None else detail.get("message", "")
        key = (tc.get("classname", ""), tc.get("name", ""))
        case = {"classname": key[0], "name": key[1], "outcome": outcome}
        case["message"] = message
        old = cases.get(key)
        if old is None or OUTCOME_RANK[outcome] > OUTCOME_RANK[old["outcome"]]:
            cases[key] = case
    return list(cases.values())


def judge(cases: list[dict], returncode: int | None) -> list[str]:
    """The reasons a TestGDS run failed; empty if it passed.

    returncode is None when pytest ran out of time and was killed, before it
    wrote its JUnit XML report.
    """
    errors = []
    if returncode is None:
        errors.append("pytest hung or ran out of time, and was killed")
    elif not cases:
        errors.append("no TestGDS tests were collected")
    elif not any(c["outcome"] == "passed" for c in cases):
        errors.append("no TestGDS test passed")
    for case in cases:
        if case["outcome"] == "failed":
            errors.append(f"{case['name']} failed: {case['message']}")
        elif case["outcome"] == "skipped" and case["message"] not in ALLOWED_SKIPS:
            errors.append(f"{case['name']} was skipped: {case['message']}")
    # pytest exits 1 for test failures; anything else (interrupted, internal
    # or usage error, nothing collected) fails the run on its own.
    if returncode is not None and returncode not in (0, 1):
        errors.append(f"pytest exited {returncode}")
    elif returncode == 1 and not any(c["outcome"] == "failed" for c in cases):
        errors.append("pytest exited 1 but the JUnit XML records no failure")
    return errors


def summary_markdown(
    mode: str, info: dict, cases: list[dict], errors: list[str]
) -> str:
    """A job summary for one run."""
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


def clip(text: str, limit: int) -> str:
    """text, cut to at most limit characters, marked if it was cut."""
    return text if len(text) <= limit else text[: limit - 3] + "..."


def failure_card(
    run_url: str, commit: str, needs: dict, results: dict[str, dict | None]
) -> dict:
    """The Teams message, an Adaptive Card, for a failed nightly.

    needs is the workflow's toJSON(needs). results maps each run (results
    artifact) to its result.json, or to None if the run left none.
    """
    facts = [
        {"title": "Run", "value": f"[{run_url}]({run_url})"},
        {"title": "hipFile commit", "value": commit},
    ]
    facts += [
        {"title": job, "value": str(needs[job].get("result", "?"))} for job in needs
    ]
    body: list[dict] = [
        {
            "type": "TextBlock",
            "text": "hipFile PyTorch GDS nightly failed",
            "weight": "Bolder",
            "size": "Medium",
            "color": "Attention",
            "wrap": True,
        },
        {"type": "FactSet", "facts": facts},
    ]
    if not results:
        body.append(
            {
                "type": "TextBlock",
                "text": "No TestGDS run produced results.",
                "wrap": True,
            }
        )
    for name in sorted(results):
        result = results[name]
        errors = [] if result is None else result.get("errors", [])
        if result is None:
            status = "no results"
        else:
            status = "FAILED" if errors else "passed"
        body.append(
            {
                "type": "TextBlock",
                "text": f"{name.removeprefix(RESULTS_PREFIX)}: {status}",
                "weight": "Bolder",
                "spacing": "Medium",
                "wrap": True,
            }
        )
        shown = errors[:MAX_ERRORS_PER_RUN]
        lines = [clip(e, MAX_ERROR_CHARS) for e in shown]
        if len(errors) > len(shown):
            lines.append(f"...and {len(errors) - len(shown)} more; see the run")
        # One TextBlock per error, so that no client has to agree on how a
        # newline inside a TextBlock renders.
        body += [
            {
                "type": "TextBlock",
                "text": f"- {line}",
                "wrap": True,
                "fontType": "Monospace",
                "size": "Small",
                "spacing": "None",
            }
            for line in lines
        ]
    return {
        "type": "message",
        "attachments": [
            {
                "contentType": "application/vnd.microsoft.card.adaptive",
                "content": {
                    "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
                    "type": "AdaptiveCard",
                    "version": "1.4",
                    "msteams": {"width": "Full"},
                    "body": body,
                },
            }
        ],
    }


# --- side effects -----------------------------------------------------------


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
    # A core of a hung torch process is gigabytes, and it would land in a
    # container that's thrown away. The child inherits this limit.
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


def cmd_gpu_extras(_args: argparse.Namespace) -> int:
    """Print the torch extras for the GPUs on this machine."""
    nodes = sorted(KFD_NODES.glob("*/properties"))
    texts = [p.read_text(encoding="utf-8") for p in nodes]
    versions = gfx_target_versions(texts)
    if not versions:
        print(f"error: no GPUs found under {KFD_NODES}", file=sys.stderr)
        return 1
    print(torch_extras(versions))
    return 0


def bundled_hipfile() -> Path:
    """The libhipfile the ROCm wheels provide, the one PyTorch preloads."""
    import rocm_sdk  # pylint: disable=import-outside-toplevel,import-error

    paths = rocm_sdk.find_libraries("hipfile")
    if len(paths) != 1:
        raise RuntimeError(f"expected one bundled libhipfile, found {paths}")
    return Path(paths[0])


def cmd_install_hipfile(args: argparse.Namespace) -> int:
    """Replace the wheel's libhipfile with args.lib."""
    target = bundled_hipfile()
    print(f"bundled libhipfile: {target} (sha256 {sha256(target)})")
    # Write a new file and rename it over the old one, rather than writing
    # into the old one: uv installs packages as hard links into its cache, so
    # writing through the link would change the cached wheel as well.
    staging = target.with_name(target.name + ".hipfile-ci")
    shutil.copyfile(args.lib, staging)
    staging.chmod(0o755)
    os.replace(staging, target)
    print(f"replaced with {args.lib} (sha256 {sha256(target)})")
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
    if sha256(Path(loaded)) != expected_sha:
        raise RuntimeError(
            f"the libhipfile torch loaded ({loaded}) isn't the swapped-in build"
        )

    every = {os.path.realpath(p) for p in mapped_paths(maps, "")}
    leaked = sorted(p for p in every for x in forbidden_prefixes if is_under(p, x))
    if leaked:
        raise RuntimeError(f"torch loaded libraries from outside the wheels: {leaked}")

    return {
        "torch": torch.__version__,
        "torch commit": torch.version.git_version,
        "HIP (wheel)": torch.version.hip,
        "GPU": torch.cuda.get_device_properties(0).gcnArchName,
        "libhipfile": loaded,
        "libhipfile sha256": expected_sha,
    }


def fetch_pytorch_tests(commit: str, dest: Path) -> None:
    """Sparse-checkout PyTorch's test/ directory at commit into dest."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"torch.version.git_version isn't a commit: {commit!r}")
    dest.mkdir(parents=True, exist_ok=True)
    for cmd in (
        ["git", "init", "-q"],
        ["git", "remote", "add", "origin", PYTORCH_REPO],
        ["git", "sparse-checkout", "set", "test/"],
        ["git", "fetch", "-q", "--depth=1", "--filter=blob:none", "origin", commit],
        ["git", "checkout", "-q", "FETCH_HEAD"],
    ):
        subprocess.run(cmd, cwd=dest, check=True)


def run_pytest(
    args: argparse.Namespace, pytorch_src: Path, junit_xml: Path
) -> int | None:
    """Run TestGDS under pytest in args.mode, and return pytest's exit code.

    None means pytest ran past args.run_timeout and was killed.
    """
    env = dict(os.environ)
    env.update(MODE_ENV[args.mode])
    env["TMPDIR"] = args.tmpdir
    env["PYTHONPATH"] = str(pytorch_src / "test")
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
        # PyTorch's conftest otherwise leaves skipped tests out of the JUnit
        # report, and a skip has to fail this run.
        "-p",
        "no:prune_skips_plugin",
    ]
    print("+ " + " ".join(cmd), flush=True)
    return run_with_deadline(cmd, args.run_timeout, cwd=pytorch_src, env=env)


def run_info(args: argparse.Namespace) -> dict:
    """What the summary reports about the run before torch is imported."""
    mounts = Path("/proc/self/mounts").read_text(encoding="utf-8")
    info = {"mode": args.mode, "TMPDIR": args.tmpdir}
    info["pytest time limit"] = f"{args.run_timeout} s"
    info["filesystem"] = mount_fstype(mounts, args.tmpdir) or "(not a mount point)"
    return info


def cmd_run(args: argparse.Namespace) -> int:
    """Run TestGDS in one mode and judge the result."""
    results = Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    for var in ROCM_ENV_VARS:
        os.environ.pop(var, None)

    info = run_info(args)
    cases: list[dict] = []
    try:
        if info["filesystem"] == "(not a mount point)":
            raise RuntimeError(f"{args.tmpdir} isn't a mount point")
        lib_sha = sha256(Path(args.hipfile_lib))
        info.update(check_loaded_hipfile(lib_sha, args.forbid_prefix))
        pytorch_src = Path(args.pytorch_src)
        fetch_pytorch_tests(info["torch commit"], pytorch_src)
        junit_xml = results / "testgds.xml"
        returncode = run_pytest(args, pytorch_src, junit_xml)
        if junit_xml.exists():
            cases = junit_cases(junit_xml.read_text(encoding="utf-8"))
        errors = judge(cases, returncode)
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
        errors = [f"setup failed: {e}"]

    summary = summary_markdown(args.mode, info, cases, errors)
    (results / "summary.md").write_text(summary, encoding="utf-8")
    # For notify-failure.
    result = {"mode": args.mode, "info": info, "cases": cases, "errors": errors}
    (results / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(summary)
    return 1 if errors else 0


def post_json(url: str, payload: dict, attempts: int = 3) -> None:
    """POST payload to url as JSON, retrying a few times; raise if it fails.

    The URL is a secret, so no message here includes it.
    """
    data = json.dumps(payload).encode("utf-8")
    error = "no attempt made"
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                print(f"Teams accepted the message (HTTP {response.status})")
                return
        except urllib.error.HTTPError as e:
            # A 4xx won't go away by retrying: a bad card, or a dead workflow.
            if e.code < 500:
                raise RuntimeError(
                    f"Teams rejected the message: HTTP {e.code}"
                ) from None
            error = f"HTTP {e.code}"
        except (urllib.error.URLError, OSError) as e:
            error = str(getattr(e, "reason", e))
        print(f"attempt {attempt}/{attempts} failed: {error}", file=sys.stderr)
        if attempt < attempts:
            time.sleep(10)
    raise RuntimeError(f"couldn't post to Teams: {error}")


def cmd_notify_failure(args: argparse.Namespace) -> int:
    """Post the results of a failed nightly to Teams."""
    needs = json.loads(args.needs_json)
    results: dict[str, dict | None] = {}
    results_dir = Path(args.results_dir)
    if results_dir.is_dir():
        for run in sorted(p for p in results_dir.iterdir() if p.is_dir()):
            path = run / "result.json"
            results[run.name] = (
                json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            )
    card = failure_card(args.run_url, args.commit, needs, results)
    if args.dry_run:
        print(json.dumps(card, indent=2))
        return 0

    # Unlike RCCL's, a message that doesn't get through fails the job, so a
    # nightly failure can't go unreported without the run showing it.
    url = os.environ.get(WEBHOOK_ENV, "")
    if not url:
        print(
            f"error: {WEBHOOK_ENV} isn't set. Add the URL of the Teams workflow "
            "as a repository secret of that name.",
            file=sys.stderr,
        )
        return 1
    try:
        post_json(url, card)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


# --- self-test --------------------------------------------------------------

_JUNIT_FIXTURE = """<?xml version="1.0"?>
<testsuites><testsuite name="pytest">
<testcase classname="test_cuda.TestGDS" name="test_gds_is_available"/>
<testcase classname="test_cuda.TestGDS" name="test_gds_stream_ordered">
  <skipped message="hipFile requires compat mode on this filesystem"/>
</testcase>
<testcase classname="test_cuda.TestGDS" name="test_gds_read_write_tensors"/>
<testcase classname="test_cuda.TestGDS" name="test_gds_read_write_tensors">
  <error message="teardown blew up"/>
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
    checks = [
        ("gfx942", gfx_name(90402), "gfx942"),
        ("gfx90a", gfx_name(90010), "gfx90a"),
        ("gfx950", gfx_name(90500), "gfx950"),
        ("gfx1100", gfx_name(110000), "gfx1100"),
        ("gfx1201", gfx_name(120001), "gfx1201"),
        (
            "KFD nodes skip CPUs",
            gfx_target_versions(
                ["gfx_target_version 0\n", "x 1\ngfx_target_version 90402\n"]
            ),
            [90402],
        ),
        (
            "extras dedupe and sort",
            torch_extras([90500, 90402, 90402]),
            "device-gfx942,device-gfx950",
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
        (
            "mount type at exact path",
            mount_fstype(
                "/dev/a / overlay rw 0 0\n/dev/b /mnt/gds ext4 rw 0 0\n", "/mnt/gds"
            ),
            "ext4",
        ),
        (
            "mount type below a mount",
            mount_fstype("/dev/b /mnt/gds ext4 rw 0 0\n", "/mnt/gds/x"),
            None,
        ),
        ("is_under prefix", is_under("/opt/rocm/lib/x.so", "/opt/rocm"), True),
        ("is_under sibling", is_under("/opt/rocm-7.1/lib/x.so", "/opt/rocm"), False),
        (
            "JUnit worst outcome wins",
            {c["name"]: c["outcome"] for c in junit_cases(_JUNIT_FIXTURE)},
            {
                "test_gds_is_available": "passed",
                "test_gds_stream_ordered": "skipped",
                "test_gds_read_write_tensors": "failed",
            },
        ),
        ("judge: all passed", judge([{"name": "a", "outcome": "passed"}], 0), []),
        (
            "judge: nothing collected",
            judge([], 5),
            ["no TestGDS tests were collected", "pytest exited 5"],
        ),
        (
            "judge: skip fails",
            judge(
                [
                    {"name": "p", "outcome": "passed"},
                    {"name": "a", "outcome": "skipped", "message": "m"},
                ],
                0,
            ),
            ["a was skipped: m"],
        ),
        (
            "judge: allowed skips alone fail",
            judge(
                [
                    {
                        "name": "b",
                        "outcome": "skipped",
                        "message": "only one GPU detected",
                    }
                ],
                0,
            ),
            ["no TestGDS test passed"],
        ),
        (
            "judge: hardware skip allowed",
            judge(
                [
                    {"name": "a", "outcome": "passed"},
                    {
                        "name": "b",
                        "outcome": "skipped",
                        "message": "only one GPU detected",
                    },
                ],
                0,
            ),
            [],
        ),
        (
            "judge: only exact hardware skip allowed",
            judge(
                [
                    {"name": "p", "outcome": "passed"},
                    {"name": "a", "outcome": "skipped", "message": "only one GPU"},
                ],
                0,
            ),
            ["a was skipped: only one GPU"],
        ),
        (
            "judge: killed before any result",
            judge([], None),
            ["pytest hung or ran out of time, and was killed"],
        ),
        (
            "judge: killed reports no exit code",
            judge([{"name": "a", "outcome": "passed"}], None),
            ["pytest hung or ran out of time, and was killed"],
        ),
        (
            "deadline: passes the exit code through",
            run_with_deadline([sys.executable, "-c", "raise SystemExit(3)"], 30),
            3,
        ),
        ("deadline: kills a hang and its children", _deadline_kills_group(), True),
        (
            "judge: exit 1 without failure",
            judge([{"name": "a", "outcome": "passed"}], 1),
            ["pytest exited 1 but the JUnit XML records no failure"],
        ),
        (
            "card lists jobs and each run's errors",
            [
                b.get("text") or b.get("facts")
                for b in failure_card(
                    "https://run",
                    "abc123",
                    {
                        "Precheck": {"result": "success"},
                        "pytorch_gds": {"result": "failure"},
                    },
                    {
                        RESULTS_PREFIX + "fastpath-ext4": {"errors": ["a failed: x"]},
                        RESULTS_PREFIX + "fallback-tmpfs": {"errors": []},
                        RESULTS_PREFIX + "lost": None,
                    },
                )["attachments"][0]["content"]["body"]
            ],
            [
                "hipFile PyTorch GDS nightly failed",
                [
                    {"title": "Run", "value": "[https://run](https://run)"},
                    {"title": "hipFile commit", "value": "abc123"},
                    {"title": "Precheck", "value": "success"},
                    {"title": "pytorch_gds", "value": "failure"},
                ],
                "fallback-tmpfs: passed",
                "fastpath-ext4: FAILED",
                "- a failed: x",
                "lost: no results",
            ],
        ),
        (
            "card without results says so",
            failure_card("u", "c", {"build_hipfile": {"result": "failure"}}, {})[
                "attachments"
            ][0]["content"]["body"][-1]["text"],
            "No TestGDS run produced results.",
        ),
        (
            "card caps errors per run",
            [
                b["text"]
                for b in failure_card(
                    "u", "c", {}, {"r": {"errors": [str(i) for i in range(12)]}}
                )["attachments"][0]["content"]["body"][-2:]
            ],
            ["- 9", "- ...and 2 more; see the run"],
        ),
        (
            "worst-case card fits in a Teams message",
            len(
                json.dumps(
                    failure_card(
                        "https://github.com/ROCm/rocm-systems/actions/runs/1" * 2,
                        "0" * 40,
                        {j: {"result": "failure"} for j in ("a", "b", "c")},
                        {f"run{i}": {"errors": ["x" * 5000] * 50} for i in range(4)},
                    )
                ).encode("utf-8")
            )
            < MAX_CARD_BYTES,
            True,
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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("selftest").set_defaults(func=cmd_selftest)
    sub.add_parser("gpu-extras").set_defaults(func=cmd_gpu_extras)

    install = sub.add_parser("install-hipfile")
    install.add_argument("lib", help="libhipfile.so.0 to install")
    install.set_defaults(func=cmd_install_hipfile)

    run = sub.add_parser("run")
    run.add_argument("--mode", choices=sorted(MODE_ENV), required=True)
    run.add_argument(
        "--hipfile-lib", required=True, help="the libhipfile that was installed"
    )
    run.add_argument(
        "--tmpdir", required=True, help="a mount point on the storage under test"
    )
    run.add_argument(
        "--pytorch-src", required=True, help="where to check out PyTorch's tests"
    )
    run.add_argument("--results-dir", required=True)
    run.add_argument(
        "--forbid-prefix",
        action="append",
        default=[],
        help="fail if torch loads any library from under this directory",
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

    notify = sub.add_parser("notify-failure")
    notify.add_argument("--run-url", required=True)
    notify.add_argument("--commit", required=True)
    notify.add_argument(
        "--needs-json", required=True, help="the workflow's toJSON(needs)"
    )
    notify.add_argument(
        "--results-dir",
        required=True,
        help="a directory of downloaded results artifacts, one per run",
    )
    notify.add_argument(
        "--dry-run", action="store_true", help="print the message; don't post it"
    )
    notify.set_defaults(func=cmd_notify_failure)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
