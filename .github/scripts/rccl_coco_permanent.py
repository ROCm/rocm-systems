#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Decide whether a coco job uses the permanent coco install on its cluster.

The install exists on Ruby and OCI only, and only PR runs (mode "pr") use it.
Scheduled runs and TheRock (mode "run") never do.

Layout of an install root (the same on both clusters)::

    <root>/current -> releases/<sha>
    <root>/releases/<sha>/COMMIT   the 40-hex commit of the install
    <root>/releases/<sha>/venv     the virtual environment
    <root>/releases/<sha>/tRCCL    the checkout the venv is installed from
    <root>/releases/<sha>/tRCCL/.env   a link to <root>/env, the cluster .env

An install is usable when COMMIT holds a sha, `venv/bin/coco --help` exits 0,
tRCCL is a directory, tRCCL/.env is a readable file, the HEAD of tRCCL is
COMMIT, and `git status --porcelain` in tRCCL is empty. Anything else counts as
"no install". The git checks catch accidents and naive tampering. They do not
stop a determined attacker who runs as the same user.

See projects/rccl/docs/dev/coco-permanent-install.md.

Selection rule (one rule, no switch):

* No usable install on the host: the job checks out and installs coco. A job
  with no GitHub App id (a fork run) cannot do that, so it fails with one
  clear message.
* The job knows its coco commit (coco_ref is a full sha): use the install only
  when its COMMIT is the same, else fall back.
* The job cannot know it (a fork run: coco_ref is "permanent"): use the
  install. A job with an App id but a coco_ref that is not a sha, such as a
  branch name, falls back.

To switch a cluster off, remove <root>/current on its host.

Risk: PR runs that use the install run as the runner user that owns it. Code
under test can write to the install. A later run that uses the install has the
database URL and the Hugging Face token in its environment. A separate runner
user for fork runs is the structural fix.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from ci_utils import set_github_output
from rccl_resolve_coco_run import FULL_SHA, PERMANENT_COCO_REF

# Runner label to install root. Add a cluster here to give it an install. A
# label that is not listed always falls back to the checkout and install.
INSTALL_ROOTS: Mapping[str, str] = {
    "ruby-linux-slurm-scale-runner": "/apps/rccl-ci/coco",
    "oci-linux-slurm-scale-runner": "/shared_inference/rccl-ci/coco",
}

# Only the PR gate uses the install.
PERMANENT_MODE = "pr"

# The action a person takes when a cluster has no usable install.
NO_INSTALL_ACTION = (
    "Ask a member of @ROCm/rccl-leads to install coco on this cluster, then re-run the failed "
    "jobs. See projects/rccl/docs/dev/coco-permanent-install.md"
)


@dataclass(frozen=True)
class Decision:
    use: bool
    reason: str
    coco_dir: str = ""
    coco_venv: str = ""
    commit: str = ""
    # Set when the job must stop: the message is printed as an error.
    error: str = ""


def _fail(message: str) -> Decision:
    return Decision(use=False, reason=message, error=message)


def git_state(checkout: Path) -> tuple[str, str]:
    """The HEAD commit and the ``git status --porcelain`` text of *checkout*."""
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", os.fspath(checkout), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
            env=env,
        ).stdout.rstrip("\n")

    return git("rev-parse", "HEAD").strip().lower(), git("status", "--porcelain")


COCO_HELP_TIMEOUT_SECONDS = 60


def coco_runs(coco: Path) -> bool:
    """True when ``<coco> --help`` exits 0, so a broken venv is not used."""
    try:
        return (
            subprocess.run(
                [os.fspath(coco), "--help"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=COCO_HELP_TIMEOUT_SECONDS,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                check=False,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def read_install(root: Path) -> tuple[Decision | None, str]:
    """Read ``<root>/current``: a usable install as a Decision, else ``(None, why)``.

    The release directory is resolved once here, so a job keeps its paths
    when an update flips ``current`` while the job runs.
    """
    current = root / "current"
    try:
        if not current.exists():
            return None, f"no {current} on this host"
        release = current.resolve()
        commit = (release / "COMMIT").read_text(encoding="utf-8").strip().lower()
        if not FULL_SHA.fullmatch(commit):
            return None, f"{release / 'COMMIT'} does not hold a 40-hex commit"
        coco = release / "venv" / "bin" / "coco"
        if not os.access(coco, os.X_OK):
            return None, f"{coco} is not executable"
        if not (release / "tRCCL").is_dir():
            return None, f"{release / 'tRCCL'} is not a directory"
        env_file = release / "tRCCL" / ".env"
        if not (env_file.is_file() and os.access(env_file, os.R_OK)):
            return None, f"{env_file} is not a readable file"
        head, dirty = git_state(release / "tRCCL")
    except OSError as exc:
        return None, f"cannot read the install under {root}: {exc.strerror}"
    except (subprocess.SubprocessError, ValueError) as exc:
        return None, f"cannot check the git state of {release / 'tRCCL'}: {exc}"
    if head != commit:
        return None, f"{release / 'tRCCL'} is at {head}, not at {commit}"
    if dirty:
        return None, f"{release / 'tRCCL'} has changes (git status is not empty)"
    if not coco_runs(coco):
        return None, f"{coco} --help does not exit 0"
    return (
        Decision(
            use=True,
            reason="",
            coco_dir=os.fspath(release),
            coco_venv=os.fspath(release / "venv"),
            commit=commit,
        ),
        "",
    )


def decide(
    *,
    mode: str,
    runs_on: str,
    coco_ref: str,
    has_app: bool,
    roots: Mapping[str, str] = INSTALL_ROOTS,
) -> Decision:
    """Choose between the permanent install and the fresh checkout and install."""
    if mode != PERMANENT_MODE:
        return Decision(use=False, reason=f"mode {mode!r} never uses the install")
    root = roots.get(runs_on)
    install, why = (
        read_install(Path(root))
        if root
        else (None, f"runner label {runs_on!r} has no permanent install root")
    )
    sha = coco_ref.lower() if FULL_SHA.fullmatch(coco_ref.lower()) else ""

    if install is None:
        reason = why
    elif sha:
        if sha == install.commit:
            return replace(install, reason="coco_ref matches the installed commit")
        reason = f"coco_ref {sha} differs from the installed commit {install.commit}"
    elif has_app:
        reason = f"coco_ref {coco_ref!r} is not a commit and cannot be compared"
    else:
        return replace(
            install, reason="no coco commit to compare; using the installed one"
        )
    # From here the job would check out the harness, which needs the App id.
    if not has_app:
        return _fail(
            "This run has no GitHub App credentials, so it cannot check out coco, "
            f"and this cluster has no permanent coco install to use ({reason}). "
            f"{NO_INSTALL_ACTION}"
        )
    if coco_ref == PERMANENT_COCO_REF:
        return _fail(
            f"coco_ref is {PERMANENT_COCO_REF!r}, which names no commit to check out, "
            f"and no permanent install is used: {reason}."
        )
    return Decision(use=False, reason=reason)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", required=True)
    parser.add_argument("--runs-on", required=True)
    parser.add_argument("--coco-ref", default="")
    parser.add_argument("--has-app", choices=("true", "false"), required=True)
    args = parser.parse_args()

    decision = decide(
        mode=args.mode,
        runs_on=args.runs_on,
        coco_ref=args.coco_ref,
        has_app=args.has_app == "true",
    )
    if decision.error:
        print(f"::error::{decision.error}")
        raise SystemExit(1)
    print(
        f"Permanent coco install: {'used' if decision.use else 'not used'}"
        f" ({decision.reason or 'selected'})."
    )
    set_github_output(
        {
            "use": "true" if decision.use else "false",
            "coco_dir": decision.coco_dir,
            "coco_venv": decision.coco_venv,
            "commit": decision.commit,
        }
    )


if __name__ == "__main__":
    main()
