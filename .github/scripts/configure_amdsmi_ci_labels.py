#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Create the AMDSMI CI labels that amdsmi_ci_plan.py reads. Run it locally, with gh logged in.

    python3 configure_amdsmi_ci_labels.py --repo ROCm/rocm-systems --list
    python3 configure_amdsmi_ci_labels.py --repo ROCm/rocm-systems --create --dry-run
    python3 configure_amdsmi_ci_labels.py --repo ROCm/rocm-systems --create [--force]

The ci:amdsmi-<gfx> labels come from the gfx targets of .github/amdsmi-ci/ci_matrix.json. Creating
a label needs triage access to the repository. Like TheRock's configure_ci_labels.py, this is for
local use only; nothing in CI runs it.
"""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import List, NamedTuple

SCRIPTS = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("amdsmi_ci_plan", SCRIPTS / "amdsmi_ci_plan.py")
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)

COLOR_GENERAL = "FFFF00"  # yellow, like TheRock's ci: behaviour labels
COLOR_GFX = "5A4D41"  # brown, like TheRock's ci:gfx labels


class Label(NamedTuple):
    name: str
    color: str
    description: str


def labels() -> List[Label]:
    matrix = json.loads(plan.MATRIX_FILE.read_text(encoding="utf-8"))
    result = [
        Label(plan.FULL_MATRIX_LABEL, COLOR_GENERAL, "AMDSMI CI: run every distro on every gfx target"),
        Label(plan.EXACTLY_LABEL, COLOR_GENERAL, "AMDSMI CI: run only the gfx targets named by ci:amdsmi-<gfx> labels"),
    ]
    for gfx in matrix["gfx_targets"]:
        result.append(
            Label(plan.LABEL_PREFIX + gfx, COLOR_GFX, f"AMDSMI CI: also run {gfx}")
        )
    return result


def gh(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=False)


def repo_labels(repo: str) -> dict:
    done = gh("label", "list", "--repo", repo, "--limit", "1000", "--json", "name,color,description")
    if done.returncode != 0:
        sys.exit(f"gh label list failed: {done.stderr}")
    return {item["name"]: item for item in json.loads(done.stdout)}


def list_labels(repo: str) -> None:
    existing = repo_labels(repo)
    for label in labels():
        print(f"  [{'exists' if label.name in existing else 'MISSING'}] {label.name}")


def create_labels(repo: str, dry_run: bool, force: bool) -> None:
    existing = repo_labels(repo)
    for label in labels():
        have = existing.get(label.name)
        if have and not force:
            print(f"  exists: {label.name}")
            continue
        verb = "edit" if have else "create"
        args = ["label", verb, label.name, "--repo", repo, "--color", label.color, "--description", label.description]
        if dry_run:
            print(f"  [DRY RUN] would {verb}: {label.name}")
            continue
        done = gh(*args)
        print(f"  {verb}d: {label.name}" if done.returncode == 0 else f"  FAILED {label.name}: {done.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="OWNER/REPO, for example ROCm/rocm-systems")
    parser.add_argument("--dry-run", action="store_true", help="show what --create would do")
    parser.add_argument("--force", action="store_true", help="with --create: update existing labels")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="show which labels exist")
    action.add_argument("--create", action="store_true", help="create the missing labels")
    args = parser.parse_args()
    if "/" not in args.repo:
        sys.exit(f"--repo must be OWNER/REPO, got: {args.repo}")
    if args.list:
        list_labels(args.repo)
    else:
        create_labels(args.repo, args.dry_run, args.force)


if __name__ == "__main__":
    main()
