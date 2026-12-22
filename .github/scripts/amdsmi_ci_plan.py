#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Plan AMDSMI CI: which distro x gfx jobs run, from the trigger and the pull request's labels.

Modelled on TheRock's multi-arch CI: .github/amdsmi-ci/ci_matrix.json lists the gfx targets, and
labels on the pull request change what runs. Reads the environment (set by the workflow, so label
names never reach a shell; PR_LABELS is a JSON list) and writes the GitHub outputs `matrix` and
`has_jobs`.

Which jobs run:
  pull_request, push   the gfx targets with presubmit_distros, each on those distros
  workflow_dispatch    the gfx_targets input (comma-separated), else the same as a pull request;
                       the shape input "full" runs every distro on each target

Pull request labels (create them with configure_amdsmi_ci_labels.py):
  ci:amdsmi-<gfx>          also run that gfx target (on its label_distros)
  ci:amdsmi-full-matrix    every distro on every gfx target
  ci:amdsmi-exactly        only the targets named by ci:amdsmi-<gfx> labels, not the defaults
  ci:skip                  run nothing

The pull request is re-planned when a label changes. A change to a label that does not start with
"ci:" plans nothing, so it does not replace the run that is going.
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

MATRIX_FILE = Path(__file__).resolve().parent.parent / "amdsmi-ci" / "ci_matrix.json"
LABEL_PREFIX = "ci:amdsmi-"
FULL_MATRIX_LABEL = LABEL_PREFIX + "full-matrix"
EXACTLY_LABEL = LABEL_PREFIX + "exactly"
SKIP_LABEL = "ci:skip"
FALLBACK_SHARED_LABEL = "lstt-ci-runner"


def split_list(text: str) -> List[str]:
    return [part.strip() for part in text.replace("\n", ",").split(",") if part.strip()]


def plan(
    matrix: dict,
    event: str,
    labels: List[str],
    label_event: str = "",
    dispatch_gfx: str = "",
    dispatch_shape: str = "presubmit",
    runner_type: str = "",
) -> dict:
    """The jobs to run: {"jobs": [{os, gfx, ...}], "reason": why there are none, if so}."""
    targets: Dict[str, dict] = matrix["gfx_targets"]
    distros: Dict[str, dict] = matrix["distros"]

    if label_event and not label_event.startswith("ci:"):
        return {"jobs": [], "reason": f"label '{label_event}' does not change CI"}
    if SKIP_LABEL in labels:
        return {"jobs": [], "reason": f"{SKIP_LABEL} label"}

    full = FULL_MATRIX_LABEL in labels or dispatch_shape == "full"
    if event == "workflow_dispatch" and dispatch_gfx.strip():
        requested = split_list(dispatch_gfx)
        unknown = [g for g in requested if g not in targets]
        if unknown:
            raise ValueError(f"unknown gfx target(s) {unknown}; known: {sorted(targets)}")
        defaults: List[str] = []
        extra = requested
    else:
        extra = [g for g in targets if LABEL_PREFIX + g in labels]
        defaults = [] if EXACTLY_LABEL in labels else [g for g, t in targets.items() if t.get("presubmit_distros")]
        if full and EXACTLY_LABEL not in labels:
            # The full matrix is every target, not only the default ones.
            defaults = list(targets)

    jobs = []
    for gfx in targets:
        if gfx not in defaults and gfx not in extra:
            continue
        info = targets[gfx]
        wanted = set()
        if full:
            wanted.update(distros)
        else:
            if gfx in defaults:
                wanted.update(info.get("presubmit_distros", []))
            if gfx in extra:
                wanted.update(info.get("label_distros", []))
        shared = (runner_type or FALLBACK_SHARED_LABEL) if info.get("shared_label") else FALLBACK_SHARED_LABEL
        for name in distros:  # keep the distro order of the file
            if name in wanted:
                job = {"os": name, "gfx": gfx, "shared_label": shared}
                job.update(distros[name])
                jobs.append(job)
    return {"jobs": jobs, "reason": "" if jobs else "no gfx target selected"}


def write_outputs(result: dict) -> None:
    matrix = json.dumps({"include": result["jobs"]}, separators=(",", ":"))
    lines = [f"matrix={matrix}", f"has_jobs={'true' if result['jobs'] else 'false'}"]
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    else:
        print("\n".join(lines))


def write_summary(result: dict) -> None:
    rows = ["### AMDSMI CI plan", ""]
    if not result["jobs"]:
        rows.append(f"No jobs: {result['reason']}.")
    else:
        rows += ["| gfx | distros |", "|---|---|"]
        by_gfx: Dict[str, List[str]] = {}
        for job in result["jobs"]:
            by_gfx.setdefault(job["gfx"], []).append(job["os"])
        rows += [f"| {gfx} | {', '.join(names)} |" for gfx, names in by_gfx.items()]
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    text = "\n".join(rows) + "\n"
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text)
    print(text)


def main(argv: Optional[List[str]] = None) -> int:
    env = os.environ
    matrix = json.loads(MATRIX_FILE.read_text(encoding="utf-8"))
    try:
        result = plan(
            matrix,
            event=env.get("EVENT_NAME", ""),
            labels=json.loads(env.get("PR_LABELS") or "[]"),
            label_event=env.get("LABEL_EVENT_NAME", ""),
            dispatch_gfx=env.get("DISPATCH_GFX", ""),
            dispatch_shape=env.get("DISPATCH_SHAPE", "") or "presubmit",
            runner_type=env.get("RUNNER_TYPE", ""),
        )
    except ValueError as exc:
        print(f"::error::{exc}")
        return 1
    write_outputs(result)
    write_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
