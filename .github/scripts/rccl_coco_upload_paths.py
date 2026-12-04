#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Print upload-artifact ``path`` lines leaving out older harness logs and attempts.

A scheduled coco job reuses one stage_dir every run. Each run adds a
``harness_<time>.log``, and each serving test a fresh ``attempt-*`` directory
beside its log, and nothing prunes either, so uploading them all would carry
every run so far. The lines printed here, added after the upload step's other
``path`` lines, exclude every harness log and every attempt directory under
``logs/``, then add back each one whose mtime is after the launch stamp: this
run's, retries included. So those lines number one run's however long the
stage_dir has lived. Everything else is uploaded as before (coco names nothing
else ``attempt-*``).

The stamp is the job's ``LAUNCH_STAMP``, touched as the job starts. Runs of one
job wait for each other in this repo's workflows, so the stamp falls between the
previous run's files and this run's, with the end of one run and the checkout
and install of the next between them; clock skew between the runner and the
stage_dir's file server smaller than that cannot move a file across it. A file
an overlapping run changes after the stamp (say, a cancelled run's cluster job
still writing) is added too: the lines can take more than this run's, never less.

A test this run does not rerun keeps its earlier log, which is uploaded without
that log's attempt: one reused (every scheduled job with serving tests sets
``run_existing``, so none is), blocked by a failed build, or cut off by the job's
timeout.

A missing stamp, a directory the walk cannot read, or a path a line cannot carry
literally raises before anything is written, and the upload then takes all of
them as before. In GitHub Actions the lines are also the step output ``paths``.

Usage: rccl_coco_upload_paths.py <stage_dir> <launch stamp>
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

ATTEMPT_PREFIX = "attempt-"
HARNESS_LOGS = "harness_*.log"
OUTPUT = "paths"
# Every line holds a "/", so none can end the output early.
DELIMITER = "EOF"


def glob_literal(path: Path) -> str:
    """*path* as an @actions/glob pattern line that matches only itself.

    Raises ValueError for a path no line can carry: a backslash (a pattern
    escape), a line break, or whitespace at either end (lines are trimmed).
    """
    text = os.fspath(path)
    if any(char in text for char in "\\\r\n") or text != text.strip():
        raise ValueError(f"{text!r} cannot be an upload path line")
    return re.sub(r"([*?\[])", r"[\1]", text)


def attempt_dirs(logs: Path) -> list[Path]:
    """Every attempt directory under *logs*, without walking into any of them.

    Raises the OSError of a directory the walk cannot read.
    """

    def unreadable(error: OSError) -> None:
        raise error

    found = []
    for root, dirs, _files in os.walk(logs, onerror=unreadable):
        found.extend(
            Path(root) / name for name in dirs if name.startswith(ATTEMPT_PREFIX)
        )
        dirs[:] = [name for name in dirs if not name.startswith(ATTEMPT_PREFIX)]
    return found


def newer(paths: list[Path], since: float) -> list[str]:
    """The pattern lines of the *paths* last changed after *since*, sorted."""
    return sorted(glob_literal(path) for path in paths if path.stat().st_mtime > since)


def upload_paths(stage: Path, stamp: Path) -> list[str]:
    """The ``path`` lines for *stage*, or none when there is no stage_dir."""
    if not stage.is_dir():
        return []
    since = stamp.stat().st_mtime
    lines = [
        f"!{glob_literal(stage)}/{HARNESS_LOGS}",
        *newer(list(stage.glob(HARNESS_LOGS)), since),
    ]
    logs = stage / "logs"
    if logs.is_dir():
        lines += [
            f"!{glob_literal(logs)}/**/{ATTEMPT_PREFIX}*/**",
            *newer(attempt_dirs(logs), since),
        ]
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", type=Path, help="the job's stage_dir")
    parser.add_argument("stamp", type=Path, help="a file touched as the job started")
    args = parser.parse_args(argv)
    lines = upload_paths(args.stage, args.stamp)
    for line in lines:
        print(line)
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        block = [f"{OUTPUT}<<{DELIMITER}", *lines, DELIMITER]
        with open(output, "a", encoding="utf-8") as file:
            file.write("".join(f"{line}\n" for line in block))


if __name__ == "__main__":
    main()
