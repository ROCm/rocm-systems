#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Say in the job summary that a coco PR run did not write its results to the store.

coco logs one of two warnings when the web server refuses a result write or
cannot be reached, or when the store is turned off mid-run. The run goes on.
A database that is down at start-up logs no such warning yet, so this step does
not see that case; it will once coco logs the same "not written" warning there.
This step reads the console logs given as arguments and takes the reason of each
warning it finds. Rich wraps the console log at 80 columns,
so the reason can run over several lines: the lines after the first start with
spaces, and this script joins them. If it finds any warning, it adds one line to
the job summary and one warning annotation. If it finds none, it writes nothing.

The line gives no ``coco ingest`` command. A ``coco pr`` tree is never ingested
offline: the stacks of the PR exist only in memory while the job runs, so only
a re-run of the job stores the results.

The step never fails the job: the workflow ends it with ``|| true``.

Environment: GITHUB_STEP_SUMMARY.
"""

from __future__ import annotations

import os
import sys

# The start of each text is pinned by a test in the coco repository.
WARNING_TEXTS = (
    "Results are not written to the server",
    "Results are no longer written to the store",
)
# The sentence after the reason; the reason ends before it.
REASON_END = ". The run continues"


def _reason(first: str, rest: list[str]) -> str:
    """Join a warning line with its wrapped continuation lines and cut it at the reason end."""
    parts = [first.strip()]
    for line in rest:
        stripped = line.strip()
        if not line[:1].isspace() or not stripped:
            break
        parts.append(stripped)
    text = " ".join(parts)
    end = text.find(REASON_END)
    return text[: end + 1] if end >= 0 else text


def find_reasons(log_paths: list[str]) -> list[str]:
    """Return the reason of each warning, in the order of WARNING_TEXTS."""
    found: dict[str, str] = {}
    for path in log_paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                lines = handle.read().splitlines()
        except OSError:
            continue
        for index, line in enumerate(lines):
            for text in WARNING_TEXTS:
                start = line.find(text)
                if start >= 0 and text not in found:
                    found[text] = _reason(line[start:], lines[index + 1 :])
    return [found[text] for text in WARNING_TEXTS if text in found]


def main(argv: list[str]) -> int:
    """Write the summary line and the annotation when a warning is found."""
    reasons = find_reasons(argv)
    if not reasons:
        return 0
    joined = " | ".join(reasons)
    print(f"::warning title=coco results not stored::{joined}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return 0
    with open(summary, "a", encoding="utf-8") as handle:
        handle.write(
            f"\n**Results not stored:** {joined} "
            "Fix the cause, then re-run the job to store the results.\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
