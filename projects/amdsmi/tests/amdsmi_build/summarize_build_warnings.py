#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Summarise the compiler warnings in the AMDSMI build logs.

run_amdsmi_build.py writes one log per stage. This reads the logs of the stages
that compile code, counts the unique compiler warnings by flag, and writes a
short report to the GitHub job summary. It only reports: it always exits 0, so a
warning never fails the build.

Usage:  summarize_build_warnings.py --log-dir logs/amdsmi --os-label Ubuntu22
"""

import argparse
import collections
import os
import re
import sys
from pathlib import Path

# GCC and Clang print: file:line:col: warning: message [-Wflag]
WARNING_RE = re.compile(
    r"^(?P<file>[^\s:][^:]*):(?P<line>\d+)(?::\d+)?: warning: "
    r"(?P<msg>.*?)(?: \[(?P<flag>-W[^\]]+)\])?\s*$"
)
CMAKE_WARNING_RE = re.compile(r"^CMake Warning")
# Stage names in run_amdsmi_build.py whose logs hold compiler output.
LOG_GLOBS = ("*-make.log", "*-make-package.log")
NO_FLAG = "(no flag)"


def parse_warnings(text):
    """Return the (file, line, message, flag) of each compiler warning in text."""
    found = []
    for line in text.splitlines():
        m = WARNING_RE.match(line)
        if m:
            found.append((m["file"], int(m["line"]), m["msg"], m["flag"] or NO_FLAG))
    return found


def short_path(path):
    marker = "projects/amdsmi/"
    return path.split(marker, 1)[1] if marker in path else path


def collect(log_dir):
    """Unique compiler warnings and the CMake warning count from every build log."""
    unique = {}
    cmake_warnings = 0
    logs = sorted({p for g in LOG_GLOBS for p in log_dir.glob(g)}) if log_dir.is_dir() else []
    for log in logs:
        text = log.read_text(encoding="utf-8", errors="replace")
        for file, line, msg, flag in parse_warnings(text):
            unique.setdefault((short_path(file), line, msg), flag)
        cmake_warnings += sum(1 for ln in text.splitlines() if CMAKE_WARNING_RE.match(ln))
    return unique, cmake_warnings, len(logs)


def render(os_label, unique, cmake_warnings, n_logs, max_listed):
    if n_logs == 0:
        return f"### Build warnings ({os_label})\n\nNo build logs were found.\n"
    out = [f"### Build warnings ({os_label})", ""]
    if not unique and not cmake_warnings:
        return "\n".join(out + ["No compiler warnings.", ""])
    out.append(f"**{len(unique)}** unique compiler warnings, **{cmake_warnings}** CMake warnings.")
    by_flag = collections.Counter(unique.values())
    if by_flag:
        out += ["", "| Flag | Count |", "|---|---:|"]
        out += [f"| `{flag}` | {n} |" for flag, n in by_flag.most_common(10)]
        out += ["", f"First {min(max_listed, len(unique))}:", ""]
        for (file, line, msg), flag in sorted(unique.items())[:max_listed]:
            out.append(f"- `{file}:{line}` {msg[:160]} `{flag}`")
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log-dir", type=Path, default=Path("logs") / "amdsmi")
    p.add_argument("--os-label", default="")
    p.add_argument("--max-listed", type=int, default=25)
    args = p.parse_args(argv)

    unique, cmake_warnings, n_logs = collect(args.log_dir)
    report = render(args.os_label, unique, cmake_warnings, n_logs, args.max_listed)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report + "\n")
    if unique and os.environ.get("GITHUB_ACTIONS") == "true":
        print(
            f"::warning title=AMDSMI build warnings ({args.os_label})::"
            f"{len(unique)} unique compiler warnings, see the job summary"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
