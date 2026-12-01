#!/usr/bin/env python3
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Diff two inline_census.py CSVs (baseline vs branch) and report every
symbol whose inlining status changed.

Keyed by (arch, artifact, mangled_name), same shape as
resource_usage_diff.py's (arch, build_config, mangled_name) key but the
comparison itself is categorical (status transition), not numeric delta --
there is no "how much did it change" for inlined/not_inlined/kept_uncalled,
only "did it change, and in which direction."

`inlined -> not_inlined` (or `-> kept_uncalled`) is the interesting
regression signal: a function that used to disappear now costs real code
size and a real call. The reverse (`not_inlined -> inlined`) is a size/perf
win worth noting too, not filtered out.

Usage:
  inline_census_diff.py --baseline census_baseline.csv --branch census_branch.csv \
      --out diff.csv [--log diff.log]
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def load(path):
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["arch"], r["artifact"], r["mangled_name"])
            rows[key] = r
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", default=None, help="grouped text report path (default: print to stdout)")
    args = ap.parse_args()

    baseline = load(args.baseline)
    branch = load(args.branch)

    all_keys = set(baseline) | set(branch)
    changed = []
    for key in all_keys:
        b = baseline.get(key)
        n = branch.get(key)
        b_status = b["status"] if b else "absent"
        n_status = n["status"] if n else "absent"
        if b_status == n_status:
            continue
        row = n or b
        changed.append({
            "arch": key[0], "artifact": key[1], "mangled_name": key[2],
            "demangled_name": row["demangled_name"],
            "template_base": row["template_base"],
            "status_baseline": b_status, "status_branch": n_status,
            "call_site_count_baseline": b["call_site_count"] if b else "",
            "call_site_count_branch": n["call_site_count"] if n else "",
        })

    fields = [
        "arch", "artifact", "mangled_name", "demangled_name", "template_base",
        "status_baseline", "status_branch",
        "call_site_count_baseline", "call_site_count_branch",
    ]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(changed, key=lambda r: (r["template_base"], r["mangled_name"])):
            w.writerow(r)

    groups = defaultdict(list)
    for r in changed:
        groups[r["template_base"]].append(r)

    lines = [f"{len(changed)} symbol(s) changed status out of {len(all_keys)} total"]
    if not changed:
        lines.append("(no changes)")
    else:
        transition_counts = defaultdict(int)
        for r in changed:
            transition_counts[(r["status_baseline"], r["status_branch"])] += 1
        lines.append("")
        lines.append("By transition:")
        for (b_s, n_s), c in sorted(transition_counts.items(), key=lambda kv: -kv[1]):
            flag = "  <-- newly out-of-line (regression signal)" if n_s in ("not_inlined", "kept_uncalled") and b_s == "inlined" else ""
            lines.append(f"  {b_s} -> {n_s}: {c}{flag}")
        lines.append("")
        lines.append("By template base:")
        for base in sorted(groups, key=lambda b: -len(groups[b])):
            rows = groups[base]
            transitions = ", ".join(f"{r['status_baseline']}->{r['status_branch']}" for r in rows)
            lines.append(f"  {base}: {len(rows)} instantiation(s) changed -- {transitions}")

    text = "\n".join(lines) + "\n"
    if args.log:
        Path(args.log).write_text(text)
    else:
        print(text, end="")

    print(f"-> {args.out} ({len(changed)} changed rows)")


if __name__ == "__main__":
    main()
