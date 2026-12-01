#!/usr/bin/env python3
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Classify every device function in a master roster as inlined, not
inlined, or kept-but-uncalled, against one real disassembled artifact.

This is the whole-library counterpart to resolve_disasm_calls.py: instead of
walking one named --function's calls, it walks every function body in the
disassembly once, builds the set of symbols with a real out-of-line body and
the set of symbols that are resolved call targets anywhere in the object,
then classifies every roster symbol (see extract_master_roster.sh) against
those two sets.

Classification per roster symbol:
  not_inlined   - has an out-of-line body AND is called at least once
                  (call_site_count >= 1) -- still a real out-of-line call.
  inlined       - no out-of-line body AND never a resolved call target
                  anywhere -- fully consumed by inlining at every site (or
                  dead code; the two are not distinguishable from
                  disassembly alone).
  kept_uncalled - has an out-of-line body but zero resolved calls found.
                  Commonly an ABI/host-visible entry point (a __global__
                  kernel or extern "C" device API symbol reachable from
                  outside this object's own call graph), OR every call site
                  to it was itself inlined into some other function that
                  then also disappeared. call_site_count is 0 in this
                  bucket by definition -- it does NOT mean "some call sites
                  inlined, some not": confirming that for a single symbol
                  would need per-caller attribution (see resolve_disasm_calls.py
                  --function <caller> --callee <this>), which this sweep
                  does not attempt for all ~thousands of roster symbols.
  missing       - roster symbol not found as a body AND IS somehow a
                  resolved call target. Shouldn't happen in a fully linked
                  single object (nothing can call a symbol with no body
                  here) -- surfaced as an anomaly (a demangle mismatch, or a
                  call resolved to a symbol outside this .a member/object)
                  rather than silently folded into another bucket.

Usage:
  inline_census.py --roster roster_gfx950.txt --disasm full.s --symtab symtab.txt \
      --arch gfx950 --artifact library [--build-config all_backends] [--commit abc123] \
      --out census_gfx950_library.csv [--log census_gfx950_library.log]
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asm_common import demangle_all, iter_functions, find_calls, template_base_name

FIELDS = [
    "arch", "artifact", "build_config", "commit",
    "mangled_name", "demangled_name", "template_base",
    "status", "call_site_count",
]


def load_roster(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def classify(roster, disasm_path, symtab):
    from asm_common import parse_symtab, resolve_addr

    symtab_entries = parse_symtab(symtab)
    defined_labels = set()
    call_target_counts = defaultdict(int)  # by resolved symbol name (raw)
    unresolved = 0

    for raw_label, body in iter_functions(disasm_path):
        defined_labels.add(raw_label)
        for _addr, target in find_calls(body):
            if target is None:
                unresolved += 1
                continue
            sym = resolve_addr(symtab_entries, target)
            if sym is not None:
                call_target_counts[sym] += 1

    demangled_map = demangle_all(set(roster) | defined_labels | set(call_target_counts))

    rows = []
    for mangled in roster:
        has_body = mangled in defined_labels
        call_count = call_target_counts.get(mangled, 0)
        if has_body and call_count > 0:
            status = "not_inlined"
        elif has_body and call_count == 0:
            status = "kept_uncalled"
        elif not has_body and call_count == 0:
            status = "inlined"
        else:
            status = "missing"
        demangled = demangled_map.get(mangled, mangled)
        rows.append({
            "mangled_name": mangled,
            "demangled_name": demangled,
            "template_base": template_base_name(demangled),
            "status": status,
            "call_site_count": call_count,
        })
    return rows, unresolved


def write_csv(rows, out_path, arch, artifact, build_config, commit):
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({
                "arch": arch, "artifact": artifact,
                "build_config": build_config, "commit": commit,
                **r,
            })


def write_log(rows, log_path):
    groups = defaultdict(lambda: defaultdict(int))
    for r in rows:
        groups[r["template_base"]][r["status"]] += 1

    lines = []
    total = defaultdict(int)
    for r in rows:
        total[r["status"]] += 1
    lines.append(f"{len(rows)} roster symbols, {len(groups)} template-base groups")
    lines.append(
        f"  not_inlined={total['not_inlined']} inlined={total['inlined']} "
        f"kept_uncalled={total['kept_uncalled']} missing={total['missing']}"
    )
    lines.append("")

    for base in sorted(groups, key=lambda b: -sum(groups[b].values())):
        counts = groups[base]
        n = sum(counts.values())
        parts = ", ".join(f"{status}={c}" for status, c in sorted(counts.items()) if c)
        lines.append(f"{base}: {n} instantiation(s) -- {parts}")

    text = "\n".join(lines) + "\n"
    if log_path:
        Path(log_path).write_text(text)
    else:
        print(text, end="")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roster", required=True, help="one mangled name per line (extract_master_roster.sh)")
    ap.add_argument("--disasm", required=True, help="llvm-objdump -d output (or clang -S output) of the artifact")
    ap.add_argument("--symtab", required=True, help="llvm-objdump -t output of the same artifact")
    ap.add_argument("--arch", required=True)
    ap.add_argument("--artifact", required=True, choices=["library", "bitcode"])
    ap.add_argument("--build-config", default="")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--log", default=None, help="output grouped text log path (default: print to stdout)")
    args = ap.parse_args()

    roster = load_roster(args.roster)
    if not roster:
        print(f"error: empty roster {args.roster}", file=sys.stderr)
        sys.exit(1)

    rows, unresolved = classify(roster, args.disasm, args.symtab)
    write_csv(rows, args.out, args.arch, args.artifact, args.build_config, args.commit)
    write_log(rows, args.log)

    if unresolved:
        print(f"note: {unresolved} call(s) had an unresolvable s_swappc_b64 target "
              "(indirect/computed calls, not part of this idiom) -- not counted "
              "against any symbol's call_site_count", file=sys.stderr)
    print(f"-> {args.out} ({len(rows)} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
