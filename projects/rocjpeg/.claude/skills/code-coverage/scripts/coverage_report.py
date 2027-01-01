#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Merge the coverage profiles of one library and report lines, functions, regions and branches (host code only).

Run through 04_report.sh. <out>/report.md has the summary, the gain per stage, the uncovered functions and the largest
gaps; <out>/<row>/ has report.txt and coverage.lcov, and <out>/all/html/index.html the annotated source.

Counting rules
- Every row uses the same objects (library + coverage_extended binary), so all rows have the same denominator. With the
  library alone, llvm-cov drops inline functions that the test binary compiled as well ("mismatched data").
- Library functions that llvm-cov still drops are added back as uncovered. The full list comes from an empty profile.
- "Can run" leaves out only the functions listed as unreachable in coverage_config.json, and only after checking that
  nothing in src/ calls them at run time.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

KEYS = ("lines", "functions", "regions", "branches")


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"FAILED: {' '.join(map(str, cmd[:3]))}\n{r.stderr[:500]}")
    return r.stdout


def plain_name(demangled):
    return re.sub(r"\(.*", "", demangled)


def pct(v):
    return 100.0 * v[0] / v[1]


def cell(v):
    return f"{pct(v):.2f}% ({v[0]:,}/{v[1]:,})"


class Report:
    def __init__(self, a, cfg):
        self.a, self.cfg = a, cfg
        self.lib = a.lib_dir / f"lib{cfg['library']}.so"
        self.exclude = f"-ignore-filename-regex={cfg['exclude']}"
        self.sources = [a.proj / "src", a.proj / "api"]
        self.names = {}
        data = json.loads(self.cov("export", "-empty-profile", self.lib))["data"][0]
        self.library_functions = self.locations(data)

    def cov(self, sub, *args):
        return run(
            [
                self.a.llvm_bin / "llvm-cov",
                sub,
                *args,
                self.exclude,
                "-sources",
                *self.sources,
            ]
        )

    def demangle(self, names):
        todo = sorted({n.split(":")[-1] for n in names} - self.names.keys())
        if todo:
            r = subprocess.run(
                ["c++filt"],
                input="\n".join(todo) + "\n",
                capture_output=True,
                text=True,
                check=True,
            )
            self.names.update(zip(todo, r.stdout.splitlines()))

    def own(self, path):
        return any(
            Path(path).is_relative_to(s) for s in self.sources
        ) and not re.search(self.cfg["exclude"], path)

    def locations(self, data):
        """One entry per source location: template instances and per-object copies are the same function."""
        own = [f for f in data["functions"] if self.own(f["filenames"][0])]
        self.demangle(f["name"] for f in own)
        fns = {}
        for f in own:
            r0 = f["regions"][0]
            e = fns.setdefault(
                (f["filenames"][0], r0[0], r0[1]),
                dict(
                    count=0,
                    name=self.names[f["name"].split(":")[-1]],
                    lines=set(),
                    regions=set(),
                ),
            )
            e["count"] += f["count"]
            for r in f["regions"]:
                if r[7] == 0 and r[5] == 0:
                    e["regions"].add(tuple(r[:4]))
                    e["lines"].update(range(r[0], r[2] + 1))
        return fns

    def merge(self, inputs, out):
        lst = out.with_suffix(".list")
        lst.write_text("\n".join(map(str, inputs)))
        run(
            [
                self.a.llvm_bin / "llvm-profdata",
                "merge",
                "-sparse",
                "-failure-mode=all",
                "-f",
                lst,
                "-o",
                out,
            ]
        )
        return out

    def measure(self, profiles, out, keep):
        """Coverage of the merged stage profiles: totals, uncovered functions and gaps."""
        out.mkdir(parents=True, exist_ok=True)
        prof = self.merge(profiles, out / "cov.profdata")
        args = [self.lib, "-object", self.a.test_bin, f"-instr-profile={prof}"]
        data = json.loads(self.cov("export", *args))["data"][0]
        lcov = self.cov("export", "-format=lcov", *args)
        if keep:
            (out / "coverage.lcov").write_text(lcov)
            (out / "report.txt").write_text(self.cov("report", *args))

        hits, cur = {}, None
        for t in lcov.splitlines():
            if t.startswith("SF:"):
                cur = t[3:]
            elif t.startswith("DA:"):
                ln, c = t[3:].split(",")[:2]
                hits[cur, int(ln)] = int(c)

        fns = self.locations(data)
        raw = {
            k: [data["totals"][k]["covered"], data["totals"][k]["count"]] for k in KEYS
        }
        restored = []
        # an unused inline function can start at another column than a used one, so also match on name and line
        present = {(k[0], k[1], e["name"]) for k, e in fns.items()}
        for key, e in self.library_functions.items():
            if key in fns or (key[0], key[1], e["name"]) in present:
                continue
            fns[key] = dict(e, count=0)
            new = [(key[0], l) for l in e["lines"] if (key[0], l) not in hits]
            hits.update(dict.fromkeys(new, 0))
            raw["functions"][1] += 1
            raw["lines"][1] += len(new)
            raw["regions"][1] += len(e["regions"])
            restored.append(e["name"])

        uncovered, gaps, excluded, excluded_lines = [], [], 0, set()
        for (path, ln, _), e in fns.items():
            name, file = plain_name(e["name"]), Path(path).name
            missed = {(path, l) for l in e["lines"] if hits.get((path, l)) == 0}
            why = self.cfg["unreachable"].get(name)
            if e["count"] == 0:
                uncovered.append((file, ln, e["name"], why))
                if why:
                    excluded += 1
                    excluded_lines |= missed
            if missed and not (why and e["count"] == 0):
                gaps.append((len(missed), file, ln, name))
        reach = {
            k: [raw[k][0], raw[k][1] - n]
            for k, n in (("lines", len(excluded_lines)), ("functions", excluded))
        }
        gaps.sort(key=lambda g: (-g[0], g[1], g[2]))
        return dict(
            raw=raw,
            reachable=reach,
            uncovered=sorted(uncovered, key=str),
            gaps=gaps,
            restored=restored,
        )

    def runtime_uses(self, name):
        """Calls of name in src/, other than its definition, comments and static_assert expressions."""
        uses = []
        blank = lambda m: "\n" * m[0].count("\n")
        for p in sorted((self.a.proj / "src").rglob("*")):
            if p.suffix not in (".cpp", ".h", ".hpp", ".c"):
                continue
            text = re.sub(
                r"/\*.*?\*/|//[^\n]*", blank, p.read_text(errors="replace"), flags=re.S
            )
            text = re.sub(r"static_assert\s*\([^;]*;", blank, text, flags=re.S)
            for i, line in enumerate(text.split("\n"), 1):
                if re.search(rf"(?<![\w:.>]){name}\s*\(", line) and not re.search(
                    rf"\b(int|auto)\s+{name}\s*\(", line
                ):
                    uses.append(f"{p.name}:{i}")
        return uses


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for o in ("config", "proj", "lib-dir", "test-bin", "profraw", "out", "llvm-bin"):
        ap.add_argument("--" + o, type=Path, required=True)
    ap.add_argument("--min-lines", type=float, default=85)
    ap.add_argument(
        "--min-functions", type=float, default=100, help="of the functions that can run"
    )
    a = ap.parse_args()
    a.proj = a.proj.resolve()
    cfg = json.loads(a.config.read_text())
    rep = Report(a, cfg)
    for name in cfg["unreachable"]:
        uses = rep.runtime_uses(name)
        if uses:
            sys.exit(
                f"ERROR: coverage_config.json lists {name} as unreachable, but it is used at {', '.join(uses)}"
            )

    # merge each stage once; the rows below combine the merged stages
    if not a.profraw.is_dir():
        sys.exit(f"ERROR: {a.profraw} not found; run steps 2 to 3b first")
    (a.out / "stages").mkdir(parents=True, exist_ok=True)
    stages, group = {}, {}
    for d in sorted(p for p in a.profraw.iterdir() if p.is_dir()):
        kinds = [k for k, rx in cfg["stages"].items() if re.fullmatch(rx, d.name)]
        raws = [p for p in d.glob("*.profraw") if p.stat().st_size]
        if len(kinds) != 1:
            sys.exit(
                f"ERROR: stage {d.name} matches {kinds or 'nothing'} in coverage_config.json"
            )
        if not raws:
            sys.exit(f"ERROR: no profiles in {d}; the result would be too low")
        group[d.name] = kinds[0]
        stages[d.name] = rep.merge(raws, a.out / "stages" / f"{d.name}.profdata")
    second = cfg["baseline2"]
    for kind in ("ctest", second, "extended"):
        if kind not in group.values():
            sys.exit(f"ERROR: no {kind} profiles in {a.profraw}")

    rows = {
        "ctest_only": ["ctest"],
        f"{second}_only": [second],
        f"ctest_plus_{second}": ["ctest", second],
        "all": ["ctest", second, "extended"],
    }
    res = {
        n: rep.measure(
            [p for s, p in stages.items() if group[s] in kinds], a.out / n, True
        )
        for n, kinds in rows.items()
    }
    al = res["all"]
    md = [
        f"# {cfg['library']} coverage",
        "",
        f"Host code of `lib{cfg['library']}.so`; GPU kernels are not measured.",
        "",
        "| Profiles | Lines | Functions | Regions | Branches |",
        "|---|--:|--:|--:|--:|",
    ]
    md += [
        f"| `{n}` | " + " | ".join(cell(r["raw"][k]) for k in KEYS) + " |"
        for n, r in res.items()
    ]
    md += [
        f"| `all`, code that can run | {cell(al['reachable']['lines'])} | {cell(al['reachable']['functions'])} | | |",
        "",
        "## Gain per stage (cumulative)",
        "",
        "| Stage | Lines | Functions | Line gain | Function gain |",
        "|---|--:|--:|--:|--:|",
    ]
    cum, prev = [], None
    for n, p in stages.items():
        cum.append(p)
        m = rep.measure(cum, a.out / "stages" / "cumulative", False)["raw"]
        gain = [
            f"{pct(m[k]) - (pct(prev[k]) if prev else 0):+.2f}"
            for k in ("lines", "functions")
        ]
        md.append(
            f"| `{n}` | {cell(m['lines'])} | {cell(m['functions'])} | {gain[0]} | {gain[1]} |"
        )
        prev = m
    md += ["", "## Uncovered functions", ""]
    md += [
        f"- `{n}` ({f}:{ln}): {why or '**needs a test**'}"
        for f, ln, n, why in al["uncovered"]
    ] or ["None."]
    if al["restored"]:
        md += [
            "",
            "Left out by llvm-cov and added back as uncovered: "
            + ", ".join(f"`{n}`" for n in al["restored"]),
        ]
    md += [
        "",
        "## Largest remaining gaps",
        "",
        "| Missed lines | Function | Location |",
        "|--:|---|---|",
    ]
    md += [f"| {n} | `{name}` | {f}:{ln} |" for n, f, ln, name in al["gaps"][:25]]
    (a.out / "report.md").write_text("\n".join(md) + "\n")
    (a.out / "summary.json").write_text(
        json.dumps(
            {n: {k: r[k] for k in ("raw", "reachable")} for n, r in res.items()},
            indent=1,
        )
    )
    rep.cov(
        "show",
        rep.lib,
        "-object",
        a.test_bin,
        f"-instr-profile={a.out / 'all' / 'cov.profdata'}",
        "-format=html",
        f"-output-dir={a.out / 'all' / 'html'}",
    )

    for n, r in res.items():
        print(f"{n:24s}" + "  ".join(f"{k} {cell(r['raw'][k])}" for k in KEYS))
    print(
        f"{'all, code that can run':24s}"
        + "  ".join(f"{k} {cell(v)}" for k, v in al["reachable"].items())
    )
    for f, ln, n, why in al["uncovered"]:
        print(f"uncovered: {n} ({f}:{ln}): {why or 'NEEDS A TEST'}")
    print(f"report: {a.out / 'report.md'}")
    ok = True
    for what, got, want in (
        ("lines", pct(al["raw"]["lines"]), a.min_lines),
        ("functions that can run", pct(al["reachable"]["functions"]), a.min_functions),
    ):
        ok &= got >= want
        print(
            f"{'OK  ' if got >= want else 'LOW '} {what}: {got:.2f}% (target {want:g}%)"
        )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
