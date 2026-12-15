#!/usr/bin/env python3
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Static per-arch GCN assembly for one rocSHMEM device TU.

  asm.py extract SRC [--archs A,B] [--out DIR] [--root DIR] [--build DIR] [--cxxflags STR]
  asm.py list    PATH [--filter S] [--limit N] [--mangled]
  asm.py compare DIR NAME [--archs A,B] [--show ARCH] [--show-limit N]
  asm.py summary DIR [DIR2]

Each arch is compiled on its own: `#if __gfxNNN__` branches are resolved at
compile time, so retargeting another arch's bitcode silently drops code paths.

Tools come from $ROCM_PATH/llvm/bin (clang++, llvm-objdump, clang-offload-bundler,
ld.lld, llvm-dis), plus objcopy and c++filt from PATH. Tested with ROCm 7.2, 7.14,
10.0 and 10.2 on gfx942, gfx950, gfx1201 and gfx1250. The scripts parse text output
(llvm-objdump disassembly, "; Kernel info:" / "; Function info:" comments in -S
output); if a future LLVM changes it, expect "?" counts or <unresolved> calls.
"""
import argparse
import concurrent.futures as cf
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[4]
FALLBACK_ARCHS = ["gfx942", "gfx950", "gfx1201"]
ROCM = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
RUNS = PROJECT / "build" / "asm-runs"  # build/ is gitignored

FUNC_RE = re.compile(r"^\t\.type\t([^,\n]+),@function", re.M)
INFO_RE = re.compile(r"^; (?:Kernel|Function) info:", re.M)
CATEGORIES = {
    "wait": re.compile(r"\bs_wait(?:cnt|_\w+cnt)\b"),
    "cache": re.compile(r"\b(?:sc0|sc1|slc|glc|nt)\b"),
    "mem": re.compile(r"\b(?:flat|global|buffer|scratch)_(?:load|store|atomic)\w*"),
    "waterfall": re.compile(
        r"\b(?:v_readfirstlane_b32|v_cmp_eq_\w+|s_and_saveexec_\w+|s_xor_\w+|s_cbranch_execnz)\b"),
    "barrier": re.compile(r"\b(?:s_barrier|s_sleep)\b"),
}
# Resource comments are symbolic in -S output (e.g. "NumVgprs: max(0, ...)") and
# only become integers at assembly time, so they parse as None ("?") for many functions.
RESOURCE = {
    "sgpr": re.compile(r"; TotalNumSgprs: (\d+)"),
    "vgpr": re.compile(r"; NumVgprs: (\d+)"),
    "agpr": re.compile(r"; NumAgprs: (\d+)"),
    "scratch": re.compile(r"; ScratchSize: (\d+)"),
    "bytes": re.compile(r"; codeLenInByte = (\d+)"),
}
# Whole-file counts, same prefixes as the old count-asm.sh grep.
SUMMARY = [
    ("global_load", r"^[ \t]+global_load"),
    ("flat_load", r"^[ \t]+flat_load"),
    ("global_store", r"^[ \t]+global_store"),
    ("flat_store", r"^[ \t]+flat_store"),
    ("readfirstlane", r"^[ \t]+v_readfirstlane"),
]


def tool(name):
    p = ROCM / "llvm/bin" / name
    found = str(p) if p.exists() else shutil.which(name)
    if found is None:
        sys.exit(f"error: {name} not found (set ROCM_PATH)")
    return found


def tail(text, n=12):
    return "\n".join(text.strip().splitlines()[-n:])


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"error: {Path(cmd[0]).name} failed:\n{tail(r.stderr)}")
    return r.stdout


def run_to(cmd, path):
    with open(path, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True)
    if r.returncode:
        sys.exit(f"error: {Path(cmd[0]).name} failed:\n{tail(r.stderr)}")


def cmake_var(build, key):
    cache = build / "CMakeCache.txt"
    if not cache.exists():
        return None
    m = re.search(rf"^{key}:\w+=(.*)$", cache.read_text(errors="replace"), re.M)
    return m.group(1).strip() if m else None


def default_archs(build):
    gt = cmake_var(build, "GPU_TARGETS")
    return [g for g in gt.split(";") if g] if gt else FALLBACK_ARCHS


def demangle_all(names):
    names = list(names)
    if not names or shutil.which("c++filt") is None:
        return {n: n for n in names}
    r = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True)
    out = r.stdout.splitlines()
    if r.returncode or len(out) != len(names):
        return {n: n for n in names}
    return dict(zip(names, out))


def short(s, n=160):
    return s if len(s) <= n else s[: n - 3] + "..."


def arch_of(path):
    return path.stem.rsplit("_", 1)[-1]


def s_files(path, archs=None):
    files = sorted(path.glob("*.s")) if path.is_dir() else [path]
    if archs:
        files = [f for f in files if arch_of(f) in archs]
    if not files:
        sys.exit(f"error: no .s files in {path}" + (f" for {','.join(archs)}" if archs else ""))
    return files


def resolve_src(name, root):
    for c in [Path(name), root / name, root / f"{name}.cpp", root / "src" / f"{name}.cpp",
              root / "src" / name]:
        if c.is_file():
            return c.resolve()
    sys.exit(f"error: no source for {name!r} under {root}")


# ---------------------------------------------------------------- extract ----

def cmd_extract(a):
    root = Path(a.root or PROJECT).resolve()
    build = Path(a.build).resolve() if a.build else PROJECT / "build"
    src = resolve_src(a.src, root)
    archs = [x for x in (a.archs.split(",") if a.archs else default_archs(build)) if x]
    out = Path(a.out) if a.out else RUNS / src.stem
    out.mkdir(parents=True, exist_ok=True)

    incs = [f"-I{root/'include'}", f"-I{build/'include'}", f"-I{build/'include'/'rocshmem'}",
            f"-I{root/'src'}"]
    mpi = cmake_var(build, "MPI_CXX_HEADER_DIR") or (
        f"{os.environ['OMPI_DIR']}/include" if os.environ.get("OMPI_DIR") else None)
    if mpi and Path(mpi).is_dir():
        incs += ["-isystem", mpi]
    common = ["-DUSE_PROF_API=1", "-D__HIP_PLATFORM_AMD__=1", *incs, *shlex.split(a.cxxflags)]
    clang = tool("clang++")

    def one(arch):
        bc = out / f".{src.stem}_{arch}.bc"
        s = out / f"{src.stem}_{arch}.s"
        r = subprocess.run(
            [clang, "-x", "hip", "-c", "-emit-llvm", "-O3", "-fPIC", "--cuda-device-only",
             f"--offload-arch={arch}", "-DNDEBUG", "-std=c++17", "-fgpu-rdc", *common,
             str(src), "-o", str(bc)], capture_output=True, text=True)
        if r.returncode == 0:
            r = subprocess.run(
                [clang, "-O3", "-target", "amdgcn-amd-amdhsa", f"-mcpu={arch}", "-x", "ir", "-S",
                 str(bc), "-o", str(s)], capture_output=True, text=True)
        bc.unlink(missing_ok=True)
        return arch, (s if r.returncode == 0 else None), tail(r.stderr)

    with cf.ThreadPoolExecutor(max_workers=max(1, len(archs))) as ex:
        results = list(ex.map(one, archs))
    failed = False
    for arch, s, err in results:
        if s is None:
            failed = True
            print(f"[{arch}] FAILED\n{err}", file=sys.stderr)
        else:
            print(f"[{arch}] {s}")
    sys.exit(1 if failed else 0)


# ---------------------------------------------------------------- list -------

def cmd_list(a):
    files = s_files(Path(a.path))
    names = set()
    for f in files:
        names.update(FUNC_RE.findall(f.read_text(errors="replace")))
    names = sorted(names)
    dem = demangle_all(names)
    if a.filter:
        needle = a.filter.lower()
        names = [n for n in names if needle in n.lower() or needle in dem[n].lower()]
    print(f"{len(names)} function(s) across {len(files)} file(s)")
    for n in names[: a.limit]:
        print(f"  {short(dem[n])}" + (f"\n      {n}" if a.mangled else ""))
    if len(names) > a.limit:
        print(f"  ... {len(names) - a.limit} more; narrow with --filter")


# ---------------------------------------------------------------- compare ----

def pick_name(query, names):
    if query in names:
        return query
    dem = demangle_all(names)
    hits = sorted(n for n in names if query.lower() in dem[n].lower())
    if len(hits) == 1:
        return hits[0]
    if not hits:
        sys.exit(f"error: {query!r} matches no function")
    lines = [f"  {short(dem[n], 150)}\n    {n}" for n in hits[:10]]
    if len(hits) > 10:
        lines.append(f"  ... {len(hits) - 10} more")
    sys.exit(f"error: {query!r} matches {len(hits)} functions; pass a mangled name:\n"
             + "\n".join(lines))


def extract_body(text, name):
    """Return (body_text, resource_dict) for one function, or None if absent."""
    start = text.find(f"\t.type\t{name},@function")
    if start < 0:
        return None
    label = text.find(f"\n{name}:", start)
    end = text.find("\n.Lfunc_end", label)
    end = len(text) if end < 0 else text.find("\n", end + 1) + 1
    # The resource block follows the function: "; Kernel info:" for kernels,
    # "; Function info:" otherwise. Only accept one before the next function, or
    # a function without a block would report its neighbour's numbers.
    nxt = FUNC_RE.search(text, end)
    m = INFO_RE.search(text, end, nxt.start() if nxt else len(text))
    block = ""
    if m:
        block = text[m.start():m.start() + 4000]
        cut = block.find("\n\t.text")
        if cut > 0:
            block = block[:cut]
    res = {}
    for k, rx in RESOURCE.items():
        r = rx.search(block)
        res[k] = int(r.group(1)) if r else None
    return text[start:end], res


def cmd_compare(a):
    files = s_files(Path(a.dir), a.archs.split(",") if a.archs else None)
    texts = {f: f.read_text(errors="replace") for f in files}
    names = set()
    for t in texts.values():
        names.update(FUNC_RE.findall(t))
    name = pick_name(a.name, names)

    print(f"Function: {demangle_all([name])[name]}")
    print(f"Mangled:  {name}\n")
    aw = max(9, max(len(arch_of(f)) for f in files) + 1)
    header = (f"{'arch':<{aw}} {'wait':>5} {'cache':>6} {'mem':>5} {'waterfall':>10} {'barrier':>8}"
              f" {'SGPR':>5} {'VGPR':>5} {'AGPR':>5} {'scratch':>8} {'bytes':>7}")
    print(header)
    print("-" * len(header))
    shown = None
    unknown = False
    for f in sorted(files, key=arch_of):
        arch = arch_of(f)
        got = extract_body(texts[f], name)
        if got is None:
            print(f"{arch:<{aw}} (not present: inlined away or not compiled for this arch)")
            continue
        body, res = got
        c = {k: len(rx.findall(body)) for k, rx in CATEGORIES.items()}
        unknown |= any(v is None for v in res.values())
        g = lambda k: "?" if res.get(k) is None else res[k]
        print(f"{arch:<{aw}} {c['wait']:>5} {c['cache']:>6} {c['mem']:>5} {c['waterfall']:>10}"
              f" {c['barrier']:>8} {g('sgpr'):>5} {g('vgpr'):>5} {g('agpr'):>5}"
              f" {g('scratch'):>8} {g('bytes'):>7}")
        if a.show == arch:
            shown = body
    if unknown:
        print("\n? = symbolic in -S output. For real VGPR/SGPR counts use "
              "scripts/analysis/resource_usage_compare.sh.")
    if a.show:
        if shown is None:
            print(f"\n(no body for --show {a.show})")
        else:
            lines = shown.splitlines()
            print(f"\n--- {a.show} body ({len(lines)} lines) ---")
            print("\n".join(lines[: a.show_limit]))
            if len(lines) > a.show_limit:
                print(f"... {len(lines) - a.show_limit} more lines (raise --show-limit)")


# ---------------------------------------------------------------- summary ----

def per_arch_counts(path):
    out = {}
    for f in s_files(path):
        t = f.read_text(errors="replace")
        counts = {label: len(re.findall(pat, t, re.M)) for label, pat in SUMMARY}
        waits = Counter(re.findall(r"^[ \t]+(s_wait\w*)", t, re.M))
        counts["waits (all)"] = sum(waits.values())
        out[arch_of(f)] = (counts, waits)
    return out


def cmd_summary(a):
    dirs = [Path(a.dir)] + ([Path(a.dir2)] if a.dir2 else [])
    data = [per_arch_counts(d) for d in dirs]
    archs = sorted(set().union(*[d.keys() for d in data]))
    mnems = Counter()
    for d in data:
        for counts, waits in d.values():
            mnems.update(waits)
    rows = [(label, label) for label, _ in SUMMARY] + [("waits (all)", "waits (all)")]
    rows += [(f"  {m}", m) for m, _ in mnems.most_common(8)]

    def value(di, arch, key, is_mnem):
        if arch not in data[di]:
            return None
        counts, waits = data[di][arch]
        return waits.get(key, 0) if is_mnem else counts[key]

    w = 8
    if len(dirs) == 1:
        block = {x: max(w, len(x) + 1) for x in archs}
        print(f"{'':<22}" + "".join(f"{x:>{block[x]}}" for x in archs))
        for label, key in rows:
            is_m = label.startswith("  ")
            cells = ""
            for x in archs:
                v = value(0, x, key, is_m)
                cells += f"{'-' if v is None else v:>{block[x]}}"
            print(f"{label:<22}{cells}")
        return

    block = {x: max(3 * w, len(x) + 2) for x in archs}
    print(f"A = {dirs[0]}\nB = {dirs[1]}")
    print(f"{'':<22}" + "".join(f"{x:>{block[x]}}" for x in archs))
    print(f"{'':<22}" + "".join(f"{'A':>{w}}{'B':>{w}}{'delta':>{w}}".rjust(block[x]) for x in archs))
    for label, key in rows:
        is_m = label.startswith("  ")
        cells = ""
        for x in archs:
            va, vb = value(0, x, key, is_m), value(1, x, key, is_m)
            if va is None or vb is None:
                c = f"{'-' if va is None else va:>{w}}{'-' if vb is None else vb:>{w}}{'-':>{w}}"
            else:
                c = f"{va:>{w}}{vb:>{w}}{vb - va:>+{w}}"
            cells += c.rjust(block[x])
        print(f"{label:<22}{cells}")


# ---------------------------------------------------------------- main -------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="compile one TU per arch to .s")
    e.add_argument("src", help="path, or name under src/ (e.g. rocshmem_gpu)")
    e.add_argument("--archs", help="comma list (default: GPU_TARGETS from the build)")
    e.add_argument("--out", help="output dir (default: build/asm-runs/<stem>)")
    e.add_argument("--root", help="source tree to compile (default: this project; use a worktree for before/after)")
    e.add_argument("--build", help="configured build dir for rocshmem_config.h (default: ./build)")
    e.add_argument("--cxxflags", default="", help="extra compiler flags, e.g. '-DUSE_TDM=1'")
    e.set_defaults(fn=cmd_extract)

    l = sub.add_parser("list", help="function names in .s file(s), no assembly")
    l.add_argument("path")
    l.add_argument("--filter", help="case-insensitive substring of mangled or demangled name")
    l.add_argument("--limit", type=int, default=30)
    l.add_argument("--mangled", action="store_true", help="also print mangled names")
    l.set_defaults(fn=cmd_list)

    c = sub.add_parser("compare", help="one function's counts per arch")
    c.add_argument("dir")
    c.add_argument("name", help="mangled name, or a unique substring of the demangled name")
    c.add_argument("--archs")
    c.add_argument("--show", metavar="ARCH", help="also print this arch's body")
    c.add_argument("--show-limit", type=int, default=120)
    c.set_defaults(fn=cmd_compare)

    s = sub.add_parser("summary", help="whole-TU instruction totals per arch; two dirs add a delta")
    s.add_argument("dir")
    s.add_argument("dir2", nargs="?")
    s.set_defaults(fn=cmd_summary)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
