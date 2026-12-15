#!/usr/bin/env python3
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Inlining analysis on the device code the compiler actually produced.

  inline.py calls  ARTIFACT ARCH --function RE [--callee RE] [--max N]
  inline.py census BUILD ARCH [--artifact library|bitcode|both] [--top N]
  inline.py diff   BUILD_A BUILD_B ARCH [--artifact library|bitcode|both] [--top N] [--force]

ARTIFACT: a fatbin ELF (functional test binary, .so) or a device .bc.
BUILD: a CMake build dir (its functional-test binary, librocshmem_device_<arch>.bc,
and bitcode/<arch>/ roster).

Census statuses (per template instantiation):
  not_inlined    out-of-line body and called at least once
  inlined        no body and never called: inlined everywhere, or dead (indistinguishable)
  kept_uncalled  body but no resolved call: kernel/extern "C" entry, or all callers inlined
  missing        called but no body: anomaly
"""
import argparse
import csv
import hashlib
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from asm import RUNS, demangle_all, run, run_to, tool, short

# ----------------------------------------------------- disassembly parsing ----
# AMDGPU has no PC-relative call opcode: a call in a linked object is a
# get-PC / add-offset / swap-PC idiom whose mnemonics differ per generation:
#   gfx9/10/11  s_getpc_b64   s_add_u32 + s_addc_u32           s_swappc_b64
#   gfx12       s_getpc_b64   s_add_co_u32 + s_add_co_ci_u32   s_swappc_b64
#               (+ s_sext_i32_i16 on the high half after the getpc)
#   gfx1250     s_get_pc_i64  s_add_nc_u64 (64-bit offset), or  s_swap_pc_i64
#                             s_add_co_u32 + s_add_co_ci_u32
# llvm-objdump does not resolve the target (it is an immediate, not a
# relocation), so find_calls() tracks it by hand. A call-like instruction in a
# form not listed here is still counted, as <unresolved>.

LABEL_RE = re.compile(r"^([0-9a-f]{8,16}) <(.+)>:$")
INSN_RE = re.compile(r"^\s*(\S.*?)\s*//\s*[0-9A-Fa-f]+:\s*[0-9A-Fa-f]+(?:\s+[0-9A-Fa-f]+)*\s*$")
ADDR_RE = re.compile(r"//\s*([0-9A-Fa-f]+):")
IMM = r"(?:lit(?:64)?\()?(0x[0-9a-fA-F]+|-?\d+)\)?"
GETPC_RE = re.compile(r"^s_get_?pc_(?:b64|i64)\s+s\[(\d+):(\d+)\]$")
ADD_LO_RE = re.compile(rf"^s_add(?:_co)?_u32\s+s(\d+),\s*s(\d+),\s*{IMM}$")
ADD_HI_RE = re.compile(rf"^s_add(?:c|_co_ci)_u32\s+s(\d+),\s*s(\d+),\s*{IMM}$")
ADD64_RE = re.compile(rf"^s_add_(?:nc_)?u64\s+s\[(\d+):(\d+)\],\s*s\[(\d+):(\d+)\],\s*{IMM}$")
SWAPPC_RE = re.compile(r"^s_swap_?pc_(?:b64|i64)\s+s\[\d+:\d+\],\s*s\[(\d+):(\d+)\]$")
CALLISH_RE = re.compile(r"^s_swap_?pc_")
SEXT_RE = re.compile(r"^s_sext_i32_i16\s+s(\d+),\s*s(\d+)$")
DST_RE = re.compile(r"^\S+\s+s(?:\[(\d+):(\d+)\]|(\d+))\s*(?:,|$)")
DEFINE_RE = re.compile(r'^define\b.*?@"?([^("\s]+)')
TRIPLE_RE = re.compile(rb"hip[v0-9]*-amdgcn-amd-amdhsa--[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*(?::[A-Za-z0-9_-]+[+-])*")
CENSUS_FIELDS = ["mangled", "demangled", "template_base", "status", "calls"]


def sign_extend(value, bits):
    mask = 1 << (bits - 1)
    return (value ^ mask) - mask


def to_int(tok):
    return int(tok, 16) if "0x" in tok else int(tok)


def parse_symtab(path):
    """Sorted (addr, size, name) from `llvm-objdump -t`. The bind/type flag columns
    are variably spaced, so locate the section token (starts with '.') instead."""
    entries = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5 or not re.fullmatch(r"[0-9A-Fa-f]{8,16}", parts[0]):
                continue
            sec = next((i for i, p in enumerate(parts[1:4], 1) if p.startswith(".")), None)
            if sec is None or "F" not in parts[1:sec]:
                continue
            try:
                addr, size = int(parts[0], 16), int(parts[sec + 1], 16)
            except (ValueError, IndexError):
                continue
            # Visibility (.hidden/.protected/.internal) is printed before the name.
            rest = [p for p in parts[sec + 2:] if p not in (".hidden", ".protected", ".internal")]
            name = " ".join(rest)
            if name:
                entries.append((addr, size, name))
    entries.sort(key=lambda e: e[0])
    return entries


def resolve_addr(symtab, target):
    lo, hi, best = 0, len(symtab), None
    while lo < hi:
        mid = (lo + hi) // 2
        if symtab[mid][0] <= target:
            best = symtab[mid]
            lo = mid + 1
        else:
            hi = mid
    if best is None:
        return None
    addr, size, name = best
    if size and target >= addr + size:
        return None
    return name


def iter_functions(path):
    """Yield (raw_label, [(addr, insn), ...]) per function in an objdump listing."""
    label, body = None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            m = LABEL_RE.match(line)
            if m:
                if label is not None:
                    yield label, body
                label, body = m.group(2), []
                continue
            if label is None:
                continue
            am, im = ADDR_RE.search(line), INSN_RE.match(line)
            if am and im:
                body.append((int(am.group(1), 16), im.group(1).strip()))
    if label is not None:
        yield label, body


def written_sgprs(insn):
    """SGPRs named by the first operand (the destination for the ops that matter).
    Over-approximates, which only ever leaves a call unresolved, never invents one."""
    m = DST_RE.match(insn)
    if not m:
        return ()
    if m.group(3) is not None:
        return (int(m.group(3)),)
    return range(int(m.group(1)), int(m.group(2)) + 1)


def find_calls(body):
    """Return [(call_addr, target_or_None), ...] for every swap-PC call in body.

    Tracks each getpc/add base per register pair in program order. State is
    dropped when any of its registers is overwritten and after the swap-PC that
    consumes it, so a reuse without a fresh sequence stays None, not a stale target.
    """
    pending, lo_val, hi_val, calls = {}, {}, {}, []

    def invalidate(regs):
        for r in regs:
            lo_val.pop(r, None)
            hi_val.pop(r, None)
            for key in [k for k in pending if r in k]:
                del pending[key]

    for addr, insn in body:
        m = GETPC_RE.match(insn)
        if m:
            key = (int(m.group(1)), int(m.group(2)))
            invalidate(key)
            pending[key] = addr + 4  # s_getpc_b64 yields the address of the next insn
            continue
        m = SEXT_RE.match(insn)
        if m and m.group(1) == m.group(2) and any(int(m.group(1)) == k[1] for k in pending):
            continue  # gfx12 canonicalizes the getpc high half; a no-op on a real address
        for rx, half in ((ADD_LO_RE, lo_val), (ADD_HI_RE, hi_val)):
            m = rx.match(insn)
            if m:
                dst, src, imm = int(m.group(1)), int(m.group(2)), to_int(m.group(3))
                if dst == src:
                    half[dst] = imm & 0xFFFFFFFF
                else:
                    invalidate((dst,))
                break
        if m:
            continue
        m = ADD64_RE.match(insn)
        if m:
            dlo, dhi, slo, shi = (int(m.group(i)) for i in range(1, 5))
            imm = to_int(m.group(5))
            if (dlo, dhi) == (slo, shi):
                lo_val[dlo], hi_val[dhi] = imm & 0xFFFFFFFF, (imm >> 32) & 0xFFFFFFFF
            else:
                invalidate((dlo, dhi))
            continue
        m = SWAPPC_RE.match(insn)
        if m or CALLISH_RE.match(insn):
            target = None
            if m:
                lo, hi = int(m.group(1)), int(m.group(2))
                base = pending.get((lo, hi))
                if base is not None and lo in lo_val and hi in hi_val:
                    target = base + sign_extend((hi_val[hi] << 32) | lo_val[lo], 64)
                invalidate((lo, hi))
            calls.append((addr, target))
            invalidate(written_sgprs(insn))
            continue
        invalidate(written_sgprs(insn))
    return calls


def template_base_name(demangled):
    """Strip template and parameter lists by depth tracking: 'put<Wrap<int>>(x)' -> 'put'."""
    out, depth_a, depth_p = [], 0, 0
    for ch in demangled:
        if ch == "<":
            depth_a += 1
        elif ch == ">":
            depth_a = max(0, depth_a - 1)
        elif depth_a:
            continue
        elif ch == "(":
            depth_p += 1
        elif ch == ")" and depth_p:
            depth_p -= 1
        elif not depth_p:
            out.append(ch)
    return "".join(out).strip()


# ----------------------------------------------------------- disassembly ----

def find_triple(fatbin, arch):
    """Pick the offload target ID for `arch` (bare, or a full ID with feature suffixes)."""
    triples = sorted({r.decode() for r in re.findall(rb"[\x20-\x7e]{8,}", fatbin)
                      if re.fullmatch(TRIPLE_RE.pattern, r)})
    for t in triples:
        cand = t.split("amdgcn-amd-amdhsa--", 1)[1]
        if cand == arch or cand.split(":")[0] == arch:
            return t
    sys.exit(f"error: no {arch} in the fatbin; targets: {', '.join(triples) or 'none'}")


def disassemble(artifact, arch):
    """Return (full.s, symtab.txt) for one arch of an artifact, cached per artifact path."""
    key = hashlib.md5(str(artifact.resolve()).encode()).hexdigest()[:8]
    work = RUNS / "disasm" / f"{artifact.name}-{arch}-{key}"
    full, symtab = work / "full.s", work / "symtab.txt"
    if full.exists() and symtab.exists() and full.stat().st_mtime >= artifact.stat().st_mtime:
        return full, symtab
    work.mkdir(parents=True, exist_ok=True)
    base = arch.split(":")[0]
    hsaco = work / "code.hsaco"
    if artifact.suffix == ".bc":
        obj = work / "code.o"
        run([tool("clang++"), "-target", "amdgcn-amd-amdhsa", f"-mcpu={base}", "-c",
             str(artifact), "-o", str(obj)])
        run([tool("ld.lld"), "-shared", str(obj), "-o", str(hsaco)])
        obj.unlink()
    else:
        fat = work / "fatbin.hipfb"
        run(["objcopy", "-O", "binary", "--only-section=.hip_fatbin", str(artifact), str(fat)])
        triple = find_triple(fat.read_bytes(), arch)
        run([tool("clang-offload-bundler"), "-unbundle", "-type=o", f"-input={fat}",
             f"-targets={triple}", f"-output={hsaco}"])
        fat.unlink()
    run_to([tool("llvm-objdump"), "-d", f"--mcpu={base}", str(hsaco)], full)
    run_to([tool("llvm-objdump"), "-t", str(hsaco)], symtab)
    hsaco.unlink()
    return full, symtab


def roster(build, arch):
    """Every device function that existed before DCE/inlining (see DeviceBitcode.cmake)."""
    bc = build / "bitcode" / arch / f"librocshmem_device_{arch}_unopt.bc"
    if not bc.exists():
        sys.exit(f"error: {bc} missing; build the rocshmem_device_bitcode target for {arch}")
    names = set()
    with subprocess.Popen([tool("llvm-dis"), str(bc), "-o", "-"], stdout=subprocess.PIPE,
                          text=True) as p:
        for line in p.stdout:
            m = DEFINE_RE.match(line)
            if m:
                names.add(m.group(1))
    return sorted(names)


# ------------------------------------------------------------------ calls ----

def cmd_calls(a):
    full, symtab = disassemble(Path(a.artifact), a.arch)
    syms = parse_symtab(symtab)
    func_re = re.compile(a.function, re.I)
    callee_re = re.compile(a.callee, re.I) if a.callee else None
    with open(full) as f:
        labels = {m.group(2) for line in f for m in [LABEL_RE.match(line.rstrip("\n"))] if m}
    dem = demangle_all(labels | {n for _, _, n in syms})

    hits = 0
    for label, body in iter_functions(full):
        d = dem.get(label, label)
        if not func_re.search(d):
            continue
        hits += 1
        if hits > a.max:
            continue
        calls = find_calls(body)
        print(f"=== {short(d, 200)}  ({len(calls)} out-of-line call(s))")
        if not calls:
            print("  (none: leaf, or fully inlined)")
        for addr, target in calls:
            if target is None:
                print(f"  call @ 0x{addr:x} -> <unresolved>")
                continue
            sym = resolve_addr(syms, target)
            sd = dem.get(sym, sym) if sym else None
            flag = "  <-- matches --callee" if callee_re and sd and callee_re.search(sd) else ""
            print(f"  call @ 0x{addr:x} -> {sd or '<unknown>'}{flag}")
        print()
    if not hits:
        sys.exit(f"no function matched --function {a.function!r}")
    if hits > a.max:
        print(f"... {hits - a.max} more matching function(s); narrow --function or raise --max")


# ----------------------------------------------------------------- census ----

def classify(names, full, symtab):
    syms = parse_symtab(symtab)
    defined, counts, unresolved = set(), defaultdict(int), 0
    for label, body in iter_functions(full):
        defined.add(label)
        for _, target in find_calls(body):
            if target is None:
                unresolved += 1
                continue
            sym = resolve_addr(syms, target)
            if sym is not None:
                counts[sym] += 1
    dem = demangle_all(set(names) | defined | set(counts))
    rows = []
    for n in names:
        body, c = n in defined, counts.get(n, 0)
        status = ("not_inlined" if c else "kept_uncalled") if body else ("missing" if c else "inlined")
        d = dem.get(n, n)
        rows.append({"mangled": n, "demangled": d, "template_base": template_base_name(d),
                     "status": status, "calls": c})
    return rows, unresolved


def artifact_path(build, arch, artifact):
    if artifact == "library":
        return build / "tests/functional_tests/rocshmem_functional_tests"
    return build / f"librocshmem_device_{arch}.bc"


def census_dir(build):
    tag = re.sub(r"\W+", "_", str(build.resolve())).strip("_")[-120:]
    return RUNS / "census" / tag


def run_census(build, arch, artifact, force=False):
    """Return census rows for one (build, arch, artifact), reusing a CSV if it is fresh."""
    art = artifact_path(build, arch, artifact)
    if not art.exists():
        print(f"note: {art} missing; skipping {artifact}", file=sys.stderr)
        return None
    out = census_dir(build)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"census_{arch}_{artifact}.csv"
    if not force and csv_path.exists() and csv_path.stat().st_mtime >= art.stat().st_mtime:
        print(f"  [{artifact}] cached -> {csv_path}", file=sys.stderr)
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["calls"] = int(r["calls"])
        return rows
    names = roster(build, arch)
    full, symtab = disassemble(art, arch)
    rows, unresolved = classify(names, full, symtab)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CENSUS_FIELDS)
        w.writeheader()
        w.writerows(rows)
    if unresolved:
        print(f"note: {unresolved} unresolvable indirect call(s) not counted", file=sys.stderr)
    return rows


def status_line(rows):
    t = Counter(r["status"] for r in rows)
    return (f"{len(rows)} roster symbols: not_inlined={t['not_inlined']} inlined={t['inlined']} "
            f"kept_uncalled={t['kept_uncalled']} missing={t['missing']}")


def write_group_log(rows, path):
    groups = defaultdict(Counter)
    for r in rows:
        groups[r["template_base"]][r["status"]] += 1
    lines = [status_line(rows), ""]
    for base in sorted(groups, key=lambda b: -sum(groups[b].values())):
        c = groups[base]
        lines.append(f"{base}: {sum(c.values())} -- " + ", ".join(f"{s}={n}" for s, n in sorted(c.items())))
    Path(path).write_text("\n".join(lines) + "\n")


def cmd_census(a):
    build = Path(a.build).resolve()
    for artifact in (["library", "bitcode"] if a.artifact == "both" else [a.artifact]):
        rows = run_census(build, a.arch, artifact, a.force)
        if rows is None:
            continue
        log = census_dir(build) / f"census_{a.arch}_{artifact}.log"
        write_group_log(rows, log)
        print(f"[{artifact}] {status_line(rows)}")
        groups = Counter(r["template_base"] for r in rows)
        for base, n in groups.most_common(a.top):
            print(f"  {n:>4}  {short(base, 120)}")
        print(f"  -> {log}")


def cmd_diff(a):
    build_a, build_b = Path(a.build_a).resolve(), Path(a.build_b).resolve()
    outdir = census_dir(build_b).parent / f"diff_{census_dir(build_a).name}__{census_dir(build_b).name}"
    outdir.mkdir(parents=True, exist_ok=True)
    for artifact in (["library", "bitcode"] if a.artifact == "both" else [a.artifact]):
        ra = run_census(build_a, a.arch, artifact, a.force)
        rb = run_census(build_b, a.arch, artifact, a.force)
        if ra is None or rb is None:
            continue
        base = {r["mangled"]: r for r in ra}
        branch = {r["mangled"]: r for r in rb}
        changed = []
        for m in set(base) | set(branch):
            b_s = base[m]["status"] if m in base else "absent"
            n_s = branch[m]["status"] if m in branch else "absent"
            if b_s != n_s:
                row = branch.get(m) or base[m]
                changed.append({"mangled": m, "demangled": row["demangled"],
                                "template_base": row["template_base"],
                                "from": b_s, "to": n_s})
        out_csv = outdir / f"diff_{a.arch}_{artifact}.csv"
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["mangled", "demangled", "template_base", "from", "to"])
            w.writeheader()
            w.writerows(sorted(changed, key=lambda r: (r["template_base"], r["mangled"])))

        print(f"[{artifact}] {len(changed)} symbol(s) changed status of {len(set(base) | set(branch))}")
        trans = Counter((c["from"], c["to"]) for c in changed)
        for (f_s, t_s), n in trans.most_common():
            flag = "  <-- newly out-of-line" if f_s == "inlined" and t_s in ("not_inlined", "kept_uncalled") else ""
            print(f"  {f_s} -> {t_s}: {n}{flag}")
        groups = defaultdict(list)
        for c in changed:
            groups[c["template_base"]].append(c)
        for base_name in sorted(groups, key=lambda b: -len(groups[b]))[: a.top]:
            g = groups[base_name]
            print(f"  {len(g):>4}  {short(base_name, 110)}  ({', '.join(sorted({c['from'] + '->' + c['to'] for c in g}))})")
        print(f"  -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calls", help="real out-of-line calls made by matching functions")
    c.add_argument("artifact", type=Path)
    c.add_argument("arch")
    c.add_argument("--function", required=True, help="regex on demangled caller name")
    c.add_argument("--callee", help="regex; flag calls whose target matches")
    c.add_argument("--max", type=int, default=20, help="max caller functions to print")
    c.set_defaults(fn=cmd_calls)

    s = sub.add_parser("census", help="classify every device function in one build")
    s.add_argument("build", type=Path)
    s.add_argument("arch")
    s.add_argument("--artifact", choices=["library", "bitcode", "both"], default="both")
    s.add_argument("--top", type=int, default=10, help="template groups to print")
    s.add_argument("--force", action="store_true", help="ignore cached CSV")
    s.set_defaults(fn=cmd_census)

    d = sub.add_parser("diff", help="status changes between two builds (censuses both)")
    d.add_argument("build_a", type=Path)
    d.add_argument("build_b", type=Path)
    d.add_argument("arch")
    d.add_argument("--artifact", choices=["library", "bitcode", "both"], default="both")
    d.add_argument("--top", type=int, default=15)
    d.add_argument("--force", action="store_true", help="re-run both censuses")
    d.set_defaults(fn=cmd_diff)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
