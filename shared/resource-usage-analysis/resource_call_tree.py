#!/usr/bin/env python3
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Per-function AMDGPU resource usage: call trees, dynamic-stack causes,
per-layer wrapper kernels and VGPR hotspots.

A kernel's VGPR/SGPR/AGPR count is the maximum over every function it can
reach, and its scratch size is its own frame plus the deepest callee chain.
`-Rpass-analysis=kernel-resource-usage` (resource_usage_compare.sh) only
reports the kernel-level result. This tool answers "which device function
sets that number, and why is the stack dynamic?":

  link      Link probe kernels against a device bitcode (a library's
            device code as one .bc) with LTO and keep the assembly,
            the code object (with line tables) and, optionally, the
            post-LTO IR. Can generate one wrapper kernel per library
            function ("--layers REGEX") so the fully-inlined cost of each
            layer is measured without touching the source.
  tree      Print each kernel's call tree from the assembly: own and
            propagated VGPR/AGPR/SGPR/scratch per non-inlined function, and
            the recursion / indirect-call / dynamic-stack flags.
  dynstack  Explain why kernels have uses_dynamic_stack=true: which calls
            set the recursion/indirect flags and (with --ir) why LLVM could
            not prove the callee `norecurse`.
  hotspots  Attribute the highest-numbered VGPRs of one function to source
            lines and inlined call chains (needs line tables).
  csv       Dump every function's own/total resources to CSV.
  diff      Compare per-kernel totals and the function that sets them
            between two assembly files.
  json      Kernels, reachable call graph and dynstack causes as JSON (the
            input of resource_usage_dashboard.py's "Call tree" section).
  merge     Combine several `json` outputs (e.g. one per TU) into one.
  layers    Table of the wrapper kernels from `link --layers`.

The assembly is the input for tree/dynstack/csv/diff/json: `clang -S`
output, `ld.lld --lto-emit-asm` output (what `link` writes), or the
assembly a project's own device-code pipeline keeps. Since LLVM 19 the
AMDGPU backend records every function's resources as symbols, e.g.

  .set foo.num_vgpr, max(32, bar.num_vgpr, baz.num_vgpr)
  .set foo.private_seg_size, 16+max(bar.private_seg_size, ...)
  .set foo.has_recursion, or(1, bar.has_recursion, ...)

where the literal is foo's own usage and the symbols are its callees. Only
functions that survive as real calls appear; inlined code is folded into its
caller (use `link --layers` or `hotspots` to split it further).

Uses only the Python standard library plus ROCm LLVM tools
(clang++, ld.lld, llvm-as, llvm-dis, llvm-nm, llvm-objdump,
llvm-symbolizer, llvm-cxxfilt), found under $ROCM_PATH/lib/llvm/bin,
$ROCM_PATH/llvm/bin or PATH.
"""

import argparse
import collections
import csv
import hashlib
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resource_usage_diff import match_key_name  # noqa: E402

###############################################################################
# Tools
###############################################################################


def find_tool(name):
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    for d in (
        os.path.join(rocm, "lib", "llvm", "bin"),
        os.path.join(rocm, "llvm", "bin"),
    ):
        p = os.path.join(d, name)
        if os.access(p, os.X_OK):
            return p
    p = shutil.which(name)
    if p:
        return p
    sys.exit(f"error: cannot find {name} (set ROCM_PATH)")


def run(cmd, **kw):
    print("+ " + " ".join(cmd), file=sys.stderr)
    return subprocess.run(cmd, check=True, **kw)


_DEMANGLE_CACHE = {}


def demangle_all(names):
    todo = [n for n in names if n not in _DEMANGLE_CACHE]
    if todo:
        out = subprocess.run(
            [find_tool("llvm-cxxfilt")],
            input="\n".join(todo),
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        if len(out) != len(todo):
            out = todo
        _DEMANGLE_CACHE.update(zip(todo, out))
    return {n: _DEMANGLE_CACHE[n] for n in names}


def demangle(name):
    return demangle_all([name])[name]


def short(s, n):
    return s if n <= 0 or len(s) <= n else s[: n - 3] + "..."


###############################################################################
# Resource-symbol expressions
###############################################################################

KEYS = (
    "num_vgpr",
    "num_agpr",
    "numbered_sgpr",
    "num_named_barrier",
    "private_seg_size",
    "uses_vcc",
    "uses_flat_scratch",
    "has_dyn_sized_stack",
    "has_recursion",
    "has_indirect_call",
)

_TOKEN = re.compile(
    r"\s*(?:(0x[0-9a-fA-F]+|\d+)|([A-Za-z_.$][\w.$@]*)|(<<|>>|[-+*/%&|^(),!~<>]))"
)


def _tokenize(s):
    pos, out = 0, []
    s = s.strip()
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m:
            raise ValueError(f"cannot tokenize {s[pos:]!r}")
        num, ident, op = m.groups()
        out.append(("n", int(num, 0)) if num else ("i", ident) if ident else ("o", op))
        pos = m.end()
    return out


class Expr:
    """Tiny parser for the MC expressions the AMDGPU backend emits."""

    BIN = {
        "|": 1,
        "^": 2,
        "&": 3,
        "<<": 4,
        ">>": 4,
        "+": 5,
        "-": 5,
        "*": 6,
        "/": 6,
        "%": 6,
    }

    def __init__(self, text):
        self.text = text
        self.toks = _tokenize(text)
        self.i = 0
        self.ast = self._expr(0)

    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def _next(self):
        t = self._peek()
        self.i += 1
        return t

    def _primary(self):
        kind, val = self._next()
        if kind == "n":
            return ("n", val)
        if kind == "o" and val == "(":
            e = self._expr(0)
            self._next()
            return e
        if kind == "o" and val in "-~!":
            return ("u", val, self._primary())
        if kind == "i":
            if self._peek() == ("o", "("):
                self._next()
                args = []
                if self._peek() != ("o", ")"):
                    while True:
                        args.append(self._expr(0))
                        if self._next() != ("o", ","):
                            break
                else:
                    self._next()
                return ("f", val, args)
            return ("s", val)
        raise ValueError(f"unexpected token {val!r} in {self.text!r}")

    def _expr(self, min_prec):
        lhs = self._primary()
        while True:
            kind, op = self._peek()
            prec = self.BIN.get(op) if kind == "o" else None
            if prec is None or prec < min_prec:
                return lhs
            self._next()
            lhs = ("b", op, lhs, self._expr(prec + 1))

    def symbols(self, node=None):
        node = self.ast if node is None else node
        if node[0] == "s":
            yield node[1]
        elif node[0] == "u":
            yield from self.symbols(node[2])
        elif node[0] == "b":
            yield from self.symbols(node[2])
            yield from self.symbols(node[3])
        elif node[0] == "f":
            for a in node[2]:
                yield from self.symbols(a)

    @staticmethod
    def _binop(op, a, b):
        # Only the selected operation may be evaluated: e.g. `a << b` raises
        # for a negative b that is perfectly valid for `a + b`.
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return a // b if b else 0
        if op == "%":
            return a % b if b else 0
        if op == "&":
            return a & b
        if op == "|":
            return a | b
        if op == "^":
            return a ^ b
        if op == "<<":
            return a << b if b >= 0 else a >> -b
        if op == ">>":
            return a >> b if b >= 0 else a << -b
        raise ValueError(f"unknown operator {op!r}")

    def eval(self, resolve, node=None, helpers=None):
        """Value of the expression; resolve(symbol) gives a symbol's value,
        helpers maps target-dependent function names (e.g. totalnumvgprs)
        to a callable taking the evaluated arguments."""
        node = self.ast if node is None else node
        t = node[0]
        if t == "n":
            return node[1]
        if t == "s":
            return resolve(node[1])
        if t == "u":
            v = self.eval(resolve, node[2], helpers)
            return -v if node[1] == "-" else (~v if node[1] == "~" else int(not v))
        if t == "b":
            a = self.eval(resolve, node[2], helpers)
            b = self.eval(resolve, node[3], helpers)
            return self._binop(node[1], a, b)
        name, args = node[1], [self.eval(resolve, a, helpers) for a in node[2]]
        if helpers and name in helpers:
            return helpers[name](args)
        if name == "max":
            return max(args, default=0)
        if name == "or":
            return int(any(args))
        if name == "alignto":
            return (
                -(-args[0] // args[1]) * args[1]
                if len(args) == 2 and args[1]
                else args[0]
            )
        return max(args, default=0)  # unknown helper: conservative


###############################################################################
# Assembly model
###############################################################################

SET_RE = re.compile(r"^\s*\.set\s+([^,\s]+),\s*(.+?)\s*$")
# e.g. .amdgcn_target "amdgcn-amd-amdhsa--gfx950:sramecc+:xnack-" or, in
# newer LLVM, "amdgpu9.50-amd-amdhsa-unknown-gfx950"
TARGET_RE = re.compile(r'^\s*\.amdgcn_target\s+"([^"]*)"')
GFX_RE = re.compile(r"\bgfx[0-9a-f]+")
KD_FIELDS = (
    "next_free_vgpr",
    "next_free_sgpr",
    "accum_offset",
    "private_segment_fixed_size",
    "uses_dynamic_stack",
    "group_segment_fixed_size",
)


def canon(sym):
    """'.L_Zfoo' -> '_Zfoo'"""
    return sym[2:] if sym.startswith(".L") else sym


class AsmModel:
    def __init__(self, path):
        self.path = path
        self.sets = {}  # full symbol -> Expr
        self.funcs = collections.OrderedDict()  # canon fn -> {key: full symbol}
        self.kernels = collections.OrderedDict()  # canon kernel -> {kd field: text}
        self.target = ""  # .amdgcn_target, if the assembly has one
        self._load()
        self._val = {}
        self._own = {}
        gfx = GFX_RE.search(self.target)
        if gfx:
            # gfx908 is the one target with AGPRs in a bank of their own.
            self.separate_agprs = gfx.group(0) == "gfx908"
        else:
            # Only gfx90a and later kernel descriptors have accum_offset (the
            # start of the AGPRs in the shared register file); the targets
            # without it and with AGPRs at all are gfx908.
            self.separate_agprs = bool(self.kernels) and not any(
                "accum_offset" in kd for kd in self.kernels.values()
            )
        self._helpers = {"totalnumvgprs": self._totalnumvgprs}

    def total_vgprs(self, vgpr, agpr):
        """VGPRs a wave allocates, which is what limits occupancy (LLVM's
        getTotalNumVGPRs). From gfx90a on, AGPRs share the register file with
        the arch VGPRs and start at the next multiple of 4 after them; gfx908
        has a separate AGPR bank of the same size, so the larger of the two
        counts."""
        if not agpr:
            return vgpr
        if self.separate_agprs:
            return max(vgpr, agpr)
        return -(-vgpr // 4) * 4 + agpr

    def _totalnumvgprs(self, args):
        # The MC expression is totalnumvgprs(<AGPRs>, <VGPRs>).
        if len(args) != 2:
            return max(args, default=0)
        return self.total_vgprs(args[1], args[0])

    def _load(self):
        kd = None
        key_re = re.compile(r"^(.*)\.(" + "|".join(KEYS) + r")$")
        with open(self.path, errors="replace") as f:
            for line in f:
                if ".amdgcn_target" in line:
                    m = TARGET_RE.match(line)
                    if m:
                        self.target = m.group(1)
                elif ".set" in line:
                    m = SET_RE.match(line)
                    if not m:
                        continue
                    sym, text = m.groups()
                    km = key_re.match(sym)
                    if not km:
                        # module-level helpers, e.g. amdgpu.max_num_vgpr
                        if sym.startswith("amdgpu."):
                            self.sets[sym] = Expr(text)
                        continue
                    self.sets[sym] = Expr(text)
                    self.funcs.setdefault(canon(km.group(1)), {})[km.group(2)] = sym
                elif ".amdhsa_" in line:
                    s = line.strip()
                    if s.startswith(".amdhsa_kernel "):
                        kd = canon(s.split(None, 1)[1])
                        self.kernels[kd] = {}
                    elif s.startswith(".end_amdhsa_kernel"):
                        kd = None
                    elif kd is not None:
                        parts = s.split(None, 1)
                        field = parts[0][len(".amdhsa_") :]
                        if field in KD_FIELDS and len(parts) == 2:
                            self.kernels[kd][field] = parts[1]
        if not self.funcs:
            sys.exit(
                f"error: no per-function resource symbols in {self.path}. "
                "Is this AMDGPU assembly from LLVM >= 19 (clang -S or ld.lld --lto-emit-asm)?"
            )

    # Total = what the assembler resolves the symbol to (includes callees).
    def value(self, sym, _stack=()):
        if sym in self._val:
            return self._val[sym]
        e = self.sets.get(sym)
        if e is None or sym in _stack:
            return 0
        v = e.eval(lambda s: self.value(s, _stack + (sym,)), helpers=self._helpers)
        self._val[sym] = v
        return v

    # Own = the expression with every callee symbol taken as 0.
    def own(self, fn, key):
        sym = self.funcs.get(fn, {}).get(key)
        if sym is None:
            return 0
        k = (fn, key)
        if k not in self._own:
            self._own[k] = self.sets[sym].eval(lambda s: 0, helpers=self._helpers)
        return self._own[k]

    def total(self, fn, key):
        sym = self.funcs.get(fn, {}).get(key)
        return self.value(sym) if sym else 0

    def callees(self, fn):
        sym = self.funcs.get(fn, {}).get("num_vgpr")
        if sym is None:
            return []
        out = []
        for s in self.sets[sym].symbols():
            c = canon(s.rsplit(".", 1)[0]) if s.endswith(".num_vgpr") else None
            if c and c != fn and c not in out:
                out.append(c)
        return out

    def reachable(self, roots):
        seen, stack = set(), list(roots)
        while stack:
            f = stack.pop()
            if f not in seen:
                seen.add(f)
                stack.extend(self.callees(f))
        return seen

    def is_external(self, fn):
        # A callee referenced but never defined here: an external
        # declaration the backend knows nothing about.
        return fn not in self.funcs

    def kernel_total_vgpr(self, k):
        """The kernel descriptor's next_free_vgpr (what the hardware
        allocates), else the same from the kernel's VGPR and AGPR totals."""
        kd = self.kd_int(k, "next_free_vgpr")
        if kd is not None:
            return kd
        return self.total_vgprs(self.total(k, "num_vgpr"), self.total(k, "num_agpr"))

    def kd_int(self, k, field):
        text = self.kernels.get(k, {}).get(field)
        if text is None:
            return None
        try:
            return Expr(text).eval(lambda s: self.value(s), helpers=self._helpers)
        except ValueError:
            return None

    def peak_path(self, fn, key="num_vgpr"):
        """Chain of callees that sets fn's total (first match at each level)."""
        path, seen = [fn], {fn}
        cur = fn
        while True:
            t = self.total(cur, key)
            if self.own(cur, key) >= t:
                return path
            nxt = next(
                (
                    c
                    for c in self.callees(cur)
                    if c not in seen and self.total(c, key) == t
                ),
                None,
            )
            if nxt is None:
                return path
            path.append(nxt)
            seen.add(nxt)
            cur = nxt

    def select_kernels(self, regex):
        names = list(self.kernels) or [
            f for f in self.funcs if not self._is_callee_anywhere(f)
        ]
        if not regex:
            return names
        dem = demangle_all(names)
        r = re.compile(regex)
        return [k for k in names if r.search(k) or r.search(dem[k])]

    def _is_callee_anywhere(self, fn):
        if not hasattr(self, "_callee_set"):
            self._callee_set = {c for f in self.funcs for c in self.callees(f)}
        return fn in self._callee_set


###############################################################################
# tree
###############################################################################


def flags(m, fn, own=True):
    get = m.own if own else m.total
    out = []
    if get(fn, "has_recursion"):
        out.append("REC")
    if get(fn, "has_indirect_call"):
        out.append("INDIRECT")
    if get(fn, "has_dyn_sized_stack"):
        out.append("ALLOCA")
    if m.is_external(fn):
        out.append("EXTERNAL")
    return out


def cmd_tree(a):
    m = AsmModel(a.asm)
    kernels = m.select_kernels(a.kernel)
    if not kernels:
        sys.exit("no kernel matched")
    dem = demangle_all(sorted(m.reachable(kernels)))
    w = a.width

    print(
        "own/total per non-inlined function; total = max over callees (scratch: own + deepest callee)."
    )
    print(
        "REC = has_recursion (forces a dynamic stack), INDIRECT = indirect call, "
        "ALLOCA = dynamically sized stack object, EXTERNAL = no definition in this module.\n"
    )
    for k in kernels:
        kv = m.kernel_total_vgpr(k)
        dyn = _kernel_dyn(m, k)
        path = m.peak_path(k)
        print(f"== {dem[k]}")
        print(
            f"   VGPR {m.total(k, 'num_vgpr')}  AGPR {m.total(k, 'num_agpr')}  (allocated {kv})"
            f"  SGPR {m.total(k, 'numbered_sgpr')}  scratch {m.total(k, 'private_seg_size')} B"
            f"  dynamic_stack {bool(dyn)}"
        )
        if len(path) > 1:
            print(
                f"   VGPR peak set by: {dem[path[-1]]}  ({' -> '.join(short(dem[p], 40) for p in path)})"
            )
        _walk(m, k, 0, (), a, dem, set(path), w)
        print()


def _walk(m, fn, depth, stack, a, dem, peak, w):
    tv = m.total(fn, "num_vgpr")
    if depth and tv < a.min_vgpr and not (a.show_flags and flags(m, fn, own=False)):
        return
    mark = "*" if fn in peak else " "
    fl = " ".join(flags(m, fn))
    cyc = " (cycle)" if fn in stack else ""
    agpr = m.own(fn, "num_agpr")
    print(
        f"{mark}{'  ' * depth}{m.own(fn, 'num_vgpr'):>3}/{tv:<3} vgpr"
        f"{f' +{agpr}a' if agpr else '':>5}"
        f"  {m.own(fn, 'numbered_sgpr'):>3}/{m.total(fn, 'numbered_sgpr'):<3} sgpr"
        f"  {m.own(fn, 'private_seg_size'):>4}/{m.total(fn, 'private_seg_size'):<4} B"
        f"  {short(dem.get(fn, fn), w)}{'  [' + fl + ']' if fl else ''}{cyc}"
    )
    if cyc or depth >= a.depth:
        return
    kids = sorted(m.callees(fn), key=lambda c: (-m.total(c, "num_vgpr"), c))
    for c in kids:
        _walk(m, c, depth + 1, stack + (fn,), a, dem, peak, w)


###############################################################################
# csv / diff
###############################################################################


def cmd_csv(a):
    m = AsmModel(a.asm)
    dem = demangle_all(list(m.funcs))
    kernels = set(m.kernels)
    with open(a.output, "w", newline="") if a.output != "-" else sys.stdout as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "Function",
                "Demangled",
                "IsKernel",
                "OwnVGPR",
                "TotalVGPR",
                "OwnAGPR",
                "TotalAGPR",
                "OwnSGPR",
                "TotalSGPR",
                "OwnScratch",
                "TotalScratch",
                "OwnRecursion",
                "TotalRecursion",
                "OwnIndirect",
                "TotalIndirect",
                "NumCallees",
                "VGPRPeakFunction",
            ]
        )
        for fn in m.funcs:
            path = m.peak_path(fn)
            wr.writerow(
                [
                    fn,
                    dem[fn],
                    int(fn in kernels),
                    m.own(fn, "num_vgpr"),
                    m.total(fn, "num_vgpr"),
                    m.own(fn, "num_agpr"),
                    m.total(fn, "num_agpr"),
                    m.own(fn, "numbered_sgpr"),
                    m.total(fn, "numbered_sgpr"),
                    m.own(fn, "private_seg_size"),
                    m.total(fn, "private_seg_size"),
                    m.own(fn, "has_recursion"),
                    m.total(fn, "has_recursion"),
                    m.own(fn, "has_indirect_call"),
                    m.total(fn, "has_indirect_call"),
                    len(m.callees(fn)),
                    dem.get(path[-1], path[-1]),
                ]
            )


def cmd_layers(a):
    """Table of the wrapper kernels written by `link --layers`."""
    m = AsmModel(os.path.join(a.dir, "probe.s"))
    rows = []
    with open(os.path.join(a.dir, "layers.tsv")) as f:
        for line in f:
            k, mangled, dem = line.rstrip("\n").split("\t")
            if k not in m.kernels and k not in m.funcs:
                continue
            r = _kernel_row(m, k)
            peak = r["peak"]
            peak = demangle(peak) if peak.startswith("_") else peak
            if peak == "(kernel body)":
                peak = "(inlined into the wrapper)"
            elif peak.split("(")[0] == dem.split("(")[0]:
                peak = "(itself, not inlined)"
            rows.append((dem.split("(")[0], r, peak))
    if a.sort == "vgpr":
        rows.sort(key=lambda x: (-x[1]["vgpr"], x[0]))
    else:
        rows.sort(key=lambda x: (x[0].split("::")[-1].split("<")[0], x[0]))
    print(
        f"{'layer (fully inlined into a wrapper kernel)':{a.width}} {'VGPR':>4} {'AGPR':>4} {'SGPR':>4} "
        f"{'scr':>4} {'dyn':>3}  VGPR peak set by"
    )
    for name, r, peak in rows:
        print(
            f"{short(name, a.width):{a.width}} {r['vgpr']:>4} {r['agpr']:>4} {r['sgpr']:>4} {r['scratch']:>4} "
            f"{r['dyn']:>3}  {short(peak, 60)}"
        )


def _kernel_dyn(m, k):
    dyn = m.kd_int(k, "uses_dynamic_stack")
    if dyn is None:
        dyn = int(
            bool(
                m.total(k, "has_recursion")
                or m.total(k, "has_indirect_call")
                or m.total(k, "has_dyn_sized_stack")
            )
        )
    return dyn


def _kernel_row(m, k):
    path = m.peak_path(k)
    return {
        "vgpr": m.total(k, "num_vgpr"),
        "agpr": m.total(k, "num_agpr"),
        "alloc": m.kernel_total_vgpr(k),
        "sgpr": m.total(k, "numbered_sgpr"),
        "scratch": m.total(k, "private_seg_size"),
        "dyn": _kernel_dyn(m, k),
        "peak": path[-1] if len(path) > 1 else "(kernel body)",
    }


def pair_kernels(ka, kb):
    """-> ([(name in A, name in B)], only in A, only in B). Kernels match by
    name without the ".intern.<hash>" suffix internal-linkage kernels get
    (resource_usage_diff.match_key_name: the hash changes with the build's
    paths); by their exact name where that is ambiguous."""
    ga, gb = collections.defaultdict(list), collections.defaultdict(list)
    for k in ka:
        ga[match_key_name(k)].append(k)
    for k in kb:
        gb[match_key_name(k)].append(k)
    pairs, only_a, only_b = [], [], []
    for key in dict.fromkeys(list(ga) + list(gb)):
        la, lb = ga.get(key, []), gb.get(key, [])
        if len(la) == 1 and len(lb) == 1:
            pairs.append((la[0], lb[0]))
            continue
        pairs += [(k, k) for k in la if k in lb]
        only_a += [k for k in la if k not in lb]
        only_b += [k for k in lb if k not in la]
    return pairs, only_a, only_b


def cmd_diff(a):
    ma, mb = AsmModel(a.asm_a), AsmModel(a.asm_b)
    ka, kb = ma.select_kernels(a.kernel), mb.select_kernels(a.kernel)
    pairs, only_a, only_b = pair_kernels(ka, kb)
    dem = demangle_all(sorted(set(ka) | set(kb)))
    rows = []
    for k, k_b in pairs:
        ra, rb = _kernel_row(ma, k), _kernel_row(mb, k_b)
        # Sort by the allocated VGPRs (see AsmModel.total_vgprs), which is
        # what limits occupancy: a change that moves registers from AGPRs to
        # arch VGPRs can raise VGPR while lowering the allocation.
        rows.append((rb["alloc"] - ra["alloc"], k, ra, rb))
    rows.sort(key=lambda r: (r[0], r[1]))
    print(
        "dAlloc = change in allocated VGPRs (the kernel descriptor's next_free_vgpr: "
        "arch VGPRs aligned to 4 + AGPRs from gfx90a on, the larger of the two on gfx908)"
    )
    print(
        f"{'dAlloc':>6} {'Alloc':>9} {'VGPR':>9} {'AGPR':>7} {'SGPR':>9} {'scratch':>11} {'dyn':>5}  kernel"
    )
    for d, k, ra, rb in rows:
        if a.changed_only and all(
            ra[x] == rb[x] for x in ("vgpr", "agpr", "sgpr", "scratch", "dyn")
        ):
            continue
        print(
            f"{d:>+6} {ra['alloc']:>4}>{rb['alloc']:<4} {ra['vgpr']:>4}>{rb['vgpr']:<4}"
            f" {ra['agpr']:>3}>{rb['agpr']:<3}"
            f" {ra['sgpr']:>4}>{rb['sgpr']:<4} {ra['scratch']:>5}>{rb['scratch']:<5}"
            f" {ra['dyn']}>{rb['dyn']}  {short(dem[k], a.width)}"
        )
        if ra["peak"] != rb["peak"] or a.verbose:
            pa = demangle(ra["peak"]) if ra["peak"].startswith("_") else ra["peak"]
            pb = demangle(rb["peak"]) if rb["peak"].startswith("_") else rb["peak"]
            print(f"{'':>62}peak: {short(pa, 60)} -> {short(pb, 60)}")
    for label, lst in (("only in A", only_a), ("only in B", only_b)):
        for k in lst:
            print(f"  [{label}] {short(dem[k], a.width)}")


###############################################################################
# dynstack
###############################################################################

DEFINE_RE = re.compile(r"^(?:define|declare)\s+(.*?)@(\"[^\"]+\"|[\w.$]+)\((.*)$")
ATTR_RE = re.compile(r"^attributes #(\d+) = \{(.*)\}\s*$")
CALL_RE = re.compile(
    r"\b(?:call|invoke)\b[^@%]*?(?:(asm\s+(?:sideeffect\s+)?\")|@(\"[^\"]+\"|[\w.$]+)\(|(%[\w.]+)\()"
)


class IRModel:
    """Function attributes, linkage and call sites from a textual .ll (or .bc)."""

    def __init__(self, path):
        if path.endswith(".bc"):
            text = subprocess.run(
                [find_tool("llvm-dis"), path, "-o", "-"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            lines = text.splitlines()
        else:
            with open(path, errors="replace") as f:
                lines = f.read().splitlines()
        attrs = {}
        for line in lines:
            if line.startswith("attributes #"):
                m = ATTR_RE.match(line)
                if m:
                    attrs[m.group(1)] = set(m.group(2).split())
        self.fns = {}
        cur = None
        for line in lines:
            if line.startswith("define ") or line.startswith("declare "):
                m = DEFINE_RE.match(line)
                if not m:
                    continue
                pre, name, rest = m.groups()
                name = name.strip('"')
                tail = rest[rest.rfind(")") :] if ")" in rest else rest
                at = set()
                for g in re.findall(r"#(\d+)", tail):
                    at |= attrs.get(g, set())
                info = {
                    "linkage": pre,
                    "decl": line.startswith("declare "),
                    "norecurse": "norecurse" in at,
                    "nocallback": "nocallback" in at,
                    "asm": 0,
                    "indirect": 0,
                    "calls": collections.Counter(),
                }
                self.fns[name] = info
                cur = None if info["decl"] else info
                continue
            if cur is None:
                continue
            if line.startswith("}"):
                cur = None
                continue
            if "call " in line or "invoke " in line:
                for asm, callee, ind in CALL_RE.findall(line):
                    if asm:
                        cur["asm"] += 1
                    elif ind:
                        cur["indirect"] += 1
                    elif callee:
                        cur["calls"][callee.strip('"')] += 1
        self.callers = collections.defaultdict(set)
        for f, info in self.fns.items():
            for c in info["calls"]:
                self.callers[c].add(f)

    def ok(self, fn):
        """Would LLVM's bottom-up norecurse inference accept a call to fn?"""
        info = self.fns.get(fn)
        if info is None:
            return False
        return info["norecurse"] or (info["decl"] and info["nocallback"])

    def internal(self, fn):
        lk = self.fns.get(fn, {}).get("linkage", "")
        return lk.startswith("internal") or lk.startswith("private")

    def interposable(self, fn):
        lk = self.fns.get(fn, {}).get("linkage", "").split()
        return any(x in ("weak", "linkonce", "extern_weak", "common") for x in lk)

    def reasons(self, fn):
        """Why LLVM could not mark fn norecurse (bottom-up and top-down)."""
        info = self.fns.get(fn)
        if info is None:
            return ["not in IR"]
        if info["norecurse"]:
            return []
        if info["decl"]:
            return [
                "declaration without norecurse/nocallback"
                + (
                    " (intrinsic)"
                    if fn.startswith("llvm.")
                    else " (no body visible to LTO)"
                )
            ]
        r = []
        if self.interposable(fn):
            r.append(
                "interposable linkage ("
                + info["linkage"].strip()
                + "): may be replaced at link/load time"
            )
        if info["asm"]:
            r.append(
                f"contains {info['asm']} inline-asm call(s): bottom-up inference treats asm as an unknown callee"
            )
        if info["indirect"]:
            r.append(f"{info['indirect']} indirect call(s)")
        if fn in info["calls"]:
            r.append("directly self-recursive")
        bad = [c for c in info["calls"] if c != fn and not self.ok(c)]
        intr = [c for c in bad if c.startswith("llvm.")]
        bad = [c for c in bad if not c.startswith("llvm.")]
        if intr:
            r.append(
                "calls intrinsic(s) without norecurse/nocallback: "
                + ", ".join(sorted(intr)[:6])
            )
        if bad:
            r.append(
                "calls non-norecurse: "
                + ", ".join(bad[:6])
                + (" ..." if len(bad) > 6 else "")
            )
        if not self.internal(fn):
            r.append(
                "not internal (exported/visible): top-down inference needs every caller known"
            )
        else:
            nr = [
                c
                for c in self.callers.get(fn, ())
                if not self.fns.get(c, {}).get("norecurse")
            ]
            if nr:
                r.append(
                    f"top-down blocked by {len(nr)} non-norecurse caller(s), e.g. "
                    + ", ".join(nr[:3])
                )
        return r or ["unknown (no norecurse attribute)"]


DYN_FLAGS = ("has_recursion", "has_indirect_call", "has_dyn_sized_stack")


def analyze_dynstack(m, ir, kernels, include_all=False):
    """-> (entries, blame, n_dyn). One entry per kernel (only dynamic-stack
    kernels unless include_all) listing every reachable function whose *own*
    recursion/indirect/alloca flag is set and, with IR, why each surviving
    callee is not norecurse. blame counts (callee, reason head) per call edge."""
    blame = collections.Counter()
    entries, n_dyn = [], 0
    for k in kernels:
        dyn = _kernel_dyn(m, k)
        n_dyn += bool(dyn)
        if not dyn and not include_all:
            continue
        seen, order, stack = set(), [], [k]
        while stack:
            f = stack.pop()
            if f in seen:
                continue
            seen.add(f)
            order.append(f)
            stack.extend(reversed(m.callees(f)))
        sources = []
        for f in order:
            own = [x for x in DYN_FLAGS if m.own(f, x)]
            if not own:
                continue
            src = {"fn": f, "own": own, "in_ir": None, "indirect": 0, "calls": []}
            sources.append(src)
            if ir is None:
                continue
            info = ir.fns.get(f)
            src["in_ir"] = info is not None
            if info is None:
                continue
            src["indirect"] = info["indirect"]
            # Calls that survived to codegen are the ones in the asm callee list.
            for c in m.callees(f):
                if ir.ok(c):
                    continue
                reasons = ir.reasons(c)
                src["calls"].append({"callee": c, "reasons": reasons})
                for r in reasons:
                    blame[(c, r.split(":")[0])] += 1
        entries.append(
            {
                "kernel": k,
                "dyn": dyn,
                "flags": {x: m.total(k, x) for x in DYN_FLAGS},
                "sources": sources,
            }
        )
    return entries, blame, n_dyn


def cmd_dynstack(a):
    m = AsmModel(a.asm)
    ir = IRModel(a.ir) if a.ir else None
    kernels = m.select_kernels(a.kernel)
    dem_all = demangle_all(list(m.funcs))

    def d(x):
        return short(dem_all.get(x) or demangle(x), a.width)

    entries, blame, n_dyn = analyze_dynstack(m, ir, kernels, a.all)
    for e in entries:
        fl = e["flags"]
        print(
            f"== {d(e['kernel'])}  dynamic_stack={bool(e['dyn'])}  recursion={fl['has_recursion']}"
            f" indirect={fl['has_indirect_call']} alloca={fl['has_dyn_sized_stack']}"
        )
        for src in e["sources"]:
            print(f"   {d(src['fn'])}: own {', '.join(src['own'])}")
            if src["in_ir"] is False:
                print("      (not found in IR)")
                continue
            if src["indirect"]:
                print(f"      {src['indirect']} indirect call(s)")
            for call in src["calls"]:
                print(f"      -> calls {d(call['callee'])} which is not norecurse:")
                for r in call["reasons"]:
                    print(f"           - {r}")
        print()
    print(f"{n_dyn} of {len(kernels)} kernel(s) use a dynamic stack")
    _print_blame(blame, a, d, ir is None and n_dyn)


def _print_blame(blame, a, d, hint_ir):
    if blame:
        print(
            "== callees that keep norecurse from being inferred (count of call edges):"
        )
        for (c, r), n in blame.most_common(a.top):
            print(f"  {n:>4}  {d(c)}: {r}")
    if hint_ir:
        print(
            "(pass --ir <the module's .ll/.bc>, e.g. postlto.bc from `link --save-ir`, "
            "to see why each callee is not norecurse)"
        )


###############################################################################
# json (machine-readable tree + dynstack, for resource_usage_dashboard.py)
###############################################################################


def cmd_json(a):
    import json

    m = AsmModel(a.asm)
    ir = IRModel(a.ir) if a.ir else None
    kernels = m.select_kernels(a.kernel)
    reach = m.reachable(kernels)
    dem = demangle_all(sorted(reach))
    keys = ("num_vgpr", "num_agpr", "numbered_sgpr", "private_seg_size")
    funcs = {}
    for f in sorted(reach):
        funcs[f] = {
            "d": dem[f],
            "own": [m.own(f, x) for x in keys],
            "tot": [m.total(f, x) for x in keys],
            "fl": flags(m, f),
            "tfl": flags(m, f, own=False),
            "c": m.callees(f),
        }
    krows = []
    for k in kernels:
        r = _kernel_row(m, k)
        del r["peak"]
        r["m"] = k
        r["peak_path"] = m.peak_path(k)
        krows.append(r)
    entries, blame, n_dyn = analyze_dynstack(m, ir, kernels)
    out = {
        "version": 1,
        "has_ir": ir is not None,
        "funcs": funcs,
        "kernels": krows,
        "dynstack": entries,
        "n_dyn": n_dyn,
        "blame": [[c, r, n] for (c, r), n in blame.most_common()],
    }
    with open(a.output, "w") if a.output != "-" else sys.stdout as f:
        json.dump(out, f, separators=(",", ":"))


def cmd_merge(a):
    """Combine `json` outputs of several assembly files (e.g. one per TU) into
    one, for the dashboard. Each file is its own module, so a function defined
    in several of them (a shared helper) appears once, with the numbers of the
    first file that has it."""
    import json

    out = {
        "version": 1,
        "has_ir": False,
        "funcs": {},
        "kernels": [],
        "dynstack": [],
        "n_dyn": 0,
        "blame": [],
    }
    blame = collections.Counter()
    differing = set()
    for path in a.inputs:
        with open(path) as f:
            d = json.load(f)
        out["has_ir"] = out["has_ir"] or d.get("has_ir", False)
        for fn, info in d.get("funcs", {}).items():
            if fn not in out["funcs"]:
                out["funcs"][fn] = info
            elif out["funcs"][fn] != info:
                differing.add(fn)
        out["kernels"] += d.get("kernels", [])
        out["dynstack"] += d.get("dynstack", [])
        out["n_dyn"] += d.get("n_dyn", 0)
        for c, r, n in d.get("blame", []):
            blame[(c, r)] += n
    out["blame"] = [[c, r, n] for (c, r), n in blame.most_common()]
    if differing:
        print(
            f"warning: {len(differing)} function(s) differ between inputs (e.g. "
            f"internal-linkage helpers compiled differently per TU); the first "
            f"input's numbers are kept: {', '.join(sorted(differing)[:5])}",
            file=sys.stderr,
        )
    with open(a.output, "w") if a.output != "-" else sys.stdout as f:
        json.dump(out, f, separators=(",", ":"))


###############################################################################
# hotspots
###############################################################################

VREG_RE = re.compile(r"(?<![\w\[])([va])(\d+)\b|([va])\[(\d+):(\d+)\]")


def cmd_hotspots(a):
    objdump = find_tool("llvm-objdump")
    out = subprocess.run(
        [objdump, "-d", "--no-show-raw-insn", "--symbolize-operands", a.code_object],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    funcs = collections.OrderedDict()
    cur = None
    hdr = re.compile(r"^([0-9a-fA-F]+) <(.+)>:$")
    addr_re = re.compile(r"//\s*([0-9a-fA-F]+):?")
    for line in out.splitlines():
        h = hdr.match(line)
        if h:
            if re.fullmatch(r"L\d+", h.group(2)):
                continue  # branch-target label from --symbolize-operands
            cur = h.group(2)
            funcs[cur] = []
            continue
        if cur is None or not line.startswith("\t"):
            continue
        am = addr_re.search(line)
        if not am:
            continue
        insn = line.split("//")[0].strip()
        funcs[cur].append((int(am.group(1), 16), insn))
    r = re.compile(a.function)
    dem = demangle_all(list(funcs))
    targets = [f for f in funcs if r.search(f) or r.search(dem[f])]
    if not targets:
        sys.exit(f"no function matching {a.function!r} in {a.code_object}")
    sym = find_tool("llvm-symbolizer")
    for f in targets:
        insns = funcs[f]
        regs = []
        for addr, insn in insns:
            hi = {"v": -1, "a": -1}
            for k1, n1, k2, lo, hi2 in VREG_RE.findall(
                insn.split(" ", 1)[1] if " " in insn else ""
            ):
                if k1:
                    hi[k1] = max(hi[k1], int(n1))
                else:
                    hi[k2] = max(hi[k2], int(hi2))
            regs.append((addr, insn, hi["v"], hi["a"]))
        peak_v = max((x[2] for x in regs), default=-1)
        if peak_v < 0:
            print(f"== {dem[f]}: no VGPR use")
            continue
        cut = max(0, peak_v + 1 - a.top_regs)
        hot = [x for x in regs if x[2] >= cut]
        print(f"== {short(dem[f], a.width)}")
        print(
            f"   {len(insns)} instructions, highest VGPR v{peak_v}; "
            f"{len(hot)} instructions touch v{cut}..v{peak_v} (the top {a.top_regs})"
        )
        print(
            "   The allocator hands out low registers first, so high-numbered registers show up\n"
            "   where pressure peaks. Attribution below is innermost source line + inline chain."
        )
        res = subprocess.run(
            [
                sym,
                "--inlining",
                "--functions=linkage",
                "--demangle",
                "--obj",
                a.code_object,
            ],
            input="\n".join(hex(x[0]) for x in hot),
            capture_output=True,
            text=True,
        ).stdout
        blocks = [b for b in res.strip().split("\n\n")]
        by_loc = collections.Counter()
        by_frame = collections.Counter()
        examples = {}
        for (addr, insn, _, _), blk in zip(hot, blocks):
            lines = blk.splitlines()
            frames = [
                (lines[i], lines[i + 1] if i + 1 < len(lines) else "??:0")
                for i in range(0, len(lines), 2)
            ]
            if not frames or frames[0][1].startswith("??"):
                key = ("(no line info)", "")
            else:
                inner = frames[0]
                chain = " <- ".join(short(fn, 40) for fn, _ in frames[1 : a.chain + 1])
                key = (
                    f"{_trim(inner[1], a.strip_prefix)}  {short(inner[0], 50)}",
                    chain,
                )
            by_loc[key] += 1
            examples.setdefault(key, insn)
            for fn, _ in frames:
                by_frame[fn] += 1
        print(f"\n   {'#insn':>5}  source location (innermost)  [inlined into ...]")
        for (loc, chain), n in by_loc.most_common(a.top):
            print(f"   {n:>5}  {loc}" + (f"\n          [{chain}]" if chain else ""))
            if a.examples:
                print(f"          e.g. {short(examples[(loc, chain)], 90)}")
        print(f"\n   {'#insn':>5}  inlined function on the stack of hot instructions")
        for fn, n in by_frame.most_common(a.top):
            print(f"   {n:>5}  {short(fn, a.width)}")
        if not any(k[0] != "(no line info)" for k in by_loc):
            print(
                "\n   no line info: build the bitcode/objects with -gline-tables-only "
                "and re-link."
            )
        print()


def _trim(loc, prefix):
    if prefix and loc.startswith(prefix):
        return loc[len(prefix) :].lstrip("/")
    return re.sub(r"^.*?/(src|include)/", r"\1/", loc)


###############################################################################
# link
###############################################################################

IR_DEF_HEAD_RE = re.compile(
    r"^define\s+(?P<pre>[^@]*?)\s*(?P<ret>void|i\d+|float|double|half|ptr(?: addrspace\(\d+\))?|<[^>]+>|\{[^}]*\})\s+@(?P<name>\"[^\"]+\"|[\w.$]+)\("
)


def parse_define(line):
    """-> (pre, ret, name, params) for a `define` line, or None.
    Parameters are matched with balanced parentheses, since attributes such
    as dereferenceable(8) or captures(none) contain ')'."""
    m = IR_DEF_HEAD_RE.match(line)
    if not m:
        return None
    depth, i = 1, m.end()
    while i < len(line) and depth:
        depth += {"(": 1, ")": -1}.get(line[i], 0)
        i += 1
    if depth:
        return None
    return (
        m.group("pre"),
        m.group("ret"),
        m.group("name").strip('"'),
        line[m.end() : i - 1],
    )


SIMPLE_TY = re.compile(
    r"^(i\d+|float|double|half|ptr(?: addrspace\(\d+\))?|<\d+ x (?:i\d+|float|double|half)>)$"
)


def _split_params(params):
    out, depth, cur = [], 0, ""
    for ch in params:
        if ch in "(<{[":
            depth += 1
        elif ch in ")>}]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


TYPE_PREFIX = re.compile(
    r"^(i\d+|float|double|half|ptr(?: addrspace\(\d+\))?|<\d+ x (?:i\d+|float|double|half)>)(?=\s|$)"
)


def _param_type(p):
    """IR type of one parameter, or None if it can't be a kernel argument."""
    p = p.strip()
    if re.search(r"\b(byval|sret|byref|inalloca|preallocated)\b", p):
        return None
    m = TYPE_PREFIX.match(p)
    return m.group(1) if m else None


def layer_kernel_name(fn):
    """Wrapper kernel name derived from the wrapped function's (mangled) name,
    not its position, so `diff` of two `link --layers` runs pairs the same
    function on both sides even when functions are added or reordered."""
    safe = re.sub(r"[^\w.]", "_", fn)
    if safe != fn:  # keep sanitized names unique
        safe += "_" + hashlib.sha1(fn.encode()).hexdigest()[:8]
    return "__rct_layer_" + safe


def make_layer_module(bitcode_paths, regex, guard, out_ll):
    """Emit one wrapper kernel per defined function matching regex, called with
    kernel arguments of the exact IR parameter types, so LTO can inline the
    whole subtree into the wrapper."""
    dis = find_tool("llvm-dis")
    defs = collections.OrderedDict()
    for bc in bitcode_paths:
        text = subprocess.run(
            [dis, bc, "-o", "-"], check=True, capture_output=True, text=True
        ).stdout
        for line in text.splitlines():
            if not line.startswith("define "):
                continue
            parsed = parse_define(line)
            if not parsed or "amdgpu_kernel" in parsed[0]:
                continue
            pre, ret, name, params = parsed
            if "internal" in pre or "private" in pre:
                continue  # cannot be referenced from another module
            defs.setdefault(name, (ret, params))
    names = list(defs)
    dem = demangle_all(names)
    r = re.compile(regex)
    chosen, skipped = [], []
    for n in names:
        if not (r.search(n) or r.search(dem[n])):
            continue
        ret, params = defs[n]
        tys = [_param_type(p) for p in _split_params(params)]
        if any(t is None for t in tys) or not (ret == "void" or SIMPLE_TY.match(ret)):
            skipped.append(n)
            continue
        chosen.append((n, ret, tys))
    lines = ["; generated by resource_call_tree.py link --layers", ""]
    manifest = []
    for n, ret, tys in chosen:
        kname = layer_kernel_name(n)
        manifest.append((kname, n))
        kparams = [f"{t} %a{j}" for j, t in enumerate(tys)]
        if ret != "void":
            kparams.append("ptr addrspace(1) %out")
        args = ", ".join(f"{t} %a{j}" for j, t in enumerate(tys))
        lines.append(f'declare {ret} @"{n}"({", ".join(tys)})')
        lines.append(f'define amdgpu_kernel void @{kname}({", ".join(kparams)}) #0 {{')
        lines.append("entry:")
        if guard:
            lines.append("  %tid = call i32 @llvm.amdgcn.workitem.id.x()")
            lines.append("  %first = icmp eq i32 %tid, 0")
            lines.append("  br i1 %first, label %body, label %done")
            lines.append("body:")
        call = f'call {ret} @"{n}"({args})'
        if ret == "void":
            lines.append(f"  {call}")
        else:
            lines.append(f"  %r = {call}")
            lines.append(f"  store {ret} %r, ptr addrspace(1) %out")
        if guard:
            lines.append("  br label %done")
            lines.append("done:")
        lines.append("  ret void")
        lines.append("}")
        lines.append("")
    lines.append("declare i32 @llvm.amdgcn.workitem.id.x()")
    lines.append(
        'attributes #0 = { "amdgpu-flat-work-group-size"="1,1024" "uniform-work-group-size"="true" }'
    )
    with open(out_ll, "w") as f:
        f.write("\n".join(lines) + "\n")
    return manifest, skipped, dem


def cmd_link(a):
    if not a.bitcode or not os.path.exists(a.bitcode):
        sys.exit(f"error: bitcode not found: {a.bitcode!r}")
    if a.probe and not a.include:
        print(
            "warning: no --include: probes compile against $ROCM_PATH/include, "
            "which may not match the bitcode",
            file=sys.stderr,
        )
    os.makedirs(a.out, exist_ok=True)
    clang, lld, llvm_as = (
        find_tool("clang++"),
        find_tool("ld.lld"),
        find_tool("llvm-as"),
    )
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    arch = a.arch
    mcpu = arch.split(":")[0]
    inputs = []
    probes = a.probe or []
    for i, probe in enumerate(probes):
        obj = os.path.join(a.out, f"probe{i}.bc")
        cmd = [
            clang,
            f"--rocm-path={rocm}",
            "--offload-device-only",
            "-fgpu-rdc",
            f"--offload-arch={arch}",
            "-O3",
            "-std=c++17",
            "-gline-tables-only",
            "-x",
            "hip",
        ]
        for inc in a.include or []:
            cmd.append(f"-I{inc}")
        cmd += [f"-I{os.path.join(rocm, 'include')}"]
        if a.mode == "prelink":
            cmd += ["-Xclang", "-mlink-bitcode-file", "-Xclang", a.bitcode]
        cmd += list(a.cflags or []) + ["-c", probe, "-o", obj]
        run(cmd)
        inputs.append(obj)
    if a.mode == "lto" or not probes:
        inputs.append(a.bitcode)
    manifest = []
    if a.layers:
        ll = os.path.join(a.out, "layers.ll")
        manifest, skipped, dem = make_layer_module(
            [a.bitcode], a.layers, not a.no_guard, ll
        )
        if not manifest:
            sys.exit(f"--layers {a.layers!r} matched no wrappable function")
        lbc = os.path.join(a.out, "layers.bc")
        # The wrapper module has no target; stamp it with the library's so LTO links it.
        triple = "amdgcn-amd-amdhsa"
        with open(ll) as f:
            body = f.read()
        with open(ll, "w") as f:
            f.write(f'target triple = "{triple}"\n' + body)
        run([llvm_as, ll, "-o", lbc])
        inputs.append(lbc)
        # In prelink mode the library is already inside each probe .bc.
        with open(os.path.join(a.out, "layers.tsv"), "w") as f:
            for k, n in manifest:
                f.write(f"{k}\t{n}\t{dem[n]}\n")
        print(
            f"layers: {len(manifest)} wrapper kernels ({len(skipped)} functions skipped: "
            "non-scalar/by-value parameters)",
            file=sys.stderr,
        )
    if not probes and not manifest:
        sys.exit("nothing to link: pass --probe and/or --layers")

    base = [
        lld,
        "-m",
        "elf64_amdgpu",
        "--no-undefined",
        "-shared",
        f"-plugin-opt=mcpu={mcpu}",
    ]
    for o in a.lto_opt or []:
        base.append(f"-plugin-opt={o}")
    if a.export == "kernels":
        # Export only kernels (+ explicit symbols) so LTO internalizes the
        # library: what a -fvisibility=hidden library would look like.
        kernels = [k for k, _ in manifest]
        for obj in inputs:
            if obj == a.bitcode:
                continue
            text = subprocess.run(
                [find_tool("llvm-dis"), obj, "-o", "-"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            kernels += re.findall(
                r"^define [^@]*amdgpu_kernel [^@]*@(\"[^\"]+\"|[\w.$]+)\(", text, re.M
            )
        vs = os.path.join(a.out, "export.map")
        with open(vs, "w") as f:
            f.write("{\n  global:\n")
            for s in list(a.export_symbol or []) + [k.strip('"') for k in kernels]:
                f.write(f"    {s};\n")
            f.write("  local: *;\n};\n")
        base.append(f"--version-script={vs}")
    for s in a.export_symbol or []:
        base.append(f"--export-dynamic-symbol={s}")
    hsaco = os.path.join(a.out, "probe.hsaco")
    asm = os.path.join(a.out, "probe.s")
    # One link with save-temps gives the code object, its assembly
    # (<out>.lto.s) and the post-LTO IR from the *same* codegen; a second
    # --lto-emit-asm link could differ (LTO codegen is not deterministic).
    run(base + ["-plugin-opt=save-temps"] + inputs + ["-o", hsaco])
    lto_s = [
        f
        for f in os.listdir(a.out)
        if f.startswith("probe.hsaco") and f.endswith(".lto.s")
    ]
    if not lto_s:
        sys.exit("error: ld.lld did not write the LTO assembly (save-temps)")
    os.replace(os.path.join(a.out, sorted(lto_s)[0]), asm)
    pre = [
        f
        for f in os.listdir(a.out)
        if f.startswith("probe.hsaco") and f.endswith(".5.precodegen.bc")
    ]
    if a.save_ir and pre:
        os.replace(
            os.path.join(a.out, sorted(pre)[0]), os.path.join(a.out, "postlto.bc")
        )
    for f in os.listdir(a.out):
        if f.startswith("probe.hsaco."):
            os.remove(os.path.join(a.out, f))
    print(
        f"\nwrote {hsaco}\n      {asm}"
        + (f"\n      {os.path.join(a.out, 'postlto.bc')}" if a.save_ir else "")
        + (f"\n      {os.path.join(a.out, 'layers.tsv')}" if manifest else "")
    )
    print(f"next: {sys.argv[0]} tree {asm} [--kernel RE]")


###############################################################################
# main
###############################################################################


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, width=110):
        sp.add_argument("--kernel", help="regex on mangled or demangled kernel name")
        sp.add_argument(
            "--width", type=int, default=width, help="truncate names (0 = never)"
        )

    t = sub.add_parser("tree", help="per-kernel call tree with own/total resources")
    t.add_argument("asm")
    common(t)
    t.add_argument("--depth", type=int, default=8)
    t.add_argument(
        "--min-vgpr",
        type=int,
        default=0,
        help="hide subtrees whose total VGPR is below N",
    )
    t.add_argument(
        "--show-flags",
        action="store_true",
        help="with --min-vgpr, still show subtrees carrying REC/INDIRECT flags",
    )
    t.set_defaults(func=cmd_tree)

    d = sub.add_parser("dynstack", help="explain uses_dynamic_stack")
    d.add_argument("asm")
    common(d)
    d.add_argument(
        "--ir",
        help="IR of the same module (.ll or .bc), e.g. postlto.bc from `link --save-ir`",
    )
    d.add_argument(
        "--all", action="store_true", help="also list kernels without a dynamic stack"
    )
    d.add_argument("--top", type=int, default=25)
    d.set_defaults(func=cmd_dynstack)

    h = sub.add_parser(
        "hotspots", help="attribute the top VGPRs of a function to source lines"
    )
    h.add_argument("code_object", help="AMDGPU ELF (.hsaco / .co) with line tables")
    h.add_argument(
        "--function", required=True, help="regex on mangled or demangled symbol"
    )
    h.add_argument(
        "--top-regs",
        type=int,
        default=8,
        help="how many of the highest VGPRs count as hot",
    )
    h.add_argument("--top", type=int, default=15)
    h.add_argument("--chain", type=int, default=3, help="inline-chain frames to print")
    h.add_argument(
        "--examples", action="store_true", help="print one instruction per location"
    )
    h.add_argument("--strip-prefix", help="path prefix to drop from source locations")
    h.add_argument("--width", type=int, default=110)
    h.set_defaults(func=cmd_hotspots)

    c = sub.add_parser("csv", help="every function's own/total resources")
    c.add_argument("asm")
    c.add_argument("-o", "--output", default="-")
    c.set_defaults(func=cmd_csv)

    j = sub.add_parser(
        "json",
        help="kernels, reachable call graph and dynstack causes as JSON "
        "(input for resource_usage_dashboard.py --call-tree-*)",
    )
    j.add_argument("asm")
    j.add_argument("--kernel", help="regex on mangled or demangled kernel name")
    j.add_argument(
        "--ir", help="IR of the same module (.ll or .bc): adds the norecurse reasons"
    )
    j.add_argument("-o", "--output", default="-")
    j.set_defaults(func=cmd_json)

    mg = sub.add_parser("merge", help="combine several `json` outputs into one")
    mg.add_argument("inputs", nargs="+")
    mg.add_argument("-o", "--output", default="-")
    mg.set_defaults(func=cmd_merge)

    df = sub.add_parser("diff", help="per-kernel totals and peak function, A vs B")
    df.add_argument("asm_a")
    df.add_argument("asm_b")
    common(df, width=90)
    df.add_argument("--changed-only", action="store_true")
    df.add_argument(
        "--verbose", action="store_true", help="always print the peak function"
    )
    df.set_defaults(func=cmd_diff)

    ly = sub.add_parser(
        "layers", help="table of the wrapper kernels from `link --layers`"
    )
    ly.add_argument("dir", help="the --out directory of `link --layers`")
    ly.add_argument("--sort", choices=("name", "vgpr"), default="name")
    ly.add_argument("--width", type=int, default=56)
    ly.set_defaults(func=cmd_layers)

    lk = sub.add_parser("link", help="LTO-link probe kernels against a device bitcode")
    lk.add_argument(
        "--bitcode",
        required=True,
        help="the library's device code as one bitcode file, e.g. build/libfoo_device_gfx950.bc",
    )
    lk.add_argument(
        "--arch", required=True, help="offload arch, e.g. gfx950 or gfx1250-strict"
    )
    lk.add_argument(
        "--probe", action="append", help="HIP file with probe kernels (repeatable)"
    )
    lk.add_argument(
        "--layers",
        metavar="REGEX",
        help="add one wrapper kernel per exported bitcode function matching REGEX",
    )
    lk.add_argument(
        "--no-guard",
        action="store_true",
        help="layer wrappers call from every lane (default: lane 0 only)",
    )
    lk.add_argument(
        "--mode",
        choices=("prelink", "lto"),
        default="prelink",
        help="prelink: -mlink-bitcode-file into each probe, then LTO (the "
        "way an application links a device-bitcode library); lto: pass the bitcode "
        "straight to ld.lld",
    )
    lk.add_argument(
        "--export",
        choices=("all", "kernels"),
        default="all",
        help="all: keep the bitcode's symbol visibility (what consumers get today); "
        "kernels: version script hiding every non-kernel symbol, i.e. what a "
        "hidden-visibility library would give",
    )
    lk.add_argument(
        "--export-symbol",
        action="append",
        default=[],
        help="extra symbol to keep exported with --export kernels, e.g. a "
        "device global the probes read (repeatable)",
    )
    lk.add_argument(
        "--include",
        "-I",
        action="append",
        help="include dir for probes, e.g. the project's include/ and the build's "
        "generated headers, so they match the bitcode (repeatable)",
    )
    lk.add_argument(
        "--cflags",
        nargs=argparse.REMAINDER,
        help="extra clang flags for probes (must be last)",
    )
    lk.add_argument(
        "--lto-opt", action="append", help="extra -plugin-opt=... for ld.lld"
    )
    lk.add_argument(
        "--save-ir",
        action="store_true",
        help="keep the post-LTO IR (postlto.bc) for dynstack --ir",
    )
    lk.add_argument("--out", required=True)
    lk.set_defaults(func=cmd_link)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass
