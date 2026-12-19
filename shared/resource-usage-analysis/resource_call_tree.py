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
            function ("--layers REGEX") so each layer's cost, with
            whatever LTO inlines into the wrapper, is measured without
            touching the source.
  tree      Print each kernel's call tree from one or more assembly files:
            own and propagated VGPR/AGPR/SGPR/scratch per non-inlined
            function, and the recursion / indirect-call / dynamic-stack
            flags.
  dynstack  Explain why kernels (of one or more assembly files) have
            uses_dynamic_stack=true: which calls set the recursion/indirect
            flags and (with --ir) why LLVM could not prove the callee
            `norecurse`, or that the callee is only declared in the module.
  hotspots  Attribute the highest-numbered VGPRs of one function to source
            lines and inlined call chains (needs line tables).
  csv       Dump every function's own/total resources to CSV.
  diff      Compare per-kernel totals and the function that sets them
            between two assembly files, or between the files of the same
            name in two directories.
  json      Kernels, reachable call graph and dynstack causes as JSON (the
            input of resource_usage_dashboard.py's "Call tree" section).
  merge     Combine several `json` outputs (e.g. one per TU) into one.
  layers    Table of the wrapper kernels from `link --layers`.

The assembly is the input for tree/dynstack/csv/diff/json: `clang -S`
output, `ld.lld --lto-emit-asm` output (what `link` writes), or the
assembly a project's own device-code pipeline keeps. LLVM 20 or newer (or
a ROCm LLVM that includes AMDGPUMCResourceInfo) records every function's
resources as symbols, e.g.

  .set foo.num_vgpr, max(32, bar.num_vgpr, baz.num_vgpr)
  .set foo.private_seg_size, 16+max(bar.private_seg_size, ...)
  .set foo.has_recursion, or(1, bar.has_recursion, ...)

where the first number is foo's own usage and the symbols are its callees.
Two cases leave callees out; the tree shows a pseudo-callee for each:

  - A function with an indirect call, or a call to a function not defined
    in the module, gets max(<own>, amdgpu.max_num_vgpr) (and likewise for
    AGPRs and SGPRs): the largest count of any non-kernel function in the
    module. Only its private_seg_size still names its direct callees.
    Pseudo-callee: "(indirect/unknown call: module maximum = ...)".
  - In a recursion cycle, LLVM leaves out the call that closes the cycle
    and folds the callee's register counts in as a number:
    max(<own>, <folded>). Pseudo-callee: "(cycle: callee value folded by
    LLVM)"; with --ir, the call itself is recovered from the IR.

Only functions that survive as real calls appear; inlined code is folded into
its caller (use `link --layers` or `hotspots` to split it further). SGPRs are
numbered_sgpr: s0..sN, without VCC, flat_scratch and XNACK, which the
remarks' TotalSGPRs (resource_usage_to_csv.py) also count.

Text, read or written, is UTF-8 whatever the locale, as the compiler writes
names; a byte that is not UTF-8 passes through as it is.

Needs the Python standard library and these ROCm LLVM tools, found under
$ROCM_PATH/lib/llvm/bin, $ROCM_PATH/llvm/bin,
$THEROCK_TOOLCHAIN_ROOT/lib/llvm/bin or PATH:

  demangled names     llvm-cxxfilt (without it, names stay mangled after
                      a warning)
  --ir with a .bc     llvm-dis
  hotspots            llvm-objdump, llvm-symbolizer
  link                clang++, ld.lld, llvm-as, llvm-dis
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Callable, ContextManager, NamedTuple, TextIO, TypedDict, Union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resource_usage_diff import match_key_name  # noqa: E402
from resource_usage_to_csv import (  # noqa: E402
    demangle_all,
    find_llvm_tool,
    utf8_mode,
)

###############################################################################
# Tools
###############################################################################


def find_tool(name: str) -> str:
    """A required LLVM tool (searched like resource_usage_to_csv's)."""
    path = find_llvm_tool(name)
    if path is None:
        sys.exit(f"error: cannot find {name} (set ROCM_PATH)")
    return path


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)


def run_text(cmd: list[str], stdin: str = "", check: bool = True) -> str:
    """cmd's output (an LLVM tool's: UTF-8, see the module's docstring).
    Decoded here: text=True would also turn each '\\r' into '\\n'."""
    return subprocess.run(
        cmd,
        input=stdin.encode("utf-8", errors="surrogateescape"),
        check=check,
        capture_output=True,
    ).stdout.decode("utf-8", errors="surrogateescape")


def output(path: str, newline: str | None = None) -> ContextManager[TextIO]:
    """path, opened to write text; "-" is stdout (UTF-8 too, see main)."""
    if path == "-":
        return contextlib.nullcontext(sys.stdout)
    return open(path, "w", encoding="utf-8", errors="surrogateescape", newline=newline)


def split_lines(text: str) -> list[str]:
    """text's lines, ended by '\\n' only: unlike str.splitlines(), not by the
    other line breaks ('\\r', U+0085, ...) a quoted name can hold."""
    return text.split("\n")


def demangle(name: str) -> str:
    return demangle_all([name])[name]


def short(s: str, n: int) -> str:
    return s if n <= 0 or len(s) <= n else s[: n - 3] + "..."


def examples(names: list[str], n: int) -> str:
    """'a, b, c ...': the first n of names, which the caller sorts."""
    return ", ".join(names[:n]) + (" ..." if len(names) > n else "")


###############################################################################
# Data shapes
###############################################################################


class KernelRow(TypedDict):
    """A kernel's totals and the function that sets its VGPR count."""

    vgpr: int
    agpr: int
    alloc: int  # allocated VGPRs, see AsmModel.total_vgprs
    sgpr: int  # numbered SGPRs
    scratch: int
    dyn: int
    peak: str


class FnInfo(TypedDict):
    """What IRModel knows about one IR function."""

    linkage: str  # LLVM linkage, e.g. "internal"; "external" when omitted
    decl: bool
    norecurse: bool
    nocallback: bool
    asm: int  # inline-asm calls
    indirect: int  # indirect calls
    calls: collections.Counter[str]  # callee -> call sites


class Reason(NamedTuple):
    """Why LLVM could not infer norecurse: kind is the fixed label `blame`
    groups by, detail the text with this function's specifics."""

    kind: str
    detail: str


class DynCall(TypedDict):
    """A call that makes the stack dynamic: to a callee without norecurse,
    or (decl) to a function only declared in the module."""

    callee: str
    decl: bool
    reasons: list[str]  # Reason.detail
    kinds: list[str]  # Reason.kind of each of reasons, what blame groups by


class DynSource(TypedDict):
    """A function with one of DYN_FLAGS set for itself (not by a callee)."""

    fn: str
    own: list[str]  # which of DYN_FLAGS
    in_ir: bool | None  # None: no IR given
    indirect: int
    calls: list[DynCall]


class DynEntry(TypedDict):
    kernel: str
    dyn: int
    flags: dict[str, int]
    sources: list[DynSource]


class _FuncJson(TypedDict):
    d: str  # display name
    own: list[int]  # JSON_KEYS
    tot: list[int]
    fl: list[str]  # own flags (REC, INDIRECT, ALLOCA)
    tfl: list[str]  # flags including callees'
    c: list[str]  # children: callees, then pseudo-callees


class FuncJson(_FuncJson, total=False):
    """One function (or pseudo-callee) in `json` output. decl (always true)
    marks a function the module only declares, named by a dynstack call: it
    has no resource symbols (own/tot are 0) and no call list names it."""

    decl: bool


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
# The register counts this tool reports, written as max(<own>, <callees>...).
# (num_named_barrier has the same shape, but LLVM puts its module maximum
# into every function of a recursion cycle, not only for unknown callees.)
REG_KEYS = ("num_vgpr", "num_agpr", "numbered_sgpr")
# The count LLVM assumes for an indirect call or a call to a function not
# defined in the module: the maximum over the module's non-kernel functions.
MODULE_MAX = {
    "num_vgpr": "amdgpu.max_num_vgpr",
    "num_agpr": "amdgpu.max_num_agpr",
    "numbered_sgpr": "amdgpu.max_num_sgpr",
}

# A symbol whose name has characters other than letters, digits and _.$@
# (e.g. ".Lh-1.num_vgpr" of a function h-1) is quoted, with '"' and '\'
# escaped by a backslash and a newline written as \n.
QUOTED_SYM = r'"(?:[^"\\]|\\.)*"'
_TOKEN = re.compile(
    r"\s*(?:(0x[0-9a-fA-F]+|\d+)|([A-Za-z_.$][\w.$@]*|"
    + QUOTED_SYM
    + r")|(<<|>>|[-+*/%&|^(),!~<>]))"
)


def unquote(sym: str) -> str:
    """A symbol as the assembly writes it -> its name (see QUOTED_SYM)."""
    if not sym.startswith('"'):
        return sym
    return re.sub(
        r"\\(.)", lambda m: "\n" if m.group(1) == "n" else m.group(1), sym[1:-1]
    )


class Token(NamedTuple):
    """kind is "n" (number), "i" (identifier) or "o" (operator); "" past the
    end of the input."""

    kind: str
    text: str


_END = Token("", "")


def _tokenize(s: str) -> list[Token]:
    pos, out = 0, []
    s = s.strip()
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m:
            raise ValueError(f"cannot tokenize {s[pos:]!r}")
        num, ident, op = m.groups()
        if num:
            out.append(Token("n", num))
        elif ident:
            out.append(Token("i", unquote(ident)))
        else:
            out.append(Token("o", op))
        pos = m.end()
    return out


# The expression tree.
@dataclass(frozen=True)
class Num:
    value: int


@dataclass(frozen=True)
class Sym:
    name: str


@dataclass(frozen=True)
class Unary:
    op: str
    arg: "Node"


@dataclass(frozen=True)
class Binary:
    op: str
    lhs: "Node"
    rhs: "Node"


@dataclass(frozen=True)
class Call:
    name: str
    args: list["Node"]


Node = Union[Num, Sym, Unary, Binary, Call]
# resolve(symbol) -> its value; helpers: function name -> f(evaluated args).
Resolver = Callable[[str], int]
Helpers = dict[str, Callable[[list[int]], int]]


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

    def __init__(self, text: str) -> None:
        self.text = text
        self.toks = _tokenize(text)
        self.i = 0
        self.ast = self._expr(0)

    def _peek(self) -> Token:
        return self.toks[self.i] if self.i < len(self.toks) else _END

    def _next(self) -> Token:
        t = self._peek()
        self.i += 1
        return t

    def _primary(self) -> Node:
        kind, val = self._next()
        if kind == "n":
            return Num(int(val, 0))
        if kind == "o" and val == "(":
            e = self._expr(0)
            self._next()
            return e
        if kind == "o" and val in "-~!":
            return Unary(val, self._primary())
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
                return Call(val, args)
            return Sym(val)
        raise ValueError(
            f"unexpected token {val!r} in {self.text!r}"
            if kind
            else f"unexpected end of {self.text!r}"
        )

    def _expr(self, min_prec: int) -> Node:
        lhs = self._primary()
        while True:
            kind, op = self._peek()
            prec = self.BIN.get(op) if kind == "o" else None
            if prec is None or prec < min_prec:
                return lhs
            self._next()
            lhs = Binary(op, lhs, self._expr(prec + 1))

    def symbols(self, node: Node | None = None) -> Iterator[str]:
        node = self.ast if node is None else node
        if isinstance(node, Sym):
            yield node.name
        elif isinstance(node, Unary):
            yield from self.symbols(node.arg)
        elif isinstance(node, Binary):
            yield from self.symbols(node.lhs)
            yield from self.symbols(node.rhs)
        elif isinstance(node, Call):
            for a in node.args:
                yield from self.symbols(a)

    @staticmethod
    def _binop(op: str, a: int, b: int) -> int:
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

    def eval(
        self,
        resolve: Resolver,
        node: Node | None = None,
        helpers: Helpers | None = None,
    ) -> int:
        """Value of the expression; resolve(symbol) gives a symbol's value,
        helpers maps target-dependent function names (e.g. totalnumvgprs)
        to a callable taking the evaluated arguments."""
        node = self.ast if node is None else node
        if isinstance(node, Num):
            return node.value
        if isinstance(node, Sym):
            return resolve(node.name)
        if isinstance(node, Unary):
            v = self.eval(resolve, node.arg, helpers)
            return -v if node.op == "-" else (~v if node.op == "~" else int(not v))
        if isinstance(node, Binary):
            a = self.eval(resolve, node.lhs, helpers)
            b = self.eval(resolve, node.rhs, helpers)
            return self._binop(node.op, a, b)
        name, args = node.name, [self.eval(resolve, a, helpers) for a in node.args]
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


def split_own(ast: Node) -> tuple[Node, list[Node]] | None:
    """-> (own part, callee part) of a function's resource expression in the
    shapes the backend writes: <own>; max(<own>, ...) or or(<own>, ...); and,
    for private_seg_size, <own>+max(...). None for any other shape."""
    if isinstance(ast, Num):
        return ast, []
    if isinstance(ast, Call) and ast.name in ("max", "or") and ast.args:
        return ast.args[0], ast.args[1:]
    if (
        isinstance(ast, Binary)
        and ast.op == "+"
        and isinstance(ast.rhs, Call)
        and ast.rhs.name == "max"
    ):
        return ast.lhs, ast.rhs.args
    return None


###############################################################################
# Assembly model
###############################################################################

SET_RE = re.compile(r"^\s*\.set\s+(" + QUOTED_SYM + r"|[^,\s]+),\s*(.+?)\s*$")
# e.g. .amdgcn_target "amdgcn-amd-amdhsa--gfx950:sramecc+:xnack-" or, in
# newer LLVM, "amdgpu9.50-amd-amdhsa-unknown-gfx950"
TARGET_RE = re.compile(r'^\s*\.amdgcn_target\s+"([^"]*)"')
GFX_RE = re.compile(r"\bgfx[0-9a-f]+")
KD_FIELDS = ("next_free_vgpr", "accum_offset", "uses_dynamic_stack")
_ASM_BLANK = re.compile(r"[ \t\n]")

# Pseudo-callees: what LLVM writes into a function's register counts in place
# of a callee's symbol (see the module docstring). No C or C++ function name
# starts with "(".
INDIRECT_NODE = "(indirect/unknown call: module maximum)"
CYCLE_LABEL = "(cycle: callee value folded by LLVM)"
_CYCLE_PREFIX = CYCLE_LABEL + " in "
TREE_LEGEND = """\
own/total per non-inlined function; total = max over callees (scratch: own + deepest callee).
nsgpr = numbered SGPRs (s0..sN, without VCC, flat_scratch and XNACK, which the remarks' TotalSGPRs count).
REC = has_recursion (forces a dynamic stack), INDIRECT = indirect call or call to a function not
defined in this module, ALLOCA = has_dyn_sized_stack: a dynamically sized stack object, or (LLVM
sets it for these too) an indirect call or a call to a function only declared in the module.
Functions marked INDIRECT take the module maximum: LLVM assumes the largest VGPR/AGPR/SGPR count
of any non-kernel function in the module ("(indirect/unknown call: module maximum = ...)" names
those functions).
"(cycle: callee value folded by LLVM into f)": LLVM leaves out the call that closes a recursion
cycle and writes the callee's register counts into f's max() as numbers, so f's total is the
larger of the two (dynstack/json --ir recover the call from the IR).
"""


def cycle_node(fn: str) -> str:
    """The pseudo-callee for the cycle callee values folded into fn's counts."""
    return _CYCLE_PREFIX + fn


def is_pseudo(name: str) -> bool:
    return name.startswith("(")


def canon(sym: str) -> str:
    """'.L_Zfoo' -> '_Zfoo'"""
    return sym[2:] if sym.startswith(".L") else sym


class AsmModel:
    """The per-function resource symbols of one assembly file, and with the
    same module's IR (IRModel) the calls LLVM leaves out of them."""

    def __init__(self, path: str, ir: IRModel | None = None) -> None:
        self.path = path
        self.ir = ir
        self.sets: dict[str, Expr] = {}  # full symbol -> Expr
        # canon fn -> {key: full symbol}
        self.funcs: dict[str, dict[str, str]] = {}
        # canon kernel -> {kd field: text}
        self.kernels: dict[str, dict[str, str]] = {}
        self.target = ""  # .amdgcn_target, if the assembly has one
        self._load()
        self._val: dict[str, int] = {}
        self._own: dict[tuple[str, str], int] = {}
        self._symbol_callees_memo: dict[str, list[str]] = {}
        self._callees: dict[str, list[str]] = {}
        self._callee_set: set[str] | None = None
        self._indirect_label: str | None = None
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
        self._helpers: Helpers = {"totalnumvgprs": self._totalnumvgprs}

    def total_vgprs(self, vgpr: int, agpr: int) -> int:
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

    def _totalnumvgprs(self, args: list[int]) -> int:
        # The MC expression is totalnumvgprs(<AGPRs>, <VGPRs>).
        if len(args) != 2:
            return max(args, default=0)
        return self.total_vgprs(args[1], args[0])

    def _load(self) -> None:
        kd: str | None = None
        # re.S: a quoted name can have a newline.
        key_re = re.compile(r"^(.*)\.(" + "|".join(KEYS) + r")$", re.S)
        # Lines end at '\n' only: a quoted name can have a raw '\r'.
        with open(
            self.path, encoding="utf-8", errors="surrogateescape", newline="\n"
        ) as f:
            for line in f:
                # The directive (a name can contain ".set", e.g. k.settings),
                # and what follows it after one blank: LLVM writes a kernel's
                # name after .amdhsa_kernel as it is, unquoted, so only ASCII
                # blanks count (str.split() would also split at U+00A0, ...).
                s = line.lstrip(" \t")
                directive = _ASM_BLANK.split(s, maxsplit=1)[0]
                operands = s[len(directive) + 1 :].removesuffix("\n")
                if directive == ".amdgcn_target":
                    m = TARGET_RE.match(line)
                    if m:
                        self.target = m.group(1)
                elif directive == ".set":
                    m = SET_RE.match(line)
                    if not m:
                        continue
                    sym, text = unquote(m.group(1)), m.group(2)
                    km = key_re.match(sym)
                    if not km:
                        # module-level helpers, e.g. amdgpu.max_num_vgpr
                        if sym.startswith("amdgpu."):
                            self.sets[sym] = Expr(text)
                        continue
                    self.sets[sym] = Expr(text)
                    self.funcs.setdefault(canon(km.group(1)), {})[km.group(2)] = sym
                elif directive == ".amdhsa_kernel":
                    kd = canon(operands)
                    self.kernels[kd] = {}
                elif directive == ".end_amdhsa_kernel":
                    kd = None
                elif kd is not None and directive.startswith(".amdhsa_"):
                    field = directive[len(".amdhsa_") :]
                    value = operands.strip(" \t")
                    if field in KD_FIELDS and value:
                        self.kernels[kd][field] = value
        if not self.funcs:
            sys.exit(
                f"error: no per-function resource symbols in {self.path}. Is this "
                "AMDGPU assembly (clang -S or ld.lld --lto-emit-asm) from LLVM 20 or "
                "newer, or from a ROCm LLVM that includes AMDGPUMCResourceInfo?"
            )

    # Total = what the assembler resolves the symbol to (includes callees).
    def value(self, sym: str, _stack: tuple[str, ...] = ()) -> int:
        if sym in self._val:
            return self._val[sym]
        e = self.sets.get(sym)
        if e is None or sym in _stack:
            return 0
        v = e.eval(lambda s: self.value(s, _stack + (sym,)), helpers=self._helpers)
        self._val[sym] = v
        return v

    def own(self, fn: str, key: str) -> int:
        """fn's own usage: the number its expression starts with, without
        callees or folded cycle values. A pseudo-callee's own is its value."""
        if is_pseudo(fn):
            return self._pseudo_value(fn, key)
        sym = self.funcs.get(fn, {}).get(key)
        if sym is None:
            return 0
        k = (fn, key)
        if k not in self._own:
            e = self.sets[sym]
            parts = split_own(e.ast)
            # A shape the backend does not write: every symbol taken as 0.
            node = e.ast if parts is None else parts[0]
            self._own[k] = e.eval(lambda s: 0, node, self._helpers)
        return self._own[k]

    def total(self, fn: str, key: str) -> int:
        if is_pseudo(fn):
            return self._pseudo_value(fn, key)
        sym = self.funcs.get(fn, {}).get(key)
        return self.value(sym) if sym else 0

    def folded(self, fn: str, key: str) -> int | None:
        """What LLVM folded into fn's register count `key` for the call that
        closes a recursion cycle: the numbers after the first in its top-level
        max(). (In private_seg_size, a number in the max() is the stack LLVM
        assumes for unknown callees, not a cycle.)"""
        sym = self.funcs.get(fn, {}).get(key)
        if key not in REG_KEYS or sym is None:
            return None
        ast = self.sets[sym].ast
        if not (isinstance(ast, Call) and ast.name == "max"):
            return None
        nums = [a.value for a in ast.args[1:] if isinstance(a, Num)]
        return max(nums) if nums else None

    def _pseudo_value(self, name: str, key: str) -> int:
        if key not in REG_KEYS:
            return 0  # no folded or module-wide value: the stack is dynamic
        if name == INDIRECT_NODE:
            return self.value(MODULE_MAX[key])
        if name.startswith(_CYCLE_PREFIX):
            return self.folded(name[len(_CYCLE_PREFIX) :], key) or 0
        return 0

    def _symbol_callees(self, fn: str) -> list[str]:
        """The functions named in any of fn's resource expressions: with an
        indirect call, only private_seg_size names the direct callees."""
        out = self._symbol_callees_memo.get(fn)
        if out is None:
            found: dict[str, None] = {}
            syms = self.funcs.get(fn, {})
            for key in KEYS:
                if key not in syms:
                    continue
                for s in self.sets[syms[key]].symbols():
                    base, _, suffix = s.rpartition(".")
                    if suffix in KEYS and not s.startswith("amdgpu."):
                        found[canon(base)] = None
            found.pop(fn, None)
            out = self._symbol_callees_memo[fn] = list(found)
        return out

    def _symbols_reach(self, src: str, dst: str) -> bool:
        seen, stack = {src}, [src]
        while stack:
            for c in self._symbol_callees(stack.pop()):
                if c == dst:
                    return True
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        return False

    def callees(self, fn: str) -> list[str]:
        """The functions fn calls (where not inlined). With IR, also the call
        LLVM leaves out to close a recursion cycle: a direct call in the IR
        to a function whose symbols already lead back to fn."""
        out = self._callees.get(fn)
        if out is None:
            out = list(self._symbol_callees(fn))
            info = self.ir.fns.get(fn) if self.ir is not None else None
            for c in info["calls"] if info else ():
                if (
                    c != fn
                    and c in self.funcs
                    and c not in out
                    and self._symbols_reach(c, fn)
                ):
                    out.append(c)
            self._callees[fn] = out
        return out

    def pseudo_children(self, fn: str) -> list[str]:
        """fn's pseudo-callees: folded cycle values, the module maximum."""
        syms = self.funcs.get(fn, {})
        out = []
        if any(self.folded(fn, k) is not None for k in REG_KEYS):
            out.append(cycle_node(fn))
        if any(
            MODULE_MAX[k] in self.sets[syms[k]].symbols() for k in REG_KEYS if k in syms
        ):
            out.append(INDIRECT_NODE)
        return out

    def children(self, fn: str) -> list[str]:
        """Callees, then pseudo-callees: what the call tree shows under fn."""
        if is_pseudo(fn):
            return []
        return self.callees(fn) + self.pseudo_children(fn)

    def terms(self, fn: str) -> list[str]:
        """What fn's totals are the maximum of: the callees its symbols name,
        then pseudo-callees. Not a call recovered from the IR: its callee's
        symbols lead back to fn, so its total is always fn's, and LLVM
        counted it as the folded cycle value."""
        if is_pseudo(fn):
            return []
        return self._symbol_callees(fn) + self.pseudo_children(fn)

    def module_max_source(self, key: str) -> str | None:
        """The non-kernel function whose own count for key is the module
        maximum (LLVM takes it over non-kernel functions only), else None."""
        want = self.value(MODULE_MAX[key])
        if want <= 0:
            return None
        return next(
            (
                f
                for f in self.funcs
                if f not in self.kernels and self.own(f, key) == want
            ),
            None,
        )

    def indirect_label(self) -> str:
        """INDIRECT_NODE naming the functions the module maximum comes from,
        e.g. '(indirect/unknown call: module maximum = VGPRs of f(int),
        SGPRs of g())'."""
        if self._indirect_label is None:
            by_src: dict[str, list[str]] = {}
            for key, what in (
                ("num_vgpr", "VGPRs"),
                ("num_agpr", "AGPRs"),
                ("numbered_sgpr", "SGPRs"),
            ):
                src = self.module_max_source(key)
                if src is not None:
                    by_src.setdefault(src, []).append(what)
            dem = demangle_all(by_src)
            parts = [f"{'/'.join(w)} of {dem[s]}" for s, w in by_src.items()]
            self._indirect_label = (
                f"{INDIRECT_NODE[:-1]} = {', '.join(parts)})"
                if parts
                else INDIRECT_NODE
            )
        return self._indirect_label

    def reachable(self, roots: list[str]) -> set[str]:
        seen: set[str] = set()
        stack = list(roots)
        while stack:
            f = stack.pop()
            if f not in seen:
                seen.add(f)
                stack.extend(self.callees(f))
        return seen

    def kernel_total_vgpr(self, k: str) -> int:
        """The kernel descriptor's next_free_vgpr (what the hardware
        allocates), else the same from the kernel's VGPR and AGPR totals."""
        kd = self.kd_int(k, "next_free_vgpr")
        if kd is not None:
            return kd
        return self.total_vgprs(self.total(k, "num_vgpr"), self.total(k, "num_agpr"))

    def kd_int(self, k: str, field: str) -> int | None:
        text = self.kernels.get(k, {}).get(field)
        if text is None:
            return None
        try:
            return Expr(text).eval(lambda s: self.value(s), helpers=self._helpers)
        except ValueError:
            return None

    def peak_path(self, fn: str, key: str = "num_vgpr") -> list[str]:
        """Chain of terms (see terms()) that sets fn's total: callees before
        pseudo-callees, the first match at each level."""
        path, seen = [fn], {fn}
        cur = fn
        while True:
            t = self.total(cur, key)
            if self.own(cur, key) >= t:
                return path
            nxt = next(
                (
                    c
                    for c in self.terms(cur)
                    if c not in seen and self.total(c, key) == t
                ),
                None,
            )
            if nxt is None:
                return path
            path.append(nxt)
            seen.add(nxt)
            cur = nxt

    def select_kernels(self, regex: str | None) -> list[str]:
        names = list(self.kernels) or [
            f for f in self.funcs if not self._is_callee_anywhere(f)
        ]
        if not regex:
            return names
        dem = demangle_all(names)
        r = re.compile(regex)
        return [k for k in names if r.search(k) or r.search(dem[k])]

    def _is_callee_anywhere(self, fn: str) -> bool:
        if self._callee_set is None:
            self._callee_set = {c for f in self.funcs for c in self.callees(f)}
        return fn in self._callee_set


def display(m: AsmModel, name: str, dem: dict[str, str]) -> str:
    """name demangled (dem first), or a pseudo-callee's label."""
    if name == INDIRECT_NODE:
        return m.indirect_label()
    if name.startswith(_CYCLE_PREFIX):
        owner = name[len(_CYCLE_PREFIX) :]
        return f"{CYCLE_LABEL[:-1]} into {dem.get(owner) or demangle(owner)})"
    if is_pseudo(name):
        return name
    return dem.get(name) or demangle(name)


###############################################################################
# tree
###############################################################################

FLAGS = (
    ("has_recursion", "REC"),
    ("has_indirect_call", "INDIRECT"),
    ("has_dyn_sized_stack", "ALLOCA"),
)


def flags(m: AsmModel, fn: str, own: bool = True) -> list[str]:
    get = m.own if own else m.total
    return [label for key, label in FLAGS if get(fn, key)]


def module_headers(paths: list[str]) -> list[str]:
    """The line that starts each input's part of the output of a command
    reading several assembly files: "== <label>" (see input_labels), and
    none for a single file. An input with nothing to show has no part, so
    no header either."""
    if len(paths) == 1:
        return [""]
    return [f"== {label}" for label in input_labels(paths)]


def cmd_tree(a: argparse.Namespace) -> None:
    mods: list[tuple[str, AsmModel, list[str]]] = []
    for header, path in zip(module_headers(a.asm), a.asm):
        m = AsmModel(path)
        mods.append((header, m, m.select_kernels(a.kernel)))
    if not any(kernels for _, _, kernels in mods):
        sys.exit("no kernel matched")
    dem = demangle_all(sorted({f for _, m, ks in mods for f in m.reachable(ks)}))
    w = a.width

    print(TREE_LEGEND)
    for header, m, kernels in mods:
        if header and kernels:
            print(header)
        for k in kernels:
            kv = m.kernel_total_vgpr(k)
            dyn = _kernel_dyn(m, k)
            path = m.peak_path(k)
            print(f"== {dem[k]}")
            print(
                f"   VGPR {m.total(k, 'num_vgpr')}  AGPR {m.total(k, 'num_agpr')}  (allocated {kv})"
                f"  nSGPR {m.total(k, 'numbered_sgpr')}  scratch {m.total(k, 'private_seg_size')} B"
                f"  dynamic_stack {bool(dyn)}"
            )
            if len(path) > 1:
                names = [display(m, p, dem) for p in path]
                print(
                    f"   VGPR peak set by: {names[-1]}  ({' -> '.join(short(n, 40) for n in names)})"
                )
            _walk(m, k, 0, (), a, dem, set(path), w)
            print()


def _walk(
    m: AsmModel,
    fn: str,
    depth: int,
    stack: tuple[str, ...],
    a: argparse.Namespace,
    dem: dict[str, str],
    peak: set[str],
    w: int,
) -> None:
    tv = m.total(fn, "num_vgpr")
    if depth and tv < a.min_vgpr and not (a.show_flags and flags(m, fn, own=False)):
        return
    mark = "*" if fn in peak else " "
    fl = " ".join(flags(m, fn))
    cyc = " (cycle)" if fn in stack else ""
    agpr = m.own(fn, "num_agpr")
    # A pseudo-callee adds nothing to the scratch total: the stack is dynamic.
    scratch = (
        f"{'-':>4}/{'-':<4}"
        if is_pseudo(fn)
        else f"{m.own(fn, 'private_seg_size'):>4}/{m.total(fn, 'private_seg_size'):<4}"
    )
    print(
        f"{mark}{'  ' * depth}{m.own(fn, 'num_vgpr'):>3}/{tv:<3} vgpr"
        f"{f' +{agpr}a' if agpr else '':>5}"
        f"  {m.own(fn, 'numbered_sgpr'):>3}/{m.total(fn, 'numbered_sgpr'):<3} nsgpr"
        f"  {scratch} B"
        f"  {short(display(m, fn, dem), w)}{'  [' + fl + ']' if fl else ''}{cyc}"
    )
    if cyc or depth >= a.depth:
        return
    kids = sorted(m.children(fn), key=lambda c: (-m.total(c, "num_vgpr"), c))
    for c in kids:
        _walk(m, c, depth + 1, stack + (fn,), a, dem, peak, w)


###############################################################################
# csv / diff
###############################################################################


def cmd_csv(a: argparse.Namespace) -> None:
    m = AsmModel(a.asm)
    dem = demangle_all(list(m.funcs))
    kernels = set(m.kernels)
    with output(a.output, newline="") as f:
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
                "OwnNumberedSGPR",
                "TotalNumberedSGPR",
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
                    display(m, path[-1], dem),
                ]
            )


def strip_params(dem: str) -> str:
    """'float f<(E)0>(int, float) const' -> 'float f<(E)0>': drops the
    trailing parameter list of a demangled function name, and the qualifiers
    after it, but not template arguments, which may contain '(' too."""
    s = dem.rstrip()
    more = True
    while more:
        more = False
        for q in (" const", " volatile", " &&", " &"):
            if s.endswith(q):
                s, more = s[: -len(q)], True
    if not s.endswith(")"):
        return dem
    depth = 0
    for i in range(len(s) - 1, 0, -1):
        depth += {")": 1, "(": -1}.get(s[i], 0)
        if depth == 0:
            return s[:i]
    return dem


def cmd_layers(a: argparse.Namespace) -> None:
    """Table of the wrapper kernels written by `link --layers`: each row is
    one wrapper's totals, with whatever LTO inlined into it."""
    m = AsmModel(os.path.join(a.dir, "probe.s"))
    rows = []
    with open(
        os.path.join(a.dir, "layers.tsv"),
        encoding="utf-8",
        errors="surrogateescape",
        newline="",
    ) as f:
        for k, mangled, dem in csv.reader(f, dialect="excel-tab"):
            if k not in m.kernels and k not in m.funcs:
                continue
            r = _kernel_row(m, k)
            if r["peak"] == mangled:
                peak = "(itself, not inlined)"
            elif r["peak"] != "(kernel body)":
                peak = display(m, r["peak"], {})
            elif mangled in m.callees(k):
                peak = "(the wrapper; the function is not inlined)"
            else:
                peak = "(inlined into the wrapper)"
            rows.append((strip_params(dem), r, peak))
    if a.sort == "vgpr":
        rows.sort(key=lambda x: (-x[1]["vgpr"], x[0]))
    else:
        rows.sort(key=lambda x: (x[0].split("::")[-1].split("<")[0], x[0]))
    print(
        f"{'layer (wrapper kernel calling it)':{a.width}} {'VGPR':>4} {'AGPR':>4} {'nSGPR':>5} "
        f"{'scr':>4} {'dyn':>3}  VGPR peak set by"
    )
    for name, r, peak in rows:
        print(
            f"{short(name, a.width):{a.width}} {r['vgpr']:>4} {r['agpr']:>4} {r['sgpr']:>5} {r['scratch']:>4} "
            f"{r['dyn']:>3}  {short(peak, 60)}"
        )


def _kernel_dyn(m: AsmModel, k: str) -> int:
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


def _kernel_row(m: AsmModel, k: str) -> KernelRow:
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


def pair_kernels(
    ka: list[str], kb: list[str]
) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """-> ([(name in A, name in B)], only in A, only in B). Kernels match by
    name without the ".intern.<hash>" suffix internal-linkage kernels get
    (resource_usage_diff.match_key_name: the hash changes with the build's
    paths); by their exact name where that is ambiguous."""
    ga: dict[str, list[str]] = collections.defaultdict(list)
    gb: dict[str, list[str]] = collections.defaultdict(list)
    for k in ka:
        ga[match_key_name(k)].append(k)
    for k in kb:
        gb[match_key_name(k)].append(k)
    pairs: list[tuple[str, str]] = []
    only_a: list[str] = []
    only_b: list[str] = []
    for key in dict.fromkeys(list(ga) + list(gb)):
        la, lb = ga.get(key, []), gb.get(key, [])
        if len(la) == 1 and len(lb) == 1:
            pairs.append((la[0], lb[0]))
            continue
        pairs += [(k, k) for k in la if k in lb]
        only_a += [k for k in la if k not in lb]
        only_b += [k for k in lb if k not in la]
    return pairs, only_a, only_b


def diff_inputs(
    path_a: str, path_b: str
) -> tuple[list[tuple[str, str, str]], list[str], list[str]]:
    """-> ([(header, file in A, file in B)], files only in A, only in B) for
    two assembly files (one pair, no header) or two directories: their .s
    files of the same name, each pair under "== <name without .s>"."""
    if os.path.isdir(path_a) and os.path.isdir(path_b):
        fa, fb = (
            {
                f
                for f in os.listdir(d)
                if f.endswith(".s") and os.path.isfile(os.path.join(d, f))
            }
            for d in (path_a, path_b)
        )
        pairs = [
            (f"== {f[:-2]}", os.path.join(path_a, f), os.path.join(path_b, f))
            for f in sorted(fa & fb)
        ]
        return pairs, sorted(fa - fb), sorted(fb - fa)
    if os.path.isfile(path_a) and os.path.isfile(path_b):
        return [("", path_a, path_b)], [], []
    sys.exit(
        f"error: diff takes two assembly files or two directories of them, "
        f"not {path_a!r} and {path_b!r}"
    )


def cmd_diff(a: argparse.Namespace) -> None:
    pairs, files_a, files_b = diff_inputs(a.asm_a, a.asm_b)
    print(
        "dAlloc = change in allocated VGPRs (the kernel descriptor's next_free_vgpr: "
        "arch VGPRs aligned to 4 + AGPRs from gfx90a on, the larger of the two on gfx908)"
    )
    print(
        "nSGPR = numbered SGPRs (without VCC, flat_scratch and XNACK, which the "
        "remarks' TotalSGPRs count)"
    )
    print(
        f"{'dAlloc':>6} {'Alloc':>9} {'VGPR':>9} {'AGPR':>7} {'nSGPR':>9} {'scratch':>11} {'dyn':>5}  kernel"
    )
    for header, path_a, path_b in pairs:
        if header:
            print(header)
        _diff_modules(AsmModel(path_a), AsmModel(path_b), a)
    for label, files in (("A", files_a), ("B", files_b)):
        if files:
            print(f"== only in {label}: {', '.join(files)}")


def _diff_modules(ma: AsmModel, mb: AsmModel, a: argparse.Namespace) -> None:
    """The rows of `diff` for one pair of assembly files."""
    ka, kb = ma.select_kernels(a.kernel), mb.select_kernels(a.kernel)
    pairs, only_a, only_b = pair_kernels(ka, kb)
    dem = demangle_all(sorted(set(ka) | set(kb)))
    rows: list[tuple[int, str, KernelRow, KernelRow]] = []
    for k, k_b in pairs:
        ra, rb = _kernel_row(ma, k), _kernel_row(mb, k_b)
        # Sort by the allocated VGPRs (see AsmModel.total_vgprs), which is
        # what limits occupancy: a change that moves registers from AGPRs to
        # arch VGPRs can raise VGPR while lowering the allocation.
        rows.append((rb["alloc"] - ra["alloc"], k, ra, rb))
    rows.sort(key=lambda r: (r[0], r[1]))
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
        pa, pb = display(ma, ra["peak"], dem), display(mb, rb["peak"], dem)
        if pa != pb or a.verbose:
            print(f"{'':>62}peak: {short(pa, 60)} -> {short(pb, 60)}")
    for label, lst in (("only in A", only_a), ("only in B", only_b)):
        for k in lst:
            print(f"  [{label}] {short(dem[k], a.width)}")


###############################################################################
# dynstack
###############################################################################

# The name after an IR sigil (@f, %x): quoted, or LLVM's identifier
# characters, which include '-'.
_IR_NAME = r"\"[^\"]+\"|[-\w.$]+"
# In a quoted IR name, LLVM writes '\' as \\, and '"' and each byte that is
# not printable ASCII as \XX (hex); its parser reads either form for any byte.
_IR_ESCAPE = re.compile(rb"\\(\\|[0-9A-Fa-f]{2})")


def ir_unquote(name: str) -> str:
    """A function name as the IR writes it (after the '@') -> its symbol's
    name, the same string unquote() gives for the assembly's spelling of it."""
    if not name.startswith('"'):
        return name
    raw = _IR_ESCAPE.sub(
        lambda m: b"\\" if m.group(1) == b"\\" else bytes([int(m.group(1), 16)]),
        name[1:-1].encode("utf-8", errors="surrogateescape"),
    )
    # A leading \01 tells LLVM to use the rest as the symbol's name as it is
    # (clang gives it to an asm label only on targets that prefix symbols,
    # such as Darwin, so for AMDGPU only hand-written IR has one).
    return raw.removeprefix(b"\x01").decode("utf-8", errors="surrogateescape")


DEFINE_RE = re.compile(r"^(?:define|declare)\s+(.*?)@(" + _IR_NAME + r")\((.*)$")
ATTR_RE = re.compile(r"^attributes #(\d+) = \{(.*)\}\s*$")
# A call, invoke or callbr instruction (one per line) up to its keyword.
CALL_HEAD_RE = re.compile(
    r"^\s*(?:%(?:" + _IR_NAME + r")\s*=\s*)?(?:(?:tail|musttail|notail)\s+)?"
    r"(?:call|invoke|callbr)\s"
)
# One token of an instruction: a string, a global or local name (also a
# named type: %struct.S), a word (keyword, type, number) or one character.
_IR_TOKEN = re.compile(r"\s*(\"[^\"]*\"|[@%](?:" + _IR_NAME + r")|[-\w.$]+|\S)")
# The tokens a type can start with. Nothing before the type in a call
# (fast-math flags, calling convention, return attributes, addrspace(N))
# is one of them.
_IR_TYPE_START = re.compile(
    r"[%{<\[]|(?:void|half|bfloat|float|double|fp128|x86_fp80|ppc_fp128|x86_amx"
    r"|ptr|label|token|metadata|target|i\d+)$"
)
_OPEN, _CLOSE = frozenset("({[<"), frozenset(")}]>")


class IRCall(NamedTuple):
    """A call site. kind: "direct" (callee is the called function's name),
    "indirect" (through a pointer; callee is "") or "asm" (inline asm)."""

    kind: str
    callee: str


def _skip_group(toks: Iterator[str]) -> None:
    """Consume toks up to the bracket that closes one already consumed."""
    depth = 1
    for t in toks:
        if t in _OPEN:
            depth += 1
        elif t in _CLOSE:
            depth -= 1
            if not depth:
                return


def parse_call(line: str) -> IRCall | None:
    """The call site of a call, invoke or callbr instruction; None for any
    other line. The LangRef syntax is

      [%r =] [tail|musttail|notail] call [fast-math flags] [cconv] [ret attrs]
          [addrspace(N)] <ty>|<fnty> <callee>(<args>) ...

    (invoke and callbr: without the tail marker and flags). The return type
    can be a named type, written like a local value (%struct.S), and <fnty>
    adds a parameter list (%struct.S (ptr, ...)), so the callee is the
    operand after the type, not the first name with a sigil."""
    # Most lines are no call: the substring test rules them out faster.
    head = CALL_HEAD_RE.match(line) if "call" in line or "invoke" in line else None
    if head is None:
        return None
    toks = (m.group(1) for m in _IR_TOKEN.finditer(line, head.end()))
    t = next(toks, "")
    # Words before the type, some with an argument: (8), (i32 0, 10) or 8.
    while t and not _IR_TYPE_START.match(t):
        if t in _OPEN:
            _skip_group(toks)
        t = next(toks, "")
    if t in _OPEN:  # {...}, <{...}>, <N x T>, [N x T]
        _skip_group(toks)
    t = next(toks, "")
    # ptr addrspace(N), target(...) and the parameter list of <fnty>.
    while t in ("addrspace", "("):
        if t == "addrspace":
            next(toks, "")
        _skip_group(toks)
        t = next(toks, "")
    if t.startswith("@"):
        return IRCall("direct", ir_unquote(t[1:]))
    if t == "asm":
        return IRCall("asm", "")
    # A local value (%fp) or a constant expression: LLVM's
    # getCalledFunction() has no function for either.
    return IRCall("indirect", "") if t else None


LINKAGES = frozenset(
    (
        "private",
        "internal",
        "available_externally",
        "linkonce",
        "weak",
        "common",
        "appending",
        "extern_weak",
        "linkonce_odr",
        "weak_odr",
        "external",
    )
)
# Linkages without an exact definition (GlobalValue::hasExactDefinition): the
# linker may pick another definition, so FunctionAttrs infers nothing from
# the body, norecurse included.
NON_EXACT = frozenset(
    (
        "linkonce",
        "linkonce_odr",
        "weak",
        "weak_odr",
        "available_externally",
        "common",
        "extern_weak",
    )
)
# The reason kind of a call to a function the module only declares.
DECL_KIND = "declaration (no body in this module)"


def ir_linkage(pre: str) -> str:
    """The linkage of a define/declare from the text between the keyword and
    the function name, e.g. 'internal fastcc i32 ' -> 'internal'. LLVM omits
    'external'."""
    words = pre.split(None, 1)
    return words[0] if words and words[0] in LINKAGES else "external"


def ir_attr_groups(rest: str) -> list[str]:
    """The attribute groups of a define/declare (the N of each #N) from the
    text after the '(' that opens its argument list. LLVM writes them after
    the ')' that closes it, followed by e.g. comdat($name) and align N; the
    parameter attributes can hold brackets and strings."""
    toks = (m.group(1) for m in _IR_TOKEN.finditer(rest))
    _skip_group(toks)
    after = list(toks)
    return [n for t, n in zip(after, after[1:]) if t == "#"]


class IRModel:
    """Function attributes, linkage and call sites from a textual .ll (or .bc)."""

    def __init__(self, path: str) -> None:
        if path.endswith(".bc"):
            lines = split_lines(run_text([find_tool("llvm-dis"), path, "-o", "-"]))
        else:
            # Lines end at '\n' (a quoted name can hold a raw '\r'), less the
            # '\r' of a CRLF file.
            with open(
                path, encoding="utf-8", errors="surrogateescape", newline=""
            ) as f:
                lines = [ln.removesuffix("\r") for ln in split_lines(f.read())]
        attrs: dict[str, set[str]] = {}
        for line in lines:
            if line.startswith("attributes #"):
                m = ATTR_RE.match(line)
                if m:
                    attrs[m.group(1)] = set(m.group(2).split())
        self.fns: dict[str, FnInfo] = {}
        cur: FnInfo | None = None
        for line in lines:
            if line.startswith("define ") or line.startswith("declare "):
                m = DEFINE_RE.match(line)
                if not m:
                    continue
                pre, name, rest = m.groups()
                name = ir_unquote(name)
                at: set[str] = set()
                for g in ir_attr_groups(rest):
                    at |= attrs.get(g, set())
                info: FnInfo = {
                    "linkage": ir_linkage(pre),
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
            call = parse_call(line)
            if call is None:
                continue
            if call.kind == "asm":
                cur["asm"] += 1
            elif call.kind == "indirect":
                cur["indirect"] += 1
            else:
                cur["calls"][call.callee] += 1
        self.callers: dict[str, set[str]] = collections.defaultdict(set)
        for fn, info in self.fns.items():
            for c in info["calls"]:
                self.callers[c].add(fn)
        self._dem: dict[str, str] | None = None

    def demangled(self) -> dict[str, str]:
        """Every function name the module defines, declares or calls,
        demangled with one demangler run."""
        if self._dem is None:
            self._dem = demangle_all(sorted(set(self.fns) | set(self.callers)))
        return self._dem

    def ok(self, fn: str) -> bool:
        """Would LLVM's bottom-up norecurse inference accept a call to fn?"""
        info = self.fns.get(fn)
        if info is None:
            return False
        return info["norecurse"] or (info["decl"] and info["nocallback"])

    def internal(self, fn: str) -> bool:
        """Internal linkage, which the top-down inference needs (private
        is not enough)."""
        info = self.fns.get(fn)
        return info is not None and info["linkage"] == "internal"

    def plain_declaration(self, fn: str) -> bool:
        """A declaration that is not an intrinsic: the backend counts a call
        to it as an indirect call (see declaration_reasons)."""
        info = self.fns.get(fn)
        return info is not None and info["decl"] and not fn.startswith("llvm.")

    def reasons(self, fn: str) -> list[Reason]:
        """Why LLVM could not mark fn norecurse: what stops the bottom-up
        inference (function-attrs) and the top-down one (rpo-function-attrs).
        Example functions are named demangled, in the order of their mangled
        names, so the text is stable from run to run."""
        info = self.fns.get(fn)
        if info is None:
            return [Reason("not in IR", "not in IR")]
        if info["norecurse"]:
            return []
        if info["decl"]:
            # Nothing infers attributes of a declaration.
            if fn.startswith("llvm."):
                return [
                    Reason(
                        "intrinsic without norecurse",
                        "declaration without norecurse (intrinsic)",
                    )
                ]
            return [
                Reason(
                    "declaration without norecurse",
                    "declaration without norecurse (no body in this module)",
                )
            ]
        lk = info["linkage"]
        dem = self.demangled()
        r = []
        if lk in NON_EXACT:
            r.append(
                Reason(
                    "non-exact definition",
                    f"non-exact definition ({lk}): bottom-up norecurse inference is skipped",
                )
            )
        if info["asm"]:
            r.append(
                Reason(
                    "inline asm",
                    f"contains {info['asm']} inline-asm call(s): bottom-up inference "
                    "treats asm as an unknown callee",
                )
            )
        if info["indirect"]:
            r.append(Reason("indirect calls", f"{info['indirect']} indirect call(s)"))
        if fn in info["calls"]:
            r.append(Reason("directly self-recursive", "directly self-recursive"))
        bad = sorted(c for c in info["calls"] if c != fn and not self.ok(c))
        intr = [c for c in bad if c.startswith("llvm.")]
        bad = [c for c in bad if not c.startswith("llvm.")]
        if intr:
            r.append(
                Reason(
                    "calls intrinsics without norecurse/nocallback",
                    "calls intrinsic(s) without norecurse/nocallback: "
                    + examples(intr, 6),
                )
            )
        if bad:
            r.append(
                Reason(
                    "calls non-norecurse functions",
                    "calls non-norecurse: " + examples([dem[c] for c in bad], 6),
                )
            )
        if lk != "internal":
            r.append(
                Reason(
                    "not internal",
                    f"not internal ({lk}): top-down inference needs internal linkage "
                    "(every caller known)",
                )
            )
        else:
            nr = sorted(
                c
                for c in self.callers.get(fn, ())
                if not (c in self.fns and self.fns[c]["norecurse"])
            )
            if nr:
                r.append(
                    Reason(
                        "top-down blocked by callers",
                        f"top-down blocked by {len(nr)} non-norecurse caller(s), e.g. "
                        + examples([dem[c] for c in nr], 3),
                    )
                )
        return r or [
            Reason("no norecurse attribute", "unknown (no norecurse attribute)")
        ]

    def declaration_reasons(self, fn: str) -> list[Reason]:
        """Why a call to fn, a plain_declaration, makes the stack dynamic.
        The backend (AMDGPUResourceUsageAnalysis) counts a call to a function
        without a body as an indirect call whatever its attributes, and as
        recursion unless fn has norecurse; nocallback, which lets LLVM infer
        the caller's norecurse, does not count there. One kind, so `blame`
        has one row per declaration."""
        info = self.fns.get(fn)
        r = [
            Reason(
                DECL_KIND,
                "no body in this module: the backend counts a call to it as an "
                "indirect call, which makes the stack dynamic",
            )
        ]
        if not (info and info["norecurse"]):
            r.append(
                Reason(
                    DECL_KIND,
                    "no norecurse attribute: the call also sets has_recursion",
                )
            )
        return r


DYN_FLAGS = ("has_recursion", "has_indirect_call", "has_dyn_sized_stack")


def analyze_dynstack(
    m: AsmModel, ir: IRModel | None, kernels: list[str], include_all: bool = False
) -> tuple[list[DynEntry], collections.Counter[tuple[str, str]], int]:
    """-> (entries, blame, n_dyn). One entry per kernel (only dynamic-stack
    kernels unless include_all) listing every reachable function with one of
    DYN_FLAGS set for itself and, with IR, the calls that set them: why each
    callee it keeps as a call is not norecurse, and which callees are only
    declared. blame: see count_blame."""
    entries: list[DynEntry] = []
    n_dyn = 0
    for k in kernels:
        dyn = _kernel_dyn(m, k)
        n_dyn += bool(dyn)
        if not dyn and not include_all:
            continue
        seen: set[str] = set()
        order: list[str] = []
        stack = [k]
        while stack:
            f = stack.pop()
            if f in seen:
                continue
            seen.add(f)
            order.append(f)
            stack.extend(reversed(m.callees(f)))
        sources: list[DynSource] = []
        for f in order:
            own = [x for x in DYN_FLAGS if m.own(f, x)]
            if not own:
                continue
            src: DynSource = {
                "fn": f,
                "own": own,
                "in_ir": None,
                "indirect": 0,
                "calls": [],
            }
            sources.append(src)
            if ir is None:
                continue
            info = ir.fns.get(f)
            src["in_ir"] = info is not None
            if info is None:
                continue
            src["indirect"] = info["indirect"]
            # Calls that survived to codegen are the ones in the asm callee
            # list. The backend keeps no symbols for a declared callee and
            # counts the call as indirect: those come from the IR.
            callees = m.callees(f)
            calls = [(c, False) for c in callees if not ir.ok(c)]
            if "has_indirect_call" in own:
                calls += [
                    (c, True)
                    for c in info["calls"]
                    if ir.plain_declaration(c) and c not in callees
                ]
            for c, decl in calls:
                reasons = ir.declaration_reasons(c) if decl else ir.reasons(c)
                src["calls"].append(
                    {
                        "callee": c,
                        "decl": decl,
                        "reasons": [r.detail for r in reasons],
                        "kinds": [r.kind for r in reasons],
                    }
                )
        entries.append(
            {
                "kernel": k,
                "dyn": dyn,
                "flags": {x: m.total(k, x) for x in DYN_FLAGS},
                "sources": sources,
            }
        )
    return entries, count_blame(entries), n_dyn


def count_blame(
    entries: Iterable[DynEntry],
) -> collections.Counter[tuple[str, str]]:
    """Per (callee, reason kind): how many dynamic-stack kernels' entries
    have a call to callee with a reason of that kind. Computed from the
    entries alone, so `merge` counts a kernel several inputs share once."""
    blame: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for e in entries:
        if not e["dyn"]:
            continue
        for src in e["sources"]:
            for call in src["calls"]:
                for kind in call["kinds"]:
                    blame[(call["callee"], kind)].add(e["kernel"])
    return collections.Counter({key: len(ks) for key, ks in blame.items()})


def blame_rows(blame: collections.Counter[tuple[str, str]]) -> list[list[Any]]:
    """[[callee, reason kind, kernels]], most kernels first."""
    return [
        [c, r, n] for (c, r), n in sorted(blame.items(), key=lambda x: (-x[1], x[0]))
    ]


def cmd_dynstack(a: argparse.Namespace) -> None:
    ir = IRModel(a.ir) if a.ir else None
    mods = [(h, AsmModel(path, ir)) for h, path in zip(module_headers(a.asm), a.asm)]
    dem_all = demangle_all(sorted({f for _, m in mods for f in m.funcs}))

    def d(x: str) -> str:
        return short(dem_all.get(x) or demangle(x), a.width)

    n_kernels = n_dyn = 0
    blame: collections.Counter[tuple[str, str]] = collections.Counter()
    for header, m in mods:
        kernels = m.select_kernels(a.kernel)
        entries, mod_blame, mod_dyn = analyze_dynstack(m, ir, kernels, a.all)
        if header and entries:
            print(header)
        for e in entries:
            # The flags under LLVM's names, as in the "own" lists below:
            # has_dyn_sized_stack is not only an alloca (see TREE_LEGEND).
            flags = " ".join(f"{f}={e['flags'][f]}" for f in DYN_FLAGS)
            print(f"== {d(e['kernel'])}  dynamic_stack={bool(e['dyn'])}  {flags}")
            for src in e["sources"]:
                print(f"   {d(src['fn'])}: own {', '.join(src['own'])}")
                if src["in_ir"] is False:
                    print("      (not found in IR)")
                    continue
                if src["indirect"]:
                    print(f"      {src['indirect']} indirect call(s)")
                for call in src["calls"]:
                    what = "a declaration" if call["decl"] else "which is not norecurse"
                    print(f"      -> calls {d(call['callee'])}, {what}:")
                    for r in call["reasons"]:
                        print(f"           - {r}")
            print()
        n_kernels += len(kernels)
        n_dyn += mod_dyn
        blame.update(mod_blame)
    print(f"{n_dyn} of {n_kernels} kernel(s) use a dynamic stack")
    if blame:
        print(
            "== callees whose calls make the stack dynamic: not norecurse, or only "
            "declared (number of dynamic-stack kernels that call them):"
        )
        for c, r, n in blame_rows(blame)[: a.top]:
            print(f"  {n:>4}  {d(c)}: {r}")
    if ir is None and n_dyn:
        # --ir is the IR of one module: it takes one assembly file.
        how = (
            "run dynstack on one assembly file with --ir <its module's .ll/.bc>"
            if len(mods) > 1
            else "pass --ir <the module's .ll/.bc>"
        )
        print(
            f"({how}, e.g. postlto.bc from `link --save-ir`, to see why each "
            "callee is not norecurse and which are only declared)"
        )


###############################################################################
# json (machine-readable tree + dynstack, for resource_usage_dashboard.py)
###############################################################################

JSON_KEYS = ("num_vgpr", "num_agpr", "numbered_sgpr", "private_seg_size")


def cmd_json(a: argparse.Namespace) -> None:
    ir = IRModel(a.ir) if a.ir else None
    m = AsmModel(a.asm, ir)
    kernels = m.select_kernels(a.kernel)
    reach = sorted(m.reachable(kernels))
    dem = demangle_all(reach)
    funcs: dict[str, FuncJson] = {}
    for fn in reach:
        for node in [fn, *m.pseudo_children(fn)]:
            if node not in funcs:
                funcs[node] = {
                    "d": display(m, node, dem),
                    "own": [m.own(node, x) for x in JSON_KEYS],
                    "tot": [m.total(node, x) for x in JSON_KEYS],
                    "fl": flags(m, node),
                    "tfl": flags(m, node, own=False),
                    "c": m.children(node),
                }
    krows: list[dict[str, object]] = []
    for k in kernels:
        r = _kernel_row(m, k)
        krows.append(
            {key: v for key, v in r.items() if key != "peak"}
            | {"m": k, "peak_path": m.peak_path(k)}
        )
    entries, blame, n_dyn = analyze_dynstack(m, ir, kernels)
    # Every name the output uses has an entry; a declared callee has no
    # symbols, so only its name (see FuncJson).
    decls = sorted(
        {
            call["callee"]
            for e in entries
            for s in e["sources"]
            for call in s["calls"]
            if call["decl"] and call["callee"] not in funcs
        }
    )
    for fn, d in demangle_all(decls).items():
        funcs[fn] = {
            "d": d,
            "own": [0] * len(JSON_KEYS),
            "tot": [0] * len(JSON_KEYS),
            "fl": [],
            "tfl": [],
            "c": [],
            "decl": True,
        }
    out = {
        "version": 1,
        "has_ir": ir is not None,
        "funcs": funcs,
        "kernels": krows,
        "dynstack": entries,
        "n_dyn": n_dyn,
        "blame": blame_rows(blame),
    }
    with output(a.output) as f:
        json.dump(out, f, separators=(",", ":"))


def input_labels(paths: list[str]) -> list[str]:
    """How a command reading several inputs tells them apart (merge's
    qualifiers, the headers of tree and dynstack): file names without
    extension, else the paths, else positions, whichever is unique first.
    Without '@', so a merged name's qualifier is whatever follows its last
    '@'."""
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    for names in (stems, paths):
        labels = [x.replace("@", "_") for x in names]
        if len(set(labels)) == len(labels):
            return labels
    return [str(i) for i in range(len(paths))]


def cmd_merge(a: argparse.Namespace) -> None:
    """Combine `json` outputs of several assembly files (e.g. one per TU) into
    one, for the dashboard. Each file is its own module: a function defined in
    several of them (a shared helper) has one entry where every definition is
    the same, including everything it calls; otherwise each input keeps its
    own, as "<name>@<input>" (see input_labels). That qualifier depends on
    the inputs of this run (whether the other copies differ), so it is not a
    stable identity: to match names across two merged outputs, drop it, i.e.
    everything from the last '@' (mangled names have none). A kernel is the
    same where its kernel row is too (it adds the kernel descriptor's
    values); one several inputs share (e.g. a template kernel every TU
    instantiates) is one kernel: one row and dynstack entry, counted once in
    n_dyn and blame. A function an input only declares (FuncJson decl) gets
    the entry of the definition another input has, unless that is split."""
    # The inputs are `json` outputs; their contents are passed through as is.
    docs: list[dict[str, Any]] = []
    for path in a.inputs:
        with open(path, encoding="utf-8", errors="surrogateescape") as inp:
            docs.append(json.load(inp))
    labels = input_labels(a.inputs)
    defs: dict[str, list[int]] = collections.defaultdict(list)  # defining inputs
    decls: dict[str, Any] = {}  # declared-only name -> its first entry
    callers: dict[str, set[str]] = collections.defaultdict(set)
    # name -> the distinct definitions: funcs entry, and kernel row or None
    versions: dict[str, set[str]] = collections.defaultdict(set)
    for i, d in enumerate(docs):
        rows = {k["m"]: k for k in d.get("kernels", [])}
        for fn, info in d.get("funcs", {}).items():
            if info.get("decl"):
                decls.setdefault(fn, info)
                continue
            defs[fn].append(i)
            versions[fn].add(json.dumps([info, rows.get(fn)], sort_keys=True))
            for c in info.get("c", []):
                callers[c].add(fn)
    split = {fn for fn, v in versions.items() if len(v) > 1}
    # A function whose entries are the same but whose callees are split
    # reaches different code per input: split it too.
    work = list(split)
    while work:
        for fn in callers.get(work.pop(), ()):
            if fn not in split and len(defs[fn]) > 1:
                split.add(fn)
                work.append(fn)

    def q(i: int, name: str) -> str:
        """name as input i's merged output knows it."""
        split_here = name in split and i in defs.get(name, ())
        return f"{name}@{labels[i]}" if split_here else name

    has_ir = False
    funcs: dict[str, Any] = {}
    kernels: dict[str, Any] = {}  # merged name -> row
    dynstack: dict[str, Any] = {}  # merged kernel name -> entry
    # Every input that has a name not split has the same definition of it:
    # the first one's is taken.
    for i, d in enumerate(docs):
        for fn, info in d.get("funcs", {}).items():
            if info.get("decl") or q(i, fn) in funcs:
                continue  # declared only, or the same in an earlier input
            entry = dict(info, c=[q(i, c) for c in info.get("c", [])])
            if fn in split:
                entry["d"] = f"{info.get('d', fn)}  [{labels[i]}]"
            funcs[q(i, fn)] = entry
        for k in d.get("kernels", []):
            path = [q(i, x) for x in k.get("peak_path", [])]
            kernels.setdefault(q(i, k["m"]), dict(k, m=q(i, k["m"]), peak_path=path))
        for e in d.get("dynstack", []):
            if q(i, e["kernel"]) in dynstack:
                continue
            sources = [
                dict(
                    s,
                    fn=q(i, s["fn"]),
                    calls=[
                        dict(c, callee=q(i, c["callee"])) for c in s.get("calls", [])
                    ],
                )
                for s in e.get("sources", [])
            ]
            dynstack[q(i, e["kernel"])] = dict(
                e, kernel=q(i, e["kernel"]), sources=sources
            )
        has_ir = has_ir or d.get("has_ir", False)
    for fn, info in decls.items():
        funcs.setdefault(fn, info)
    entries = list(dynstack.values())
    out = {
        "version": 1,
        "has_ir": has_ir,
        "funcs": funcs,
        "kernels": list(kernels.values()),
        "dynstack": entries,
        # A json output's n_dyn is its number of kernel rows with dyn set.
        "n_dyn": sum(bool(k["dyn"]) for k in kernels.values()),
        "blame": blame_rows(count_blame(entries)),
    }
    if split:
        print(
            f"note: {len(split)} function(s) differ between inputs (e.g. helpers "
            f"compiled differently per TU, or calling such a helper); each input's "
            f"version is kept as <name>@<input>: {examples(sorted(split), 5)}",
            file=sys.stderr,
        )
    with output(a.output) as f:
        json.dump(out, f, separators=(",", ":"))


###############################################################################
# hotspots
###############################################################################

# v7 or the last register of v[4:7]
VREG_RE = re.compile(r"(?<![\w\[])v(\d+)\b|v\[\d+:(\d+)\]")


def cmd_hotspots(a: argparse.Namespace) -> None:
    objdump = find_tool("llvm-objdump")
    out = run_text(
        [objdump, "-d", "--no-show-raw-insn", "--symbolize-operands", a.code_object]
    )
    funcs: dict[str, list[tuple[int, str]]] = {}
    cur: str | None = None
    hdr = re.compile(r"^([0-9a-fA-F]+) <(.+)>:$")
    addr_re = re.compile(r"//\s*([0-9a-fA-F]+):?")
    for line in split_lines(out):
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
        # (address, instruction, highest VGPR it names or -1)
        regs: list[tuple[int, str, int]] = []
        for addr, insn in insns:
            operands = insn.split(" ", 1)[1] if " " in insn else ""
            hi = max(
                (int(one or last) for one, last in VREG_RE.findall(operands)),
                default=-1,
            )
            regs.append((addr, insn, hi))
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
        res = run_text(
            [
                sym,
                "--inlining",
                "--functions=linkage",
                "--demangle",
                "--obj",
                a.code_object,
            ],
            stdin="\n".join(hex(x[0]) for x in hot),
            check=False,
        )
        blocks = res.strip("\n").split("\n\n")
        by_loc: collections.Counter[tuple[str, str]] = collections.Counter()
        by_frame: collections.Counter[str] = collections.Counter()
        insn_of: dict[tuple[str, str], str] = {}
        for (addr, insn, _), blk in zip(hot, blocks):
            lines = split_lines(blk)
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
            insn_of.setdefault(key, insn)
            for fn, _ in frames:
                by_frame[fn] += 1
        print(f"\n   {'#insn':>5}  source location (innermost)  [inlined into ...]")
        for (loc, chain), n in by_loc.most_common(a.top):
            print(f"   {n:>5}  {loc}" + (f"\n          [{chain}]" if chain else ""))
            if a.examples:
                print(f"          e.g. {short(insn_of[(loc, chain)], 90)}")
        print(f"\n   {'#insn':>5}  inlined function on the stack of hot instructions")
        for fn, n in by_frame.most_common(a.top):
            print(f"   {n:>5}  {short(fn, a.width)}")
        if not any(k[0] != "(no line info)" for k in by_loc):
            print(
                "\n   no line info: build the bitcode/objects with -gline-tables-only "
                "and re-link."
            )
        print()


def _trim(loc: str, prefix: str | None) -> str:
    if prefix and loc.startswith(prefix):
        return loc[len(prefix) :].lstrip("/")
    return re.sub(r"^.*?/(src|include)/", r"\1/", loc)


###############################################################################
# link
###############################################################################

IR_DEF_HEAD_RE = re.compile(
    r"^define\s+(?P<pre>[^@]*?)\s*(?P<ret>void|i\d+|float|double|half|ptr(?: addrspace\(\d+\))?|<[^>]+>|\{[^}]*\})\s+@(?P<name>"
    + _IR_NAME
    + r")\("
)


def parse_define(line: str) -> tuple[str, str, str, str] | None:
    """-> (pre, ret, name, params) for a `define` line, or None; name as the
    IR writes it (ir_unquote() gives the function's name).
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
    return (m.group("pre"), m.group("ret"), m.group("name"), line[m.end() : i - 1])


SIMPLE_TY = re.compile(
    r"^(i\d+|float|double|half|ptr(?: addrspace\(\d+\))?|<\d+ x (?:i\d+|float|double|half)>)$"
)


def _split_params(params: str) -> list[str]:
    out: list[str] = []
    depth, cur = 0, ""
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


def _param_type(p: str) -> str | None:
    """IR type of one parameter, or None if it can't be a kernel argument."""
    p = p.strip()
    if re.search(r"\b(byval|sret|byref|inalloca|preallocated)\b", p):
        return None
    m = TYPE_PREFIX.match(p)
    return m.group(1) if m else None


def layer_kernel_name(fn: str) -> str:
    """Wrapper kernel name derived from the wrapped function's (mangled) name,
    not its position, so `diff` of two `link --layers` runs pairs the same
    function on both sides even when functions are added or reordered."""
    # ASCII: an IR name without quotes has no other letters.
    safe = re.sub(r"[^\w.]", "_", fn, flags=re.ASCII)
    if safe != fn:  # keep sanitized names unique
        # The name's own bytes (a byte that is not UTF-8 included).
        raw = fn.encode("utf-8", errors="surrogateescape")
        safe += "_" + hashlib.sha1(raw, usedforsecurity=False).hexdigest()[:8]
    return "__rct_layer_" + safe


def make_layer_module(
    bitcode: str, regex: str, guard: bool, out_ll: str
) -> tuple[list[tuple[str, str]], list[str], dict[str, str]]:
    """Emit one wrapper kernel per defined function matching regex, called with
    kernel arguments of the exact IR parameter types, so LTO can inline the
    whole subtree into the wrapper. The module gets the bitcode's target
    datalayout and triple, which LTO needs to link the two."""
    text = run_text([find_tool("llvm-dis"), bitcode, "-o", "-"])
    target: list[str] = []
    # function name -> (its IR spelling, return type, parameters)
    defs: dict[str, tuple[str, str, str]] = {}
    for line in split_lines(text):
        if line.startswith(("target datalayout ", "target triple ")):
            target.append(line)
            continue
        if not line.startswith("define "):
            continue
        parsed = parse_define(line)
        if not parsed or "amdgpu_kernel" in parsed[0]:
            continue
        pre, ret, spelled, params = parsed
        if ir_linkage(pre) in ("internal", "private"):
            continue  # cannot be referenced from another module
        defs.setdefault(ir_unquote(spelled), (spelled, ret, params))
    names = list(defs)
    dem = demangle_all(names)
    r = re.compile(regex)
    chosen: list[tuple[str, str, str, list[str]]] = []
    skipped: list[str] = []
    for n in names:
        if not (r.search(n) or r.search(dem[n])):
            continue
        spelled, ret, params = defs[n]
        maybe_tys = [_param_type(p) for p in _split_params(params)]
        tys = [t for t in maybe_tys if t is not None]
        if len(tys) != len(maybe_tys) or not (ret == "void" or SIMPLE_TY.match(ret)):
            skipped.append(n)
            continue
        chosen.append((n, spelled, ret, tys))
    lines = ["; generated by resource_call_tree.py link --layers", *target, ""]
    manifest: list[tuple[str, str]] = []
    for n, spelled, ret, tys in chosen:
        kname = layer_kernel_name(n)
        manifest.append((kname, n))
        kparams = [f"{t} %a{j}" for j, t in enumerate(tys)]
        if ret != "void":
            kparams.append("ptr addrspace(1) %out")
        args = ", ".join(f"{t} %a{j}" for j, t in enumerate(tys))
        lines.append(f'declare {ret} @{spelled}({", ".join(tys)})')
        lines.append(f'define amdgpu_kernel void @{kname}({", ".join(kparams)}) #0 {{')
        lines.append("entry:")
        if guard:
            lines.append("  %tid = call i32 @llvm.amdgcn.workitem.id.x()")
            lines.append("  %first = icmp eq i32 %tid, 0")
            lines.append("  br i1 %first, label %body, label %done")
            lines.append("body:")
        call = f"call {ret} @{spelled}({args})"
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
    with output(out_ll) as f:
        f.write("\n".join(lines) + "\n")
    return manifest, skipped, dem


def ir_kernel_names(text: str) -> list[str]:
    """The names of the kernels an IR module defines."""
    return [
        ir_unquote(n)
        for n in re.findall(
            r"^define [^@]*amdgpu_kernel [^@]*@(" + _IR_NAME + r")\(", text, re.M
        )
    ]


def version_script(symbols: list[str], kernels: list[str]) -> str:
    """An ld.lld version script that exports symbols (patterns, as given)
    and kernels (names, quoted so that ld.lld takes each for exactly that
    name, not a pattern), and nothing else."""
    lines = ["{", "  global:"]
    lines += [f"    {s};" for s in symbols]
    lines += [f'    "{k}";' for k in kernels]
    return "\n".join(lines + ["  local: *;", "};", ""])


# What `link` writes into --out besides probe<i>.bc and probe.hsaco (and its
# save-temps, probe.hsaco.*).
LINK_OUTPUTS = (
    "probe.s",
    "postlto.bc",
    "layers.ll",
    "layers.bc",
    "layers.tsv",
    "export.map",
)


def cmd_link(a: argparse.Namespace) -> None:
    if not a.bitcode or not os.path.exists(a.bitcode):
        sys.exit(f"error: bitcode not found: {a.bitcode!r}")
    if a.probe and not a.include:
        print(
            "warning: no --include: probes compile against $ROCM_PATH/include, "
            "which may not match the bitcode",
            file=sys.stderr,
        )
    os.makedirs(a.out, exist_ok=True)
    # What an earlier link into the same --out left: its save-temps would be
    # counted with this run's below, and an output this run does not write
    # (postlto.bc without --save-ir, layers.tsv without --layers) would sit
    # next to the new probe.s as if it belonged to it. Not this run's inputs.
    inputs_given = {os.path.realpath(p) for p in [a.bitcode, *(a.probe or [])]}
    for f in os.listdir(a.out):
        path = os.path.join(a.out, f)
        ours = f.startswith("probe.hsaco") or f in LINK_OUTPUTS
        if ours and os.path.realpath(path) not in inputs_given:
            os.remove(path)
    clang, lld, llvm_as = (
        find_tool("clang++"),
        find_tool("ld.lld"),
        find_tool("llvm-as"),
    )
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    arch = a.arch
    mcpu = arch.split(":")[0]
    inputs: list[str] = []
    probes: list[str] = a.probe or []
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
    # In prelink mode the library is already inside the probe .bc.
    if a.mode == "lto" or not probes:
        inputs.append(a.bitcode)
    manifest: list[tuple[str, str]] = []
    if a.layers:
        ll = os.path.join(a.out, "layers.ll")
        manifest, skipped, dem = make_layer_module(
            a.bitcode, a.layers, not a.no_guard, ll
        )
        if not manifest:
            sys.exit(f"--layers {a.layers!r} matched no wrappable function")
        lbc = os.path.join(a.out, "layers.bc")
        run([llvm_as, ll, "-o", lbc])
        inputs.append(lbc)
        # csv: a name can contain a tab or a line break.
        with output(os.path.join(a.out, "layers.tsv"), newline="") as f:
            csv.writer(f, dialect="excel-tab").writerows(
                (k, n, dem[n]) for k, n in manifest
            )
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
            kernels += ir_kernel_names(
                run_text([find_tool("llvm-dis"), obj, "-o", "-"])
            )
        vs = os.path.join(a.out, "export.map")
        with output(vs) as f:
            f.write(version_script(a.export_symbol or [], kernels))
        base.append(f"--version-script={vs}")
    for s in a.export_symbol or []:
        base.append(f"--export-dynamic-symbol={s}")
    hsaco = os.path.join(a.out, "probe.hsaco")
    asm = os.path.join(a.out, "probe.s")
    # One link with save-temps gives the code object, its assembly
    # (<out>.lto.s) and the post-LTO IR from the *same* codegen; a second
    # --lto-emit-asm link could differ (LTO codegen is not deterministic).
    run(base + ["-plugin-opt=save-temps"] + inputs + ["-o", hsaco])
    temps = sorted(f for f in os.listdir(a.out) if f.startswith("probe.hsaco."))
    lto_s = [f for f in temps if f.endswith(".lto.s")]
    pre = [f for f in temps if f.endswith(".precodegen.bc")]
    if not lto_s:
        sys.exit("error: ld.lld did not write the LTO assembly (save-temps)")
    if len(lto_s) > 1 or len(pre) > 1:
        sys.exit(
            f"error: ld.lld wrote {len(lto_s)} LTO assembly files and {len(pre)} "
            f"pre-codegen IR files in {a.out} ({', '.join(lto_s + pre)}): LTO code "
            "generation ran in partitions, likely from --lto-opt lto-partitions=N. "
            "Link with one partition: each file has only part of the kernels."
        )
    if a.save_ir and not pre:
        sys.exit("error: ld.lld did not write the post-LTO IR (save-temps)")
    os.replace(os.path.join(a.out, lto_s[0]), asm)
    if a.save_ir:
        os.replace(os.path.join(a.out, pre[0]), os.path.join(a.out, "postlto.bc"))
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


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser, width: int = 110) -> None:
        sp.add_argument("--kernel", help="regex on mangled or demangled kernel name")
        sp.add_argument(
            "--width", type=int, default=width, help="truncate names (0 = never)"
        )

    several = (
        "one or more assembly files; with several, each one's part of the "
        "output starts with '== <file name without extension>' (the path if "
        "names repeat)"
    )
    t = sub.add_parser("tree", help="per-kernel call tree with own/total resources")
    t.add_argument("asm", nargs="+", help=several)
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
        help="with --min-vgpr, still show subtrees carrying REC/INDIRECT/ALLOCA flags",
    )
    t.set_defaults(func=cmd_tree)

    d = sub.add_parser("dynstack", help="explain uses_dynamic_stack")
    d.add_argument("asm", nargs="+", help=several)
    common(d)
    d.add_argument(
        "--ir",
        help="IR of the same module (.ll or .bc), e.g. postlto.bc from `link --save-ir`; "
        "only with one assembly file",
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
        "--ir",
        help="IR of the same module (.ll or .bc): adds the norecurse reasons and "
        "the calls LLVM leaves out of recursion cycles",
    )
    j.add_argument("-o", "--output", default="-")
    j.set_defaults(func=cmd_json)

    mg = sub.add_parser("merge", help="combine several `json` outputs into one")
    mg.add_argument("inputs", nargs="+")
    mg.add_argument("-o", "--output", default="-")
    mg.set_defaults(func=cmd_merge)

    df = sub.add_parser("diff", help="per-kernel totals and peak function, A vs B")
    df.add_argument(
        "asm_a",
        metavar="A",
        help="assembly file, or a directory: then its .s files are paired by "
        "name with B's, each pair's rows under '== <name without .s>'",
    )
    df.add_argument("asm_b", metavar="B", help="the same for the other side")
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
        "--probe",
        action="append",
        help="HIP file with probe kernels (repeatable with --mode lto)",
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
        help="prelink: -mlink-bitcode-file into the probe, then LTO (the "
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
    lk.add_argument(
        "--out",
        required=True,
        help="output directory; what an earlier link wrote there is removed first",
    )
    lk.set_defaults(func=cmd_link)

    a = p.parse_args()
    if a.cmd == "link" and a.mode == "prelink" and len(a.probe or []) > 1:
        # Each probe would get its own copy of the library: duplicate symbols.
        lk.error(
            "--mode prelink takes one --probe; use --mode lto for several, "
            "or #include them into one file"
        )
    if a.cmd == "dynstack" and a.ir and len(a.asm) > 1:
        d.error("--ir is the IR of one module: pass one assembly file with it")
    a.func(a)


if __name__ == "__main__":
    utf8_mode()
    try:
        main()
    except BrokenPipeError:
        pass
