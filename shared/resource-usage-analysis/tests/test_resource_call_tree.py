###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""resource_call_tree.py: per-function resources from AMDGPU assembly.

fixtures/sample-<arch>.s, fixtures/calls-gfx950.s and fixtures/structs-gfx950.s
(the last two with the IR of the same module, <name>-gfx950.ll) are
fixtures/*.hip compiled by a ROCm clang, and fixtures/decl-norecurse-gfx950.s
and fixtures/quoted-gfx950.s are fixtures/<name>.ll compiled by it (see
fixtures/README.md), cut down to the lines the tool reads. The `link`,
`hotspots` and `opt` tests need ROCm's LLVM tools, and the tests that check
demangled names need llvm-cxxfilt (without it the tool keeps names mangled);
they are skipped without them.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import resource_call_tree as rct
from conftest import (
    FIXTURES,
    TOOLS,
    compile_ir,
    llvm_tool,
    needs_rocm,
    non_utf8_env,
    run_tool,
)
from resource_usage_to_csv import find_llvm_tool

GFX908 = FIXTURES / "sample-gfx908.s"
GFX950 = FIXTURES / "sample-gfx950.s"
CALLS = FIXTURES / "calls-gfx950.s"
CALLS_IR = FIXTURES / "calls-gfx950.ll"
STRUCTS = FIXTURES / "structs-gfx950.s"
STRUCTS_IR = FIXTURES / "structs-gfx950.ll"
QUOTED = FIXTURES / "quoted-gfx950.s"
QUOTED_IR = FIXTURES / "quoted.ll"
# quoted.ll's caf\C3\A9 (the tools read text as UTF-8, whatever the locale)
CAFE = "caf\u00e9"

# The demangler the tool uses, found the way it finds it.
needs_cxxfilt = pytest.mark.skipif(
    find_llvm_tool("llvm-cxxfilt") is None,
    reason="needs llvm-cxxfilt to demangle names (set ROCM_PATH)",
)

# calls.hip's mangled names
MIXED, BIG, STACKY = "_Z5mixedPFffEPKfi", "_Z3bigPKfi", "_Z6stackyi"
PING, PONG = "_Z4pingPKfi", "_Z4pongPKfi"
# structs.hip's
MK, OTHER, TWICE = "_Z2mkPKfi", "_Z5otherPKfi", "_ZL5twicef"
VIA, EXT_S = "_Z3viaPF1SfEf", "_Z5ext_sf"
NOT_INTERNAL = (
    "not internal (external): top-down inference needs internal linkage "
    "(every caller known)"
)


def write_asm(tmp_path: Path, text: str, name: str = "t.s") -> str:
    """text as an assembly file, in UTF-8; the surrogate U+DCXX is the byte
    XX (the tools read a byte that is not UTF-8 as that)."""
    p = tmp_path / name
    p.write_text(text, encoding="utf-8", errors="surrogateescape")
    return str(p)


def set_lines(**exprs: str) -> str:
    """`.set .L<fn>.<key>, <expr>` lines from fn__key=expr."""
    out = ""
    for name, expr in exprs.items():
        fn, key = name.rsplit("__", 1)
        out += f"\t.set .L{fn}.{key}, {expr}\n"
    return out


###############################################################################
# Expr


def ev(text: str, **syms: int) -> int:
    return rct.Expr(text).eval(lambda s: syms.get(s, 0))


@pytest.mark.parametrize(
    "text, want",
    [
        ("1+2*3", 7),
        ("(1+2)*3", 9),
        ("10-4-3", 3),
        ("0x10|1", 17),
        ("7&~2", 5),
        ("1<<4>>2", 4),
        ("8<<-1", 4),
        ("8>>-1", 16),
        ("7/0", 0),
        ("7%0", 0),
        ("!0+!5", 1),
        ("-3+5", 2),
        ("max(3, 9, 4)", 9),
        ("max()", 0),
        ("or(0, 0, 2)", 1),
        ("alignto(5, 4)", 8),
        ("alignto(5, 0)", 5),
        ("unknownfn(2, 7)", 7),
    ],
)
def test_expr_eval(text: str, want: int) -> None:
    assert ev(text) == want


def test_expr_symbols_and_resolution() -> None:
    e = rct.Expr("16+max(.La.private_seg_size, f(.Lb.private_seg_size, 2))")
    assert list(e.symbols()) == [".La.private_seg_size", ".Lb.private_seg_size"]
    vals = {".La.private_seg_size": 8, ".Lb.private_seg_size": 32}
    assert e.eval(lambda s: vals[s]) == 48


def test_expr_helpers_override_builtin_functions() -> None:
    e = rct.Expr("max(totalnumvgprs(16, 45), 1)")
    assert e.eval(lambda s: 0, helpers={"totalnumvgprs": lambda a: a[1] + a[0]}) == 61


@pytest.mark.parametrize("text", ["1 + @", "max(1,", "1 +"])
def test_expr_rejects_malformed_input(text: str) -> None:
    with pytest.raises(ValueError):
        rct.Expr(text)


def test_quoted_symbols(tmp_path: Path) -> None:
    # LLVM quotes a symbol whose name has characters other than letters,
    # digits and _.$@, and escapes '"', '\' and a newline in it.
    e = rct.Expr(r'max(".Lh-1.x", ".Lq\"x\\y.x"+".Ln\nl.x")')
    assert list(e.symbols()) == [".Lh-1.x", '.Lq"x\\y.x', ".Ln\nl.x"]
    asm = (
        '\t.set ".Ln\\nl.num_vgpr", max(3, ".Lh-1.num_vgpr")\n'
        '\t.set ".Lh-1.num_vgpr", 5\n'
    )
    m = rct.AsmModel(write_asm(tmp_path, asm))
    assert m.callees("n\nl") == ["h-1"] and m.total("n\nl", "num_vgpr") == 5
    # Other characters, a '\r' too, stay as they are: the line goes on.
    m = rct.AsmModel(write_asm(tmp_path, '\t.set ".Lc\rr.num_vgpr", 4\n'))
    assert m.total("c\rr", "num_vgpr") == 4


def test_directives_are_not_names(tmp_path: Path) -> None:
    # A kernel named k.settings is not a .set line, and a symbol with
    # ".amdgcn_target" in its name is not the target line.
    asm = (
        '\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"\n'
        "\t.set k.settings.num_vgpr, 7\n"
        '\t.set ".Lx.amdgcn_target.num_vgpr", 2\n'
        "\t.amdhsa_kernel k.settings\n"
        "\t\t.amdhsa_next_free_vgpr 8\n"
        "\t.end_amdhsa_kernel\n"
    )
    m = rct.AsmModel(write_asm(tmp_path, asm))
    assert list(m.kernels) == ["k.settings"]
    assert m.kd_int("k.settings", "next_free_vgpr") == 8
    assert m.target == "amdgcn-amd-amdhsa--gfx950"
    assert m.total("x.amdgcn_target", "num_vgpr") == 2


def test_kernel_names_are_taken_as_they_are(tmp_path: Path) -> None:
    # LLVM writes a kernel's name after .amdhsa_kernel unquoted: it can start
    # or end with a character str.split() takes for whitespace.
    names = ["k\u00a0", "k\x85", "k\r", "\u00a0k"]
    asm = "".join(
        f'\t.set ".L{n}.num_vgpr", {i}\n\t.amdhsa_kernel {n}\n'
        f"\t\t.amdhsa_next_free_vgpr {i + 4}\n\t.end_amdhsa_kernel\n"
        for i, n in enumerate(names)
    )
    m = rct.AsmModel(write_asm(tmp_path, asm))
    assert list(m.kernels) == names
    assert [m.kd_int(n, "next_free_vgpr") for n in names] == [4, 5, 6, 7]


def test_names_that_are_not_utf8_keep_their_bytes(tmp_path: Path) -> None:
    # Two names that differ only in a byte that is not UTF-8 stay two, and
    # come out with their bytes.
    asm = write_asm(
        tmp_path,
        '\t.set ".La\udcffz.num_vgpr", 1\n\t.set ".La\udcfez.num_vgpr", 2\n',
    )
    m = rct.AsmModel(asm)
    assert m.total("a\udcffz", "num_vgpr") == 1
    assert m.total("a\udcfez", "num_vgpr") == 2
    p = subprocess.run(
        [sys.executable, str(TOOLS / "resource_call_tree.py"), "csv", asm],
        capture_output=True,
        check=False,
    )
    assert p.returncode == 0, p.stderr
    assert b"a\xffz," in p.stdout and b"a\xfez," in p.stdout


###############################################################################
# AsmModel on real compiler output


def test_target_and_agpr_layout_come_from_the_assembly() -> None:
    m908, m950 = rct.AsmModel(str(GFX908)), rct.AsmModel(str(GFX950))
    assert "gfx908" in m908.target and m908.separate_agprs
    assert "gfx950" in m950.target and not m950.separate_agprs


def test_gfx908_allocates_the_larger_of_vgprs_and_agprs() -> None:
    m = rct.AsmModel(str(GFX908))
    row = rct._kernel_row(m, "k_mfma")
    assert (row["vgpr"], row["agpr"]) == (17, 16)
    assert row["alloc"] == 17 == m.kd_int("k_mfma", "next_free_vgpr")
    assert m.total_vgprs(17, 16) == 17
    assert m.total_vgprs(3, 16) == 16


def test_gfx90a_and_later_allocate_aligned_vgprs_plus_agprs() -> None:
    m = rct.AsmModel(str(GFX950))
    assert m.total_vgprs(17, 16) == 20 + 16
    assert m.total_vgprs(17, 0) == 17


def test_kernel_totals_peak_path_and_callees() -> None:
    m = rct.AsmModel(str(GFX950))
    assert m.callees("k_heavy") == ["_Z5heavyPKfi", "_Z5lightf"]
    assert m.own("k_heavy", "num_vgpr") == 30
    assert m.total("_Z5heavyPKfi", "num_vgpr") == 27
    assert m.peak_path("k_heavy") == ["k_heavy"]
    # fact() sets k_recursive's VGPRs and its scratch adds to the kernel's.
    assert m.peak_path("k_recursive") == ["k_recursive", "_Z4facti"]
    assert m.own("k_recursive", "private_seg_size") == 0
    assert m.total("k_recursive", "private_seg_size") == 32
    assert m.reachable(["k_heavy"]) == {"k_heavy", "_Z5heavyPKfi", "_Z5lightf"}


@pytest.mark.parametrize(
    "kernel, dyn, flags",
    [
        ("k_heavy", 0, []),
        ("k_recursive", 1, ["REC"]),
        ("_Z6viaptrPFffEf", None, ["REC", "INDIRECT", "ALLOCA"]),
        ("k_alloca", 1, []),
        ("_Z11with_allocaiPKf", None, ["ALLOCA"]),
    ],
)
def test_dynamic_stack_causes(kernel: str, dyn: int | None, flags: list[str]) -> None:
    m = rct.AsmModel(str(GFX950))
    if dyn is not None:
        assert rct._kernel_dyn(m, kernel) == dyn
    assert rct.flags(m, kernel) == flags


@needs_cxxfilt
def test_select_kernels_by_mangled_or_demangled_name() -> None:
    m = rct.AsmModel(str(GFX950))
    assert m.select_kernels("^k_(heavy|light)$") == ["k_heavy", "k_light"]
    # demangled: "void k_templ<int>(int*, int const*)"
    assert m.select_kernels(r"k_templ<int>") == ["_Z7k_templIiEvPT_PKS0_"]
    assert len(m.select_kernels(None)) == 9


@needs_cxxfilt
def test_callees_come_from_every_resource_symbol() -> None:
    # mixed() calls big() and stacky() directly and fp() indirectly: its
    # register counts are max(<own>, amdgpu.max_num_*), so only its
    # private_seg_size still names big() and stacky().
    m = rct.AsmModel(str(CALLS))
    assert m.callees(MIXED) == [BIG, STACKY]
    assert m.reachable(["k_mixed"]) == {"k_mixed", MIXED, BIG, STACKY}
    assert m.total(MIXED, "private_seg_size") == 32 + 816
    assert m.total(STACKY, "private_seg_size") == 816
    tree = run_tool("resource_call_tree.py", "tree", CALLS, "--kernel", "k_mixed")
    assert tree.returncode == 0, tree.stderr
    assert "816/816  B  stacky(int)" in tree.stdout


@needs_cxxfilt
def test_module_maximum_is_a_pseudo_callee() -> None:
    # viaptr() makes an indirect call: LLVM takes the module's largest
    # non-kernel VGPR count, fact()'s 45, not anything viaptr() does.
    m = rct.AsmModel(str(GFX950))
    viaptr = "_Z6viaptrPFffEf"
    assert m.own(viaptr, "num_vgpr") == 41 and m.total(viaptr, "num_vgpr") == 45
    assert m.peak_path("k_indirect") == ["k_indirect", viaptr, rct.INDIRECT_NODE]
    assert m.children(viaptr) == [rct.INDIRECT_NODE]
    assert m.module_max_source("num_vgpr") == "_Z4facti"
    assert m.module_max_source("numbered_sgpr") == viaptr
    assert m.module_max_source("num_agpr") is None  # no AGPRs anywhere
    assert [m.total(rct.INDIRECT_NODE, k) for k in rct.JSON_KEYS] == [45, 0, 66, 0]
    assert m.indirect_label() == (
        "(indirect/unknown call: module maximum = VGPRs of fact(int), "
        "SGPRs of viaptr(float (*)(float), float))"
    )

    tree = run_tool("resource_call_tree.py", "tree", GFX950, "--kernel", "k_indirect")
    assert tree.returncode == 0, tree.stderr
    assert (
        "VGPR peak set by: (indirect/unknown call: module maximum = VGPRs of fact(int)"
        in (tree.stdout)
    )
    assert "  45/45  vgpr        66/66  nsgpr     -/-    B  (indirect" in tree.stdout
    rows = run_tool("resource_call_tree.py", "csv", GFX950)
    assert rows.returncode == 0, rows.stderr
    k_indirect = next(
        r for r in rows.stdout.splitlines() if r.startswith("k_indirect,")
    )
    assert k_indirect.endswith(f',"{m.indirect_label()}"')


def test_module_maximum_comes_from_non_kernel_functions_only(tmp_path: Path) -> None:
    # The kernel's own 40 equals the module maximum, but LLVM only counts
    # non-kernel functions.
    asm = (
        "\t.amdhsa_kernel k\n\t.end_amdhsa_kernel\n"
        + set_lines(k__num_vgpr="max(40, .Lf.num_vgpr)")
        + set_lines(f__num_vgpr="max(1, amdgpu.max_num_vgpr)", g__num_vgpr="40")
        + "\t.set amdgpu.max_num_vgpr, 40\n"
    )
    m = rct.AsmModel(write_asm(tmp_path, asm))
    assert m.module_max_source("num_vgpr") == "g"
    assert m.peak_path("k") == ["k"]
    assert m.peak_path("f") == ["f", rct.INDIRECT_NODE]


@needs_cxxfilt
def test_calls_to_undefined_functions_count_as_indirect() -> None:
    # k_ext calls ext_fn(), declared only: LLVM keeps no symbol for it and
    # treats the call as indirect, so there is never an "external" callee.
    m = rct.AsmModel(str(CALLS))
    assert m.callees("k_ext") == []
    assert m.children("k_ext") == [rct.INDIRECT_NODE]
    assert rct.flags(m, "k_ext") == ["REC", "INDIRECT", "ALLOCA"]
    assert [label for _, label in rct.FLAGS] == ["REC", "INDIRECT", "ALLOCA"]
    assert m.module_max_source("num_vgpr") == PONG
    assert m.peak_path("k_ext") == ["k_ext", rct.INDIRECT_NODE]
    assert "INDIRECT = indirect call or call to a function not\ndefined" in (
        rct.TREE_LEGEND
    )
    assert "EXTERNAL" not in rct.TREE_LEGEND

    p = run_tool("resource_call_tree.py", "dynstack", CALLS, "--ir", CALLS_IR)
    assert p.returncode == 0, p.stderr
    assert (
        "   k_ext: own has_recursion, has_indirect_call, has_dyn_sized_stack\n"
        "      -> calls ext_fn(float), a declaration:\n"
        "           - no body in this module: the backend counts a call to it as "
        "an indirect call, which makes the stack dynamic\n"
        "           - no norecurse attribute: the call also sets has_recursion\n"
    ) in p.stdout
    assert "     1  ext_fn(float): declaration (no body in this module)\n" in p.stdout


def test_calls_to_declarations_whatever_their_attributes() -> None:
    # The backend counts any call to a declaration as indirect, and as
    # recursion unless the declaration has norecurse. ext_leaf() is declared
    # leaf, i.e. nocallback, which lets LLVM infer the caller's norecurse
    # but does not keep the backend from setting has_recursion.
    ir = rct.IRModel(str(CALLS_IR))
    assert ir.fns["_Z8ext_leaff"]["nocallback"] and ir.ok("_Z8ext_leaff")
    m = rct.AsmModel(str(CALLS), ir)
    assert rct.flags(m, "k_leaf") == ["REC", "INDIRECT", "ALLOCA"]
    (e,), _, _ = rct.analyze_dynstack(m, ir, ["k_leaf"])
    assert [(c["callee"], c["decl"]) for c in e["sources"][0]["calls"]] == [
        ("_Z8ext_leaff", True)
    ]
    assert e["sources"][0]["calls"][0]["reasons"][1] == (
        "no norecurse attribute: the call also sets has_recursion"
    )

    # A norecurse declaration: no has_recursion, but still a dynamic stack.
    p = run_tool(
        "resource_call_tree.py",
        "dynstack",
        FIXTURES / "decl-norecurse-gfx950.s",
        *("--ir", FIXTURES / "decl-norecurse.ll"),
    )
    assert p.returncode == 0, p.stderr
    assert (
        "== k_nr  dynamic_stack=True  "
        "has_recursion=0 has_indirect_call=1 has_dyn_sized_stack=1\n"
        "   k_nr: own has_indirect_call, has_dyn_sized_stack\n"
        "      -> calls ext_nr, a declaration:\n"
        "           - no body in this module: the backend counts a call to it as "
        "an indirect call, which makes the stack dynamic\n\n"
    ) in p.stdout


def test_alloca_is_also_set_for_indirect_and_declared_calls() -> None:
    # ALLOCA is has_dyn_sized_stack, which LLVM also sets for an indirect
    # call and a call to a declaration: neither via() nor k_decl has an
    # alloca. stacky()'s stack array has a fixed size: no flag.
    m = rct.AsmModel(str(STRUCTS))
    assert rct.flags(m, VIA) == ["REC", "INDIRECT", "ALLOCA"]
    assert rct.flags(m, "k_decl") == ["REC", "INDIRECT", "ALLOCA"]
    assert rct.flags(rct.AsmModel(str(CALLS)), STACKY) == []
    assert (
        "ALLOCA = has_dyn_sized_stack: a dynamically sized stack object, or (LLVM\n"
        "sets it for these too) an indirect call or a call to a function only "
        "declared in the module.\n"
    ) in rct.TREE_LEGEND


@needs_cxxfilt
def test_recursion_cycle_values_folded_by_llvm() -> None:
    # ping() <-> pong(): LLVM leaves pong() out of ping()'s symbols and
    # folds pong()'s 88 VGPRs in as a number: max(44, 88).
    m = rct.AsmModel(str(CALLS))
    assert m.own(PING, "num_vgpr") == 44
    assert m.total(PING, "num_vgpr") == 88
    assert m.folded(PING, "num_vgpr") == 88 and m.folded(PONG, "num_vgpr") is None
    assert m.callees(PING) == [] and m.callees(PONG) == [PING]
    assert m.children(PING) == [rct.cycle_node(PING)]
    assert [m.own(rct.cycle_node(PING), k) for k in rct.JSON_KEYS] == [88, 0, 34, 0]
    assert m.peak_path("k_mutual") == ["k_mutual", PING, rct.cycle_node(PING)]
    assert rct.display(m, rct.cycle_node(PING), {}) == (
        "(cycle: callee value folded by LLVM into ping(float const*, int))"
    )
    # The folded number is another max() argument, not added: 44/88.
    assert "into f's max() as numbers, so f's total is the\nlarger of the two" in (
        rct.TREE_LEGEND
    )

    # The IR has the call itself. Not sq(), whose address is only taken.
    mi = rct.AsmModel(str(CALLS), rct.IRModel(str(CALLS_IR)))
    assert mi.callees(PING) == [PONG]
    assert mi.children(PING) == [PONG, rct.cycle_node(PING)]
    assert mi.reachable(["k_mutual"]) == {"k_mutual", PING, PONG}
    # LLVM counted pong() as the folded number, which is what sets ping()'s
    # total; pong()'s own total includes ping()'s through the cycle.
    assert mi.peak_path("k_mutual") == ["k_mutual", PING, rct.cycle_node(PING)]
    assert mi.callees("k_mixed") == [MIXED]
    assert mi.callees(MIXED) == [BIG, STACKY]


def test_recovered_cycle_call_does_not_take_the_peak(tmp_path: Path) -> None:
    # f() makes an indirect call and is in a cycle with c(). LLVM gives f()
    # the module maximum (u()'s 120) and drops c() from f()'s symbols; c()'s
    # symbols refer back to f(), so c()'s total is f()'s too.
    asm = (
        set_lines(
            k__num_vgpr="max(1, .Lf.num_vgpr)",
            f__num_vgpr="max(10, amdgpu.max_num_vgpr)",
            f__private_seg_size="16",
            c__num_vgpr="max(20, .Lf.num_vgpr)",
            c__private_seg_size="16+max(.Lf.private_seg_size)",
            u__num_vgpr="120",
        )
        + "\t.set amdgpu.max_num_vgpr, 120\n"
    )
    (tmp_path / "t.ll").write_text(
        "define internal void @f(ptr %fp) {\n"
        "  call void @c(ptr %fp)\n  call void %fp()\n  ret void\n}\n"
        "define internal void @c(ptr %fp) {\n"
        "  call void @f(ptr %fp)\n  ret void\n}\n"
    )
    m = rct.AsmModel(write_asm(tmp_path, asm), rct.IRModel(str(tmp_path / "t.ll")))
    assert m.callees("f") == ["c"] and m.total("c", "num_vgpr") == 120
    assert m.children("f") == ["c", rct.INDIRECT_NODE]
    assert m.peak_path("k") == ["k", "f", rct.INDIRECT_NODE]
    assert m.module_max_source("num_vgpr") == "u"


def test_own_values_and_unknown_callee_stack(tmp_path: Path) -> None:
    asm = set_lines(
        f__num_vgpr="max(10, .Lg.num_vgpr)",
        f__private_seg_size="16+max(16384, .Lg.private_seg_size)",
        f__has_recursion="or(1, .Lg.has_recursion)",
        g__num_vgpr="12",
        g__private_seg_size="8",
    )
    m = rct.AsmModel(write_asm(tmp_path, asm))
    assert [m.own("f", k) for k in ("num_vgpr", "private_seg_size")] == [10, 16]
    assert m.own("f", "has_recursion") == 1
    assert m.total("f", "private_seg_size") == 16 + 16384
    # The number in private_seg_size's max() is the stack LLVM assumes for
    # unknown callees, not a folded cycle value.
    assert m.children("f") == ["g"]


SYNTHETIC = """\
\t.amdgcn_target "{target}"
\t.set .Lk.num_vgpr, max(10, .Lf.num_vgpr)
\t.set .Lk.num_agpr, max(0, .Lf.num_agpr)
\t.set .Lk.private_seg_size, 0+max(.Lf.private_seg_size)
\t.set .Lf.num_vgpr, max(6, .Lg.num_vgpr)
\t.set .Lf.num_agpr, 8
\t.set .Lf.private_seg_size, 16+max(.Lg.private_seg_size)
\t.set .Lg.num_vgpr, max(5, .Lf.num_vgpr)
\t.set .Lg.private_seg_size, 4
"""


@pytest.mark.parametrize(
    "target, alloc",
    [
        ("amdgcn-amd-amdhsa--gfx908", 10),  # max(10, 8)
        ("amdgpu9.42-amd-amdhsa-unknown-gfx942", 12 + 8),  # alignto(10, 4) + 8
    ],
)
def test_allocated_vgprs_without_a_kernel_descriptor(
    tmp_path: Path, target: str, alloc: int
) -> None:
    m = rct.AsmModel(write_asm(tmp_path, SYNTHETIC.format(target=target)))
    assert m.kernel_total_vgpr("k") == alloc


def test_kernel_descriptor_wins_over_the_computed_allocation(tmp_path: Path) -> None:
    kd = (
        "\t.amdhsa_kernel k\n"
        "\t\t.amdhsa_next_free_vgpr {}\n"
        "\t\t.amdhsa_accum_offset 12\n"
        "\t.end_amdhsa_kernel\n"
    )
    asm = SYNTHETIC.format(target="gfx942")
    m = rct.AsmModel(write_asm(tmp_path, asm + kd.format("max(24, .Lk.num_vgpr)")))
    assert m.kernel_total_vgpr("k") == 24
    # An expression the parser can't read falls back to the computed value.
    m = rct.AsmModel(write_asm(tmp_path, asm + kd.format("24 @ 3"), "bad.s"))
    assert m.kernel_total_vgpr("k") == 12 + 8


def test_symbol_cycles_terminate(tmp_path: Path) -> None:
    m = rct.AsmModel(write_asm(tmp_path, SYNTHETIC.format(target="gfx950")))
    # f <-> g is a cycle (LLVM never writes one); evaluation must terminate.
    assert m.total("f", "num_vgpr") == 6
    assert m.total("k", "private_seg_size") == 20
    # Without kernel descriptors, kernels are the functions nobody calls.
    assert m.select_kernels(None) == ["k"]


def test_assembly_without_resource_symbols_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no per-function resource symbols.*LLVM 20"):
        rct.AsmModel(write_asm(tmp_path, "\t.text\n"))


def test_pair_kernels_matches_across_intern_hashes() -> None:
    pairs, only_a, only_b = rct.pair_kernels(
        ["k.intern.aa", "dup.intern.1", "dup.intern.2", "gone"],
        ["k.intern.bb", "dup.intern.1", "dup.intern.3", "new"],
    )
    assert pairs == [("k.intern.aa", "k.intern.bb"), ("dup.intern.1", "dup.intern.1")]
    assert only_a == ["dup.intern.2", "gone"]
    assert only_b == ["dup.intern.3", "new"]


def test_quoted_function_names() -> None:
    # quoted.ll's function names have characters the assembler quotes, e.g.
    # .set ".Lh-1.num_vgpr", 3 for h-1; q"x\y's symbols are escaped too, and
    # café's are UTF-8.
    m = rct.AsmModel(str(QUOTED))
    assert set(m.funcs) == {"h-1", 'q"x\\y', CAFE, "a b,c", "k-1", "k-2"}
    assert list(m.kernels) == ["k-1", "k-2"]
    assert m.callees("k-1") == ["a b,c"]
    assert m.callees("a b,c") == ["h-1", 'q"x\\y']
    assert m.total("k-1", "private_seg_size") == 16
    # k-2 calls a declaration: its kernel descriptor is an expression of its
    # symbols.
    assert m.kd_int("k-2", "next_free_vgpr") == m.total("k-2", "num_vgpr") == 32
    # IRModel has the same names for the IR's spelling (q\22x\\y, caf\C3\A9)...
    ir = rct.IRModel(str(QUOTED_IR))
    assert set(ir.fns) == set(m.funcs) | {"ext"}
    assert set(ir.fns["k-2"]["calls"]) == {"h-1", 'q"x\\y', CAFE, "ext"}
    assert ir.ok('q"x\\y') and ir.ok(CAFE)
    # ...so dynstack blames k-2's dynamic stack on its call to ext alone.
    p = run_tool("resource_call_tree.py", "dynstack", QUOTED, "--ir", QUOTED_IR)
    assert p.returncode == 0, p.stderr
    assert (
        "   k-2: own has_recursion, has_indirect_call, has_dyn_sized_stack\n"
        "      -> calls ext, a declaration:\n"
    ) in p.stdout
    assert "not in IR" not in p.stdout


def test_ir_names_are_decoded_as_llvm_reads_them() -> None:
    # LLVM writes '\' as \\, and '"' and each byte that is not printable
    # ASCII as \XX; it reads either form for any byte.
    assert rct.ir_unquote("h-1") == "h-1"
    assert rct.ir_unquote('"a b,c"') == "a b,c"
    assert rct.ir_unquote('"q\\22x\\\\y"') == 'q"x\\y'
    assert rct.ir_unquote('"q\\22x\\5Cy"') == 'q"x\\y'
    assert rct.ir_unquote('"caf\\C3\\A9"') == CAFE
    assert rct.ir_unquote('"a\\\\b\\0Ac"') == "a\\b\nc"
    # A byte that is not UTF-8 is kept, as the assembly's is.
    assert rct.ir_unquote('"a\\FFz"') == "a\udcffz"
    # Nor is a leading \01 part of the symbol's name (see test_asm_label_names).
    assert rct.ir_unquote('"\\01pfx"') == "pfx"


def test_the_locale_does_not_change_names(tmp_path: Path) -> None:
    # In an ISO 8859 locale too, café comes out as the same (UTF-8) bytes,
    # on stdout, in a file, and as a file name; the json has it, and the IR
    # has each name the assembly has.
    env = non_utf8_env()

    def run(*cmd: str) -> bytes:
        p = subprocess.run(
            [sys.executable, str(TOOLS / "resource_call_tree.py"), *cmd],
            env=env,
            capture_output=True,
            check=False,
        )
        assert p.returncode == 0, p.stderr
        return p.stdout

    assert "caf\u00e9".encode() in run("tree", str(QUOTED))
    run("csv", str(QUOTED), "-o", str(tmp_path / "t.csv"))
    assert "caf\u00e9".encode() in (tmp_path / "t.csv").read_bytes()
    assert CAFE in json.loads(run("json", str(QUOTED), "-o", "-"))["funcs"]
    assert b"not in IR" not in run("dynstack", str(QUOTED), "--ir", str(QUOTED_IR))
    for side in ("a", "b"):
        (tmp_path / side).mkdir()
        # UTF-8, whatever locale the tests run in.
        name = os.path.join(os.fsencode(tmp_path / side), "caf\u00e9.s".encode())
        shutil.copy(os.fsencode(GFX950), name)
    out = run("diff", str(tmp_path / "a"), str(tmp_path / "b"))
    assert "caf\u00e9".encode() in out and "caf\u00c3".encode() not in out


###############################################################################
# IRModel


def test_ir_lines_end_at_a_newline_only(tmp_path: Path) -> None:
    # A quoted name in a hand-written .ll can have a raw U+0085 or '\r',
    # which str.splitlines() takes for line breaks; "\r\n" ends a line too.
    ll = tmp_path / "t.ll"
    ll.write_bytes(
        'define void @"nl\x85x"() {\r\n  ret void\r\n}\r\n'
        'define void @"cr\rx"() {\r\n  ret void\r\n}\r\n'
        "define void @k() {\r\n"
        '  call void @"nl\x85x"()\r\n  call void @"cr\rx"()\r\n'
        "  ret void\r\n}\r\n".encode()
    )
    ir = rct.IRModel(str(ll))
    assert sorted(ir.fns) == ["cr\rx", "k", "nl\x85x"]
    assert set(ir.fns["k"]["calls"]) == {"cr\rx", "nl\x85x"}


def details(ir: rct.IRModel, fn: str) -> list[str]:
    return [r.detail for r in ir.reasons(fn)]


def kinds(ir: rct.IRModel, fn: str) -> list[str]:
    return [r.kind for r in ir.reasons(fn)]


def test_norecurse_reasons() -> None:
    ir = rct.IRModel(str(FIXTURES / "norecurse.ll"))
    assert ir.ok("leaf") and ir.ok("nocb")
    assert not ir.ok("ext") and not ir.ok("missing")
    assert ir.internal("_Z4facti") and not ir.internal("viaptr")
    assert "directly self-recursive" in details(ir, "_Z4facti")
    # linkonce_odr: the linker may pick another definition, so LLVM infers
    # nothing from this body.
    assert details(ir, "weak_asm")[:2] == [
        "non-exact definition (linkonce_odr): bottom-up norecurse inference is skipped",
        "contains 1 inline-asm call(s): bottom-up inference treats asm as an unknown callee",
    ]
    assert details(ir, "viaptr")[0] == "1 indirect call(s)"
    assert details(ir, "calls_ext")[:2] == [
        "calls intrinsic(s) without norecurse/nocallback: llvm.foo.f32",
        "calls non-norecurse: ext",
    ]
    assert ir.reasons("only_good_callees") == [
        rct.Reason(
            "top-down blocked by callers",
            "top-down blocked by 1 non-norecurse caller(s), e.g. k",
        )
    ]
    assert ir.reasons("leaf") == []
    # Why a declaration is not norecurse: nothing infers it; nocallback is
    # about its callers.
    assert (
        details(ir, "ext")
        == details(ir, "nocb")
        == ["declaration without norecurse (no body in this module)"]
    )
    assert details(ir, "llvm.foo.f32") == ["declaration without norecurse (intrinsic)"]


@pytest.mark.parametrize(
    "line, want",
    [
        # Named return types (-fgpu-rdc keeps them; see structs-gfx950.ll),
        # for a direct and an indirect call.
        (
            "  %4 = tail call %struct.S @_Z5ext_sf(float noundef %3) #6",
            ("direct", EXT_S),
        ),
        ("  %3 = tail call %struct.S %0(float noundef %1) #5", ("indirect", "")),
        ('  %r = call %"class.a::b" @"a name"(i32 1)', ("direct", "a name")),
        # An explicit function type: the return type and the parameters.
        ("  %r = call %struct.S (ptr, ...) @varf(ptr %p, i32 1)", ("direct", "varf")),
        ("  call void (ptr, ...) %fp(ptr %p)", ("indirect", "")),
        # Fast-math flags, calling convention, return attributes, addrspace.
        (
            "  %r = call fast nnan amdgpu_gfx noundef nofpclass(nan inf) float @f(float %x)",
            ("direct", "f"),
        ),
        (
            "  %r = tail call noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x()",
            ("direct", "llvm.amdgcn.workitem.id.x"),
        ),
        ("  %r = call cc 10 dereferenceable(8) ptr addrspace(1) @g()", ("direct", "g")),
        ("  call addrspace(1) void @h-1()", ("direct", "h-1")),
        ("  %call = call i32 @f()", ("direct", "f")),
        # Literal struct, packed struct, vector, array and target types.
        ("  %r = call { float, <2 x i32> } @s()", ("direct", "s")),
        ("  %r = call <{ i8, [2 x i32] }> @p()", ("direct", "p")),
        ("  %r = musttail call <4 x float> %v(<4 x float> %x)", ("indirect", "")),
        ("  %r = notail call [2 x i32] @a()", ("direct", "a")),
        (
            '  %r = call target("amdgcn.named.barrier", 0) (i32) @t(i32 1)',
            ("direct", "t"),
        ),
        # Inline asm, also with more keywords, and callbr (asm goto).
        ('  call void asm sideeffect "s_nop 0", ""()', ("asm", "")),
        ('  %r = call i32 asm sideeffect alignstack "v_mov $0", "=v"()', ("asm", "")),
        ('  callbr void asm "", "r,!i"(i32 %x) to label %a [label %b]', ("asm", "")),
        # invoke, and a constant expression as the callee.
        (
            "  %r = invoke %struct.S @f(i32 1) to label %ok unwind label %bad",
            ("direct", "f"),
        ),
        ("  call void inttoptr (i64 4096 to ptr)()", ("indirect", "")),
        # Not a call instruction.
        ("  %c = load ptr, ptr @call", None),
        ("  %x = add i32 %call, 1", None),
        ('!0 = !{!"call void @f()"}', None),
    ],
)
def test_parse_call(line: str, want: tuple[str, str] | None) -> None:
    assert rct.parse_call(line) == (None if want is None else rct.IRCall(*want))


@needs_cxxfilt
def test_calls_returning_named_types() -> None:
    # -fgpu-rdc keeps mk(), other() and via() external, so they keep their
    # %struct.S return type: every call to them, to the declared ext_s() and
    # through via()'s pointer returns a named type.
    ir = rct.IRModel(str(STRUCTS_IR))
    assert ir.fns[MK]["calls"] == {OTHER: 1}
    assert ir.fns[OTHER]["calls"] == {MK: 1, TWICE: 1}
    assert ir.fns["k_cycle"]["calls"] == {MK: 1, "llvm.amdgcn.workitem.id.x": 1}
    assert ir.fns["k_decl"]["calls"] == {EXT_S: 1, "llvm.amdgcn.workitem.id.x": 1}
    assert (ir.fns[VIA]["indirect"], ir.fns[VIA]["calls"]) == (1, {})
    assert ir.fns[TWICE]["asm"] == 1
    # LLVM left mk() out of other()'s symbols and folded its counts in; the
    # IR has the call.
    m = rct.AsmModel(str(STRUCTS), ir)
    assert m.folded(OTHER, "num_vgpr") == 57
    assert rct.AsmModel(str(STRUCTS)).callees(OTHER) == [TWICE]
    assert m.callees(OTHER) == [TWICE, MK]
    assert m.children(OTHER) == [TWICE, MK, rct.cycle_node(OTHER)]
    # Why each is not norecurse: the calls are there, names demangled.
    assert details(ir, MK) == [
        "calls non-norecurse: other(float const*, int)",
        NOT_INTERNAL,
    ]
    assert details(ir, OTHER) == [
        "calls non-norecurse: mk(float const*, int), twice(float)",
        NOT_INTERNAL,
    ]
    assert details(ir, VIA) == ["1 indirect call(s)", NOT_INTERNAL]
    assert details(ir, TWICE) == [
        "contains 1 inline-asm call(s): bottom-up inference treats asm as an "
        "unknown callee",
        "top-down blocked by 1 non-norecurse caller(s), e.g. other(float const*, int)",
    ]


def test_linkage_is_parsed_on_its_own() -> None:
    ir = rct.IRModel(str(FIXTURES / "linkage.ll"))
    assert {fn: info["linkage"] for fn, info in ir.fns.items()} == {
        "ext_leaf": "external",
        "dso_leaf": "external",
        "lo_odr_leaf": "linkonce_odr",
        "wo_leaf": "weak_odr",
        "w_leaf": "weak",
        "lo_leaf": "linkonce",
        "ae_leaf": "available_externally",
        "int_asm": "internal",
        "priv_asm": "private",
        "calls_lo_odr": "external",
        "ew_decl": "extern_weak",
        "calls_ew": "external",
        "k": "external",
    }
    # Top-down inference needs internal linkage; private is not enough.
    assert ir.internal("int_asm") and not ir.internal("priv_asm")
    assert "not internal" in kinds(ir, "priv_asm")
    assert "not internal" not in kinds(ir, "int_asm")


# The define of S<float>::S(float) as LTO writes it for a HIP constructor:
# its attribute group, then the comdat of its C5 variant.
CTOR = "_ZN1SIfEC2Ef"
ATTR_GROUPS_IR = (
    "$_ZN1SIfEC5Ef = comdat any\n"
    "define internal fastcc void @_ZN1SIfEC2Ef(ptr noundef nonnull align 4 "
    "captures(none) dereferenceable(4) initializes((0, 4)) %0, float noundef %1) "
    "unnamed_addr #0 comdat($_ZN1SIfEC5Ef) align 2 !guid !19 {\n"
    "  ret void\n}\n"
    "declare void @llvm.lifetime.start.p5(ptr addrspace(5) captures(none)) #1\n"
    # Strings, in the parameter attributes and after the attribute group.
    'define void @in_section(ptr "x"=")#0" %p) #2 section "s#0" {\n'
    "  ret void\n}\n"
    "define internal void @f(ptr %p) #2 {\n"
    "  call void @f(ptr %p)\n"
    "  call fastcc void @_ZN1SIfEC2Ef(ptr %p, float 1.0)\n"
    "  ret void\n}\n"
    "define amdgpu_kernel void @k(ptr %p) #0 {\n"
    "  call void @f(ptr %p)\n  ret void\n}\n"
    "attributes #0 = { norecurse nounwind }\n"
    "attributes #1 = { nocallback nounwind }\n"
    "attributes #2 = { nounwind }\n"
)


def test_attribute_groups_follow_the_argument_list(tmp_path: Path) -> None:
    (tmp_path / "t.ll").write_text(ATTR_GROUPS_IR)
    ir = rct.IRModel(str(tmp_path / "t.ll"))
    assert ir.fns[CTOR]["norecurse"]
    assert ir.fns["llvm.lifetime.start.p5"]["nocallback"]
    assert not ir.fns["in_section"]["norecurse"]
    # f() is self-recursive and calls the constructor, which is norecurse:
    # only f() is to blame for k's dynamic stack.
    asm = set_lines(
        k__num_vgpr="max(1, .Lf.num_vgpr)",
        k__has_recursion="or(1, .Lf.has_recursion)",
        f__num_vgpr=f"max(2, .L{CTOR}.num_vgpr)",
        f__has_recursion=f"or(1, .L{CTOR}.has_recursion)",
        **{f"{CTOR}__num_vgpr": "3", f"{CTOR}__has_recursion": "0"},
    )
    m = rct.AsmModel(write_asm(tmp_path, asm), ir)
    _, blame, n_dyn = rct.analyze_dynstack(m, ir, ["k"])
    assert n_dyn == 1
    assert sorted(blame) == [
        ("f", "directly self-recursive"),
        ("f", "top-down blocked by callers"),
    ]


needs_opt = pytest.mark.skipif(not llvm_tool("opt"), reason="needs LLVM's opt")


@needs_opt
def test_norecurse_reasons_match_llvm(tmp_path: Path) -> None:
    # LLVM's own bottom-up and top-down norecurse inference on linkage.ll:
    # every function it leaves without norecurse has a reason that applies.
    opt = llvm_tool("opt")
    assert opt is not None
    out = tmp_path / "inferred.ll"
    subprocess.run(
        [opt, "-S", "-passes=cgscc(function-attrs),rpo-function-attrs"]
        + [str(FIXTURES / "linkage.ll"), "-o", str(out)],
        check=True,
    )
    ir = rct.IRModel(str(out))
    inferred = {fn for fn, info in ir.fns.items() if info["norecurse"]}
    assert inferred == {"ext_leaf", "dso_leaf", "int_asm", "k"}
    for fn, info in ir.fns.items():
        if not info["decl"] and fn not in inferred:
            assert ir.reasons(fn) and "no norecurse attribute" not in kinds(ir, fn)
    for leaf in ("lo_odr_leaf", "wo_leaf", "w_leaf", "lo_leaf", "ae_leaf"):
        assert kinds(ir, leaf) == ["non-exact definition", "not internal"], leaf
    assert kinds(ir, "priv_asm") == ["inline asm", "not internal"]
    assert kinds(ir, "calls_lo_odr")[0] == "calls non-norecurse functions"


def test_reason_examples_are_sorted(tmp_path: Path) -> None:
    callers = "".join(
        f"define hidden void @{c}() #0 {{\n  call void @leafy()\n"
        f'  call void asm sideeffect "s_nop 0", ""()\n  ret void\n}}\n'
        for c in ("cd", "ca", "cc", "cb")
    )
    ll = tmp_path / "callers.ll"
    ll.write_text(
        "define internal void @leafy() #0 {\n  ret void\n}\n"
        + callers
        + "attributes #0 = { nounwind }\n"
    )
    want = "top-down blocked by 4 non-norecurse caller(s), e.g. ca, cb, cc ..."
    assert rct.IRModel(str(ll)).reasons("leafy") == [
        rct.Reason("top-down blocked by callers", want)
    ]
    # The text no longer depends on the hash seed.
    code = (
        "import resource_call_tree as r, sys; "
        "print(r.IRModel(sys.argv[1]).reasons('leafy')[0].detail)"
    )
    for seed in ("1", "2", "3"):
        p = subprocess.run(
            [sys.executable, "-c", code, str(ll)],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(TOOLS)},
            check=True,
        )
        assert p.stdout.strip() == want


@needs_cxxfilt
def test_reason_examples_are_demangled_with_one_demangler_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import resource_usage_to_csv as rtc

    runs: list[list[str]] = []
    demangler = rtc._run_demangler

    def counted(names: list[str]) -> list[str]:
        runs.append(names)
        return demangler(names)

    monkeypatch.setattr(rtc, "_run_demangler", counted)
    monkeypatch.setattr(rtc, "_DEMANGLED", {})
    ll = tmp_path / "t.ll"
    ll.write_text(
        "define internal void @_Z4leafv() #0 {\n"
        '  call void asm sideeffect "s_nop 0", ""()\n  ret void\n}\n'
        "define hidden void @_Z1zv() #0 {\n"
        "  call void @_Z4leafv()\n  call void @_Z2aav()\n  ret void\n}\n"
        "define hidden void @_Z2aav() #0 {\n"
        "  call void @_Z4leafv()\n  ret void\n}\n"
        "attributes #0 = { nounwind }\n"
    )
    ir = rct.IRModel(str(ll))
    # In the order of the mangled names (_Z1zv before _Z2aav), as before.
    assert details(ir, "_Z4leafv")[-1] == (
        "top-down blocked by 2 non-norecurse caller(s), e.g. z(), aa()"
    )
    assert details(ir, "_Z1zv")[0] == "calls non-norecurse: aa(), leaf()"
    for fn in ir.fns:
        ir.reasons(fn)
    # Not one llvm-cxxfilt per function.
    assert len(runs) == 1


###############################################################################
# dynstack


BLAME_ASM = set_lines(
    k1__num_vgpr="max(1, .Lf1.num_vgpr, .Lf2.num_vgpr)",
    k1__has_recursion="or(0, .Lf1.has_recursion, .Lf2.has_recursion)",
    k2__num_vgpr="max(1, .Lf1.num_vgpr)",
    k2__has_recursion="or(0, .Lf1.has_recursion)",
    f1__num_vgpr="max(2, .Lc.num_vgpr)",
    f1__has_recursion="or(1, .Lc.has_recursion)",
    f2__num_vgpr="max(2, .Lc.num_vgpr)",
    f2__has_recursion="or(1, .Lc.has_recursion)",
    c__num_vgpr="3",
    c__has_recursion="0",
)
BLAME_IR = """\
define hidden void @c() #0 {
  ret void
}
define internal void @f1() #0 {
  call void @c()
  ret void
}
define internal void @f2() #0 {
  call void @c()
  ret void
}
define amdgpu_kernel void @k1() #1 {
  call void @f1()
  call void @f2()
  ret void
}
define amdgpu_kernel void @k2() #1 {
  call void @f1()
  ret void
}
attributes #0 = { nounwind }
attributes #1 = { norecurse nounwind }
"""


def test_blame_counts_dynamic_stack_kernels(tmp_path: Path) -> None:
    # c() is reached through f1() and f2() from k1, and through f1() from
    # k2: three call edges, two kernels.
    m = rct.AsmModel(write_asm(tmp_path, BLAME_ASM))
    (tmp_path / "t.ll").write_text(BLAME_IR)
    ir = rct.IRModel(str(tmp_path / "t.ll"))
    entries, blame, n_dyn = rct.analyze_dynstack(m, ir, m.select_kernels(None))
    assert n_dyn == 2 and len(entries) == 2
    assert dict(blame) == {("c", "not internal"): 2}
    assert rct.blame_rows(blame) == [["c", "not internal", 2]]


@needs_cxxfilt
def test_cli_dynstack_with_ir(tmp_path: Path) -> None:
    # As the backend writes it: a kernel calling into a recursive function
    # has has_recursion set itself.
    asm = write_asm(
        tmp_path,
        "\t.set .Lk.num_vgpr, max(1, .L_Z4facti.num_vgpr)\n"
        "\t.set .Lk.has_recursion, or(1, .L_Z4facti.has_recursion)\n"
        "\t.set .L_Z4facti.num_vgpr, max(2, .L_Z4facti.num_vgpr)\n"
        "\t.set .L_Z4facti.has_recursion, or(1, .L_Z4facti.has_recursion)\n",
    )
    p = run_tool(
        "resource_call_tree.py", "dynstack", asm, "--ir", FIXTURES / "norecurse.ll"
    )
    assert p.returncode == 0, p.stderr
    assert "== k  dynamic_stack=True  has_recursion=1" in p.stdout
    assert (
        "   k: own has_recursion\n      -> calls fact(int), which is not norecurse:"
        in (p.stdout)
    )
    assert "- directly self-recursive" in p.stdout
    assert "1 of 1 kernel(s) use a dynamic stack" in p.stdout
    assert "(number of dynamic-stack kernels that call them):\n" in p.stdout
    assert "     1  fact(int): directly self-recursive\n" in p.stdout


@needs_cxxfilt
def test_cli_dynstack_and_json_with_named_return_types(tmp_path: Path) -> None:
    # structs-gfx950.ll: every call to mk(), other(), via() and ext_s()
    # returns %struct.S.
    p = run_tool("resource_call_tree.py", "dynstack", STRUCTS, "--ir", STRUCTS_IR)
    assert p.returncode == 0, p.stderr
    # other() -> mk(), the call that closes the cycle, from the IR.
    assert (
        "   other(float const*, int): own has_recursion\n"
        "      -> calls twice(float), which is not norecurse:\n"
        "           - contains 1 inline-asm call(s): bottom-up inference treats "
        "asm as an unknown callee\n"
        "           - top-down blocked by 1 non-norecurse caller(s), e.g. "
        "other(float const*, int)\n"
        "      -> calls mk(float const*, int), which is not norecurse:\n"
        "           - calls non-norecurse: other(float const*, int)\n"
    ) in p.stdout
    assert (
        "   k_decl: own has_recursion, has_indirect_call, has_dyn_sized_stack\n"
        "      -> calls ext_s(float), a declaration:\n"
    ) in p.stdout
    assert (
        "   via(S (*)(float), float): own has_recursion, has_indirect_call, "
        "has_dyn_sized_stack\n"
        "      1 indirect call(s)\n"
    ) in p.stdout
    assert "     1  ext_s(float): declaration (no body in this module)\n" in p.stdout
    assert "     1  mk(float const*, int): calls non-norecurse functions\n" in p.stdout
    assert "     1  via(S (*)(float), float): indirect calls\n" in p.stdout

    data = json.loads(json_of(tmp_path, STRUCTS, "s", "--ir", STRUCTS_IR).read_text())
    assert data["funcs"][OTHER]["c"] == [TWICE, MK, rct.cycle_node(OTHER)]
    assert data["funcs"][EXT_S]["decl"] is True
    blame = {(c, r): n for c, r, n in data["blame"]}
    assert blame[(EXT_S, rct.DECL_KIND)] == 1
    assert blame[(MK, "calls non-norecurse functions")] == 1
    assert blame[(VIA, "indirect calls")] == 1
    assert_names_have_entries(data)


###############################################################################
# link helpers


def test_parse_define_handles_parentheses_in_attributes() -> None:
    line = (
        "define hidden noundef float @_Z3fooPKfi(ptr noundef readonly "
        "captures(none) dereferenceable(8) %p, i32 %n) local_unnamed_addr #3 {"
    )
    assert rct.parse_define(line) == (
        "hidden noundef",
        "float",
        "_Z3fooPKfi",
        "ptr noundef readonly captures(none) dereferenceable(8) %p, i32 %n",
    )
    assert rct.parse_define("declare void @f()") is None
    # The name as the IR writes it: '-' unquoted, others quoted and escaped.
    assert rct.parse_define("define void @k-1(i32 %n) {") == (
        "",
        "void",
        "k-1",
        "i32 %n",
    )
    assert rct.parse_define('define void @"q\\22x\\\\y"() {') == (
        "",
        "void",
        '"q\\22x\\\\y"',
        "",
    )


def test_kernel_names_and_version_script() -> None:
    ir = (
        "define amdgpu_kernel void @k-1(ptr %p) {\n"
        'define protected amdgpu_kernel void @"a b"() {\n'
        "define void @not_a_kernel() {\n"
        'define amdgpu_kernel void @"caf\\C3\\A9"() {\n'
    )
    assert rct.ir_kernel_names(ir) == ["k-1", "a b", CAFE]
    # Kernels are names, quoted (not patterns); --export-symbol stays as given.
    assert rct.version_script(["G_*"], ["k-1", "a*b"]) == (
        '{\n  global:\n    G_*;\n    "k-1";\n    "a*b";\n  local: *;\n};\n'
    )


def test_param_types() -> None:
    params = rct._split_params("ptr addrspace(1) %p, <4 x float> %v, i32 noundef %n")
    assert [rct._param_type(p) for p in params] == [
        "ptr addrspace(1)",
        "<4 x float>",
        "i32",
    ]
    assert rct._param_type("ptr byval(%struct.S) %s") is None
    assert rct._param_type("%struct.S %s") is None


def test_layer_kernel_names_are_stable_and_valid() -> None:
    assert rct.layer_kernel_name("_Z3fooi") == "__rct_layer__Z3fooi"
    odd = rct.layer_kernel_name("foo<int>")
    assert (
        odd.startswith("__rct_layer_foo_int__")
        and len(odd) == len("__rct_layer_foo_int__") + 8
    )
    assert odd == rct.layer_kernel_name("foo<int>")
    assert odd != rct.layer_kernel_name("foo(int)")
    # Only ASCII letters: the name is written without quotes.
    assert rct.layer_kernel_name("café").startswith("__rct_layer_caf__")


@pytest.mark.parametrize(
    "name, want",
    [
        ("float work<(Policy)0>(float const*, int)", "float work<(Policy)0>"),
        ("ns::A::get(int) const &", "ns::A::get"),
        ("Foo::operator()(int)", "Foo::operator()"),
        ("void f<&g(int)>(h<(E)1>)", "void f<&g(int)>"),
        ("_Z5heavyPKfi", "_Z5heavyPKfi"),  # not demangled
    ],
)
def test_strip_params(name: str, want: str) -> None:
    assert rct.strip_params(name) == want


@needs_cxxfilt
def test_layers_table_names_and_peaks(tmp_path: Path) -> None:
    w0, w1 = "_Z4workIL6Policy0EEfPKfi", "_Z4workIL6Policy1EEfPKfi"
    (tmp_path / "probe.s").write_text(
        set_lines(
            # work<0>'s wrapper: work<0> calls the heavier work<1>.
            __rct_layer_a__num_vgpr=f"max(4, .L{w0}.num_vgpr)",
            **{f"{w0}__num_vgpr": f"max(10, .L{w1}.num_vgpr)"},
            **{f"{w1}__num_vgpr": "20"},
            # work<1>'s wrapper: the call itself sets the peak.
            __rct_layer_b__num_vgpr=f"max(4, .L{w1}.num_vgpr)",
            # g()'s wrapper: more VGPRs than g() itself.
            __rct_layer_c__num_vgpr="max(30, .L_Z1gv.num_vgpr)",
            _Z1gv__num_vgpr="3",
            # h(): inlined.
            __rct_layer_d__num_vgpr="12",
        )
    )
    (tmp_path / "layers.tsv").write_text(
        f"__rct_layer_a\t{w0}\tfloat work<(Policy)0>(float const*, int)\n"
        f"__rct_layer_b\t{w1}\tfloat work<(Policy)1>(float const*, int)\n"
        "__rct_layer_c\t_Z1gv\tg()\n"
        "__rct_layer_d\t_Z1hv\th()\n"
    )
    p = run_tool("resource_call_tree.py", "layers", tmp_path, "--width", "24")
    assert p.returncode == 0, p.stderr
    # Not every layer is inlined into its wrapper (see the rows).
    assert p.stdout.startswith("layer (wrapper kernel calling it) VGPR")
    rows = {line[:24].rstrip(): line[24:] for line in p.stdout.splitlines()[1:]}
    assert rows["float work<(Policy)0>"].endswith(
        "  float work<(Policy)1>(float const*, int)"
    )
    assert rows["float work<(Policy)1>"].endswith("  (itself, not inlined)")
    assert rows["g"].endswith("  (the wrapper; the function is not inlined)")
    assert rows["h"].endswith("  (inlined into the wrapper)")


###############################################################################
# Command line


def test_cli_tree_csv_and_diff() -> None:
    tree = run_tool("resource_call_tree.py", "tree", GFX908, "--kernel", "k_mfma")
    assert tree.returncode == 0, tree.stderr
    assert "VGPR 17  AGPR 16  (allocated 17)  nSGPR 33  scratch" in tree.stdout
    assert "+16a" in tree.stdout
    assert "nsgpr = numbered SGPRs (s0..sN, without VCC, flat_scratch and XNACK" in (
        tree.stdout
    )

    csv_out = run_tool("resource_call_tree.py", "csv", GFX950)
    assert csv_out.returncode == 0, csv_out.stderr
    header, *rows = csv_out.stdout.splitlines()
    assert header.startswith(
        "Function,Demangled,IsKernel,OwnVGPR,TotalVGPR,OwnAGPR,TotalAGPR,"
        "OwnNumberedSGPR,TotalNumberedSGPR,"
    )
    assert any(r.startswith("k_recursive,k_recursive,1,41,45,") for r in rows)

    d = run_tool("resource_call_tree.py", "diff", GFX908, GFX950, "--changed-only")
    assert d.returncode == 0, d.stderr
    assert "nSGPR = numbered SGPRs" in d.stdout
    # k_mfma: 17 VGPR + 16 AGPR on gfx908 vs 19 + 0 on gfx950.
    assert "    +2   17>19     17>19    16>0  " in d.stdout
    assert "k_heavy" not in d.stdout  # unchanged
    assert "==" not in d.stdout  # one pair of files: no header


def test_cli_tree_of_several_files() -> None:
    def tree(*args: str | Path) -> str:
        p = run_tool("resource_call_tree.py", "tree", *args)
        assert p.returncode == 0, p.stderr
        return p.stdout

    a, b = tree(GFX950), tree(GFX908)
    legend = a[: a.index("== ")]
    assert legend.startswith(rct.TREE_LEGEND) and "sample-gfx950" not in a
    # The legend once, then each file's output under its name.
    assert tree(GFX950, GFX908) == (
        legend
        + "== sample-gfx950\n"
        + a[len(legend) :]
        + "== sample-gfx908\n"
        + b[len(legend) :]
    )
    # Only the files with a matching kernel have a part; none: an error.
    assert tree(GFX950, GFX908, "--kernel", "k_mfma") == (
        legend
        + "== sample-gfx950\n"
        + tree(GFX950, "--kernel", "k_mfma")[len(legend) :]
        + "== sample-gfx908\n"
        + tree(GFX908, "--kernel", "k_mfma")[len(legend) :]
    )
    assert tree(CALLS, GFX950, "--kernel", "k_ext") == (
        legend + "== calls-gfx950\n" + tree(CALLS, "--kernel", "k_ext")[len(legend) :]
    )
    p = run_tool("resource_call_tree.py", "tree", GFX950, GFX908, "--kernel", "^x$")
    assert p.returncode == 1 and "no kernel matched" in p.stderr


def test_cli_dynstack_of_several_files() -> None:
    def entries(asm: Path) -> str:
        """dynstack's output for asm alone, up to its summary."""
        p = run_tool("resource_call_tree.py", "dynstack", asm)
        assert p.returncode == 0, p.stderr
        return p.stdout[: p.stdout.index("3 of 9 kernel(s) use a dynamic stack\n")]

    # The --ir hint: --ir takes one assembly file.
    one_file = "(pass --ir <the module's .ll/.bc>, "
    each_file = "(run dynstack on one assembly file with --ir <its module's .ll/.bc>, "
    hint = (
        "e.g. postlto.bc from `link --save-ir`, to see why each callee is not "
        "norecurse and which are only declared)\n"
    )
    p = run_tool("resource_call_tree.py", "dynstack", GFX950, GFX908)
    assert p.returncode == 0, p.stderr
    # Each file's entries under its name, then one summary over every file
    # and the hint once.
    assert p.stdout == (
        "== sample-gfx950\n"
        + entries(GFX950)
        + "== sample-gfx908\n"
        + entries(GFX908)
        + "6 of 18 kernel(s) use a dynamic stack\n"
        + each_file
        + hint
    )
    # A file with no dynamic-stack kernel has no part, but counts.
    p = run_tool(
        "resource_call_tree.py", "dynstack", CALLS, GFX950, "--kernel", "k_ext|k_heavy"
    )
    assert p.returncode == 0, p.stderr
    one = run_tool("resource_call_tree.py", "dynstack", CALLS, "--kernel", "k_ext")
    assert one.stdout.endswith(one_file + hint)
    assert p.stdout == "== calls-gfx950\n" + one.stdout.replace(
        "1 of 1 kernel(s)", "1 of 2 kernel(s)"
    ).replace(one_file, each_file)
    p = run_tool("resource_call_tree.py", "dynstack", CALLS, STRUCTS, "--ir", CALLS_IR)
    assert p.returncode == 2
    assert "--ir is the IR of one module: pass one assembly file with it" in p.stderr


def test_cli_diff_of_two_directories(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for d, asm in ((a, GFX908), (b, GFX950)):
        d.mkdir()
        (d / "sample.s").write_text(asm.read_text())
        (d / "calls.s").write_text(CALLS.read_text())
        (d / "notes.txt").write_text("not assembly\n")
    (a / "gone.s").write_text(CALLS.read_text())
    (b / "new.s").write_text(CALLS.read_text())

    def diff(*args: str | Path) -> str:
        p = run_tool("resource_call_tree.py", "diff", *args)
        assert p.returncode == 0, p.stderr
        return p.stdout

    one = diff(GFX908, GFX950)
    legend = "".join(one.splitlines(keepends=True)[:3])  # and the column heads
    same = diff(CALLS, CALLS)
    # The legend once; each pair, by name, under "== <name>", then the files
    # only one side has.
    assert diff(a, b) == (
        legend
        + "== calls\n"
        + same[len(legend) :]
        + "== sample\n"
        + one[len(legend) :]
        + "== only in A: gone.s\n"
        + "== only in B: new.s\n"
    )
    p = run_tool("resource_call_tree.py", "diff", a, GFX950)
    assert p.returncode == 1
    assert "diff takes two assembly files or two directories of them" in p.stderr


def assert_names_have_entries(data: dict[str, Any]) -> None:
    """Every name a `json`/`merge` output uses is a key of its funcs."""
    funcs = data["funcs"]
    for k in data["kernels"]:
        assert k["m"] in funcs and all(f in funcs for f in k["peak_path"])
    assert all(c in funcs for f in funcs.values() for c in f["c"])
    for e in data["dynstack"]:
        assert e["kernel"] in funcs
        for s in e["sources"]:
            assert s["fn"] in funcs
            assert all(c["callee"] in funcs for c in s["calls"])
    assert all(c in funcs for c, _, _ in data["blame"])


@needs_cxxfilt
def test_cli_json(tmp_path: Path) -> None:
    out = tmp_path / "a.json"
    p = run_tool("resource_call_tree.py", "json", GFX950, "-o", out)
    assert p.returncode == 0, p.stderr
    data = json.loads(out.read_text())
    assert set(data) == {
        "version",
        "has_ir",
        "funcs",
        "kernels",
        "dynstack",
        "n_dyn",
        "blame",
    }
    k = {r["m"]: r for r in data["kernels"]}
    assert k["k_recursive"] == {
        "vgpr": 45,
        "agpr": 0,
        "alloc": 45,
        "sgpr": 38,
        "scratch": 32,
        "dyn": 1,
        "m": "k_recursive",
        "peak_path": ["k_recursive", "_Z4facti"],
    }
    assert k["k_indirect"]["peak_path"][-1] == rct.INDIRECT_NODE
    assert data["funcs"]["_Z6viaptrPFffEf"]["c"] == [rct.INDIRECT_NODE]
    assert data["funcs"][rct.INDIRECT_NODE] == {
        "d": "(indirect/unknown call: module maximum = VGPRs of fact(int), "
        "SGPRs of viaptr(float (*)(float), float))",
        "own": [45, 0, 66, 0],
        "tot": [45, 0, 66, 0],
        "fl": [],
        "tfl": [],
        "c": [],
    }
    assert data["funcs"]["_Z4facti"]["fl"] == ["REC"]
    assert data["n_dyn"] == 3
    assert {e["kernel"] for e in data["dynstack"]} == {
        "k_recursive",
        "k_indirect",
        "k_alloca",
    }

    # With the IR: the recursion cycle's call, the declared callee, blame.
    p = run_tool("resource_call_tree.py", "json", CALLS, "--ir", CALLS_IR, "-o", out)
    assert p.returncode == 0, p.stderr
    data = json.loads(out.read_text())
    assert data["has_ir"] is True
    assert data["funcs"][PING]["c"] == [PONG, rct.cycle_node(PING)]
    k = {r["m"]: r for r in data["kernels"]}
    assert k["k_mutual"]["peak_path"] == ["k_mutual", PING, rct.cycle_node(PING)]
    assert k["k_mixed"]["peak_path"] == ["k_mixed", MIXED, rct.INDIRECT_NODE]
    ext = {e["kernel"]: e for e in data["dynstack"]}["k_ext"]["sources"][0]
    assert [(c["callee"], c["decl"]) for c in ext["calls"]] == [("_Z6ext_fnf", True)]
    assert ["_Z6ext_fnf", "declaration (no body in this module)", 1] in data["blame"]
    # A declared callee has no symbols and no call list names it, but it
    # has an entry, so every name the output uses has a display name.
    assert data["funcs"]["_Z6ext_fnf"] == {
        "d": "ext_fn(float)",
        "own": [0, 0, 0, 0],
        "tot": [0, 0, 0, 0],
        "fl": [],
        "tfl": [],
        "c": [],
        "decl": True,
    }
    assert not any("_Z6ext_fnf" in f["c"] for f in data["funcs"].values())
    assert_names_have_entries(data)


MERGE_A = set_lines(
    kA__num_vgpr="max(6, .Lmid.num_vgpr, .Ls.num_vgpr)",
    mid__num_vgpr="max(50, .Lh.num_vgpr)",
    h__num_vgpr="5",
    s__num_vgpr="7",
)
MERGE_B = MERGE_A.replace("kA", "kB").replace(".Lh.num_vgpr, 5", ".Lh.num_vgpr, 9")


def test_merge_keeps_differing_definitions_per_input(tmp_path: Path) -> None:
    # h() differs between the inputs; mid() is the same but calls h(); s()
    # is the same everywhere.
    jsons = []
    for name, asm in (("a", MERGE_A), ("b", MERGE_B)):
        out = tmp_path / f"{name}.json"
        p = run_tool(
            "resource_call_tree.py", "json", write_asm(tmp_path, asm, f"{name}.s")
        )
        assert p.returncode == 0, p.stderr
        out.write_text(p.stdout)
        jsons.append(out)
    merged = tmp_path / "m.json"
    p = run_tool("resource_call_tree.py", "merge", *jsons, "-o", merged)
    assert p.returncode == 0, p.stderr
    assert "2 function(s) differ between inputs" in p.stderr
    m = json.loads(merged.read_text())
    funcs = m["funcs"]
    assert sorted(funcs) == ["h@a", "h@b", "kA", "kB", "mid@a", "mid@b", "s"]
    assert funcs["kA"]["c"] == ["mid@a", "s"] and funcs["kB"]["c"] == ["mid@b", "s"]
    assert funcs["mid@a"]["c"] == ["h@a"] and funcs["mid@b"]["c"] == ["h@b"]
    assert (funcs["h@a"]["tot"][0], funcs["h@b"]["tot"][0]) == (5, 9)
    assert funcs["h@b"]["d"] == "h  [b]" and funcs["s"]["d"] == "s"
    assert [k["peak_path"] for k in m["kernels"]] == [["kA", "mid@a"], ["kB", "mid@b"]]


def test_merge_of_whole_modules(tmp_path: Path) -> None:
    a, b = tmp_path / "gfx950.json", tmp_path / "gfx908.json"
    for asm, out in ((GFX950, a), (GFX908, b)):
        p = run_tool("resource_call_tree.py", "json", asm, "-o", out)
        assert p.returncode == 0, p.stderr
    merged = tmp_path / "m.json"
    p = run_tool("resource_call_tree.py", "merge", a, b, "-o", merged)
    assert p.returncode == 0, p.stderr
    m = json.loads(merged.read_text())
    # 9 kernels per target, but k_light, k_recursive and k_intern<float>
    # compile the same for both (the same funcs entries, callees included,
    # and kernel rows): one kernel each. k_recursive is the one of them with
    # a dynamic stack, so 3 + 3 - 1.
    shared = ["k_light", "k_recursive", "_ZN12_GLOBAL__N_18k_internIfEEvPT_"]
    names = [k["m"] for k in m["kernels"]]
    assert len(names) == 15 and all(names.count(k) == 1 for k in shared)
    assert m["n_dyn"] == 5 and len(m["dynstack"]) == 5
    assert_names_have_entries(m)
    funcs = m["funcs"]
    mfma = "_Z10mfma_chainffDv16_f"
    assert funcs[f"{mfma}@gfx908"]["own"][1] == 16  # AGPRs only on gfx908
    assert funcs[f"{mfma}@gfx950"]["own"][1] == 0
    assert funcs["k_mfma@gfx908"]["c"] == [f"{mfma}@gfx908"]


SHARED_KERNEL = set_lines(
    kt__num_vgpr="max(4, .Lf.num_vgpr)",
    kt__has_recursion="or(1, .Lf.has_recursion)",
    f__num_vgpr="8",
    f__has_recursion="1",
)
SHARED_KERNEL_IR = """\
define internal void @f() #0 {
  call void @f()
  ret void
}
define amdgpu_kernel void @kt() #0 {
  call void @f()
  ret void
}
attributes #0 = { nounwind }
"""


def test_merge_counts_a_kernel_several_inputs_define_once(tmp_path: Path) -> None:
    # Every TU that instantiates a template kernel defines it. kt (and f(),
    # which makes its stack dynamic) are the same in a and b.
    (tmp_path / "t.ll").write_text(SHARED_KERNEL_IR)
    ir = ("--ir", tmp_path / "t.ll")
    a = json_of(tmp_path, SHARED_KERNEL + set_lines(ka__num_vgpr="3"), "a", *ir)
    b = json_of(tmp_path, SHARED_KERNEL + set_lines(kb__num_vgpr="5"), "b", *ir)

    def merge(*inputs: Path) -> dict[str, Any]:
        out = tmp_path / "m.json"
        p = run_tool("resource_call_tree.py", "merge", *inputs, "-o", out)
        assert p.returncode == 0, p.stderr
        assert "differ" not in p.stderr
        data: dict[str, Any] = json.loads(out.read_text())
        assert_names_have_entries(data)
        return data

    m = merge(a, b)
    assert [k["m"] for k in m["kernels"]] == ["kt", "ka", "kb"]
    assert [e["kernel"] for e in m["dynstack"]] == ["kt"]
    assert m["n_dyn"] == 1
    assert m["blame"] == [
        ["f", "directly self-recursive", 1],
        ["f", "top-down blocked by callers", 1],
    ]
    # A module merged with itself is that module.
    tu1 = json_of(tmp_path, CALLS, "tu1", "--ir", CALLS_IR)
    m = merge(tu1, json_of(tmp_path, CALLS, "tu2", "--ir", CALLS_IR))
    one = json.loads(tu1.read_text())
    assert one["n_dyn"] == 4 and one["blame"]
    for key in ("funcs", "kernels", "dynstack", "n_dyn", "blame"):
        assert m[key] == one[key], key


def test_merge_splits_a_kernel_whose_row_differs(tmp_path: Path) -> None:
    # The same symbols, but the kernel descriptors differ: two kernels.
    kd = "\t.amdhsa_kernel kt\n\t\t.amdhsa_next_free_vgpr {}\n\t.end_amdhsa_kernel\n"
    a = json_of(tmp_path, kd.format(8) + SHARED_KERNEL, "a")
    b = json_of(tmp_path, kd.format(12) + SHARED_KERNEL, "b")
    out = tmp_path / "m.json"
    p = run_tool("resource_call_tree.py", "merge", a, b, "-o", out)
    assert p.returncode == 0, p.stderr
    m = json.loads(out.read_text())
    assert [(k["m"], k["alloc"]) for k in m["kernels"]] == [("kt@a", 8), ("kt@b", 12)]
    assert m["n_dyn"] == 2 and sorted(m["funcs"]) == ["f", "kt@a", "kt@b"]


def test_merge_input_labels() -> None:
    assert rct.input_labels(["x/a.json", "y/b.json"]) == ["a", "b"]
    assert rct.input_labels(["x/a.json", "y/a.json"]) == ["x/a.json", "y/a.json"]
    # The qualifier is what follows a merged name's last '@'.
    assert rct.input_labels(["x/a@1.json", "b.json"]) == ["a_1", "b"]
    assert rct.input_labels(["a.json", "a.json"]) == ["0", "1"]


def json_of(tmp_path: Path, asm: str | Path, name: str, *args: str | Path) -> Path:
    """`json` of asm (a path, or the text of one) as tmp_path/<name>.json."""
    if isinstance(asm, str):
        asm = write_asm(tmp_path, asm, f"{name}.s")
    out = tmp_path / f"{name}.json"
    p = run_tool("resource_call_tree.py", "json", asm, *args, "-o", out)
    assert p.returncode == 0, p.stderr
    return out


def test_merge_with_declarations(tmp_path: Path) -> None:
    # calls.hip declares ext_fn(); b and c define it, differently.
    a = json_of(tmp_path, CALLS, "a", "--ir", CALLS_IR)
    ext = "_Z6ext_fnf"

    def defines_ext(kernel: str, vgprs: int) -> str:
        return set_lines(
            **{f"{kernel}__num_vgpr": f"max(1, .L{ext}.num_vgpr)"},
            **{f"{ext}__num_vgpr": str(vgprs)},
        )

    b = json_of(tmp_path, defines_ext("kb", 5), "b")
    c = json_of(tmp_path, defines_ext("kc", 9), "c")

    def merge(*inputs: Path) -> tuple[dict[str, Any], str]:
        out = tmp_path / "m.json"
        p = run_tool("resource_call_tree.py", "merge", *inputs, "-o", out)
        assert p.returncode == 0, p.stderr
        return json.loads(out.read_text()), p.stderr

    def k_ext_callees(m: dict[str, Any]) -> list[str]:
        e = next(e for e in m["dynstack"] if e["kernel"] == "k_ext")
        return [c["callee"] for s in e["sources"] for c in s["calls"]]

    # A declaration is not a definition that differs: b's is the entry.
    m, err = merge(a, b)
    assert "differ" not in err
    assert m["funcs"][ext]["tot"][0] == 5 and "decl" not in m["funcs"][ext]
    assert m["funcs"]["_Z8ext_leaff"]["decl"] is True  # declared only
    assert k_ext_callees(m) == [ext]
    assert_names_have_entries(m)

    # b and c differ: each keeps its own; a's call names the declaration.
    m, err = merge(a, b, c)
    assert "1 function(s) differ between inputs" in err
    assert m["funcs"][f"{ext}@b"]["tot"][0] == 5
    assert m["funcs"][f"{ext}@c"]["tot"][0] == 9
    assert m["funcs"][ext]["decl"] is True
    assert m["funcs"]["kb"]["c"] == [f"{ext}@b"]
    assert k_ext_callees(m) == [ext]
    assert_names_have_entries(m)


###############################################################################
# link / hotspots (need ROCm's LLVM tools)


def test_link_prelink_takes_one_probe(tmp_path: Path) -> None:
    # Each probe would get its own copy of the library: duplicate symbols.
    p = run_tool(
        "resource_call_tree.py",
        "link",
        *("--bitcode", tmp_path / "lib.bc", "--arch", "gfx950"),
        *("--probe", "a.hip", "--probe", "b.hip", "--out", tmp_path / "out"),
    )
    assert p.returncode == 2
    assert "--mode prelink takes one --probe; use --mode lto for several" in p.stderr


@needs_rocm
def test_link_probe_tree_and_hotspots(tmp_path: Path, sample_bitcode: Path) -> None:
    probe = tmp_path / "probe.hip"
    probe.write_text(
        "#include <hip/hip_runtime.h>\n"
        "extern __device__ int fact(int n);\n"
        'extern "C" __global__ void probe_fact(int* o, int n) { *o = fact(n); }\n'
    )
    out = tmp_path / "link"
    p = run_tool(
        "resource_call_tree.py",
        "link",
        *("--bitcode", sample_bitcode, "--arch", "gfx950"),
        *("--probe", probe, "--save-ir", "--out", out),
    )
    assert p.returncode == 0, p.stderr
    assert (out / "probe.hsaco").exists() and (out / "postlto.bc").exists()

    dyn = run_tool(
        "resource_call_tree.py",
        "dynstack",
        out / "probe.s",
        *("--kernel", "probe_fact", "--ir", out / "postlto.bc"),
    )
    assert dyn.returncode == 0, dyn.stderr
    assert "== probe_fact  dynamic_stack=True" in dyn.stdout
    assert "- directly self-recursive" in dyn.stdout

    hot = run_tool(
        "resource_call_tree.py",
        "hotspots",
        out / "probe.hsaco",
        *("--function", "^_Z5heavyPKfi$", "--strip-prefix", str(FIXTURES)),
    )
    assert hot.returncode == 0, hot.stderr
    assert "== heavy(float const*, int)" in hot.stdout
    assert "sample.hip:" in hot.stdout  # attributed to source lines


@needs_rocm
def test_link_layers(tmp_path: Path, sample_bitcode: Path) -> None:
    out = tmp_path / "layers"
    p = run_tool(
        "resource_call_tree.py",
        "link",
        *("--bitcode", sample_bitcode, "--arch", "gfx950"),
        *("--layers", "^_Z5(heavy|light)", "--out", out),
    )
    assert p.returncode == 0, p.stderr[-2000:]
    # The wrapper module has the library's target, so LTO links the two.
    head = (out / "layers.ll").read_text().splitlines()[:3]
    assert head[1].startswith("target datalayout = ") and head[2].startswith(
        "target triple = "
    )
    table = run_tool("resource_call_tree.py", "layers", out)
    assert table.returncode == 0, table.stderr
    rows = {line.split()[0]: line for line in table.stdout.splitlines()[1:]}
    assert set(rows) == {"heavy", "light"}
    # sample.hip's heavy() is noinline: it stays a call.
    assert "(inlined into the wrapper)" not in rows["heavy"]


@needs_rocm
def test_link_layers_of_quoted_names(tmp_path: Path, rocm_clang: str) -> None:
    # Functions whose names the IR quotes: --layers matches their names, not
    # the IR's spelling, and layers.tsv has the names the assembly has, a
    # tab, a line break, a '\r' and a byte that is not UTF-8 too.
    names = [
        '"caf\\C3\\A9"',
        '"q\\22x\\\\y"',
        '"t\\09a\\0Ab"',
        '"cr\\0Dx"',
        '"bad\\FFz"',
        "plain",
    ]
    bc = compile_ir(
        rocm_clang,
        tmp_path,
        "".join(
            f"define void @{n}(ptr addrspace(1) %p) #0 {{\n"
            f"  store i32 {i}, ptr addrspace(1) %p\n  ret void\n}}\n"
            for i, n in enumerate(names)
        )
        + "attributes #0 = { noinline }\n",
        *("-O1", "-c", "-emit-llvm"),
    )
    out = tmp_path / "layers"
    p = run_tool(
        "resource_call_tree.py",
        "link",
        *("--bitcode", bc, "--arch", "gfx950"),
        *("--layers", f'{CAFE}|"x|t.a|cr|bad|plain', "--out", out),
    )
    assert p.returncode == 0, p.stderr[-2000:]
    with open(
        out / "layers.tsv", encoding="utf-8", errors="surrogateescape", newline=""
    ) as f:
        tsv = [row[1] for row in csv.reader(f, dialect="excel-tab")]
    want = [CAFE, 'q"x\\y', "t\ta\nb", "cr\rx", "bad\udcffz", "plain"]
    assert sorted(tsv) == sorted(want)
    table = run_tool("resource_call_tree.py", "layers", out)
    assert table.returncode == 0, table.stderr
    # noinline: each is its wrapper's callee, found in the assembly by name.
    for name in want:
        assert f"\n{name}  " in table.stdout, table.stdout
    assert table.stdout.count("  (itself, not inlined)\n") == 6, table.stdout


@needs_rocm
def test_asm_label_names(tmp_path: Path, rocm_clang: str) -> None:
    # An IR name can start with \01, which the symbol does not have (clang
    # gives it to an asm label for a target that prefixes symbols, such as
    # Darwin; here, hand-written IR): the IR and the assembly have the same
    # name for it.
    ir = (
        'define void @"\\01pfx"(ptr addrspace(1) %p) #0 {\n'
        "  store i32 1, ptr addrspace(1) %p\n  ret void\n}\n"
        "define amdgpu_kernel void @k(ptr addrspace(1) %p) {\n"
        '  call void @"\\01pfx"(ptr addrspace(1) %p)\n  ret void\n}\n'
        "attributes #0 = { noinline }\n"
    )
    m = rct.AsmModel(str(compile_ir(rocm_clang, tmp_path, ir, "-O1", "-S")))
    assert m.callees("k") == ["pfx"]
    assert set(rct.IRModel(str(tmp_path / "in.ll")).fns["k"]["calls"]) == {"pfx"}


@needs_rocm
def test_hotspots_of_names_that_are_not_plain_text(
    tmp_path: Path, rocm_clang: str
) -> None:
    # llvm-objdump and llvm-symbolizer print a name's bytes as they are: one
    # that is not UTF-8, U+0085 and '\r', which str.splitlines() (or text
    # mode, for '\r') would take for line breaks.
    names = {"bad\\FFz": "bad\udcffz", "nl\\C2\\85x": "nl\x85x", "cr\\0Dx": "cr\rx"}
    obj = compile_ir(
        rocm_clang,
        tmp_path,
        "".join(
            f'define void @"{n}"(ptr addrspace(1) %p) #0 {{\n'
            "  store i32 1, ptr addrspace(1) %p\n  ret void\n}\n"
            for n in names
        )
        + "define amdgpu_kernel void @k(ptr addrspace(1) %p) {\n"
        + "".join(f'  call void @"{n}"(ptr addrspace(1) %p)\n' for n in names)
        + "  ret void\n}\nattributes #0 = { noinline }\n",
        *("-O3", "-c"),
    )
    lld = llvm_tool("ld.lld")
    assert lld is not None
    hsaco = tmp_path / "h.hsaco"
    subprocess.run([lld, "-shared", str(obj), "-o", str(hsaco)], check=True)
    for name in ("k", *names.values()):
        p = run_tool(
            "resource_call_tree.py", "hotspots", hsaco, "--function", f"^{name[:2]}"
        )
        assert p.returncode == 0, p.stderr[-2000:]
        # From llvm-objdump; then from llvm-symbolizer, the function as
        # where the hot instructions are, with no line info.
        assert f"== {name}\n" in p.stdout
        assert re.search(rf"\n +\d+  {re.escape(name)}\n", p.stdout), p.stdout
        assert "(no line info)" in p.stdout and "??" not in p.stdout, p.stdout


@needs_rocm
def test_link_export_kernels(tmp_path: Path, sample_bitcode: Path) -> None:
    probe = tmp_path / "probe.hip"
    probe.write_text(
        "#include <hip/hip_runtime.h>\n"
        "extern __device__ int fact(int n);\n"
        'extern "C" __global__ void probe_fact(int* o, int n) { *o = fact(n); }\n'
        'extern "C" __global__ void probe_caf\u00e9(int* o) { *o = fact(3); }\n',
        encoding="utf-8",
    )
    out = tmp_path / "link"
    p = run_tool(
        "resource_call_tree.py",
        "link",
        *("--bitcode", sample_bitcode, "--arch", "gfx950", "--export", "kernels"),
        *("--probe", probe, "--out", out),
    )
    assert p.returncode == 0, p.stderr[-2000:]
    export = (out / "export.map").read_text(encoding="utf-8")
    assert '    "probe_fact";\n' in export and f'    "probe_{CAFE}";\n' in export
    # ld.lld took the quoted names: both kernels are kept, not internalized
    # and dropped.
    m = rct.AsmModel(str(out / "probe.s"))
    assert {"probe_fact", f"probe_{CAFE}"} <= set(m.kernels)


@needs_rocm
def test_link_rejects_partitioned_lto(tmp_path: Path, sample_bitcode: Path) -> None:
    out = tmp_path / "out"

    def link(*args: str) -> subprocess.CompletedProcess[str]:
        return run_tool(
            "resource_call_tree.py",
            "link",
            *("--bitcode", sample_bitcode, "--arch", "gfx950", "--mode", "lto"),
            *("--layers", "^_Z5(heavy|light)", "--out", out),
            *args,
        )

    # Each partition's assembly has only some of the kernels.
    p = link("--lto-opt", "lto-partitions=2", "--save-ir")
    assert p.returncode == 1
    assert "error: ld.lld wrote 2 LTO assembly files" in p.stderr
    assert "lto-partitions=N" in p.stderr
    assert not (out / "probe.s").exists()
    # Linking again as the error says, into the same --out, works: the
    # failed run's save-temps are not counted.
    p = link("--save-ir")
    assert p.returncode == 0, p.stderr[-2000:]
    assert (out / "probe.s").exists() and (out / "postlto.bc").exists()
    assert not [f for f in os.listdir(out) if f.startswith("probe.hsaco.")]
    # Without --save-ir, the earlier postlto.bc does not stay next to the
    # new probe.s.
    p = link()
    assert p.returncode == 0, p.stderr[-2000:]
    assert (out / "probe.s").exists() and not (out / "postlto.bc").exists()
