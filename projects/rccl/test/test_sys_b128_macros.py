#!/usr/bin/env python3
# *************************************************************************
#  * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#  *
#  * See LICENSE.txt for license information
#  ************************************************************************
"""Guard that system-scope b128 accesses go through rccl_ptr.h's macros.

RCCL_LOAD_B128_SYS / RCCL_STORE_B128_SYS (src/include/nccl_device/rccl_ptr.h)
prefer __builtin_amdgcn_av_{load,store}_b128, which upstream LLVM also has,
over the ROCm-only __builtin_amdgcn_global_{load,store}_b128, and
RCCL_HAVE_SYS_B128 is set when either family exists. A direct call to a global
builtin, or a gate on RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS (which detects only the
global family), compiles the 128-bit path out without a diagnostic on a
compiler that has only the av builtins. Compilers that have both generate the
same code either way, and for a reverted gate even the same IR.

This is a source scan, not a compile. Only the detection and fallback code in
ALLOWED may use those names; text after // is ignored. projects/rccl-tests is
checked when it is checked out beside projects/rccl (CI checks out only
projects/rccl). Nothing in RCCL CI runs ctest, so this runs in
test/host/run_host_tests.sh `guards` (folded into `run`).
"""

import os
import re
import unittest

RCCL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RCCL_TESTS_ROOT = os.path.join(os.path.dirname(RCCL_ROOT), "rccl-tests")

SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hip", ".hpp", ".in", ".inc")
# Build, install and venv trees hold copies of the sources (see .gitignore).
SKIPPED_DIR_PREFIXES = (".", "build", "install", "venv")

# What to use instead of each checked name.
REPLACEMENTS = {
    "__builtin_amdgcn_global_load_b128": "RCCL_LOAD_B128_SYS(ptr) under #if RCCL_HAVE_SYS_B128",
    "__builtin_amdgcn_global_store_b128": "RCCL_STORE_B128_SYS(ptr, vec) under #if RCCL_HAVE_SYS_B128",
    "RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS": "RCCL_HAVE_SYS_B128",
}
NAME_RE = re.compile(r"\b(%s)\b" % "|".join(REPLACEMENTS))

GFX12_GATE = "!RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS && (defined(__gfx1200__) || defined(__gfx1201__))"

# Detection and fallback code, by path relative to projects/. None allows the
# whole file; otherwise only these lines (whitespace-normalised) may use the names.
ALLOWED = {
    # Detects both builtin families and defines the macros.
    "rccl/src/include/nccl_device/rccl_ptr.h": None,
    # Its own copy of the detection: hip_compat.h cannot include rccl_ptr.h.
    "rccl/src/include/nccl_device/hip_compat.h": None,
    # gfx1200/gfx1201 LL line stores, where both macros are 0.
    "rccl/src/device/prims_ll.h": {"#if " + GFX12_GATE},
    "rccl/src/include/nccl_device/impl/flow__ll_funcs.h": {"#elif " + GFX12_GATE},
    # Reports whether the compiler has either builtin family.
    "rccl/test/device/DdaReduceScatterFabricLLTests.cpp": {
        "(__has_builtin(__builtin_amdgcn_global_load_b128) && __has_builtin(__builtin_amdgcn_global_store_b128))"
    },
    # Fallback for installed RCCL headers from before RCCL_STORE_B128_SYS.
    "rccl-tests/src/broadcast.cu": {
        "#define RCCL_HAVE_SYS_B128 RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS",
        "__builtin_amdgcn_global_store_b128((v4u_gptr)(ptr), (vec), RCCL_SYSTEM_SYNCSCOPE)",
    },
}


def findings(text, allowed_lines):
    """Return (lineno, name) for each checked name in `text` outside `allowed_lines`."""
    found = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        code = " ".join(line.split("//", 1)[0].split())
        if code not in allowed_lines:
            found.extend((lineno, name) for name in dict.fromkeys(NAME_RE.findall(code)))
    return found


def source_files(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(SKIPPED_DIR_PREFIXES))
        for name in sorted(filenames):
            if name.endswith(SOURCE_SUFFIXES):
                yield os.path.join(dirpath, name)


class TestSysB128Macros(unittest.TestCase):
    def test_flags_direct_call(self):
        text = 'int x;\n  __builtin_amdgcn_global_store_b128((v4u_gptr)p, v, "");\n'
        self.assertEqual(findings(text, set()), [(2, "__builtin_amdgcn_global_store_b128")])

    def test_flags_gate(self):
        text = "#if RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS && defined(__gfx950__)\n"
        self.assertEqual(findings(text, set()), [(1, "RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS")])

    def test_ignores_macros_and_line_comments(self):
        text = "#if RCCL_HAVE_SYS_B128\n  v = RCCL_LOAD_B128_SYS(p);  // was __builtin_amdgcn_global_load_b128\n"
        self.assertEqual(findings(text, set()), [])

    def test_allows_listed_lines_only(self):
        text = (
            "#if  !RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS && (defined(__gfx1200__) || defined(__gfx1201__))\n"
            "#if !RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS\n"
        )
        allowed = {"#if " + GFX12_GATE}
        self.assertEqual(findings(text, allowed), [(2, "RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS")])

    def _check_tree(self, root, name):
        failures = []
        for path in source_files(root):
            rel = name + "/" + os.path.relpath(path, root).replace(os.sep, "/")
            allowed = ALLOWED.get(rel, set())
            if allowed is None:
                continue
            with open(path, encoding="utf-8", errors="replace") as f:
                for lineno, found in findings(f.read(), allowed):
                    failures.append("%s:%d: %s; use %s" % (rel, lineno, found, REPLACEMENTS[found]))
        if failures:
            self.fail(
                "The ROCm-only global b128 builtins and RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS belong in the "
                "detection and fallback code only (ALLOWED in test/test_sys_b128_macros.py). Elsewhere a "
                "compiler with only the av builtins drops the 128-bit path without a diagnostic.\n"
                + "\n".join(failures)
            )

    def test_rccl_sources(self):
        self._check_tree(RCCL_ROOT, "rccl")

    def test_rccl_tests_sources(self):
        if not os.path.isdir(RCCL_TESTS_ROOT):
            self.skipTest("projects/rccl-tests is not checked out")
        self._check_tree(RCCL_TESTS_ROOT, "rccl-tests")


if __name__ == "__main__":
    unittest.main(verbosity=2)
