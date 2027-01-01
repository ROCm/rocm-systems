#!/usr/bin/env python3
#
# check-gfx125x-guards.py — Fail if code names a __gfx125*__ macro directly
# instead of using RCCL_IS_GFX125X() from src/include/nccl_device/rccl_arch.h.
#
# Comments are ignored. Run with file arguments (as pre-commit does) to check
# those files, or with none to check every file under projects/rccl.

import os
import re
import sys

RCCL_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HEADER = "src/include/nccl_device/rccl_arch.h"

# Files that must spell the macros out: the definition itself, this check's
# tests, tests that assert on the guard text generate.py writes for
# cmake/DeviceLinker.cmake, and a test stub that must match rocSHMEM's
# src/sdma/sdma_opcodes.h, which keys SDMA_IS_OSS7 on the SDMA generation
# rather than the gfx125x family.
ALLOWLIST = {
    HEADER,
    "test/test_check_gfx125x_guards.py",
    "src/device/test_generate_device_table.py",
    "test/kernel-count/tests/test_kernel_counts.py",
    "test/device/sdma/sdma_opcodes.h",
}

C_EXTS = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".hip", ".in", ".inc"}
PY_EXTS = {".py"}
SKIP_DIRS = {".git", "external", "build"}

FAMILY_MACRO = re.compile(r"__gfx125[0-9a-z_]*__")

# Comments and literals in one pass, so whichever starts first wins: a "/*"
# inside a // comment or a string does not open a block comment.
C_TOKEN = re.compile(r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'""", re.S)


def strip_c_comments(text):
    # Blank comments but keep their newlines, so line numbers survive.
    return C_TOKEN.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)) if m.group(0)[0] == "/" else m.group(0),
                       text)


def strip_py_comments(text):
    return "\n".join("" if line.lstrip().startswith("#") else line for line in text.split("\n"))


def check(rel, text):
    if rel in ALLOWLIST:
        return []
    ext = os.path.splitext(rel)[1]
    code = strip_py_comments(text) if ext in PY_EXTS else strip_c_comments(text)
    return ["%s:%d: names %s directly; use RCCL_IS_GFX125X() from %s" % (rel, n, macro, HEADER)
            for n, line in enumerate(code.split("\n"), 1)
            for macro in FAMILY_MACRO.findall(line)]


def candidates(args):
    if args:
        for path in args:
            rel = os.path.relpath(os.path.abspath(path), RCCL_ROOT)
            if not rel.startswith(".."):
                yield rel.replace(os.sep, "/")
        return
    for dirpath, dirnames, filenames in os.walk(RCCL_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith("build")]
        for name in filenames:
            yield os.path.relpath(os.path.join(dirpath, name), RCCL_ROOT).replace(os.sep, "/")


def main(argv):
    errors = []
    for rel in candidates(argv[1:]):
        if os.path.splitext(rel)[1] not in C_EXTS | PY_EXTS:
            continue
        path = os.path.join(RCCL_ROOT, rel)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            errors += check(rel, f.read())
    for e in errors:
        print(e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
