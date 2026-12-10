#!/usr/bin/env python3
#
# check-gfx125x-guards.py — Keep gfx125x arch guards on IS_GFX125X.
#
# gfx125x code is guarded with IS_GFX125X from src/include/nccl_device/rccl_arch.h,
# so that adding a family member is a one-line change there. This check fails if:
#
#   1. code outside the allowlist names a __gfx125*__ macro directly, or
#   2. a file uses IS_GFX125X without including rccl_arch.h before the first use.
#      An undefined identifier in #if evaluates to 0, so a missing include would
#      silently compile the gfx125x path out instead of failing the build.
#
# Comments are ignored. Run with file arguments (as pre-commit does) to check
# those files, or with none to check every file under projects/rccl.

import os
import re
import sys

RCCL_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HEADER = "src/include/nccl_device/rccl_arch.h"

# Files that must spell the macros out: the definition itself, tests that
# assert on the guard text generate.py writes for cmake/DeviceLinker.cmake, and
# a test stub that must match rocSHMEM's src/sdma/sdma_opcodes.h, which keys
# SDMA_IS_OSS7 on the SDMA generation rather than the gfx125x family.
ALLOWLIST = {
    HEADER,
    "src/device/test_generate_device_table.py",
    "test/kernel-count/tests/test_kernel_counts.py",
    "test/device/sdma/sdma_opcodes.h",
}

C_EXTS = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".in"}
PY_EXTS = {".py"}
SKIP_DIRS = {".git", "external", "build"}

FAMILY_MACRO = re.compile(r"__gfx125[0-9a-z_]*__")
USE = re.compile(r"\bIS_GFX125X\b")
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]*/)?rccl_arch\.h"')


def strip_c_comments(text):
    # Keep newlines so line numbers survive.
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def strip_py_comments(text):
    return "\n".join("" if line.lstrip().startswith("#") else line for line in text.split("\n"))


def check(rel, text):
    ext = os.path.splitext(rel)[1]
    code = strip_py_comments(text) if ext in PY_EXTS else strip_c_comments(text)
    lines = code.split("\n")
    errors = []

    if rel not in ALLOWLIST:
        for n, line in enumerate(lines, 1):
            for macro in FAMILY_MACRO.findall(line):
                errors.append("%s:%d: names %s directly; use IS_GFX125X from %s"
                              % (rel, n, macro, HEADER))

    if ext in C_EXTS and rel != HEADER:
        first_use = next((n for n, l in enumerate(lines, 1) if USE.search(l)), None)
        if first_use:
            inc = next((n for n, l in enumerate(lines, 1) if INCLUDE.match(l)), None)
            if inc is None or inc > first_use:
                errors.append("%s:%d: uses IS_GFX125X without including rccl_arch.h first; "
                              "#if IS_GFX125X would silently be 0" % (rel, first_use))
    return errors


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
