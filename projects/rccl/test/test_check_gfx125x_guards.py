#!/usr/bin/env python3
"""Tests for maint/check-gfx125x-guards.py, plus a run of it over the tree.

Nothing in RCCL CI runs ctest, so the copy that gates is
test/host/run_host_tests.sh `guards` (folded into `run`).
"""

import contextlib
import importlib.util
import io
import os
import re
import tempfile
import unittest
from unittest import mock

RCCL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "check_gfx125x_guards", os.path.join(RCCL_ROOT, "maint", "check-gfx125x-guards.py"))
guards = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guards)


def flagged_lines(text, rel="src/device/x.h"):
    return [int(e.split(":")[1]) for e in guards.check(rel, text)]


class CheckTest(unittest.TestCase):
    def test_flags_spelled_out_guard(self):
        self.assertEqual(flagged_lines("#if defined(__gfx1250__)\n#endif\n"), [1])
        self.assertEqual(flagged_lines("int a;\n#elif defined(__gfx1251__) || defined(__gfx1250_strict__)\n"),
                         [2, 2])

    def test_family_macro_passes(self):
        self.assertEqual(flagged_lines("#if RCCL_IS_GFX125X()\n#endif\n"), [])

    def test_ignores_comments(self):
        self.assertEqual(flagged_lines("// __gfx1250__\n/* __gfx1251__\n __gfx1250__ */\nint a;\n"), [])

    def test_block_opener_inside_line_comment(self):
        # tdmCopy.h has `tdmCopy*()/*ByTeam()` in a // comment.
        self.assertEqual(flagged_lines("// see foo/*.h\n#if defined(__gfx1250__)\n#endif\n// */\n"), [2])

    def test_block_opener_inside_string(self):
        self.assertEqual(flagged_lines('const char* s = "/*";\n#if defined(__gfx1250__)\n#endif\n// */\n'), [2])

    def test_line_comment_inside_string(self):
        self.assertEqual(flagged_lines('const char* s = "//"; int b = __gfx1250__;\n'), [1])

    def test_line_numbers_survive_block_comment(self):
        self.assertEqual(flagged_lines("/*\n\n*/\n#if defined(__gfx1250__)\n"), [4])

    def test_allowlist(self):
        self.assertEqual(flagged_lines("#if defined(__gfx1250__)\n", rel=guards.HEADER), [])

    def test_python(self):
        self.assertEqual(flagged_lines("# __gfx1250__\nx = '__gfx1250__'\n", rel="src/device/gen.py"), [2])

    def test_inc_and_hip_are_scanned(self):
        # Through main(): the extension filter is there, not in check(). The .txt case shows the filter is live.
        for name, expected in (("x.inc", 1), ("x.hip", 1), ("x.txt", 0)):
            with tempfile.TemporaryDirectory() as top:
                # Not the temp dir itself: the no-argument run also walks RCCL_ROOT/../rccl-tests.
                root = os.path.join(top, "rccl")
                os.mkdir(root)
                with open(os.path.join(root, name), "w") as f:
                    f.write("#if defined(__gfx1251__)\n")
                out = io.StringIO()
                with mock.patch.object(guards, "RCCL_ROOT", root), contextlib.redirect_stdout(out):
                    self.assertEqual(guards.main(["check-gfx125x-guards.py"]), expected, name)
                self.assertEqual(name in out.getvalue(), bool(expected), name)

    def test_rccl_tests_are_scanned(self):
        # rccl-tests beside rccl is scanned, with its own header allowlisted; other siblings are not.
        with tempfile.TemporaryDirectory() as top:
            files = {"rccl-tests/src/x.cu": 1, "rccl-tests/src/rccl_tests_arch.h": 0, "other/y.h": 0}
            for name in files:
                os.makedirs(os.path.dirname(os.path.join(top, name)), exist_ok=True)
                with open(os.path.join(top, name), "w") as f:
                    f.write("#if defined(__gfx1251__)\n")
            os.mkdir(os.path.join(top, "rccl"))
            for args in ([], [os.path.join(top, name) for name in files]):
                out = io.StringIO()
                with mock.patch.object(guards, "RCCL_ROOT", os.path.join(top, "rccl")), \
                        contextlib.redirect_stdout(out):
                    self.assertEqual(guards.main(["check-gfx125x-guards.py"] + args), 1, args)
                self.assertEqual(out.getvalue(),
                                 "../rccl-tests/src/x.cu:1: names __gfx1251__ directly; "
                                 "use RCCL_IS_GFX125X() from ../rccl-tests/src/rccl_tests_arch.h\n")


class HostDeviceListTest(unittest.TestCase):
    """RCCL_IS_GFX125X() and RCCL_GFX125X_ARCH_NAMES in rccl_arch.h must name the same arches.

    rcclIsGfx125x() and the TDM capability queries prefix-match gcnArchName against
    RCCL_GFX125X_ARCH_NAMES, so each device macro must start with one of the names, and
    each name must have its own device macro.
    """

    def setUp(self):
        with open(os.path.join(RCCL_ROOT, guards.HEADER)) as f:
            text = f.read()
        if_line = re.search(r"^#if (.+)\n#define RCCL_IS_GFX125X\(\) 1$", text, re.M)
        names = re.search(r"^#define RCCL_GFX125X_ARCH_NAMES (.+)$", text, re.M)
        self.assertIsNotNone(if_line)
        self.assertIsNotNone(names)
        self.arches = [m.strip("_") for m in re.findall(r"defined\((__\w+__)\)", if_line.group(1))]
        self.names = re.findall(r'"([^"]+)"', names.group(1))

    def test_every_device_arch_matches_a_host_name(self):
        for arch in self.arches:
            self.assertTrue(any(arch.startswith(n) for n in self.names),
                            "%s is in RCCL_IS_GFX125X() but rcclIsGfx125x() would reject it" % arch)

    def test_every_host_name_is_a_device_arch(self):
        for name in self.names:
            self.assertIn(name, self.arches,
                          "%s is in RCCL_GFX125X_ARCH_NAMES but not in RCCL_IS_GFX125X()" % name)


class RcclTestsFallbackTest(unittest.TestCase):
    """rccl-tests' fallback RCCL_IS_GFX125X(), for RCCL installs without rccl_arch.h, must match it."""

    IF_LINE = "defined(__gfx1250__) || defined(__gfx1251__)"
    FAMILY = "#if %s\n#define RCCL_IS_GFX125X() 1\n#endif\n"

    def run_main(self, header_text, fallback_text):
        # None leaves that file out.
        with tempfile.TemporaryDirectory() as top:
            root = os.path.join(top, "rccl")
            os.mkdir(root)
            for rel, text in ((guards.HEADER, header_text), (guards.TESTS_HEADER, fallback_text)):
                if text is None:
                    continue
                path = os.path.normpath(os.path.join(root, rel))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as f:
                    f.write(text)
            out = io.StringIO()
            with mock.patch.object(guards, "RCCL_ROOT", root), contextlib.redirect_stdout(out):
                return guards.main(["check-gfx125x-guards.py"]), out.getvalue()

    def test_match_passes(self):
        self.assertEqual(self.run_main(self.FAMILY % self.IF_LINE, self.FAMILY % self.IF_LINE), (0, ""))

    def test_mismatch_fails(self):
        rc, out = self.run_main(self.FAMILY % self.IF_LINE, self.FAMILY % "defined(__gfx1250__)")
        self.assertEqual(rc, 1)
        self.assertIn("must match", out)

    def test_either_header_absent_skips(self):
        # Standalone rccl (no rccl-tests beside it) and a tree without rccl_arch.h have nothing to compare.
        self.assertEqual(self.run_main(self.FAMILY % self.IF_LINE, None), (0, ""))
        self.assertEqual(self.run_main(None, self.FAMILY % self.IF_LINE), (0, ""))

    def test_unparseable_if_line_fails(self):
        # Either side without the "#if ...\n#define RCCL_IS_GFX125X() 1" pair, including both at once.
        unparseable = "#define RCCL_IS_GFX125X() 1\n"
        for header, fallback in ((self.FAMILY % self.IF_LINE, unparseable),
                                 (unparseable, self.FAMILY % self.IF_LINE),
                                 (unparseable, unparseable)):
            rc, out = self.run_main(header, fallback)
            self.assertEqual(rc, 1, (header, fallback))
            self.assertIn("must match", out)


class TreeTest(unittest.TestCase):
    def test_tree_is_clean(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = guards.main(["check-gfx125x-guards.py"])
        self.assertEqual(rc, 0, out.getvalue())


if __name__ == "__main__":
    unittest.main()
