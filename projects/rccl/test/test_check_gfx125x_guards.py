#!/usr/bin/env python3
"""Tests for maint/check-gfx125x-guards.py, plus a run of it over the tree.

Nothing in RCCL CI runs ctest, so the copy that gates is
test/host/run_host_tests.sh `guards` (folded into `run`).
"""

import contextlib
import importlib.util
import io
import os
import unittest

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


class TreeTest(unittest.TestCase):
    def test_tree_is_clean(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = guards.main(["check-gfx125x-guards.py"])
        self.assertEqual(rc, 0, out.getvalue())


if __name__ == "__main__":
    unittest.main()
