#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Guard: functional/ and cli/ test classes that call a CPU setter save and restore CPU state.

Such a class must call save_cpu_state(self) in setUp and restore_cpu_state() in
tearDown before amdsmi_shut_down(). Only source is read. setUp/tearDown are found
on the class or a base class in the same module; setters reached through helpers,
getattr() or an `amd-smi set` subprocess are not seen.
"""

import ast
import pathlib
import unittest

PYTHON_TESTS_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCANNED_DIRS = ("functional", "cli")
CPU_SETTER_PREFIXES = ("amdsmi_set_cpu_", "amdsmi_cpu_apb_")
NO_SAVE = "setUp does not call save_cpu_state(self)"
NO_RESTORE = "tearDown does not call restore_cpu_state()"
RESTORE_LATE = "tearDown calls restore_cpu_state() after amdsmi_shut_down()"
FIX = (
    "Fix: call self.common.save_cpu_state(self) in setUp after init and "
    "self.common.restore_cpu_state() in tearDown before amdsmi_shut_down()."
)


def _name(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def _calls(func, name):
    """Calls to x.name() or name() in *func*."""
    if func is None:
        return []
    return [n for n in ast.walk(func) if isinstance(n, ast.Call) and _name(n.func) == name]


def _passes_self(call):
    passed = call.args[:1] + [k.value for k in call.keywords if k.arg == "test"]
    return any(_name(arg) == "self" for arg in passed)


def _find_method(cls, name, classes):
    """*name* on *cls*, else on a base class defined in the same module."""
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    for base in cls.bases:
        if _name(base) in classes and classes[_name(base)] is not cls:
            found = _find_method(classes[_name(base)], name, classes)
            if found:
                return found
    return None


def _line(node):
    return (node.lineno, node.col_offset)


def find_violations(source, filename):
    tree = ast.parse(source, filename)
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    violations = []
    for cls in classes.values():
        if not any(_name(n).startswith(CPU_SETTER_PREFIXES) for n in ast.walk(cls)):
            continue
        problems = []
        if not any(
            map(_passes_self, _calls(_find_method(cls, "setUp", classes), "save_cpu_state"))
        ):
            problems.append(NO_SAVE)
        tear_down = _find_method(cls, "tearDown", classes)
        restores = _calls(tear_down, "restore_cpu_state")
        shutdowns = _calls(tear_down, "amdsmi_shut_down")
        if not restores:
            problems.append(NO_RESTORE)
        elif shutdowns and min(map(_line, shutdowns)) < min(map(_line, restores)):
            problems.append(RESTORE_LATE)
        violations.extend(f"{filename}:{cls.name}: {p}" for p in problems)
    return violations


SETTER = "    def test_write(self):\n        amdsmi.amdsmi_set_cpu_socket_power_cap(self.cpu, 1)\n"
SAVE = "    def setUp(self):\n        self.common.save_cpu_state(self)\n"
RESTORE = (
    "    def tearDown(self):\n"
    "        self.common.restore_cpu_state()\n"
    "        amdsmi.amdsmi_shut_down()\n"
)


def _snippet(*parts):
    return "class TestX(unittest.TestCase):\n" + "\n".join(parts)


class TestCpuStateRestoreGuard(unittest.TestCase):
    def test_cpu_write_test_classes_use_the_hooks(self):
        files = [
            p for d in SCANNED_DIRS for p in sorted((PYTHON_TESTS_ROOT / d).rglob("test_*.py"))
        ]
        if not files:
            self.skipTest(f"no functional/ or cli/ tests under {PYTHON_TESTS_ROOT}")
        violations = []
        for path in files:
            rel = path.relative_to(PYTHON_TESTS_ROOT).as_posix()
            violations += find_violations(path.read_text(encoding="utf-8"), rel)
        self.assertEqual(violations, [], "\n".join(violations + [FIX]))

    def test_snippets(self):
        inherited = (
            "class Base(unittest.TestCase):\n" + SAVE + "\n" + RESTORE + "\n\n"
            "class TestX(Base):\n"
            "    def test_apb(self):\n"
            "        f(amdsmi.amdsmi_cpu_apb_disable)\n"
        )
        cases = {
            "missing hooks": (_snippet(SETTER), [NO_SAVE, NO_RESTORE]),
            "bare-name setter": (
                _snippet("    def test_write(self):\n        amdsmi_set_cpu_socket_power_cap(1)\n"),
                [NO_SAVE, NO_RESTORE],
            ),
            "save without self": (
                _snippet(SAVE.replace("(self)", "()"), RESTORE, SETTER),
                [NO_SAVE],
            ),
            "restore after shutdown": (
                _snippet(
                    SAVE,
                    "    def tearDown(self):\n"
                    "        amdsmi_shut_down()\n"
                    "        self.common.restore_cpu_state()\n",
                    SETTER,
                ),
                [RESTORE_LATE],
            ),
            "compliant": (_snippet(SAVE, RESTORE, SETTER), []),
            "keyword test=self": (
                _snippet(SAVE.replace("(self)", "(test=self)"), RESTORE, SETTER),
                [],
            ),
            "inherited hooks": (inherited, []),
            "read only": (
                _snippet(
                    "    def test_read(self):\n        amdsmi.amdsmi_get_cpu_socket_power_cap(1)\n"
                ),
                [],
            ),
        }
        for name, (source, problems) in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    find_violations(source, "s.py"), [f"s.py:TestX: {p}" for p in problems]
                )
