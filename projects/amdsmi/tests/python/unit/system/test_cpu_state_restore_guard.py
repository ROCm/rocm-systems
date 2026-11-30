#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Guard: hardware test classes that write CPU state save and restore it.

A test class under functional/ or cli/ that references a CPU setter
(amdsmi_set_cpu_*, amdsmi_cpu_apb_*) must call save_cpu_state(self) in setUp and
restore_cpu_state() in tearDown, before amdsmi_shut_down(). Passing the test lets
save_cpu_state() register the cleanup that fails it when a restore does not take.
Only source is read; host state never affects the result.

Limits: setUp/tearDown are looked up on the class and on base classes defined in
the same module only (no super() chains or imported bases). Setters reached only
through a module-level helper, getattr() or an `amd-smi set` subprocess are not
seen. cli/ classes initialize the library only in setUpClass and shut it down
again, so a cli/ class that writes CPU state must initialize the library in setUp
for the hooks to save anything. The guard does not check that save_cpu_state()
runs after a successful init, or that every setter a class uses has an entry in
CPU_STATE_ENTRIES.
"""

import ast
import pathlib
import textwrap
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


def _names_cpu_setter(node):
    if isinstance(node, ast.Attribute):
        return node.attr.startswith(CPU_SETTER_PREFIXES)
    if isinstance(node, ast.Name):
        return node.id.startswith(CPU_SETTER_PREFIXES)
    return False


def _calls(func, name):
    """Calls to *name*, as a method/attribute (x.name()) or a bare name (name())."""
    found = []
    for n in ast.walk(func):
        if not isinstance(n, ast.Call):
            continue
        target = n.func
        if (isinstance(target, ast.Attribute) and target.attr == name) or (
            isinstance(target, ast.Name) and target.id == name
        ):
            found.append(n)
    return found


def _position(node):
    return (node.lineno, node.col_offset)


def _passes_self(call):
    """True for save_cpu_state(self) or save_cpu_state(test=self)."""
    passed = list(call.args[:1]) + [k.value for k in call.keywords if k.arg == "test"]
    return any(isinstance(arg, ast.Name) and arg.id == "self" for arg in passed)


def _find_method(cls, name, classes):
    """The method as the class sees it: its own, else from a base in the same module."""
    seen = set()
    pending = [cls]
    while pending:
        current = pending.pop(0)
        if current.name in seen:
            continue
        seen.add(current.name)
        for node in current.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return node
        pending.extend(
            classes[b.id] for b in current.bases if isinstance(b, ast.Name) and b.id in classes
        )
    return None


def find_violations(source, filename):
    tree = ast.parse(source, filename)
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    violations = []
    for cls in classes.values():
        if not any(_names_cpu_setter(n) for n in ast.walk(cls)):
            continue
        problems = []
        set_up = _find_method(cls, "setUp", classes)
        saves = _calls(set_up, "save_cpu_state") if set_up else []
        if not any(_passes_self(call) for call in saves):
            problems.append(NO_SAVE)
        tear_down = _find_method(cls, "tearDown", classes)
        restores = _calls(tear_down, "restore_cpu_state") if tear_down else []
        if not restores:
            problems.append(NO_RESTORE)
        else:
            shutdowns = _calls(tear_down, "amdsmi_shut_down")
            if shutdowns and min(map(_position, shutdowns)) < min(map(_position, restores)):
                problems.append(RESTORE_LATE)
        violations.extend(f"{filename}:{cls.name}: {p}" for p in problems)
    return violations


MISSING_HOOKS = """
class TestWrites(unittest.TestCase):
    def setUp(self):
        self.common.amdsmi_smart_init()

    def tearDown(self):
        amdsmi.amdsmi_shut_down()

    def test_write(self):
        amdsmi.amdsmi_set_cpu_socket_power_cap(self.cpu, 1)
"""

SAVE_WITHOUT_TEST = """
class TestNoTest(unittest.TestCase):
    def setUp(self):
        self.common.save_cpu_state()

    def tearDown(self):
        self.common.restore_cpu_state()
        amdsmi.amdsmi_shut_down()

    def test_write(self):
        amdsmi.amdsmi_set_cpu_socket_power_cap(self.cpu, 1)
"""

SAVE_WITH_ANOTHER_OBJECT = """
class TestNone(unittest.TestCase):
    def setUp(self):
        self.common.save_cpu_state(None)

    def tearDown(self):
        self.common.restore_cpu_state()
        amdsmi.amdsmi_shut_down()

    def test_write(self):
        amdsmi.amdsmi_set_cpu_socket_power_cap(self.cpu, 1)
"""

RESTORE_AFTER_SHUTDOWN = """
class TestWrites(unittest.TestCase):
    def setUp(self):
        self.common.amdsmi_smart_init()
        self.common.save_cpu_state(self)

    def tearDown(self):
        amdsmi.amdsmi_shut_down()
        self.common.restore_cpu_state()

    def test_write(self):
        amdsmi.amdsmi_set_cpu_core_boostlimit(self.core, 3000)
"""

COMPLIANT = """
class Base(unittest.TestCase):
    def setUp(self):
        self.common.amdsmi_smart_init()
        self.common.save_cpu_state(self)

    def tearDown(self):
        self.common.restore_cpu_state()
        amdsmi.amdsmi_shut_down()


class TestApb(Base):
    def test_apb(self):
        self.common.Test_API_Per_GPU(amdsmi_cpu_apb_disable=amdsmi.amdsmi_cpu_apb_disable)


class TestKeyword(unittest.TestCase):
    def setUp(self):
        self.common.save_cpu_state(test=self)

    def tearDown(self):
        self.common.restore_cpu_state()
        amdsmi.amdsmi_shut_down()

    def test_write(self):
        amdsmi.amdsmi_set_cpu_socket_power_cap(self.cpu, 1)


class TestReadOnly(unittest.TestCase):
    def test_read(self):
        amdsmi.amdsmi_get_cpu_socket_power_cap(self.cpu)
"""

APB_ONLY_WITHOUT_HOOKS = """
class TestApb(unittest.TestCase):
    def test_apb(self):
        amdsmi.amdsmi_cpu_apb_enable(self.cpu)
"""

BARE_NAME_WITHOUT_HOOKS = """
from amdsmi import amdsmi_set_cpu_socket_power_cap


class TestBare(unittest.TestCase):
    def test_bare(self):
        amdsmi_set_cpu_socket_power_cap(self.cpu, 1)
"""

RESTORE_AFTER_BARE_SHUTDOWN = """
class TestBareShutdown(unittest.TestCase):
    def setUp(self):
        self.common.save_cpu_state(self)

    def tearDown(self):
        amdsmi_shut_down()
        self.common.restore_cpu_state()

    def test_write(self):
        amdsmi.amdsmi_set_cpu_core_boostlimit(self.core, 3000)
"""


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

    def test_class_without_hooks_is_reported(self):
        violations = find_violations(textwrap.dedent(MISSING_HOOKS), "snippet.py")
        self.assertEqual(
            violations,
            [f"snippet.py:TestWrites: {NO_SAVE}", f"snippet.py:TestWrites: {NO_RESTORE}"],
        )

    def test_save_without_the_test_case_is_reported(self):
        self.assertEqual(
            find_violations(textwrap.dedent(SAVE_WITHOUT_TEST), "snippet.py"),
            [f"snippet.py:TestNoTest: {NO_SAVE}"],
        )

    def test_save_with_something_other_than_self_is_reported(self):
        self.assertEqual(
            find_violations(textwrap.dedent(SAVE_WITH_ANOTHER_OBJECT), "snippet.py"),
            [f"snippet.py:TestNone: {NO_SAVE}"],
        )

    def test_restore_after_shutdown_is_reported(self):
        violations = find_violations(textwrap.dedent(RESTORE_AFTER_SHUTDOWN), "snippet.py")
        self.assertEqual(violations, [f"snippet.py:TestWrites: {RESTORE_LATE}"])

    def test_inherited_hooks_and_setter_passed_as_argument_pass(self):
        self.assertEqual(find_violations(textwrap.dedent(COMPLIANT), "snippet.py"), [])

    def test_apb_only_and_bare_name_setters_are_detected(self):
        for name, snippet in (
            ("TestApb", APB_ONLY_WITHOUT_HOOKS),
            ("TestBare", BARE_NAME_WITHOUT_HOOKS),
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    find_violations(textwrap.dedent(snippet), "snippet.py"),
                    [f"snippet.py:{name}: {NO_SAVE}", f"snippet.py:{name}: {NO_RESTORE}"],
                )

    def test_restore_after_bare_shutdown_is_reported(self):
        self.assertEqual(
            find_violations(textwrap.dedent(RESTORE_AFTER_BARE_SHUTDOWN), "snippet.py"),
            [f"snippet.py:TestBareShutdown: {RESTORE_LATE}"],
        )
