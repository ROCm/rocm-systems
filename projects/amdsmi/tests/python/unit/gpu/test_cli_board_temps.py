#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Direct unit tests for the REAL ``get_gpu_board_temperatures``/``get_base_board_temperatures``.

``test_cli_monitor_board_temps.py`` stubs both of these entirely to test ``amd-smi monitor``'s
column alignment, so it never calls the shipped implementation. This file imports
``amdsmi_cli/amdsmi_helpers.py`` for real (same fake-``amdsmi``-package bootstrap
``test_amdsmi_helpers_ampp.py`` uses) and:
  * calls the two functions directly, stubbing only the C-library boundary
    (``amdsmi_get_temp_metric``), to pin their key names, value formatting and N/A handling;
  * checks their two hand-written type lists against every ``GPUBOARD_*``/``BASEBOARD_*``
    member ``amdsmi_wrapper.py`` actually defines, so a sensor added to the enum but not to a
    list (the risk ``amdsmi_helpers.gpu_board_temp_types()``/``base_board_temp_types()`` being
    hand-synced creates) fails a test instead of silently never being queried;
  * checks every list entry is a member of the shipped ``AmdSmiTemperatureType`` class,
    found by parsing ``amdsmi_interface.py`` with ``ast`` (the fake enum above is built from the
    wrapper, so it cannot notice a member missing from the real class);
  * checks every key either list can produce against ``amdsmi_logger.BOARD_TEMP_KEY_PATTERNS``,
    the substring list that gives board-temperature columns their wider spacing -- a sensor
    name matching none of them gets the default rjust(10) and can misalign (the gap "AMC" once
    fell into).

The two type lists are read directly off the real, imported ``amdsmi_helpers`` module -- not
retyped here -- so a mismatch is between the shipped list and the shipped enum, not against a
second hand-copy in this file.
"""

import ast
import os
import sys
import unittest

from common.common import (
    add_class_cleanup,
    amdsmi_interface_path,
    cli_search_order,
    fake_module,
    find_cli_dir,
    load_cli_module,
    stub_modules,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CLI_DIR = find_cli_dir(*cli_search_order(_THIS_DIR))
_HELPERS_SRC = os.path.join(_CLI_DIR, "amdsmi_helpers.py") if _CLI_DIR else ""
_LOGGER_SRC = os.path.join(_CLI_DIR, "amdsmi_logger.py") if _CLI_DIR else ""

# Modules imported (directly or transitively) when amdsmi_helpers loads against the faked
# amdsmi package; left stubbed only for the duration of this test class (see
# test_amdsmi_helpers_ampp.py, which documents why these must be removed up front).
_CLI_MODULES = (
    "amdsmi",
    "amdsmi.amdsmi_interface",
    "amdsmi.amdsmi_exception",
    "amdsmi_init",
    "amdsmi_helpers",
    "amdsmi_cli_exceptions",
    "amdsmi_logger",
    "BDF",
)

TEMP_PREFIX = "AMDSMI_TEMPERATURE_TYPE_"
# Range-marker constants in the GPUBOARD_*/BASEBOARD_* namespace that are not sensors: the
# enum's _FIRST/_LAST bookkeeping. GPUBOARD_LAST tracks the real last sensor's value; the
# others (notably BASEBOARD_LAST) are a fixed, reserved ceiling with headroom above the last
# sensor actually defined, so filtering by value range alone would wrongly expect members for
# the unused values in between.
_SENTINEL_NAMES = frozenset(
    TEMP_PREFIX + name
    for name in (
        "GPUBOARD_NODE_FIRST",
        "GPUBOARD_NODE_LAST",
        "GPUBOARD_VR_FIRST",
        "GPUBOARD_VR_LAST",
        "GPUBOARD_LAST",
        "BASEBOARD_FIRST",
        "BASEBOARD_LAST",
    )
)


class _FakeInitFlags:
    INIT_ALL_PROCESSORS = 0xFFFFFFFF
    INIT_AMD_GPUS = 1
    INIT_AMD_CPUS = 2
    INIT_AMD_NICS = 4


class _FakeLibraryException(Exception):
    def __init__(self, message="mock error"):
        super().__init__(message)
        self._message = message

    def get_error_info(self, detailed=True):
        return self._message


class _FakeLogger:
    """Just enough for AMDSMIHelpers.unit_format: human-readable, not JSON/CSV."""

    def is_json_format(self):
        return False

    def is_csv_format(self):
        return False

    def is_human_readable_format(self):
        return True


class _TempTypeMember(int):
    """An int usable as a dict/call value, but with a real enum-style ``.name``."""

    def __new__(cls, name, value):
        obj = super().__new__(cls, value)
        obj._member_name = name
        return obj

    @property
    def name(self):
        return self._member_name


def _load_real_wrapper():
    """The generated amdsmi_wrapper.py: plain int constants, no relative imports, so it is
    safe to load standalone (unlike amdsmi_interface.py, which needs the amdsmi package)."""
    wrapper_path = amdsmi_interface_path(__file__).parent / "amdsmi_wrapper.py"
    return load_cli_module("real_amdsmi_wrapper_for_board_temps", str(wrapper_path))


def _temperature_type_members(wrapper):
    """Every AMDSMI_TEMPERATURE_TYPE_* constant as (short_name, member), sentinels excluded."""
    members = {}
    for name, value in vars(wrapper).items():
        if (
            name in _SENTINEL_NAMES
            or not name.startswith(TEMP_PREFIX)
            or not isinstance(value, int)
        ):
            continue
        short_name = name[len(TEMP_PREFIX) :]
        members[short_name] = _TempTypeMember(short_name, value)
    return members


def _real_temperature_type_member_names():
    """Member names of the shipped AmdSmiTemperatureType, read statically from source."""
    tree = ast.parse(amdsmi_interface_path(__file__).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "AmdSmiTemperatureType":
            return {
                target.id
                for stmt in node.body
                if isinstance(stmt, ast.Assign)
                for target in stmt.targets
                if isinstance(target, ast.Name)
            }
    raise AssertionError("class AmdSmiTemperatureType not found in amdsmi_interface.py")


def _build_fake_amdsmi_modules(wrapper):
    members = _temperature_type_members(wrapper)

    class AmdSmiTemperatureType:
        pass

    for short_name, member in members.items():
        setattr(AmdSmiTemperatureType, short_name, member)

    class AmdSmiTemperatureMetric:
        CURRENT = 0

    interface = fake_module(
        "amdsmi.amdsmi_interface",
        amdsmi_wrapper=wrapper,
        AmdSmiInitFlags=_FakeInitFlags,
        AmdSmiTemperatureType=AmdSmiTemperatureType,
        AmdSmiTemperatureMetric=AmdSmiTemperatureMetric,
        AmdSmiLibraryException=_FakeLibraryException,
        AmdSmiParameterException=_FakeLibraryException,
        AMDSMI_MAX_STRING_LENGTH=256,
        amdsmi_init=lambda _flag: None,
        amdsmi_shut_down=lambda: None,
        amdsmi_get_processor_handles=lambda: [],
        # No drm_card -> get_pm_dev_attr() returns None -> baseboard sensors are probed.
        amdsmi_get_gpu_enumeration_info=lambda *_a, **_k: {},
        # Replaced per-test via amdsmi_interface.amdsmi_get_temp_metric = ...
        amdsmi_get_temp_metric=lambda *_a, **_k: "N/A",
    )
    exception = fake_module(
        "amdsmi.amdsmi_exception",
        AmdSmiLibraryException=_FakeLibraryException,
        AmdSmiParameterException=_FakeLibraryException,
    )
    amdsmi_pkg = fake_module("amdsmi", amdsmi_interface=interface, amdsmi_exception=exception)

    modules = {name: None for name in _CLI_MODULES}
    modules["amdsmi"] = amdsmi_pkg
    modules["amdsmi.amdsmi_interface"] = interface
    modules["amdsmi.amdsmi_exception"] = exception
    return modules, interface


class _BoardTempsTestBase(unittest.TestCase):
    """Shared bootstrap: load the real amdsmi_helpers.py and amdsmi_logger.py once per class."""

    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(_HELPERS_SRC):
            raise unittest.SkipTest(f"amd-smi CLI amdsmi_helpers.py not found at {_HELPERS_SRC}")

        wrapper = _load_real_wrapper()
        modules, cls.interface = _build_fake_amdsmi_modules(wrapper)
        stub_modules(cls, modules)

        path_added = _CLI_DIR not in sys.path
        if path_added:
            sys.path.insert(0, _CLI_DIR)
            add_class_cleanup(cls, sys.path.remove, _CLI_DIR)

        import amdsmi_helpers

        cls.helpers_module = amdsmi_helpers
        cls.wrapper = wrapper
        cls.helpers = amdsmi_helpers.AMDSMIHelpers.__new__(amdsmi_helpers.AMDSMIHelpers)


class TestBoardTempTypeListsAreComplete(_BoardTempsTestBase):
    """gpu_board_temp_types()/base_board_temp_types() vs. every real enum member in their range."""

    def test_gpu_board_list_matches_the_enum(self):
        members = _temperature_type_members(self.wrapper)
        expected = {value for name, value in members.items() if name.startswith("GPUBOARD_")}
        actual = {int(t) for t in self.helpers_module.gpu_board_temp_types()}
        self.assertEqual(actual, expected)

    def test_base_board_list_matches_the_enum(self):
        members = _temperature_type_members(self.wrapper)
        expected = {value for name, value in members.items() if name.startswith("BASEBOARD_")}
        actual = {int(t) for t in self.helpers_module.base_board_temp_types()}
        self.assertEqual(actual, expected)

    def test_every_listed_sensor_is_a_member_of_the_shipped_enum(self):
        real_names = _real_temperature_type_member_names()
        listed = list(self.helpers_module.gpu_board_temp_types()) + list(
            self.helpers_module.base_board_temp_types()
        )
        for temp_type in listed:
            with self.subTest(member=temp_type.name):
                self.assertIn(temp_type.name, real_names)


class TestBoardTempKeysMatchLoggerPatterns(_BoardTempsTestBase):
    """Every key either function can produce must widen the logger's board-temp columns."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not os.path.isfile(_LOGGER_SRC):
            raise unittest.SkipTest(f"amd-smi CLI amdsmi_logger.py not found at {_LOGGER_SRC}")
        cls.logger_module = load_cli_module("real_amdsmi_logger_for_board_temps", _LOGGER_SRC)

    def _assert_all_keys_match_a_pattern(self, temp_types, prefix):
        patterns = self.logger_module.BOARD_TEMP_KEY_PATTERNS
        for temp_type in temp_types:
            key = temp_type.name.replace(prefix, "")
            with self.subTest(key=key):
                self.assertTrue(
                    any(pattern in key for pattern in patterns),
                    f"{key!r} matches none of {patterns}; it would get the default rjust(10)",
                )

    def test_gpu_board_keys(self):
        self._assert_all_keys_match_a_pattern(
            self.helpers_module.gpu_board_temp_types(), "GPUBOARD_"
        )

    def test_base_board_keys(self):
        self._assert_all_keys_match_a_pattern(
            self.helpers_module.base_board_temp_types(), "BASEBOARD_"
        )


class TestGetGpuBoardTemperatures(_BoardTempsTestBase):
    def test_a_successful_reading_is_unit_formatted_under_its_sensor_name(self):
        retimer = self.helpers_module.amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_RETIMER_X

        def fake_get_temp_metric(_handle, temp_type, _metric):
            return 42 if temp_type == retimer else "N/A"

        self.interface.amdsmi_get_temp_metric = fake_get_temp_metric

        result = self.helpers.get_gpu_board_temperatures(object(), 0, _FakeLogger())

        self.assertEqual(result["NODE_RETIMER_X"], "42 \N{DEGREE SIGN}C")

    def test_library_reported_na_is_passed_through(self):
        self.interface.amdsmi_get_temp_metric = lambda *_a, **_k: "N/A"

        result = self.helpers.get_gpu_board_temperatures(object(), 0, _FakeLogger())

        self.assertEqual(result["NODE_RETIMER_X"], "N/A")

    def test_library_exception_reads_as_na(self):
        def raises(*_a, **_k):
            raise _FakeLibraryException()

        self.interface.amdsmi_get_temp_metric = raises

        result = self.helpers.get_gpu_board_temperatures(object(), 0, _FakeLogger())

        self.assertEqual(result["NODE_RETIMER_X"], "N/A")

    def test_every_sensor_in_the_type_list_gets_a_key(self):
        self.interface.amdsmi_get_temp_metric = lambda *_a, **_k: "N/A"

        result = self.helpers.get_gpu_board_temperatures(object(), 0, _FakeLogger())

        expected_keys = {
            t.name.replace("GPUBOARD_", "") for t in self.helpers_module.gpu_board_temp_types()
        }
        self.assertEqual(set(result.keys()), expected_keys)


class TestGetBaseBoardTemperatures(_BoardTempsTestBase):
    def test_a_successful_reading_is_unit_formatted_under_its_sensor_name(self):
        ubb_fpga = self.helpers_module.amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_UBB_FPGA

        def fake_get_temp_metric(_handle, temp_type, _metric):
            return 55 if temp_type == ubb_fpga else "N/A"

        self.interface.amdsmi_get_temp_metric = fake_get_temp_metric

        result = self.helpers.get_base_board_temperatures(object(), 0, _FakeLogger())

        self.assertEqual(result["UBB_FPGA"], "55 \N{DEGREE SIGN}C")

    def test_library_reported_na_is_passed_through(self):
        self.interface.amdsmi_get_temp_metric = lambda *_a, **_k: "N/A"

        result = self.helpers.get_base_board_temperatures(object(), 0, _FakeLogger())

        self.assertEqual(result["UBB_FPGA"], "N/A")

    def test_library_exception_reads_as_na(self):
        def raises(*_a, **_k):
            raise _FakeLibraryException()

        self.interface.amdsmi_get_temp_metric = raises

        result = self.helpers.get_base_board_temperatures(object(), 0, _FakeLogger())

        self.assertEqual(result["UBB_FPGA"], "N/A")

    def test_every_sensor_in_the_type_list_gets_a_key(self):
        self.interface.amdsmi_get_temp_metric = lambda *_a, **_k: "N/A"

        result = self.helpers.get_base_board_temperatures(object(), 0, _FakeLogger())

        expected_keys = {
            t.name.replace("BASEBOARD_", "") for t in self.helpers_module.base_board_temp_types()
        }
        self.assertEqual(set(result.keys()), expected_keys)
