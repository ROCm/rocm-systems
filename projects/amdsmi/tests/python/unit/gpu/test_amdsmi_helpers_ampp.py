#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Direct unit tests for the REAL ``AMDSMIHelpers`` AMPP validators.

``test_cli_ampp_configure.py`` installs a hand-written ``_FakeAMDSMIHelpers``
into ``sys.modules`` so the CLI layers under test import cleanly, which means
those tests never touch the shipped implementation. This file imports
``amdsmi_cli/amdsmi_helpers.py`` for real (same fake-``amdsmi``-package
bootstrap ``test_cli_ras_cper_json.py`` uses) and pins down
``is_valid_ampp_field_name`` / ``parse_ampp_field_value`` -- the two checks
guarding every AMPP name and value the CLI hands to the library.
"""

import os
import sys
import unittest

from common.common import (
    add_class_cleanup,
    cli_search_order,
    fake_module,
    find_cli_dir,
    stub_modules,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CLI_DIR = find_cli_dir(*cli_search_order(_THIS_DIR))
_HELPERS_SRC = os.path.join(_CLI_DIR, "amdsmi_helpers.py") if _CLI_DIR else ""

# Modules imported (directly or transitively) when amdsmi_helpers loads against
# the faked ``amdsmi`` package; a stub left in place here would corrupt a
# sibling test's real/installed import, so these are removed up front and
# restored via ``stub_modules_at_import``'s returned restore callable.
_CLI_MODULES = (
    "amdsmi",
    "amdsmi.amdsmi_interface",
    "amdsmi.amdsmi_exception",
    "amdsmi_init",
    "amdsmi_helpers",
    "amdsmi_cli_exceptions",
    "BDF",
)

# Mirrors py-interface/amdsmi_interface.py; the validators compare against it.
_MAX_STRING_LENGTH = 256


class _FakeInitFlags:
    INIT_ALL_PROCESSORS = 0xFFFFFFFF
    INIT_AMD_GPUS = 1
    INIT_AMD_CPUS = 2
    INIT_AMD_NICS = 4


class _FakeClkType:
    """Enough ``AmdSmiClkType`` members for ``amdsmi_helpers`` to import."""

    SYS = "SYS"
    MEM = "MEM"
    DF = "DF"
    SOC = "SOC"
    DCEF = "DCEF"
    VCLK0 = "VCLK0"
    VCLK1 = "VCLK1"
    DCLK0 = "DCLK0"
    DCLK1 = "DCLK1"


class _FakeException(Exception):
    def __init__(self, *args):
        super().__init__("mock error")


def _build_fake_amdsmi_modules():
    # AMDSMIHelpers reads these off amdsmi_wrapper at class-body-definition time
    # (CPER_DECODE_MESSAGES), i.e. during this module's import -- an empty stub
    # crashes the import before any test runs.
    wrapper = fake_module(
        "amdsmi.amdsmi_wrapper",
        AMDSMI_STATUS_INVAL=1,
        AMDSMI_STATUS_UNEXPECTED_SIZE=2,
        AMDSMI_STATUS_UNEXPECTED_DATA=3,
        AMDSMI_STATUS_NOT_SUPPORTED=4,
    )
    interface = fake_module(
        "amdsmi.amdsmi_interface",
        amdsmi_wrapper=wrapper,
        AmdSmiInitFlags=_FakeInitFlags,
        AmdSmiClkType=_FakeClkType,
        AmdSmiLibraryException=_FakeException,
        AmdSmiParameterException=_FakeException,
        AMDSMI_MAX_STRING_LENGTH=_MAX_STRING_LENGTH,
        amdsmi_init=lambda _flag: None,
        amdsmi_shut_down=lambda: None,
        amdsmi_get_processor_handles=lambda: [],
    )
    exception = fake_module(
        "amdsmi.amdsmi_exception",
        AmdSmiLibraryException=_FakeException,
        AmdSmiParameterException=_FakeException,
    )
    amdsmi_pkg = fake_module("amdsmi", amdsmi_interface=interface, amdsmi_exception=exception)

    modules = {name: None for name in _CLI_MODULES}
    modules["amdsmi"] = amdsmi_pkg
    modules["amdsmi.amdsmi_interface"] = interface
    modules["amdsmi.amdsmi_exception"] = exception
    return modules


class TestAmppValidators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(_HELPERS_SRC):
            raise unittest.SkipTest(f"amd-smi CLI amdsmi_helpers.py not found at {_HELPERS_SRC}")

        stub_modules(cls, _build_fake_amdsmi_modules())
        path_added = _CLI_DIR not in sys.path
        if path_added:
            sys.path.insert(0, _CLI_DIR)
            add_class_cleanup(cls, sys.path.remove, _CLI_DIR)

        import amdsmi_helpers

        cls.helpers_cls = amdsmi_helpers.AMDSMIHelpers

    def test_valid_name_accepted(self):
        self.assertTrue(self.helpers_cls.is_valid_ampp_field_name("PPT0_Limit"))

    def test_empty_string_rejected(self):
        self.assertFalse(self.helpers_cls.is_valid_ampp_field_name(""))

    def test_non_str_rejected(self):
        for bad in (0, 1, True, False, None, 3.5, ["PPT0_Limit"], b"PPT0_Limit"):
            with self.subTest(bad=bad):
                self.assertFalse(self.helpers_cls.is_valid_ampp_field_name(bad))

    def test_length_boundary(self):
        # The library copies the name into an AMDSMI_MAX_STRING_LENGTH buffer
        # that must stay NUL-terminated, so the last usable length is
        # AMDSMI_MAX_STRING_LENGTH - 1 bytes.
        self.assertTrue(self.helpers_cls.is_valid_ampp_field_name("K" * (_MAX_STRING_LENGTH - 1)))
        self.assertFalse(self.helpers_cls.is_valid_ampp_field_name("K" * _MAX_STRING_LENGTH))

    def test_multibyte_length_measured_in_bytes_not_characters(self):
        # 2-byte UTF-8 characters: 127 chars fit, 128 do not.
        self.assertTrue(self.helpers_cls.is_valid_ampp_field_name("é" * 127))
        self.assertFalse(self.helpers_cls.is_valid_ampp_field_name("é" * 128))

    def test_lone_surrogate_rejected(self):
        # Not UTF-8-encodable; the library's name.encode("utf-8") would raise.
        self.assertFalse(self.helpers_cls.is_valid_ampp_field_name("\ud800"))
        self.assertFalse(self.helpers_cls.is_valid_ampp_field_name("PPT0_\udced\udca0\udc80"))

    def test_valid_values_parsed(self):
        self.assertEqual(self.helpers_cls.parse_ampp_field_value(300), 300)
        self.assertEqual(self.helpers_cls.parse_ampp_field_value("300"), 300)
        self.assertEqual(self.helpers_cls.parse_ampp_field_value(-1), -1)

    def test_int64_boundaries_accepted(self):
        self.assertEqual(self.helpers_cls.parse_ampp_field_value(2**63 - 1), 2**63 - 1)
        self.assertEqual(self.helpers_cls.parse_ampp_field_value(-(2**63)), -(2**63))

    def test_int64_overflow_rejected(self):
        self.assertIsNone(self.helpers_cls.parse_ampp_field_value(2**63))
        self.assertIsNone(self.helpers_cls.parse_ampp_field_value(-(2**63) - 1))

    def test_non_numeric_rejected(self):
        for bad in ("not_a_number", "", None, [1], {}, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                self.assertIsNone(self.helpers_cls.parse_ampp_field_value(bad))

    def test_bool_parsed_as_its_int_value(self):
        # bool subclasses int, so int(True)/int(False) succeed. JSON's true/false
        # therefore round-trip to 1/0 rather than being rejected -- pinned here
        # because it is behavior the driver sees, not an accident of the caller.
        self.assertEqual(self.helpers_cls.parse_ampp_field_value(True), 1)
        self.assertEqual(self.helpers_cls.parse_ampp_field_value(False), 0)

    def test_float_truncates_toward_zero(self):
        self.assertEqual(self.helpers_cls.parse_ampp_field_value(300.9), 300)

    def test_format_ampp_field_unknown_name_passes_through(self):
        field = {
            "name": "PPT0_Limit",
            "unit": "W",
            "value": 250,
            "limit_min": 100,
            "limit_max": 400,
            "has_limits": True,
        }
        self.assertEqual(
            self.helpers_cls.format_ampp_field(field), ("PPT0_Limit", "250 W (min=100, max=400)")
        )

    def test_format_ampp_field_known_name_decodes_value_and_renames(self):
        # The real driver's sysfs field name is lowercase (see
        # is_node_scoped_field()'s literal "node_" prefix check in
        # rocm_smi_ampp.cc); the override lookup must match it
        # case-insensitively, the same way amdsmi_configure_ampp_profile()
        # already does for field names.
        field = {
            "name": "node_power_balancing_mode",
            "unit": "-",
            "value": 2,
            "limit_min": 1,
            "limit_max": 2,
            "has_limits": True,
        }
        self.assertEqual(
            self.helpers_cls.format_ampp_field(field),
            ("node_power_management_balancing_mode", "2 (1=Power, 2=Frequency)"),
        )

    def test_format_ampp_field_known_name_unknown_value_falls_back_but_keeps_rename(self):
        field = {
            "name": "node_power_balancing_mode",
            "unit": "-",
            "value": 9,
            "limit_min": 1,
            "limit_max": 2,
            "has_limits": True,
        }
        self.assertEqual(
            self.helpers_cls.format_ampp_field(field),
            ("node_power_management_balancing_mode", "9 - (min=1, max=2)"),
        )

    def test_format_ampp_field_boost_mode_decodes_value(self):
        field = {
            "name": "boost_mode",
            "unit": "-",
            "value": 1,
            "limit_min": 0,
            "limit_max": 1,
            "has_limits": True,
        }
        self.assertEqual(
            self.helpers_cls.format_ampp_field(field), ("boost_mode", "1 (0=No Boost, 1=Boost)")
        )

    def test_format_ampp_field_node_power_boost_mode_decodes_value_and_renames(self):
        field = {
            "name": "node_power_boost_mode",
            "unit": "-",
            "value": 1,
            "limit_min": 0,
            "limit_max": 1,
            "has_limits": True,
        }
        self.assertEqual(
            self.helpers_cls.format_ampp_field(field),
            ("node_power_management_boost_mode", "1 (0=No Boost, 1=Boost)"),
        )

    def test_format_ampp_field_node_power_limit_renames_only_no_decode(self):
        # NODE_POWER_LIMIT is a continuous Watts value, not an enum -- it
        # should keep the raw "<value> <unit> (min=.., max=..)" rendering
        # under the new display name, not grow a legend.
        field = {
            "name": "node_power_limit",
            "unit": "W",
            "value": 16000,
            "limit_min": 8000,
            "limit_max": 16000,
            "has_limits": True,
        }
        self.assertEqual(
            self.helpers_cls.format_ampp_field(field),
            ("node_power_management_limit", "16000 W (min=8000, max=16000)"),
        )

    def test_format_ampp_field_max_ucie_dpm_level_decodes_value(self):
        field = {
            "name": "max_ucie_dpm_level",
            "unit": "-",
            "value": 1,
            "limit_min": 0,
            "limit_max": 1,
            "has_limits": True,
        }
        self.assertEqual(
            self.helpers_cls.format_ampp_field(field),
            ("max_ucie_dpm_level", "1 (0=lower, 1=higher)"),
        )

    def test_format_ampp_field_min_ucie_dpm_level_decodes_value(self):
        field = {
            "name": "min_ucie_dpm_level",
            "unit": "-",
            "value": 0,
            "limit_min": 0,
            "limit_max": 1,
            "has_limits": True,
        }
        self.assertEqual(
            self.helpers_cls.format_ampp_field(field),
            ("min_ucie_dpm_level", "0 (0=lower, 1=higher)"),
        )

    def test_resolve_ampp_field_key_renamed_display_name_resolves_to_raw(self):
        # Any case/whitespace variant of a renamed field's displayed name
        # should resolve back to the raw key format_ampp_field renamed it from.
        for display_variant in (
            "NODE_POWER_MANAGEMENT_BALANCING_MODE",
            "node_power_management_balancing_mode",
            "  Node_Power_Management_Balancing_Mode  ",
            "node power management balancing mode",
        ):
            with self.subTest(display_variant=display_variant):
                self.assertEqual(
                    self.helpers_cls.resolve_ampp_field_key(display_variant),
                    "node_power_balancing_mode",
                )

    def test_resolve_ampp_field_key_other_renamed_fields(self):
        self.assertEqual(
            self.helpers_cls.resolve_ampp_field_key("NODE_POWER_MANAGEMENT_BOOST_MODE"),
            "node_power_boost_mode",
        )
        self.assertEqual(
            self.helpers_cls.resolve_ampp_field_key("NODE_POWER_MANAGEMENT_LIMIT"),
            "node_power_limit",
        )

    def test_resolve_ampp_field_key_non_renamed_field_passes_through(self):
        # BOOST_MODE/MAX_UCIE_DPM_LEVEL/MIN_UCIE_DPM_LEVEL have overrides but
        # no rename (display_name is None), so they pass through unchanged.
        for name in ("BOOST_MODE", "boost_mode", "MAX_UCIE_DPM_LEVEL", "MIN_UCIE_DPM_LEVEL"):
            with self.subTest(name=name):
                self.assertEqual(self.helpers_cls.resolve_ampp_field_key(name), name)

    def test_resolve_ampp_field_key_raw_renamed_name_passes_through(self):
        # The raw key itself (not its display name) has no matching
        # override's display_name, so it is left unchanged.
        self.assertEqual(
            self.helpers_cls.resolve_ampp_field_key("NODE_POWER_BALANCING_MODE"),
            "NODE_POWER_BALANCING_MODE",
        )

    def test_resolve_ampp_field_key_unknown_field_passes_through(self):
        self.assertEqual(self.helpers_cls.resolve_ampp_field_key("PPT0_Limit"), "PPT0_Limit")
        self.assertEqual(self.helpers_cls.resolve_ampp_field_key(""), "")

    def test_ampp_display_name_tolerates_case_and_whitespace_variants(self):
        for raw_variant in (
            "node_power_limit",
            "NODE_POWER_LIMIT",
            "  Node_Power_Limit  ",
            "node power limit",
        ):
            with self.subTest(raw_variant=raw_variant):
                self.assertEqual(
                    self.helpers_cls.ampp_display_name(raw_variant), "node_power_management_limit"
                )

    def test_ampp_display_name_unknown_name_passes_through_verbatim(self):
        self.assertEqual(self.helpers_cls.ampp_display_name("PPT0_Limit"), "PPT0_Limit")

    def test_normalize_ampp_field_key_strips_lowercases_and_replaces_spaces(self):
        self.assertEqual(
            self.helpers_cls._normalize_ampp_field_key("  Node Power Limit  "), "node_power_limit"
        )

    def test_format_ampp_field_lookup_tolerates_case_and_whitespace_variants(self):
        # The *lookup* must be robust to case/whitespace variation regardless
        # of exact spelling (the legend still decodes correctly); the
        # returned name is always the verbatim input for a decode-only field.
        field = {
            "name": "MAX_UCIE DPM LEVEL",
            "unit": "-",
            "value": 1,
            "limit_min": 0,
            "limit_max": 1,
            "has_limits": True,
        }
        self.assertEqual(
            self.helpers_cls.format_ampp_field(field),
            ("MAX_UCIE DPM LEVEL", "1 (0=lower, 1=higher)"),
        )
