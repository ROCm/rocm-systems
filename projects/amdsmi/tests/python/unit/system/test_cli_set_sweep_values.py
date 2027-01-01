#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Driver-free unit tests for the values the ``amd-smi set`` CLI sweep sends."""

import sys
import unittest
from unittest import mock

from common.common import amdsmi

# cli.base puts the CLI dir on sys.path and imports amdsmi_cli_exceptions from it.
# Undo both so later test modules import the CLI as they would without this one.
_sys_path = list(sys.path)
_CLI_EXCEPTIONS = "amdsmi_cli_exceptions"
_cli_exceptions = sys.modules.get(_CLI_EXCEPTIONS)
try:
    # Modules, not classes: a TestCase class in this namespace would be collected by
    # discovery and run the real sweep.
    from cli import base as cli_base
    from cli import test_set
finally:
    sys.path[:] = _sys_path
    if _cli_exceptions is None:
        sys.modules.pop(_CLI_EXCEPTIONS, None)
    else:
        sys.modules[_CLI_EXCEPTIONS] = _cli_exceptions

PASS = amdsmi.AmdSmiStatus.SUCCESS
NOT_SUPPORTED = amdsmi.AmdSmiStatus.NOT_SUPPORTED
INVALID_VALUE = cli_base.AmdSmiExitCode.INVALID_PARAMETER_VALUE
OK = [PASS, NOT_SUPPORTED]
CLK_LIMIT_OK = [*OK, INVALID_VALUE]

# `amd-smi set --help` for the options under test, in the order the CLI prints them.
SET_HELP = """\
Set Arguments:
  -P, --profile PROFILE_LEVEL                 Set power profile level
  -d, --perf-determinism SCLKMAX              Enable performance determinism
  -o, --power-cap WATTS [[PWR_TYPE] ...]      Set either PPT0 or PPT1 power capacity limit:
  -L, --clk-limit CLK_TYPE LIM_TYPE VALUE     Sets the sclk
  -n, --node-power-limit WATTS                Set the node-level (NPM) power limit in watts.

"""


def _mhz(value):
    return {"value": value, "unit": "MHz"}


def _watts(value):
    return {"value": value, "unit": "W"}


def _clock(low, high):
    return {"min_clk": _mhz(low), "max_clk": _mhz(high)}


# One gfx90a-like GPU. MCLK reports a narrow range and FCLK a zero-width one.
STATIC = {
    "clock": {"sys": {"frequency_levels": {"Level 0": _mhz(500), "Level 1": _mhz(1700)}}},
    "profile": {
        "current": "BOOTUP_DEFAULT",
        "available_profiles": ["CUSTOM", "VIDEO", "BOOTUP_DEFAULT"],
    },
    "limit": {
        "ppt0": {
            "min_power_limit": _watts(0),
            "max_power_limit": _watts(300),
            "socket_power_limit": _watts(300),
        },
        "ppt1": "N/A",
    },
}
METRIC = {
    "clock": {"gfx_0": _clock(500, 1700), "mem_0": _clock(1000, 1008), "fclk_0": _clock(1200, 1200)}
}


class _FakeCommon:
    def print(self, *_args, **_kwargs):
        pass

    def cleaner_shader_resets_gpu(self):
        return False


def _set(args):
    return f"amd-smi set {args} --loglevel DEBUG"


def _sweep(npm_info=None, gpus=((STATIC, METRIC),)):
    sweep = test_set.TestSet("test_command")
    sweep.common = _FakeCommon()
    sweep.sub_args = {}
    sweep.static_data = {"gpu_data": [static for static, _ in gpus]}
    sweep.metric_data = {"gpu_data": [metric for _, metric in gpus]}
    sweep.npm_info = npm_info
    sweep.util = mock.Mock()
    sweep.util.RunCmdSync.return_value = (0, SET_HELP, "")
    return sweep.CreateCmds("set", "Set Arguments:", "Device Arguments:", "Command Modifiers:", "")


# The guard's baseline: commands the sweep must keep running for this fixture.
# Never edit it: every command must still run, or be listed in REPLACED with the
# command that now runs instead.
BASELINE_SWEEP = [
    _set("--profile CUSTOM"),
    _set("--profile VIDEO"),
    _set("--profile BOOTUP_DEFAULT"),
    _set("--perf-determinism 1750"),
    _set("--power-cap 1 ppt0"),
    _set("--power-cap 150 ppt0"),
    _set("--power-cap 300 ppt0"),
    _set("--clk-limit SCLK MAX 1400"),
    _set("--clk-limit SCLK MIN 800"),
    _set("--clk-limit MCLK MAX 1008"),
    _set("--clk-limit MCLK MIN 1008"),
]

# Baseline commands now sent with a different value on purpose, and what runs instead.
REPLACED = {
    _set("--clk-limit MCLK MAX 1008"): _set("--clk-limit MCLK MAX 1006"),
    _set("--clk-limit MCLK MIN 1008"): _set("--clk-limit MCLK MIN 1002"),
}

# The sweep this code builds for the fixture, in order.
EXPECTED = [
    (_set("--profile CUSTOM"), [NOT_SUPPORTED]),
    (_set("--profile VIDEO"), OK),
    (_set("--profile BOOTUP_DEFAULT"), OK),
    (_set("--perf-determinism 1600"), OK),
    (_set("--perf-determinism 1750"), [NOT_SUPPORTED]),
    (_set("--power-cap 1 ppt0"), OK),
    (_set("--power-cap 150 ppt0"), OK),
    (_set("--power-cap 300 ppt0"), OK),
    (_set("--clk-limit SCLK MAX 1400"), CLK_LIMIT_OK),
    (_set("--clk-limit SCLK MIN 800"), CLK_LIMIT_OK),
    (_set("--clk-limit MCLK MAX 1006"), CLK_LIMIT_OK),
    (_set("--clk-limit MCLK MIN 1002"), CLK_LIMIT_OK),
    (_set("--clk-limit FCLK MAX 1200"), CLK_LIMIT_OK),
    (_set("--clk-limit FCLK MIN 1200"), CLK_LIMIT_OK),
    (_set("--node-power-limit 1000000"), [*OK, INVALID_VALUE]),
]


class TestSetSweep(unittest.TestCase):
    def test_sweep_for_the_fixture(self):
        self.assertEqual(_sweep(), EXPECTED)

    def test_every_baseline_command_still_runs(self):
        texts = {cmd for cmd, _ in _sweep()}
        for cmd in BASELINE_SWEEP:
            with self.subTest(cmd=cmd):
                self.assertIn(REPLACED.get(cmd, cmd), texts)


probe = cli_base.TestCliBase._clk_limit_probe_value


def _clocks(low, high):
    return {"gfx_0": _clock(low, high)}


class TestClkLimitProbe(unittest.TestCase):
    def test_wide_range_values_are_unchanged(self):
        # Values the sweep sends for ranges seen on CI hosts.
        for (low, high), expected in (
            ((500, 1700), (800, 1400)),
            ((300, 1502), (600, 1210)),
            ((400, 1600), (700, 1300)),
            ((400, 2000), (800, 1600)),
        ):
            with self.subTest(low=low, high=high):
                clocks = _clocks(low, high)
                self.assertEqual(
                    (probe(clocks, "SCLK", "MIN"), probe(clocks, "SCLK", "MAX")), expected
                )

    def test_probe_never_replays_a_bound(self):
        for low, high in ((1000, 1020), (1000, 1008), (1000, 1005), (1000, 1003), (1000, 1002)):
            with self.subTest(low=low, high=high):
                clocks = _clocks(low, high)
                low_value = probe(clocks, "SCLK", "MIN")
                high_value = probe(clocks, "SCLK", "MAX")
                self.assertTrue(low < low_value < high, low_value)
                self.assertTrue(low < high_value < high, high_value)
                # MAX is written first; a MIN above it would be refused.
                self.assertLessEqual(low_value, high_value)

    def test_range_without_an_inside_value_sends_the_bound(self):
        for low, high in ((1200, 1200), (1000, 1001)):
            with self.subTest(low=low, high=high):
                clocks = _clocks(low, high)
                self.assertEqual(probe(clocks, "SCLK", "MIN"), low)
                self.assertEqual(probe(clocks, "SCLK", "MAX"), high)

    def test_unreadable_clock_has_no_value(self):
        self.assertIsNone(probe({"gfx_0": "N/A"}, "SCLK", "MAX"))


def _with_sclk_levels(*levels):
    static = dict(STATIC)
    static["clock"] = {
        "sys": {"frequency_levels": {f"Level {i}": _mhz(mhz) for i, mhz in enumerate(levels)}}
    }
    return static


def _perf_determinism(gpus):
    return [entry for entry in _sweep(gpus=gpus) if "--perf-determinism" in entry[0]]


class TestPerfDeterminism(unittest.TestCase):
    def test_without_gpu_over_max_clears_gpu_0_then_every_gpu(self):
        gpus = ((STATIC, METRIC), (_with_sclk_levels(500, 2100), METRIC))
        self.assertEqual(
            _perf_determinism(gpus),
            [
                (_set("--perf-determinism 1600"), OK),
                (_set("--perf-determinism 1750"), [NOT_SUPPORTED]),
                (_set("--perf-determinism 2150"), [NOT_SUPPORTED]),
            ],
        )

    def test_over_max_is_not_repeated_when_gpu_0_is_the_highest(self):
        gpus = ((_with_sclk_levels(500, 2100), METRIC), (STATIC, METRIC))
        self.assertEqual(
            _perf_determinism(gpus),
            [
                (_set("--perf-determinism 1600"), OK),
                (_set("--perf-determinism 2150"), [NOT_SUPPORTED]),
            ],
        )

    def test_in_range_value_starts_from_the_highest_bottom_level(self):
        gpus = ((_with_sclk_levels(500, 1000), METRIC), (_with_sclk_levels(950, 2100), METRIC))
        self.assertEqual(
            _perf_determinism(gpus),
            [
                (_set("--perf-determinism 950"), OK),
                (_set("--perf-determinism 1050"), [NOT_SUPPORTED]),
                (_set("--perf-determinism 2150"), [NOT_SUPPORTED]),
            ],
        )

    def test_in_range_value_never_drops_below_the_bottom_level(self):
        gpus = ((_with_sclk_levels(500, 550), METRIC),)
        self.assertEqual(
            _perf_determinism(gpus),
            [
                (_set("--perf-determinism 500"), OK),
                (_set("--perf-determinism 600"), [NOT_SUPPORTED]),
            ],
        )


NPM_ENABLED = {
    "status": amdsmi.amdsmi_wrapper.AMDSMI_NPM_STATUS_ENABLED,
    "limit": 3000,
    "max_node_power_limit": 3200,
}


class TestNodePowerLimit(unittest.TestCase):
    def test_with_npm_enabled_the_max_is_sent(self):
        for npm in (NPM_ENABLED, dict(NPM_ENABLED, limit=3200)):
            with self.subTest(npm=npm):
                node = [entry for entry in _sweep(npm) if "--node-power-limit" in entry[0]]
                self.assertEqual(node, [(_set("--node-power-limit 3200"), OK)])

    def test_unsettable_npm_is_refused_before_writing(self):
        disabled = amdsmi.amdsmi_wrapper.AMDSMI_NPM_STATUS_DISABLED
        for npm in (
            dict(NPM_ENABLED, limit="N/A"),
            dict(NPM_ENABLED, max_node_power_limit="N/A"),
            dict(NPM_ENABLED, status=disabled),
            dict(NPM_ENABLED, limit=3300),
            dict(NPM_ENABLED, limit=0),
        ):
            with self.subTest(npm=npm):
                node = [entry for entry in _sweep(npm) if "--node-power-limit" in entry[0]]
                self.assertEqual(node, [(_set("--node-power-limit 1000000"), [INVALID_VALUE])])
