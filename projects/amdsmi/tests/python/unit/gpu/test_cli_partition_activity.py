#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GFX activity and engine busy values of a compute partition in the CLI.

A GPU split into compute partitions (a mode other than SPX) is listed once per
partition, and only the first partition has the whole GPU's gpu_metrics. These
tests drive ``amd-smi metric --usage``, ``amd-smi monitor`` and the default
``amd-smi`` view with the C library stubbed, and check that each partition shows
its own values: the XCC, JPEG and VCN busy rows of its own partition metrics and
the GFX activity the library reports for it. A GPU in SPX, or one that cannot be
split, keeps the gpu_metrics rows and the gpu_metrics GFX activity the command has
already read. The CLI's own ``AMDSMIHelpers.is_split_compute_partition`` decides.
"""

import argparse
import ast
import contextlib
import copy
import functools
import io
import os
import types
import unittest
import warnings

from common.common import (
    amdsmi_path,
    cli_search_order,
    fake_module,
    find_cli_dir,
    generated_version_stub,
    load_cli_module,
    stub_modules,
)

_CLI_DIR = find_cli_dir(*cli_search_order(os.path.dirname(os.path.abspath(__file__))))
METRIC_PATH = os.path.join(_CLI_DIR, "subcommands", "metric.py") if _CLI_DIR else None
MONITOR_PATH = os.path.join(_CLI_DIR, "subcommands", "monitor.py") if _CLI_DIR else None
DEFAULT_PATH = os.path.join(_CLI_DIR, "subcommands", "default.py") if _CLI_DIR else None
LOGGER_PATH = os.path.join(_CLI_DIR, "amdsmi_logger.py") if _CLI_DIR else None

_NA = "N/A"
_NOT_SUPPORTED = 2
# Any other status: a read that failed.
_FAILED = 43

# Handles of the fake processors.
# The first partition of a GPU in DPX, three XCCs per partition, whose gpu_metrics list
# all six XCCs of the GPU in row 0 (the dynamic table layout).
DPX_FIRST = "dpx_first"
# The second partition of that GPU, which has no gpu_metrics.
DPX_SECOND = "dpx_second"
# The first partition of a GPU in DPX whose gpu_metrics keep one row per partition.
DPX_ONE_ROW_PER_PARTITION = "dpx_one_row_per_partition"
# A GPU in SPX, and one without a compute partition mode.
SPX = "spx"
NO_MODE = "no_mode"
# A GPU in SPX whose partition ID reads nonzero, where the mode decides, and a GPU
# that reads neither a mode nor a partition ID.
SPX_NONZERO_ID = "spx_nonzero_id"
NO_IDS = "no_ids"
# A processor without any usage reading, and a partition whose metrics hold none.
NO_USAGE = "no_usage"
NO_USAGE_PARTITION = "no_usage_partition"
# The first partition of a GPU in DPX whose partition metrics are there but cannot be read,
# one whose driver has no partition metrics, and a GPU whose compute partition mode is there
# but cannot be read.
DPX_FIRST_UNREADABLE_TABLE = "dpx_first_unreadable_table"
DPX_FIRST_NO_TABLE = "dpx_first_no_table"
# A GPU in SPX whose partition metrics are there but cannot be read.
SPX_UNREADABLE_TABLE = "spx_unreadable_table"
UNREADABLE_MODE = "unreadable_mode"


class _LibraryError(Exception):
    def __init__(self, code=_NOT_SUPPORTED):
        super().__init__(code)
        self.code = code

    def get_error_code(self):
        return self.code

    def get_error_info(self, detailed=True):
        return "AMDSMI_STATUS_NOT_SUPPORTED"


def _row(*values):
    """A busy row: ``values``, then N/A for the slots of engines that are not there."""
    return list(values) + [_NA] * (8 - len(values))


def _rows(*first_row, second_row=()):
    """The xcp_stats rows of a table: ``first_row``, ``second_row``, the rest N/A."""
    return [_row(*first_row), _row(*second_row)] + [_row() for _ in range(6)]


def _shown(*values):
    """A busy row as the human-readable output prints it."""
    return "[" + ", ".join(_NA if value == _NA else f"{value} %" for value in _row(*values)) + "]"


def _busy_table(gfx, jpeg, vcn, second_gfx=(), second_jpeg=(), second_vcn=()):
    return {
        "xcp_stats.gfx_busy_inst": _rows(*gfx, second_row=second_gfx),
        "xcp_stats.jpeg_busy": _rows(*jpeg, second_row=second_jpeg),
        "xcp_stats.vcn_busy": _rows(*vcn, second_row=second_vcn),
    }


def _gpu_metrics(average_gfx_activity, **busy):
    metrics = {
        "average_gfx_activity": average_gfx_activity,
        "average_umc_activity": 7,
        "current_gfxclk": 1500,
        "current_socket_power": 300,
        "average_socket_power": _NA,
        "temperature_hotspot": 40,
        "temperature_edge": _NA,
        "vcn_activity": _row(),
        "jpeg_activity": _row(),
    }
    metrics.update(_busy_table(**busy) if busy else {})
    return metrics


# What the library returns for each processor; a processor missing from a table
# makes that call fail, as on hardware without it.
_GPU_METRICS = {
    DPX_FIRST: _gpu_metrics(50, gfx=(0, 0, 0, 100, 100, 100), jpeg=(1, 1, 2, 2), vcn=(3, 4)),
    DPX_FIRST_UNREADABLE_TABLE: _gpu_metrics(
        50, gfx=(0, 0, 0, 100, 100, 100), jpeg=(1, 1, 2, 2), vcn=(3, 4)
    ),
    DPX_FIRST_NO_TABLE: _gpu_metrics(
        50, gfx=(0, 0, 0, 100, 100, 100), jpeg=(1, 1, 2, 2), vcn=(3, 4)
    ),
    UNREADABLE_MODE: _gpu_metrics(70, gfx=(40, 60, 80, 100), jpeg=(5, 6), vcn=(7, 8)),
    SPX_UNREADABLE_TABLE: _gpu_metrics(70, gfx=(40, 60, 80, 100), jpeg=(5, 6), vcn=(7, 8)),
    DPX_ONE_ROW_PER_PARTITION: _gpu_metrics(
        50,
        gfx=(0, 0, 0),
        jpeg=(1, 1),
        vcn=(3,),
        second_gfx=(100, 100, 100),
        second_jpeg=(2, 2),
        second_vcn=(4,),
    ),
    SPX: _gpu_metrics(70, gfx=(40, 60, 80, 100), jpeg=(5, 6), vcn=(7, 8)),
    NO_MODE: _gpu_metrics(70, gfx=(40, 60, 80, 100), jpeg=(5, 6), vcn=(7, 8)),
    SPX_NONZERO_ID: _gpu_metrics(70, gfx=(40, 60, 80, 100), jpeg=(5, 6), vcn=(7, 8)),
    NO_IDS: _gpu_metrics(70, gfx=(40, 60, 80, 100), jpeg=(5, 6), vcn=(7, 8)),
}
_PARTITION_METRICS = {
    DPX_FIRST: _busy_table(gfx=(0, 0, 0), jpeg=(1, 1), vcn=(3,)),
    DPX_SECOND: _busy_table(gfx=(100, 100, 100), jpeg=(2, 2), vcn=(4,)),
    DPX_ONE_ROW_PER_PARTITION: _busy_table(gfx=(0, 0, 0), jpeg=(1, 1), vcn=(3,)),
    # Readable, but not the rows a whole GPU reports.
    SPX: _busy_table(gfx=(99, 99, 99, 99), jpeg=(99,), vcn=(99,)),
    NO_MODE: _busy_table(gfx=(99, 99, 99, 99), jpeg=(99,), vcn=(99,)),
    SPX_NONZERO_ID: _busy_table(gfx=(99, 99, 99, 99), jpeg=(99,), vcn=(99,)),
    NO_IDS: _busy_table(gfx=(99, 99, 99, 99), jpeg=(99,), vcn=(99,)),
    NO_USAGE_PARTITION: _busy_table(gfx=(), jpeg=(), vcn=()),
    DPX_FIRST_UNREADABLE_TABLE: _LibraryError(_FAILED),
    SPX_UNREADABLE_TABLE: _LibraryError(_FAILED),
    UNREADABLE_MODE: _busy_table(gfx=(40, 60, 80, 100), jpeg=(5, 6), vcn=(7, 8)),
}
# The compute partition mode, which only the first partition of a GPU reports.
_MODES = {
    DPX_FIRST: "DPX",
    DPX_ONE_ROW_PER_PARTITION: "DPX",
    SPX: "SPX",
    SPX_NONZERO_ID: "SPX",
    DPX_FIRST_UNREADABLE_TABLE: "DPX",
    DPX_FIRST_NO_TABLE: "DPX",
    SPX_UNREADABLE_TABLE: "SPX",
    UNREADABLE_MODE: _LibraryError(_FAILED),
}
_ACTIVITY = {
    DPX_FIRST: {"gfx_activity": 0, "umc_activity": 7, "mm_activity": 9},
    DPX_SECOND: {"gfx_activity": 100, "umc_activity": _NA, "mm_activity": _NA},
    DPX_ONE_ROW_PER_PARTITION: {"gfx_activity": 0, "umc_activity": 7, "mm_activity": 9},
    # For a GPU that is not split, a later sample than its gpu_metrics hold.
    SPX: {"gfx_activity": 33, "umc_activity": 7, "mm_activity": 9},
    NO_MODE: {"gfx_activity": 33, "umc_activity": 7, "mm_activity": 9},
    SPX_NONZERO_ID: {"gfx_activity": 33, "umc_activity": 7, "mm_activity": 9},
    NO_IDS: {"gfx_activity": 33, "umc_activity": 7, "mm_activity": 9},
    # The library leaves the GFX activity N/A when it cannot tell the partition's own.
    DPX_FIRST_UNREADABLE_TABLE: {"gfx_activity": _NA, "umc_activity": 7, "mm_activity": 9},
    UNREADABLE_MODE: {"gfx_activity": _NA, "umc_activity": 7, "mm_activity": 9},
    DPX_FIRST_NO_TABLE: {"gfx_activity": 50, "umc_activity": 7, "mm_activity": 9},
    SPX_UNREADABLE_TABLE: {"gfx_activity": 33, "umc_activity": 7, "mm_activity": 9},
}
# What the CLI helper derives for each processor: the partition ID from KFD, and the
# partition count of its gpu_metrics (1 for the dynamic layout, N/A without a table).
_PARTITION_INFO = {
    DPX_FIRST: {"partition_id": 0, "num_partition": 1},
    DPX_SECOND: {"partition_id": 1, "num_partition": _NA},
    DPX_ONE_ROW_PER_PARTITION: {"partition_id": 0, "num_partition": 2},
    SPX: {"partition_id": 0, "num_partition": 1},
    NO_MODE: {"partition_id": 0, "num_partition": 1},
    SPX_NONZERO_ID: {"partition_id": 1, "num_partition": 1},
    NO_IDS: {"partition_id": _NA, "num_partition": 1},
    NO_USAGE: {"partition_id": 0, "num_partition": _NA},
    NO_USAGE_PARTITION: {"partition_id": 1, "num_partition": _NA},
    DPX_FIRST_UNREADABLE_TABLE: {"partition_id": 0, "num_partition": 1},
    UNREADABLE_MODE: {"partition_id": 0, "num_partition": 1},
    DPX_FIRST_NO_TABLE: {"partition_id": 0, "num_partition": 1},
    SPX_UNREADABLE_TABLE: {"partition_id": 0, "num_partition": 1},
}
# amdsmi_get_gpu_kfd_info(), where the default view finds the partition ID; it fails
# for a processor without one.
_KFD_INFO = {
    handle: {"current_partition_id": info["partition_id"]}
    for handle, info in _PARTITION_INFO.items()
    if info["partition_id"] != _NA
}


def _lookup(table):
    # A fresh copy per call, as from the library: the CLI formats results in place. An
    # exception in the table is what the call raises.
    def call(handle, *_args):
        if handle not in table:
            raise _LibraryError()
        if isinstance(table[handle], Exception):
            raise table[handle]
        return copy.deepcopy(table[handle])

    return call


def _logged(call, calls):
    """``call``, noting in ``calls`` each processor it is asked about."""

    def logged_call(handle, *args):
        calls.append(handle)
        return call(handle, *args)

    return logged_call


def _deprecated(call):
    """``call``, with the DeprecationWarning that the library's deprecated getters raise."""

    def deprecated_call(handle, *args):
        warnings.warn("deprecated getter", DeprecationWarning, stacklevel=2)
        return call(handle, *args)

    return deprecated_call


def _accelerator_partition_profile(handle):
    if handle not in _MODES:
        raise _LibraryError()
    return {"partition_profile": {"profile_type": _MODES[handle]}}


def _fake_amdsmi(activity):
    """The ``amdsmi`` package, with ``activity`` as the library's per-processor activity.

    Its interface's ``activity_calls``, ``partition_metrics_calls`` and ``mode_calls`` list
    the processors amdsmi_get_gpu_activity(), amdsmi_get_gpu_partition_metrics_info() and
    amdsmi_get_gpu_compute_partition() are asked about.
    """

    def na_gpu_metrics():
        return {key: _NA for key in _gpu_metrics(0)}

    activity_calls = []
    partition_metrics_calls = []
    mode_calls = []
    interface = fake_module(
        "amdsmi.amdsmi_interface",
        AMDSMI_MAX_RAIL_INDEX=7,
        amdsmi_get_gpu_metrics_info=_lookup(_GPU_METRICS),
        _NA_amdsmi_get_gpu_metrics_info=na_gpu_metrics,
        # An unmapped version: unsupported-field filtering suppresses nothing.
        amdsmi_get_gpu_metrics_header_info=lambda _handle: {},
        amdsmi_get_gpu_partition_metrics_info=_logged(
            _lookup(_PARTITION_METRICS), partition_metrics_calls
        ),
        amdsmi_get_gpu_accelerator_partition_profile=_accelerator_partition_profile,
        amdsmi_get_gpu_compute_partition=_deprecated(_logged(_lookup(_MODES), mode_calls)),
        amdsmi_get_gpu_kfd_info=_lookup(_KFD_INFO),
        amdsmi_get_gpu_activity=_logged(_lookup(activity), activity_calls),
        amdsmi_get_vcn_busy_percent=_lookup({}),
        amdsmi_get_gpu_perf_level=_lookup({}),
        amdsmi_wrapper=types.SimpleNamespace(AMDSMI_STATUS_NOT_SUPPORTED=_NOT_SUPPORTED),
        activity_calls=activity_calls,
        partition_metrics_calls=partition_metrics_calls,
        mode_calls=mode_calls,
    )
    exception = fake_module(
        "amdsmi.amdsmi_exception",
        AmdSmiException=_LibraryError,
        AmdSmiLibraryException=_LibraryError,
    )
    return {
        "amdsmi": fake_module("amdsmi", amdsmi_interface=interface, amdsmi_exception=exception),
        "amdsmi.amdsmi_interface": interface,
        "amdsmi.amdsmi_exception": exception,
    }


def _real_split_rule(modules):
    """``AMDSMIHelpers.is_split_compute_partition`` of the CLI under test, on ``modules``.

    Importing amdsmi_helpers needs the whole CLI import chain, so the one method is
    compiled from its source with the stubbed library.
    """
    helpers_path = os.path.join(_CLI_DIR, "amdsmi_helpers.py")
    with open(helpers_path, encoding="utf-8") as source:
        tree = ast.parse(source.read())
    helpers_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AMDSMIHelpers"
    )
    method = next(
        node
        for node in helpers_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "is_split_compute_partition"
    )
    namespace = {
        "amdsmi_interface": modules["amdsmi.amdsmi_interface"],
        "amdsmi_exception": modules["amdsmi.amdsmi_exception"],
        "warnings": warnings,
    }
    tree.body = [method]
    exec(compile(tree, helpers_path, "exec"), namespace)
    return namespace["is_split_compute_partition"]


class _MetricLogger:
    """Keeps the ``values`` that ``metric_gpu`` stores, in output format ``fmt``."""

    def __init__(self, fmt="human"):
        self.fmt = fmt
        self.values = None
        self.store_gpu_json_output = []

    def is_json_format(self):
        return self.fmt == "json"

    def is_csv_format(self):
        return self.fmt == "csv"

    def is_human_readable_format(self):
        return self.fmt == "human"

    def store_output(self, _gpu, key, value):
        if key == "values":
            self.values = value

    def print_output(self, *_args, **_kwargs):
        pass


class _Helpers:
    """Baremetal Linux helpers for the commands under test, with the CLI's split rule."""

    def __init__(self, split_rule):
        self.is_split_compute_partition = functools.partial(split_rule, self)

    def is_hypervisor(self):
        return False

    def is_windows(self):
        return False

    baremetal = True

    def is_baremetal(self):
        return self.baremetal

    def is_linux(self):
        return True

    def is_virtual_os(self):
        return False

    def check_required_groups(self):
        pass

    def get_gpu_id_from_device_handle(self, _handle):
        return 0

    def os_info(self):
        return "mock-os"

    def _get_metric_version_and_partition_info(self, _metrics, _is_partition, _gpu_id, handle):
        return dict(_PARTITION_INFO[handle], metric_version=_NA, num_xcp=_NA)


def _metric_args(handle, **overrides):
    """``amd-smi metric --usage`` for one processor. ``partition=None``: no --partition option,
    as off bare metal Linux."""
    args = dict(gpu=handle, watch=False, watch_time=None, iterations=None, loglevel="INFO")
    args.update(dict.fromkeys(("power", "clock", "temperature", "voltage", "pcie"), False))
    args.update(dict.fromkeys(("ecc", "ecc_blocks", "base_board", "gpu_board"), False))
    args.update(dict.fromkeys(("mem_usage", "fan", "voltage_curve", "overdrive"), False))
    args.update(dict.fromkeys(("perf_level", "xgmi_err", "energy", "throttle"), False))
    args.update(usage=True, partition=False)
    args.update(overrides)
    if args["partition"] is None:
        del args["partition"]
    return argparse.Namespace(**args)


def _metric_values(metric_module, split_rule, handle, fmt="human", baremetal=True, **overrides):
    """The values ``amd-smi metric`` stores for ``handle``. No warning may reach the user."""
    commands = object.__new__(metric_module.MetricCommands)
    commands.logger = _MetricLogger(fmt)
    commands.helpers = _Helpers(split_rule)
    commands.helpers.baremetal = baremetal
    commands.group_check_printed = True
    commands.device_handles = []
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        commands.metric_gpu(_metric_args(handle, **overrides))
    if shown:
        raise AssertionError(f"warnings shown: {[str(warning.message) for warning in shown]}")
    return commands.logger.values


def _usage_of(metric_module, split_rule, handle, fmt="human", **overrides):
    return _metric_values(metric_module, split_rule, handle, fmt, **overrides)["usage"]


def _json(*values):
    """A busy row as the JSON output holds it."""
    return [_NA if value == _NA else {"value": value, "unit": "%"} for value in _row(*values)]


class TestMetricUsageOfAComputePartition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not METRIC_PATH or not os.path.isfile(METRIC_PATH):
            raise unittest.SkipTest(f"metric.py not found (looked in {_CLI_DIR or amdsmi_path})")
        modules = _fake_amdsmi(_ACTIVITY)
        cls.interface = modules["amdsmi.amdsmi_interface"]
        cls.split_rule = staticmethod(_real_split_rule(modules))
        stub_modules(cls, modules)
        cls.metric = load_cli_module("metric_under_test_partition", METRIC_PATH, _CLI_DIR)

    def test_a_partition_without_gpu_metrics_lists_its_own_engines(self):
        usage = _usage_of(self.metric, self.split_rule, DPX_SECOND)

        self.assertEqual(usage["gfx_activity"], "100 %")
        self.assertEqual(usage["umc_activity"], _NA)
        self.assertEqual(usage["gfx_busy_inst"], {"xcp_0": _shown(100, 100, 100)})
        self.assertEqual(usage["jpeg_busy"], {"xcp_0": _shown(2, 2)})
        self.assertEqual(usage["vcn_busy"], {"xcp_0": _shown(4)})

    def test_only_a_split_gpu_takes_the_busy_rows_from_its_partition_metrics(self):
        # The first partition lists its own XCCs and engines whatever the gpu_metrics
        # layout: neither the sibling's nor the whole GPU's. SPX, also at a nonzero
        # partition ID, or no mode at partition ID 0 or none, keeps the gpu_metrics rows.
        own = {"gfx_busy_inst": _shown(0, 0, 0), "jpeg_busy": _shown(1, 1), "vcn_busy": _shown(3)}
        whole = {
            "gfx_busy_inst": _shown(40, 60, 80, 100),
            "jpeg_busy": _shown(5, 6),
            "vcn_busy": _shown(7, 8),
        }
        for handle, expected in (
            (DPX_FIRST, own),
            (DPX_ONE_ROW_PER_PARTITION, own),
            (SPX, whole),
            (NO_MODE, whole),
            (SPX_NONZERO_ID, whole),
            (NO_IDS, whole),
        ):
            with self.subTest(handle=handle):
                usage = _usage_of(self.metric, self.split_rule, handle)
                for key, row in expected.items():
                    self.assertEqual(usage[key], {"xcp_0": row}, key)
        # The split rule read the mode through the deprecated getter, without showing its
        # warning (_metric_values fails on any warning shown).
        self.assertIn(DPX_FIRST, self.interface.mode_calls)

    def test_json_and_csv_list_the_partitions_own_values(self):
        for handle, gfx_activity, gfx, jpeg, vcn in (
            (DPX_FIRST, 0, (0, 0, 0), (1, 1), (3,)),
            (DPX_SECOND, 100, (100, 100, 100), (2, 2), (4,)),
        ):
            with self.subTest(handle=handle, fmt="json"):
                usage = _usage_of(self.metric, self.split_rule, handle, "json")
                self.assertEqual(usage["gfx_activity"], {"value": gfx_activity, "unit": "%"})
                self.assertEqual(usage["gfx_busy_inst"], {"xcp_0": _json(*gfx)})
                self.assertEqual(usage["jpeg_busy"], {"xcp_0": _json(*jpeg)})
                self.assertEqual(usage["vcn_busy"], {"xcp_0": _json(*vcn)})
            with self.subTest(handle=handle, fmt="csv"):
                usage = _usage_of(self.metric, self.split_rule, handle, "csv")
                self.assertEqual(usage["gfx_activity"], gfx_activity)
                self.assertEqual(usage["gfx_busy_inst"], {"xcp_0": _row(*gfx)})
                self.assertEqual(usage["jpeg_busy"], {"xcp_0": _row(*jpeg)})
                self.assertEqual(usage["vcn_busy"], {"xcp_0": _row(*vcn)})

    def test_partition_option_lists_every_row_of_the_partition_metrics(self):
        # With --partition the busy rows are those of the partition metrics under their own
        # indexes, on a split GPU or not; GFX_ACTIVITY is the library's value.
        for handle, gfx_activity, gfx in (
            (DPX_FIRST, "0 %", (0, 0, 0)),
            (DPX_SECOND, "100 %", (100, 100, 100)),
            (SPX, "33 %", (99, 99, 99, 99)),
        ):
            with self.subTest(handle=handle):
                usage = _usage_of(self.metric, self.split_rule, handle, partition=True)
                self.assertEqual(usage["gfx_activity"], gfx_activity)
                rows = {"xcp_0": _shown(*gfx)}
                rows.update({f"xcp_{index}": _shown() for index in range(1, 8)})
                self.assertEqual(usage["gfx_busy_inst"], rows)

    def test_the_partition_metrics_are_read_once_and_only_where_used(self):
        for handle, options, reads in (
            (DPX_FIRST, {}, [DPX_FIRST]),
            (DPX_FIRST, {"partition": True}, [DPX_FIRST]),
            (SPX, {"partition": True}, [SPX]),
            # A GPU that is not split, a section that does not use them, and a platform
            # without --partition.
            (SPX, {}, []),
            (DPX_FIRST, {"usage": False, "perf_level": True}, []),
            (DPX_FIRST, {"baremetal": False, "partition": None}, []),
        ):
            with self.subTest(handle=handle, options=options):
                del self.interface.partition_metrics_calls[:]
                _metric_values(self.metric, self.split_rule, handle, **options)
                self.assertEqual(self.interface.partition_metrics_calls, reads)

    def test_partition_metrics_that_cannot_be_read_leave_the_busy_rows_not_available(self):
        # On a split GPU, with --partition or without, as the library leaves the GFX activity
        # N/A: not the whole GPU's rows.
        for partition in (False, True):
            with self.subTest(partition=partition):
                usage = _usage_of(
                    self.metric, self.split_rule, DPX_FIRST_UNREADABLE_TABLE, partition=partition
                )
                self.assertEqual(usage["gfx_activity"], _NA)
                self.assertEqual(usage["umc_activity"], "7 %")
                for key in ("gfx_busy_inst", "jpeg_busy", "vcn_busy"):
                    self.assertEqual(usage[key], _NA, key)

        # A driver without partition metrics keeps the whole GPU's rows, and so does a GPU in
        # SPX whose partition metrics cannot be read.
        whole_gpu_rows = (
            (DPX_FIRST_NO_TABLE, {}, (0, 0, 0, 100, 100, 100)),
            (SPX_UNREADABLE_TABLE, {"partition": True}, (40, 60, 80, 100)),
        )
        for handle, options, gfx in whole_gpu_rows:
            with self.subTest(handle=handle):
                usage = _usage_of(self.metric, self.split_rule, handle, **options)
                self.assertEqual(usage["gfx_busy_inst"], {"xcp_0": _shown(*gfx)})


class TestMetricUsageWithoutActivity(unittest.TestCase):
    """The library reports no activity, as on a partition before it could."""

    @classmethod
    def setUpClass(cls):
        if not METRIC_PATH or not os.path.isfile(METRIC_PATH):
            raise unittest.SkipTest(f"metric.py not found (looked in {_CLI_DIR or amdsmi_path})")
        modules = _fake_amdsmi({})
        cls.split_rule = staticmethod(_real_split_rule(modules))
        stub_modules(cls, modules)
        cls.metric = load_cli_module("metric_under_test_no_activity", METRIC_PATH, _CLI_DIR)

    def test_a_failed_activity_read_keeps_the_other_usage_values(self):
        usage = _usage_of(self.metric, self.split_rule, DPX_SECOND)

        self.assertIsInstance(usage, dict)
        self.assertEqual(usage["gfx_activity"], _NA)
        self.assertEqual(usage["gfx_busy_inst"], {"xcp_0": _shown(100, 100, 100)})
        # Without any reading, the section is N/A as a whole.
        for handle in (NO_USAGE, NO_USAGE_PARTITION):
            with self.subTest(handle=handle):
                self.assertEqual(_usage_of(self.metric, self.split_rule, handle), _NA)


class TestMonitorGfxOfAComputePartition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MONITOR_PATH or not os.path.isfile(MONITOR_PATH):
            raise unittest.SkipTest(f"monitor.py not found (looked in {_CLI_DIR or amdsmi_path})")
        cls.activity = dict(_ACTIVITY)
        modules = _fake_amdsmi(cls.activity)
        cls.activity_calls = modules["amdsmi.amdsmi_interface"].activity_calls
        cls.split_rule = staticmethod(_real_split_rule(modules))
        helpers_module = types.ModuleType("amdsmi_helpers")
        helpers_module.AMDSMIHelpers = _Helpers
        stub_modules(cls, {**modules, "amdsmi_helpers": helpers_module})
        cls.logger_module = load_cli_module("logger_under_test_partition", LOGGER_PATH)
        cls.monitor = load_cli_module("monitor_under_test_partition", MONITOR_PATH)

    def _gfx_column(self, handle):
        """The GFX% value that ``amd-smi monitor --gfx`` prints for ``handle``."""
        helpers = _Helpers(self.split_rule)
        commands = object.__new__(self.monitor.MonitorCommands)
        commands.helpers = helpers
        commands.logger = self.logger_module.AMDSMILogger(helpers=helpers)
        commands.group_check_printed = True
        commands.device_handles = []
        args = argparse.Namespace(gpu=handle, watch=False, watch_time=None, iterations=None)
        flags = "power_usage temperature base_board_temps gpu_board_temps mem encoder decoder"
        vars(args).update(dict.fromkeys((flags + " ecc vram_usage pcie violation").split(), False))
        args.gfx, args.process, args.loglevel = True, False, "INFO"

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), warnings.catch_warnings(record=True) as shown:
            warnings.simplefilter("always")
            commands.monitor(args)
        self.assertEqual([str(warning.message) for warning in shown], [])
        header, row = stdout.getvalue().splitlines()
        self.assertEqual(header.split()[-1], "GFX%")
        cells = row.split()
        return cells[-1] if cells[-1] == _NA else " ".join(cells[-2:])

    def test_gfx_is_the_partitions_own_activity(self):
        # The library's value for each partition of a split GPU: the first, split by its
        # mode, whose gpu_metrics say 50 for the whole GPU, and the second, split by its
        # partition ID as it has no mode, whose gpu_metrics cannot be read.
        for handle, expected in ((DPX_FIRST, "0 %"), (DPX_SECOND, "100 %")):
            with self.subTest(handle=handle):
                self.assertEqual(self._gfx_column(handle), expected)

        # When the library reports no activity, the gpu_metrics value stays.
        del self.activity[DPX_FIRST]
        self.addCleanup(self.activity.update, {DPX_FIRST: _ACTIVITY[DPX_FIRST]})
        self.assertEqual(self._gfx_column(DPX_FIRST), "50 %")

    def test_gfx_of_a_gpu_that_is_not_split_is_its_gpu_metrics_value(self):
        # The gpu_metrics value read for the other columns, without asking the library
        # for a later sample.
        for handle in (SPX, NO_MODE, SPX_NONZERO_ID, NO_IDS):
            with self.subTest(handle=handle):
                del self.activity_calls[:]
                self.assertEqual(self._gfx_column(handle), "70 %")
                self.assertEqual(self.activity_calls, [])

    def test_gfx_of_a_gpu_whose_mode_cannot_be_read_is_the_librarys(self):
        # The GPU may be split, so the library is asked, and it reports N/A rather than the
        # whole GPU's value.
        del self.activity_calls[:]
        self.assertEqual(self._gfx_column(UNREADABLE_MODE), _NA)
        self.assertEqual(self.activity_calls, [UNREADABLE_MODE])


class TestDefaultViewGfxOfAComputePartition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DEFAULT_PATH or not os.path.isfile(DEFAULT_PATH):
            raise unittest.SkipTest(f"default.py not found (looked in {_CLI_DIR or amdsmi_path})")
        cls.activity = dict(_ACTIVITY)
        modules = _fake_amdsmi(cls.activity)
        interface = modules["amdsmi.amdsmi_interface"]
        cls.activity_calls = interface.activity_calls
        cls.split_rule = staticmethod(_real_split_rule(modules))
        interface.amdsmi_get_rocm_version = lambda: (True, "10.4.0")
        # The rest of the view reads nothing.
        for name in (
            "amdsmi_get_fw_info",
            "amdsmi_get_gpu_vbios_info",
            "amdsmi_get_gpu_memory_partition",
            "amdsmi_get_gpu_asic_info",
            "amdsmi_get_gpu_device_bdf",
            "amdsmi_get_gpu_enumeration_info",
            "amdsmi_get_power_cap_info",
            "amdsmi_get_gpu_memory_usage",
            "amdsmi_get_gpu_memory_total",
            "amdsmi_get_gpu_total_ecc_count",
            "amdsmi_get_gpu_fan_speed",
            "amdsmi_get_gpu_fan_speed_max",
            "amdsmi_get_gpu_process_list",
        ):
            setattr(interface, name, _lookup({}))
        cls.interface = interface
        helpers_module = types.ModuleType("amdsmi_helpers")
        helpers_module.AMDSMIHelpers = type("AMDSMIHelpers", (), {})
        stub_modules(cls, {**modules, "amdsmi_helpers": helpers_module, **generated_version_stub()})
        cls.default = load_cli_module("default_under_test_partition", DEFAULT_PATH, _CLI_DIR)

    def _gfx_util(self, handle):
        """The GPU utilization that the default ``amd-smi`` view shows for ``handle``."""
        self.interface.amdsmi_get_processor_handles = lambda: [handle]

        class _Logger:
            def is_json_format(self):
                return True

            def is_csv_format(self):
                return False

            def print_output(self):
                pass

        commands = object.__new__(self.default.DefaultCommands)
        commands.logger = _Logger()
        commands.helpers = types.SimpleNamespace(
            is_amdgpu_initialized=lambda: True,
            get_gpu_driver_info=_lookup({}),
            get_gpu_id_from_device_handle=lambda _handle: 0,
            get_apu_memory_type_and_name=lambda _handle, _gpu_id: (0, "VRAM"),
            is_split_compute_partition=functools.partial(self.split_rule, None),
        )
        commands.group_check_printed = True
        with warnings.catch_warnings(record=True) as shown:
            warnings.simplefilter("always")
            commands.default(types.SimpleNamespace())
        self.assertEqual([str(warning.message) for warning in shown], [])
        return commands.logger.output["gpu_info_list"][0]["gfx_util"]

    def test_gpu_util_is_the_partitions_own_activity(self):
        # The library's value for each partition of a split GPU: the first, split by its
        # mode, whose gpu_metrics say 50 for the whole GPU, and the second, split by its
        # partition ID as it has no mode, whose gpu_metrics cannot be read.
        for handle, expected in ((DPX_FIRST, 0), (DPX_SECOND, 100)):
            with self.subTest(handle=handle):
                self.assertEqual(self._gfx_util(handle), expected)

        # When the library reports no activity, the gpu_metrics value stays.
        del self.activity[DPX_FIRST]
        self.addCleanup(self.activity.update, {DPX_FIRST: _ACTIVITY[DPX_FIRST]})
        self.assertEqual(self._gfx_util(DPX_FIRST), 50)

    def test_gpu_util_of_a_gpu_that_is_not_split_is_its_gpu_metrics_value(self):
        # The gpu_metrics value read for the other columns, without asking the library
        # for a later sample.
        for handle in (SPX, NO_MODE, SPX_NONZERO_ID, NO_IDS):
            with self.subTest(handle=handle):
                del self.activity_calls[:]
                self.assertEqual(self._gfx_util(handle), 70)
                self.assertEqual(self.activity_calls, [])

    def test_gpu_util_of_a_gpu_whose_mode_cannot_be_read_is_the_librarys(self):
        # The GPU may be split, so the library is asked, and it reports N/A rather than the
        # whole GPU's value.
        del self.activity_calls[:]
        self.assertEqual(self._gfx_util(UNREADABLE_MODE), _NA)
        self.assertEqual(self.activity_calls, [UNREADABLE_MODE])
