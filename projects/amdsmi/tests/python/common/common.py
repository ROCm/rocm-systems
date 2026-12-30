#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Core shared infrastructure for the AMD SMI Python test suite.

Owns three responsibilities:
  * amdsmi module discovery -- resolves the install via
    AMDSMI_PATH -> ROCM_HOME -> ROCM_PATH -> /opt/rocm, inserts it on
    sys.path, and guards against a shadowing site-packages copy
    (see ROCM-1552 / PR #6359).
  * the ``Common`` helper base -- enum tables, ``Test_API_*`` drivers,
    ``expect_status``/``status_sweep`` and the legacy ``check_ret``, held as
    ``self.common`` by the API tests (intentionally NOT a unittest.TestCase).
  * the unittest runner machinery -- ``run_test_dir``,
    ``GTestSummaryRunner``, verbosity/-k/-l parsing and the help/legend
    printers used by the three top-level runners.

Imported by every functional/unit leaf test and by all three runners
(integration_test.py, cli_unit_test.py, unit_tests.py).
"""

import collections
import contextlib
import fnmatch
import importlib.util
import inspect
import io
import json
import operator
import os
import pathlib
import sys
import time
import types
import unittest
from unittest import mock


def cli_search_order(start_dir):
    """Return source-tree and installed CLI directories to search."""
    candidates = [parent / "amdsmi_cli" for parent in pathlib.Path(start_dir).resolve().parents]
    candidates.append(pathlib.Path(amdsmi_path).resolve().parent.parent / "libexec" / "amdsmi_cli")
    return [str(candidate) for candidate in candidates]


def find_cli_dir(*candidates):
    """Return the first candidate containing the CLI logger and subcommands."""
    for candidate in candidates:
        candidate = os.fspath(candidate)
        if os.path.isfile(os.path.join(candidate, "amdsmi_logger.py")) and os.path.isdir(
            os.path.join(candidate, "subcommands")
        ):
            return candidate
    return ""


def fake_module(name, **attributes):
    """Create a module stub with the supplied attributes."""
    module = types.ModuleType(name)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    return module


def stub_modules(test_case, modules):
    """Temporarily install module stubs for a test class."""
    patcher = mock.patch.dict(sys.modules, modules)
    patcher.start()
    test_case.addClassCleanup(patcher.stop)


def _print_path_remediation(script, file):
    """Print the shared 'fix with one of:' remediation block.

    Used by both print_amdsmi_path_help() (-h context) and print_shadow_error()
    (import-error context) to avoid duplicating the step list.
    """
    print(
        "\t 1. Run the tests from the installed amd-smi-lib-tests package location (RECOMMENDED):\n"
        f"\t\t `sudo $ROCM_PATH/share/amd_smi/tests/python_unittest/{script} -v`\n"
        f"\t\t e.g. `sudo /opt/rocm/share/amd_smi/tests/python_unittest/{script} -v`\n\n"
        "\t 2. Set AMDSMI_PATH to point at the correct build:\n"
        "\t\t `export AMDSMI_PATH=$ROCM_PATH/share/amd_smi`\n\n"
        "\t 3. Reinstall the correct amd-smi-lib package (removes the stale Python package too):\n"
        "\t\t `sudo apt remove amd-smi-lib && sudo apt install amd-smi-lib`\n"
        "\t\t or, if amd-smi was installed directly via pip:\n"
        "\t\t `sudo pip uninstall amdsmi`",
        file=file,
    )


def print_amdsmi_path_help(file=sys.stdout):
    """Print env-var documentation, path remediation guidance, and usage examples for -h output."""
    _script = os.path.basename(sys.argv[0]) or "<script>"
    print("\nAdditional options:", file=file)
    print("  -l, --list           List all available tests and exit", file=file)
    print("  -x, --exclude PAT    Skip tests whose id contains PAT (inverse of -k)", file=file)
    print(file=file)
    print("Environment variables:", file=file)
    print("  AMDSMI_PATH   Path to amd_smi share dir (overrides ROCM_HOME/ROCM_PATH)", file=file)
    print("  ROCM_HOME     ROCm install root, used when AMDSMI_PATH is unset", file=file)
    print("  ROCM_PATH     Fallback ROCm install root (default: /opt/rocm)", file=file)
    print(file=file)
    print("If amd-smi loads from the wrong path, fix with one of:", file=file)
    _print_path_remediation(_script, file)
    _full = "sudo " + (sys.argv[0] or _script)
    _base = sys.argv[0] or _script
    _cmds = [
        (_base + " -l", "list all available tests"),
        (_full + " -v", "run all tests, verbose with print statements (RECOMMENDED)"),
        (_full + ' -k "test_name" -v', "run only tests matching substring"),
        (_full + " -x performance -v", "run everything except the performance tests"),
        (_full + " -q", "run all tests, quiet with no print statements"),
    ]
    _w = max(len(cmd) for cmd, _ in _cmds) + 2
    print(file=file)
    print("Examples:", file=file)
    for cmd, desc in _cmds:
        print(f"  {cmd:<{_w}} - {desc}", file=file)


def print_shadow_error(script, loaded_from, expected_path, file=sys.stderr):
    """Print an actionable error when amdsmi was loaded from the wrong path.

    Prints an ERROR header identifying the unexpected source, the shadowing
    diagnosis, the shared remediation steps, and a pointer to -h for more details.
    """
    print(
        f"ERROR: amdsmi loaded from '{loaded_from}' instead of expected path '{expected_path}'.",
        file=file,
    )
    print("A system-installed amdsmi package is shadowing the test target.", file=file)
    print("Fix with one of:", file=file)
    _print_path_remediation(script, file)
    print(f"\nRefer to `{script} -h` for more details.", file=file)


def find_cli_dir(*start_dirs):
    """Return the amd-smi CLI dir (the one holding amdsmi_cli_exceptions.py), or None.

    Walks up from each start dir, checking the installed (``libexec/amdsmi_cli``)
    and source (``amdsmi_cli``) layouts, and returns the first hit -- so argument
    order *is* priority. Callers should not hand-order the start dirs; spread
    ``cli_search_order()`` instead, which encodes the install-vs-source rule in
    one place. Callers skip the suite when the result is None.
    """
    sentinel = "amdsmi_cli_exceptions.py"
    for start in start_dirs:
        if not start:
            continue
        # abspath rather than Path.resolve(): a symlinked ROCm root
        # (/opt/rocm -> /opt/rocm-x.y.z) must stay as the caller spelled it.
        start_path = pathlib.Path(os.path.abspath(start))
        for directory in (start_path, *start_path.parents):
            for rel in (("libexec", "amdsmi_cli"), ("amdsmi_cli",)):
                candidate = directory.joinpath(*rel)
                if (candidate / sentinel).is_file():
                    return str(candidate)
    return None


def cli_search_order(source_dir, prefer_install=False):
    """Return ``find_cli_dir`` start dirs, install-first only when one was asked for.

    Spread it: ``find_cli_dir(*cli_search_order(_THIS_DIR))``. The priority flips
    on whether the caller pinned an install:

      * AMDSMI_PATH / ROCM_HOME / ROCM_PATH set -- that install wins, so a run
        pinned to an install exercises *its* CLI rather than whatever source tree
        the test file happens to live in. Pointing AMDSMI_PATH at a build tree
        still selects the source CLI, because find_cli_dir() walks up out of the
        build dir and finds ``amdsmi_cli`` in the checkout.
      * nothing set -- the source tree wins. Otherwise a checkout silently tests
        /opt/rocm: a stale install imports fine, so an ImportError guard never
        trips, and the suite either errors on missing attributes or passes while
        exercising code that is not the one under review.

    ``prefer_install`` forces install-first even with nothing set. It is for
    black-box callers that import CLI modules only to describe a binary they
    spawn out of the install tree; white-box callers importing the code under
    test want the default.
    """
    if prefer_install or amdsmi_path_is_explicit:
        return (amdsmi_path, source_dir)
    return (source_dir, amdsmi_path)


def amdsmi_interface_path(start_file: str) -> pathlib.Path:
    """Return the ``amdsmi_interface.py`` source for tests that parse it as text.

    A checkout carries it in ``py-interface/``; an install ships it inside the ``amdsmi``
    package under ``share/amd_smi`` and has no ``py-interface`` directory. Priority follows
    ``cli_search_order()``: a pinned install wins, otherwise the checkout does.
    """
    checkout = [
        parent / "py-interface" / "amdsmi_interface.py"
        for parent in pathlib.Path(start_file).resolve().parents
    ]
    installed = [pathlib.Path(amdsmi_path) / "amdsmi" / "amdsmi_interface.py"]
    candidates = installed + checkout if amdsmi_path_is_explicit else checkout + installed
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = "\n  ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"amdsmi_interface.py not found; searched:\n  {searched}")


def generated_version_stub(version="0.0.0+source"):
    """Stub entry for the CLI's ``_version``, or empty when the real one resolves.

    ``_version.py`` is generated by CMake from ``_version.py.in``, so a source
    checkout carries only the template and any CLI module doing
    ``from _version import __version__`` fails to import. Merge the result into a
    stub mapping, or into ``sys.modules`` directly -- it is empty whenever the
    real module is importable, so it never shadows a build. No test reads it.
    """
    # find_spec raises ValueError on a sys.modules entry with no __spec__, which an
    # earlier module's import-time stub leaves behind until its tearDownModule runs.
    if "_version" in sys.modules or importlib.util.find_spec("_version") is not None:
        return {}
    return {"_version": fake_module("_version", __version__=version)}


def load_cli_module(name, path, sys_path_dir=None):
    """Import the CLI file at *path* as module *name*, or skip the test.

    Skipping is the point: the module-level ``*_PATH`` constants are None when
    find_cli_dir() came up empty, and ``os.path.isfile(None)`` raises TypeError
    rather than returning False, so an unguarded loader reports a hard error on
    a machine that simply has no CLI installed.

    Pass *sys_path_dir* when the loaded file imports its CLI siblings by bare
    name, so those resolve to the real modules.
    """
    if not path or not os.path.isfile(path):
        raise unittest.SkipTest(f"amd-smi CLI file not available: {name} ({path})")
    if sys_path_dir and sys_path_dir not in sys.path:
        sys.path.insert(0, sys_path_dir)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise unittest.SkipTest(f"amd-smi CLI file is not loadable: {name} ({path})")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def add_class_cleanup(test_cls, func, *args):
    """Run ``func`` after ``test_cls`` finishes.

    Not ``addClassCleanup`` (3.8+, and Debian 10 ships 3.7). This runs off
    ``tearDownClass``, which unittest skips when ``setUpClass`` raises, so a
    class that dies mid-setup leaves its cleanups unrun.
    """
    # Own the list rather than inherit a base class's, so subclasses do not share.
    cleanups = test_cls.__dict__.get("_pending_class_cleanups")
    if cleanups is None:
        cleanups = test_cls._pending_class_cleanups = []
        previous = test_cls.tearDownClass.__func__

        def _run_class_cleanups(cls):
            try:
                previous(cls)
            finally:
                while cleanups:  # last registered runs first, as addClassCleanup does
                    cleanup, cleanup_args = cleanups.pop()
                    cleanup(*cleanup_args)

        test_cls.tearDownClass = classmethod(_run_class_cleanups)

    cleanups.append((func, args))


def fake_module(name, **attrs):
    """Module object carrying *attrs*, for stubbing an import a test cannot satisfy.

    setattr rather than direct assignment: a stub invents attributes the real
    module type does not declare, which a type checker flags on every line.
    Pass the result to ``stub_modules`` so it is restored afterwards.
    """
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def stub_modules_at_import(modules):
    """Replace ``sys.modules`` entries now; returns the callable that restores them.

    ``modules`` maps a module name to its replacement; a ``None`` value removes the
    name instead, so the next import re-resolves it. The caller owns the restore --
    drive it from ``tearDownModule`` when the stub has to exist before the module's
    own imports run (the CLI does ``from amdsmi_init import *`` at load, which is
    too early for ``setUpClass``). Prefer ``stub_modules`` when a class can own it.
    """
    saved = {name: sys.modules.get(name) for name in modules}

    def _restore():
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    for name, module in modules.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module
    return _restore


def stub_modules(test_cls, modules):
    """Replace ``sys.modules`` entries for the lifetime of ``test_cls``.

    Same contract as ``stub_modules_at_import``, with the restore tied to the class
    teardown instead of the caller. A stub that outlives its class corrupts every
    later test module in the same interpreter, which is what the runner's isolation
    guard reports as a leak.
    """
    add_class_cleanup(test_cls, stub_modules_at_import(modules))


# Provenance, not just the value: an explicit AMDSMI_PATH can name the same path
# as the default, and cli_search_order() has to tell those two apart.
_env_share = os.environ.get("AMDSMI_PATH")
_env_root = os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH")
amdsmi_path_is_explicit = bool(_env_share or _env_root)
amdsmi_path = _env_share or os.path.join(_env_root or "/opt/rocm", "share/amd_smi")
if not os.path.exists(amdsmi_path):
    raise FileNotFoundError(
        f'amdsmi path "{amdsmi_path}" does not exist. '
        "Set ROCM_HOME, ROCM_PATH, or AMDSMI_PATH to the correct install location."
    )
# The amdsmi Python module installs into the active interpreter's site-packages
# (the system DEB/RPM and the wheel both land there), so a plain "import amdsmi"
# resolves it.  Older / in-tree layouts instead stage the package directly under
# amdsmi_path; when that staged copy is present, put it first on sys.path so the
# tests exercise that build rather than a system-installed copy.
_staged_amdsmi = os.path.isfile(os.path.join(amdsmi_path, "amdsmi", "__init__.py"))
if _staged_amdsmi:
    sys.path.insert(0, amdsmi_path)
try:
    import amdsmi
except ImportError as e:
    raise ImportError(
        'Could not import the "amdsmi" module.  Install amd-smi-lib (or the '
        "amdsmi wheel), or set AMDSMI_PATH to a build tree that contains it."
    ) from e

# When a staged copy was expected under amdsmi_path, fail loudly if a
# system-installed package in dist-packages shadowed it instead.  A stale system
# install wins over sys.path.append() because dist-packages is already on
# sys.path at interpreter startup; the insert(0, ...) above prevents this when a
# staged copy exists, but error explicitly in case amdsmi was already cached in
# sys.modules.
#
# Example of how to trigger this error output (for test purposes):
# sudo AMDSMI_PATH=/tmp /opt/rocm/share/amd_smi/tests/python_unittest/cli_unit_test.py -v
if _staged_amdsmi:
    _amdsmi_file = getattr(amdsmi, "__file__", None) or ""
    if not os.path.realpath(_amdsmi_file).startswith(os.path.realpath(amdsmi_path) + os.sep):
        _script = os.path.basename(sys.argv[0]) or "unit_tests.py"
        print_shadow_error(_script, _amdsmi_file, amdsmi_path)
        # For direct test-script invocations use sys.exit so no Python traceback
        # clutters the remediation output.  For anything else (pytest, IDE runners,
        # ad-hoc imports) raise so the caller gets a clear error with location.
        _known_scripts = ("unit_tests.py", "integration_test.py", "cli_unit_test.py")
        _main_file = getattr(sys.modules.get("__main__"), "__file__", "") or ""
        if os.path.basename(_main_file) in _known_scripts:
            sys.exit(1)
        raise RuntimeError(
            f"amdsmi loaded from wrong path: '{_amdsmi_file}' (expected under '{amdsmi_path}')"
        )

#################################################
# Module level functions, not part of the class #
#################################################

# Canonical status-string sentinels, shared by the Common class and the
# standalone benchmark suites (single source of truth).
PASS = "AMDSMI_STATUS_SUCCESS"
FAIL = "AMDSMI_STATUS_INVAL"

# Status-code -> name map, derived once from the AmdSmiStatus enum so the table
# never drifts from the library. Shared by the Common class and the standalone
# performance benchmark suites (which intentionally do not inherit Common).
ERROR_MAP = {str(member.value): f"AMDSMI_STATUS_{member.name}" for member in amdsmi.AmdSmiStatus}

VERBOSITY_QUIET = 0  # -q / --quiet
VERBOSITY_NORMAL = 1  # default (dot-per-test)
VERBOSITY_VERBOSE = 2  # -v / --verbose (per-test result lines)


# CPU settings that CPU write tests change, in restore order. Each entry reads and
# writes one handle; amdsmi is looked up at call time so unit tests can patch it.
# supported(cpu) limits an entry to some CPUs; same(saved, now) defaults to ==.
CpuStateEntry = collections.namedtuple("CpuStateEntry", "name scope read restore supported same")
CpuStateEntry.__new__.__defaults__ = (None, None)


def _is_family_1ah_model_50h_5fh(cpu):
    return cpu is not None and cpu[0] == 0x1A and 0x50 <= cpu[1] <= 0x5F


def _same_pwr_efficiency_mode(saved, now):
    # util and ppt_limit only apply to modes 4 and 5.
    return saved == now if saved[0] in (4, 5) else saved[0] == now[0]


def _read_lclk_dpm_level(handle):
    level = amdsmi.amdsmi_get_cpu_socket_lclk_dpm_level(handle, 0)
    return (level["nbio_min_dpm_level"], level["nbio_max_dpm_level"])


CPU_STATE_ENTRIES = (
    # Other CPUs echo the request on read-back, which decodes as mode 0.
    CpuStateEntry(
        "pwr_efficiency_mode",
        "socket",
        lambda h: amdsmi.amdsmi_get_cpu_pwr_efficiency_mode(h),
        lambda h, v: amdsmi.amdsmi_set_cpu_pwr_efficiency_mode(h, *v),
        supported=_is_family_1ah_model_50h_5fh,
        same=_same_pwr_efficiency_mode,
    ),
    CpuStateEntry(
        "socket_power_cap",
        "socket",
        lambda h: amdsmi.amdsmi_get_cpu_socket_power_cap(h),
        lambda h, v: amdsmi.amdsmi_set_cpu_socket_power_cap(h, v),
    ),
    # NBIO 0 only: the tests write no other, and amd-smi cannot count NBIOs.
    CpuStateEntry(
        "lclk_dpm_level",
        "socket",
        _read_lclk_dpm_level,
        lambda h, v: amdsmi.amdsmi_set_cpu_socket_lclk_dpm_level(h, 0, *v),
    ),
    # Last, so per-core limits override any socket-wide boost limit.
    CpuStateEntry(
        "core_boostlimit",
        "core",
        lambda h: amdsmi.amdsmi_get_cpu_core_boostlimit(h),
        lambda h, v: amdsmi.amdsmi_set_cpu_core_boostlimit(h, v),
    ),
)


def build_type_lists():
    """Enum-derived test-parameter lists, each ``[(name, enum_value, expected)]``.

    Pure: built solely from the amdsmi enums/wrapper with no ``amdsmi_init`` or
    hardware access, so it is safe to call at import or test-discovery time.
    Shared by the ``Common`` class and the standalone performance benchmark
    suites (which intentionally avoid constructing ``Common`` to keep hardware
    init out of collection), so this enum-to-list logic lives in one place.
    """
    status_types = [
        (member.name, amdsmi.AmdSmiStatus(member.value), PASS) for member in amdsmi.AmdSmiStatus
    ]

    clk_types = []
    for member in amdsmi.AmdSmiClkType:
        cond = PASS
        if member.name in ["DCEF", "PCIE"]:
            cond = [PASS, FAIL]
        clk_types.append((member.name, amdsmi.AmdSmiClkType(member.value), cond))

    clk_limit_types = [
        (member.name, amdsmi.AmdSmiClkLimitType(member.value), PASS)
        for member in amdsmi.AmdSmiClkLimitType
    ]

    # amdsmi_get_cpu_current_io_bandwidth(handle, encoding: int, link_name: str) takes a
    # bandwidth-type int and a link-ID string (see amdsmi_interface). The valid values come
    # from the amdsmi_link_id_bw_type_t struct in amdsmi.h: link names P0-P4/G0-G7, and
    # bandwidth types 1 (Aggregate), 2 (Read), 4 (Write). For IO bandwidth only AGG (1) is
    # used; Read/Write (2/4) apply to XGMI bandwidth. Each tuple is
    # (link_name, bw_type, expected): the consumers pass element 0 as link_name and element
    # 1 as the encoding int. This mirrors the public interface contract rather than scraping
    # wrapper *_BW0 symbols (the old scrape passed the symbol name, e.g. "AGG_BW0", as
    # link_name, which is not a valid link ID).
    io_bw_agg_type = 1  # AGG: the bandwidth type used for IO bandwidth
    io_bw_encodings = [
        (link_name, io_bw_agg_type, PASS)
        for link_name in (
            "P0",
            "P1",
            "P2",
            "P3",
            "P4",
            "G0",
            "G1",
            "G2",
            "G3",
            "G4",
            "G5",
            "G6",
            "G7",
        )
    ]

    gpu_blocks = []
    for member in amdsmi.AmdSmiGpuBlock:
        cond = PASS
        if member.name in ["INVALID", "RESERVED"]:
            cond = FAIL
        gpu_blocks.append((member.name, amdsmi.AmdSmiGpuBlock(member.value), cond))

    memory_types = [
        (member.name, amdsmi.AmdSmiMemoryType(member.value), PASS)
        for member in amdsmi.AmdSmiMemoryType
    ]

    reg_types = [
        (member.name, amdsmi.AmdSmiRegType(member.value), PASS) for member in amdsmi.AmdSmiRegType
    ]

    voltage_metrics = [
        (member.name, amdsmi.AmdSmiVoltageMetric(member.value), PASS)
        for member in amdsmi.AmdSmiVoltageMetric
    ]

    voltage_types = []
    for member in amdsmi.AmdSmiVoltageType:
        cond = PASS
        if member.name in ["INVALID"]:
            cond = FAIL
        voltage_types.append((member.name, amdsmi.AmdSmiVoltageType(member.value), cond))

    link_types = []
    for member in amdsmi.AmdSmiLinkType:
        cond = PASS
        # NUMA and XNUMA only relate a NIC to a GPU, so the GPU nearest-search rejects them.
        if member.name in [
            "AMDSMI_LINK_TYPE_NOT_APPLICABLE",
            "AMDSMI_LINK_TYPE_UNKNOWN",
            "AMDSMI_LINK_TYPE_NUMA",
            "AMDSMI_LINK_TYPE_XNUMA",
        ]:
            cond = FAIL
        link_types.append((member.name, amdsmi.AmdSmiLinkType(member.value), cond))

    temperature_types = [
        (member.name, amdsmi.AmdSmiTemperatureType(member.value), PASS)
        for member in amdsmi.AmdSmiTemperatureType
    ]

    temperature_metrics = [
        (member.name, amdsmi.AmdSmiTemperatureMetric(member.value), PASS)
        for member in amdsmi.AmdSmiTemperatureMetric
    ]

    utilization_counter_types: list = [
        (member.name, amdsmi.AmdSmiUtilizationCounterType(member.value), PASS)
        for member in amdsmi.AmdSmiUtilizationCounterType
    ]
    # Negative test: integer 100 is out of range for AmdSmiUtilizationCounterType;
    # the API must reject it. Not a real enum member so must be added explicitly.
    utilization_counter_types.append(("UTILIZATION_COUNTER_BAD", 100, FAIL))

    event_groups = []
    for member in amdsmi.AmdSmiEventGroup:
        cond = PASS
        if member.name in ["GRP_INVALID"]:
            cond = FAIL
        event_groups.append((member.name, amdsmi.AmdSmiEventGroup(member.value), cond))

    event_types = [
        (member.name, amdsmi.AmdSmiEventType(member.value), PASS)
        for member in amdsmi.AmdSmiEventType
    ]

    counter_commands = [
        (member.name, amdsmi.AmdSmiCounterCommand(member.value), PASS)
        for member in amdsmi.AmdSmiCounterCommand
    ]

    compute_partition_types = []
    for member in amdsmi.AmdSmiComputePartitionType:
        cond = PASS
        if member.name in ["INVALID"]:
            cond = FAIL
        compute_partition_types.append(
            (member.name, amdsmi.AmdSmiComputePartitionType(member.value), cond)
        )

    memory_partition_types = []
    for member in amdsmi.AmdSmiMemoryPartitionType:
        cond = PASS
        if member.name in ["UNKNOWN"]:
            cond = FAIL
        elif member.name in ["NPS1", "NPS2", "NPS4", "NPS8"]:
            # Hardware-dependent for every mode:
            # - NOT_SUPPORTED: when the partition sysfs is absent (or write permissions denied)
            # - INVAL: when the driver rejects the mode
            # No asic supports NPS8.
            cond = [
                amdsmi.AmdSmiStatus.SUCCESS,
                amdsmi.AmdSmiStatus.INVAL,
                amdsmi.AmdSmiStatus.NOT_SUPPORTED,
            ]
        memory_partition_types.append(
            (member.name, amdsmi.AmdSmiMemoryPartitionType(member.value), cond)
        )

    accelerator_partition_mem_alloc_mode_types = []
    for member in amdsmi.AmdSmiAcceleratorPartitionMemAllocModeType:
        cond = PASS
        if member.name in ["INVALID"]:
            cond = FAIL
        accelerator_partition_mem_alloc_mode_types.append(
            (member.name, amdsmi.AmdSmiAcceleratorPartitionMemAllocModeType(member.value), cond)
        )

    freq_inds = []
    for member in amdsmi.AmdSmiFreqInd:
        cond = PASS
        if member.name in ["INVALID"]:
            cond = FAIL
        freq_inds.append((member.name, amdsmi.AmdSmiFreqInd(member.value), cond))

    power_profile_preset_masks = []
    for member in amdsmi.AmdSmiPowerProfilePresetMasks:
        cond = PASS
        if member.name in ["INVALID"]:
            # INVALID (0xFFFFFFFFFFFFFFFF) is intentionally tested with a specific expected
            # status rather than the generic FAIL (AMDSMI_STATUS_INVAL). The API returns
            # AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS for this sentinel, not AMDSMI_STATUS_INVAL.
            cond = "AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS"
        power_profile_preset_masks.append(
            (member.name, amdsmi.AmdSmiPowerProfilePresetMasks(member.value), cond)
        )

    processor_types = []
    for member in amdsmi.AmdSmiProcessorType:
        cond = PASS
        if member.name in ["UNKNOWN"]:
            cond = FAIL
        processor_types.append((member.name, amdsmi.AmdSmiProcessorType(member.value), cond))

    dev_perf_levels = []
    for member in amdsmi.AmdSmiDevPerfLevel:
        cond = PASS
        if member.name in ["UNKNOWN"]:
            cond = FAIL
        dev_perf_levels.append((member.name, amdsmi.AmdSmiDevPerfLevel(member.value), cond))

    return {
        "status_types": status_types,
        "clk_types": clk_types,
        "clk_limit_types": clk_limit_types,
        "io_bw_encodings": io_bw_encodings,
        "gpu_blocks": gpu_blocks,
        "memory_types": memory_types,
        "reg_types": reg_types,
        "voltage_metrics": voltage_metrics,
        "voltage_types": voltage_types,
        "link_types": link_types,
        "temperature_types": temperature_types,
        "temperature_metrics": temperature_metrics,
        "utilization_counter_types": utilization_counter_types,
        "event_groups": event_groups,
        "event_types": event_types,
        "counter_commands": counter_commands,
        "compute_partition_types": compute_partition_types,
        "memory_partition_types": memory_partition_types,
        "accelerator_partition_mem_alloc_mode_types": accelerator_partition_mem_alloc_mode_types,
        "freq_inds": freq_inds,
        "power_profile_preset_masks": power_profile_preset_masks,
        "processor_types": processor_types,
        "dev_perf_levels": dev_perf_levels,
    }


# Module-level views of the enum-derived parameter lists, computed once at import.
# They resolve natively (e.g. ``common.GPU_BLOCKS``) so the standalone benchmark
# suites can consume them directly instead of via dynamic ``setattr`` a type checker
# can't follow. Read-only test parameters, so sharing a single instance is safe.
_TYPE_LISTS = build_type_lists()
STATUS_TYPES = _TYPE_LISTS["status_types"]
CLK_TYPES = _TYPE_LISTS["clk_types"]
CLK_LIMIT_TYPES = _TYPE_LISTS["clk_limit_types"]
IO_BW_ENCODINGS = _TYPE_LISTS["io_bw_encodings"]
GPU_BLOCKS = _TYPE_LISTS["gpu_blocks"]
MEMORY_TYPES = _TYPE_LISTS["memory_types"]
REG_TYPES = _TYPE_LISTS["reg_types"]
VOLTAGE_METRICS = _TYPE_LISTS["voltage_metrics"]
VOLTAGE_TYPES = _TYPE_LISTS["voltage_types"]
LINK_TYPES = _TYPE_LISTS["link_types"]
TEMPERATURE_TYPES = _TYPE_LISTS["temperature_types"]
TEMPERATURE_METRICS = _TYPE_LISTS["temperature_metrics"]
UTILIZATION_COUNTER_TYPES = _TYPE_LISTS["utilization_counter_types"]
EVENT_GROUPS = _TYPE_LISTS["event_groups"]
EVENT_TYPES = _TYPE_LISTS["event_types"]
COUNTER_COMMANDS = _TYPE_LISTS["counter_commands"]
COMPUTE_PARTITION_TYPES = _TYPE_LISTS["compute_partition_types"]
MEMORY_PARTITION_TYPES = _TYPE_LISTS["memory_partition_types"]
ACCELERATOR_PARTITION_MEM_ALLOC_MODE_TYPES = _TYPE_LISTS[
    "accelerator_partition_mem_alloc_mode_types"
]
FREQ_INDS = _TYPE_LISTS["freq_inds"]
POWER_PROFILE_PRESET_MASKS = _TYPE_LISTS["power_profile_preset_masks"]
PROCESSOR_TYPES = _TYPE_LISTS["processor_types"]
DEV_PERF_LEVELS = _TYPE_LISTS["dev_perf_levels"]


def _parse_verbose(argv=None):
    """Resolve the verbosity selector from *argv* (defaults to ``sys.argv``).

    ``-q``/``--quiet`` -> QUIET; ``-v``/``-vv``/``--verbose`` -> VERBOSE;
    otherwise NORMAL.  Parsed once at import as the module-level ``verbose`` so
    every runner and test module shares a single source of truth instead of
    re-parsing ``sys.argv`` in each file.
    """
    argv = sys.argv if argv is None else argv
    if "-q" in argv or "--quiet" in argv:
        return VERBOSITY_QUIET
    if any(a in ("-v", "-vv", "--verbose") for a in argv):
        return VERBOSITY_VERBOSE
    return VERBOSITY_NORMAL


# Shared verbosity for the whole process (runners + the test modules they import).
verbose = _parse_verbose()


def _print_test_ids(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            _print_test_ids(test)
        else:
            # Print the full dotted test id (e.g. "cli.test_event.TestEvent.test_command")
            # so -l output matches the GTestSummaryRunner's per-test labels. Strip the
            # "__main__." prefix the same way so module-run and discover-run agree.
            #
            # The -l/--list output is the data the user asked for, so it goes to stdout
            # (lets `... -l | grep xgmi` work without 2>&1).  Test-run chatter (legend,
            # progress, summary, errors, help) stays on stderr.
            test_id = test.id()
            if test_id.startswith("__main__."):
                test_id = test_id[len("__main__.") :]
            print(f"\t{test_id}", file=sys.stdout)
    return


def print_test_ids(suite):
    """Print every test ID in an already-loaded *suite* to stdout.

    Public entry point for the discover()-based runners (cli_unit_test.py,
    integration_test.py, unit_tests.py), which build their suite from a
    directory rather than from a single module.  Emits an "Available tests:"
    header followed by one dotted test id per line.  Output goes to stdout so
    the listing can be captured/piped independently of the normal test-run
    output on stderr (e.g. ``... -l | grep xgmi``).
    """
    print("Available tests:", file=sys.stdout)
    _print_test_ids(suite)
    return


def print_legend():
    """Print the dot-character legend for unittest output to stderr.

    Call this before running tests in non-verbose mode so users know what
    the single-character result indicators (., s, F, E) mean.
    """
    print("=" * 70, file=sys.stderr)
    print("Legend: . = pass, s = skipped, F = fail, E = error", file=sys.stderr)
    print("=" * 70, file=sys.stderr)
    return


def print_unittest_help():
    """Print unittest's -h output with its built-in Examples epilog stripped.

    unittest (via argparse) appends its own Examples block; we capture stdout,
    remove everything from the last 'Examples:' onward, and reprint — leaving
    our print_amdsmi_path_help() as the sole Examples section at the bottom.
    """
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            unittest.main(argv=[sys.argv[0] or "unit_tests.py", "--help"])
    except SystemExit:
        pass
    output = buf.getvalue()
    examples_idx = output.rfind("\nExamples:")
    if examples_idx != -1:
        output = output[:examples_idx]
    sys.stdout.write(output)
    sys.stdout.flush()


def make_runner_verbosity(verbose):
    """Map our three verbosity levels to the correct unittest.TextTestRunner verbosity.

    In verbose mode, test bodies self-report each result via print_func_name() /
    check_ret(), so we suppress the runner's own per-test lines (VERBOSITY_QUIET)
    to avoid printing each test name twice.  In normal and quiet modes we keep the
    runner at VERBOSITY_NORMAL (dots) so CI has a per-test progress indicator and
    hung tests are detectable.

    verbose value          → runner verbosity
    VERBOSITY_QUIET  (0)  → VERBOSITY_NORMAL (dots only)
    VERBOSITY_NORMAL (1)  → VERBOSITY_NORMAL (dots only)
    VERBOSITY_VERBOSE (2) → VERBOSITY_QUIET  (runner silent; test bodies own output)
    """
    if verbose >= VERBOSITY_VERBOSE:
        return VERBOSITY_QUIET  # test bodies print their own per-test output
    return VERBOSITY_NORMAL  # dots keep CI informed of progress


def _parse_k_pattern(argv=None):
    """Return the ``-k``/``--keyword`` filter substring from *argv*, or ``None``.

    Accepts both the separate ("-k", "pattern") and joined ("-kpattern") forms,
    matching the spellings unittest itself understands.
    """
    argv = sys.argv if argv is None else argv
    for i, arg in enumerate(argv):
        if arg in ("-k", "--keyword") and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("-k") and arg != "-k":
            return arg[2:]
    return None


def _parse_x_pattern(argv=None):
    """Return the ``-x``/``--exclude`` filter substring from *argv*, or ``None``.

    Tests whose id contains this substring are skipped (the inverse of ``-k``).
    Accepts both the separate ("-x", "pattern") and joined ("-xpattern") forms.
    """
    argv = sys.argv if argv is None else argv
    for i, arg in enumerate(argv):
        if arg in ("-x", "--exclude") and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("-x") and arg != "-x":
            return arg[2:]
    return None


def _filter_suite(suite, keep):
    """Return a copy of *suite* holding only the tests whose id satisfies *keep*."""
    filtered = unittest.TestSuite()
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            filtered.addTest(_filter_suite(test, keep))
        elif keep(test.id()):
            filtered.addTest(test)
    return filtered


def _filter_suite_exclude(suite, pattern):
    """Return a copy of *suite* with every test whose id contains *pattern* removed.

    unittest's ``-k`` can only include matching tests; this provides the inverse so
    callers can run everything except, e.g., the performance suites (``-x performance``).
    """
    return _filter_suite(suite, lambda test_id: pattern not in test_id)


def run_test_dir(subdir, title, top_level_dir):
    """Discover and run every test under *top_level_dir*/*subdir*, then exit.

    Single implementation of the runner boilerplate shared by the three entry
    scripts (integration_test.py / cli_unit_test.py / unit_tests.py): it handles
    ``-h``/``--help``, ``-k``/``--keyword`` filtering, ``-l``/``--list``, the
    root-privilege check, the legend/title preamble, output buffering
    (``-b``/``--buffer``) and the GTest-style summary runner.  Never returns —
    always calls ``sys.exit()`` (0 on success, 1 on failure).
    """
    argv = sys.argv

    # Skip legend/title/"Running" preamble when the user just wants help text.
    if "-h" in argv or "--help" in argv:
        print_unittest_help()
        print_amdsmi_path_help()
        sys.exit(0)

    loader = unittest.TestLoader()
    # -k does substring matching; wrapping in * lets globs (test_ttm*) match too.
    k_pattern = _parse_k_pattern(argv)
    if k_pattern:
        loader.testNamePatterns = [f"*{k_pattern}*"]

    suite = loader.discover(
        start_dir=os.path.join(top_level_dir, subdir),
        pattern="test_*.py",
        top_level_dir=top_level_dir,
    )
    # testNamePatterns is Python 3.7+; 3.6 ignores it and would run every test.
    if k_pattern and sys.version_info < (3, 7):
        suite = _filter_suite(
            suite,
            lambda test_id: (
                test_id.startswith("unittest.loader.")
                or fnmatch.fnmatchcase(test_id, f"*{k_pattern}*")
            ),
        )

    # -x/--exclude drops any test whose id contains the substring (the inverse of
    # -k), e.g. run everything but the perf suites with `-x performance`.
    x_pattern = _parse_x_pattern(argv)
    if x_pattern:
        suite = _filter_suite_exclude(suite, x_pattern)

    if "-l" in argv or "--list" in argv:
        print_test_ids(suite)
        sys.exit(0)

    # Detect if ran without sudo or root privileges
    if os.geteuid() != 0:
        print(
            "Warning: Some tests may require elevated privileges (sudo/root) to run completely.\n",
            file=sys.stderr,
        )
        print("Please relaunch with elevated privileges.\n", file=sys.stderr)
        sys.exit(1)

    # Only show the dot-character legend when not in verbose mode; in verbose
    # mode each test prints its own result line so the dot legend is irrelevant.
    if verbose < VERBOSITY_VERBOSE:
        print_legend()

    if verbose > VERBOSITY_QUIET:
        print(f"{title}\n")
        print("Running tests...\n")

    runner = GTestSummaryRunner(
        stream=sys.stderr,
        verbosity=make_runner_verbosity(verbose),
        buffer="-b" in argv or "--buffer" in argv,
    )
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


# Sentinel distinguishing "module was absent from the baseline" from "present but
# mapped to None" when snapshotting sys.modules.
_ISO_MISSING = object()


class _IsolationLeakMarker:
    """Stand-in "test" for attributing a sys.modules leak when the offending
    class cannot be identified (rare fallback). Implements the minimal
    ``TestResult`` surface (``id``/``shortDescription``/``str``)."""

    def __init__(self, label):
        self._label = label

    def id(self):
        return f"{self._label} (sys.modules cleanup)"

    def shortDescription(self):
        return None

    def __str__(self):
        return self.id()


class _ModuleIsolationResult(unittest.TextTestResult):
    """Fail a test class that leaves ``sys.modules`` dirty (cross-test pollution guard).

    A unit test that stubs a module into ``sys.modules`` -- e.g. to import a CLI
    module without hardware or the compiled ``amdsmi`` package -- MUST restore it:
    snapshot the originals in ``setUpClass`` and put them back in
    ``tearDownClass``. If it forgets, the stub leaks into every later test module
    run by the same interpreter (a "dirty test invocation"). That is exactly how
    an empty ``AMDSMIHelpers`` stub once hid ``handle_gpus`` and broke every
    ``test_cli_exit_codes`` set/reset test -- but only in a full run, never when
    the class ran alone, which makes it painful to diagnose.

    Leaks are judged only at the *end* of the run, after every ``tearDownClass``
    has had its chance. Whatever module is still replaced or stubbed then is a
    leak, and it is blamed on the test that *first introduced the object* now
    occupying that name (tracked by object identity as each test runs). This is
    robust against save/restore cascades: if one class leaks a stub and a later,
    well-behaved class snapshots and restores that same leaked object, the blame
    stays with the original leaker -- never the innocent bystander that merely
    ran afterward. A class that stubs a name and properly restores it is never
    blamed, because its object is no longer present at the end.
    """

    def startTestRun(self):
        super().startTestRun()
        # Baseline of already-imported modules; genuine imports carry a __spec__.
        self._iso_baseline = dict(sys.modules)
        # id(object) -> the first test seen with that stub/replacement in sys.modules.
        # A leak is blamed on whoever FIRST introduced the object still sitting in
        # sys.modules at the end of the run. This survives save/restore cascades:
        # when a leak persists and a later, innocent class re-exposes the same leaked
        # object (e.g. by snapshotting then restoring it), the blame stays with the
        # class that originally created that object -- not the bystander.
        self._iso_first_seen = {}
        # Hold a reference to every object we have attributed so its id() cannot be
        # reused by a later, unrelated object once the original is scrubbed/replaced.
        self._iso_seen_objs = []
        # (class label, [leaked module names]) per offending class, so the runner
        # can print a distinct root-cause banner after the normal summary.
        self._iso_leaks = []

    @staticmethod
    def _iso_looks_like_stub(mod):
        # A hand-built module (``types.ModuleType("x")``) has no import spec and
        # no backing file; a genuinely imported module always has a __spec__.
        return (
            isinstance(mod, types.ModuleType)
            and getattr(mod, "__spec__", None) is None
            and not getattr(mod, "__file__", None)
        )

    def _iso_dirty(self):
        """name -> module for every entry that differs from the clean baseline: a
        baseline module replaced by a different object, or a new hand-built stub."""
        baseline = self._iso_baseline
        dirty = {}
        for name, mod in list(sys.modules.items()):
            # Skip Python-internal dunder modules (e.g. __main__, and __mp_main__
            # which multiprocessing installs): they look stub-like but are never
            # test-installed stubs.
            if name.startswith("__"):
                continue
            original = baseline.get(name, _ISO_MISSING)
            if original is _ISO_MISSING:
                if self._iso_looks_like_stub(mod):
                    dirty[name] = mod
            elif mod is not original:
                dirty[name] = mod
        return dirty

    def _iso_note(self, test):
        """Record the first test to expose each currently-dirty module object.

        Sampled at the start and end of every test. ``setUpClass`` has already run
        by the first ``startTest``, so a class's stubs are attributed to it. The
        first test to show a given object keeps it for the rest of the run, even
        if a later class momentarily replaces and then restores that same object.
        """
        for _name, mod in self._iso_dirty().items():
            key = id(mod)
            if key not in self._iso_first_seen:
                self._iso_first_seen[key] = test
                self._iso_seen_objs.append(mod)

    def startTest(self, test):
        # setUpClass ran just before this, so its stubs are attributed to `test`.
        self._iso_note(test)
        super().startTest(test)

    def stopTest(self, test):
        # Also sample after the body, in case the test itself installed a stub.
        super().stopTest(test)
        self._iso_note(test)

    def stopTestRun(self):
        # Every tearDownClass has run by now; whatever is still dirty is a real
        # leak. Blame each leaked name on the first test that introduced the object
        # now occupying it, scrub it so a re-run starts clean, and fail that class.
        dirty = self._iso_dirty()
        if dirty:
            baseline = self._iso_baseline
            by_test = {}
            for name, mod in dirty.items():
                by_test.setdefault(self._iso_first_seen.get(id(mod)), []).append(name)
            for name in dirty:
                original = baseline.get(name, _ISO_MISSING)
                if original is _ISO_MISSING:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = original
            for test, names in by_test.items():
                label = (
                    f"{type(test).__module__}.{type(test).__qualname__}"
                    if test is not None
                    else None
                )
                self._iso_record_leak(label, test, names)
        super().stopTestRun()

    def _iso_record_leak(self, label, test, names):
        who = label or "a test class"
        sorted_names = sorted(names)
        # Remember the leak so the runner can surface it in a root-cause banner;
        # a leak usually triggers a cascade of downstream failures, and this
        # banner keeps the actual culprit from being lost in that noise.
        self._iso_leaks.append((who, sorted_names))
        msg = (
            f"{who} left sys.modules dirty: {', '.join(sorted_names)}.\n"
            "It stubbed or replaced these modules and did not restore them, so the\n"
            "stub leaks into later test modules run by the same interpreter and\n"
            "corrupts them (a 'dirty test invocation' -- e.g. an empty AMDSMIHelpers\n"
            "stub hides handle_gpus from test_cli_exit_codes). It surfaces only when\n"
            "this class runs before the affected test in the same run; a filtered\n"
            "run that excludes this class (the runner's -k/-x) hides the problem.\n"
            "Fix: in setUpClass snapshot the originals\n"
            "    cls._saved = {n: sys.modules.get(n) for n in NAMES}\n"
            "and in tearDownClass restore them (put the originals back, or pop the\n"
            "names you added). See tests/python/unit/gpu/test_cli_metric_partition.py.\n"
            "(The runner scrubs the leak after the run so a re-run starts clean.)"
        )
        try:
            raise AssertionError(msg)
        except AssertionError:
            # Attribute to a representative test of the offending class when known;
            # otherwise fall back to a synthetic id so the run still fails loudly.
            target = test if test is not None else _IsolationLeakMarker(who)
            self.addFailure(target, sys.exc_info())


class GTestSummaryRunner(unittest.TextTestRunner):
    """TextTestRunner that appends a GTest-style pass/skip/fail summary.

    After the standard unittest output, prints a colored block like::

        [----------] 40 tests ran.
        [  PASSED  ] 39 tests.
        [  SKIPPED ] 1 test, listed below:
        [  SKIPPED ] TestClass.test_method_name

    Color scheme mirrors GTest:
        cyan   = separator line ([----------])
        green  = PASSED
        yellow = SKIPPED
        red    = FAILED

    Colors are automatically suppressed when the output stream is not a TTY
    (e.g. when piped to a file or CI log capture), so file-based runners such
    as those in perf_tests.py will never receive ANSI escape codes in their logs.

    Example::

        runner = common.GTestSummaryRunner(verbosity=common.make_runner_verbosity(verbose))
        unittest.main(testRunner=runner)

        # To redirect output to stderr (e.g. when stdout is used for data):
        runner = common.GTestSummaryRunner(stream=sys.stderr, verbosity=common.make_runner_verbosity(verbose))
    """

    # Enforce per-class sys.modules hygiene: a test that stubs a module and
    # forgets to restore it fails (see _ModuleIsolationResult) instead of
    # silently corrupting later test modules.
    resultclass = _ModuleIsolationResult

    _CYAN = "\033[36m"
    _GREEN = "\033[32m"
    _YELLOW = "\033[33m"
    _RED = "\033[31m"
    _MAGENTA = "\033[35m"
    _RESET = "\033[0m"

    @staticmethod
    def _plural(n):
        return "s" if n != 1 else ""

    @staticmethod
    def _test_label(test):
        """Return the GTest-format label for *test*.

        ``TestCase.id()`` is the public API for a test's full dotted name
        (e.g. ``"__main__.ClassName.method_name"``).  When the id starts with
        the standard ``__main__.`` prefix we strip it, yielding
        ``ClassName.method_name`` without risking label collisions between
        tests from different modules that share a class name.
        """
        test_id = test.id()
        if test_id.startswith("__main__."):
            return test_id[len("__main__.") :]
        return test_id

    @staticmethod
    def _owning_test_id(test):
        """The id of the test that owns *test*, folding subTests onto their parent.

        unittest reports a failing subTest as a separate object whose id is the parent
        id plus its parameters -- ``Class.test_modes (mode='NPS1')`` -- while a plain
        test id never contains a space. Cutting at the first space therefore yields the
        owning test in both cases.
        """
        return test.id().split(" ", 1)[0]

    def _color(self, code, text):
        """Wrap *text* in *code* only when colors are appropriate.

        Colors are suppressed when the ``NO_COLOR`` environment variable is set
        (https://no-color.org/) or when the output stream is not a real TTY.
        """
        if os.environ.get("NO_COLOR"):
            return text
        underlying = getattr(self.stream, "stream", self.stream)
        if hasattr(underlying, "isatty") and underlying.isatty():
            return f"{code}{text}{self._RESET}"
        return text

    def run(self, test):
        start = time.perf_counter()
        result = super().run(test)
        elapsed_ms = round((time.perf_counter() - start) * 1000)
        self._print_gtest_summary(result, elapsed_ms)
        return result

    def _print_gtest_summary(self, result, elapsed_ms):
        """Write the GTest-style pass/skip/fail block to *self.stream*."""
        stream = self.stream  # unittest._WritelnDecorator, supports .writeln()
        skipped = len(result.skipped)
        # unexpectedSuccesses are tests marked @expectedFailure that passed instead.
        # They cause wasSuccessful() to return False, so count them as failures so
        # the summary accurately reflects the overall run status.
        unexpectedSuccesses = len(getattr(result, "unexpectedSuccesses", []))
        # Failures come in two units: a *record* is one reported failure, and a single
        # test can add several (a cleanup failing after the body, or one per subTest).
        # Records are what gets listed below; distinct tests are what testsRun counts,
        # so that is the unit passed has to net out. Class-level errors and leak
        # markers arrive as stand-ins that testsRun never counted, so skip those.
        failure_records = result.failures + result.errors
        failed_tests = {
            self._owning_test_id(t) for t, _ in failure_records if isinstance(t, unittest.TestCase)
        }
        failures = len(failure_records) + unexpectedSuccesses
        passed = result.testsRun - skipped - len(failed_tests) - unexpectedSuccesses

        stream.writeln()
        stream.writeln(
            self._color(
                self._CYAN,
                f"[----------] {result.testsRun} test{self._plural(result.testsRun)} ran. ({elapsed_ms} ms total)",
            )
        )
        stream.writeln(
            self._color(self._GREEN, f"[  PASSED  ] {passed} test{self._plural(passed)}.")
        )

        if failures:
            stream.writeln(
                self._color(
                    self._RED,
                    f"[  FAILED  ] {failures} failure{self._plural(failures)}, listed below:",
                )
            )
            for t, _ in failure_records:
                stream.writeln(self._color(self._RED, f"[  FAILED  ] {self._test_label(t)}"))
            # unexpectedSuccesses items are bare TestCase instances (not (test, traceback) tuples).
            for t in getattr(result, "unexpectedSuccesses", []):
                stream.writeln(
                    self._color(
                        self._RED, f"[  FAILED  ] {self._test_label(t)} (unexpected success)"
                    )
                )
        if skipped:
            stream.writeln(
                self._color(
                    self._YELLOW,
                    f"[  SKIPPED ] {skipped} test{self._plural(skipped)}, listed below:",
                )
            )
            for t, _ in result.skipped:
                stream.writeln(self._color(self._YELLOW, f"[  SKIPPED ] {self._test_label(t)}"))
        stream.writeln()
        self._print_leak_banner(result)

    def _print_leak_banner(self, result):
        """Print a distinct root-cause banner for any sys.modules leaks.

        A leaked stub typically causes a cascade of unrelated downstream
        failures; this banner prints last so the real culprit (the class that
        forgot to restore sys.modules) is the final, unmissable thing on screen.
        """
        leaks = getattr(result, "_iso_leaks", None)
        if not leaks:
            return
        bar = "=" * 72
        stream = self.stream
        stream.writeln(self._color(self._MAGENTA, bar))
        stream.writeln(
            self._color(
                self._MAGENTA,
                "[  LEAK    ] sys.modules pollution detected -- likely the ROOT CAUSE of",
            )
        )
        stream.writeln(
            self._color(
                self._MAGENTA,
                "[  LEAK    ] any failures above. Fix the class(es) below first, then re-run:",
            )
        )
        for who, names in leaks:
            stream.writeln(self._color(self._MAGENTA, f"[  LEAK    ]     {who}"))
            stream.writeln(
                self._color(self._MAGENTA, f"[  LEAK    ]         leaked: {', '.join(names)}")
            )
        stream.writeln(self._color(self._MAGENTA, bar))
        stream.writeln()


def get_fan_speed_set_range(bdf):
    """Get the range that amdsmi_set_gpu_fan_speed() validates against.

    On gpu_od GPUs this is the gpu_od OD_RANGE, which is a different unit space
    than pwm1/pwm1_max and therefore not derivable from
    amdsmi_get_gpu_fan_speed_max(). Requires the AMD-SMI CLI to be installed
    (amdsmi_helpers is imported on first call).

    Args:
        bdf: PCI Bus/Device/Function string (e.g. '0000:26:00.0')

    Returns:
        tuple: (min_speed, max_speed) accepted by amdsmi_set_gpu_fan_speed()
    """
    # TODO(amdsmi_team): Refactor to create an amdsmi_get_gpu_fan_speed_range() API
    #                    amdsmi_get_gpu_fan_speed_range(
    #                                           amdsmi_processor_handle processor_handle,
    #                                           uint32_t sensor_ind,
    #                                           amdsmi_range_t* fan_speed_range)
    # so the range accepted by amdsmi_set_gpu_fan_speed() is queryable through the
    # public API. This will allow us to remove the dependency on amdsmi_helpers from
    # this common module. Exposing non-public SYSFS API interfaces in the CLI (and in
    # general) is a bad design pattern and needs to be addressed in the future.
    amdsmi_cli_path = find_cli_dir(*cli_search_order(os.path.dirname(os.path.abspath(__file__))))
    if not amdsmi_cli_path:
        raise FileNotFoundError(
            f'amdsmi_cli directory not found under "{amdsmi_path}". '
            f"Ensure the AMD-SMI CLI is installed, or set AMDSMI_PATH correctly."
        )
    if amdsmi_cli_path not in sys.path:
        sys.path.append(amdsmi_cli_path)
    try:
        import amdsmi_helpers  # type: ignore
    except ImportError as e:
        raise ImportError(
            f'Could not import the "amdsmi_helpers" module from "{amdsmi_cli_path}"'
        ) from e

    has_gpu_od, gpu_od_path = amdsmi_helpers.AMDSMIHelpers.detect_gpu_od(bdf)
    if has_gpu_od:
        od_min, od_max = amdsmi_helpers.AMDSMIHelpers.parse_gpu_od_fan_range(gpu_od_path)
        if od_min is not None:
            return od_min, od_max
    return 0, 255


class Common:
    VIRTUALIZATION_MODE_MAP = {}
    for member in amdsmi.AmdSmiVirtualizationMode:
        VIRTUALIZATION_MODE_MAP[amdsmi.AmdSmiVirtualizationMode(member.value)] = member.name

    def __init__(self, verbose, *args, **kwargs):
        self.verbose = verbose
        self.max_num_physical_devices = (
            amdsmi.amdsmi_interface.AMDSMI_MAX_NUM_XCP * amdsmi.amdsmi_interface.AMDSMI_MAX_DEVICES
        )
        self.PASS = PASS
        self.FAIL = FAIL
        self.ANY_FAIL = "ANY_FAIL"
        # Non-None only inside status_sweep(), see expect_status.
        self._status_failures = None
        # Snapshot and failures owned by save_cpu_state()/restore_cpu_state().
        self._cpu_state = []
        self._cpu_restore_failures = []

        # Tests marked with either of these flags will be skipped
        # and need to be implemented later.
        self.TODO_SKIP_FAIL = True
        self.TODO_SKIP_NOT_COMPLETE = True

        try:
            self.amdsmi_smart_init()

            # Get gpus
            self.processors = amdsmi.amdsmi_get_processor_handles()
            # Set bad gpu: None is rejected by the isinstance check in amdsmi_interface.py,
            # raising AmdSmiParameterException(INVAL). Platform-agnostic and unambiguous.
            self.bad_gpu = None

            self.virt_mode = []
            self.asic_info = []
            self.board_info = []
            for gpu in self.processors:
                # Get virtualization mode info
                try:
                    ret = amdsmi.amdsmi_get_gpu_virtualization_mode(gpu)
                    mode_name = self.VIRTUALIZATION_MODE_MAP.get(ret["mode"], "UNKNOWN")
                    self.virt_mode.append({"mode": mode_name})
                except amdsmi.AmdSmiLibraryException:
                    # Virtualization mode is not supported on every ASIC; record
                    # UNKNOWN silently (it is still surfaced via print_device_header).
                    self.virt_mode.append({"mode": "UNKNOWN"})

                # Get asic info
                self.asic_info.append(amdsmi.amdsmi_get_gpu_asic_info(gpu))
                # Get board info
                self.board_info.append(amdsmi.amdsmi_get_gpu_board_info(gpu))

            amdsmi.amdsmi_shut_down()
        except amdsmi.AmdSmiLibraryException as e:
            print(f"In class Common, Cannot get processor information, {e}")

        self.not_supported_error_codes = [
            ("2", "AMDSMI_STATUS_NOT_SUPPORTED"),
            ("3", "AMDSMI_STATUS_NOT_YET_IMPLEMENTED"),
            ("49", "AMDSMI_STATUS_NO_HSMP_MSG_SUP"),
        ]

        self.error_map = ERROR_MAP
        # All enum-derived parameter lists are built by the shared, hardware-free
        # build_type_lists() so the logic lives in one place (also importable by
        # the standalone benchmark suites).
        for _attr, _value in build_type_lists().items():
            setattr(self, _attr, _value)
        return

    def print(self, msg, data=None):
        if self.verbose > VERBOSITY_QUIET:
            if data is None:
                print(msg, flush=True)
            elif any(data in value for value in self.not_supported_error_codes):
                print(f"{msg} {data}", flush=True)
            else:
                if isinstance(data, str) and data in self.error_map.values():
                    print(msg, end="")
                else:
                    print(msg)
                if isinstance(data, dict) or isinstance(data, list):
                    print(json.dumps(data, sort_keys=False, indent=4), flush=True)
                else:
                    print(data)
        return

    def print_func_name(self, msg=None):
        if self.verbose == VERBOSITY_VERBOSE:
            stk = inspect.stack()
            if stk[1].function == "_callSetUp":
                return
            print(f"\n## {stk[1].function}()", flush=True)
            if msg:
                print(msg, flush=True)
        return

    def print_device_header(self, i):
        # Guard against stale caches: processors may be refreshed in setUp without
        # refreshing these display-only lists (which are populated once at __init__).
        # Print virtualization mode info
        msg = f"virtualization mode(gpu={i})"
        self.print(f"\t{msg}")
        if i < len(self.virt_mode):
            mode = self.virt_mode[i]["mode"]
            self.print(f"\t\tmode : {mode}")
        # Print asic info
        msg = f"asic info(gpu={i})"
        self.print(f"\t{msg}")
        if i < len(self.asic_info):
            for key, value in self.asic_info[i].items():
                self.print(f"\t\t{key} : {value}")
        # Print board info
        msg = f"board info(gpu={i})"
        self.print(f"\t{msg}")
        if i < len(self.board_info):
            for key, value in self.board_info[i].items():
                self.print(f"\t\t{key} : {value}")
        return

    def cleaner_shader_resets_gpu(self):
        """True if a GPU here is gfx906 (Vega 20). Running the cleaner shader there
        times out its compute queue and the driver resets the whole GPU, after
        which later calls can hang."""
        return any(info.get("target_graphics_version") == "gfx906" for info in self.asic_info)

    def get_error_code(self, exc):
        error_code = "-1"
        error_code_name = "UNKNOWN_ERROR"
        if hasattr(exc, "get_error_code"):
            error_code = str(exc.get_error_code())
            if error_code in self.error_map:
                error_code_name = self.error_map[error_code]
        return (error_code, error_code_name)

    def get_dict_key_from_value(self, _value, _dict):
        if _value not in _dict.values():
            return None
        for key, value in _dict.items():
            if value == _value:
                return key
        return None

    def get_error_code_from_name(self, error_code_name):
        error_code = self.get_dict_key_from_value(error_code_name, self.error_map)
        if error_code is None:
            error_code = -1
        return error_code

    @staticmethod
    def _normalize_expected(expected):
        """Resolve AmdSmiStatus enum members to their ERROR_MAP string name."""
        if isinstance(expected, list):
            return [ERROR_MAP.get(str(v.value), v) if hasattr(v, "value") else v for v in expected]
        if hasattr(expected, "value"):
            return ERROR_MAP.get(str(expected.value), expected)
        return expected

    def check_ret(self, msg, exc, expected_code_name=None, printIt=True):
        # Returns True if the test FAILED (i.e. the result did not match expected).
        # Callers use the pattern: `if self.check_ret(...): raise_exception = e`
        expected_code_name = self._normalize_expected(expected_code_name)
        if isinstance(exc, str) and len(exc) == 0:
            error_code_name = expected_code_name
            error_code = "-1"
            if error_code_name in self.error_map.values():
                for key, value in self.error_map.items():
                    if value == error_code_name:
                        error_code = key
                        break
        elif hasattr(exc, "get_error_code"):
            error_code, error_code_name = self.get_error_code(exc)
        else:
            error_code = str(exc).split(":", maxsplit=1)[0]
            error_code_name = "AMDSMI_STATUS_INVAL"

        # Check for when there are multiple passing conditions
        if isinstance(expected_code_name, list):
            for ec_name in expected_code_name:
                if not self.check_ret(msg, exc, ec_name, False):  # check without printing
                    # This expected code matched - print once and return success
                    if self.verbose > VERBOSITY_QUIET and printIt:
                        if msg:
                            print(f"{msg}\n", end="")
                        status_msg = f"\tTEST SUCCESS, AMDSMI API Returned {error_code:>2s}, {error_code_name}"
                        for name in expected_code_name:
                            code = str(self.get_error_code_from_name(name))
                            status_msg += (
                                f"\n\t              AMDSMI API Expected {code:>2s}, {name}"
                            )
                        print(status_msg)
                    return False

            # No expected result matched - print failure (respects same guards as single-condition path)
            if self.verbose > VERBOSITY_QUIET and printIt:
                if msg:
                    print(f"{msg}\n", end="")
                status_msg = (
                    f"\tTEST FAILURE, AMDSMI API Returned {error_code:>2s}, {error_code_name}\n"
                )
                for ec_name in expected_code_name:
                    ec_code = str(self.get_error_code_from_name(ec_name))
                    status_msg += f"\t              AMDSMI API Expected {ec_code:>2s}, {ec_name}"
            return True

        # Check for single passing condition
        status_msg = ""
        status_ret = False
        if any(error_code in value for value in self.not_supported_error_codes):
            status_msg = f"\tAMDSMI API Returned {error_code:>2s}, {error_code_name}"
        elif error_code_name == expected_code_name:
            status_msg = f"\tTEST SUCCESS, AMDSMI API Returned expected {error_code:>2s}, {expected_code_name}"
        elif error_code_name != self.PASS and expected_code_name == self.ANY_FAIL:
            status_msg = f"\tTEST SUCCESS, AMDSMI API Returned expected fail {error_code:>2s}, {expected_code_name}"
        else:
            expected_error_code = self.get_error_code_from_name(expected_code_name)
            status_msg = (
                f"\tTEST FAILURE, AMDSMI API Returned {error_code:>2s}, {error_code_name}\n"
            )
            status_msg += f"\t              AMDSMI API Expected {expected_error_code:>2s}, {expected_code_name}"
            status_ret = True
        if self.verbose > VERBOSITY_QUIET and printIt:
            if msg:
                print(f"{msg}\n", end="")
            print(f"{status_msg}", flush=True)
        return status_ret

    @classmethod
    def for_unit_tests(cls, verbosity=None):
        """A Common carrying only what the status helpers read, so no device is touched.

        For tests that call the Python wrapper with the ctypes layer mocked: they have
        no processors to enumerate but still want ``expect_status`` and ``status_sweep``.
        *verbosity* defaults to the level parsed from the command line.
        """
        common = object.__new__(cls)
        common.error_map = ERROR_MAP
        common.verbose = verbose if verbosity is None else verbosity
        common._status_failures = None
        common._cpu_state = []
        common._cpu_restore_failures = []
        return common

    # TODO(amdsmi_team): migrate the suite off check_ret, which tolerates NOT_SUPPORTED,
    # NOT_YET_IMPLEMENTED and NO_HSMP_MSG_SUP for every call no matter what the caller
    # expected. test_set_gpu_power_profile & test_gpu_counter are the first conversions.
    @contextlib.contextmanager
    def expect_status(self, msg, accept=None, raises=None):
        """Judge one amdsmi call against the statuses the caller declares correct.

        Nothing is tolerated implicitly, unlike ``check_ret``: a status outside
        *accept* fails, NOT_SUPPORTED included. Leaving ``PASS`` out (that is,
        amdsmi.AmdSmiStatus.SUCCESS) is how a negative case is written, since
        the call then fails by succeeding::

            accept = [common.PASS, "AMDSMI_STATUS_NOT_SUPPORTED", amdsmi.AmdSmiStatus.NO_PERM]
            with self.common.expect_status(msg, accept):
                amdsmi.amdsmi_set_gpu_power_profile(gpu, 0, mask)

        The Python wrapper rejects a bad argument with AmdSmiParameterException
        before any C call, so no status exists to judge. Pass *raises* instead, the
        exception type (or tuple of types) the call must raise; returning normally
        or raising anything else fails::

            with self.common.expect_status(msg, raises=amdsmi.AmdSmiParameterException):
                amdsmi.amdsmi_set_npm_limit("not-a-node-handle", 100)

        An open ``status_sweep`` collects the failure and reports every one at
        the end. Without one, it is raised here.

        Args:
            msg (str): header printed above the verdict, and the name a sweep
                reports the call under. Keep it specific.
            accept (str | list): every status treated as correct, as
                ``AMDSMI_STATUS_*`` names or AmdSmiStatus members. Pass
                ``amdsmi.AmdSmiStatus.SUCCESS`` for a call that must succeed. Exactly
                one of *accept* and *raises* is required.
            raises (type | tuple): exception type(s) the call must raise, for a
                call that is rejected before it has a status.

        Raises:
            AssertionError: when no sweep is open to collect the failure.
            ValueError: when *accept* names a status outside AMDSMI_STATUS_*, or
                not exactly one of *accept* and *raises* is given.
            Exception: with *accept*, anything the block raised without a status
                code, which is a bug in the test body rather than an API result.
        """
        if (accept is None) == (raises is None):
            raise ValueError("expect_status needs exactly one of accept or raises")
        if raises is not None:
            with self._expect_exception(msg, raises):
                yield
            return
        outcome = self._new_status_outcome(msg, accept)
        try:
            yield
        except Exception as exc:
            if not hasattr(exc, "get_error_code"):
                raise  # no status attached: a bug in the test body, not a result
            self._record_raised_status(outcome, exc)
        else:
            self._record_returned_status(outcome)
        self._print_status_outcome(outcome)
        if outcome.failed:
            self._note_status_failure(outcome)

    @contextlib.contextmanager
    def _expect_exception(self, msg, raises):
        """``expect_status`` for a call judged by the exception type it raises."""
        expected = raises if isinstance(raises, tuple) else (raises,)
        outcome = types.SimpleNamespace(
            msg=msg,
            status_code=None,
            status_name=None,
            accepted=[exc.__name__ for exc in expected],
            failed=False,
            exception=None,
        )
        try:
            yield
        except expected as exc:
            outcome.status_name = f"raised {type(exc).__name__}"
        except Exception as exc:
            outcome.status_name = f"raised {type(exc).__name__}"
            outcome.failed = True
            outcome.exception = exc
        else:
            outcome.status_name = "returned without raising"
            outcome.failed = True
        verdict = "TEST FAILURE" if outcome.failed else "TEST SUCCESS"
        lines = [f"{msg}\n\t{verdict}, AMDSMI API {outcome.status_name}"]
        lines += [f"\t              AMDSMI API Accepted {name}" for name in outcome.accepted]
        self.print("\n".join(lines))
        if outcome.failed:
            self._note_status_failure(outcome)

    @contextlib.contextmanager
    def status_sweep(self):
        """Collect every ``expect_status`` failure in the block and fail once at the end.

        Without a sweep, an unaccepted status fails at the call that produced
        it. Wrapping the loop lets it visit every device and parameter, so one
        bad device cannot hide the rest::

            with self.common.status_sweep():
                for i, gpu in enumerate(self.common.processors):
                    for name, mask, _ in common.POWER_PROFILE_PRESET_MASKS:
                        with self.common.expect_status(msg, accept):
                            amdsmi.amdsmi_set_gpu_power_profile(gpu, 0, mask)

        An exception raised by the block itself propagates instead, discarding
        the collected failures.

        Raises:
            AssertionError: naming every failed call, its status, and the
                statuses it would have accepted. The first failure is chained,
                so the traceback reaches the call that produced it.
        """
        outer = self._status_failures
        self._status_failures = []
        try:
            yield
        finally:
            collected = self._status_failures
            self._status_failures = outer
        # Only reached when the body did not raise on its own.
        if collected:
            # Chain the first failure so the traceback reaches the call itself;
            # a call that wrongly succeeded has no exception to chain.
            cause = next((o.exception for o in collected if o.exception), None)
            raise self._sweep_failure(collected) from cause

    def _note_status_failure(self, outcome):
        """Hand the failure to the active sweep, or fail now when there is none."""
        if self._status_failures is None:
            raise self._sweep_failure([outcome]) from outcome.exception
        self._status_failures.append(outcome)

    @staticmethod
    def _sweep_failure(collected):
        """Name every failed call, its status, and the statuses it would have accepted."""
        plural = "call" if len(collected) == 1 else "calls"
        lines = [f"{len(collected)} {plural} did not return an accepted status:"]
        for out in collected:
            # An exception outcome has no status code, only what was raised.
            got = " ".join(filter(None, (out.status_code, out.status_name)))
            lines.append(f"  {out.msg.strip().rstrip(':')} -> {got}")
            lines.append(f"      accepted: {', '.join(out.accepted)}")
        return AssertionError("\n".join(lines))

    def _new_status_outcome(self, msg, accept):
        """Blank ``expect_status`` result for one call."""
        # list() cannot split a bare name or enum member into its characters.
        if not isinstance(accept, (list, tuple)):
            accept = [accept]
        accepted = self._normalize_expected(list(accept))
        # A misspelled name normalizes untouched and would simply never match,
        # failing the test for the wrong reason.
        unknown = [name for name in accepted if name not in self.error_map.values()]
        if unknown:
            raise ValueError(f"expect_status got unknown status name(s): {unknown}")
        return types.SimpleNamespace(
            msg=msg,
            status_code=None,
            status_name=None,
            accepted=accepted,
            failed=False,
            exception=None,
        )

    def _record_raised_status(self, outcome, exc):
        """The call raised: keep the exception when its status is not accepted."""
        outcome.status_code, outcome.status_name = self.get_error_code(exc)
        outcome.failed = outcome.status_name not in outcome.accepted
        if outcome.failed:
            outcome.exception = exc

    def _record_returned_status(self, outcome):
        """The call returned, so name the success from the map the raised path uses."""
        outcome.status_name = PASS
        outcome.status_code = str(self.get_error_code_from_name(PASS))
        outcome.failed = PASS not in outcome.accepted

    def _print_status_outcome(self, outcome):
        """Verdict line, then one line per accepted status."""
        if self.verbose <= VERBOSITY_QUIET:
            return
        if outcome.msg:
            print(f"{outcome.msg}\n", end="")
        verdict = "TEST FAILURE" if outcome.failed else "TEST SUCCESS"
        lines = [
            f"\t{verdict}, AMDSMI API Returned {outcome.status_code:>2s}, {outcome.status_name}"
        ]
        for name in outcome.accepted:
            code = str(self.get_error_code_from_name(name))
            lines.append(f"\t              AMDSMI API Accepted {code:>2s}, {name}")
        print("\n".join(lines), flush=True)

    def check_amdgpu_driver(self):
        """Returns true if amdgpu is found in the list of initialized modules"""
        amd_gpu_status_file = pathlib.Path("/sys/module/amdgpu/initstate")
        if amd_gpu_status_file.exists():
            try:
                return amd_gpu_status_file.read_text(encoding="ascii").strip() == "live"
            except OSError:
                pass

        # If the driver is loaded either as a module OR built in, this dir will be populated
        drv = pathlib.Path("/sys/bus/pci/drivers/amdgpu")
        if not drv.exists():
            return False

        # Check if a symlink exists that loosely matches PCI BDF format
        # ex: 0000:03:00.0
        for p in drv.iterdir():
            if p.is_symlink() and ":" in p.name and "." in p.name:
                return True
        return False

    def _check_amd_hsmp_driver(self):
        """Returns true if amd_hsmp or hsmp_acpi is found in the list of initialized modules"""
        return pathlib.Path("/dev/hsmp").exists()

    def _init_with_flag(self, init_flag, driver_msg):
        ret = None
        try:
            ret = amdsmi.amdsmi_init(init_flag)
        except (amdsmi.AmdSmiLibraryException, amdsmi.AmdSmiParameterException) as e:
            # AmdSmiLibraryException exposes get_error_code(); AmdSmiParameterException does not.
            # Accessing .err_code on AmdSmiParameterException raises AttributeError.
            err_code = e.get_error_code() if hasattr(e, "get_error_code") else None
            if err_code in (amdsmi.AmdSmiStatus.NOT_INIT, amdsmi.AmdSmiStatus.DRIVER_NOT_LOADED):
                self.print(driver_msg)
                raise unittest.SkipTest(driver_msg)
            raise
        return ret

    def _skip_if_missing(self, names):
        # All public APIs must be re-exported at the top-level amdsmi namespace.
        # If an API is missing there, it belongs in amdsmi_interface.py, not a sub-module.
        # Note: self.id() is NOT used here — Common is not a TestCase subclass, so self.id()
        # does not exist when called through a Common instance. Instead, walk the call stack to
        # find the name of the enclosing test_* method, which works regardless of calling convention.
        missing = [name for name in names if not hasattr(amdsmi, name)]
        if missing:
            test_name = next(
                (frame.function for frame in inspect.stack() if frame.function.startswith("test_")),
                "<unknown>",
            )
            msg = f"{test_name} | Missing amdsmi API(s) in amdsmi_interface.py: " + ", ".join(
                missing
            )
            # self may be a Common instance (has .verbose directly) or a TestCase instance
            # that stores Common as self.common (when called via common.Common._skip_if_missing(self, ...)).
            verbose = getattr(self, "verbose", None)
            if verbose is None:
                verbose = getattr(getattr(self, "common", None), "verbose", VERBOSITY_NORMAL)
            if verbose > VERBOSITY_QUIET:
                print(msg, file=sys.stderr)
            raise unittest.SkipTest(msg)
        return

    def _build_call_msg(self, func_name, i, j, params):
        msg = f"\t### {func_name}("
        if i is not None:
            msg += f"gpu={i}"
        if j is not None:
            msg += f", gpu={j}"
        for param_name, param_value in params.items():
            if isinstance(param_value, list):
                msg += f", {param_name}={{value}}"
            else:
                msg += f", {param_name}={param_value}"
        msg += ")"
        return msg

    def cpu_handles(self, kind="socket"):
        """Enumerate CPU "socket" or "core" handles, asserting the outcome.

        Success (possibly empty) or NOT_SUPPORTED are the only accepted outcomes; any
        other status fails instead of being reported as a skip. Unsupported yields [].
        """
        getter = {
            "socket": amdsmi.amdsmi_get_cpu_handles,
            "core": amdsmi.amdsmi_get_cpucore_handles,
        }[kind]
        handles = []
        accept = [amdsmi.AmdSmiStatus.SUCCESS, amdsmi.AmdSmiStatus.NOT_SUPPORTED]
        with self.expect_status(f"\t### {getter.__name__}():", accept):
            result = getter()
            handles = result["processor_handles"] if isinstance(result, dict) else result
        return list(handles)

    @staticmethod
    def cpu_family_model():
        """(family, model) of the CPU, or None when it cannot be read."""
        try:
            return (amdsmi.amdsmi_get_cpu_family(), amdsmi.amdsmi_get_cpu_model())
        except amdsmi.AmdSmiException:
            return None

    def check_cpu_set_restore(
        self, name, handle, get, set_, valid, invalid=None, validate=None, same=None, supported=True
    ):
        """Save, probe an invalid set, set a distinct value, restore, and verify by re-reading.

        Nothing valid is written unless the original was read successfully, and it is
        restored in a ``finally``. *valid* is a value, or ``valid(orig)`` returning one
        that differs from the original so a setter that does nothing fails the
        read-back; a value equal to the original is skipped. *invalid*, when given, must
        be rejected; leave it None for a setter the library does not range-check.
        *validate(value)* returns an error string for a malformed value, else None;
        *same(a, b)* compares values (default ``==``). When the original cannot be read
        (unsupported getter) or *supported* is False, only the *invalid* probe runs and
        an unsupported getter requires the setter to return that same status.
        """
        status = amdsmi.AmdSmiStatus
        unsupported = [status.NOT_SUPPORTED, status.NO_HSMP_MSG_SUP]
        same = same or operator.eq
        label = f"{name}({handle})"

        def check_value(value, what):
            err = validate(value) if validate else None
            if err:
                raise AssertionError(f"{label}: {what} {value!r}: {err}")

        recoverable = supported
        accept_probe = [status.INVAL, status.INPUT_OUT_OF_BOUNDS] + unsupported
        orig = None
        if recoverable:
            try:
                orig = get(handle)
            except amdsmi.AmdSmiException as exc:
                got = self.get_error_code(exc)[1]
                if got not in self._normalize_expected(unsupported):
                    raise AssertionError(f"{label}: get returned {got}") from exc
                accept_probe = [got]
                recoverable = False
        with self.status_sweep():
            if not recoverable:
                if invalid is not None:
                    with self.expect_status(
                        f"\t### set {label} invalid {invalid!r}:", accept_probe
                    ):
                        set_(handle, invalid)
                return
            check_value(orig, "original")
            target = valid(orig) if callable(valid) else valid
            try:
                if invalid is not None:
                    with self.expect_status(
                        f"\t### set {label} invalid {invalid!r}:", accept_probe
                    ):
                        set_(handle, invalid)
                if not same(orig, target):
                    with self.expect_status(f"\t### set {label} = {target!r}:", [status.SUCCESS]):
                        set_(handle, target)
                    self._expect_cpu_value(label, get, handle, target, check_value, same)
            finally:
                with self.expect_status(f"\t### restore {label} = {orig!r}:", [status.SUCCESS]):
                    set_(handle, orig)
                self._expect_cpu_value(label, get, handle, orig, check_value, same)

    def _expect_cpu_value(self, label, get, handle, expected, check_value, same):
        with self.expect_status(f"\t### re-read {label}:", [amdsmi.AmdSmiStatus.SUCCESS]):
            now = get(handle)
            check_value(now, "read back")
            if not same(now, expected):
                raise AssertionError(f"{label}: read back {now!r}, expected {expected!r}")

    def amdsmi_smart_init(self):
        """Initializes AMDSMI Library based on live drivers found in the system.

        Checks for the presence of the amdgpu, amd_hsmp or hsmp_acpi drivers and initializes the
        AMD SMI library based on the live drivers found. Mirrors the flag-building logic in the
        CLI (amdsmi_init.py): flags are OR-combined additively so that systems with both a
        discrete GPU and CPU power management (non-APU servers) work correctly. INIT_AMD_APUS
        is intentionally not used here; it targets integrated APU configurations only.

        Return:
            tuple: A tuple containing:
                - ret: The return value from amdsmi_init() (typically None on success)
                - init_flag: The combined flag used to initialize the AMD SMI library
                    (bitwise OR of INIT_AMD_GPUS and/or INIT_AMD_CPUS)

        Raises:
            AmdSmiLibraryException: If initialization fails for reasons other than driver not loaded
            AmdSmiParameterException: If invalid parameters are passed to amdsmi_init
            RuntimeError: If no compatible AMD drivers are detected on the system
        """
        # Build init_flag additively from detected drivers (mirrors CLI amdsmi_init.py pattern).
        # Using INIT_AMD_APUS when both GPU and CPU drivers are present is wrong on discrete-GPU
        # servers — use OR-combined flags instead, exactly as the CLI does.
        init_flag = 0
        if self.check_amdgpu_driver():
            init_flag |= amdsmi.AmdSmiInitFlags.INIT_AMD_GPUS
        if self._check_amd_hsmp_driver():
            init_flag |= amdsmi.AmdSmiInitFlags.INIT_AMD_CPUS
        if init_flag == 0:
            # Errors rather than skips: a driverless box cannot exercise anything,
            # and skipping reports OK for a suite that never ran.
            msg = "Drivers not loaded (amdgpu, amd_hsmp or hsmp_acpi drivers not found in modules)"
            self.print(msg)
            raise RuntimeError(msg)

        msg = "AMDSMI init failed for detected drivers"
        ret = self._init_with_flag(init_flag, msg)
        return (ret, init_flag)

    def save_cpu_state(self, test):
        """Snapshot CPU_STATE_ENTRIES before *test* writes CPU settings.

        Settings that cannot be read are not saved. Registers a cleanup that fails
        *test* if a setting does not return to its saved value.
        """
        self._cpu_state = []
        test.addCleanup(self._report_cpu_restore)
        try:
            sockets = amdsmi.amdsmi_get_cpu_handles()["processor_handles"]
        except amdsmi.AmdSmiException:
            return
        if not sockets:
            return
        try:
            cores = amdsmi.amdsmi_get_cpucore_handles()
        except amdsmi.AmdSmiException:
            cores = []
        cpu = self.cpu_family_model()
        handles = {"socket": sockets, "core": cores}
        skipped = []
        for entry in CPU_STATE_ENTRIES:
            if entry.supported and not entry.supported(cpu):
                skipped.append(f"{entry.name} (unsupported CPU)")
                continue
            for i, handle in enumerate(handles[entry.scope]):
                label = f"{entry.scope} {i}"
                try:
                    self._cpu_state.append((entry, label, handle, entry.read(handle)))
                except amdsmi.AmdSmiException as e:
                    skipped.append(f"{entry.name} {label} ({self.get_error_code(e)[1]})")
                except Exception as e:
                    self._cpu_restore_failures.append(
                        f"SAVE FAILED: {entry.name} {label} ({self._describe_cpu_error(e)})"
                    )
        if skipped and self.verbose == VERBOSITY_VERBOSE:
            self.print("\tCPU state not saved: " + ", ".join(skipped))

    def restore_cpu_state(self):
        """Write back the saved settings that changed and check each by reading it.

        Failures are collected, not raised, so tearDown still reaches
        amdsmi_shut_down(); the cleanup from save_cpu_state() reports them.
        """
        saved, self._cpu_state = self._cpu_state, []
        for entry, label, handle, value in saved:
            failure = self._restore_cpu_item(entry, handle, value)
            if failure:
                self._cpu_restore_failures.append(
                    f"RESTORE FAILED: {entry.name} {label} {failure}, expected {value}"
                )

    def _restore_cpu_item(self, entry, handle, value):
        same = entry.same or operator.eq
        with contextlib.suppress(Exception):
            if same(value, entry.read(handle)):
                return None
        try:
            entry.restore(handle, value)
        except Exception as e:
            return f"write failed ({self._describe_cpu_error(e)})"
        try:
            now = entry.read(handle)
        except Exception as e:
            return f"read-back failed ({self._describe_cpu_error(e)})"
        return None if same(value, now) else f"is {now}"

    def _describe_cpu_error(self, exc):
        if isinstance(exc, amdsmi.AmdSmiException):
            return self.get_error_code(exc)[1]
        return f"{type(exc).__name__}: {exc}"

    def _report_cpu_restore(self):
        late = bool(self._cpu_state)
        self.restore_cpu_state()
        failures, self._cpu_restore_failures = self._cpu_restore_failures, []
        if not failures:
            return
        if late:
            failures.insert(0, "restore_cpu_state() did not run in tearDown; restored from cleanup")
        if any(f.startswith("RESTORE FAILED") for f in failures):
            failures.append("Put these CPU settings back by hand before running more tests.")
        raise AssertionError("\n".join(failures))

    def Test_API(self, **kwargs):
        """
        Tests API with zero or more arguments

        Arguments:
            func_name: API to be executed
        Optional:
            param1_name: Name of parameter 1
        """

        params = kwargs
        iterator = iter(params.items())
        func_name, func = next(iterator)
        del params[func_name]

        raise_exception = None
        cond = self.PASS
        msg = self._build_call_msg(func_name, None, None, params)
        try:
            data = func(*[value for value in params.values()])
            self.print(msg, data)
            self.check_ret("", "", cond)
        except (amdsmi.AmdSmiLibraryException, amdsmi.AmdSmiParameterException) as e:
            if self.check_ret(msg, e, cond):
                raise_exception = e
        if raise_exception:
            raise raise_exception
        return

    def Test_API_Per_GPU(self, **kwargs):
        """
        Tests API per GPU with zero or more arguments

        Arguments:
            func_name: API to be executed
        Optional:
            param1_name: Name of parameter 1
            param2_name: Name of parameter 2
            param3_name: Name of parameter 3
        """

        params = kwargs
        iterator = iter(params.items())
        func_name, func = next(iterator)
        del params[func_name]

        raise_exception = None
        for i in range(len(self.processors) + 1):
            cond = self.PASS
            if i < len(self.processors):
                gpu = self.processors[i]
                self.print_device_header(i)
            else:
                # bad gpu
                gpu = self.bad_gpu
                i = "invalid"
                cond = self.FAIL

            msg = self._build_call_msg(func_name, i, None, params)
            try:
                data = func(gpu, *[value for value in params.values()])
                self.print(msg, data)
                self.check_ret("", "", cond)
            except (amdsmi.AmdSmiLibraryException, amdsmi.AmdSmiParameterException) as e:
                if self.check_ret(msg, e, cond):
                    raise_exception = e
            self.print("")
        if raise_exception:
            raise raise_exception
        return

    def Test_Per_GPU_With_One_Enum(self, **kwargs):
        """
        Tests API per GPU per Enum with zero or more arguments

        Arguments:
            func_name: API to be executed
            value1_name=[(value_name, value, value_cond), ...]
        Optional:
            param1_name: Name of parameter 1
            param2_name: Name of parameter 2
        """

        params = kwargs
        iterator = iter(params.items())
        func_name, func = next(iterator)
        _, values1 = next(iterator)
        del params[func_name]

        raise_exception = None
        for i in range(len(self.processors) + 1):
            if i < len(self.processors):
                gpu = self.processors[i]
                self.print_device_header(i)
            else:
                # bad gpu
                gpu = self.bad_gpu
                i = "invalid"

            for value1_name, value1, value1_cond in values1:
                cond = self.PASS
                if i == "invalid" or value1_cond == self.FAIL:
                    cond = self.FAIL
                msg = self._build_call_msg(func_name, i, None, params)
                msg = msg.replace("{value}", value1_name, 1)
                try:
                    data = func(
                        gpu,
                        *[
                            value if not isinstance(value, list) else value1
                            for value in params.values()
                        ],
                    )
                    self.print(msg, data)
                    self.check_ret("", "", cond)
                except (amdsmi.AmdSmiLibraryException, amdsmi.AmdSmiParameterException) as e:
                    if value1_cond != self.PASS:
                        if self.check_ret(msg, e, value1_cond):
                            raise_exception = e
                    else:
                        if self.check_ret(msg, e, cond):
                            raise_exception = e
                self.print("")
        if raise_exception:
            raise raise_exception
        return

    def Test_Per_GPU_With_Two_Enums(self, **kwargs):
        """
        Tests API per GPU per 2 Enums with zero or more arguments

        Arguments:
            func_name: API to be executed
            value1_name=[(value_name, value, value_cond), ...]
            value2_name=[(value_name, value, value_cond), ...]
        Optional:
            param1_name: Name of parameter 1
            param2_name: Name of parameter 2
        """

        params = kwargs
        iterator = iter(params.items())
        func_name, func = next(iterator)
        _, values1 = next(iterator)
        _, values2 = next(iterator)
        del params[func_name]

        raise_exception = None
        for i in range(len(self.processors) + 1):
            if i < len(self.processors):
                gpu = self.processors[i]
                self.print_device_header(i)
            else:
                # bad gpu
                gpu = self.bad_gpu
                i = "invalid"

            for value1_name, value1, value1_cond in values1:
                for value2_name, value2, value2_cond in values2:
                    cond = self.PASS
                    if i == "invalid" or value1_cond == self.FAIL or value2_cond == self.FAIL:
                        cond = self.FAIL
                    msg = self._build_call_msg(func_name, i, None, params)
                    msg = msg.replace("{value}", value1_name, 1)
                    msg = msg.replace("{value}", value2_name, 1)
                    try:
                        data = func(
                            gpu,
                            *[
                                value
                                if not isinstance(value, list)
                                else value1
                                if index == 0
                                else value2
                                for index, value in enumerate(params.values())
                            ],
                        )
                        self.print(msg, data)
                        self.check_ret("", "", cond)
                    except (amdsmi.AmdSmiLibraryException, amdsmi.AmdSmiParameterException) as e:
                        if value1_cond != self.PASS:
                            if self.check_ret(msg, e, value1_cond):
                                raise_exception = e
                        elif value2_cond != self.PASS:
                            if self.check_ret(msg, e, value2_cond):
                                raise_exception = e
                        else:
                            if self.check_ret(msg, e, cond):
                                raise_exception = e
                    self.print("")
        if raise_exception:
            raise raise_exception
        return

    def Test_Per_GPU_With_GPU(self, **kwargs):
        """
        Tests API per GPU per GPU with zero or more arguments

        Arguments:
            func_name: API to be executed
        Optional:
            param1_name: Name of parameter 1
            param2_name: Name of parameter 2
        """
        params = kwargs
        iterator = iter(params.items())
        func_name, func = next(iterator)
        del params[func_name]

        raise_exception = None
        for i in range(len(self.processors) + 1):
            if i < len(self.processors):
                gpu_i = self.processors[i]
                self.print_device_header(i)
            else:
                # bad gpu
                gpu_i = self.bad_gpu
                i = "invalid"
            for j in range(len(self.processors) + 1):
                if j < len(self.processors):
                    gpu_j = self.processors[j]
                    self.print_device_header(j)
                else:
                    # bad gpu
                    gpu_j = self.bad_gpu
                    j = "invalid"

                cond = self.PASS
                if i == "invalid" or j == "invalid" or i == j:
                    cond = self.FAIL
                msg = self._build_call_msg(func_name, i, j, params)
                try:
                    data = func(gpu_i, gpu_j, *[value for value in params.values()])
                    self.print(msg, data)
                    self.check_ret("", "", cond)
                except (amdsmi.AmdSmiLibraryException, amdsmi.AmdSmiParameterException) as e:
                    if self.check_ret(msg, e, cond):
                        raise_exception = e
                self.print("")
        if raise_exception:
            raise raise_exception
        return
