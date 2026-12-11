# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# ABI compatibility.
#
# When a user pins amdsmi_interface.py from one ROCm version against a
# libamd_smi.so from another, the contract we promise is:
#   * Common amdsmi_* symbols still in the older .so keep working.
#   * Symbols added in a newer wrapper but missing from the older .so
#     fail cleanly via ctypes' AttributeError -- no silent corruption,
#     no fake success.
#   * If the .so cannot be loaded at all, importing the wrapper still
#     succeeds (degraded mode) so doc/lint tooling keeps working; the
#     first call into a wrapped symbol raises OSError with a diagnostic.
#
# These tests pin those guarantees without needing a real older .so on
# disk. AMDSMI_LIB_OVERRIDE forces the loader to a path of our choosing,
# and ctypes.CDLL is monkey-patched to a FakeCDLL that simulates the
# library surface.

import _ctypes
import ast
import builtins
import ctypes
import importlib
import importlib.util
import os
import re
import shutil
import struct
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock
from types import ModuleType, SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_py_interface() -> Path:
    """Directory holding amdsmi_wrapper.py, across source and installed layouts.

    Resolution order is deliberate: the wheel-loader tests copy this wrapper
    expecting the committed system variant (``_AMDSMI_ALLOW_SYSTEM_FALLBACK =
    True``), so it must NOT resolve to a coexisting pip wheel's wrapper (which
    ships the flag flipped to ``False``).

      1. ``py-interface/`` in the source checkout.
      2. The co-installed ``share/amd_smi/amdsmi`` copy (installed alongside the
         tests, always the system variant, and immune to a wheel shadowing
         ``import amdsmi`` on sys.path).
      3. Only then the imported ``amdsmi`` package, as a last resort.
    """
    candidates = [REPO_ROOT / "py-interface", REPO_ROOT / "amdsmi"]
    try:
        import amdsmi

        candidates.append(Path(amdsmi.__file__).resolve().parent)
    except ImportError:
        pass
    for cand in candidates:
        if (cand / "amdsmi_wrapper.py").is_file():
            return cand
    return candidates[0]


PY_INTERFACE = _find_py_interface()


class FakeCDLL:
    """Stand-in for a real ctypes.CDLL bound to libamd_smi.so.

    Exposes only the curated `available_symbols` set; everything else
    raises AttributeError (matching the dlsym-NULL behaviour of a real
    ctypes.CDLL when the .so does not export the requested symbol).
    """

    def __init__(self, path, mode=0, available_symbols=None):
        if mode & getattr(os, "RTLD_NOLOAD", 0):
            raise OSError("%s: not loaded" % path)
        self._path = path
        self._mode = mode
        self._available = set(available_symbols or ())
        self._cache = {}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self._available:
            # Mirrors ctypes' AttributeError when dlsym returns NULL --
            # the wrapper must propagate this cleanly, NOT silently.
            raise AttributeError("%s: undefined symbol: %s" % (self._path, name))
        if name not in self._cache:
            # Return a callable that mimics a ctypes function pointer
            # well enough that the wrapper's `restype = ...` /
            # `argtypes = [...]` assignments don't blow up.
            class _FakeFn:
                __slots__ = ("restype", "argtypes")

                def __init__(self):
                    self.restype = None
                    self.argtypes = []

                def __call__(self, *a, **kw):
                    return 0  # AMDSMI_STATUS_SUCCESS

            self._cache[name] = _FakeFn()
        return self._cache[name]


# A curated stable subset that has shipped in every ROCm 6.x amdsmi.so.
# These are the ABI-stable surface we promise older-.so users.
STABLE_SYMBOLS = {
    "amdsmi_init",
    "amdsmi_shut_down",
    "amdsmi_get_processor_handles",
    "amdsmi_get_socket_handles",
    "amdsmi_get_lib_version",
    "amdsmi_status_code_to_string",
    "amdsmi_free_name_value_pairs",
}


def _scan_unguarded_bindings() -> set:
    """Return amdsmi_* names bound at wrapper module top level, outside any
    try/except.

    These bindings REQUIRE the symbol to exist in the loaded .so (otherwise
    ``import amdsmi_wrapper`` itself raises), so every name here must be in
    STABLE_SYMBOLS or older-.so users cannot import the wrapper at all.

    Parsed with ``ast`` rather than a line regex so reflowing the generated
    wrapper cannot change the result: only assignments that sit directly in
    the module body are inspected; anything nested in an ``ast.Try`` (i.e.
    guarded) is excluded by construction.
    """
    tree = ast.parse((PY_INTERFACE / "amdsmi_wrapper.py").read_text())
    unguarded = set()
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign):
            continue
        value = stmt.value
        if (
            isinstance(value, ast.Attribute)
            and value.attr.startswith("amdsmi_")
            and isinstance(value.value, ast.Subscript)
            and isinstance(value.value.value, ast.Name)
            and value.value.value.id == "_libraries"
        ):
            unguarded.add(value.attr)
    return unguarded


def _import_fresh_wrapper() -> ModuleType:
    """(Re)import amdsmi_wrapper.py from PY_INTERFACE, returning the module."""
    if str(PY_INTERFACE) not in sys.path:
        sys.path.insert(0, str(PY_INTERFACE))
    sys.modules.pop("amdsmi_wrapper", None)
    return importlib.import_module("amdsmi_wrapper")


class _Patch:
    """Tiny context manager: patch ctypes.CDLL to a FakeCDLL factory."""

    def __init__(self, available):
        self._available = available
        self._orig = None

    def __enter__(self):
        self._orig = ctypes.CDLL
        self._orig_dlltype = ctypes.cdll._dlltype
        available = self._available
        ctypes.CDLL = lambda path, mode=0: FakeCDLL(path, mode, available)
        ctypes.cdll._dlltype = ctypes.CDLL
        return self

    def __exit__(self, *exc):
        ctypes.CDLL = self._orig
        ctypes.cdll._dlltype = self._orig_dlltype


class _LibOverrideEnvMixin:
    """Pin AMDSMI_LIB_OVERRIDE for the test, then restore the prior env.

    Snapshots the variable so a test can never leak it into the rest of the
    suite, and drops the cached wrapper module so the next import re-runs the
    loader.
    """

    OVERRIDE_PATH = "/tmp/amdsmi-fake-libamd_smi.so"

    def setUp(self):
        self._saved_override = os.environ.get("AMDSMI_LIB_OVERRIDE")
        os.environ["AMDSMI_LIB_OVERRIDE"] = self.OVERRIDE_PATH

    def tearDown(self):
        if self._saved_override is None:
            os.environ.pop("AMDSMI_LIB_OVERRIDE", None)
        else:
            os.environ["AMDSMI_LIB_OVERRIDE"] = self._saved_override
        sys.modules.pop("amdsmi_wrapper", None)


class AbiCompatTest(_LibOverrideEnvMixin, unittest.TestCase):
    """Wrapper handles old-.so / missing-symbol scenarios without surprises."""

    def test_override_routes_through_loader(self):
        # AMDSMI_LIB_OVERRIDE must be honoured so the rest of these tests
        # (and ABI-debug workflows in the field) can swap libraries.
        with _Patch(STABLE_SYMBOLS):
            w = _import_fresh_wrapper()
        self.assertEqual(
            w._loaded_lib_path,
            self.OVERRIDE_PATH,
            "AMDSMI_LIB_OVERRIDE was ignored: %r" % w._loaded_lib_path,
        )

    def test_stable_symbols_resolve_against_older_so(self):
        # Simulate a user with an OLDER/mismatched .so loaded: it exports only
        # the stable subset, none of the newer symbols. The contract is:
        #   * every common (stable) symbol the user requests still works, and
        #   * a symbol the older .so does not export fails cleanly, not silently.
        with _Patch(STABLE_SYMBOLS):
            w = _import_fresh_wrapper()
        lib = w._libraries["libamd_smi.so"]
        self.assertIsInstance(lib, FakeCDLL)

        # Common symbols resolve and are callable against the older .so.
        for sym in STABLE_SYMBOLS:
            self.assertTrue(hasattr(w, sym), "wrapper lost stable symbol %s" % sym)
            fn = getattr(lib, sym)
            self.assertEqual(fn(), 0, "stable symbol %s not callable against older .so" % sym)

        # A newer symbol the older .so lacks must raise, not return a no-op.
        with self.assertRaises(AttributeError):
            lib.amdsmi_get_gpu_a_future_only_symbol()

    def test_unguarded_bindings_are_stable(self):
        # Contract: any amdsmi_* binding the wrapper performs WITHOUT a
        # try/except guard MUST be in STABLE_SYMBOLS, or `import amdsmi`
        # against an older .so will fail at module-import time. This is
        # the real ABI gate; STABLE_SYMBOLS by itself is just a list and
        # cannot catch the case where someone adds a new unguarded binding
        # for a symbol that only exists in newer .so revisions.
        unguarded = _scan_unguarded_bindings()
        # Guard against the scan itself silently matching nothing (e.g. the
        # generator renames the "_libraries" binding): an empty result would
        # trivially satisfy the assertion below and turn this gate into a no-op.
        self.assertTrue(
            unguarded,
            "scan found no unguarded amdsmi_* bindings -- the wrapper layout "
            "changed and _scan_unguarded_bindings() needs updating, otherwise "
            "this ABI gate no longer checks anything.",
        )
        unstable = unguarded - STABLE_SYMBOLS
        self.assertFalse(
            unstable,
            "wrapper has unguarded bindings for non-stable symbol(s): %s -- "
            "either wrap them in try/except AttributeError or add to "
            "STABLE_SYMBOLS in this test (and the corresponding ABI promise)." % sorted(unstable),
        )

    def test_missing_symbol_fails_cleanly_not_silently(self):
        # When the .so does NOT export a symbol, ctypes raises
        # AttributeError. The wrapper must surface that, not silently
        # treat the symbol as a no-op or return a fake handle.
        with _Patch(STABLE_SYMBOLS):
            w = _import_fresh_wrapper()
            # Pull the live FakeCDLL out of the wrapper.
            fake = w._libraries["libamd_smi.so"]
            self.assertIsInstance(fake, FakeCDLL)
            with self.assertRaises(AttributeError):
                fake.amdsmi_some_symbol_that_was_added_in_a_future_release()

    def test_degraded_import_when_library_unavailable(self):
        # If ctypes.CDLL outright fails (no library at all), importing
        # the wrapper must STILL succeed -- doc/lint tooling depends on
        # this. _loaded_lib_path is None and _libraries['libamd_smi.so']
        # is the diagnostic sentinel.
        orig = ctypes.CDLL

        def _fail(path, mode=0):
            raise OSError("no such file: %s" % path)

        ctypes.CDLL = _fail
        try:
            w = _import_fresh_wrapper()
        finally:
            ctypes.CDLL = orig
        self.assertIsNone(w._loaded_lib_path, "_loaded_lib_path must be None on load failure")
        sentinel = w._libraries["libamd_smi.so"]
        self.assertIsInstance(
            sentinel, w._MissingLibrary, "load failure must yield _MissingLibrary sentinel"
        )
        # Calling any wrapped function on the sentinel raises OSError
        # with a diagnostic, not a silent no-op.
        with self.assertRaises(OSError):
            sentinel.amdsmi_init()
        # And the sentinel honestly reports unknown attrs as AttributeError
        # (no truthy claim of arbitrary symbol presence).
        with self.assertRaises(AttributeError):
            getattr(sentinel, "definitely_not_an_amdsmi_function")

    def test_every_exported_name_is_defined(self):
        # `from amdsmi.amdsmi_wrapper import *` raises AttributeError on the
        # first __all__ entry the module does not define.
        orig = ctypes.CDLL

        def _fail(path, mode=0):
            raise OSError("no such file: %s" % path)

        ctypes.CDLL = _fail
        try:
            w = _import_fresh_wrapper()
        finally:
            ctypes.CDLL = orig
        self.assertEqual([name for name in w.__all__ if not hasattr(w, name)], [])


WRAPPER_SRC = PY_INTERFACE / "amdsmi_wrapper.py"
DISABLE_SYSTEM_FALLBACK_TOOL = REPO_ROOT / "tools" / "disable_system_fallback.py"


def _import_wrapper_from(dir_path: str, module_name: str) -> ModuleType:
    """Import a copied amdsmi_wrapper.py from dir_path under a unique name."""
    wrapper = Path(dir_path) / "amdsmi_wrapper.py"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, wrapper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WheelLoaderContractTest(unittest.TestCase):
    """The pip-wheel loader contract: prefer the bundled libamd_smi_python.so
    (case 2), and refuse to fall back to a system library when the bundle is
    missing -- the property that stops a wheel from silently loading an
    unrelated system libamd_smi.so (e.g. PyTorch's)."""

    def setUp(self):
        self._saved_override = os.environ.pop("AMDSMI_LIB_OVERRIDE", None)
        self._tmp = Path(tempfile.mkdtemp(prefix="amdsmi-loader-"))
        if WRAPPER_SRC.is_file():
            shutil.copy(WRAPPER_SRC, self._tmp / "amdsmi_wrapper.py")
        self._modname = "amdsmi_wrapper_contract_%d" % id(self)

    def tearDown(self):
        if self._saved_override is not None:
            os.environ["AMDSMI_LIB_OVERRIDE"] = self._saved_override
        sys.modules.pop(self._modname, None)
        shutil.rmtree(self._tmp, ignore_errors=True)

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_bundled_python_so_is_preferred(self):
        bundled = self._tmp / "libamd_smi_python.so"
        bundled.write_bytes(b"")  # presence is all the loader checks
        attempted = []
        orig = ctypes.CDLL

        def _record(path, mode=0):
            attempted.append(str(path))
            return FakeCDLL(path, mode, STABLE_SYMBOLS)

        ctypes.CDLL = _record
        try:
            mod = _import_wrapper_from(self._tmp, self._modname)
        finally:
            ctypes.CDLL = orig
        self.assertEqual(mod._loaded_lib_path, str(bundled))
        self.assertTrue(attempted, "loader never called ctypes.CDLL")
        self.assertEqual(attempted[0], str(bundled), "bundled .so was not the first load attempt")

    @unittest.skipUnless(
        WRAPPER_SRC.is_file() and DISABLE_SYSTEM_FALLBACK_TOOL.is_file(),
        "wrapper or disable_system_fallback.py not found (installed layout)",
    )
    def test_wheel_refuses_system_fallback_when_bundle_missing(self):
        wrapper = self._tmp / "amdsmi_wrapper.py"
        subprocess.check_call([sys.executable, str(DISABLE_SYSTEM_FALLBACK_TOOL), str(wrapper)])
        mod = _import_wrapper_from(self._tmp, self._modname)
        self.assertFalse(mod._AMDSMI_ALLOW_SYSTEM_FALLBACK)
        # No bundled .so beside the wrapper and no override: the loader must
        # raise rather than load a system libamd_smi.so.
        with self.assertRaises(OSError) as ctx:
            mod._load_library()
        self.assertIn("refusing to fall back", str(ctx.exception))

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_relocatable_unloadable_lib_falls_through_to_system(self):
        # TheRock relocatable layout: wrapper at <root>/share/amd_smi/amdsmi,
        # library at <root>/lib. A present-but-unloadable relocatable .so
        # (missing deps -> OSError) must fall through to the system SONAME
        # rather than shadow it.
        import re as _re

        soname = _re.search(r'_AMDSMI_LIB_SONAME = "([^"]+)"', WRAPPER_SRC.read_text()).group(1)
        pkg = self._tmp / "share" / "amd_smi" / "amdsmi"
        pkg.mkdir(parents=True)
        shutil.copy(WRAPPER_SRC, pkg / "amdsmi_wrapper.py")
        reloc = self._tmp / "lib" / soname
        reloc.parent.mkdir()
        reloc.write_bytes(b"")  # present, but CDLL will raise below
        attempted = []
        orig = ctypes.CDLL

        def _cdll(path, mode=0):
            attempted.append(str(path))
            if str(path) == str(reloc):
                raise OSError("simulated missing dependency")
            return FakeCDLL(path, mode, STABLE_SYMBOLS)

        ctypes.CDLL = _cdll
        try:
            mod = _import_wrapper_from(str(pkg), self._modname)
        finally:
            ctypes.CDLL = orig
        # the relocatable path was tried, then the loader fell through to the
        # bare system SONAME instead of returning a broken/_MissingLibrary.
        self.assertIn(str(reloc), attempted)
        self.assertEqual(mod._loaded_lib_path, mod._AMDSMI_LIB_SONAME)

    def _sdk_core_site(self, rocm_sdk_core=True):
        import re as _re

        soname = _re.search(r'_AMDSMI_LIB_SONAME = "([^"]+)"', WRAPPER_SRC.read_text()).group(1)
        site = self._tmp / "site-packages"
        pkg = site / "amdsmi"
        pkg.mkdir(parents=True)
        text = WRAPPER_SRC.read_text()
        if rocm_sdk_core:
            flag = "_AMDSMI_ROCM_SDK_CORE = False"
            self.assertEqual(text.count(flag), 1)
            text = text.replace(flag, "_AMDSMI_ROCM_SDK_CORE = True")
        (pkg / "amdsmi_wrapper.py").write_text(text)
        sdk_core = site / "_rocm_sdk_core"
        (sdk_core / "lib").mkdir(parents=True)
        (sdk_core / "__init__.py").write_text("")
        sdk_lib = sdk_core / "lib" / soname
        sdk_lib.write_bytes(b"")
        return site, pkg, sdk_lib

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_rocm_sdk_core_library_found_from_site_packages(self):
        # The module installed or copied into site-packages beside TheRock's
        # rocm-sdk-core wheel must load _rocm_sdk_core/lib/<SONAME>, without
        # importing _rocm_sdk_core, so a restrictive import guard cannot stop it.
        site, pkg, sdk_lib = self._sdk_core_site()
        sys.path.insert(0, str(site))
        try:
            with _ProfileModeLikeGuard(), _Patch(STABLE_SYMBOLS):
                mod = _import_wrapper_from(str(pkg), self._modname)
        finally:
            sys.path.remove(str(site))
        self.assertEqual(mod._loaded_lib_path, str(sdk_lib))
        self.assertNotIn("_rocm_sdk_core", sys.modules)

    def _import_with(self, site, pkg, cdll, hook=None):
        sys.path.insert(0, str(site))
        orig, orig_dlltype = ctypes.CDLL, ctypes.cdll._dlltype
        ctypes.cdll._dlltype = cdll
        ctypes.CDLL = hook or cdll
        try:
            return _import_wrapper_from(str(pkg), self._modname)
        finally:
            ctypes.CDLL, ctypes.cdll._dlltype = orig, orig_dlltype
            sys.path.remove(str(site))

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_rocm_sdk_core_copy_never_loads_system_library(self):
        # rocm-sdk-core's copy must not pair with a system libamd_smi.so from
        # another release when its own library cannot be loaded.
        site, pkg, sdk_lib = self._sdk_core_site()
        attempted = []

        def _cdll(path, mode=0):
            attempted.append(str(path))
            if str(path) == str(sdk_lib):
                raise OSError("simulated missing dependency")
            return FakeCDLL(path, mode, STABLE_SYMBOLS)

        mod = self._import_with(site, pkg, _cdll)
        self.assertIn(str(sdk_lib), attempted)
        self.assertNotIn(mod._AMDSMI_LIB_SONAME, attempted)
        self.assertIsNone(mod._loaded_lib_path)
        self.assertIn("simulated missing dependency", str(mod._libraries["libamd_smi.so"]._err))

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_system_copy_ignores_rocm_sdk_core(self):
        # Without TheRock's flag (the rpm/deb copy) the loader keeps today's
        # order and never picks up a rocm-sdk-core library from sys.path.
        site, pkg, sdk_lib = self._sdk_core_site(rocm_sdk_core=False)
        attempted = []

        def _cdll(path, mode=0):
            attempted.append(str(path))
            return FakeCDLL(path, mode, STABLE_SYMBOLS)

        mod = self._import_with(site, pkg, _cdll)
        self.assertNotIn(str(sdk_lib), attempted)
        self.assertEqual(mod._loaded_lib_path, mod._AMDSMI_LIB_SONAME)

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_copy_without_flag_falls_back_to_rocm_sdk_core(self):
        # A module copied beside rocm-sdk-core without TheRock's flag tries the
        # system library first, then rocm-sdk-core's.
        site, pkg, sdk_lib = self._sdk_core_site(rocm_sdk_core=False)
        attempted = []

        def _cdll(path, mode=0):
            attempted.append(str(path))
            if str(path) != str(sdk_lib):
                raise OSError("%s: cannot open shared object file" % path)
            return FakeCDLL(path, mode, STABLE_SYMBOLS)

        mod = self._import_with(site, pkg, _cdll)
        self.assertLess(attempted.index(mod._AMDSMI_LIB_SONAME), attempted.index(str(sdk_lib)))
        self.assertEqual(mod._loaded_lib_path, str(sdk_lib))

    @unittest.skipUnless(
        WRAPPER_SRC.is_file() and hasattr(os, "RTLD_NOLOAD"), "needs the wrapper and RTLD_NOLOAD"
    )
    def test_loaded_candidate_is_reused_before_a_plain_load(self):
        # Under PyTorch's import hook a plain load can be redirected to another
        # libamd_smi; asking for the candidate with RTLD_NOLOAD first returns
        # the copy PyTorch already loaded.
        site, pkg, sdk_lib = self._sdk_core_site()
        attempted = []

        def _cdll(path, mode=0):
            attempted.append((str(path), bool(mode & os.RTLD_NOLOAD)))
            if mode & os.RTLD_NOLOAD and str(path) == str(sdk_lib):
                return FakeCDLL(path, 0, STABLE_SYMBOLS)
            raise OSError("not loaded")

        mod = self._import_with(site, pkg, _cdll)
        self.assertEqual(attempted, [(str(sdk_lib), True)])
        self.assertEqual(mod._loaded_lib_path, str(sdk_lib))

    @unittest.skipUnless(
        WRAPPER_SRC.is_file() and hasattr(os, "RTLD_NOLOAD"), "needs the wrapper and RTLD_NOLOAD"
    )
    def test_plain_load_is_not_redirected_by_ctypes_hook(self):
        # With nothing loaded, PyTorch 2.14's hook sends any libamd_smi.so*
        # open to $ROCM_HOME's copy; the rocm-sdk-core copy must still load
        # the file it asked for, not a same-version system library.
        site, pkg, sdk_lib = self._sdk_core_site()
        system_lib = str(self._tmp / "rocm" / "lib" / "libamd_smi.so")
        plain = lambda path, mode=0: FakeCDLL(path, mode, STABLE_SYMBOLS)

        def _hook(path, mode=0):
            if Path(path).name.startswith("libamd_smi.so"):
                path = system_lib
            return plain(path, mode)

        mod = self._import_with(site, pkg, plain, hook=_hook)
        self.assertEqual(mod._loaded_lib_path, str(sdk_lib))
        self.assertEqual(mod._libraries["libamd_smi.so"]._path, str(sdk_lib))

    @unittest.skipUnless(
        WRAPPER_SRC.is_file() and hasattr(os, "RTLD_NOLOAD"), "needs the wrapper and RTLD_NOLOAD"
    )
    def test_loaded_system_library_is_reused_before_a_plain_soname_load(self):
        # Without TheRock's flag the SONAME lookup also asks for a loaded copy
        # first, so PyTorch's hook cannot load a second one beside it.
        site, pkg, sdk_lib = self._sdk_core_site(rocm_sdk_core=False)
        attempted = []

        def _cdll(path, mode=0):
            attempted.append((str(path), bool(mode & os.RTLD_NOLOAD)))
            if mode & os.RTLD_NOLOAD and str(path) == "libamd_smi.so.27":
                return FakeCDLL(path, 0, STABLE_SYMBOLS)
            raise OSError("not loaded")

        mod = self._import_with(site, pkg, _cdll)
        self.assertEqual(attempted, [("libamd_smi.so.27", True)])
        self.assertEqual(mod._loaded_lib_path, mod._AMDSMI_LIB_SONAME)

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_empty_sys_path_entry_is_the_working_directory(self):
        # "" is the working directory (python -c, python -m), so a
        # _rocm_sdk_core found only there must still be used.
        site, pkg, sdk_lib = self._sdk_core_site()
        cwd = os.getcwd()
        os.chdir(site)
        sys.path.insert(0, "")
        try:
            with _Patch(STABLE_SYMBOLS):
                mod = _import_wrapper_from(str(pkg), self._modname)
        finally:
            sys.path.remove("")
            os.chdir(cwd)
        self.assertEqual(Path(mod._loaded_lib_path).resolve(), sdk_lib.resolve())

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_rocm_sdk_core_copy_names_the_missing_library(self):
        site, pkg, sdk_lib = self._sdk_core_site()
        sdk_lib.unlink()
        sys.path.insert(0, str(site))
        try:
            with _Patch(STABLE_SYMBOLS):
                mod = _import_wrapper_from(str(pkg), self._modname)
        finally:
            sys.path.remove(str(site))
        self.assertIsNone(mod._loaded_lib_path)
        self.assertIn(str(sdk_lib), str(mod._libraries["libamd_smi.so"]._err))

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root ignores permissions")
    def test_unusable_sys_path_entries_are_skipped(self):
        # The import system skips non-str and unreadable sys.path entries, so
        # the _rocm_sdk_core lookup must not fail on them either.
        site, pkg, sdk_lib = self._sdk_core_site()
        locked = self._tmp / "locked"
        (locked / "inner").mkdir(parents=True)
        locked.chmod(0)
        entries = [b"/nonexistent", str(locked / "inner"), str(site)]
        sys.path[:0] = entries
        try:
            with _Patch(STABLE_SYMBOLS):
                mod = _import_wrapper_from(str(pkg), self._modname)
        finally:
            del sys.path[: len(entries)]
            locked.chmod(0o700)
        self.assertEqual(mod._loaded_lib_path, str(sdk_lib))

    def _versioned_cdll(self, versions, attempted):
        class _Versioned(FakeCDLL):
            @property
            def _handle(self):
                return self._path

            def __getattr__(self, name):
                if name != "amdsmi_get_lib_version":
                    return FakeCDLL.__getattr__(self, name)
                major, minor = versions[self._path]

                def _get(buf):
                    buf[0], buf[1] = major, minor
                    return 0

                return _get

        def _cdll(path, mode=0):
            attempted.append(str(path))
            return _Versioned(str(path), mode, STABLE_SYMBOLS)

        return _cdll

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_newer_library_is_rejected(self):
        # SONAME 27 grew structs between minor releases, so a module must not
        # bind a library newer than the build it came from.
        site, pkg, sdk_lib = self._sdk_core_site()
        (pkg / "_version.py").write_text('__version__ = "27.1.0+abc"\n')
        attempted = []
        cdll = self._versioned_cdll({str(sdk_lib): (27, 2)}, attempted)
        with mock.patch.object(_ctypes, "dlclose", create=True) as dlclose:
            mod = self._import_with(site, pkg, cdll)
        self.assertIsNone(mod._loaded_lib_path)
        self.assertIn("27.2", str(mod._libraries["libamd_smi.so"]._err))
        dlclose.assert_called_once_with(str(sdk_lib))

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_older_library_warns(self):
        site, pkg, sdk_lib = self._sdk_core_site()
        (pkg / "_version.py").write_text('__version__ = "27.2.0"\n')
        attempted = []
        with self.assertWarns(UserWarning):
            mod = self._import_with(
                site, pkg, self._versioned_cdll({str(sdk_lib): (27, 1)}, attempted)
            )
        self.assertEqual(mod._loaded_lib_path, str(sdk_lib))

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_newer_system_library_is_closed_before_the_fallback(self):
        # Without TheRock's flag a newer library found by SONAME is refused and
        # closed, and rocm-sdk-core's library is loaded instead.
        site, pkg, sdk_lib = self._sdk_core_site(rocm_sdk_core=False)
        (pkg / "_version.py").write_text('__version__ = "27.1.0"\n')
        attempted = []
        cdll = self._versioned_cdll({sdk_lib.name: (27, 2), str(sdk_lib): (27, 1)}, attempted)
        with mock.patch.object(_ctypes, "dlclose", create=True) as dlclose:
            mod = self._import_with(site, pkg, cdll)
        self.assertEqual(mod._loaded_lib_path, str(sdk_lib))
        dlclose.assert_called_once_with(sdk_lib.name)


class DisableSystemFallbackToolTest(unittest.TestCase):
    """tools/disable_system_fallback.py flips the loader flag exactly once."""

    @unittest.skipUnless(
        WRAPPER_SRC.is_file() and DISABLE_SYSTEM_FALLBACK_TOOL.is_file(),
        "wrapper or disable_system_fallback.py not found (installed layout)",
    )
    def test_flag_flipped_and_double_run_guarded(self):
        tmp = Path(tempfile.mkdtemp(prefix="amdsmi-disable-"))
        try:
            wrapper = tmp / "amdsmi_wrapper.py"
            shutil.copy(WRAPPER_SRC, wrapper)
            self.assertIn("_AMDSMI_ALLOW_SYSTEM_FALLBACK = True", wrapper.read_text())
            subprocess.check_call([sys.executable, str(DISABLE_SYSTEM_FALLBACK_TOOL), str(wrapper)])
            patched = wrapper.read_text()
            self.assertIn("_AMDSMI_ALLOW_SYSTEM_FALLBACK = False", patched)
            self.assertNotIn("_AMDSMI_ALLOW_SYSTEM_FALLBACK = True", patched)
            # Anchor is gone now -> a second run is a no-op (idempotent), so a
            # rebuild that reuses the already-flipped staged wrapper succeeds.
            rc = subprocess.call([sys.executable, str(DISABLE_SYSTEM_FALLBACK_TOOL), str(wrapper)])
            self.assertEqual(rc, 0)
            self.assertIn("_AMDSMI_ALLOW_SYSTEM_FALLBACK = False", wrapper.read_text())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @unittest.skipUnless(
        WRAPPER_SRC.is_file() and DISABLE_SYSTEM_FALLBACK_TOOL.is_file(),
        "wrapper or disable_system_fallback.py not found (installed layout)",
    )
    def test_ambiguous_wrapper_fails_loud(self):
        # Neither the True anchor nor exactly one False replacement present:
        # the tool must refuse (non-zero exit) rather than stage a wheel with
        # an ambiguous loader-fallback flag.
        tmp = Path(tempfile.mkdtemp(prefix="amdsmi-disable-"))
        try:
            wrapper = tmp / "amdsmi_wrapper.py"
            text = WRAPPER_SRC.read_text().replace(
                "_AMDSMI_ALLOW_SYSTEM_FALLBACK = True", "_AMDSMI_ALLOW_SYSTEM_FALLBACK_UNSET = True"
            )
            wrapper.write_text(text)
            rc = subprocess.call([sys.executable, str(DISABLE_SYSTEM_FALLBACK_TOOL), str(wrapper)])
            self.assertNotEqual(rc, 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


GENERATOR_TOOL = REPO_ROOT / "tools" / "generator.py"

# amdsmi_dimm_power_t as clang2py writes it, before the generator's own passes.
_CLANG2PY_DIMM_POWER = textwrap.dedent(
    """\
    import ctypes

    class struct_dimm_power(ctypes.Structure):
        pass

    struct_dimm_power._pack_ = 1 # source:False
    struct_dimm_power._fields_ = [
        ('power', ctypes.c_uint16, 15),
        ('PADDING_0', ctypes.c_uint8, 1),
        ('update_rate', ctypes.c_uint16, 9),
        ('PADDING_1', ctypes.c_uint8, 7),
        ('dimm_addr', ctypes.c_uint16, 8),
        ('PADDING_2', ctypes.c_uint8, 8),
    ]
    """
)


def _load_generator() -> ModuleType:
    """Import tools/generator.py with a stub ctypeslib, so clang2py never runs."""
    clang2py = ModuleType("ctypeslib.clang2py")
    clang2py.main = None
    stubs = {"ctypeslib": ModuleType("ctypeslib"), "ctypeslib.clang2py": clang2py}
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location("amdsmi_generator", GENERATOR_TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _ms_bitfield_layout_problems(fields) -> list:
    """Bit-fields that MSVC rules (_layout_ = 'ms', used from Python 3.14) place differently.

    Accepts only units filled exactly by bit-fields of their own size, as the generator writes them,
    and reads only the declarations, so the answer is the same on every Python version.
    """
    problems = []
    unit_bits = used = 0
    for field in list(fields) + [("<end of struct>", None)]:
        name = field[0]
        bits = field[2] if len(field) > 2 else None
        size_bits = ctypes.sizeof(field[1]) * 8 if bits is not None else 0
        new_unit = bits is None or size_bits != unit_bits or used == unit_bits
        if new_unit and used not in (0, unit_bits):
            problems.append("%s: the unit before it holds %d of %d bits" % (name, used, unit_bits))
        elif new_unit and 0 < unit_bits < size_bits and used + bits <= size_bits:
            problems.append("%s: Python before 3.14 widens the unit before it" % name)
        if bits is None:
            unit_bits = used = 0
            continue
        if new_unit:
            unit_bits, used = size_bits, 0
        if used + bits > unit_bits:
            problems.append("%s: %d bits do not fit its %d-bit unit" % (name, bits, unit_bits))
        used += bits
    return problems


def _parse_fields(lines) -> list:
    """Turn "('name', ctypes.c_type[, bits])" lines into _fields_ tuples."""
    fields = []
    for line in lines:
        name, ctype, bits = re.match(r"\('(\w+)', ctypes\.(\w+)(?:, (\d+))?\)$", line).groups()
        fields.append((name, getattr(ctypes, ctype)) + ((int(bits),) if bits else ()))
    return fields


class WrapperBitfieldLayoutTest(_LibOverrideEnvMixin, unittest.TestCase):
    """The checked-in wrapper keeps the C bit-field layout on every Python version."""

    def test_ms_structs_fill_whole_bitfield_units(self):
        with _Patch(STABLE_SYMBOLS):
            w = _import_fresh_wrapper()
        seen, problems = set(), []
        for value in vars(w).values():
            if (
                isinstance(value, type)
                and issubclass(value, ctypes.Structure)
                and value.__dict__.get("_layout_") == "ms"
                and id(value) not in seen
            ):
                seen.add(id(value))
                problems += [
                    "%s.%s" % (value.__name__, problem)
                    for problem in _ms_bitfield_layout_problems(value._fields_)
                ]
        self.assertGreater(len(seen), 100, "found too few 'ms' structs to check")
        self.assertEqual(problems, [])

    def test_check_flags_layouts_that_differ(self):
        u8, u16 = ctypes.c_uint8, ctypes.c_uint16
        # amdsmi_dimm_power_t as generated before the padding fix.
        mixed_padding = [("power", u16, 15), ("PADDING_0", u8, 1), ("update_rate", u16, 9)]
        # Size 4 before Python 3.14, 3 from 3.14.
        widened = [("a", u8, 8), ("b", u16, 8), ("c", u16, 8)]
        # amdsmi_dimm_power_t's first 32 bits as generated now.
        whole_units = [
            ("power", u16, 15),
            ("PADDING_0", u16, 1),
            ("update_rate", u16, 9),
            ("PADDING_1", u16, 7),
        ]
        self.assertNotEqual(_ms_bitfield_layout_problems(mixed_padding), [])
        self.assertNotEqual(_ms_bitfield_layout_problems(widened), [])
        self.assertEqual(_ms_bitfield_layout_problems(whole_units), [])


@unittest.skipUnless(sys.version_info >= (3, 14), "Python before 3.14 ignores _layout_")
class WrapperDimmStructDecodeTest(_LibOverrideEnvMixin, unittest.TestCase):
    """The DIMM structs decode byte images laid out as the C compiler lays them out."""

    def _struct(self, name):
        with _Patch(STABLE_SYMBOLS):
            return getattr(_import_fresh_wrapper(), name)

    def test_power(self):
        power_t = self._struct("struct_amdsmi_dimm_power_t")
        self.assertEqual(ctypes.sizeof(power_t), 6)
        # power:15 in the first 16-bit unit, update_rate:9 in the second, dimm_addr at byte 4.
        record = power_t.from_buffer_copy(struct.pack("<HHBx", 0x5234, 0x155, 0xAB))
        self.assertEqual(
            (record.power, record.update_rate, record.dimm_addr), (0x5234, 0x155, 0xAB)
        )

    def test_thermal(self):
        thermal_t = self._struct("struct_amdsmi_dimm_thermal_t")
        self.assertEqual(ctypes.sizeof(thermal_t), 12)
        self.assertEqual(thermal_t.temp.offset, 8)
        record = thermal_t.from_buffer_copy(struct.pack("<HHB3xf", 0x5A5, 0x155, 0xAB, 42.5))
        self.assertEqual(
            (record.sensor, record.update_rate, record.dimm_addr, record.temp),
            (0x5A5, 0x155, 0xAB, 42.5),
        )


@unittest.skipUnless(GENERATOR_TOOL.is_file(), "generator.py not found (installed layout)")
class GeneratorBitfieldPaddingTest(unittest.TestCase):
    """tools/generator.py types each PADDING bit-field like the unit it completes."""

    def _unify(self, fields):
        tmp = Path(tempfile.mkdtemp(prefix="amdsmi-padding-"))
        try:
            path = tmp / "fields.py"
            path.write_text("".join("    %s,\n" % field for field in fields))
            _load_generator().unify_bitfield_padding(str(path))
            return [line.strip().rstrip(",") for line in path.read_text().splitlines()]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_units_are_matched_by_size_not_type_name(self):
        fields = [
            "('a', ctypes.c_ubyte, 3)",
            "('PADDING_0', ctypes.c_uint32, 29)",
            "('b', ctypes.c_ushort, 15)",
            "('PADDING_1', ctypes.c_uint8, 1)",
            "('c', ctypes.c_bool, 1)",
            "('PADDING_2', ctypes.c_uint8, 7)",
            "('t', ctypes.c_float)",
            "('u', ctypes.c_unknown, 3)",
            "('PADDING_3', ctypes.c_uint8, 5)",
        ]
        self.assertEqual(
            self._unify(fields),
            [
                "('a', ctypes.c_ubyte, 3)",
                "('PADDING_0', ctypes.c_ubyte, 5)",
                "('PADDING_0_1', ctypes.c_ubyte, 8)",
                "('PADDING_0_2', ctypes.c_ubyte, 8)",
                "('PADDING_0_3', ctypes.c_ubyte, 8)",
                "('b', ctypes.c_ushort, 15)",
                "('PADDING_1', ctypes.c_ushort, 1)",
                "('c', ctypes.c_bool, 1)",
                "('PADDING_2', ctypes.c_uint8, 7)",
                "('t', ctypes.c_float)",
                "('u', ctypes.c_unknown, 3)",
                "('PADDING_3', ctypes.c_uint8, 5)",
            ],
        )

    def test_output_keeps_the_c_layout(self):
        # struct { unsigned char a : 3; unsigned int b; }: b at offset 4, 8 bytes.
        lines = self._unify(
            [
                "('a', ctypes.c_ubyte, 3)",
                "('PADDING_0', ctypes.c_uint32, 29)",
                "('b', ctypes.c_uint32)",
            ]
        )
        fields = _parse_fields(lines)
        # Python ignores _layout_ before 3.14, so check the declarations too.
        self.assertEqual(_ms_bitfield_layout_problems(fields), [])
        self.assertEqual(sum(f[2] for f in fields if f[0].startswith("PADDING_0")), 29)

        class Record(ctypes.Structure):
            _pack_ = 1
            _layout_ = "ms"
            _fields_ = fields

        self.assertEqual((Record.b.offset, ctypes.sizeof(Record)), (4, 8))

    def test_wider_padding_splits_into_the_open_unit_size(self):
        # amdsmi_dimm_thermal_t: 24 padding bits after an 8-bit field in a
        # 16-bit unit fill that unit and one more.
        fields = _parse_fields(
            self._unify(
                [
                    "('dimm_addr', ctypes.c_uint16, 8)",
                    "('PADDING_2', ctypes.c_uint32, 24)",
                    "('temp', ctypes.c_float)",
                ]
            )
        )
        self.assertEqual(_ms_bitfield_layout_problems(fields), [])
        self.assertEqual(
            [(name, ctype, bits) for name, ctype, bits in fields[1:3]],
            [("PADDING_2", ctypes.c_uint16, 8), ("PADDING_2_1", ctypes.c_uint16, 16)],
        )

    def test_padding_that_leaves_a_unit_partly_filled_raises(self):
        # 8 + 32 bits in 16-bit units end with a unit that holds 8 of its 16 bits.
        with self.assertRaisesRegex(RuntimeError, "partly filled"):
            self._unify(["('a', ctypes.c_uint16, 8)", "('PADDING_0', ctypes.c_uint32, 32)"])

    def test_a_plain_field_closes_the_open_unit(self):
        # x is a plain field, so it closes a's unit and PADDING_0 keeps its own type.
        fields = [
            "('a', ctypes.c_uint16, 16)",
            "('x', ctypes.c_uint32)",
            "('PADDING_0', ctypes.c_uint8, 8)",
            "('y', ctypes.c_uint8)",
        ]
        self.assertEqual(self._unify(fields), fields)

    def test_a_bit_field_after_a_plain_field_starts_its_own_unit(self):
        # b does not join a's half-full unit across x, so PADDING_0 fills b's unit and one more.
        fields = [
            "('a', ctypes.c_uint16, 8)",
            "('x', ctypes.c_uint32)",
            "('b', ctypes.c_uint16, 8)",
            "('PADDING_0', ctypes.c_uint32, 24)",
        ]
        self.assertEqual(
            self._unify(fields),
            [
                "('a', ctypes.c_uint16, 8)",
                "('x', ctypes.c_uint32)",
                "('b', ctypes.c_uint16, 8)",
                "('PADDING_0', ctypes.c_uint16, 8)",
                "('PADDING_0_1', ctypes.c_uint16, 16)",
            ],
        )

    def _assert_finished(self, wrapper_source):
        namespace = {}
        exec(wrapper_source, namespace)
        record = namespace["struct_dimm_power"]
        self.assertEqual(record.__dict__.get("_layout_"), "ms")
        self.assertEqual(_ms_bitfield_layout_problems(record._fields_), [])
        self.assertEqual(ctypes.sizeof(record), 6)

    def test_finish_wrapper_unifies_padding_and_sets_ms_layout(self):
        # Dropping either step from finish_wrapper() fails here.
        tmp = Path(tempfile.mkdtemp(prefix="amdsmi-finish-"))
        try:
            path = tmp / "wrapper.py"
            path.write_text(_CLANG2PY_DIMM_POWER)
            _load_generator().finish_wrapper(str(path))
            source = path.read_text()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self._assert_finished(source)

    def test_main_finishes_the_wrapper(self):
        # main() with clang and clang2py stubbed out; dropping its
        # finish_wrapper() call fails here.
        generator = _load_generator()
        tmp = Path(tempfile.mkdtemp(prefix="amdsmi-main-"))
        try:
            header = tmp / "amdsmi.h"
            header.write_text("#define AMDSMI_LIB_VERSION_MAJOR 27\n")
            output = tmp / "amdsmi_wrapper.py"

            def clang2py(arguments):
                Path(arguments[arguments.index("-o") + 1]).write_text(_CLANG2PY_DIMM_POWER)

            argv = ["generator.py", "-o", str(output), "-i", str(header), "-l", "libamd_smi.so"]
            clang = mock.Mock(return_value=SimpleNamespace(stdout=""))
            with mock.patch.multiple(generator, clangToPy=clang2py, run=clang):
                with mock.patch.object(sys, "argv", argv):
                    generator.main()
            source = output.read_text()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self._assert_finished(source)


def _stdlib_top_level_names() -> frozenset:
    """Top-level stdlib module names, computed without sys.stdlib_module_names.

    That attribute is 3.10+, but pyproject declares ``requires-python >=3.6``
    and CI runs a 3.6-3.15 matrix, so deriving the set from ``sysconfig`` keeps
    the guard test running on every leg instead of skipping the older half.
    """
    names = set(sys.builtin_module_names)
    stdlib = sysconfig.get_paths().get("stdlib")
    if stdlib:
        for base in (stdlib, os.path.join(stdlib, "lib-dynload")):
            try:
                entries = os.listdir(base)
            except OSError:
                continue
            for entry in entries:
                top = entry.split(".")[0]
                if top.isidentifier():
                    names.add(top)
    return frozenset(names)


STDLIB_TOP_LEVEL = _stdlib_top_level_names()


class _ProfileModeLikeGuard:
    """Minimal clone of rocprofiler-compute's profile-mode import guard.

    Allows stdlib plus a small ROCm whitelist; every other top-level package
    raises ImportError (the parent class, not ModuleNotFoundError) from both
    the meta_path finder and the builtins.__import__ hook. rocm_sdk is
    deliberately left off the whitelist so a stray third-party import in the
    loader is caught here.
    """

    _ALLOWED = frozenset({"amdsmi", "amdsmi_wrapper", "amdsmi_interface", "hip", "rocprofv3"})

    def __enter__(self):
        sys.meta_path.insert(0, self)
        self._real_import = builtins.__import__
        builtins.__import__ = self._guarded_import
        return self

    def __exit__(self, *exc):
        builtins.__import__ = self._real_import
        if self in sys.meta_path:
            sys.meta_path.remove(self)

    def _forbid(self, fullname):
        top = fullname.split(".")[0]
        if top in STDLIB_TOP_LEVEL or top in self._ALLOWED:
            return
        raise ImportError("forbidden package in profile mode: %s" % top)

    def find_spec(self, fullname, path, target=None):
        self._forbid(fullname)
        return None

    def _guarded_import(self, name, *args, **kwargs):
        # An already-imported module needs no load path, so re-importing it
        # must not trip the guard: the window is process-wide and any tracer,
        # plugin or background thread may re-import something benign.
        if name not in sys.modules:
            level = args[3] if len(args) > 3 else kwargs.get("level", 0)
            if level == 0:
                self._forbid(name)
        return self._real_import(name, *args, **kwargs)


class RestrictiveImportGuardTest(_LibOverrideEnvMixin, unittest.TestCase):
    """Importing the wrapper must survive a hostile import environment.

    Reproduces the downstream break where the loader did ``import rocm_sdk`` in
    its search path but caught only ``(ModuleNotFoundError, FileNotFoundError)``;
    a profile-mode guard raised a bare ImportError that escaped and aborted
    ``import amdsmi``. rocm_sdk is kept off the whitelist so such an import is
    rejected here rather than in downstream TheRock CI.

    Coverage is split deliberately. AMDSMI_LIB_OVERRIDE short-circuits
    ``_load_library()`` at step 1, so an override-based test only exercises
    module-level statements and step 1 -- it can never reach step 3, the
    relocatable-ROCm-tree branch, which is exactly where a rocm_sdk import
    would live (rocm_sdk *is* TheRock's relocatable-tree package). The second
    test therefore runs with no override so the loader walks steps 2-4.
    """

    def test_module_scope_survives_restrictive_import_guard(self):
        # Scope: module-level statements plus _load_library() step 1 only.
        with _ProfileModeLikeGuard(), _Patch(STABLE_SYMBOLS):
            w = _import_fresh_wrapper()
        self.assertEqual(
            w._loaded_lib_path,
            self.OVERRIDE_PATH,
            "wrapper module scope or the AMDSMI_LIB_OVERRIDE branch failed "
            "under a restrictive import guard -- an unguarded third-party "
            "import likely crept in above the loader",
        )

    @unittest.skipUnless(WRAPPER_SRC.is_file(), "amdsmi_wrapper.py not found")
    def test_relocatable_branch_survives_restrictive_import_guard(self):
        # TheRock relocatable layout: wrapper at <root>/share/amd_smi/amdsmi,
        # library at <root>/lib. With no override the loader walks steps 2-4
        # and must resolve the relocatable .so under the guard.
        import re as _re

        del os.environ["AMDSMI_LIB_OVERRIDE"]
        soname = _re.search(r'_AMDSMI_LIB_SONAME = "([^"]+)"', WRAPPER_SRC.read_text()).group(1)
        tmp = Path(tempfile.mkdtemp(prefix="amdsmi-guard-"))
        modname = "amdsmi_wrapper_guard_%d" % id(self)
        try:
            pkg = tmp / "share" / "amd_smi" / "amdsmi"
            pkg.mkdir(parents=True)
            shutil.copy(WRAPPER_SRC, pkg / "amdsmi_wrapper.py")
            reloc = tmp / "lib" / soname
            reloc.parent.mkdir()
            reloc.write_bytes(b"")  # presence is all the loader checks
            with _ProfileModeLikeGuard(), _Patch(STABLE_SYMBOLS):
                mod = _import_wrapper_from(str(pkg), modname)
            # Resolving to the relocatable path (not the bare SONAME, not the
            # _MissingLibrary sentinel) proves step 3 both ran and completed.
            self.assertEqual(
                mod._loaded_lib_path,
                str(reloc),
                "the relocatable-tree branch of _load_library() did not resolve "
                "under a restrictive import guard -- an unguarded third-party "
                "import likely crept back into the load path",
            )
        finally:
            sys.modules.pop(modname, None)
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
