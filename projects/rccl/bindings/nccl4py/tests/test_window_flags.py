# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check Python window flags against RCCL on one GPU through ctypes.

GIN_ONLY succeeds alone and fails with COLL_SYMMETRIC. Each case runs in a
fresh process with NCCL_WIN_ENABLE=0, so the placeholder address is unused.
The GPU smoke harness runs this module; it also works without Cython::

    NCCL_LIBRARY=/path/to/librccl.so python3 test_window_flags.py -v
"""

import ctypes
import importlib.util
import os
import subprocess
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ADDR = 0x1000  # Registration is disabled before the child loads RCCL.
_SUCCESS, _INVALID_ARGUMENT = 0, 4  # ncclResult_t


def _window_flags():
    path = os.path.join(_HERE, os.pardir, "nccl", "core", "constants.py")
    spec = importlib.util.spec_from_file_location("_nccl4py_constants", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WindowFlag


def _librccl():
    explicit = os.environ.get("NCCL_LIBRARY")
    if explicit:
        # Let the loader resolve SONAMEs too, and report a broken explicit path.
        return ctypes.CDLL(explicit)
    rccl = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir, os.pardir))
    build = os.environ.get("RCCL_BUILD", os.path.join(rccl, "build", "release"))
    path = os.path.join(build, "librccl.so")
    if os.path.isfile(path):
        return ctypes.CDLL(path)
    raise unittest.SkipTest("librccl.so not found: set NCCL_LIBRARY or RCCL_BUILD")


def _check_registration(case):
    assert os.environ.get("NCCL_WIN_ENABLE") == "0"
    flags = _window_flags()
    lib = _librccl()
    count = ctypes.c_int()
    if lib.hipGetDeviceCount(ctypes.byref(count)) != 0 or count.value < 1:
        raise unittest.SkipTest("no GPU")
    check = unittest.TestCase()
    comm = ctypes.c_void_p()
    check.assertEqual(lib.ncclCommInitAll(ctypes.byref(comm), 1, None), _SUCCESS)
    try:
        register = lib.ncclCommWindowRegister
        register.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
        ]

        def result(flag, size=4096):
            win = ctypes.c_void_p()
            return register(comm, _ADDR, size, ctypes.byref(win), flag.value)

        if case == "control":
            check.assertEqual(result(flags.COLL_SYMMETRIC), _SUCCESS)
            check.assertEqual(result(flags.COLL_SYMMETRIC, size=0), _INVALID_ARGUMENT)
        else:
            gin_only = getattr(flags, "GIN_ONLY", None)
            check.assertIsNotNone(gin_only, "nccl.core.WindowFlag has no GIN_ONLY")
            check.assertEqual(result(gin_only), _SUCCESS)
            check.assertEqual(result(flags.COLL_SYMMETRIC | gin_only), _INVALID_ARGUMENT)
    finally:
        check.assertEqual(lib.ncclCommDestroy(comm), _SUCCESS)


class WindowFlagTest(unittest.TestCase):
    def run_case(self, case):
        env = dict(os.environ, NCCL_WIN_ENABLE="0")
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--child", case],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 77:
            self.skipTest(proc.stdout.strip())
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_control_window_register_error(self):
        self.run_case("control")

    def test_gin_only_window_flag_reaches_rccl(self):
        self.run_case("gin_only")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        if sys.argv[2] not in ("control", "gin_only"):
            raise ValueError("unknown window registration case")
        try:
            _check_registration(sys.argv[2])
        except unittest.SkipTest as exc:
            print(exc)
            sys.exit(77)
    else:
        result = unittest.main(exit=False).result
        if not result.wasSuccessful():
            sys.exit(1)
        sys.exit(77 if result.skipped or not result.testsRun else 0)
