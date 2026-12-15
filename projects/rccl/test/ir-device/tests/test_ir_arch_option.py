# *************************************************************************
#  * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#  *
#  * See LICENSE.txt for license information
#  ************************************************************************
"""IR_ARCH alias handling in bindings/ir/CMakeLists.txt.

Each case configures bindings/ir on its own (no RCCL build, no ROCm, no GPU;
`true` stands in for the LLVM tools) and runs a sequence of configures of one
build directory, checking the --offload-arch= of the generated bitcode and
LTO IR rules, and the IR_ARCH override message, after every step.
"""

import os
import re
import shutil
import subprocess

import pytest

_CMAKE = shutil.which("cmake")
_TRUE = shutil.which("true")
# A fixed generator, so a CMAKE_GENERATOR in the environment cannot change the result.
_GENERATOR = ("Unix Makefiles" if shutil.which("make") else
              "Ninja" if shutil.which("ninja") else None)

pytestmark = [
    pytest.mark.ir_arch,
    pytest.mark.skipif(_CMAKE is None or _TRUE is None or _GENERATOR is None,
                       reason="cmake, true, or make/ninja not found on PATH"),
]

_OFFLOAD_ARCH_RE = re.compile(r"--offload-arch=([^\s;\"]*)")
_TOOLS = ("CLANG", "OPT", "LLVM_DIS", "LLVM_AS")


def _generated_arches(build):
    """Return ({bitcode arches}, {LTO IR arches}) from the build tree's clang rules.

    The LTO IR rule is the one with -disable-llvm-passes; any generator writes
    each rule on one line.
    """
    bitcode, lto_ir = set(), set()
    for root, _, files in os.walk(build):
        for name in files:
            if name not in ("build.make", "build.ninja"):
                continue
            with open(os.path.join(root, name), errors="replace") as fh:
                for line in fh:
                    for arch in _OFFLOAD_ARCH_RE.findall(line):
                        (lto_ir if "-disable-llvm-passes" in line else bitcode).add(arch)
    return bitcode, lto_ir


# Each step is (extra -D definitions, expected arch); () is a plain reconfigure.
_IR = "IR_ARCH="
_CASES = {
    "fresh_ir_arch": [((_IR + "gfx942",), "gfx942")],
    "ir_arch_on_reconfigure": [
        ((), "gfx950"), ((_IR + "gfx942",), "gfx942"), ((), "gfx942")],
    "ir_arch_change_and_switch_back": [
        ((_IR + "gfx942",), "gfx942"), ((_IR + "gfx90a",), "gfx90a"),
        ((_IR + "gfx942",), "gfx942"), ((), "gfx942")],
    "empty_ir_arch_is_ignored": [
        ((_IR,), "gfx950"), ((_IR + "gfx942",), "gfx942"), ((_IR,), "gfx942"),
        ((), "gfx942")],
    "bitcode_lib_arch_then_same_ir_arch": [
        ((_IR + "gfx942",), "gfx942"), (("BITCODE_LIB_ARCH=gfx90a",), "gfx90a"),
        ((), "gfx90a"), ((_IR + "gfx942",), "gfx942")],
    "ir_arch_wins_on_one_command_line": [
        ((_IR + "gfx90a", "BITCODE_LIB_ARCH=gfx942"), "gfx90a"), ((), "gfx90a")],
}


@pytest.fixture
def configure(tmp_path, paths):
    """Return configure(defs) -> (CompletedProcess, arches) for one reused build directory."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(rccl_ir_arch_option LANGUAGES NONE)\n"
        f'add_subdirectory("{paths.IR_DIR}" ir)\n')
    build = tmp_path / "build"
    first = [True]

    def _configure(defs):
        argv = [_CMAKE, "-S", str(src), "-B", str(build)]
        if first[0]:
            argv += ["-G", _GENERATOR, "-DNCCL_EMIT_LLVM_IR=ON", "-DNCCL_EMIT_LTO_IR=ON"]
            argv += [f"-D{tool}_EXECUTABLE={_TRUE}" for tool in _TOOLS]
            first[0] = False
        argv += [f"-D{d}" for d in defs]
        proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True, timeout=120)
        return proc, _generated_arches(str(build))

    return _configure


@pytest.mark.parametrize("steps", list(_CASES.values()), ids=list(_CASES))
def test_ir_arch_sequence(configure, steps):
    cached = None
    for i, (defs, want) in enumerate(steps, 1):
        what = f"step {i} ({' '.join(defs) or 'plain reconfigure'})"
        given = dict(d.split("=", 1) for d in defs)
        ir_arch, before = given.get("IR_ARCH"), given.get("BITCODE_LIB_ARCH", cached)
        proc, (bitcode, lto_ir) = configure(defs)
        assert proc.returncode == 0, f"{what}: configure failed:\n{proc.stdout}"
        assert bitcode == {want}, (
            f"{what}: bitcode rule --offload-arch {sorted(bitcode)}, want {want}:\n{proc.stdout}")
        assert lto_ir == {want}, (
            f"{what}: LTO IR rule --offload-arch {sorted(lto_ir)}, want {want}:\n{proc.stdout}")
        said = [line for line in proc.stdout.splitlines() if "overrides BITCODE_LIB_ARCH" in line]
        want_said = ([f"-- RCCL IR: IR_ARCH={ir_arch} overrides BITCODE_LIB_ARCH={before}"]
                     if ir_arch and before not in (None, ir_arch) else [])
        assert said == want_said, (
            f"{what}: override message {said}, want {want_said}:\n{proc.stdout}")
        cached = want
