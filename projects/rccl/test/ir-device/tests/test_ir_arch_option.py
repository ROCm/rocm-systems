# *************************************************************************
#  * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#  *
#  * See LICENSE.txt for license information
#  ************************************************************************
"""IR_ARCH alias handling and LLVM tool lookup in bindings/ir/CMakeLists.txt,
and the llvm-dis and llvm-as choices of the standalone bindings/ir/Makefile.

Each case configures bindings/ir on its own (no RCCL build, no ROCm, no GPU;
`true` or stub scripts stand in for the LLVM tools). The IR_ARCH cases run a
sequence of configures of one build directory, checking the --offload-arch= of
the generated bitcode and LTO IR rules, and the IR_ARCH override message, after
every step. The tool lookup cases check which opt, llvm-dis and llvm-as a fake
ROCm install and a PATH holding other copies of them give. The Makefile cases
dry-run `make -n llvm_ir` against a fake ROCm LLVM.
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

def _stub_tools(bindir, names):
    """Create executable stubs named names in bindir."""
    bindir.mkdir(parents=True, exist_ok=True)
    for name in names:
        tool = bindir / name
        tool.write_text("#!/bin/sh\nexit 0\n")
        tool.chmod(0o755)


_TOOL_LINE_RE = re.compile(r"^-- RCCL IR: (clang|opt|llvm-dis|llvm-as) += (.*)$", re.M)
_ROCM, _PATH = "rocm", "path"

# (tools in ROCm's llvm/bin, {tool: (where it must come from, file name)}). PATH
# and CMAKE_PREFIX_PATH always hold another LLVM's amdclang++, opt, llvm-dis and
# llvm-as, standing in for a distribution or custom LLVM.
_TOOL_CASES = {
    "rocm_has_all": (("amdclang++", "opt", "llvm-dis", "llvm-as"),
                     {"clang": (_ROCM, "amdclang++"), "opt": (_ROCM, "opt"),
                      "llvm-dis": (_ROCM, "llvm-dis"), "llvm-as": (_ROCM, "llvm-as")}),
    "rocm_has_no_llvm_as": (("amdclang++", "opt", "llvm-dis"),
                            {"clang": (_ROCM, "amdclang++"), "opt": (_ROCM, "opt"),
                             "llvm-dis": (_ROCM, "llvm-dis"), "llvm-as": (_ROCM, "opt")}),
    "rocm_has_no_llvm_dis_or_as": (("amdclang++", "opt"),
                                   {"clang": (_ROCM, "amdclang++"), "opt": (_ROCM, "opt"),
                                    "llvm-dis": (_ROCM, "opt"), "llvm-as": (_ROCM, "opt")}),
    "rocm_has_none": (("amdclang++",),
                      {"clang": (_ROCM, "amdclang++"), "opt": (_PATH, "opt"),
                       "llvm-dis": (_PATH, "llvm-dis"), "llvm-as": (_PATH, "llvm-as")}),
}


def _disassemble_rule_lines(build):
    """Return generated build rule lines that produce librccl_device.ll."""
    lines = []
    for root, _, files in os.walk(build):
        for name in files:
            if name not in ("build.make", "build.ninja"):
                continue
            with open(os.path.join(root, name), errors="replace") as fh:
                for line in fh:
                    if "librccl_device.bc.optimized" in line and "librccl_device.ll" in line:
                        lines.append(line.strip())
    return lines


@pytest.mark.skipif(os.name != "posix", reason="the tool stubs are shell scripts")
@pytest.mark.parametrize("rocm_subdir", ["llvm/bin", "lib/llvm/bin"],
                         ids=["llvm_bin", "lib_llvm_bin"])
@pytest.mark.parametrize("rocm_tools, want", list(_TOOL_CASES.values()), ids=list(_TOOL_CASES))
def test_llvm_tools_come_from_rocm(tmp_path, paths, rocm_subdir, rocm_tools, want):
    rocm = tmp_path / "rocm"
    prefix = tmp_path / "prefix"
    dirs = {_ROCM: rocm / rocm_subdir, _PATH: prefix / "bin"}
    _stub_tools(dirs[_ROCM], rocm_tools)
    _stub_tools(dirs[_PATH], ("amdclang++", "opt", "llvm-dis", "llvm-as"))
    src = tmp_path / "src"
    src.mkdir()
    (src / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(rccl_ir_tools LANGUAGES NONE)\n"
        f'add_subdirectory("{paths.IR_DIR}" ir)\n')
    env = dict(os.environ, PATH=f"{dirs[_PATH]}{os.pathsep}{os.environ.get('PATH', '')}")
    build = tmp_path / "build"
    proc = subprocess.run(
        [_CMAKE, "-S", str(src), "-B", str(build), "-G", _GENERATOR,
         "-DNCCL_EMIT_LLVM_IR=ON", f"-DROCM_PATH={rocm}", f"-DCMAKE_PREFIX_PATH={prefix}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
        timeout=120, env=env)
    assert proc.returncode == 0, f"configure failed:\n{proc.stdout}"
    found = dict(_TOOL_LINE_RE.findall(proc.stdout))
    for tool, (where, name) in want.items():
        assert found.get(tool) == str(dirs[where] / name), (
            f"{tool}: {found.get(tool)}, want {dirs[where] / name}:\n{proc.stdout}")
    dis_lines = _disassemble_rule_lines(str(build))
    assert dis_lines, f"no disassemble rule found in {build}"
    dis_where, dis_name = want["llvm-dis"]
    dis_cmd = f"{dirs[dis_where] / dis_name}{' -S' if dis_name == 'opt' else ''}"
    # The input must follow the command directly, so llvm-dis -S does not match llvm-dis.
    dis_re = re.compile(r"(?:^|\s)" + re.escape(dis_cmd) + r" \S*librccl_device\.bc\.optimized -o ")
    assert any(dis_re.search(line) for line in dis_lines), (
        f"disassemble rule {dis_lines}, want {dis_cmd!r} on librccl_device.bc.optimized")


# rocm_has_only_clang_and_opt is stock ROCm 7.0.2's llvm/bin.
@pytest.mark.parametrize("rocm_tools, want_dis", [
    (("clang++", "opt", "llvm-dis", "llvm-nm"), ("llvm-dis",)),
    (("clang++", "opt"), ("opt", "-S")),
], ids=["rocm_has_no_llvm_as", "rocm_has_only_clang_and_opt"])
def test_conftest_does_not_require_llvm_dis_or_as(tmp_path, monkeypatch, rocm_tools, want_dis):
    """conftest._find_llvm_bin and _missing_static_prerequisite accept a ROCm
    without llvm-dis or llvm-as, _llvm_dis_cmd falls back to opt -S, and only
    callers asking for llvm-nm (ir_artifacts) need it."""
    import importlib.util

    conftest_path = os.path.join(os.path.dirname(__file__), "conftest.py")
    spec = importlib.util.spec_from_file_location("_ir_device_conftest", conftest_path)
    conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conftest)

    rocm = tmp_path / "rocm"
    llvm_bin = rocm / "llvm" / "bin"
    _stub_tools(llvm_bin, rocm_tools)
    hipify_inc = tmp_path / "build" / "hipify" / "src" / "include"
    hipify_inc.mkdir(parents=True)
    monkeypatch.setattr(conftest, "ROCM_PATH", str(rocm))
    monkeypatch.setattr(conftest, "AMDCLANGPP", str(rocm / "bin" / "amdclang++"))
    monkeypatch.setattr(conftest, "HIPIFY_INC", str(hipify_inc))
    found = conftest._find_llvm_bin()
    assert found == str(llvm_bin)
    monkeypatch.setattr(conftest, "LLVM_BIN", found)
    assert conftest._missing_static_prerequisite() is None
    nm_reason = conftest._missing_static_prerequisite(extra_tools=("llvm-nm",))
    assert (nm_reason is None) == ("llvm-nm" in rocm_tools), nm_reason
    assert conftest._llvm_dis_cmd(found) == [str(llvm_bin / want_dis[0]), *want_dis[1:]]


_MAKE = shutil.which("make")


# The standalone Makefile: the tools its disassemble (.bc.optimized -> .ll) and
# assemble (.ll -> librccl_device.bc) steps run.
@pytest.mark.skipif(_MAKE is None or os.name != "posix", reason="needs make and shell-script stubs")
@pytest.mark.parametrize("rocm_tools, want_dis, want_as", [
    (("clang++", "opt", "llvm-dis", "llvm-as"), "llvm-dis", "llvm-as"),
    (("clang++", "opt", "llvm-dis"), "llvm-dis", "opt"),
    (("clang++", "opt"), "opt -S", "opt"),
], ids=["rocm_has_all", "rocm_has_no_llvm_as", "rocm_has_no_llvm_dis_or_as"])
def test_makefile_llvm_tools_come_from_rocm(tmp_path, paths, rocm_tools, want_dis, want_as):
    rocm_llvm = tmp_path / "llvm"
    _stub_tools(rocm_llvm / "bin", rocm_tools)
    # A tool variable in the environment would win over the Makefile's ?= default.
    env = {k: v for k, v in os.environ.items() if k not in ("CLANG", "OPT", "LLVM_DIS", "LLVM_AS")}
    proc = subprocess.run(
        [_MAKE, "-n", "-C", paths.IR_DIR, "llvm_ir", f"ROCM_LLVM={rocm_llvm}",
         f"BUILDDIR={tmp_path / 'build'}", "NCCL_EMIT_LLVM_IR=1"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
        timeout=120, env=env)
    assert proc.returncode == 0, f"make -n llvm_ir failed:\n{proc.stdout}"
    obj = tmp_path / "build" / "obj" / "llvm_ir"
    optimized, ll = obj / "librccl_device.bc.optimized", obj / "librccl_device.ll"
    bitcode = tmp_path / "build" / "lib" / "librccl_device.bc"
    dis = [line for line in proc.stdout.splitlines() if line.endswith(f"-o {ll}")]
    assert dis == [f"{rocm_llvm / 'bin' / want_dis} {optimized} -o {ll}"], proc.stdout
    final = [line for line in proc.stdout.splitlines() if line.endswith(f"-o {bitcode}")]
    assert final == [f"{rocm_llvm / 'bin' / want_as} {ll} -o {bitcode}"], proc.stdout
