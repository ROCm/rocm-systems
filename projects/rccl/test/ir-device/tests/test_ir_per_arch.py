# *************************************************************************
#  * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#  *
#  * See LICENSE.txt for license information
#  ************************************************************************
"""Per-arch bitcode (BITCODE_LIB_ARCHS) and the GIN backends compiled into it.

Configures bindings/ir on its own, as test_ir_arch_option.py does (no RCCL
build, no ROCm, no GPU; `true` stands in for the LLVM tools), and dry-runs the
standalone Makefile, then reads the generated clang rules:

  * every arch in BITCODE_LIB_ARCHS, plus BITCODE_LIB_ARCH, gets its own
    clang rule and lib/librccl_device.<arch>.bc;
  * CMake removes a lib/librccl_device.<arch>.bc it emitted for an arch no
    longer listed and keeps other per-arch files; the Makefile's llvm_ir keeps
    them all (the ir-device suite shares a CMake build's lib/), its clean
    removes them;
  * with ENABLE_ROCSHMEM_GIN (and the rocSHMEM sdma/ headers) the library
    compiles the proxy and Anvil SDMA GIN backends, never rocSHMEM GDA, and
    searches the staged sdma/ header directory; without it, proxy only. The
    Makefile reads that from the build's rccl_gin_config.h and refuses to
    build when it says SDMA but the sdma/ headers are not staged.
"""

import os
import re
import shutil
import subprocess

import pytest

_CMAKE = shutil.which("cmake")
_MAKE = shutil.which("make")
_TRUE = shutil.which("true")
_GENERATOR = ("Unix Makefiles" if _MAKE else "Ninja" if shutil.which("ninja") else None)
_TOOLS = ("CLANG", "OPT", "LLVM_DIS", "LLVM_AS")

pytestmark = pytest.mark.ir_arch

_ARCH_RE = re.compile(r"--offload-arch=([^\s;\"]*)")
_GIN_RE = re.compile(r"-DNCCL_GIN_([A-Z_]+)_ENABLE=([01])")


def _clang_rules(text):
    """{arch: {gin backend: 0|1}, ...} and the anvil_sdma -I flag per arch."""
    rules = {}
    for line in text.splitlines():
        arch = _ARCH_RE.search(line)
        if not arch or "-disable-llvm-passes" in line:
            continue
        rules[arch.group(1)] = (dict(_GIN_RE.findall(line)),
                                "nccl_device/gin/anvil_sdma" in line)
    return rules


@pytest.fixture
def configure(tmp_path, paths):
    if _CMAKE is None or _TRUE is None or _GENERATOR is None:
        pytest.skip("cmake, true, or make/ninja not found on PATH")

    def _configure(*defs):
        src, build = tmp_path / "src", tmp_path / "build"
        src.mkdir(exist_ok=True)
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(rccl_ir_per_arch LANGUAGES NONE)\n"
            f'add_subdirectory("{paths.IR_DIR}" ir)\n')
        argv = [_CMAKE, "-S", str(src), "-B", str(build), "-G", _GENERATOR,
                "-DNCCL_EMIT_LLVM_IR=ON"]
        argv += [f"-D{tool}_EXECUTABLE={_TRUE}" for tool in _TOOLS]
        argv += [f"-D{d}" for d in defs]
        proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True, timeout=120)
        assert proc.returncode == 0, proc.stdout
        text = []
        for root, _, files in os.walk(build):
            for name in files:
                if name in ("build.make", "build.ninja"):
                    with open(os.path.join(root, name), errors="replace") as fh:
                        text.append(fh.read())
        return proc.stdout, "\n".join(text)

    return _configure


def test_cmake_one_rule_and_file_per_arch(configure):
    _, rules = configure("BITCODE_LIB_ARCH=gfx950", "BITCODE_LIB_ARCHS=gfx942;gfx950;gfx1250")
    assert set(_clang_rules(rules)) == {"gfx942", "gfx950", "gfx1250"}
    for arch in ("gfx942", "gfx950", "gfx1250"):
        assert f"librccl_device.{arch}.bc" in rules, arch
    # BITCODE_LIB_ARCH keeps the historical intermediate paths.
    assert "obj/llvm_ir/librccl_device.bc.unoptimized" in rules
    assert "obj/llvm_ir/gfx942/librccl_device.bc.unoptimized" in rules
    # Its per-arch file is built in its own objdir, not copied from
    # lib/librccl_device.bc, which the ir-device suite's Makefile rewrites for
    # whatever ARCH it runs against the same build tree.
    assert "obj/llvm_ir/gfx950/librccl_device.bc.unoptimized" in rules
    assert not re.search(r"copy\S* \S*/lib/librccl_device\.bc\s", rules)


def _lib_after_gfx1100_build(libdir):
    """lib/ after this build emitted gfx950, gfx942 and gfx1100, and the other
    build system (CMake or the Makefile) emitted gfx1250 into the same lib/."""
    libdir.mkdir(parents=True, exist_ok=True)
    for name in ("librccl_device.bc", "librccl_device.gfx942.bc", "librccl_device.gfx950.bc",
                 "librccl_device.gfx1100.bc", "librccl_device.gfx1250.bc"):
        (libdir / name).write_text("")


_KEPT = ["librccl_device.bc", "librccl_device.gfx1250.bc",
         "librccl_device.gfx942.bc", "librccl_device.gfx950.bc"]


def test_cmake_removes_per_arch_bitcode_it_no_longer_builds(configure, tmp_path):
    configure("BITCODE_LIB_ARCH=gfx950", "BITCODE_LIB_ARCHS=gfx942;gfx1100")
    lib = tmp_path / "build" / "lib"
    _lib_after_gfx1100_build(lib)
    out, _ = configure("BITCODE_LIB_ARCH=gfx950", "BITCODE_LIB_ARCHS=gfx942")
    assert "RCCL IR: removing librccl_device.gfx1100.bc" in out
    assert sorted(p.name for p in lib.iterdir()) == _KEPT


def test_cmake_gin_proxy_only_without_rocshmem(configure):
    out, rules = configure("BITCODE_LIB_ARCH=gfx942")
    assert _clang_rules(rules) == {
        "gfx942": ({"PROXY": "1", "ANVIL_SDMA": "0", "ROCSHMEM_GDA": "0"}, False)}
    assert "RCCL IR: GIN       = proxy (" in out


def test_cmake_gin_proxy_and_sdma_with_rocshmem(configure, tmp_path):
    out, rules = configure("BITCODE_LIB_ARCH=gfx942", "BITCODE_LIB_ARCHS=gfx1250",
                           "ENABLE_ROCSHMEM_GIN=ON", f"ROCSHMEM_SOURCE_DIR={tmp_path}")
    want = ({"PROXY": "1", "ANVIL_SDMA": "1", "ROCSHMEM_GDA": "0"}, True)
    assert _clang_rules(rules) == {"gfx942": want, "gfx1250": want}
    assert "RCCL IR: GIN       = proxy + anvil_sdma" in out


def _make_dry_run(paths, builddir, *args, goal="llvm_ir"):
    if _MAKE is None:
        pytest.skip("make not found on PATH")
    os.makedirs(os.path.join(builddir, "hipify", "src", "include"), exist_ok=True)
    proc = subprocess.run([_MAKE, "-n", "-C", paths.IR_DIR, f"BUILDDIR={builddir}", *args,
                           goal],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True, timeout=120)
    assert proc.returncode == 0, proc.stdout
    return proc.stdout


def test_makefile_one_rule_per_arch(paths, tmp_path):
    out = _make_dry_run(paths, str(tmp_path), "BITCODE_LIB_ARCH=gfx950",
                        "BITCODE_LIB_ARCHS=gfx942 gfx950 gfx1250")
    assert set(_clang_rules(out)) == {"gfx942", "gfx950", "gfx1250"}
    assert f"cp -f {tmp_path}/lib/librccl_device.bc {tmp_path}/lib/librccl_device.gfx950.bc" in out
    for arch in ("gfx942", "gfx1250"):
        assert f"-o {tmp_path}/lib/librccl_device.{arch}.bc" in out, arch


def test_makefile_keeps_other_per_arch_bitcode_until_clean(paths, tmp_path):
    # The ir-device suite runs llvm_ir once per ARCH against a CMake build's lib/.
    _lib_after_gfx1100_build(tmp_path / "lib")
    out = _make_dry_run(paths, str(tmp_path), "BITCODE_LIB_ARCH=gfx942")
    assert "rm " not in out
    assert f"{tmp_path}/lib/librccl_device.gfx*.bc" in _make_dry_run(
        paths, str(tmp_path), goal="clean")


def _write_gin_config(builddir, sdma):
    """The rccl_gin_config.h src/CMakeLists.txt generates into the hipify tree."""
    gin = builddir / "hipify" / "src" / "include" / "nccl_device" / "gin"
    gin.mkdir(parents=True, exist_ok=True)
    (gin / "rccl_gin_config.h").write_text(
        "#ifndef RCCL_GIN_CONFIG_H_\n#define RCCL_GIN_CONFIG_H_\n\n"
        f"#define NCCL_GIN_ROCSHMEM_GDA_AVAILABLE {sdma}\n"
        f"#define NCCL_GIN_ANVIL_SDMA_AVAILABLE {sdma}\n\n#endif\n")


def _stage_sdma_headers(builddir):
    sdma = builddir / "include" / "nccl_device" / "gin" / "anvil_sdma" / "sdma"
    sdma.mkdir(parents=True)
    (sdma / "anvil_device.hpp").write_text("")


def _make_preflight(paths, builddir, *args):
    """Run (not dry-run) the Makefile's check_hipify preflight."""
    if _MAKE is None:
        pytest.skip("make not found on PATH")
    os.makedirs(os.path.join(builddir, "hipify", "src", "include"), exist_ok=True)
    return subprocess.run([_MAKE, "-C", paths.IR_DIR, f"BUILDDIR={builddir}", *args,
                           "check_hipify"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True, timeout=120)


_PROXY_ONLY = ({"PROXY": "1", "ANVIL_SDMA": "0", "ROCSHMEM_GDA": "0"}, False)
_PROXY_AND_SDMA = ({"PROXY": "1", "ANVIL_SDMA": "1", "ROCSHMEM_GDA": "0"}, True)


def test_makefile_gin_sdma_follows_the_build_config(paths, tmp_path):
    # NCCL_GIN_ANVIL_SDMA_AVAILABLE decides, not stray staged headers.
    _stage_sdma_headers(tmp_path)
    _write_gin_config(tmp_path, 0)
    assert _clang_rules(_make_dry_run(paths, str(tmp_path)))["gfx950"] == _PROXY_ONLY
    _write_gin_config(tmp_path, 1)
    assert _clang_rules(_make_dry_run(paths, str(tmp_path)))["gfx950"] == _PROXY_AND_SDMA
    assert _make_preflight(paths, tmp_path).returncode == 0


def test_makefile_refuses_sdma_build_without_the_sdma_headers(paths, tmp_path):
    # hipify_all does not stage the sdma/ headers; an ENABLE_ROCSHMEM_GIN build
    # must not quietly get a proxy-only bitcode.
    _write_gin_config(tmp_path, 1)
    proc = _make_preflight(paths, tmp_path)
    assert proc.returncode != 0, proc.stdout
    assert "copy_sdma_device_headers" in proc.stdout, proc.stdout
    proc = _make_preflight(paths, tmp_path, "RCCL_IR_GIN_ANVIL_SDMA=0")
    assert proc.returncode == 0, proc.stdout


def test_makefile_gin_sdma_follows_staged_headers(paths, tmp_path):
    # A build tree without rccl_gin_config.h falls back to the staged headers.
    proxy_only = _make_dry_run(paths, str(tmp_path))
    assert _clang_rules(proxy_only)["gfx950"] == _PROXY_ONLY
    _stage_sdma_headers(tmp_path)
    with_sdma = _make_dry_run(paths, str(tmp_path))
    assert _clang_rules(with_sdma)["gfx950"] == _PROXY_AND_SDMA
