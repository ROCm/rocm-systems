import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


RCCL_ROOT = Path(__file__).resolve().parents[4]
MODULE = RCCL_ROOT / "cmake" / "DeviceLinkerFatObject.cmake"
STAGING_MODULE = RCCL_ROOT / "cmake" / "NcclDeviceHeaders.cmake"

# Stands in for amdclang++: drops `-x hip` and --offload-arch, and compiles the rest as C with cc.
FAKE_CLANG = """
import os, sys
args, skip = [], False
for arg in sys.argv[1:]:
    if skip or arg.startswith("--offload-arch="):
        skip = False
        continue
    if arg == "-x":
        skip = True
        continue
    args.append(arg)
os.execvp("cc", ["cc", "-x", "c"] + args)
"""


def _cmake_version():
    """CMake's (major, minor), or None when cmake is missing or its version is unreadable."""
    if not shutil.which("cmake"):
        return None
    done = subprocess.run(["cmake", "--version"], capture_output=True, text=True)
    match = re.search(r"cmake version (\d+)\.(\d+)", done.stdout)
    return (int(match.group(1)), int(match.group(2))) if match else None


# dl_add_fat_object adds a depfile only on CMake >= 3.20.
@unittest.skipUnless(shutil.which("ninja") and (_cmake_version() or (0, 0)) >= (3, 20),
                     "needs cmake >= 3.20 and ninja on PATH")
class DeviceLinkerFatObjectCMakeTest(unittest.TestCase):
    """dl_add_fat_object lists only the source as a DEPENDS, so without a
    compiler depfile a header edit leaves the fat object stale. Configures a
    small Ninja project with stand-ins for what DeviceLinker.cmake provides and
    checks the generated build statements.
    """

    def _configure(self, calls, check=True):
        """Configure a project that calls dl_add_fat_object with `calls`.

        Returns build.ninja's text, or the CompletedProcess with check=False.
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            src = Path(temp_dir) / "src"
            sub = src / "sub"
            build = Path(temp_dir) / "build"
            sub.mkdir(parents=True)
            for name in ("a.cpp", "b.cpp", "c.cpp"):
                (sub / name).write_text("")
            # As in RCCL: a minimum below 3.20 leaves CMP0116 unset, and src/CMakeLists.txt
            # includes DeviceLinker.cmake from a subdirectory, the only place CMake warns about it.
            (src / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\n"
                "project(probe NONE)\n"
                "add_subdirectory(sub)\n"
            )
            (sub / "CMakeLists.txt").write_text(
                'set(DEVICE_BUILD_DIR "${CMAKE_BINARY_DIR}/device_build")\n'
                "set(DL_CLANG clang)\n"
                "set(DL_GPU_TARGETS gfx942)\n"
                "set(DL_TARGET_ID_gfx942 gfx942)\n"
                "set(DL_OFFLOAD_ARCH_FLAGS --offload-arch=gfx942)\n"
                "function(dl_fat_object_flags OUT_VAR)\n"
                '  set(${OUT_VAR} "" PARENT_SCOPE)\n'
                "endfunction()\n"
                f'include("{MODULE.as_posix()}")\n'
                f"{calls}\n"
                "add_custom_target(fat_objects ALL DEPENDS ${DEVICE_LINKER_OBJECTS})\n"
            )
            done = subprocess.run(["cmake", "-G", "Ninja", "-Wdev", "-S", str(src), "-B", str(build)],
                                  check=check, capture_output=True, text=True)
            if not check:
                return done
            self.assertNotIn("CMP0116", done.stderr)
            return (build / "build.ninja").read_text()

    def _build_block(self, ninja, name):
        """The build statement that produces device_build/<name>.o, with its variables."""
        match = re.search(r"^build device_build/" + re.escape(name) + r"\.o[^\n]*: CUSTOM_COMMAND[^\n]*\n(?:  [^\n]*\n)*",
                          ninja, re.MULTILINE)
        self.assertIsNotNone(match, f"no build statement for {name}.o")
        return match.group(0)

    def test_every_fat_object_gets_a_depfile(self):
        ninja = self._configure(
            "dl_add_fat_object(alpha ${CMAKE_CURRENT_SOURCE_DIR}/a.cpp)\n"
            "dl_add_fat_object(beta ${CMAKE_CURRENT_SOURCE_DIR}/b.cpp SUPPRESS_WARNINGS)\n"
            "dl_add_fat_object(gamma ${CMAKE_CURRENT_SOURCE_DIR}/c.cpp GPU_TARGETS gfx942 DEFINES X=1)")

        for name in ("alpha", "beta", "gamma"):
            block = self._build_block(ninja, name)
            # The compiler writes device_build/<name>.d; CMake turns it into the depfile Ninja reads.
            # Newer CMake also adds `deps = gcc` (Ninja then keeps it in .ninja_deps); 3.22 does not,
            # and the depfile alone already tracks the headers.
            self.assertRegex(block, r"-MD -MF [^ \n]*device_build/" + name + r"\.d ", name)
            self.assertRegex(block, r"\n  depfile = [^\n]+\.d\n", name)

    def test_depfile_tracking_keyword_is_gone(self):
        done = self._configure("dl_add_fat_object(alpha ${CMAKE_CURRENT_SOURCE_DIR}/a.cpp DEPFILE_TRACKING)", check=False)

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("unknown arguments: DEPFILE_TRACKING", done.stderr)


@unittest.skipUnless(os.name == "posix" and shutil.which("cc") and shutil.which("ninja")
                     and (_cmake_version() or (0, 0)) >= (3, 20),
                     "needs cc, cmake >= 3.20 and ninja on PATH")
class FatObjectHeaderEditRebuildTest(unittest.TestCase):
    """Builds fat objects, with cc standing in for amdclang++, that include nccl_device headers staged by
    rccl_stage_nccl_device_headers as src/CMakeLists.txt stages them, and checks that the first build after an
    edit to a header recompiles the object that includes it. Ninja checks an object's headers before the copy
    runs, so this needs the depfile and the copies declared as an OUTPUT or BYPRODUCTS.
    """

    def _ninja(self, build):
        return subprocess.run(["ninja", "-C", str(build)], check=True, capture_output=True, text=True).stdout

    def test_header_edit_recompiles_in_the_same_build(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            src = root / "src"
            build = root / "build"
            hipify = src / "hipify_include"  # stands in for hipify/src/include
            (hipify / "nccl_device" / "gin").mkdir(parents=True)
            gin = hipify / "nccl_device" / "gin" / "gin.h"
            gin.write_text("#define GIN 1\n")
            # nccl_device.h is copied apart from nccl_device/. Its includer gets no other staged header, which on
            # CMake < 3.26 (copy_directory rewrites every copy) would otherwise rebuild it anyway.
            top = hipify / "nccl_device.h"
            top.write_text("#define TOP 1\n")
            (src / "gin.cpp").write_text('#include "nccl_device/gin/gin.h"\nint gin = GIN;\n')
            (src / "top.cpp").write_text('#include "nccl_device.h"\nint top = TOP;\n')
            fake_clang = root / "fake_clang"
            fake_clang.write_text(f"#!{sys.executable}\n{FAKE_CLANG}")
            fake_clang.chmod(0o755)
            (src / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\n"
                "project(probe NONE)\n"
                'set(DEVICE_BUILD_DIR "${CMAKE_BINARY_DIR}/device_build")\n'
                f'set(DL_CLANG "{fake_clang.as_posix()}")\n'
                "set(DL_OFFLOAD_ARCH_FLAGS --offload-arch=gfx942)\n"
                "function(dl_fat_object_flags OUT_VAR)\n"
                '  set(${OUT_VAR} "-I${CMAKE_BINARY_DIR}/include" PARENT_SCOPE)\n'
                "endfunction()\n"
                f'include("{MODULE.as_posix()}")\n'
                f'include("{STAGING_MODULE.as_posix()}")\n'
                "set(_hipify ${CMAKE_SOURCE_DIR}/hipify_include)\n"
                "rccl_stage_nccl_device_headers(_staged ${_hipify} ${CMAKE_BINARY_DIR}/include\n"
                "  ${_hipify}/nccl_device.h ${_hipify}/nccl_device/gin/gin.h)\n"
                "add_custom_target(copy_nccl_device_headers DEPENDS ${_staged})\n"
                "dl_add_fat_object(fat_gin ${CMAKE_SOURCE_DIR}/gin.cpp)\n"
                "dl_add_fat_object(fat_top ${CMAKE_SOURCE_DIR}/top.cpp)\n"
                "add_custom_target(fat_objects ALL DEPENDS ${DEVICE_LINKER_OBJECTS})\n"
                # As device_linker_build: the copy is only an order-only dependency of the compile.
                "add_dependencies(fat_objects copy_nccl_device_headers)\n"
            )
            subprocess.run(["cmake", "-G", "Ninja", "-S", str(src), "-B", str(build)],
                           check=True, capture_output=True, text=True)
            self.assertIn("DL compile: fat_top", self._ninja(build))

            for header, text, obj in ((gin, "#define GIN 2\n", "fat_gin"), (top, "#define TOP 2\n", "fat_top")):
                time.sleep(1.1)  # so the edit is newer than the copy on a filesystem with 1 s timestamps
                header.write_text(text)

                self.assertIn(f"DL compile: {obj}", self._ninja(build), header.name)
                self.assertIn("no work to do", self._ninja(build), header.name)


if __name__ == "__main__":
    unittest.main()
