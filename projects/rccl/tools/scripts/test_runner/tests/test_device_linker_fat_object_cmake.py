import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


RCCL_ROOT = Path(__file__).resolve().parents[4]
MODULE = RCCL_ROOT / "cmake" / "DeviceLinkerFatObject.cmake"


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


if __name__ == "__main__":
    unittest.main()
