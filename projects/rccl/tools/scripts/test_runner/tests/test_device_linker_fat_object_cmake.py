import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


RCCL_ROOT = Path(__file__).resolve().parents[4]
MODULE = RCCL_ROOT / "cmake" / "DeviceLinkerFatObject.cmake"


@unittest.skipUnless(shutil.which("cmake") and shutil.which("ninja"), "cmake and ninja not available on PATH")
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
            build = Path(temp_dir) / "build"
            src.mkdir()
            for name in ("a.cpp", "b.cpp", "c.cpp"):
                (src / name).write_text("")
            (src / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.20)\n"
                "project(probe NONE)\n"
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
            done = subprocess.run(["cmake", "-G", "Ninja", "-S", str(src), "-B", str(build)],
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
            "dl_add_fat_object(alpha ${CMAKE_SOURCE_DIR}/a.cpp)\n"
            "dl_add_fat_object(beta ${CMAKE_SOURCE_DIR}/b.cpp SUPPRESS_WARNINGS)\n"
            "dl_add_fat_object(gamma ${CMAKE_SOURCE_DIR}/c.cpp GPU_TARGETS gfx942 DEFINES X=1)")

        for name in ("alpha", "beta", "gamma"):
            block = self._build_block(ninja, name)
            # The compiler writes device_build/<name>.d; CMake turns it into the depfile Ninja reads.
            self.assertRegex(block, r"-MD -MF [^ \n]*device_build/" + name + r"\.d ", name)
            self.assertRegex(block, r"\n  depfile = [^\n]+\.d\n", name)
            self.assertIn("\n  deps = gcc\n", block, name)

    def test_depfile_tracking_keyword_is_gone(self):
        done = self._configure("dl_add_fat_object(alpha ${CMAKE_SOURCE_DIR}/a.cpp DEPFILE_TRACKING)", check=False)

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("unknown arguments: DEPFILE_TRACKING", done.stderr)


if __name__ == "__main__":
    unittest.main()
