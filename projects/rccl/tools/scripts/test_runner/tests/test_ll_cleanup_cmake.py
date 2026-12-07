import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


MODULE = Path(__file__).resolve().parents[4] / "cmake/LlCleanupTest.cmake"


@unittest.skipUnless(shutil.which("cmake"), "cmake not available on PATH")
class LlCleanupCMakeTest(unittest.TestCase):
    def configure(self, *definitions):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\n"
                "project(LlCleanupProbe LANGUAGES NONE)\n"
                f'include("{MODULE}")\n'
                "get_directory_property(definitions COMPILE_DEFINITIONS)\n"
                'file(WRITE "${CMAKE_BINARY_DIR}/definitions.txt" "${definitions}")\n'
            )
            process = subprocess.run(
                ["cmake", "-S", str(root), "-B", str(root / "build"), *definitions],
                capture_output=True, text=True, timeout=30,
            )
            result = root / "build/definitions.txt"
            return process, result.read_text() if result.exists() else None

    def test_default_does_not_change_flags(self):
        process, definitions = self.configure("-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTS=OFF")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(definitions, "")

    def test_debug_test_build_enables_shared_definition(self):
        process, definitions = self.configure(
            "-DRCCL_TEST_LL_CLEANUP=ON", "-DCMAKE_BUILD_TYPE=Debug", "-DBUILD_TESTS=ON")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(definitions, "TEST_LL_CLEANUP")
        self.assertIn("do not mix", process.stderr)

    def test_release_build_rejects_shortened_flags(self):
        process, definitions = self.configure(
            "-DRCCL_TEST_LL_CLEANUP=ON", "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTS=ON")
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("requires BUILD_TESTS=ON", process.stderr)
        self.assertIsNone(definitions)

    def test_build_without_tests_rejects_shortened_flags(self):
        process, definitions = self.configure(
            "-DRCCL_TEST_LL_CLEANUP=ON", "-DCMAKE_BUILD_TYPE=Debug", "-DBUILD_TESTS=OFF")
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("requires BUILD_TESTS=ON", process.stderr)
        self.assertIsNone(definitions)


if __name__ == "__main__":
    unittest.main()
