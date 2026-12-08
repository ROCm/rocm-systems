import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class FixtureCoverageFinalizeTests(unittest.TestCase):
    def compile_and_run(self, source, flags=(), compiler=None, profile=False):
        compiler = compiler or shutil.which("c++")
        if compiler is None:
            self.skipTest("A C++ compiler is required")
        include = Path(__file__).resolve().parents[4] / "test/common"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            program = root / "test.cpp"
            program.write_text(source)
            binary = root / "test"
            subprocess.run([compiler, "-std=c++17", *flags, "-I", str(include),
                            str(program), "-o", str(binary)], check=True, capture_output=True)
            result = subprocess.run([str(binary)], cwd=root, capture_output=True,
                                    env=dict(os.environ, LLVM_PROFILE_FILE=str(root / "test.profraw")))
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            if profile:
                self.assertGreater((root / "test.profraw").stat().st_size, 0)
                self.assertEqual((root / "test.profraw").read_bytes(),
                                 (root / "snapshot.profraw").read_bytes())

    def test_disabled_needs_no_profile_runtime(self):
        self.compile_and_run('''
#include "CoverageFinalize.hpp"
int main() {
  return FinalizeTestCoverage(0) == 0 && FinalizeTestCoverage(7) == 7 ? 0 : 1;
}
''')

    def test_dump_errors_and_test_failures_are_preserved(self):
        self.compile_and_run('''
#include "CoverageFinalize.hpp"
int calls = 0;
int profileStatus = 0;
extern "C" int __llvm_profile_dump() { ++calls; return profileStatus; }
int main() {
  if (FinalizeTestCoverage(0) != 0 || calls != 1) return 1;
  if (FinalizeTestCoverage(7) != 7 || calls != 2) return 2;
  profileStatus = -1;
  if (FinalizeTestCoverage(0) == 0 || calls != 3) return 3;
  if (FinalizeTestCoverage(7) != 7 || calls != 4) return 4;
  return 0;
}
''', flags=("-DRCCL_TEST_CODE_COVERAGE=1",))

    def test_exit_preserves_final_profile(self):
        rocm = Path(os.environ.get("ROCM_PATH") or "/opt/rocm")
        compiler = shutil.which(str(rocm / "llvm/bin/clang++")) or shutil.which("clang++")
        if compiler is None:
            self.skipTest("Clang with the LLVM profile runtime is required")
        self.compile_and_run('''
#include "CoverageFinalize.hpp"
#include <fstream>
int main() {
  if (FinalizeTestCoverage(0) != 0) return 1;
  std::ifstream profile("test.profraw", std::ios::binary);
  std::ofstream snapshot("snapshot.profraw", std::ios::binary);
  snapshot << profile.rdbuf();
  return profile && snapshot ? 0 : 2;
}
''', flags=("-DRCCL_TEST_CODE_COVERAGE=1", "-fprofile-instr-generate"),
                             compiler=compiler, profile=True)


if __name__ == "__main__":
    unittest.main()
