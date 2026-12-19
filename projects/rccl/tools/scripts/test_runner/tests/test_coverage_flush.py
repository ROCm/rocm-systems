import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock


def profile_compiler():
    rocm = Path(os.environ.get("ROCM_PATH") or "/opt/rocm")
    return shutil.which(str(rocm / "llvm/bin/clang++")) or shutil.which("clang++")


class ProfileCompilerTests(unittest.TestCase):
    def test_prefers_rocm_compiler(self):
        with mock.patch.dict(os.environ, {"ROCM_PATH": "/test/rocm"}), \
                mock.patch.object(shutil, "which", return_value="/test/rocm/llvm/bin/clang++") as which:
            self.assertEqual(profile_compiler(), "/test/rocm/llvm/bin/clang++")
            which.assert_called_once_with("/test/rocm/llvm/bin/clang++")

    def test_default_rocm_path(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(shutil, "which", return_value="/opt/rocm/llvm/bin/clang++") as which:
            self.assertEqual(profile_compiler(), "/opt/rocm/llvm/bin/clang++")
            which.assert_called_once_with("/opt/rocm/llvm/bin/clang++")

    def test_falls_back_to_path(self):
        with mock.patch.dict(os.environ, {"ROCM_PATH": "/test/rocm"}), \
                mock.patch.object(shutil, "which", side_effect=[None, "/usr/bin/clang++"]) as which:
            self.assertEqual(profile_compiler(), "/usr/bin/clang++")
            self.assertEqual(which.call_args_list,
                             [mock.call("/test/rocm/llvm/bin/clang++"), mock.call("clang++")])

    def test_missing_compilers(self):
        with mock.patch.object(shutil, "which", return_value=None):
            self.assertIsNone(profile_compiler())


class CoverageFlushTests(unittest.TestCase):
    def test_finalization_preserves_the_first_profile(self):
        compiler = profile_compiler()
        if compiler is None:
            self.skipTest("Clang with the LLVM profile runtime is required")
        source = Path(__file__).resolve().parents[4] / "src/misc/coverage_flush.cc"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            program = root / "finalize.cpp"
            program.write_text("""
#include <fstream>
extern "C" int rcclCoverageFinalize(void);
int main(int argc, char** argv) {
  if (argc != 3 || rcclCoverageFinalize() != 0) return 1;
  std::ifstream profile(argv[1], std::ios::binary);
  std::ofstream snapshot(argv[2], std::ios::binary);
  snapshot << profile.rdbuf();
  if (!profile || !snapshot) return 2;
  return rcclCoverageFinalize();
}
""")
            binary = root / "finalize-test"
            subprocess.run([compiler, "-std=c++17", "-fprofile-instr-generate",
                            str(source), str(program), "-o", str(binary)], check=True,
                           capture_output=True, text=True)
            profile = root / "final.profraw"
            snapshot = root / "snapshot.profraw"
            subprocess.run([str(binary), str(profile), str(snapshot)], check=True,
                           capture_output=True, text=True,
                           env=dict(os.environ, LLVM_PROFILE_FILE=str(profile)))
            self.assertGreater(profile.stat().st_size, 0)
            self.assertEqual(profile.read_bytes(), snapshot.read_bytes())

    def test_forked_children_write_distinct_profiles(self):
        compiler = profile_compiler()
        if compiler is None:
            self.skipTest("Clang with the LLVM profile runtime is required")
        source = Path(__file__).resolve().parents[4] / "src/misc/coverage_flush.cc"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            program = root / "fork.cpp"
            program.write_text("""
#include <cstdio>
#include <sys/wait.h>
#include <unistd.h>
extern "C" int rcclCoverageWriteFile(void);
int main() {
  pid_t children[2];
  for (int childIndex = 0; childIndex < 2; ++childIndex) {
    children[childIndex] = fork();
    if (children[childIndex] < 0) return 2;
    if (children[childIndex] == 0) _exit(rcclCoverageWriteFile());
  }
  for (pid_t child : children) {
    int status = 0;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0) return 3;
    std::printf("%d\\n", static_cast<int>(child));
  }
  return 0;
}
""")
            binary = root / "fork-test"
            subprocess.run([compiler, "-std=c++17", "-fprofile-instr-generate",
                            str(source), str(program), "-o", str(binary)], check=True,
                           capture_output=True, text=True)
            result = subprocess.run([str(binary)], check=True, capture_output=True, text=True,
                                    env=dict(os.environ, LLVM_PROFILE_FILE=str(root / "child-%p.profraw")))
            children = result.stdout.splitlines()
            self.assertEqual(len(children), 2)
            for child in children:
                profile = root / f"child-{child}.profraw"
                self.assertTrue(profile.is_file(), f"missing profile for child {child}")
                self.assertGreater(profile.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
