/*
Copyright (c) 2025 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// Packaging guard for the precompiled GPU diagnostic kernels.
//
// The unauthenticated "rdci diag" run loads precompiled HSACO code objects from
// rdc_modules/kernels/hsaco/<gfxName>/ for the Compute Queue and system memory
// subtests. When the kernels for a supported accelerator are missing, those
// subtests report Skip ("fail to open <kernel>.hsaco") and the test harness
// fails the run. This happened on gfx950 (AMD Instinct MI350X/MI355X) because
// the kernels were never packaged for that target.
//
// These are pure-logic checks: they read the committed kernel assets directly,
// so they need no GPU, no amdsmi and no rdc libraries and run anywhere. They
// read every tree that is there: the build machine's kernel sources and, for an
// installed copy of this binary, the kernels installed beside it in
// <prefix>/lib/rdc/hsaco, which is the tree the diagnostic loads from. An
// installed copy must find that second tree, and names it when it is not there,
// because a package without it is the gap these checks guard; where no tree at
// all is reachable the checks skip instead of failing.

#include <dirent.h>
#include <gtest/gtest.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifndef RDC_KERNELS_HSACO_DIR
#define RDC_KERNELS_HSACO_DIR ""
#endif

namespace {

bool DirExists(const std::string& path) {
  struct stat st{};
  return !path.empty() && ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string ReadFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return {};
  }
  return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

// The directory the running binary sits in, from /proc/self/exe, which is what
// names the installed kernels' tree relative to it.
std::string ExeDir() {
  char buffer[PATH_MAX] = {};
  const ssize_t length = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (length <= 0) {
    return {};
  }
  const std::string path(buffer, static_cast<size_t>(length));
  const size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

// Whether this binary is the installed copy, which the package puts in
// <prefix>/share/rdc/rdctst_tests; the build tree puts it elsewhere.
bool IsInstalledTestDir(const std::string& dir) {
  const std::string installed_in = "/share/rdc/rdctst_tests";
  return dir.size() >= installed_in.size() &&
         dir.compare(dir.size() - installed_in.size(), installed_in.size(), installed_in) == 0;
}

// The kernel trees to check: the build machine's sources and, where this binary is
// installed in <prefix>/share/rdc/rdctst_tests, the kernels in <prefix>/lib/rdc/hsaco
// that the installed diagnostic loads. Run from the build tree the second names a
// directory no build makes and is left out, and run from a package the first names the
// build machine's checkout; but an installed run keeps the second whether it is there or
// not, so that a package which carries no kernels fails here naming the tree it lacks.
std::vector<std::string> KernelRoots() {
  std::vector<std::string> roots;
  const std::string sources = RDC_KERNELS_HSACO_DIR;
  if (DirExists(sources)) {
    roots.push_back(sources);
  }
  const std::string exe_dir = ExeDir();
  if (!exe_dir.empty()) {
    const std::string installed = exe_dir + "/../../../lib/rdc/hsaco";
    if (DirExists(installed) || IsInstalledTestDir(exe_dir)) {
      roots.push_back(installed);
    }
  }
  return roots;
}

// Kernels loaded by the diagnostic (see ComputeQueueTest and MemoryAccess).
const char* const kDiagKernels[] = {
    "binary_search_kernels.hsaco",
    "gpuReadWrite_kernels.hsaco",
};

// Assert every diagnostic kernel for gfx_name exists and is an AMDGPU code
// object built for that exact ISA, in every kernel tree that is reachable. Each
// failure names the tree it read, as the two hold different copies.
void ExpectKernelsForTarget(const std::string& gfx_name) {
  const std::vector<std::string> roots = KernelRoots();
  if (roots.empty()) {
    GTEST_SKIP() << "no kernel tree available: neither '" << RDC_KERNELS_HSACO_DIR
                 << "' nor an installed <prefix>/lib/rdc/hsaco beside this binary";
  }

  for (const std::string& base : roots) {
    if (!DirExists(base)) {
      // The installed run above kept this tree: the package should have installed it.
      ADD_FAILURE() << "the installed diagnostic kernels are not there: " << base;
      continue;
    }
    for (const char* kernel : kDiagKernels) {
      const std::string path = base + "/" + gfx_name + "/" + kernel;
      const std::string data = ReadFile(path);

      ASSERT_FALSE(data.empty()) << "missing or empty diagnostic kernel: " << path;

      // ELF magic (0x7F 'E' 'L' 'F').
      ASSERT_GE(data.size(), 4U) << path;
      EXPECT_EQ(static_cast<unsigned char>(data[0]), 0x7FU) << path;
      EXPECT_EQ(data[1], 'E') << path;
      EXPECT_EQ(data[2], 'L') << path;
      EXPECT_EQ(data[3], 'F') << path;

      // Built for the expected target. The code object names it as, e.g.,
      // "amdgcn-amd-amdhsa--gfx950", or for gfx1250 as
      // "amdgpu12.50-amd-amdhsa-unknown-gfx1250".
      const bool targeted = data.find("amdgcn-amd-amdhsa--" + gfx_name) != std::string::npos ||
                            data.find("-amd-amdhsa-unknown-" + gfx_name) != std::string::npos;
      EXPECT_TRUE(targeted) << path << " is not a code object for " << gfx_name;
    }
  }
}

// Assert every diagnostic kernel for gfx_name is a code object v4, in every
// kernel tree that is reachable. The checks are written for the v4 kernel
// argument layout; a later version expects a larger layout with other hidden
// arguments. On gfx1250 the System memory check then failed, and a build with
// assertions enabled stops on the kernel argument size check.
void ExpectCodeObjectV4(const std::string& gfx_name) {
  const std::vector<std::string> roots = KernelRoots();
  if (roots.empty()) {
    GTEST_SKIP() << "no kernel tree available: neither '" << RDC_KERNELS_HSACO_DIR
                 << "' nor an installed <prefix>/lib/rdc/hsaco beside this binary";
  }

  for (const std::string& base : roots) {
    if (!DirExists(base)) {
      continue;  // ExpectKernelsForTarget() names the tree that is not there
    }
    for (const char* kernel : kDiagKernels) {
      const std::string path = base + "/" + gfx_name + "/" + kernel;
      const std::string data = ReadFile(path);
      ASSERT_GE(data.size(), 9U) << "missing or truncated diagnostic kernel: " << path;
      // e_ident[EI_OSABI] is ELFOSABI_AMDGPU_HSA (64) and e_ident[EI_ABIVERSION]
      // is ELFABIVERSION_AMDGPU_HSA_V4 (2).
      EXPECT_EQ(static_cast<unsigned char>(data[7]), 64U) << path;
      EXPECT_EQ(static_cast<unsigned char>(data[8]), 2U) << path << " is not a code object v4";
    }
  }
}

// Regression guard for the reported gap: gfx950 diagnostic kernels must ship.
TEST(DiagKernelPackaging, Gfx950KernelsPresentAndTargeted) { ExpectKernelsForTarget("gfx950"); }

// gfx1250 (AMD Instinct MI455X) kernels must ship, as code object v4.
TEST(DiagKernelPackaging, Gfx1250KernelsPresentAndTargeted) {
  ExpectKernelsForTarget("gfx1250");
  ExpectCodeObjectV4("gfx1250");
}

// The gfx11 and gfx12 GPUs (Radeon RX 7000 and 9000 series, Radeon AI PRO R9700
// and the Ryzen APUs of those generations) run the Compute Queue and System
// memory checks too: their kernels must ship, as code object v4. Without them
// both checks were skipped on these GPUs.
TEST(DiagKernelPackaging, Gfx11AndGfx12KernelsPresentAndTargeted) {
  for (const char* target : {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151",
                             "gfx1152", "gfx1153", "gfx1200", "gfx1201"}) {
    SCOPED_TRACE(target);
    ExpectKernelsForTarget(target);
    ExpectCodeObjectV4(target);
  }
}

// A previously shipped target, so a wholesale packaging break is also caught
// and the checks are exercised against known-good assets.
TEST(DiagKernelPackaging, Gfx942KernelsPresentAndTargeted) { ExpectKernelsForTarget("gfx942"); }

// Every target's kernels must be code object v4, so a target added later cannot
// ship the compiler's default version. The targets are the gfx* directories of
// every kernel tree that is reachable. gfx940 and gfx941 are left out: ROCm has
// dropped them, so no current runtime loads their kernels and no current
// compiler builds them.
TEST(DiagKernelPackaging, AllTargetsUseCodeObjectV4) {
  const std::vector<std::string> roots = KernelRoots();
  if (roots.empty()) {
    GTEST_SKIP() << "no kernel tree available: neither '" << RDC_KERNELS_HSACO_DIR
                 << "' nor an installed <prefix>/lib/rdc/hsaco beside this binary";
  }

  std::vector<std::string> targets;
  for (const std::string& base : roots) {
    DIR* dir = opendir(base.c_str());
    if (dir == nullptr) {
      continue;  // ExpectKernelsForTarget() names the tree that is not there
    }
    while (const dirent* entry = readdir(dir)) {
      const std::string name = entry->d_name;
      if (name.rfind("gfx", 0) == 0 && name != "gfx940" && name != "gfx941" &&
          DirExists(base + "/" + name) &&
          std::find(targets.begin(), targets.end(), name) == targets.end()) {
        targets.push_back(name);
      }
    }
    closedir(dir);
  }
  ASSERT_FALSE(targets.empty()) << "no gfx* kernel directories in any kernel tree";

  for (const std::string& target : targets) {
    SCOPED_TRACE(target);
    ExpectCodeObjectV4(target);
  }
}

}  // namespace
