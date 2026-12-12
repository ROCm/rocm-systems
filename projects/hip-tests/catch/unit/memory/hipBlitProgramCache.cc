/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_process.hh>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>

/**
 * @addtogroup hipMemcpy hipMemcpy
 * @{
 * @ingroup MemoryTest
 */

#if (HT_AMD == 1) && (HT_LINUX == 1)

namespace {

namespace fs = std::filesystem;

// A directory of its own for one test's cache, removed again when the test ends.
class ScratchCacheHome {
 public:
  ScratchCacheHome() {
    std::string pattern = (fs::temp_directory_path() / "hip-blit-cache-XXXXXX").string();
    const char* made = mkdtemp(pattern.data());
    REQUIRE(made != nullptr);
    path_ = made;
  }
  ~ScratchCacheHome() {
    std::error_code ignored;
    fs::remove_all(path_, ignored);
  }

  const fs::path& path() const { return path_; }

  // The cache entries in this directory, by file name, with their contents.
  std::map<std::string, std::string> Entries() const {
    std::map<std::string, std::string> entries;
    const fs::path dir = path_ / "rocclr";
    std::error_code error;
    for (const auto& item : fs::directory_iterator(dir, error)) {
      const std::string name = item.path().filename().string();
      if (name.rfind("blit-", 0) != 0 || name.find(".tmp.") != std::string::npos) {
        continue;
      }
      std::ifstream file(item.path(), std::ios::binary);
      entries[name] =
          std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    }
    return entries;
  }

 private:
  fs::path path_;
};

// Runs the helper with its cache in @p home and the given extra environment variable, and
// returns whether its copies and fills gave the right results.
bool HelperPasses(const ScratchCacheHome& home, const char* variable = nullptr,
                  const char* value = nullptr) {
  hip::SpawnProc proc("hipBlitProgramCache_Exe", true, true);
  proc.setEnv("XDG_CACHE_HOME", home.path().string());
  // The variables under test start from a known state whatever the caller's environment holds.
  proc.clearEnv("ROC_BLIT_PROGRAM_CACHE");
  proc.clearEnv("AMD_COMGR_CACHE");
  if (variable != nullptr) {
    proc.setEnv(variable, value);
  }
  const int exit_code = proc.run();
  INFO(proc.getOutput());
  return exit_code == 1;
}

}  // namespace

/**
 * Test Description
 * ------------------------
 *    - The first process to build the runtime's blit kernels saves their code object in the
 *      blit program cache, and later processes create the kernels from it. Verifies that an
 *      entry is written, that copies and fills are correct both when the kernels are built
 *      from source and when they come from the cache, that using an entry leaves it as it
 *      was, and that a damaged entry is ignored and replaced.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipBlitProgramCache.cc
 *    - catch\unit\memory\hipBlitProgramCache_Exe.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_BlitProgramCache_ReusedAcrossProcesses) {
  ScratchCacheHome home;

  // Built from source; the code object is saved.
  REQUIRE(HelperPasses(home));
  const auto written = home.Entries();
  REQUIRE(!written.empty());

  // Created from the saved code object, which is left as it was.
  REQUIRE(HelperPasses(home));
  REQUIRE(home.Entries() == written);

  // A damaged entry is not used: the kernels are built from source again and the entry is
  // replaced by a good one.
  const auto& [name, contents] = *written.begin();
  const fs::path entry = home.path() / "rocclr" / name;
  fs::resize_file(entry, contents.size() / 2);
  REQUIRE(HelperPasses(home));
  REQUIRE(home.Entries() == written);
}

/**
 * Test Description
 * ------------------------
 *    - Verifies that ROC_BLIT_PROGRAM_CACHE=0 and AMD_COMGR_CACHE=0 each turn the blit program
 *      cache off: nothing is written, and copies and fills are still correct.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipBlitProgramCache.cc
 *    - catch\unit\memory\hipBlitProgramCache_Exe.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_BlitProgramCache_Disabled) {
  const char* variable = GENERATE("ROC_BLIT_PROGRAM_CACHE", "AMD_COMGR_CACHE");
  ScratchCacheHome home;

  REQUIRE(HelperPasses(home, variable, "0"));
  REQUIRE(home.Entries().empty());
}

#endif  // (HT_AMD == 1) && (HT_LINUX == 1)

/**
 * End doxygen group MemoryTest.
 * @}
 */
