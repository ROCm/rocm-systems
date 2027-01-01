/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_process.hh>

#include <sys/stat.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <tuple>

/**
 * @addtogroup hipMemcpy hipMemcpy
 * @{
 * @ingroup MemoryTest
 */

#if (HT_AMD == 1) && (HT_LINUX == 1)

namespace {

namespace fs = std::filesystem;

// Which file an entry is and when it was last written. The runtime replaces an entry by
// renaming a new file over it, so an entry that was built again has a different stamp, even
// when its contents came out the same.
using EntryStamp = std::tuple<ino_t, time_t, long>;

// The start of a cache entry, as the runtime writes it (BlitCacheHeader in rocclr's
// device.cpp). The code object follows.
struct EntryHeader {
  char magic[8];
  uint64_t key_check;
  uint64_t payload_size;
  uint64_t payload_hash;
};

// The hash the runtime stores of an entry's code object: 64-bit FNV-1a.
uint64_t PayloadHash(const char* data, size_t size) {
  uint64_t hash = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < size; ++i) {
    hash = (hash ^ static_cast<unsigned char>(data[i])) * 0x100000001b3ull;
  }
  return hash;
}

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

  // The path of the entry called @p name.
  fs::path EntryPath(const std::string& name) const { return path_ / "rocclr" / name; }

  // The stamp of the entry called @p name.
  EntryStamp Stamp(const std::string& name) const {
    struct stat st = {};
    REQUIRE(::stat(EntryPath(name).c_str(), &st) == 0);
    return EntryStamp(st.st_ino, st.st_mtim.tv_sec, st.st_mtim.tv_nsec);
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
 *      entry is written; that a second process gives correct copies and fills and does not
 *      write the entry again, which it would have done had it built the kernels from source;
 *      and that an entry which fails the runtime's checks is not used and is replaced.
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
  REQUIRE(written.size() == 1);
  const std::string& name = written.begin()->first;
  const std::string& contents = written.begin()->second;
  const EntryStamp saved = home.Stamp(name);

  // Created from the saved code object. A process that builds from source writes the entry
  // again, as the next step shows, so an entry with the same stamp was used, not rebuilt.
  REQUIRE(HelperPasses(home));
  REQUIRE(home.Entries() == written);
  REQUIRE(home.Stamp(name) == saved);

  // A truncated entry fails the size check: the kernels are built from source again and the
  // entry is replaced by a good one.
  fs::resize_file(home.EntryPath(name), contents.size() / 2);
  REQUIRE(HelperPasses(home));
  REQUIRE(home.Entries() == written);
  REQUIRE(home.Stamp(name) != saved);
}

/**
 * Test Description
 * ------------------------
 *    - Verifies that an entry which passes every check of its header and hash, but does not
 *      hold a code object, is survived: the program cannot be created from it, the kernels
 *      are built from source, copies and fills are correct, and the entry is replaced.
 * Test source
 * ------------------------
 *    - catch\unit\memory\hipBlitProgramCache.cc
 *    - catch\unit\memory\hipBlitProgramCache_Exe.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_BlitProgramCache_UnusableCodeObject) {
  ScratchCacheHome home;

  REQUIRE(HelperPasses(home));
  const auto written = home.Entries();
  REQUIRE(written.size() == 1);
  const std::string& name = written.begin()->first;
  const std::string& contents = written.begin()->second;
  REQUIRE(contents.size() > sizeof(EntryHeader));

  // Keep the header, so that the entry still belongs to this runtime, compiler and device;
  // put bytes that are not a code object after it; and store their hash, so that the entry is
  // intact as far as the cache can tell.
  std::string forged = contents;
  const size_t payload_size = forged.size() - sizeof(EntryHeader);
  memset(forged.data() + sizeof(EntryHeader), 0x5a, payload_size);
  EntryHeader header;
  memcpy(&header, forged.data(), sizeof(header));
  REQUIRE(header.payload_size == payload_size);
  header.payload_hash = PayloadHash(forged.data() + sizeof(EntryHeader), payload_size);
  memcpy(forged.data(), &header, sizeof(header));
  {
    std::ofstream file(home.EntryPath(name), std::ios::binary | std::ios::trunc);
    file.write(forged.data(), static_cast<std::streamsize>(forged.size()));
    REQUIRE(file.good());
  }
  REQUIRE(home.Entries().at(name) == forged);
  const EntryStamp forged_stamp = home.Stamp(name);

  REQUIRE(HelperPasses(home));
  REQUIRE(home.Entries() == written);
  REQUIRE(home.Stamp(name) != forged_stamp);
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
