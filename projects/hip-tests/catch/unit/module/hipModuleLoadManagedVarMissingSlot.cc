/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hip_module_common.hh"

#include <hip/hip_runtime_api.h>
#include <hip_test_common.hh>
#include <hip_test_defgroups.hh>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace {

// Module with one managed variable. The compiler emits two symbols for it:
// "m_val" (8-byte slot holding the pointer to the managed memory) and
// "m_val.managed" (the initial value). hiprtc does not predefine __managed__,
// so the attribute is spelled out.
constexpr char kManagedSource[] = R"(
__attribute__((managed)) int m_val = 42;
extern "C" __global__ void read_managed(int* out) { *out = m_val; }
)";

constexpr char kManagedSlotName[] = "m_val";

// Minimal ELF64 little-endian layout, enough to walk the symbol tables.
constexpr uint32_t kShtSymtab = 2;
constexpr uint32_t kShtDynsym = 11;

struct Elf64Header {
  unsigned char ident[16];
  uint16_t type;
  uint16_t machine;
  uint32_t version;
  uint64_t entry;
  uint64_t phoff;
  uint64_t shoff;
  uint32_t flags;
  uint16_t ehsize;
  uint16_t phentsize;
  uint16_t phnum;
  uint16_t shentsize;
  uint16_t shnum;
  uint16_t shstrndx;
};

struct Elf64SectionHeader {
  uint32_t name;
  uint32_t type;
  uint64_t flags;
  uint64_t addr;
  uint64_t offset;
  uint64_t size;
  uint32_t link;
  uint32_t info;
  uint64_t addralign;
  uint64_t entsize;
};

struct Elf64Symbol {
  uint32_t name;
  unsigned char info;
  unsigned char other;
  uint16_t shndx;
  uint64_t value;
  uint64_t size;
};

// Applies `patch` to every entry named `symbol` in .symtab and .dynsym.
// Returns the number of patched entries.
template <typename Patch>
size_t PatchElfSymbol(std::vector<char>& elf, const std::string& symbol, Patch patch) {
  Elf64Header header;
  REQUIRE(elf.size() >= sizeof(header));
  std::memcpy(&header, elf.data(), sizeof(header));
  REQUIRE(std::memcmp(header.ident, "\x7f" "ELF", 4) == 0);
  REQUIRE(header.shentsize == sizeof(Elf64SectionHeader));
  REQUIRE(header.shoff + uint64_t{header.shnum} * sizeof(Elf64SectionHeader) <= elf.size());

  auto section = [&](size_t index) {
    Elf64SectionHeader shdr;
    std::memcpy(&shdr, elf.data() + header.shoff + index * sizeof(shdr), sizeof(shdr));
    return shdr;
  };

  size_t patched = 0;
  for (size_t i = 0; i < header.shnum; ++i) {
    const auto symtab = section(i);
    if (symtab.type != kShtSymtab && symtab.type != kShtDynsym) {
      continue;
    }
    REQUIRE(symtab.link < header.shnum);
    const auto strtab = section(symtab.link);
    REQUIRE(symtab.offset + symtab.size <= elf.size());
    REQUIRE(strtab.offset + strtab.size <= elf.size());
    for (uint64_t off = symtab.offset; off + sizeof(Elf64Symbol) <= symtab.offset + symtab.size;
         off += sizeof(Elf64Symbol)) {
      Elf64Symbol sym;
      std::memcpy(&sym, elf.data() + off, sizeof(sym));
      if (sym.name >= strtab.size || symbol != elf.data() + strtab.offset + sym.name) {
        continue;
      }
      patch(sym);
      std::memcpy(elf.data() + off, &sym, sizeof(sym));
      ++patched;
    }
  }
  return patched;
}

class ScopedCodeObjectFile {
 public:
  explicit ScopedCodeObjectFile(const std::vector<char>& bytes) {
    const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("hipModuleLoadManagedVarMissingSlot_" + std::to_string(timestamp) + "_" +
             std::to_string(reinterpret_cast<uintptr_t>(bytes.data())) + ".code");

    std::ofstream file(path_, std::ios::binary | std::ios::trunc);
    REQUIRE(file.is_open());
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    REQUIRE(file.good());
  }

  ~ScopedCodeObjectFile() {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  std::string path() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

hipError_t LoadFromFile(const std::vector<char>& code_object, hipModule_t* module) {
  const ScopedCodeObjectFile file(code_object);
  const std::string path = file.path();
  return hipModuleLoad(module, path.c_str());
}

}  // namespace

/**
 * Test Description
 * ------------------------
 *  - Loads a code object that has the "m_val.managed" symbol of a managed
 *    variable but not its "m_val" slot symbol (the slot is renamed to an empty
 *    name). The load must be rejected with hipErrorInvalidImage, not crash.
 * Test source
 * ------------------------
 *  - unit/module/hipModuleLoadManagedVarMissingSlot.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipModuleLoad_Negative_ManagedVarWithoutSlotSymbol) {
  HIP_CHECK(hipFree(nullptr));

  auto code_object = CreateRTCCharArray(kManagedSource);

  SECTION("unmodified code object loads") {
    hipModule_t module = nullptr;
    HIP_CHECK(LoadFromFile(code_object, &module));
    REQUIRE(module != nullptr);
    HIP_CHECK(hipModuleUnload(module));
  }

  SECTION("\"m_val.managed\" without \"m_val\" is rejected") {
    const auto patched =
        PatchElfSymbol(code_object, kManagedSlotName, [](Elf64Symbol& sym) { sym.name = 0; });
    REQUIRE(patched > 0);

    hipModule_t module = nullptr;
    HIP_CHECK_ERROR(LoadFromFile(code_object, &module), hipErrorInvalidImage);
    // Consume the expected failure so that it does not outlive this test case.
    (void)hipGetLastError();
    (void)hipExtGetLastError();
    REQUIRE(module == nullptr);
  }
}
