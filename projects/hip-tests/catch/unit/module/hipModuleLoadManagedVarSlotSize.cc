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

// Module with two managed variables. The compiler emits two symbols for each:
// "<var>" (8-byte slot holding the pointer to the managed memory) and
// "<var>.managed" (the initial value). hiprtc does not predefine __managed__,
// so the attribute is spelled out.
constexpr char kManagedSource[] = R"(
__attribute__((managed)) int m_val = 42;
__attribute__((managed)) int m_val2 = 43;
extern "C" __global__ void read_managed(int* out) { *out = m_val + m_val2; }
)";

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
            ("hipModuleLoadManagedVarSlotSize_" + std::to_string(timestamp) + "_" +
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
 *  - Loads code objects where the ELF symbol size of the slot of a managed
 *    variable ("m_val" or "m_val2", which must hold one pointer) is not
 *    sizeof(void*). The load must be rejected with hipErrorInvalidImage: the
 *    runtime must not copy that many bytes from its 8-byte host pointer.
 *  - The module has two managed variables and each is patched in turn, so the
 *    malformed one is also not the last one the runtime sets up: its error must
 *    not be lost when a later managed variable is set up successfully.
 * Test source
 * ------------------------
 *  - unit/module/hipModuleLoadManagedVarSlotSize.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipModuleLoad_Negative_ManagedVarSlotSize) {
  HIP_CHECK(hipFree(nullptr));

  auto code_object = CreateRTCCharArray(kManagedSource);

  SECTION("unmodified code object loads") {
    hipModule_t module = nullptr;
    HIP_CHECK(LoadFromFile(code_object, &module));
    REQUIRE(module != nullptr);
    HIP_CHECK(hipModuleUnload(module));
  }

  SECTION("slot size other than sizeof(void*) is rejected") {
    // 16 and 64 over-read the host stack silently, 8 MiB + 8 crashes the process, 4 is too small
    // for the pointer.
    const uint64_t slot_size = GENERATE(uint64_t{16}, uint64_t{64}, uint64_t{8388616}, uint64_t{4});
    // The runtime sets the managed variables up in the order of the code object's symbols.
    // Patching each in turn covers the malformed variable being followed by a valid one.
    const std::string slot_name = GENERATE(std::string("m_val"), std::string("m_val2"));
    INFO("slot: " << slot_name << ", slot size: " << slot_size);
    const auto patched = PatchElfSymbol(code_object, slot_name,
                                        [=](Elf64Symbol& sym) { sym.size = slot_size; });
    REQUIRE(patched > 0);

    hipModule_t module = nullptr;
    HIP_CHECK_ERROR(LoadFromFile(code_object, &module), hipErrorInvalidImage);
    REQUIRE(module == nullptr);
  }
}
