// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file data_only_code_object.h
/// @brief A code object with no code, for tests of how each rewriting tool handles one.

#pragma once

#include "rocjitsu/code/amdgpu_elf.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace rocjitsu::test_support {

/// @brief A linked code object for @p machine that holds only data, as a module of device globals
/// does: `int target = 42; int *slot = &target;` in `.data`, and the RELATIVE64 that stores
/// `&target` in `slot`. `.text` is empty when @p empty_text is set and otherwise absent, as lld
/// `--gc-sections` leaves it.
inline std::vector<uint8_t> make_data_only_code_object(uint32_t machine, bool empty_text) {
  constexpr uint64_t kRelocationsOffset = 0xb0;
  constexpr uint64_t kDataOffset = 0x100;
  constexpr uint64_t kDataVaddr = 0x2100;
  constexpr uint64_t kDataSize = 0x10;
  constexpr uint64_t kSlotVaddr = kDataVaddr + 8;
  constexpr uint64_t kSymtabOffset = 0x110;
  constexpr size_t kSymbolCount = 3;
  constexpr int32_t kTargetValue = 42;
  constexpr uint32_t kRead = 4;
  constexpr uint32_t kWrite = 2;

  const auto add_name = [](std::vector<uint8_t> &table, std::string_view name) {
    const size_t offset = table.size();
    // The new bytes are zero, so the copied name keeps its terminator.
    table.resize(offset + name.size() + 1);
    std::ranges::copy(name, table.begin() + static_cast<std::ptrdiff_t>(offset));
    return static_cast<uint32_t>(offset);
  };
  std::vector<uint8_t> strtab{'\0'};
  const uint32_t target_name = add_name(strtab, "target");
  const uint32_t slot_name = add_name(strtab, "slot");
  const uint64_t strtab_offset = kSymtabOffset + kSymbolCount * sizeof(Elf64_Sym);
  const uint64_t shstrtab_offset = strtab_offset + strtab.size();

  std::vector<Elf64_Shdr> sections(1);
  std::vector<uint8_t> shstrtab{'\0'};
  const auto add_section = [&](std::string_view name, uint32_t type, uint64_t flags, uint64_t vaddr,
                               uint64_t offset, uint64_t size) {
    Elf64_Shdr section{};
    section.sh_name = add_name(shstrtab, name);
    section.sh_type = type;
    section.sh_flags = flags;
    section.sh_addr = vaddr;
    section.sh_offset = offset;
    section.sh_size = size;
    section.sh_addralign = 1;
    sections.push_back(section);
    return static_cast<uint16_t>(sections.size() - 1);
  };
  const uint16_t relocations = add_section(".rela.dyn", SHT_RELA, SHF_ALLOC, kRelocationsOffset,
                                           kRelocationsOffset, sizeof(Elf64_Rela));
  if (empty_text) {
    add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, kDataVaddr - 0x1000, kDataOffset,
                0);
  }
  const uint16_t data =
      add_section(".data", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, kDataVaddr, kDataOffset, kDataSize);
  const uint16_t symtab =
      add_section(".symtab", SHT_SYMTAB, 0, 0, kSymtabOffset, kSymbolCount * sizeof(Elf64_Sym));
  add_section(".strtab", SHT_STRTAB, 0, 0, strtab_offset, strtab.size());
  const uint16_t names = add_section(".shstrtab", SHT_STRTAB, 0, 0, shstrtab_offset, 0);
  sections[names].sh_size = shstrtab.size();
  sections[relocations].sh_link = symtab;
  sections[relocations].sh_entsize = sizeof(Elf64_Rela);
  sections[symtab].sh_link = symtab + 1;
  sections[symtab].sh_info = 1;
  sections[symtab].sh_entsize = sizeof(Elf64_Sym);
  const uint64_t shoff = (shstrtab_offset + shstrtab.size() + 7) & ~uint64_t{7};

  std::vector<uint8_t> image(shoff + sections.size() * sizeof(Elf64_Shdr), 0);
  Elf64_Ehdr header{};
  std::memcpy(header.e_ident, EI_MAGIC, EI_MAGIC_SIZE);
  header.e_ident[EI_CLASS] = ELFCLASS64;
  header.e_ident[EI_DATA] = ELFDATA2LSB;
  header.e_ident[EI_VERSION] = 1;
  header.e_ident[EI_OSABI] = ELFOSABI_AMDGPU_HSA;
  header.e_ident[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V5;
  header.e_type = ET_DYN;
  header.e_machine = EM_AMDGPU;
  header.e_version = 1;
  header.e_phoff = sizeof(Elf64_Ehdr);
  header.e_shoff = shoff;
  header.e_flags = machine;
  header.e_ehsize = sizeof(Elf64_Ehdr);
  header.e_phentsize = sizeof(Elf64_Phdr);
  header.e_phnum = 2;
  header.e_shentsize = sizeof(Elf64_Shdr);
  header.e_shnum = static_cast<uint16_t>(sections.size());
  header.e_shstrndx = names;
  std::memcpy(image.data(), &header, sizeof(header));

  // A read-only LOAD for the headers and relocations, and a read-write one for .data.
  std::array<Elf64_Phdr, 2> segments{};
  segments[0].p_type = PT_LOAD;
  segments[0].p_flags = kRead;
  segments[0].p_filesz = kRelocationsOffset + sizeof(Elf64_Rela);
  segments[0].p_memsz = segments[0].p_filesz;
  segments[0].p_align = 0x1000;
  segments[1].p_type = PT_LOAD;
  segments[1].p_flags = kRead | kWrite;
  segments[1].p_offset = kDataOffset;
  segments[1].p_vaddr = kDataVaddr;
  segments[1].p_paddr = kDataVaddr;
  segments[1].p_filesz = kDataSize;
  segments[1].p_memsz = kDataSize;
  segments[1].p_align = 0x1000;
  std::memcpy(image.data() + header.e_phoff, segments.data(), sizeof(segments));

  Elf64_Rela slot{};
  slot.r_offset = kSlotVaddr;
  slot.r_info = R_AMDGPU_RELATIVE64;
  slot.r_addend = static_cast<int64_t>(kDataVaddr);
  std::memcpy(image.data() + kRelocationsOffset, &slot, sizeof(slot));
  std::memcpy(image.data() + kDataOffset, &kTargetValue, sizeof(kTargetValue));

  std::array<Elf64_Sym, kSymbolCount> symbols{};
  symbols[1].st_name = target_name;
  symbols[1].st_info = elf_symbol_info(kElfSymbolBindGlobal, kElfSymbolTypeObject);
  symbols[1].st_shndx = data;
  symbols[1].st_value = kDataVaddr;
  symbols[1].st_size = sizeof(kTargetValue);
  symbols[2].st_name = slot_name;
  symbols[2].st_info = elf_symbol_info(kElfSymbolBindGlobal, kElfSymbolTypeObject);
  symbols[2].st_shndx = data;
  symbols[2].st_value = kSlotVaddr;
  symbols[2].st_size = sizeof(uint64_t);
  std::memcpy(image.data() + kSymtabOffset, symbols.data(), sizeof(symbols));
  std::memcpy(image.data() + strtab_offset, strtab.data(), strtab.size());
  std::memcpy(image.data() + shstrtab_offset, shstrtab.data(), shstrtab.size());
  std::memcpy(image.data() + shoff, sections.data(), sections.size() * sizeof(Elf64_Shdr));
  return image;
}

} // namespace rocjitsu::test_support
