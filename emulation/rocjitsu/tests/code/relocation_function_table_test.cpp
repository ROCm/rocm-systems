// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "../rewritable_test_util.h"
#include "amdgpu_elf_test_support.h"
#include "decode_test_util.h"
#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/patch/code_object_patcher.h"
#include "rocjitsu/code/relocation_function_table.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/isa_family.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace rocjitsu {
namespace {

uint32_t add_name(std::vector<uint8_t> &names, std::string_view name) {
  const uint32_t offset = static_cast<uint32_t>(names.size());
  names.insert(names.end(), name.begin(), name.end());
  names.push_back('\0');
  return offset;
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

uint64_t relocation_info(uint32_t symbol, uint32_t type) {
  return (static_cast<uint64_t>(symbol) << 32) | type;
}

std::vector<uint8_t> make_relocation_function_table_elf(std::span<const uint32_t> text_words = {}) {
  constexpr uint64_t kTextVaddr = 0x1000;
  constexpr uint64_t kTableVaddr = 0x2000;
  constexpr uint64_t kGotVaddr = 0x3000;
  constexpr uint64_t kTextOffset = 0x100;
  const std::array<uint32_t, 4> default_text = {0xbf800000u, 0xbf800000u, 0xbf800000u, 0xbf800000u};
  if (text_words.empty()) {
    text_words = default_text;
  }
  const uint64_t text_size = text_words.size() * sizeof(uint32_t);
  constexpr uint64_t kTableSize = 24;
  constexpr uint64_t kGotSize = 8;

  std::vector<uint8_t> shstrtab{'\0'};
  const uint32_t text_name = add_name(shstrtab, ".text");
  const uint32_t data_name = add_name(shstrtab, ".data.rel.ro");
  const uint32_t got_name = add_name(shstrtab, ".got");
  const uint32_t dynsym_name = add_name(shstrtab, ".dynsym");
  const uint32_t rela_name = add_name(shstrtab, ".rela.dyn");
  const uint32_t shstrtab_name = add_name(shstrtab, ".shstrtab");

  const uint64_t data_offset = kTextOffset + text_size;
  const uint64_t got_offset = data_offset + kTableSize;
  const uint64_t dynsym_offset = align_up(got_offset + kGotSize, 8);
  constexpr size_t kSymbolCount = 2;
  const uint64_t rela_offset = dynsym_offset + kSymbolCount * sizeof(Elf64_Sym);
  constexpr size_t kRelaCount = 3;
  const uint64_t shstrtab_offset = rela_offset + kRelaCount * sizeof(Elf64_Rela);
  const uint64_t shoff = align_up(shstrtab_offset + shstrtab.size(), 8);
  constexpr uint16_t kSectionCount = 7;
  std::vector<uint8_t> image(shoff + kSectionCount * sizeof(Elf64_Shdr), 0);

  Elf64_Ehdr ehdr{};
  std::memcpy(ehdr.e_ident, EI_MAGIC, EI_MAGIC_SIZE);
  ehdr.e_ident[EI_CLASS] = ELFCLASS64;
  ehdr.e_ident[EI_OSABI] = ELFOSABI_AMDGPU_HSA;
  ehdr.e_type = ET_DYN;
  ehdr.e_machine = EM_AMDGPU;
  ehdr.e_version = 1;
  ehdr.e_shoff = shoff;
  ehdr.e_flags = EF_AMDGPU_MACH_AMDGCN_GFX1250;
  ehdr.e_ehsize = sizeof(Elf64_Ehdr);
  ehdr.e_shentsize = sizeof(Elf64_Shdr);
  ehdr.e_shnum = kSectionCount;
  ehdr.e_shstrndx = 6;
  std::memcpy(image.data(), &ehdr, sizeof(ehdr));

  std::memcpy(image.data() + kTextOffset, text_words.data(), text_size);

  std::array<Elf64_Sym, kSymbolCount> symbols{};
  symbols[1].st_info = elf_symbol_info(kElfSymbolBindGlobal, kElfSymbolTypeObject);
  symbols[1].st_shndx = 2;
  symbols[1].st_value = kTableVaddr;
  symbols[1].st_size = kTableSize;
  std::memcpy(image.data() + dynsym_offset, symbols.data(), sizeof(symbols));

  std::array<Elf64_Rela, kRelaCount> relas{};
  relas[0].r_offset = kGotVaddr;
  relas[0].r_info = relocation_info(1, R_AMDGPU_ABS64);
  relas[1].r_offset = kTableVaddr;
  relas[1].r_info = relocation_info(0, R_AMDGPU_RELATIVE64);
  relas[1].r_addend = kTextVaddr + 4;
  relas[2].r_offset = kTableVaddr + 16; // middle slot is intentionally null.
  relas[2].r_info = relocation_info(0, R_AMDGPU_RELATIVE64);
  relas[2].r_addend = kTextVaddr + std::min<uint64_t>(12, text_size - sizeof(uint32_t));
  std::memcpy(image.data() + rela_offset, relas.data(), sizeof(relas));
  std::memcpy(image.data() + shstrtab_offset, shstrtab.data(), shstrtab.size());

  std::array<Elf64_Shdr, kSectionCount> shdrs{};
  shdrs[1] = {.sh_name = text_name,
              .sh_type = SHT_PROGBITS,
              .sh_flags = SHF_ALLOC | SHF_EXECINSTR,
              .sh_addr = kTextVaddr,
              .sh_offset = kTextOffset,
              .sh_size = text_size,
              .sh_link = 0,
              .sh_info = 0,
              .sh_addralign = 4,
              .sh_entsize = 0};
  shdrs[2] = {.sh_name = data_name,
              .sh_type = SHT_PROGBITS,
              .sh_flags = SHF_ALLOC,
              .sh_addr = kTableVaddr,
              .sh_offset = data_offset,
              .sh_size = kTableSize,
              .sh_link = 0,
              .sh_info = 0,
              .sh_addralign = 8,
              .sh_entsize = 0};
  shdrs[3] = {.sh_name = got_name,
              .sh_type = SHT_PROGBITS,
              .sh_flags = SHF_ALLOC,
              .sh_addr = kGotVaddr,
              .sh_offset = got_offset,
              .sh_size = kGotSize,
              .sh_link = 0,
              .sh_info = 0,
              .sh_addralign = 8,
              .sh_entsize = 0};
  shdrs[4] = {.sh_name = dynsym_name,
              .sh_type = SHT_DYNSYM,
              .sh_flags = 0,
              .sh_addr = 0,
              .sh_offset = dynsym_offset,
              .sh_size = sizeof(symbols),
              .sh_link = 0,
              .sh_info = 1,
              .sh_addralign = 8,
              .sh_entsize = sizeof(Elf64_Sym)};
  shdrs[5] = {.sh_name = rela_name,
              .sh_type = SHT_RELA,
              .sh_flags = 0,
              .sh_addr = 0,
              .sh_offset = rela_offset,
              .sh_size = sizeof(relas),
              .sh_link = 4,
              .sh_info = 0,
              .sh_addralign = 8,
              .sh_entsize = sizeof(Elf64_Rela)};
  shdrs[6] = {.sh_name = shstrtab_name,
              .sh_type = SHT_STRTAB,
              .sh_flags = 0,
              .sh_addr = 0,
              .sh_offset = shstrtab_offset,
              .sh_size = shstrtab.size(),
              .sh_link = 0,
              .sh_info = 0,
              .sh_addralign = 1,
              .sh_entsize = 0};
  std::memcpy(image.data() + shoff, shdrs.data(), sizeof(shdrs));
  return image;
}

// Retain the fixture's allocated GOT slot, but make its sole relocation name a
// function symbol at .text + 4. No RELATIVE64 addend can require the missing
// mapping on the symbol writer's behalf. The unused relocation storage holds
// the optional one-byte tail without changing any section's file placement.
std::vector<uint8_t> make_text_symbol_reference_elf(bool trailing_partial_record,
                                                    bool nonallocated_reference) {
  std::vector<uint8_t> image = make_relocation_function_table_elf();
  Elf64_Ehdr header = {};
  std::memcpy(&header, image.data(), sizeof(header));
  std::vector<Elf64_Shdr> sections(header.e_shnum);
  std::memcpy(sections.data(), image.data() + header.e_shoff, sections.size() * sizeof(Elf64_Shdr));
  constexpr uint16_t kTextSectionIndex = 1;
  constexpr uint16_t kRelocationSectionIndex = 5;
  constexpr uint32_t kReferencedSymbolIndex = 1;
  const Elf64_Shdr &text = sections[kTextSectionIndex];
  Elf64_Shdr &relocations = sections[kRelocationSectionIndex];
  const Elf64_Shdr &symbols = sections[relocations.sh_link];
  const Elf64_Sym symbol = {.st_name = 0,
                            .st_info = elf_symbol_info(kElfSymbolBindGlobal, kElfSymbolTypeFunc),
                            .st_other = 0,
                            .st_shndx = kTextSectionIndex,
                            .st_value = text.sh_addr + sizeof(uint32_t),
                            .st_size = sizeof(uint32_t)};
  std::memcpy(image.data() + symbols.sh_offset + kReferencedSymbolIndex * sizeof(symbol), &symbol,
              sizeof(symbol));
  // The existing first record is ABS64(symbol 1, addend 0) into the GOT slot.
  relocations.sh_size = sizeof(Elf64_Rela) + (trailing_partial_record ? 1u : 0u);
  relocations.sh_info = nonallocated_reference ? header.e_shstrndx : SHN_UNDEF;
  if (trailing_partial_record) {
    image[relocations.sh_offset + sizeof(Elf64_Rela)] = 0xa5;
  }
  std::memcpy(image.data() + header.e_shoff, sections.data(), sections.size() * sizeof(Elf64_Shdr));
  return image;
}

std::vector<uint32_t> make_table_dispatch_text(uint8_t soffset = 124, uint32_t ioffset = 0) {
  std::vector<uint32_t> words;
  auto append32 = [&](uint32_t word) { words.push_back(word); };
  auto append64 = [&](uint64_t encoding) {
    words.push_back(static_cast<uint32_t>(encoding));
    words.push_back(static_cast<uint32_t>(encoding >> 32));
  };

  auto getpc = std::bit_cast<cdna5::Sop1MachineInst>(0xbe804700u);
  getpc.sdst = 0;
  append32(std::bit_cast<uint32_t>(getpc));

  auto add = std::bit_cast<cdna5::Sop2MachineInst>(0xa9800000u);
  add.sdst = 0;
  add.ssrc0 = 0;
  add.ssrc1 = 254;
  append32(std::bit_cast<uint32_t>(add));
  append64(0x3000u - 0x1004u);

  auto got_load = std::bit_cast<cdna5::SmemMachineInst>(uint64_t{0xf4002000u});
  got_load.sbase = 0;
  got_load.sdata = 2;
  got_load.soffset = soffset;
  got_load.ioffset = ioffset;
  append64(std::bit_cast<uint64_t>(got_load));

  auto table_load = got_load;
  table_load.sbase = 1; // encoded in SGPR-pair units: s[2:3].
  table_load.sdata = 4;
  table_load.scale_offset = 1;
  table_load.soffset = 6;
  append64(std::bit_cast<uint64_t>(table_load));

  auto swap = std::bit_cast<cdna5::Sop1MachineInst>(0xbe804900u);
  swap.sdst = 30;
  swap.ssrc0 = 4;
  append32(std::bit_cast<uint32_t>(swap));
  append32(0xbfb00000u); // s_endpgm continuation

  auto setpc = std::bit_cast<cdna5::Sop1MachineInst>(0xbe804800u);
  setpc.ssrc0 = 30;
  append32(std::bit_cast<uint32_t>(setpc));
  return words;
}

// Direct indexed dispatch that reaches the table base by adding @p add_literal to
// the getpc result. Callers pick the literal to match whatever text base the
// analysis is told to assume, including a two's-complement negative value when the
// table sits below .text.
std::vector<uint32_t> make_direct_table_dispatch_text_with_addend(uint64_t add_literal) {
  std::vector<uint32_t> words;
  auto append32 = [&](uint32_t word) { words.push_back(word); };
  auto append64 = [&](uint64_t encoding) {
    words.push_back(static_cast<uint32_t>(encoding));
    words.push_back(static_cast<uint32_t>(encoding >> 32));
  };

  auto getpc = std::bit_cast<cdna5::Sop1MachineInst>(0xbe804700u);
  getpc.sdst = 54;
  append32(std::bit_cast<uint32_t>(getpc));

  auto add = std::bit_cast<cdna5::Sop2MachineInst>(0xa9800000u);
  add.sdst = 54;
  add.ssrc0 = 54;
  add.ssrc1 = 254;
  append32(std::bit_cast<uint32_t>(add));
  append64(add_literal);

  auto table_load = std::bit_cast<cdna5::SmemMachineInst>(uint64_t{0xf4002000u});
  table_load.sbase = 27; // encoded in SGPR-pair units: s[54:55].
  table_load.sdata = 0;
  table_load.scale_offset = 1;
  table_load.soffset = 2;
  append64(std::bit_cast<uint64_t>(table_load));

  auto swap = std::bit_cast<cdna5::Sop1MachineInst>(0xbe804900u);
  swap.sdst = 30;
  swap.ssrc0 = 0;
  append32(std::bit_cast<uint32_t>(swap));
  append32(0xbfb00000u); // s_endpgm continuation

  auto setpc = std::bit_cast<cdna5::Sop1MachineInst>(0xbe804800u);
  setpc.ssrc0 = 30;
  append32(std::bit_cast<uint32_t>(setpc));
  return words;
}

std::vector<uint32_t> make_direct_table_dispatch_text() {
  return make_direct_table_dispatch_text_with_addend(0x2000u - 0x1004u);
}

// Same direct indexed dispatch as make_direct_table_dispatch_text(), but the
// table base is built with TWO s_add_nc_u64 literal adds instead of one. The
// patcher can only rewrite a single recorded add offset, so discovery must refuse
// to resolve this (fail closed) rather than emit a dispatch whose first addend
// still executes.
std::vector<uint32_t> make_double_add_table_dispatch_text() {
  std::vector<uint32_t> words;
  auto append32 = [&](uint32_t word) { words.push_back(word); };
  auto append64 = [&](uint64_t encoding) {
    words.push_back(static_cast<uint32_t>(encoding));
    words.push_back(static_cast<uint32_t>(encoding >> 32));
  };

  auto getpc = std::bit_cast<cdna5::Sop1MachineInst>(0xbe804700u);
  getpc.sdst = 54;
  append32(std::bit_cast<uint32_t>(getpc)); // 0x00: s_get_pc_i64 s[54:55].

  auto add = std::bit_cast<cdna5::Sop2MachineInst>(0xa9800000u);
  add.sdst = 54;
  add.ssrc0 = 54;
  add.ssrc1 = 254;
  append32(std::bit_cast<uint32_t>(add)); // 0x04: s_add_nc_u64 (first add).
  append64(0x800u);                       // 0x08: literal; getpc value 0x1004 + 0x800 = 0x1804.

  append32(std::bit_cast<uint32_t>(add)); // 0x10: s_add_nc_u64 (second add).
  append64(0x2000u - 0x1804u);            // 0x14: literal; 0x1804 + 0x7FC = 0x2000 (table base).

  auto table_load = std::bit_cast<cdna5::SmemMachineInst>(uint64_t{0xf4002000u});
  table_load.sbase = 27; // s[54:55].
  table_load.sdata = 0;
  table_load.scale_offset = 1;
  table_load.soffset = 2;
  append64(std::bit_cast<uint64_t>(table_load)); // 0x18: s_load_b64.

  auto swap = std::bit_cast<cdna5::Sop1MachineInst>(0xbe804900u);
  swap.sdst = 30;
  swap.ssrc0 = 0;
  append32(std::bit_cast<uint32_t>(swap)); // 0x20: s_swap_pc_i64.
  append32(0xbfb00000u);                   // 0x24: s_endpgm continuation.

  auto setpc = std::bit_cast<cdna5::Sop1MachineInst>(0xbe804800u);
  setpc.ssrc0 = 30;
  append32(std::bit_cast<uint32_t>(setpc)); // 0x28: s_set_pc_i64.
  return words;
}

void remove_got_reference(std::vector<uint8_t> &image) {
  Elf64_Ehdr ehdr{};
  std::memcpy(&ehdr, image.data(), sizeof(ehdr));
  std::vector<Elf64_Shdr> sections(ehdr.e_shnum);
  std::memcpy(sections.data(), image.data() + ehdr.e_shoff, sections.size() * sizeof(Elf64_Shdr));
  const auto rela = std::ranges::find(sections, SHT_RELA, &Elf64_Shdr::sh_type);
  ASSERT_NE(rela, sections.end());
  Elf64_Rela first{};
  std::memcpy(&first, image.data() + rela->sh_offset, sizeof(first));
  first.r_info = relocation_info(0, 0);
  std::memcpy(image.data() + rela->sh_offset, &first, sizeof(first));
}

// Mutate the first R_AMDGPU_RELATIVE64 relocation in the .rela section via a
// caller-supplied editor, so negative tests can corrupt one table entry's slot
// offset or addend and confirm discovery rejects just that entry.
void edit_first_relative64(std::vector<uint8_t> &image,
                           const std::function<void(Elf64_Rela &)> &editor) {
  Elf64_Ehdr ehdr{};
  std::memcpy(&ehdr, image.data(), sizeof(ehdr));
  std::vector<Elf64_Shdr> sections(ehdr.e_shnum);
  std::memcpy(sections.data(), image.data() + ehdr.e_shoff, sections.size() * sizeof(Elf64_Shdr));
  const auto rela_shdr = std::ranges::find(sections, SHT_RELA, &Elf64_Shdr::sh_type);
  ASSERT_NE(rela_shdr, sections.end());
  const size_t count = rela_shdr->sh_size / sizeof(Elf64_Rela);
  for (size_t i = 0; i < count; ++i) {
    const uint64_t off = rela_shdr->sh_offset + i * sizeof(Elf64_Rela);
    Elf64_Rela rela{};
    std::memcpy(&rela, image.data() + off, sizeof(rela));
    if (elf_reloc_type(rela.r_info) != R_AMDGPU_RELATIVE64) {
      continue;
    }
    editor(rela);
    std::memcpy(image.data() + off, &rela, sizeof(rela));
    return;
  }
  FAIL() << "no R_AMDGPU_RELATIVE64 relocation found to edit";
}

void append_nonallocated_relocations(std::vector<uint8_t> &image,
                                     std::span<const Elf64_Rela> relocations) {
  Elf64_Ehdr ehdr{};
  std::memcpy(&ehdr, image.data(), sizeof(ehdr));
  std::vector<Elf64_Shdr> sections(ehdr.e_shnum);
  std::memcpy(sections.data(), image.data() + ehdr.e_shoff, sections.size() * sizeof(Elf64_Shdr));

  const uint64_t relocation_offset = ehdr.e_shoff;
  const auto *bytes = reinterpret_cast<const uint8_t *>(relocations.data());
  image.insert(image.begin() + static_cast<std::ptrdiff_t>(relocation_offset), bytes,
               bytes + relocations.size_bytes());

  Elf64_Shdr metadata_relocations{};
  metadata_relocations.sh_type = SHT_RELA;
  metadata_relocations.sh_offset = relocation_offset;
  metadata_relocations.sh_size = relocations.size_bytes();
  metadata_relocations.sh_link = 4;
  metadata_relocations.sh_info = ehdr.e_shstrndx;
  metadata_relocations.sh_addralign = alignof(Elf64_Rela);
  metadata_relocations.sh_entsize = sizeof(Elf64_Rela);
  sections.push_back(metadata_relocations);

  ehdr.e_shoff += relocations.size_bytes();
  ehdr.e_shnum = static_cast<uint16_t>(sections.size());
  image.resize(ehdr.e_shoff + sections.size() * sizeof(Elf64_Shdr));
  std::memcpy(image.data(), &ehdr, sizeof(ehdr));
  std::memcpy(image.data() + ehdr.e_shoff, sections.data(), sections.size() * sizeof(Elf64_Shdr));
}

TEST(RelocationFunctionTable, DiscoversGotReferencedRelativeTextPointers) {
  const auto image = make_relocation_function_table_elf();
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());

  const auto tables = discover_relocation_function_tables(object);
  ASSERT_EQ(tables.size(), 1u);
  EXPECT_EQ(tables[0].table_vaddr, 0x2000u);
  EXPECT_EQ(tables[0].table_size, 24u);
  EXPECT_EQ(tables[0].got_slot_vaddrs, std::vector<uint64_t>{0x3000u});
  ASSERT_EQ(tables[0].entries.size(), 2u);
  EXPECT_EQ(tables[0].entries[0].slot_vaddr, 0x2000u);
  EXPECT_EQ(tables[0].entries[0].target_text_offset, 4u);
  EXPECT_EQ(tables[0].entries[1].slot_vaddr, 0x2010u);
  EXPECT_EQ(tables[0].entries[1].target_text_offset, 12u);
}

TEST(RelocationFunctionTable, PreservesSizedTextFunctionGaps) {
  const std::vector<uint32_t> text_words(12, 0xbf800000u);
  const std::vector<test_support::TestTextFunction> functions = {
      {.offset_word = 0, .words = 1},
      {.offset_word = 4, .words = 2},
      {.offset_word = 9, .words = 1},
  };
  const auto image = test_support::make_minimal_amdgpu_elf_with_two_kernels_and_function_pointers(
      text_words, /*kernel1_entry_word=*/8, functions);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());

  const auto ranges = discover_text_function_symbol_ranges(object);
  ASSERT_EQ(ranges.size(), functions.size());
  EXPECT_EQ(ranges[0].start_offset, 0u);
  EXPECT_EQ(ranges[0].size, 4u);
  EXPECT_EQ(ranges[1].start_offset, 16u);
  EXPECT_EQ(ranges[1].size, 8u);
  EXPECT_EQ(ranges[2].start_offset, 36u);
  EXPECT_EQ(ranges[2].size, 4u);
  EXPECT_LT(ranges[0].start_offset + ranges[0].size, ranges[1].start_offset);
  EXPECT_LT(ranges[1].start_offset + ranges[1].size, ranges[2].start_offset);
}

struct FunctionExtentSymbol {
  uint64_t value;
  uint64_t size;
  uint16_t section = 1;
  uint8_t type = kElfSymbolTypeFunc;
  std::string_view name = {};
};

// Literal ELF records keep the extent oracle independent of symbol discovery,
// kernel-descriptor association and generated instruction builders.
std::vector<uint8_t> make_function_extent_elf(std::span<const FunctionExtentSymbol> functions,
                                              uint16_t file_type = ET_DYN, uint64_t text_size = 64,
                                              bool multiple_text = false,
                                              uint32_t symbol_table_type = SHT_SYMTAB) {
  constexpr uint64_t kTextOffset = 0x100;
  constexpr uint64_t kTextVaddr = 0x1000;
  std::vector<uint8_t> section_names{'\0'};
  const uint32_t text_name = add_name(section_names, ".text");
  const uint32_t data_name = add_name(section_names, ".data");
  const uint32_t symbols_name = add_name(section_names, ".symtab");
  const uint32_t strings_name = add_name(section_names, ".strtab");
  const uint32_t section_names_name = add_name(section_names, ".shstrtab");
  std::vector<uint8_t> names{'\0'};
  std::vector<Elf64_Sym> symbols(functions.size() + 1);
  for (size_t index = 0; index < functions.size(); ++index) {
    const FunctionExtentSymbol &function = functions[index];
    symbols[index + 1] = {.st_name = function.name.empty() ? 0 : add_name(names, function.name),
                          .st_info = elf_symbol_info(kElfSymbolBindGlobal, function.type),
                          .st_other = 0,
                          .st_shndx = function.section,
                          .st_value = function.value,
                          .st_size = function.size};
  }
  const uint64_t data_offset = align_up(kTextOffset + text_size, 8);
  const uint64_t symbols_offset = data_offset + 64;
  const uint64_t strings_offset = symbols_offset + symbols.size() * sizeof(Elf64_Sym);
  const uint64_t section_names_offset = strings_offset + names.size();
  const uint64_t section_headers_offset = align_up(section_names_offset + section_names.size(), 8);
  constexpr uint16_t kSectionCount = 6;
  std::vector<uint8_t> image(section_headers_offset + kSectionCount * sizeof(Elf64_Shdr), 0);
  Elf64_Ehdr header = {};
  std::memcpy(header.e_ident, EI_MAGIC, EI_MAGIC_SIZE);
  header.e_ident[EI_CLASS] = ELFCLASS64;
  header.e_ident[EI_DATA] = ELFDATA2LSB;
  header.e_ident[EI_VERSION] = 1;
  header.e_ident[EI_OSABI] = ELFOSABI_AMDGPU_HSA;
  header.e_type = file_type;
  header.e_machine = EM_AMDGPU;
  header.e_version = 1;
  header.e_shoff = section_headers_offset;
  header.e_flags = EF_AMDGPU_MACH_AMDGCN_GFX1250;
  header.e_ehsize = sizeof(Elf64_Ehdr);
  header.e_shentsize = sizeof(Elf64_Shdr);
  header.e_shnum = kSectionCount;
  header.e_shstrndx = 5;
  std::array<Elf64_Shdr, kSectionCount> sections = {};
  sections[1] = {.sh_name = text_name,
                 .sh_type = SHT_PROGBITS,
                 .sh_flags = SHF_ALLOC | SHF_EXECINSTR,
                 .sh_addr = kTextVaddr,
                 .sh_offset = kTextOffset,
                 .sh_size = text_size,
                 .sh_link = 0,
                 .sh_info = 0,
                 .sh_addralign = 4,
                 .sh_entsize = 0};
  sections[2] = {.sh_name = multiple_text ? text_name : data_name,
                 .sh_type = SHT_PROGBITS,
                 .sh_flags = multiple_text ? SHF_ALLOC | SHF_EXECINSTR : SHF_ALLOC,
                 .sh_addr = 0x2000,
                 .sh_offset = data_offset,
                 .sh_size = 64,
                 .sh_link = 0,
                 .sh_info = 0,
                 .sh_addralign = 4,
                 .sh_entsize = 0};
  sections[3] = {.sh_name = symbols_name,
                 .sh_type = symbol_table_type,
                 .sh_flags = 0,
                 .sh_addr = 0,
                 .sh_offset = symbols_offset,
                 .sh_size = symbols.size() * sizeof(Elf64_Sym),
                 .sh_link = 4,
                 .sh_info = 1,
                 .sh_addralign = 8,
                 .sh_entsize = sizeof(Elf64_Sym)};
  sections[4] = {.sh_name = strings_name,
                 .sh_type = SHT_STRTAB,
                 .sh_flags = 0,
                 .sh_addr = 0,
                 .sh_offset = strings_offset,
                 .sh_size = names.size(),
                 .sh_link = 0,
                 .sh_info = 0,
                 .sh_addralign = 1,
                 .sh_entsize = 0};
  sections[5] = {.sh_name = section_names_name,
                 .sh_type = SHT_STRTAB,
                 .sh_flags = 0,
                 .sh_addr = 0,
                 .sh_offset = section_names_offset,
                 .sh_size = section_names.size(),
                 .sh_link = 0,
                 .sh_info = 0,
                 .sh_addralign = 1,
                 .sh_entsize = 0};
  std::memcpy(image.data(), &header, sizeof(header));
  std::memcpy(image.data() + symbols_offset, symbols.data(), symbols.size() * sizeof(Elf64_Sym));
  std::memcpy(image.data() + strings_offset, names.data(), names.size());
  std::memcpy(image.data() + section_names_offset, section_names.data(), section_names.size());
  std::memcpy(image.data() + section_headers_offset, sections.data(), sizeof(sections));
  return image;
}

void expect_function_extents(std::span<const TextFunctionSymbolExtent> actual,
                             std::span<const TextFunctionSymbolExtent> expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t index = 0; index < expected.size(); ++index) {
    EXPECT_EQ(actual[index].range.start_offset, expected[index].range.start_offset);
    EXPECT_EQ(actual[index].range.size, expected[index].range.size);
    EXPECT_EQ(actual[index].inferred_from_zero, expected[index].inferred_from_zero);
  }
}

void expect_strict_function_ranges(std::span<const TextFunctionSymbolRange> actual,
                                   std::span<const TextFunctionSymbolRange> expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t index = 0; index < expected.size(); ++index) {
    EXPECT_EQ(actual[index].start_offset, expected[index].start_offset);
    EXPECT_EQ(actual[index].size, expected[index].size);
  }
}

TEST(RelocationFunctionTable, FunctionExtentsKeepExplicitGapsAndDeduplicateAliases) {
  const std::array<FunctionExtentSymbol, 4> functions = {{
      {.value = 0x1024, .size = 4},
      {.value = 0x1000, .size = 4},
      {.value = 0x1010, .size = 8},
      {.value = 0x1010, .size = 8},
  }};
  const std::vector<uint8_t> image = make_function_extent_elf(functions);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const std::array<TextFunctionSymbolExtent, 3> expected = {{
      {.range = {.start_offset = 0, .size = 4}},
      {.range = {.start_offset = 16, .size = 8}},
      {.range = {.start_offset = 36, .size = 4}},
  }};
  expect_function_extents(discover_text_function_symbol_extents(object), expected);
  const std::array<TextFunctionSymbolRange, 3> strict = {{{.start_offset = 0, .size = 4},
                                                          {.start_offset = 16, .size = 8},
                                                          {.start_offset = 36, .size = 4}}};
  expect_strict_function_ranges(discover_text_function_symbol_ranges(object), strict);
  EXPECT_EQ(discover_text_function_symbol_offsets(object), (std::vector<uint64_t>{0, 16, 36}));
}

TEST(RelocationFunctionTable, ZeroFunctionExtentsReachNextDistinctEntryAndTextEnd) {
  for (uint16_t file_type : {ET_DYN, ET_REL}) {
    SCOPED_TRACE(file_type);
    const uint64_t base = file_type == ET_REL ? 0 : 0x1000;
    const std::array<FunctionExtentSymbol, 7> functions = {{
        {.value = base + 48, .size = 0},
        {.value = base, .size = 0},
        {.value = base + 16, .size = 0},
        {.value = base, .size = 0},
        {.value = base + 2, .size = 0},
        {.value = base + 4, .size = 0, .type = kElfSymbolTypeObject},
        {.value = base + 8, .size = 0, .section = 2},
    }};
    const std::vector<uint8_t> image = make_function_extent_elf(functions, file_type);
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    const std::array<TextFunctionSymbolExtent, 3> expected = {{
        {.range = {.start_offset = 0, .size = 16}, .inferred_from_zero = true},
        {.range = {.start_offset = 16, .size = 32}, .inferred_from_zero = true},
        {.range = {.start_offset = 48, .size = 16}, .inferred_from_zero = true},
    }};
    expect_function_extents(discover_text_function_symbol_extents(object), expected);
    EXPECT_TRUE(discover_text_function_symbol_ranges(object).empty());
    EXPECT_TRUE(discover_text_function_symbol_offsets(object).empty());
    EXPECT_TRUE(discover_externally_resolvable_text_function_offsets(object).empty());
  }
}

TEST(RelocationFunctionTable, ZeroFunctionAliasesPreferUnambiguousExplicitSize) {
  const std::array<FunctionExtentSymbol, 5> functions = {{
      {.value = 0x1000, .size = 0},
      {.value = 0x1000, .size = 8},
      {.value = 0x1000, .size = 0},
      {.value = 0x1000, .size = 8},
      {.value = 0x1010, .size = 0},
  }};
  const std::vector<uint8_t> image = make_function_extent_elf(functions);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const std::array<TextFunctionSymbolExtent, 2> expected = {{
      {.range = {.start_offset = 0, .size = 8}},
      {.range = {.start_offset = 16, .size = 48}, .inferred_from_zero = true},
  }};
  expect_function_extents(discover_text_function_symbol_extents(object), expected);
  const std::array<TextFunctionSymbolRange, 1> strict = {{{.start_offset = 0, .size = 8}}};
  expect_strict_function_ranges(discover_text_function_symbol_ranges(object), strict);
}

TEST(RelocationFunctionTable, ConflictingFunctionAliasesFallBackAndPreserveDistinctExtents) {
  const std::array<FunctionExtentSymbol, 5> functions = {{
      {.value = 0x1000, .size = 8},
      {.value = 0x1000, .size = 0},
      {.value = 0x1000, .size = 4},
      {.value = 0x1010, .size = 0},
      {.value = 0x1000, .size = 0},
  }};
  const std::vector<uint8_t> image = make_function_extent_elf(functions);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const std::array<TextFunctionSymbolExtent, 4> expected = {{
      {.range = {.start_offset = 0, .size = 4}},
      {.range = {.start_offset = 0, .size = 8}},
      {.range = {.start_offset = 0, .size = 16}, .inferred_from_zero = true},
      {.range = {.start_offset = 16, .size = 48}, .inferred_from_zero = true},
  }};
  expect_function_extents(discover_text_function_symbol_extents(object), expected);
  const std::array<TextFunctionSymbolRange, 2> strict = {
      {{.start_offset = 0, .size = 4}, {.start_offset = 0, .size = 8}}};
  expect_strict_function_ranges(discover_text_function_symbol_ranges(object), strict);
}

TEST(RelocationFunctionTable, FunctionExtentsPreserveExplicitOverlapAcrossDistinctEntries) {
  const std::array<FunctionExtentSymbol, 3> functions = {{
      {.value = 0x1000, .size = 0},
      {.value = 0x1000, .size = 32},
      {.value = 0x1010, .size = 16},
  }};
  const std::vector<uint8_t> image = make_function_extent_elf(functions);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const std::array<TextFunctionSymbolExtent, 2> expected = {{
      {.range = {.start_offset = 0, .size = 32}},
      {.range = {.start_offset = 16, .size = 16}},
  }};
  expect_function_extents(discover_text_function_symbol_extents(object), expected);
}

TEST(RelocationFunctionTable, FunctionAliasEvidenceIsSharedAcrossSymtabAndDynsym) {
  const std::array<FunctionExtentSymbol, 1> functions = {{{.value = 0x1000, .size = 0}}};
  std::vector<uint8_t> image = make_function_extent_elf(functions);
  Elf64_Ehdr header = {};
  std::memcpy(&header, image.data(), sizeof(header));
  Elf64_Shdr second_table = {};
  const uint64_t second_header_offset = header.e_shoff + 2 * sizeof(Elf64_Shdr);
  std::memcpy(&second_table, image.data() + second_header_offset, sizeof(second_table));
  // Reuse the fixture's 64-byte data payload for two literal DYNSYM records.
  const std::array<Elf64_Sym, 2> aliases = {
      Elf64_Sym{}, Elf64_Sym{.st_name = 0,
                             .st_info = elf_symbol_info(kElfSymbolBindGlobal, kElfSymbolTypeFunc),
                             .st_other = 0,
                             .st_shndx = 1,
                             .st_value = 0x1000,
                             .st_size = 8}};
  std::memcpy(image.data() + second_table.sh_offset, aliases.data(), sizeof(aliases));
  second_table.sh_type = SHT_DYNSYM;
  second_table.sh_size = sizeof(aliases);
  second_table.sh_link = 4;
  second_table.sh_entsize = sizeof(Elf64_Sym);
  std::memcpy(image.data() + second_header_offset, &second_table, sizeof(second_table));
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const std::array<TextFunctionSymbolExtent, 1> expected = {
      {{.range = {.start_offset = 0, .size = 8}}}};
  expect_function_extents(discover_text_function_symbol_extents(object), expected);
  const std::array<TextFunctionSymbolRange, 1> strict = {{{.start_offset = 0, .size = 8}}};
  expect_strict_function_ranges(discover_text_function_symbol_ranges(object), strict);
}

TEST(RelocationFunctionTable, MalformedSymbolTableRefusesAllExtentInferenceAcrossOtherTables) {
  const std::array<FunctionExtentSymbol, 1> functions = {{{.value = 0x1020, .size = 4}}};
  std::vector<uint8_t> image = make_function_extent_elf(functions);
  Elf64_Ehdr header = {};
  std::memcpy(&header, image.data(), sizeof(header));
  const uint64_t dynsym_header_offset = header.e_shoff + 2 * sizeof(Elf64_Shdr);
  Elf64_Shdr dynsym = {};
  std::memcpy(&dynsym, image.data() + dynsym_header_offset, sizeof(dynsym));
  const std::array<Elf64_Sym, 2> symbols = {
      Elf64_Sym{}, Elf64_Sym{.st_name = 0,
                             .st_info = elf_symbol_info(kElfSymbolBindGlobal, kElfSymbolTypeFunc),
                             .st_other = 0,
                             .st_shndx = 1,
                             .st_value = 0x1000,
                             .st_size = 0}};
  std::memcpy(image.data() + dynsym.sh_offset, symbols.data(), sizeof(symbols));
  dynsym.sh_type = SHT_DYNSYM;
  dynsym.sh_size = sizeof(symbols);
  dynsym.sh_link = 4;
  dynsym.sh_entsize = sizeof(Elf64_Sym);
  std::memcpy(image.data() + dynsym_header_offset, &dynsym, sizeof(dynsym));
  const uint64_t symtab_header_offset = header.e_shoff + 3 * sizeof(Elf64_Shdr);
  Elf64_Shdr symtab = {};
  std::memcpy(&symtab, image.data() + symtab_header_offset, sizeof(symtab));
  for (bool partial_tail : {true, false}) {
    std::vector<uint8_t> malformed = image;
    Elf64_Shdr unreadable = symtab;
    if (partial_tail) {
      ++unreadable.sh_size;
    } else {
      // Nonexecuting sections with invalid names are skipped before the
      // object's payload bounds check; its later symbol walk also skips this.
      unreadable.sh_name = std::numeric_limits<uint32_t>::max();
      unreadable.sh_offset = std::numeric_limits<uint64_t>::max();
    }
    std::memcpy(malformed.data() + symtab_header_offset, &unreadable, sizeof(unreadable));
    const AmdGpuCodeObject object(malformed.data(), malformed.size());
    // Both parser shapes stay valid. Skipping only the malformed table would
    // falsely extend the other table's zero FUNC through the whole text.
    ASSERT_TRUE(object.is_valid());
    if (partial_tail) {
      const std::array<TextFunctionSymbolRange, 1> strict = {{{.start_offset = 32, .size = 4}}};
      expect_strict_function_ranges(discover_text_function_symbol_ranges(object), strict);
      EXPECT_EQ(discover_text_function_symbol_offsets(object), (std::vector<uint64_t>{32}));
    } else {
      EXPECT_TRUE(discover_text_function_symbol_ranges(object).empty());
      EXPECT_TRUE(discover_text_function_symbol_offsets(object).empty());
    }
    EXPECT_TRUE(discover_text_function_symbol_extents(object).empty());
  }
}

TEST(RelocationFunctionTable, ExplicitExtentWinsWhenFallbackHasIdenticalBounds) {
  for (bool next_entry : {false, true}) {
    const uint64_t end = next_entry ? 16 : 64;
    std::vector<FunctionExtentSymbol> functions = {
        {.value = 0x1000, .size = 0},
        {.value = 0x1000, .size = 4},
        {.value = 0x1000, .size = end},
    };
    if (next_entry) {
      functions.push_back({.value = 0x1010, .size = 48});
    }
    const std::vector<uint8_t> image = make_function_extent_elf(functions);
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    std::vector<TextFunctionSymbolExtent> expected = {
        {.range = {.start_offset = 0, .size = 4}},
        {.range = {.start_offset = 0, .size = end}},
    };
    if (next_entry) {
      expected.push_back({.range = {.start_offset = 16, .size = 48}});
    }
    expect_function_extents(discover_text_function_symbol_extents(object), expected);
  }
}

TEST(RelocationFunctionTable, InvalidFunctionEntriesAndExtentsDoNotBecomeContainers) {
  const std::array<FunctionExtentSymbol, 12> functions = {{
      {.value = 0x1000, .size = 4},
      {.value = 0x1002, .size = 0},
      {.value = 0x0ffc, .size = 0},
      {.value = 0x1040, .size = 0},
      {.value = 0x1044, .size = 0},
      {.value = 0x1004, .size = 0, .section = SHN_UNDEF},
      {.value = 0x1008, .size = 0, .section = 2},
      {.value = 0x100c, .size = 0, .section = 0xfff1},
      {.value = 0x1010, .size = 3},
      {.value = 0x1020, .size = 36},
      {.value = 0x1030, .size = std::numeric_limits<uint64_t>::max()},
      {.value = 0x1004, .size = 0, .type = kElfSymbolTypeObject},
  }};
  const std::vector<uint8_t> image = make_function_extent_elf(functions);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const std::array<TextFunctionSymbolExtent, 1> expected = {
      {{.range = {.start_offset = 0, .size = 4}}}};
  expect_function_extents(discover_text_function_symbol_extents(object), expected);
  const std::array<TextFunctionSymbolRange, 1> strict = {{{.start_offset = 0, .size = 4}}};
  expect_strict_function_ranges(discover_text_function_symbol_ranges(object), strict);
  // The old entry-only query deliberately retains entries of malformed sized
  // symbols. Adding the extent API must not silently strengthen its contract.
  EXPECT_EQ(discover_text_function_symbol_offsets(object), (std::vector<uint64_t>{0, 16, 32, 48}));
}

TEST(RelocationFunctionTable, InvalidExplicitAliasIsRejectedWithoutInventingAReplacementSize) {
  for (uint64_t size : {uint64_t{3}, uint64_t{68}, std::numeric_limits<uint64_t>::max()}) {
    const std::array<FunctionExtentSymbol, 3> functions = {{
        {.value = 0x1000, .size = 0},
        {.value = 0x1000, .size = size},
        {.value = 0x1010, .size = 4},
    }};
    const std::vector<uint8_t> image = make_function_extent_elf(functions);
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    const std::array<TextFunctionSymbolExtent, 1> expected = {
        {{.range = {.start_offset = 16, .size = 4}}}};
    expect_function_extents(discover_text_function_symbol_extents(object), expected);
    const std::array<TextFunctionSymbolRange, 1> strict = {{{.start_offset = 16, .size = 4}}};
    expect_strict_function_ranges(discover_text_function_symbol_ranges(object), strict);
  }
}

TEST(RelocationFunctionTable, ValidEntriesStillDelimitInferenceWhenTheirExplicitSizeIsMalformed) {
  const std::array<FunctionExtentSymbol, 4> functions = {{
      {.value = 0x1000, .size = 0},
      {.value = 0x1010, .size = 3},
      {.value = 0x1020, .size = 0},
      {.value = 0x1030, .size = std::numeric_limits<uint64_t>::max()},
  }};
  const std::vector<uint8_t> image = make_function_extent_elf(functions);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const std::array<TextFunctionSymbolExtent, 2> expected = {{
      {.range = {.start_offset = 0, .size = 16}, .inferred_from_zero = true},
      {.range = {.start_offset = 32, .size = 16}, .inferred_from_zero = true},
  }};
  expect_function_extents(discover_text_function_symbol_extents(object), expected);
  EXPECT_TRUE(discover_text_function_symbol_ranges(object).empty());
}

TEST(RelocationFunctionTable, ZeroExtentRejectsAnUnalignedTextEnd) {
  const std::array<FunctionExtentSymbol, 1> functions = {{{.value = 0x1000, .size = 0}}};
  const std::vector<uint8_t> image = make_function_extent_elf(functions, ET_DYN, 14);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  EXPECT_TRUE(discover_text_function_symbol_extents(object).empty());
  EXPECT_TRUE(discover_text_function_symbol_ranges(object).empty());
}

TEST(RelocationFunctionTable, ExtentDiscoveryReadsSymtabAndDynsymWithoutInventingDescriptorBodies) {
  for (uint32_t table_type : {SHT_SYMTAB, SHT_DYNSYM}) {
    const std::array<FunctionExtentSymbol, 1> functions = {{{.value = 0x1000, .size = 0}}};
    const std::vector<uint8_t> image =
        make_function_extent_elf(functions, ET_DYN, 64, false, table_type);
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    const std::array<TextFunctionSymbolExtent, 1> expected = {
        {{.range = {.start_offset = 0, .size = 64}, .inferred_from_zero = true}}};
    expect_function_extents(discover_text_function_symbol_extents(object), expected);
    EXPECT_TRUE(discover_text_function_symbol_ranges(object).empty());
  }
  const std::array<FunctionExtentSymbol, 1> descriptor = {{
      {.value = 0x2000, .size = 64, .section = 2, .type = kElfSymbolTypeObject, .name = "only.kd"},
  }};
  for (std::span<const FunctionExtentSymbol> symbols :
       {std::span<const FunctionExtentSymbol>{},
        std::span<const FunctionExtentSymbol>(descriptor)}) {
    const std::vector<uint8_t> image = make_function_extent_elf(symbols);
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    if (!symbols.empty()) {
      EXPECT_EQ(object.kernel_descriptor_offset("only"), 0x2000u);
    }
    EXPECT_TRUE(discover_text_function_symbol_extents(object).empty());
    EXPECT_TRUE(discover_text_function_symbol_ranges(object).empty());
  }
}

TEST(RelocationFunctionTable, FunctionExtentDiscoveryRejectsMultipleTextSections) {
  const std::array<FunctionExtentSymbol, 1> functions = {{{.value = 0x1000, .size = 0}}};
  const std::vector<uint8_t> image = make_function_extent_elf(functions, ET_DYN, 64, true);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  ASSERT_EQ(object.text_sections().size(), 2u);
  EXPECT_TRUE(discover_text_function_symbol_extents(object).empty());
  EXPECT_TRUE(discover_text_function_symbol_ranges(object).empty());
}

TEST(RelocationFunctionTable, FunctionExtentDiscoveryRejectsMalformedHeadersAndSymbolTables) {
  const std::array<FunctionExtentSymbol, 1> functions = {{{.value = 0x1000, .size = 0}}};
  for (int corruption = 0; corruption < 7; ++corruption) {
    SCOPED_TRACE(corruption);
    std::vector<uint8_t> image = make_function_extent_elf(functions);
    Elf64_Ehdr header = {};
    std::memcpy(&header, image.data(), sizeof(header));
    Elf64_Shdr symbols = {};
    const uint64_t symbols_header_offset = header.e_shoff + 3 * sizeof(Elf64_Shdr);
    std::memcpy(&symbols, image.data() + symbols_header_offset, sizeof(symbols));
    switch (corruption) {
    case 0:
      header.e_shoff = std::numeric_limits<uint64_t>::max();
      std::memcpy(image.data(), &header, sizeof(header));
      break;
    case 1:
      --symbols.sh_entsize;
      break;
    case 2:
      symbols.sh_offset = std::numeric_limits<uint64_t>::max();
      break;
    case 3:
      symbols.sh_size = std::numeric_limits<uint64_t>::max();
      break;
    case 4:
      ++symbols.sh_size;
      break;
    case 5: {
      Elf64_Shdr text = {};
      const uint64_t text_header_offset = header.e_shoff + sizeof(Elf64_Shdr);
      std::memcpy(&text, image.data() + text_header_offset, sizeof(text));
      text.sh_size = std::numeric_limits<uint64_t>::max();
      std::memcpy(image.data() + text_header_offset, &text, sizeof(text));
      break;
    }
    case 6:
      symbols.sh_type = SHT_PROGBITS;
      symbols.sh_entsize = 0;
      break;
    }
    if (corruption != 0) {
      std::memcpy(image.data() + symbols_header_offset, &symbols, sizeof(symbols));
    }
    const AmdGpuCodeObject object(image.data(), image.size());
    EXPECT_TRUE(discover_text_function_symbol_extents(object).empty());
  }
}

TEST(RelocationFunctionTable, IgnoresExplicitNonAllocatedRelocations) {
  auto image = make_relocation_function_table_elf();
  const std::array<Elf64_Rela, 2> metadata_relocations = {
      Elf64_Rela{.r_offset = 0x2008u,
                 .r_info = relocation_info(0, R_AMDGPU_RELATIVE64),
                 .r_addend = 0x1008},
      Elf64_Rela{.r_offset = 0x3008u, .r_info = relocation_info(1, R_AMDGPU_ABS64), .r_addend = 0},
  };
  append_nonallocated_relocations(image, metadata_relocations);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());

  const auto tables = discover_relocation_function_tables(object);
  ASSERT_EQ(tables.size(), 1u);
  EXPECT_EQ(tables[0].got_slot_vaddrs, std::vector<uint64_t>{0x3000u});
  ASSERT_EQ(tables[0].entries.size(), 2u);
  EXPECT_EQ(tables[0].entries[0].slot_vaddr, 0x2000u);
  EXPECT_EQ(tables[0].entries[1].slot_vaddr, 0x2010u);
}

TEST(RelocationFunctionTable, DiscoveryRejectsMisalignedTableSlot) {
  // The first table entry's RELATIVE64 relocation points at table_vaddr + 4, which
  // is not a multiple of the 8-byte pointer stride from the table base. Discovery
  // must drop that entry (it cannot be a valid function-pointer slot) while keeping
  // the well-formed second entry.
  auto image = make_relocation_function_table_elf();
  edit_first_relative64(image, [](Elf64_Rela &rela) { rela.r_offset = 0x2000u + 4u; });
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());

  const auto tables = discover_relocation_function_tables(object);
  ASSERT_EQ(tables.size(), 1u);
  ASSERT_EQ(tables[0].entries.size(), 1u);
  EXPECT_EQ(tables[0].entries[0].slot_vaddr, 0x2010u);
  EXPECT_EQ(tables[0].entries[0].target_text_offset, 12u);
}

TEST(RelocationFunctionTable, DiscoveryRejectsOutOfTextAddend) {
  // The first table entry's RELATIVE64 addend points outside .text (into the table
  // section itself). A function-pointer slot must resolve into .text, so discovery
  // must drop that entry while keeping the in-text second entry.
  auto image = make_relocation_function_table_elf();
  edit_first_relative64(image, [](Elf64_Rela &rela) { rela.r_addend = 0x2000; });
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());

  const auto tables = discover_relocation_function_tables(object);
  ASSERT_EQ(tables.size(), 1u);
  ASSERT_EQ(tables[0].entries.size(), 1u);
  EXPECT_EQ(tables[0].entries[0].slot_vaddr, 0x2010u);
  EXPECT_EQ(tables[0].entries[0].target_text_offset, 12u);
}

TEST(RelocationFunctionTable, PatcherRetargetsRelativeTextAddends) {
  const auto image = make_relocation_function_table_elf();
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);

  const std::array<uint32_t, 6> expanded_text = {0xbf800000u, 0xbf800000u, 0xbf800000u,
                                                 0xbf800000u, 0xbf800000u, 0xbf800000u};
  constexpr std::array<TextOffsetRelocation, 2> mappings = {
      TextOffsetRelocation{.source_offset = 4, .target_offset = 8},
      TextOffsetRelocation{.source_offset = 12, .target_offset = 20},
  };
  constexpr std::array<PcRelativeDataRelocation, 1> data_mappings = {
      PcRelativeDataRelocation{
          .target_getpc_offset = 0, .target_literal_offset = 8, .source_target_vaddr = 0x3000},
  };
  const auto bytes = std::span<const uint8_t>(
      reinterpret_cast<const uint8_t *>(expanded_text.data()), sizeof(expanded_text));
  ASSERT_TRUE(patcher.replace_text(bytes, mappings, data_mappings));

  const auto patched = patcher.emit();
  Elf64_Ehdr ehdr{};
  std::memcpy(&ehdr, patched.data(), sizeof(ehdr));
  ASSERT_GT(ehdr.e_shnum, 5u);
  std::vector<Elf64_Shdr> shdrs(ehdr.e_shnum);
  std::memcpy(shdrs.data(), patched.data() + ehdr.e_shoff, shdrs.size() * sizeof(Elf64_Shdr));
  ASSERT_EQ(shdrs[5].sh_type, SHT_RELA);
  ASSERT_EQ(shdrs[5].sh_size, 3 * sizeof(Elf64_Rela));
  std::array<Elf64_Rela, 3> relas{};
  std::memcpy(relas.data(), patched.data() + shdrs[5].sh_offset, sizeof(relas));
  EXPECT_EQ(relas[1].r_addend, 0x1008);
  EXPECT_EQ(relas[2].r_addend, 0x1014);
  EXPECT_EQ(relas[1].r_offset, 0x2008u);
  EXPECT_EQ(relas[2].r_offset, 0x2018u);
  uint64_t relocated_got_delta = 0;
  std::memcpy(&relocated_got_delta, patched.data() + patcher.text_offset() + 8,
              sizeof(relocated_got_delta));
  EXPECT_EQ(relocated_got_delta, 0x2004u);
}

TEST(RelocationFunctionTable, PatcherRejectsRelativeTextAddendWithoutExactOffsetMap) {
  const auto image = make_relocation_function_table_elf();
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);

  const std::array<uint32_t, 6> expanded_text = {0xbf800000u, 0xbf800000u, 0xbf800000u,
                                                 0xbf800000u, 0xbf800000u, 0xbf800000u};
  // The fixture has RELATIVE64 addends targeting source offsets 4 and 12. Omit
  // the latter deliberately: accepting the partial map would leave one stale
  // function-table pointer in the output code object.
  constexpr std::array<TextOffsetRelocation, 1> incomplete_mapping = {
      TextOffsetRelocation{.source_offset = 4, .target_offset = 8},
  };
  const auto bytes = std::span<const uint8_t>(
      reinterpret_cast<const uint8_t *>(expanded_text.data()), sizeof(expanded_text));
  EXPECT_FALSE(patcher.replace_text(bytes, incomplete_mapping));
}

TEST(RelocationFunctionTable, PatcherRequiresSymbolMappingBeforePartialRelocationTail) {
  for (const bool trailing_partial_record : {false, true}) {
    SCOPED_TRACE(trailing_partial_record);
    for (const bool nonallocated_reference : {false, true}) {
      SCOPED_TRACE(nonallocated_reference);
      const std::vector<uint8_t> image =
          make_text_symbol_reference_elf(trailing_partial_record, nonallocated_reference);
      const std::vector<uint8_t> original_image = image;
      const AmdGpuCodeObject object(image.data(), image.size());
      ASSERT_TRUE(object.is_valid());
      CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);
      ASSERT_FALSE(patcher.has_unsupported_relocation_to_text());
      const std::array<uint32_t, 6> expanded_text = {0xbf800000u, 0xbf800000u, 0xbf800000u,
                                                     0xbf800000u, 0xbf800000u, 0xbf800000u};
      // A nonempty map must omit the referenced symbol at source offset 4;
      // an empty map takes the instrumentation path and does not remap symbols.
      constexpr std::array<TextOffsetRelocation, 1> incomplete_mapping = {
          TextOffsetRelocation{.source_offset = 0, .target_offset = 0}};
      const std::span<const uint8_t> bytes(reinterpret_cast<const uint8_t *>(expanded_text.data()),
                                           sizeof(expanded_text));
      EXPECT_EQ(patcher.replace_text(bytes, incomplete_mapping), nonallocated_reference);
      EXPECT_EQ(image, original_image);
      EXPECT_EQ(std::memcmp(object.image_data(), original_image.data(), original_image.size()), 0);
    }
  }
}

TEST(RelocationFunctionTable, PatcherRetargetsSymbolBeforePartialRelocationTail) {
  for (const bool trailing_partial_record : {false, true}) {
    SCOPED_TRACE(trailing_partial_record);
    const std::vector<uint8_t> image =
        make_text_symbol_reference_elf(trailing_partial_record, false);
    const std::vector<uint8_t> original_image = image;
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);
    ASSERT_FALSE(patcher.has_unsupported_relocation_to_text());
    const std::array<uint32_t, 6> expanded_text = {0xbf800000u, 0xbf800000u, 0xbf800000u,
                                                   0xbf800000u, 0xbf800000u, 0xbf800000u};
    constexpr std::array<TextOffsetRelocation, 1> mapping = {
        TextOffsetRelocation{.source_offset = 4, .target_offset = 8}};
    const std::span<const uint8_t> bytes(reinterpret_cast<const uint8_t *>(expanded_text.data()),
                                         sizeof(expanded_text));
    ASSERT_TRUE(patcher.replace_text(bytes, mapping));
    const std::vector<uint8_t> patched = patcher.emit();
    const AmdGpuCodeObject output(patched.data(), patched.size());
    ASSERT_TRUE(output.is_valid());
    const std::vector<Elf64_Shdr> sections = patcher.section_headers();
    const std::vector<Elf64_Shdr>::const_iterator symbols =
        std::ranges::find(sections, SHT_DYNSYM, &Elf64_Shdr::sh_type);
    ASSERT_NE(symbols, sections.end());
    ASSERT_GE(symbols->sh_size, 2 * sizeof(Elf64_Sym));
    Elf64_Sym symbol = {};
    std::memcpy(&symbol, patched.data() + symbols->sh_offset + sizeof(symbol), sizeof(symbol));
    EXPECT_EQ(symbol.st_value, output.text_sections().front()->vaddr() + 8);
    EXPECT_EQ(symbol.st_shndx, *output.text_sections().front()->sectionHeaderIndex());
    EXPECT_EQ(image, original_image);
    EXPECT_EQ(std::memcmp(object.image_data(), original_image.data(), original_image.size()), 0);
  }
}

TEST(RelocationFunctionTable, PatcherRejectsConflictingRelative64PlacementsAcrossScopes) {
  const auto image = make_relocation_function_table_elf();
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);

  const std::array<uint32_t, 6> expanded_text = {0xbf800000u, 0xbf800000u, 0xbf800000u,
                                                 0xbf800000u, 0xbf800000u, 0xbf800000u};
  // A shared source block emitted into more than one kernel-local scope produces
  // the SAME source offset with DIFFERENT relocated placements. A RELATIVE64
  // function pointer is dereferenced at runtime, so no single rewrite is correct:
  // the patcher must fail closed rather than collapse to one arbitrary clone. The
  // fixture dereferences source offset 4 as a RELATIVE64 addend; provide two
  // conflicting targets for it (plus the required mapping for source offset 12).
  constexpr std::array<TextOffsetRelocation, 3> conflicting = {
      TextOffsetRelocation{.source_offset = 4, .target_offset = 8},
      TextOffsetRelocation{.source_offset = 4, .target_offset = 16},
      TextOffsetRelocation{.source_offset = 12, .target_offset = 20},
  };
  const auto bytes = std::span<const uint8_t>(
      reinterpret_cast<const uint8_t *>(expanded_text.data()), sizeof(expanded_text));
  EXPECT_FALSE(patcher.replace_text(bytes, conflicting));
}

TEST(RelocationFunctionTable, ResolvesDynamicDispatchThroughGotAndTableLoads) {
  const auto text_words = make_table_dispatch_text();
  const auto image = make_relocation_function_table_elf(text_words);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const auto tables = discover_relocation_function_tables(object);
  ASSERT_EQ(tables.size(), 1u);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::array<uint64_t, 1> leaders{40};
  const auto blocks = build_valid_blocks(object, *decoder, rocjitsu::IsaFamily::Cdna5, leaders);
  const auto dispatches =
      analyze_relocation_pairs(blocks, tables, 0x1000, /*wave_size=*/32).dispatches;
  ASSERT_EQ(dispatches.size(), 1u);
  EXPECT_EQ(dispatches[0].table_index, 0u);
  EXPECT_EQ(dispatches[0].source_call_offset, 32u);
  EXPECT_EQ(dispatches[0].return_sreg, 30u);
  EXPECT_EQ(dispatches[0].source_getpc_offset, 0u);
  EXPECT_EQ(dispatches[0].source_address_add_offset, 4u);
  EXPECT_EQ(dispatches[0].source_table_address_vaddr, 0x3000u);
}

TEST(RelocationFunctionTable, GotSlotLoadRequiresAConstantZeroOffset) {
  for (uint8_t soffset : {0, 4, 124}) {
    for (uint32_t ioffset : {0u, 8u}) {
      SCOPED_TRACE(unsigned(soffset));
      SCOPED_TRACE(ioffset);
      const auto text_words = make_table_dispatch_text(soffset, ioffset);
      const auto image = make_relocation_function_table_elf(text_words);
      const AmdGpuCodeObject object(image.data(), image.size());
      ASSERT_TRUE(object.is_valid());
      const auto tables = discover_relocation_function_tables(object);
      ASSERT_EQ(tables.size(), 1u);
      auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
      std::array<uint64_t, 1> leaders{40};
      const auto blocks = build_valid_blocks(object, *decoder, rocjitsu::IsaFamily::Cdna5, leaders);
      const auto dispatches =
          analyze_relocation_pairs(blocks, tables, 0x1000, /*wave_size=*/32).dispatches;
      EXPECT_EQ(dispatches.size(), soffset == 124 && ioffset == 0 ? 1u : 0u);
    }
  }
}

TEST(RelocationFunctionTable, ResolvesRcclDirectIndexedTableDispatch) {
  const auto text_words = make_direct_table_dispatch_text();
  auto image = make_relocation_function_table_elf(text_words);
  remove_got_reference(image);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());

  const auto tables = discover_relocation_function_tables(object);
  ASSERT_EQ(tables.size(), 1u);
  EXPECT_TRUE(tables[0].got_slot_vaddrs.empty());

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::array<uint64_t, 1> leaders{32};
  const auto blocks = build_valid_blocks(object, *decoder, rocjitsu::IsaFamily::Cdna5, leaders);
  const auto analysis = analyze_relocation_pairs(blocks, tables, 0x1000, /*wave_size=*/32);
  const auto &dispatches = analysis.dispatches;
  ASSERT_EQ(dispatches.size(), 1u);
  EXPECT_EQ(dispatches[0].table_index, 0u);
  EXPECT_EQ(dispatches[0].source_call_offset, 24u);
  EXPECT_EQ(dispatches[0].return_sreg, 30u);
  EXPECT_EQ(dispatches[0].source_getpc_offset, 0u);
  EXPECT_EQ(dispatches[0].source_address_add_offset, 4u);
  EXPECT_EQ(dispatches[0].source_table_address_vaddr, 0x2000u);

  ASSERT_EQ(analysis.address_builders.size(), 1u);
  EXPECT_EQ(analysis.address_builders[0].source_getpc_offset, 0u);
  EXPECT_EQ(analysis.address_builders[0].source_address_add_offset, 4u);
  EXPECT_EQ(analysis.address_builders[0].target_vaddr, 0x2000u);

  const auto table_free_analysis = analyze_relocation_pairs(blocks, {}, 0x1000, /*wave_size=*/32);
  ASSERT_EQ(table_free_analysis.address_builders.size(), 1u);
  EXPECT_EQ(table_free_analysis.address_builders[0].source_getpc_offset,
            analysis.address_builders[0].source_getpc_offset);
  EXPECT_EQ(table_free_analysis.address_builders[0].source_address_add_offset,
            analysis.address_builders[0].source_address_add_offset);
  EXPECT_EQ(table_free_analysis.address_builders[0].target_vaddr,
            analysis.address_builders[0].target_vaddr);
}

TEST(RelocationFunctionTable, RejectsChainedAddressAddDispatch) {
  const auto text_words = make_double_add_table_dispatch_text();
  auto image = make_relocation_function_table_elf(text_words);
  remove_got_reference(image);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());

  const auto tables = discover_relocation_function_tables(object);
  ASSERT_EQ(tables.size(), 1u);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::array<uint64_t, 1> leaders{44};
  const auto blocks = build_valid_blocks(object, *decoder, rocjitsu::IsaFamily::Cdna5, leaders);
  const auto dispatches =
      analyze_relocation_pairs(blocks, tables, 0x1000, /*wave_size=*/32).dispatches;
  // The base is built with two literal adds; only one add offset can be relocated,
  // so the dispatch must fail closed rather than resolve to a value whose first
  // addend would still execute.
  EXPECT_TRUE(dispatches.empty());
}

TEST(RelocationFunctionTable, ResolvesBackwardTableAddress) {
  // The table sits BELOW the assumed text base, so the address is built by adding a
  // two's-complement negative literal to the getpc result, which wraps modulo
  // 2^64. Discovery must perform modulo arithmetic and still recognize the table,
  // rather than treating the expected wraparound as overflow and rejecting a valid
  // kernel. Assume text base 0x4000 (above the 0x2000 table); getpc value is
  // 0x4004, so the literal is the wrapped 0x2000 - 0x4004.
  constexpr uint64_t kAssumedTextVaddr = 0x4000u;
  const uint64_t backward_addend = 0x2000u - (kAssumedTextVaddr + 0x4u);
  const auto text_words = make_direct_table_dispatch_text_with_addend(backward_addend);
  auto image = make_relocation_function_table_elf(text_words);
  remove_got_reference(image);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());

  const auto tables = discover_relocation_function_tables(object);
  ASSERT_EQ(tables.size(), 1u);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::array<uint64_t, 1> leaders{32};
  const auto blocks = build_valid_blocks(object, *decoder, rocjitsu::IsaFamily::Cdna5, leaders);
  const auto dispatches =
      analyze_relocation_pairs(blocks, tables, kAssumedTextVaddr, /*wave_size=*/32).dispatches;
  ASSERT_EQ(dispatches.size(), 1u);
  EXPECT_EQ(dispatches[0].table_index, 0u);
  EXPECT_EQ(dispatches[0].source_table_address_vaddr, 0x2000u);
}

TEST(RelocationFunctionTable, RocrDynamicWriteSizesMatchSupportedLoaderForms) {
  struct ExpectedWrite {
    uint32_t type;
    uint64_t bytes;
  };
  constexpr std::array<ExpectedWrite, 5> writes = {{
      {.type = R_AMDGPU_ABS32_LO, .bytes = 4},
      {.type = R_AMDGPU_ABS32_HI, .bytes = 4},
      {.type = R_AMDGPU_ABS32, .bytes = 4},
      {.type = R_AMDGPU_ABS64, .bytes = 8},
      {.type = R_AMDGPU_RELATIVE64, .bytes = 8},
  }};
  for (const ExpectedWrite &write : writes) {
    SCOPED_TRACE(write.type);
    const std::optional<uint64_t> size = rocr_dynamic_relocation_write_size(write.type);
    ASSERT_TRUE(size);
    EXPECT_EQ(*size, write.bytes);
  }
  // Modern REL32/REL64, GOT/REL32 split forms and REL16 have static ABI
  // encodings, but ROCr does not implement them as dynamic writes.
  for (const uint32_t type : {R_AMDGPU_NONE, 4u, 5u, 7u, 8u, 9u, 10u, 11u, 12u, 14u,
                              std::numeric_limits<uint32_t>::max()}) {
    SCOPED_TRACE(type);
    EXPECT_FALSE(rocr_dynamic_relocation_write_size(type));
  }
}

TEST(RelocationFunctionTable, PatcherChecksCompleteDynamicWriteIntervalsAndKeepsOtherPolicies) {
  constexpr uint64_t text_address = 0x1000;
  struct Case {
    const char *name;
    uint32_t type;
    uint64_t place;
    uint32_t target = SHN_UNDEF;
    uint16_t elf_type = ET_DYN;
    uint32_t section_type = SHT_RELA;
    uint64_t stride = sizeof(Elf64_Rela);
    uint64_t table_size = sizeof(Elf64_Rela);
    bool valid_image = true;
    bool overlaps;
  };
  const std::array<Case, 20> cases = {{
      {.name = "ABS64 crosses",
       .type = R_AMDGPU_ABS64,
       .place = text_address - 4,
       .overlaps = true},
      {.name = "ABS64 touches",
       .type = R_AMDGPU_ABS64,
       .place = text_address - 8,
       .overlaps = false},
      {.name = "ABS32 crosses",
       .type = R_AMDGPU_ABS32,
       .place = text_address - 2,
       .overlaps = true},
      {.name = "ABS32 touches",
       .type = R_AMDGPU_ABS32,
       .place = text_address - 4,
       .overlaps = false},
      {.name = "after text", .type = R_AMDGPU_ABS64, .place = text_address + 16, .overlaps = false},
      {.name = "inside text", .type = R_AMDGPU_ABS64, .place = text_address + 12, .overlaps = true},
      {.name = "write end overflows",
       .type = R_AMDGPU_ABS64,
       .place = std::numeric_limits<uint64_t>::max() - 3,
       .overlaps = true},
      {.name = "unsupported dynamic REL64",
       .type = 5,
       .place = text_address - 4,
       .overlaps = false},
      {.name = "dynamic NONE checked separately",
       .type = R_AMDGPU_NONE,
       .place = text_address,
       .overlaps = false},
      {.name = "static NONE ignored",
       .type = R_AMDGPU_NONE,
       .place = text_address,
       .target = 1,
       .overlaps = false},
      {.name = "static prefix retains place policy",
       .type = R_AMDGPU_ABS64,
       .place = text_address - 4,
       .target = 1,
       .overlaps = false},
      {.name = "static in-text retains rejection",
       .type = R_AMDGPU_ABS64,
       .place = text_address,
       .target = 1,
       .overlaps = true},
      {.name = "ET_REL section offset",
       .type = R_AMDGPU_ABS64,
       .place = 0,
       .target = 1,
       .elf_type = ET_REL,
       .overlaps = true},
      {.name = "ET_REL touches end",
       .type = R_AMDGPU_ABS64,
       .place = 16,
       .target = 1,
       .elf_type = ET_REL,
       .overlaps = false},
      {.name = "malformed dynamic stride rejected before patcher",
       .type = R_AMDGPU_ABS64,
       .place = text_address - 4,
       .stride = 1,
       .valid_image = false,
       .overlaps = false},
      {.name = "dynamic complete record before partial tail",
       .type = R_AMDGPU_ABS64,
       .place = text_address - 4,
       .table_size = sizeof(Elf64_Rela) + 1,
       .overlaps = true},
      {.name = "SHT_REL retains place policy",
       .type = R_AMDGPU_ABS64,
       .place = text_address - 4,
       .section_type = SHT_REL,
       .stride = sizeof(Elf64_Rel),
       .table_size = sizeof(Elf64_Rel),
       .overlaps = false},
      {.name = "ABS32_LO crosses",
       .type = R_AMDGPU_ABS32_LO,
       .place = text_address - 2,
       .overlaps = true},
      {.name = "ABS32_HI crosses",
       .type = R_AMDGPU_ABS32_HI,
       .place = text_address - 2,
       .overlaps = true},
      {.name = "RELATIVE64 crosses",
       .type = R_AMDGPU_RELATIVE64,
       .place = text_address - 4,
       .overlaps = true},
  }};
  for (const Case &item : cases) {
    SCOPED_TRACE(item.name);
    std::vector<uint8_t> image = make_relocation_function_table_elf();
    Elf64_Ehdr header = {};
    std::memcpy(&header, image.data(), sizeof(header));
    header.e_ident[EI_DATA] = ELFDATA2LSB;
    header.e_ident[EI_VERSION] = 1;
    header.e_ident[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V5;
    header.e_type = item.elf_type;
    std::memcpy(image.data(), &header, sizeof(header));
    std::vector<Elf64_Shdr> sections(header.e_shnum);
    std::memcpy(sections.data(), image.data() + header.e_shoff,
                sections.size() * sizeof(Elf64_Shdr));
    Elf64_Shdr &relocations = sections[5];
    relocations.sh_type = item.section_type;
    relocations.sh_info = item.target;
    relocations.sh_entsize = item.stride;
    relocations.sh_size = item.table_size;
    const Elf64_Rela relocation = {
        .r_offset = item.place, .r_info = relocation_info(1, item.type), .r_addend = 0};
    std::memcpy(image.data() + relocations.sh_offset, &relocation, sizeof(relocation));
    std::memcpy(image.data() + header.e_shoff, sections.data(),
                sections.size() * sizeof(Elf64_Shdr));
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_EQ(object.is_valid(), item.valid_image);
    if (!item.valid_image) {
      continue; // The parser rejects this form before shared patcher admission.
    }
    const CodeObjectPatcher patcher(object);
    EXPECT_EQ(patcher.has_relocations_within_text(), item.overlaps);
    if (item.type == R_AMDGPU_NONE) {
      EXPECT_EQ(patcher.has_rocr_rejected_none_relocation(), item.target == SHN_UNDEF);
    }
  }
}

} // namespace
} // namespace rocjitsu
