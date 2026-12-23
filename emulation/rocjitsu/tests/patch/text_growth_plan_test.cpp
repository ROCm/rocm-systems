// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "../dbi_test_util.h"
#include "../elf_test_support.h"
#include "../rewritable_test_util.h"
#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/patch/code_object_patcher.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/code/patch/kernel_text_layout.h"
#include "rocjitsu/isa/isa_family.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rocjitsu {
namespace {

struct SectionSpec {
  std::string_view name;
  uint32_t type = SHT_PROGBITS;
  uint64_t flags = 0;
  uint64_t vaddr = 0;
  uint64_t offset = 0;
  uint64_t size = 0;
  uint64_t align = 1;
  uint32_t link = 0;
  uint32_t info = 0;
  uint64_t entsize = 0;
  std::span<const uint8_t> contents = {}; // Zero-filled when empty.
};

struct SegmentSpec {
  uint32_t type = PT_LOAD;
  uint32_t flags = 0;
  uint64_t offset = 0;
  uint64_t vaddr = 0;
  uint64_t filesz = 0;
  uint64_t memsz = 0;
  uint64_t align = 0x1000;
};

struct SymbolSpec {
  uint16_t section = 0; // Section header index, or SHN_ABS.
  uint64_t value = 0;
  std::string_view name = {};
  uint8_t type = kElfSymbolTypeNone;
  uint64_t size = 0;
  uint8_t bind = kElfSymbolBindGlobal;
};

constexpr uint32_t kRead = 0x4;
constexpr uint32_t kWrite = 0x2;
constexpr uint32_t kGnuRelro = 0x6474e552;

// Section header indices in the images below: index 0 is SHT_NULL, then the specs in order.
constexpr size_t kTextIndex = 1;
constexpr size_t kDynamicIndex = 2;
constexpr size_t kDataIndex = 3;
constexpr size_t kBssIndex = 4;

// .text [0x1200, 0x1240). In the default layout, storage starts one page later, and a second RW
// LOAD follows a gap, as in lld output:
//
//   0x1200     0x1240      0x2240     0x2260         0x3480       0x3490
//   |.text     |   hole    |.dynamic  |     gap      |.data .bss  |
//   RX LOAD----|           RW LOAD----|              RW LOAD------|
//              V           N                                      load end
//
// .text starts at file offset 0x200, leaving room for eight program headers after the ELF header.
constexpr uint64_t kTextVaddr = 0x1200;
constexpr uint64_t kTextOffset = 0x200;
constexpr uint64_t kTextSize = 0x40;
constexpr uint64_t kTextEnd = kTextVaddr + kTextSize;
constexpr uint64_t kTextFileEnd = kTextOffset + kTextSize;
constexpr uint64_t kDynamicVaddr = 0x2240;
constexpr uint64_t kGapVaddr = 0x3000;
constexpr uint64_t kDataVaddr = 0x3480;
constexpr uint64_t kDataOffset = 0x480;
constexpr uint64_t kLoadEnd = 0x3490;
constexpr uint64_t kAbsoluteValue = 0x20000;
// Every moved LOAD is 0x1000-aligned, so any growth up to a page moves storage by one page.
constexpr uint64_t kGrowth = 0x40;
constexpr uint64_t kDelta = 0x1000;

// Builds an ET_DYN AMDGPU image with the given payload sections, LOADs and symbols. Program
// headers follow the ELF header; the symbol, string and section tables follow the payload.
std::vector<uint8_t> make_layout_elf(std::span<const SectionSpec> sections,
                                     std::span<const SegmentSpec> segments,
                                     std::span<const SymbolSpec> symbols) {
  std::vector<uint8_t> shstrtab{'\0'};
  std::vector<uint32_t> names;
  for (const SectionSpec &section : sections) {
    names.push_back(test::add_elf_name(shstrtab, section.name));
  }
  const uint32_t symtab_name = test::add_elf_name(shstrtab, ".symtab");
  const uint32_t strtab_name = test::add_elf_name(shstrtab, ".strtab");
  const uint32_t shstrtab_name = test::add_elf_name(shstrtab, ".shstrtab");
  std::vector<uint8_t> strtab{'\0'};
  std::vector<uint32_t> symbol_names;
  for (const SymbolSpec &symbol : symbols) {
    symbol_names.push_back(symbol.name.empty() ? 0 : test::add_elf_name(strtab, symbol.name));
  }

  const uint64_t program_headers_end = sizeof(Elf64_Ehdr) + segments.size() * sizeof(Elf64_Phdr);
  uint64_t payload_end = program_headers_end;
  for (const SectionSpec &section : sections) {
    EXPECT_LE(program_headers_end, section.offset) << "program headers overlap " << section.name;
    if (section.type != SHT_NOBITS) {
      payload_end = std::max(payload_end, section.offset + section.size);
    }
  }
  const uint64_t strtab_offset = payload_end;
  const uint64_t symtab_offset = test::align_up_for_test(strtab_offset + strtab.size(), 8);
  const uint64_t symtab_size = (symbols.size() + 1) * sizeof(Elf64_Sym);
  const uint64_t shstrtab_offset = symtab_offset + symtab_size;
  const uint64_t shoff = test::align_up_for_test(shstrtab_offset + shstrtab.size(), 8);
  const size_t section_count = sections.size() + 4;
  std::vector<uint8_t> image(shoff + section_count * sizeof(Elf64_Shdr), 0);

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
  header.e_phoff = segments.empty() ? 0 : sizeof(Elf64_Ehdr);
  header.e_shoff = shoff;
  header.e_flags = EF_AMDGPU_MACH_AMDGCN_GFX1200;
  header.e_ehsize = sizeof(Elf64_Ehdr);
  header.e_phentsize = sizeof(Elf64_Phdr);
  header.e_phnum = static_cast<uint16_t>(segments.size());
  header.e_shentsize = sizeof(Elf64_Shdr);
  header.e_shnum = static_cast<uint16_t>(section_count);
  header.e_shstrndx = static_cast<uint16_t>(section_count - 1);
  test_support::write_elf_struct_for_test(image, 0, header);

  for (size_t index = 0; index < segments.size(); ++index) {
    const SegmentSpec &spec = segments[index];
    const Elf64_Phdr segment = {.p_type = spec.type,
                                .p_flags = spec.flags,
                                .p_offset = spec.offset,
                                .p_vaddr = spec.vaddr,
                                .p_paddr = spec.vaddr,
                                .p_filesz = spec.filesz,
                                .p_memsz = spec.memsz,
                                .p_align = spec.align};
    test_support::write_elf_struct_for_test(image, header.e_phoff + index * sizeof(Elf64_Phdr),
                                            segment);
  }

  for (size_t index = 0; index < symbols.size(); ++index) {
    const Elf64_Sym symbol = {.st_name = symbol_names[index],
                              .st_info = elf_symbol_info(symbols[index].bind, symbols[index].type),
                              .st_other = 0,
                              .st_shndx = symbols[index].section,
                              .st_value = symbols[index].value,
                              .st_size = symbols[index].size};
    test_support::write_elf_struct_for_test(image, symtab_offset + (index + 1) * sizeof(Elf64_Sym),
                                            symbol);
  }
  std::memcpy(image.data() + strtab_offset, strtab.data(), strtab.size());
  std::memcpy(image.data() + shstrtab_offset, shstrtab.data(), shstrtab.size());
  for (const SectionSpec &section : sections) {
    if (!section.contents.empty()) {
      EXPECT_EQ(section.contents.size(), section.size) << section.name;
      std::memcpy(image.data() + section.offset, section.contents.data(), section.contents.size());
    }
  }

  std::vector<Elf64_Shdr> headers(section_count);
  for (size_t index = 0; index < sections.size(); ++index) {
    const SectionSpec &spec = sections[index];
    headers[index + 1] = {.sh_name = names[index],
                          .sh_type = spec.type,
                          .sh_flags = spec.flags,
                          .sh_addr = spec.vaddr,
                          .sh_offset = spec.offset,
                          .sh_size = spec.size,
                          .sh_link = spec.link,
                          .sh_info = spec.info,
                          .sh_addralign = spec.align,
                          .sh_entsize = spec.entsize};
  }
  const size_t symtab_index = sections.size() + 1;
  headers[symtab_index] = {.sh_name = symtab_name,
                           .sh_type = SHT_SYMTAB,
                           .sh_flags = 0,
                           .sh_addr = 0,
                           .sh_offset = symtab_offset,
                           .sh_size = symtab_size,
                           .sh_link = static_cast<uint32_t>(symtab_index + 1),
                           .sh_info = 1,
                           .sh_addralign = 8,
                           .sh_entsize = sizeof(Elf64_Sym)};
  headers[symtab_index + 1] = {.sh_name = strtab_name,
                               .sh_type = SHT_STRTAB,
                               .sh_flags = 0,
                               .sh_addr = 0,
                               .sh_offset = strtab_offset,
                               .sh_size = strtab.size(),
                               .sh_link = 0,
                               .sh_info = 0,
                               .sh_addralign = 1,
                               .sh_entsize = 0};
  headers[symtab_index + 2] = {.sh_name = shstrtab_name,
                               .sh_type = SHT_STRTAB,
                               .sh_flags = 0,
                               .sh_addr = 0,
                               .sh_offset = shstrtab_offset,
                               .sh_size = shstrtab.size(),
                               .sh_link = 0,
                               .sh_info = 0,
                               .sh_addralign = 1,
                               .sh_entsize = 0};
  for (size_t index = 0; index < headers.size(); ++index) {
    test_support::write_elf_struct_for_test(image, shoff + index * sizeof(Elf64_Shdr),
                                            headers[index]);
  }
  return image;
}

constexpr SectionSpec kText = {.name = ".text",
                               .flags = SHF_ALLOC | SHF_EXECINSTR,
                               .vaddr = kTextVaddr,
                               .offset = kTextOffset,
                               .size = kTextSize,
                               .align = 4};
constexpr SegmentSpec kTextLoad = {.flags = kRead | PF_X,
                                   .offset = kTextOffset,
                                   .vaddr = kTextVaddr,
                                   .filesz = kTextSize,
                                   .memsz = kTextSize};

// The default layout drawn above, or with .dynamic starting exactly at the old .text end.
std::vector<SectionSpec> storage_sections(uint64_t dynamic_vaddr = kDynamicVaddr) {
  return {
      kText,
      {.name = ".dynamic",
       .flags = SHF_ALLOC | SHF_WRITE,
       .vaddr = dynamic_vaddr,
       .offset = kTextFileEnd,
       .size = 0x20,
       .align = 8},
      {.name = ".data",
       .flags = SHF_ALLOC | SHF_WRITE,
       .vaddr = kDataVaddr,
       .offset = kDataOffset,
       .size = 8},
      {.name = ".bss",
       .type = SHT_NOBITS,
       .flags = SHF_ALLOC | SHF_WRITE,
       .vaddr = kDataVaddr + 8,
       .offset = kDataOffset + 8,
       .size = 8},
  };
}

std::vector<SegmentSpec> storage_segments(uint64_t dynamic_vaddr = kDynamicVaddr) {
  return {
      kTextLoad,
      {.flags = kRead | kWrite,
       .offset = kTextFileEnd,
       .vaddr = dynamic_vaddr,
       .filesz = 0x20,
       .memsz = 0x20},
      {.flags = kRead | kWrite,
       .offset = kDataOffset,
       .vaddr = kDataVaddr,
       .filesz = 8,
       .memsz = 16},
  };
}

std::vector<SymbolSpec> storage_symbols() {
  return {
      {.section = SHN_ABS, .value = kAbsoluteValue},
      {.section = kTextIndex, .value = kTextEnd},
      {.section = kDataIndex, .value = kDataVaddr},
  };
}

std::vector<uint8_t> make_storage_elf(uint64_t dynamic_vaddr = kDynamicVaddr) {
  return make_layout_elf(storage_sections(dynamic_vaddr), storage_segments(dynamic_vaddr),
                         storage_symbols());
}

TextGrowthPlan plan_for(const std::vector<uint8_t> &image, uint64_t growth) {
  const AmdGpuCodeObject object(image.data(), image.size());
  EXPECT_TRUE(object.is_valid());
  // The refusal is written only on failure, so a successful plan leaves the caller's value.
  TextGrowthRefusal refusal = TextGrowthRefusal::Hole;
  FailureOr<TextGrowthPlan> plan =
      rocjitsu::test_support::rewritable_patcher(object).plan_text_growth(growth, refusal);
  EXPECT_TRUE(plan.succeeded());
  EXPECT_EQ(refusal, TextGrowthRefusal::Hole);
  return std::move(plan).value();
}

void expect_relocated(const TextGrowthPlan &plan, uint64_t vaddr, uint64_t expected) {
  TextGrowthRefusal refusal = TextGrowthRefusal::InvalidLayout;
  const FailureOr<uint64_t> result = plan.relocated(vaddr, refusal);
  ASSERT_TRUE(result.succeeded()) << std::hex << vaddr;
  EXPECT_EQ(result.value(), expected) << std::hex << vaddr;
}

void expect_value_refused(const TextGrowthPlan &plan, uint64_t vaddr, TextGrowthRefusal expected) {
  TextGrowthRefusal refusal = TextGrowthRefusal::InvalidLayout;
  EXPECT_TRUE(plan.relocated(vaddr, refusal).failed()) << std::hex << vaddr;
  EXPECT_EQ(refusal, expected) << std::hex << vaddr;
}

void expect_place(const TextGrowthPlan &plan, uint64_t vaddr, uint64_t expected) {
  TextGrowthRefusal refusal = TextGrowthRefusal::InvalidLayout;
  const FailureOr<uint64_t> result = plan.relocated_place(vaddr, refusal);
  ASSERT_TRUE(result.succeeded()) << std::hex << vaddr;
  EXPECT_EQ(result.value(), expected) << std::hex << vaddr;
}

void expect_place_refused(const TextGrowthPlan &plan, uint64_t vaddr, TextGrowthRefusal expected) {
  TextGrowthRefusal refusal = TextGrowthRefusal::InvalidLayout;
  EXPECT_TRUE(plan.relocated_place(vaddr, refusal).failed()) << std::hex << vaddr;
  EXPECT_EQ(refusal, expected) << std::hex << vaddr;
}

std::optional<std::vector<Elf64_Phdr>> program_headers(const std::vector<uint8_t> &image) {
  const Elf64_Ehdr header = test_support::read_elf_struct_for_test<Elf64_Ehdr>(image, 0);
  return read_elf_table<Elf64_Phdr>(image, header.e_phoff, header.e_phnum, header.e_phentsize);
}

std::vector<uint8_t> instruction_bytes(std::initializer_list<uint32_t> words) {
  std::vector<uint8_t> bytes(words.size() * sizeof(uint32_t));
  std::memcpy(bytes.data(), std::data(words), bytes.size());
  return bytes;
}

uint64_t symbol_value(const std::vector<uint8_t> &image, size_t index) {
  const AmdGpuCodeObject object(image.data(), image.size());
  const std::vector<Elf64_Shdr> sections = CodeObjectPatcher(object).section_headers();
  const auto symtab = std::ranges::find(sections, SHT_SYMTAB, &Elf64_Shdr::sh_type);
  EXPECT_NE(symtab, sections.end());
  return test_support::read_elf_struct_for_test<Elf64_Sym>(image, symtab->sh_offset +
                                                                      index * sizeof(Elf64_Sym))
      .st_value;
}

// The first ElfAssumption @p image does not satisfy, or nullopt when verify() accepts it.
std::optional<ElfAssumption> broken_assumption(const std::vector<uint8_t> &image) {
  const AmdGpuCodeObject object(image.data(), image.size());
  EXPECT_TRUE(object.is_valid());
  // verify() writes the assumption only on failure.
  ElfAssumption failed = ElfAssumption::RepairableMovedDescriptors;
  const FailureOr<RewritableCodeObject> verified = RewritableCodeObject::verify(object, failed);
  if (verified.failed()) {
    return failed;
  }
  EXPECT_EQ(&verified.value().object(), &object);
  EXPECT_EQ(failed, ElfAssumption::RepairableMovedDescriptors);
  return std::nullopt;
}

TEST(TextGrowthPlan, MovesStorageAboveTextByOnePaddedDelta) {
  const TextGrowthPlan plan = plan_for(make_storage_elf(), kGrowth);
  EXPECT_EQ(plan.growth(), kGrowth);
  EXPECT_EQ(plan.text_vaddr(), kTextVaddr);
  EXPECT_EQ(plan.text_end_vaddr(), kTextEnd);
  EXPECT_EQ(plan.file_delta(), kDelta);
  EXPECT_EQ(plan.vaddr_delta(), kDelta);
  EXPECT_FALSE(plan.section_moves(kTextIndex));
  EXPECT_TRUE(plan.section_moves(kDynamicIndex));
  EXPECT_TRUE(plan.section_moves(kDataIndex));
  EXPECT_TRUE(plan.section_moves(kBssIndex));
  EXPECT_FALSE(plan.section_moves(kBssIndex + 1)); // .symtab is not allocated.
  EXPECT_FALSE(plan.segment_moves(0));
  EXPECT_TRUE(plan.segment_moves(1));
  EXPECT_TRUE(plan.segment_moves(2));
  EXPECT_TRUE(plan.moves_storage());
}

TEST(TextGrowthPlan, RelocatesAddressValuesByRange) {
  const TextGrowthPlan plan = plan_for(make_storage_elf(), kGrowth);
  expect_relocated(plan, kTextVaddr - 0x100, kTextVaddr - 0x100);
  expect_relocated(plan, kTextVaddr + 0x20, kTextVaddr + 0x20);
  expect_value_refused(plan, kTextEnd, TextGrowthRefusal::Hole);
  expect_value_refused(plan, kTextEnd + 0x800, TextGrowthRefusal::Hole);
  expect_value_refused(plan, kDynamicVaddr - 1, TextGrowthRefusal::Hole);
  expect_relocated(plan, kDynamicVaddr, kDynamicVaddr + kDelta);
  // In no section, between two moved LOADs: a folded offset such as .data - 0x480.
  expect_relocated(plan, kGapVaddr, kGapVaddr + kDelta);
  expect_relocated(plan, kLoadEnd, kLoadEnd + kDelta);
  expect_value_refused(plan, kLoadEnd + 1, TextGrowthRefusal::PastLoadEnd);
}

TEST(TextGrowthPlan, RelocatesWriteAddressesByByte) {
  const TextGrowthPlan plan = plan_for(make_storage_elf(), kGrowth);
  expect_place(plan, kTextVaddr - 0x100, kTextVaddr - 0x100);
  expect_place_refused(plan, kTextEnd, TextGrowthRefusal::Hole);
  expect_place(plan, kDynamicVaddr, kDynamicVaddr + kDelta);
  expect_place(plan, kGapVaddr, kGapVaddr + kDelta);
  expect_place(plan, kLoadEnd - 1, kLoadEnd - 1 + kDelta);
  expect_place_refused(plan, kLoadEnd, TextGrowthRefusal::PastLoadEnd);
}

TEST(TextGrowthPlan, StorageStartingAtTextEndMovesButItsAddressIsRefused) {
  const TextGrowthPlan plan = plan_for(make_storage_elf(kTextEnd), kGrowth);
  EXPECT_TRUE(plan.section_moves(kDynamicIndex));
  EXPECT_TRUE(plan.segment_moves(1));
  // A pointer to the old end may mean the end of .text, which appended code now occupies.
  expect_value_refused(plan, kTextEnd, TextGrowthRefusal::Hole);
  expect_relocated(plan, kTextEnd + 8, kTextEnd + 8 + kDelta);
  // A write there names the first byte of .dynamic, which moves.
  expect_place(plan, kTextEnd, kTextEnd + kDelta);
}

// Empty storage at the old .text end moves, but holds no byte, and a non-LOAD segment only
// describes storage, so neither starts the moved range.
TEST(TextGrowthPlan, EmptyStorageAtTextEndDoesNotStartTheMovedRange) {
  std::vector<SectionSpec> sections = storage_sections();
  sections.push_back({.name = ".empty",
                      .flags = SHF_ALLOC | SHF_WRITE,
                      .vaddr = kTextEnd,
                      .offset = kTextFileEnd});
  std::vector<SegmentSpec> segments = storage_segments();
  segments.insert(segments.begin() + 1,
                  {.flags = kRead | kWrite, .offset = kTextFileEnd, .vaddr = kTextEnd, .align = 1});
  segments.insert(segments.begin() + 2, {.type = kGnuRelro,
                                         .flags = kRead,
                                         .offset = kTextFileEnd,
                                         .vaddr = kTextEnd,
                                         .filesz = 4,
                                         .memsz = 4,
                                         .align = 1});
  const TextGrowthPlan plan =
      plan_for(make_layout_elf(sections, segments, storage_symbols()), kGrowth);
  EXPECT_TRUE(plan.section_moves(kBssIndex + 1));
  EXPECT_TRUE(plan.segment_moves(1));
  EXPECT_TRUE(plan.segment_moves(2));
  expect_value_refused(plan, kTextEnd + 4, TextGrowthRefusal::Hole);
  expect_relocated(plan, kDynamicVaddr, kDynamicVaddr + kDelta);
}

// Only a LOAD that starts above .text and stays put is left in place. Here `.text`'s own LOAD
// reaches past V into zero fill that holds `.tail`; it grows with the insertion, so `.tail` moves.
// A GNU_RELRO segment and an empty LOAD over the same addresses describe no storage of their own.
TEST(TextGrowthPlan, StorageInTheTailOfTheTextLoadMoves) {
  const std::vector<SectionSpec> sections = {kText,
                                             {.name = ".tail",
                                              .type = SHT_NOBITS,
                                              .flags = SHF_ALLOC | SHF_WRITE,
                                              .vaddr = kTextEnd,
                                              .offset = kTextFileEnd,
                                              .size = 0x10}};
  SegmentSpec text_load = kTextLoad;
  text_load.memsz += 0x10;
  const std::vector<SegmentSpec> segments = {
      {.offset = 0, .vaddr = kTextEnd + 8, .align = 1},
      text_load,
      {.type = kGnuRelro,
       .flags = kRead,
       .offset = 0,
       .vaddr = kTextEnd + 4,
       .memsz = 8,
       .align = 1},
  };
  const TextGrowthPlan plan = plan_for(make_layout_elf(sections, segments, {}), kGrowth);
  EXPECT_TRUE(plan.section_moves(2));
  expect_relocated(plan, kTextEnd + 8, kTextEnd + 8 + plan.vaddr_delta());
  expect_place(plan, kTextEnd + 8, kTextEnd + 8 + plan.vaddr_delta());
}

TEST(TextGrowthPlan, ZeroGrowthMovesNothing) {
  const TextGrowthPlan plan = plan_for(make_storage_elf(), 0);
  EXPECT_EQ(plan.file_delta(), 0u);
  EXPECT_FALSE(plan.section_moves(kDynamicIndex));
  EXPECT_FALSE(plan.segment_moves(1));
  EXPECT_FALSE(plan.moves_storage());
  expect_relocated(plan, kTextEnd, kTextEnd);
  expect_place(plan, kLoadEnd, kLoadEnd);
}

TEST(TextGrowthPlan, AddressesAboveTextRefuseWhenNothingMoves) {
  const std::vector<SectionSpec> sections = {kText};
  const std::vector<SegmentSpec> loads = {kTextLoad};
  const TextGrowthPlan plan = plan_for(make_layout_elf(sections, loads, {}), kGrowth);
  EXPECT_FALSE(plan.moves_storage());
  expect_relocated(plan, kTextVaddr, kTextVaddr);
  expect_value_refused(plan, kTextEnd, TextGrowthRefusal::Hole);
  expect_value_refused(plan, kTextEnd + 8, TextGrowthRefusal::PastLoadEnd);
}

TEST(TextGrowthPlan, LoadedTailAfterTextCountsAsMovedStorage) {
  const std::vector<SectionSpec> sections = {kText};
  SegmentSpec load = kTextLoad;
  load.memsz += 0x10;
  const std::vector<SegmentSpec> loads = {load};
  const TextGrowthPlan plan = plan_for(make_layout_elf(sections, loads, {}), kGrowth);
  // The tail moves in the file, but no section or LOAD starts above .text to name its new address.
  EXPECT_TRUE(plan.moves_storage());
  expect_value_refused(plan, kTextEnd + 8, TextGrowthRefusal::Hole);
  expect_place_refused(plan, kTextEnd + 8, TextGrowthRefusal::Hole);
}

TEST(TextGrowthPlan, WithoutLoadsNoAddressIsPastTheImage) {
  const std::vector<SectionSpec> sections = {
      kText,
      {.name = ".data",
       .flags = SHF_ALLOC | SHF_WRITE,
       .vaddr = kDataVaddr,
       .offset = kDataOffset,
       .size = 8,
       .align = 8},
  };
  const TextGrowthPlan plan = plan_for(make_layout_elf(sections, {}, {}), kGrowth);
  // Without a LOAD, only section alignment pads the growth.
  EXPECT_EQ(plan.vaddr_delta(), kGrowth);
  expect_relocated(plan, kDataVaddr + 0x1000, kDataVaddr + 0x1000 + kGrowth);
}

TEST(TextGrowthPlan, ReplaceTextMovesExactlyWhatThePlanSaid) {
  const std::vector<uint8_t> image = make_storage_elf();
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);
  const std::vector<Elf64_Shdr> before = patcher.section_headers();
  TextGrowthRefusal refusal = TextGrowthRefusal::InvalidLayout;
  const FailureOr<TextGrowthPlan> planned = patcher.plan_text_growth(kGrowth, refusal);
  ASSERT_TRUE(planned.succeeded());
  const TextGrowthPlan &plan = planned.value();

  const std::vector<uint8_t> text(kTextSize + kGrowth, 0);
  ASSERT_TRUE(patcher.replace_text(text, plan));
  const std::vector<Elf64_Shdr> after = patcher.section_headers();
  ASSERT_EQ(after.size(), before.size());
  for (size_t index = 0; index < before.size(); ++index) {
    SCOPED_TRACE(index);
    const uint64_t vaddr_delta = plan.section_moves(index) ? plan.vaddr_delta() : 0;
    EXPECT_EQ(after[index].sh_addr, before[index].sh_addr + vaddr_delta);
    if (index != 0 && index != kTextIndex) {
      EXPECT_EQ(after[index].sh_offset, before[index].sh_offset + plan.file_delta());
    }
  }

  const std::vector<uint8_t> patched = std::move(patcher).emit();
  const std::optional<std::vector<Elf64_Phdr>> segments_before = program_headers(image);
  const std::optional<std::vector<Elf64_Phdr>> segments_after = program_headers(patched);
  ASSERT_TRUE(segments_before);
  ASSERT_TRUE(segments_after);
  ASSERT_EQ(segments_after->size(), segments_before->size());
  for (size_t index = 0; index < segments_before->size(); ++index) {
    SCOPED_TRACE(index);
    const bool moves = plan.segment_moves(index);
    EXPECT_EQ((*segments_after)[index].p_vaddr,
              (*segments_before)[index].p_vaddr + (moves ? plan.vaddr_delta() : 0));
    EXPECT_EQ((*segments_after)[index].p_offset,
              (*segments_before)[index].p_offset + (moves ? plan.file_delta() : 0));
  }

  // Symbols move with their section, never by value: an SHN_ABS value above .text and a .text
  // label at its old end both stay.
  EXPECT_EQ(symbol_value(patched, 1), kAbsoluteValue);
  EXPECT_EQ(symbol_value(patched, 2), kTextEnd);
  EXPECT_EQ(symbol_value(patched, 3), kDataVaddr + kDelta);
}

TEST(TextGrowthPlan, ReplaceTextRefusesAPlanForAnotherGrowth) {
  const std::vector<uint8_t> image = make_storage_elf();
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);
  TextGrowthRefusal refusal = TextGrowthRefusal::InvalidLayout;
  const FailureOr<TextGrowthPlan> plan = patcher.plan_text_growth(kGrowth, refusal);
  ASSERT_TRUE(plan.succeeded());

  const std::vector<uint8_t> text(kTextSize + kGrowth + sizeof(uint32_t), 0);
  EXPECT_FALSE(patcher.replace_text(text, plan.value()));
  EXPECT_EQ(std::move(patcher).emit(), image);
}

// A plan carries the section and program headers it was made from, so another patcher accepts it
// only while both tables are byte-identical, including for another valid layout.
TEST(TextGrowthPlan, ReplaceTextRefusesAPlanForOtherHeaders) {
  const std::vector<uint8_t> image = make_storage_elf();
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  TextGrowthRefusal refusal = TextGrowthRefusal::InvalidLayout;
  const FailureOr<TextGrowthPlan> plan =
      rocjitsu::test_support::rewritable_patcher(object).plan_text_growth(kGrowth, refusal);
  ASSERT_TRUE(plan.succeeded());
  const std::vector<uint8_t> text(kTextSize + kGrowth, 0);
  const auto replace_in = [&](const std::vector<uint8_t> &bytes) {
    const AmdGpuCodeObject other(bytes.data(), bytes.size());
    EXPECT_TRUE(other.is_valid());
    CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(other);
    return patcher.replace_text(text, plan.value());
  };
  EXPECT_TRUE(replace_in(image));

  const Elf64_Ehdr header = test_support::read_elf_struct_for_test<Elf64_Ehdr>(image, 0);
  std::vector<uint8_t> other_segment = image;
  const uint64_t data_load_offset = header.e_phoff + 2 * sizeof(Elf64_Phdr);
  Elf64_Phdr data_load =
      test_support::read_elf_struct_for_test<Elf64_Phdr>(other_segment, data_load_offset);
  data_load.p_flags = kRead;
  test_support::write_elf_struct_for_test(other_segment, data_load_offset, data_load);
  EXPECT_FALSE(replace_in(other_segment));

  std::vector<uint8_t> other_section = image;
  const uint64_t data_offset = header.e_shoff + kDataIndex * sizeof(Elf64_Shdr);
  Elf64_Shdr data = test_support::read_elf_struct_for_test<Elf64_Shdr>(other_section, data_offset);
  data.sh_entsize = 1;
  test_support::write_elf_struct_for_test(other_section, data_offset, data);
  EXPECT_FALSE(replace_in(other_section));

  // .dynamic starts at the old .text end instead of a page later.
  EXPECT_FALSE(replace_in(make_storage_elf(kTextEnd)));
}

// `.text` is found by name. Swapping the names of `.text` and `.data` leaves both header tables
// byte-identical, but makes the non-executable `.data` the new `.text`, which
// ElfAssumption::OneExecutableText refuses. A patcher for that image is not rewritable, so it
// refuses even a plan another patcher made.
TEST(TextGrowthPlan, ReplaceTextRefusesAPlanForAnotherText) {
  const std::vector<uint8_t> image = make_storage_elf();
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  TextGrowthRefusal refusal = TextGrowthRefusal::InvalidLayout;
  const FailureOr<TextGrowthPlan> plan =
      rocjitsu::test_support::rewritable_patcher(object).plan_text_growth(kGrowth, refusal);
  ASSERT_TRUE(plan.succeeded());

  std::vector<uint8_t> swapped = image;
  const Elf64_Ehdr header = test_support::read_elf_struct_for_test<Elf64_Ehdr>(image, 0);
  const Elf64_Shdr names = test_support::read_elf_struct_for_test<Elf64_Shdr>(
      image, header.e_shoff + header.e_shstrndx * sizeof(Elf64_Shdr));
  const auto name_offset = [&](std::string_view name) {
    const std::string_view table(reinterpret_cast<const char *>(image.data() + names.sh_offset),
                                 names.sh_size);
    return names.sh_offset + table.find(std::string(name) + '\0');
  };
  const uint64_t text_name = name_offset(".text");
  const uint64_t data_name = name_offset(".data");
  std::swap_ranges(swapped.begin() + text_name, swapped.begin() + text_name + 5,
                   swapped.begin() + data_name);
  const AmdGpuCodeObject other(swapped.data(), swapped.size());
  ASSERT_TRUE(other.is_valid());
  ASSERT_EQ(other.text_sections().size(), 1u);
  ASSERT_EQ(other.text_sections().front()->vaddr(), kDataVaddr);
  EXPECT_EQ(broken_assumption(swapped), ElfAssumption::OneExecutableText);

  CodeObjectPatcher patcher(other);
  EXPECT_TRUE(patcher.plan_text_growth(kGrowth, refusal).failed());
  EXPECT_EQ(refusal, TextGrowthRefusal::NotRewritable);
  const std::vector<uint8_t> text(patcher.text_size() + kGrowth, 0);
  EXPECT_FALSE(patcher.replace_text(text, plan.value()));
  EXPECT_EQ(std::move(patcher).emit(), swapped);
}

TEST(TextGrowthPlan, ReplaceTextRefusesAPlanMadeBeforeAnotherEdit) {
  const std::vector<uint8_t> image = make_storage_elf();
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);
  TextGrowthRefusal refusal = TextGrowthRefusal::InvalidLayout;
  const FailureOr<TextGrowthPlan> stale = patcher.plan_text_growth(kGrowth, refusal);
  ASSERT_TRUE(stale.succeeded());
  const std::vector<uint8_t> note = {1, 2, 3, 4};
  ASSERT_TRUE(patcher.append_nonalloc_section(".note.test", note));

  const std::vector<uint8_t> text(kTextSize + kGrowth, 0);
  EXPECT_FALSE(patcher.replace_text(text, stale.value()));
  const FailureOr<TextGrowthPlan> fresh = patcher.plan_text_growth(kGrowth, refusal);
  ASSERT_TRUE(fresh.succeeded());
  EXPECT_TRUE(patcher.replace_text(text, fresh.value()));
}

// A plan made by a patcher built from a RewritableCodeObject fits every patcher over the same
// bytes, so a patcher built from the plain object must refuse it, even when nothing grows.
TEST(TextGrowthPlan, ReplaceTextRefusesWithoutAVerifiedObject) {
  const std::vector<uint8_t> image = make_storage_elf();
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  for (const uint64_t growth : {uint64_t{0}, kGrowth}) {
    SCOPED_TRACE(growth);
    TextGrowthRefusal refusal = TextGrowthRefusal::InvalidLayout;
    const FailureOr<TextGrowthPlan> plan =
        rocjitsu::test_support::rewritable_patcher(object).plan_text_growth(growth, refusal);
    ASSERT_TRUE(plan.succeeded());

    CodeObjectPatcher patcher(object);
    EXPECT_TRUE(patcher.plan_text_growth(growth, refusal).failed());
    EXPECT_EQ(refusal, TextGrowthRefusal::NotRewritable);
    const std::vector<uint8_t> text(kTextSize + growth, 0);
    EXPECT_FALSE(patcher.replace_text(text, plan.value()));
    EXPECT_FALSE(patcher.replace_text(text));
    EXPECT_EQ(std::move(patcher).emit(), image);
  }
}

// ROCr sizes its allocation from the last LOAD in header order. Here that is .dynamic's LOAD, so
// .data's LOAD already ends past the allocation; growth keeps it there and replace_text() refuses.
TEST(TextGrowthPlan, ReplaceTextRefusesLoadsPastRocrsAllocation) {
  std::vector<SegmentSpec> segments = storage_segments();
  std::swap(segments[1], segments[2]);
  const std::vector<uint8_t> image =
      make_layout_elf(storage_sections(), segments, storage_symbols());
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  ASSERT_EQ(broken_assumption(image), std::nullopt);
  CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);
  EXPECT_FALSE(patcher.replace_text(std::vector<uint8_t>(kTextSize + kGrowth, 0)));
}

// Valid execution never falls through the end of .text, so a replacement batch accepts a .text
// whose last instruction can. DBI ends the original code with an s_endpgm, and a wave that falls
// off it stops there instead of running the trampoline after it. The anchor's branch skips the
// guard.
TEST(TextGrowthPlan, ReplacementEndsAFallthroughOffTheEndOfTextAtTheGuard) {
  constexpr IsaFamily kArch = IsaFamily::Rdna4;
  const util::FailureOr<uint32_t> nop0 = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> nop1 = build_s_nop(1, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  const util::FailureOr<uint32_t> to_cave = build_s_branch(3, kArch);
  ASSERT_TRUE(nop0.succeeded() && nop1.succeeded() && end.succeeded() && to_cave.succeeded());
  // Nothing is loaded at the old end of .text: the next LOAD starts a page later.
  const std::vector<uint8_t> image =
      test::make_gfx1200_kernel_elf({nop0.value(), end.value(), nop0.value()}, 0);
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  constexpr uint64_t kOldEnd = 12;
  Instrumentor instrumentor(source, kArch);
  instrumentor.add_point({.anchor_offset = 0,
                          .kind = InstrumentationKind::ReplaceWithInst,
                          .probe_symbol = {},
                          .probe_args = {},
                          .replacement = InstructionReplacement{
                              .expected_bytes = instruction_bytes({nop0.value()}),
                              .replacement_bytes = instruction_bytes({nop1.value()})}});
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  ASSERT_EQ(result.sites.size(), 1u);
  EXPECT_EQ(result.sites.front().instrumentation_offset, kOldEnd + test::kTextEndGuardBytes);
  const AmdGpuCodeObject candidate(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(candidate.is_valid());
  const std::vector<uint32_t> text = test::section_words(candidate, ".text");
  ASSERT_GT(text.size(), kOldEnd / sizeof(uint32_t) + 1);
  // 0 + 4 + 3 * 4: the branch lands one word past the guard.
  EXPECT_EQ(text[0], to_cave.value());
  EXPECT_EQ(text[kOldEnd / sizeof(uint32_t)], end.value());
  EXPECT_EQ(text[kOldEnd / sizeof(uint32_t) + 1], nop1.value());
}

// Compilers end .text with code-end padding that falls through: s_nop on gfx9 and s_code_end on
// GFX10 and later. A replacement batch on such a kernel succeeds and the padding ends at the guard.
TEST(TextGrowthPlan, ReplacementAcceptsCompilerCodeEndPadding) {
  struct PaddingCase {
    IsaFamily arch;
    uint32_t pad_word;
  };
  constexpr uint32_t kSNop0 = 0xbf800000u;
  constexpr uint32_t kSCodeEnd = 0xbf9f0000u;
  for (const PaddingCase &test_case :
       {PaddingCase{.arch = IsaFamily::Cdna4, .pad_word = kSNop0},
        PaddingCase{.arch = IsaFamily::Rdna4, .pad_word = kSCodeEnd}}) {
    SCOPED_TRACE(static_cast<int>(test_case.arch));
    const util::FailureOr<uint32_t> nop0 = build_s_nop(0, test_case.arch);
    const util::FailureOr<uint32_t> nop1 = build_s_nop(1, test_case.arch);
    const util::FailureOr<uint32_t> end = build_s_endpgm(test_case.arch);
    ASSERT_TRUE(nop0.succeeded() && nop1.succeeded() && end.succeeded());
    // The kernel, then the padding the AMDGPU AsmPrinter emits after the last function.
    std::vector<uint8_t> code = instruction_bytes({nop0.value(), end.value()});
    ASSERT_TRUE(append_code_end_padding(code, test_case.arch).succeeded());
    std::vector<uint32_t> words(code.size() / sizeof(uint32_t));
    std::memcpy(words.data(), code.data(), code.size());
    ASSERT_GT(words.size(), 2u);
    ASSERT_EQ(words.back(), test_case.pad_word);
    const std::vector<uint8_t> image = test_case.arch == IsaFamily::Cdna4
                                           ? test::make_gfx950_kernel_elf(words, 0)
                                           : test::make_gfx1200_kernel_elf(words, 0);
    const AmdGpuCodeObject source(image.data(), image.size());
    ASSERT_TRUE(source.is_valid());
    Instrumentor instrumentor(source, test_case.arch);
    instrumentor.add_point({.anchor_offset = 0,
                            .kind = InstrumentationKind::ReplaceWithInst,
                            .probe_symbol = {},
                            .probe_args = {},
                            .replacement = InstructionReplacement{
                                .expected_bytes = instruction_bytes({nop0.value()}),
                                .replacement_bytes = instruction_bytes({nop1.value()})}});
    const InstrumentedCodeObject result = instrumentor.patch();
    ASSERT_TRUE(result.errors.empty()) << result.errors.front();
    ASSERT_EQ(result.sites.size(), 1u);
    EXPECT_EQ(result.sites.front().instrumentation_offset, code.size() + test::kTextEndGuardBytes);
    const AmdGpuCodeObject candidate(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(candidate.is_valid());
    const std::vector<uint32_t> text = test::section_words(candidate, ".text");
    ASSERT_GT(text.size(), words.size());
    EXPECT_EQ(text[words.size() - 1], test_case.pad_word);
    EXPECT_EQ(text[words.size()], end.value());
  }
}

// A direct branch to the old end of .text names that address explicitly; growth places the guard
// there, not what the branch reached, so the batch is still refused.
TEST(TextGrowthPlan, ReplacementRefusesADirectBranchToTheOldTextEnd) {
  constexpr IsaFamily kArch = IsaFamily::Rdna4;
  const util::FailureOr<uint32_t> nop0 = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> nop1 = build_s_nop(1, kArch);
  const util::FailureOr<uint32_t> to_end = build_s_branch(1, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(nop0.succeeded() && nop1.succeeded() && to_end.succeeded() && end.succeeded());
  // The branch at 4 reaches 4 + 4 + 1 * 4 = 12, the old end of .text.
  const std::vector<uint8_t> image =
      test::make_gfx1200_kernel_elf({nop0.value(), to_end.value(), end.value()}, 0);
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  Instrumentor instrumentor(source, kArch);
  instrumentor.add_point({.anchor_offset = 0,
                          .kind = InstrumentationKind::ReplaceWithInst,
                          .probe_symbol = {},
                          .probe_args = {},
                          .replacement = InstructionReplacement{
                              .expected_bytes = instruction_bytes({nop0.value()}),
                              .replacement_bytes = instruction_bytes({nop1.value()})}});
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.edit_error.has_value())
      << (result.errors.empty() ? std::string("patched") : result.errors.front());
  EXPECT_EQ(result.edit_error->code, TextEditErrorCode::UnsupportedReferences);
  EXPECT_NE(result.edit_error->message.find("retained direct branch"), std::string::npos)
      << result.edit_error->message;
  EXPECT_EQ(result.edit_error->offset, 4u);
  EXPECT_TRUE(result.elf_bytes.empty());
}

// A second kernel's entry is the first byte of an executable section that starts at the old
// `.text` end. ElfAssumption::OneExecutableText refuses the second executable section before the
// replacement batch asks the plan about that address.
TEST(TextGrowthPlan, ReplacementRefusesAForeignKernelEntryAtTheTextEnd) {
  constexpr IsaFamily kArch = IsaFamily::Rdna4;
  const util::FailureOr<uint32_t> nop0 = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> nop1 = build_s_nop(1, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(nop0.succeeded() && nop1.succeeded() && end.succeeded());
  constexpr uint64_t kSmallTextSize = 8;
  constexpr uint64_t kForeignVaddr = kTextVaddr + kSmallTextSize;
  constexpr uint64_t kRodataVaddr = kDynamicVaddr;
  constexpr uint64_t kRodataOffset = kRodataVaddr - 0x2000;
  constexpr uint16_t kRodataIndex = 3;
  using Descriptor = amdhsa::kernel_descriptor_t;
  std::vector<uint8_t> descriptors(2 * sizeof(Descriptor), 0);
  for (size_t index = 0; index < 2; ++index) {
    Descriptor descriptor{};
    descriptor.kernel_code_entry_byte_offset =
        static_cast<int64_t>(index == 0 ? kTextVaddr : kForeignVaddr) -
        static_cast<int64_t>(kRodataVaddr + index * sizeof(Descriptor));
    test_support::write_elf_struct_for_test(descriptors, index * sizeof(Descriptor), descriptor);
  }
  const std::vector<uint8_t> text = instruction_bytes({nop0.value(), end.value()});
  const std::vector<uint8_t> foreign = instruction_bytes({end.value()});
  const std::vector<SectionSpec> sections = {
      {.name = ".text",
       .flags = SHF_ALLOC | SHF_EXECINSTR,
       .vaddr = kTextVaddr,
       .offset = kTextOffset,
       .size = kSmallTextSize,
       .align = 4,
       .contents = text},
      {.name = ".late",
       .flags = SHF_ALLOC | SHF_EXECINSTR,
       .vaddr = kForeignVaddr,
       .offset = kTextOffset + kSmallTextSize,
       .size = sizeof(uint32_t),
       .align = 4,
       .contents = foreign},
      {.name = ".rodata",
       .flags = SHF_ALLOC,
       .vaddr = kRodataVaddr,
       .offset = kRodataOffset,
       .size = descriptors.size(),
       .align = 64,
       .contents = descriptors},
  };
  const std::vector<SegmentSpec> segments = {
      {.flags = kRead | PF_X,
       .offset = kTextOffset,
       .vaddr = kTextVaddr,
       .filesz = kSmallTextSize + sizeof(uint32_t),
       .memsz = kSmallTextSize + sizeof(uint32_t)},
      {.flags = kRead,
       .offset = kRodataOffset,
       .vaddr = kRodataVaddr,
       .filesz = descriptors.size(),
       .memsz = descriptors.size()},
  };
  const std::vector<SymbolSpec> symbols = {
      {.section = kRodataIndex,
       .value = kRodataVaddr,
       .name = "first.kd",
       .type = kElfSymbolTypeObject,
       .size = sizeof(Descriptor)},
      {.section = kRodataIndex,
       .value = kRodataVaddr + sizeof(Descriptor),
       .name = "second.kd",
       .type = kElfSymbolTypeObject,
       .size = sizeof(Descriptor)},
  };
  const std::vector<uint8_t> image = make_layout_elf(sections, segments, symbols);
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  ASSERT_EQ(source.allocated_executable_sections().size(), 2u);
  EXPECT_EQ(broken_assumption(image), ElfAssumption::OneExecutableText);

  Instrumentor instrumentor(source, kArch);
  instrumentor.add_point({.anchor_offset = 0,
                          .kind = InstrumentationKind::ReplaceWithInst,
                          .probe_symbol = {},
                          .probe_args = {},
                          .replacement = InstructionReplacement{
                              .expected_bytes = instruction_bytes({nop0.value()}),
                              .replacement_bytes = instruction_bytes({nop1.value()})}});
  const InstrumentedCodeObject result = instrumentor.patch();
  rocjitsu::test_support::expect_elf_assumption_refusal(result.edit_error,
                                                        ElfAssumption::OneExecutableText);
  EXPECT_TRUE(result.elf_bytes.empty());
}

// The default layout plus a relocation section below `.text` holding @p records (a target-less
// `.rela.dyn` unless the layout says otherwise), and optionally a LOAD above `.text` that growth
// leaves in place.
constexpr uint64_t kRelocationsVaddr = 0x180;
constexpr size_t kRelocationsIndex = 5;
constexpr uint64_t kLeftInPlaceVaddr = 0x2800;

struct RelocationLayout {
  uint64_t dynamic_vaddr = kDynamicVaddr;
  bool load_left_in_place = false;
  uint64_t left_in_place_vaddr = kLeftInPlaceVaddr;
  // Size of the LOAD holding .dynamic; above 0x20 it also loads bytes no section covers.
  uint64_t dynamic_load_size = 0x20;
  // SHT_REL sections hold Elf64_Rel records. A nonzero target makes the section explicit-target.
  uint32_t relocations_type = SHT_RELA;
  uint32_t relocations_target = 0;
  // Start of the .text LOAD; below kTextVaddr it also loads bytes no section covers.
  uint64_t text_load_vaddr = kTextVaddr;
};

std::vector<uint8_t> make_relocation_elf(std::span<const uint8_t> bytes,
                                         const RelocationLayout &layout) {
  std::vector<SectionSpec> sections = storage_sections(layout.dynamic_vaddr);
  // make_layout_elf() puts the symbol table right after the payload sections.
  const uint32_t symtab_index = static_cast<uint32_t>(sections.size() + 2);
  sections.push_back(
      {.name = layout.relocations_type == SHT_RELA ? ".rela.dyn" : ".rel.dyn",
       .type = layout.relocations_type,
       .flags = SHF_ALLOC,
       .vaddr = kRelocationsVaddr,
       .offset = kRelocationsVaddr,
       .size = bytes.size(),
       .align = 8,
       .link = symtab_index,
       .info = layout.relocations_target,
       .entsize = layout.relocations_type == SHT_RELA ? sizeof(Elf64_Rela) : sizeof(Elf64_Rel),
       .contents = bytes});
  std::vector<SegmentSpec> segments = storage_segments(layout.dynamic_vaddr);
  const uint64_t below_text = kTextVaddr - layout.text_load_vaddr;
  segments[0].vaddr -= below_text;
  segments[0].offset -= below_text;
  segments[0].filesz += below_text;
  segments[0].memsz += below_text;
  segments[1].filesz = layout.dynamic_load_size;
  segments[1].memsz = layout.dynamic_load_size;
  if (layout.load_left_in_place) {
    segments.insert(segments.begin() + 1, {.flags = kRead,
                                           .offset = 0,
                                           .vaddr = layout.left_in_place_vaddr,
                                           .filesz = 0x40,
                                           .memsz = 0x40,
                                           .align = 1});
  }
  return make_layout_elf(sections, segments, storage_symbols());
}

std::vector<uint8_t> make_relocation_elf(std::span<const Elf64_Rela> records,
                                         const RelocationLayout &layout = {}) {
  return make_relocation_elf(
      std::span(reinterpret_cast<const uint8_t *>(records.data()), records.size_bytes()), layout);
}

Elf64_Rela relative64(uint64_t place, uint64_t addend) {
  return {
      .r_offset = place, .r_info = R_AMDGPU_RELATIVE64, .r_addend = static_cast<int64_t>(addend)};
}

// Replaces .text with kGrowth more bytes, passing @p code_map as the code offset map. Returns the
// relocation record afterwards, or nullopt when replace_text refuses, in which case the image must
// be unchanged.
std::optional<Elf64_Rela>
relocation_after_growth(const std::vector<uint8_t> &image,
                        std::span<const TextOffsetRelocation> code_map = {}) {
  const AmdGpuCodeObject object(image.data(), image.size());
  EXPECT_TRUE(object.is_valid());
  CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);
  const std::vector<uint8_t> text(kTextSize + kGrowth, 0);
  if (!patcher.replace_text(text, code_map)) {
    EXPECT_EQ(std::move(patcher).emit(), image);
    return std::nullopt;
  }
  const Elf64_Shdr relocations = patcher.section_headers()[kRelocationsIndex];
  return test_support::read_elf_struct_for_test<Elf64_Rela>(std::move(patcher).emit(),
                                                            relocations.sh_offset);
}

// A RELATIVE64 addend is a stored pointer and moves by the address rule: refused past the last
// LOAD; moved by the delta in a gap and at the last LOAD's end. ElfAssumption::NoPointerAtTextEnd
// refuses an addend at the old .text end or in the hole before growth is planned.
TEST(TextGrowthPlan, ReplaceTextMovesRelativeAddendsByTheRule) {
  struct Case {
    uint64_t addend;
    std::optional<uint64_t> moved;
    std::optional<ElfAssumption> refused = std::nullopt;
  };
  const std::array<Case, 5> cases = {{
      {.addend = kTextEnd, .moved = std::nullopt, .refused = ElfAssumption::NoPointerAtTextEnd},
      {.addend = kTextEnd + 0x800,
       .moved = std::nullopt,
       .refused = ElfAssumption::NoPointerAtTextEnd},
      {.addend = kLoadEnd + 1, .moved = std::nullopt},
      {.addend = kGapVaddr, .moved = kGapVaddr + kDelta},
      {.addend = kLoadEnd, .moved = kLoadEnd + kDelta},
  }};
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.addend);
    const Elf64_Rela record = relative64(kDataVaddr, test_case.addend);
    const std::vector<uint8_t> image = make_relocation_elf(std::span(&record, 1));
    if (test_case.refused) {
      EXPECT_EQ(broken_assumption(image), test_case.refused);
      continue;
    }
    const std::optional<Elf64_Rela> after = relocation_after_growth(image);
    ASSERT_EQ(after.has_value(), test_case.moved.has_value());
    if (after) {
      EXPECT_EQ(static_cast<uint64_t>(after->r_addend), *test_case.moved);
      EXPECT_EQ(after->r_offset, kDataVaddr + kDelta);
    }
  }
}

// A write address names a byte: it moves with the data section that holds it.
// ElfAssumption::LoaderWritesInData refuses a write no section covers, in a gap between moved
// storage, in the hole or at the end of the last LOAD, and ElfAssumption::MovedLoadsFollowText a
// LOAD left in place, before growth is planned.
TEST(TextGrowthPlan, ReplaceTextMovesWriteAddressesByTheRule) {
  struct Case {
    uint64_t place;
    bool load_left_in_place;
    std::optional<uint64_t> moved;
    std::optional<ElfAssumption> refused = std::nullopt;
  };
  constexpr uint64_t kDynamicTail = kDynamicVaddr + 0x18;
  const std::array<Case, 5> cases = {{
      {.place = kDynamicTail, .load_left_in_place = false, .moved = kDynamicTail + kDelta},
      {.place = kGapVaddr,
       .load_left_in_place = false,
       .moved = std::nullopt,
       .refused = ElfAssumption::LoaderWritesInData},
      {.place = kTextEnd + 0x800,
       .load_left_in_place = false,
       .moved = std::nullopt,
       .refused = ElfAssumption::LoaderWritesInData},
      {.place = kLoadEnd,
       .load_left_in_place = false,
       .moved = std::nullopt,
       .refused = ElfAssumption::LoaderWritesInData},
      {.place = kLeftInPlaceVaddr + 0x10,
       .load_left_in_place = true,
       .moved = std::nullopt,
       .refused = ElfAssumption::MovedLoadsFollowText},
  }};
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.place);
    const Elf64_Rela record = relative64(test_case.place, kTextVaddr - 0x100);
    const std::vector<uint8_t> image = make_relocation_elf(
        std::span(&record, 1), {.load_left_in_place = test_case.load_left_in_place});
    if (test_case.refused) {
      EXPECT_EQ(broken_assumption(image), test_case.refused);
      continue;
    }
    const std::optional<Elf64_Rela> after = relocation_after_growth(image);
    ASSERT_EQ(after.has_value(), test_case.moved.has_value());
    if (after) {
      EXPECT_EQ(after->r_offset, *test_case.moved);
      EXPECT_EQ(static_cast<uint64_t>(after->r_addend), kTextVaddr - 0x100);
    }
  }
}

// A translated getpc literal names its data target by address: a target in a gap moves; a target
// at the old .text end, even where storage starts there, and a target inside .text are refused.
TEST(TextGrowthPlan, ReplaceTextRebasesDataTargetsByTheRule) {
  struct Case {
    uint64_t dynamic_vaddr;
    uint64_t target;
    std::optional<uint64_t> moved;
  };
  const std::array<Case, 3> cases = {{
      {.dynamic_vaddr = kDynamicVaddr, .target = kGapVaddr, .moved = kGapVaddr + kDelta},
      {.dynamic_vaddr = kTextEnd, .target = kTextEnd, .moved = std::nullopt},
      {.dynamic_vaddr = kDynamicVaddr, .target = kTextVaddr + 0x10, .moved = std::nullopt},
  }};
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.target);
    const std::vector<uint8_t> image = make_storage_elf(test_case.dynamic_vaddr);
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);
    const std::vector<uint8_t> text(kTextSize + kGrowth, 0);
    const PcRelativeDataRelocation relocation = {.target_getpc_offset = 0,
                                                 .target_literal_offset = 8,
                                                 .source_target_vaddr = test_case.target};
    const bool replaced = patcher.replace_text(text, {}, std::span(&relocation, 1));
    ASSERT_EQ(replaced, test_case.moved.has_value());
    if (!replaced) {
      continue;
    }
    const std::vector<uint8_t> patched = std::move(patcher).emit();
    const uint64_t literal =
        test_support::read_elf_struct_for_test<uint64_t>(patched, kTextOffset + 8);
    EXPECT_EQ(literal, *test_case.moved - (kTextVaddr + sizeof(uint32_t)));
  }
}

// The loader applies every target-less record whose write address is in a LOAD, sectioned or
// not, but growth finds loader writes through sections. ElfAssumption::LoaderWritesInData refuses
// a write no section covers before its addend is read, even one naming the old .text end.
TEST(TextGrowthPlan, RefusesUnsectionedWritesBeforeTheirAddends) {
  constexpr uint64_t kUnsectioned = kDynamicVaddr + 0x28;
  const RelocationLayout layout = {.dynamic_load_size = 0x40};
  for (const uint64_t addend : {kDataVaddr, kTextEnd}) {
    SCOPED_TRACE(addend);
    const Elf64_Rela record = relative64(kUnsectioned, addend);
    EXPECT_EQ(broken_assumption(make_relocation_elf(std::span(&record, 1), layout)),
              ElfAssumption::LoaderWritesInData);
  }
}

// Records are rewritten only after every one passes: a second record whose addend lies past the
// last LOAD leaves the first, which would move, as it was. Writes no section covers, in a gap or
// in the hole, are refused by ElfAssumption::LoaderWritesInData before growth is planned.
TEST(TextGrowthPlan, ReplaceTextWritesNoAddressUntilEveryRecordPasses) {
  const std::array<Elf64_Rela, 2> records = {relative64(kDynamicVaddr, kTextVaddr - 0x100),
                                             relative64(kDataVaddr, kLoadEnd + 1)};
  const std::vector<uint8_t> image = make_relocation_elf(records);
  ASSERT_EQ(broken_assumption(image), std::nullopt);
  EXPECT_FALSE(relocation_after_growth(image));

  const std::array<Elf64_Rela, 2> unsectioned = {relative64(kGapVaddr, kTextVaddr - 0x100),
                                                 relative64(kTextEnd + 0x800, kTextVaddr - 0x100)};
  EXPECT_EQ(broken_assumption(make_relocation_elf(unsectioned)), ElfAssumption::LoaderWritesInData);
}

// The loader never applies an R_AMDGPU_NONE record outside a target-less RELA section, so its
// offset cannot refuse growth: the offset moves where the plan moves that byte and otherwise stays.
TEST(TextGrowthPlan, ReplaceTextKeepsOffsetsOfIgnoredRecordsItCannotMove) {
  constexpr uint64_t kHole = kTextEnd + 0x800;
  constexpr uint64_t kPastEveryLoad = std::numeric_limits<uint64_t>::max();
  struct Case {
    uint32_t type;
    uint32_t target;
    uint64_t place;
    uint64_t expected;
  };
  const std::array<Case, 5> cases = {{
      {.type = SHT_RELA,
       .target = kDataIndex,
       .place = kDataVaddr,
       .expected = kDataVaddr + kDelta},
      {.type = SHT_RELA, .target = kDataIndex, .place = kHole, .expected = kHole},
      {.type = SHT_RELA, .target = kDataIndex, .place = kLoadEnd, .expected = kLoadEnd},
      {.type = SHT_RELA, .target = kDataIndex, .place = kPastEveryLoad, .expected = kPastEveryLoad},
      {.type = SHT_REL, .target = 0, .place = kHole, .expected = kHole},
  }};
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.type == SHT_REL ? "target-less REL" : "explicit-target RELA");
    SCOPED_TRACE(test_case.place);
    const Elf64_Rela rela = {.r_offset = test_case.place, .r_info = R_AMDGPU_NONE, .r_addend = 0};
    const Elf64_Rel rel = {.r_offset = test_case.place, .r_info = R_AMDGPU_NONE};
    const std::span<const uint8_t> bytes =
        test_case.type == SHT_RELA
            ? std::span(reinterpret_cast<const uint8_t *>(&rela), sizeof(rela))
            : std::span(reinterpret_cast<const uint8_t *>(&rel), sizeof(rel));
    const std::vector<uint8_t> image = make_relocation_elf(
        bytes, {.relocations_type = test_case.type, .relocations_target = test_case.target});
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);
    const std::vector<uint8_t> text(kTextSize + kGrowth, 0);
    ASSERT_TRUE(patcher.replace_text(text));
    const Elf64_Shdr relocations = patcher.section_headers()[kRelocationsIndex];
    EXPECT_EQ(test_support::read_elf_struct_for_test<uint64_t>(std::move(patcher).emit(),
                                                               relocations.sh_offset),
              test_case.expected);
  }
}

// With a code map, replace_text moves code references (RELATIVE64 addends in .text, and symbols
// defined in .text) but finds them through sections. ElfAssumption::LoaderWritesInData refuses a
// record whose write address no section covers, whatever it names and with or without a map,
// before growth is planned; a code pointer in a section moves by the map.
TEST(TextGrowthPlan, ReplaceTextRefusesAMovedCodePointerNoSectionCovers) {
  constexpr uint64_t kCovered = kDynamicVaddr + 0x8;
  constexpr uint64_t kUncovered = kDynamicVaddr + 0x28;
  constexpr uint64_t kCode = kTextVaddr + 0x10;
  // Symbol-table indices of storage_symbols(): one defined in .text, one in .data.
  constexpr uint64_t kTextSymbol = 2;
  constexpr uint64_t kDataSymbol = 3;
  const TextOffsetRelocation code_map = {.source_offset = 0x10, .target_offset = 0x10 + kGrowth};
  struct Case {
    std::string_view name;
    uint64_t place;
    uint64_t addend;
    uint64_t type = R_AMDGPU_RELATIVE64;
    uint64_t symbol = 0;
    bool with_code_map;
    std::optional<Elf64_Rela> expected = std::nullopt;
    std::optional<ElfAssumption> refused = std::nullopt;
  };
  const std::array<Case, 8> cases = {{
      {.name = "uncovered code pointer",
       .place = kUncovered,
       .addend = kCode,
       .with_code_map = true,
       .refused = ElfAssumption::LoaderWritesInData},
      {.name = "covered code pointer",
       .place = kCovered,
       .addend = kCode,
       .with_code_map = true,
       .expected = relative64(kCovered + kDelta, kCode + kGrowth)},
      {.name = "uncovered code pointer without a code map",
       .place = kUncovered,
       .addend = kCode,
       .with_code_map = false,
       .refused = ElfAssumption::LoaderWritesInData},
      {.name = "uncovered data pointer",
       .place = kUncovered,
       .addend = kDataVaddr,
       .with_code_map = true,
       .refused = ElfAssumption::LoaderWritesInData},
      {.name = "uncovered pointer below .text",
       .place = kUncovered,
       .addend = kTextVaddr - 0x100,
       .with_code_map = true,
       .refused = ElfAssumption::LoaderWritesInData},
      {.name = "uncovered ABS64 record",
       .place = kUncovered,
       .addend = kCode,
       .type = R_AMDGPU_ABS64,
       .with_code_map = true,
       .refused = ElfAssumption::LoaderWritesInData},
      {.name = "uncovered ABS64 naming a .text symbol",
       .place = kUncovered,
       .addend = 4,
       .type = R_AMDGPU_ABS64,
       .symbol = kTextSymbol,
       .with_code_map = true,
       .refused = ElfAssumption::LoaderWritesInData},
      {.name = "uncovered ABS64 naming a data symbol",
       .place = kUncovered,
       .addend = 0,
       .type = R_AMDGPU_ABS64,
       .symbol = kDataSymbol,
       .with_code_map = true,
       .refused = ElfAssumption::LoaderWritesInData},
  }};
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.name);
    const Elf64_Rela record = {.r_offset = test_case.place,
                               .r_info = test_case.symbol << 32 | test_case.type,
                               .r_addend = static_cast<int64_t>(test_case.addend)};
    const std::vector<uint8_t> image =
        make_relocation_elf(std::span(&record, 1), {.dynamic_load_size = 0x40});
    if (test_case.refused) {
      EXPECT_EQ(broken_assumption(image), test_case.refused);
      continue;
    }
    const std::optional<Elf64_Rela> after = relocation_after_growth(
        image, test_case.with_code_map ? std::span(&code_map, 1)
                                       : std::span<const TextOffsetRelocation>());
    ASSERT_EQ(after.has_value(), test_case.expected.has_value());
    if (after) {
      EXPECT_EQ(after->r_offset, test_case.expected->r_offset);
      EXPECT_EQ(after->r_addend, test_case.expected->r_addend);
    }
  }
}

// Growth leaves a write address below the old .text end in place, but replace_text finds code
// pointers through sections and would leave this one at its old code address, 0x1210, although
// the map moves that code to 0x1250. ElfAssumption::LoaderWritesInData refuses the slot no section
// covers before growth is planned.
TEST(TextGrowthPlan, RefusesAnUncoveredCodePointerGrowthDoesNotMove) {
  constexpr uint64_t kBelowText = kTextVaddr - 0x20;
  const Elf64_Rela record = relative64(kBelowText, kTextVaddr + 0x10);
  EXPECT_EQ(broken_assumption(
                make_relocation_elf(std::span(&record, 1), {.text_load_vaddr = kTextVaddr - 0x40})),
            ElfAssumption::LoaderWritesInData);
}

// A relocation section that targets nonallocated metadata holds section-relative offsets, not
// addresses, so growth leaves them alone even when one equals a moved address.
TEST(TextGrowthPlan, ReplaceTextLeavesMetadataRelocationOffsetsAlone) {
  constexpr size_t kMetadataIndex = 5;
  constexpr size_t kMetadataRelocationsIndex = 6;
  const Elf64_Rela record = relative64(kDataVaddr, 0);
  const std::span<const uint8_t> bytes(reinterpret_cast<const uint8_t *>(&record), sizeof(record));
  std::vector<SectionSpec> sections = storage_sections();
  sections.push_back({.name = ".debug_info", .offset = 0x490, .size = 0x10});
  sections.push_back({.name = ".rela.debug_info",
                      .type = SHT_RELA,
                      .offset = 0x4a0,
                      .size = bytes.size(),
                      .align = 8,
                      .info = kMetadataIndex,
                      .entsize = sizeof(Elf64_Rela),
                      .contents = bytes});
  const std::vector<uint8_t> image =
      make_layout_elf(sections, storage_segments(), storage_symbols());
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(object);
  const std::vector<uint8_t> text(kTextSize + kGrowth, 0);
  ASSERT_TRUE(patcher.replace_text(text));
  const Elf64_Shdr relocations = patcher.section_headers()[kMetadataRelocationsIndex];
  const Elf64_Rela after = test_support::read_elf_struct_for_test<Elf64_Rela>(
      std::move(patcher).emit(), relocations.sh_offset);
  EXPECT_EQ(after.r_offset, kDataVaddr);
}

Elf64_Rela loader_record(uint64_t place, uint32_t type, uint32_t symbol, int64_t addend) {
  return {.r_offset = place,
          .r_info = (static_cast<uint64_t>(symbol) << 32) | type,
          .r_addend = addend};
}

// Symbol table indices of storage_symbols(): an absolute value, the old .text end, .data.
constexpr uint32_t kAbsoluteSymbol = 1;
constexpr uint32_t kTextEndSymbol = 2;
constexpr uint32_t kDataSymbol = 3;

TEST(ElfAssumptions, HoldForTheDefaultLayout) {
  EXPECT_EQ(broken_assumption(make_storage_elf()), std::nullopt);
  const std::array records = {relative64(kDataVaddr, kTextVaddr + 0x10)};
  EXPECT_EQ(broken_assumption(make_relocation_elf(records)), std::nullopt);
}

// The AMDHSA ABI requires a linked shared object (ET_DYN) for loading (LLVM AMDGPUUsage,
// `e_type`); a relocatable object still awaits the linker's writes.
TEST(ElfAssumptions, RequireALinkedSharedObject) {
  for (const uint16_t type : {ET_REL, ET_EXEC}) {
    SCOPED_TRACE(type);
    std::vector<uint8_t> image = make_storage_elf();
    Elf64_Ehdr header = test_support::read_elf_struct_for_test<Elf64_Ehdr>(image, 0);
    header.e_type = type;
    test_support::write_elf_struct_for_test(image, 0, header);
    EXPECT_EQ(broken_assumption(image), ElfAssumption::LinkedSharedObject);
  }
}

// The checks assume a code object the loader accepted; verify() refuses any other.
TEST(ElfAssumptions, RefuseAnInvalidObject) {
  std::vector<uint8_t> image = make_storage_elf();
  image.resize(sizeof(Elf64_Ehdr));
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_FALSE(object.is_valid());
  ElfAssumption failed = ElfAssumption::OneExecutableText;
  EXPECT_TRUE(RewritableCodeObject::verify(object, failed).failed());
  EXPECT_EQ(failed, ElfAssumption::WellFormedTables);
}

// .text must be the one executable section; with no bytes in it the object has no code.
TEST(ElfAssumptions, RequireOneExecutableSectionNamedText) {
  struct Case {
    std::string_view name;
    std::vector<SectionSpec> sections;
    std::optional<ElfAssumption> expected;
  };
  std::vector<SectionSpec> below = storage_sections();
  below.push_back({.name = ".text.early",
                   .flags = SHF_ALLOC | SHF_EXECINSTR,
                   .vaddr = 0x1100,
                   .offset = 0x100,
                   .size = 0x40,
                   .align = 4});
  std::vector<SectionSpec> above = storage_sections();
  above.push_back({.name = ".text.cold",
                   .flags = SHF_ALLOC | SHF_EXECINSTR,
                   .vaddr = 0x3500,
                   .offset = 0x500,
                   .size = 0x10,
                   .align = 4});
  std::vector<SectionSpec> empty = storage_sections();
  empty[0].size = 0;
  std::vector<SectionSpec> renamed = storage_sections();
  renamed[0].name = ".code";
  const std::array cases = {
      Case{"executable section below .text", below, ElfAssumption::OneExecutableText},
      Case{"executable section above .text", above, ElfAssumption::OneExecutableText},
      Case{"empty .text", empty, ElfAssumption::ContainsCode},
      Case{"no .text", renamed, ElfAssumption::OneExecutableText},
  };
  for (const Case &test : cases) {
    SCOPED_TRACE(test.name);
    EXPECT_EQ(
        broken_assumption(make_layout_elf(test.sections, storage_segments(), storage_symbols())),
        test.expected);
  }
}

// .text replaced by data at the same place, as when the linker drops an empty .text, kept but
// empty, or kept with its bytes but not executable.
constexpr SectionSpec kTextAsData = {.name = ".rodata",
                                     .flags = SHF_ALLOC,
                                     .vaddr = kTextVaddr,
                                     .offset = kTextOffset,
                                     .size = kTextSize,
                                     .align = 4};
constexpr SectionSpec kEmptyText = {.name = ".text",
                                    .flags = SHF_ALLOC | SHF_EXECINSTR,
                                    .vaddr = kTextVaddr,
                                    .offset = kTextOffset,
                                    .size = 0,
                                    .align = 4};
constexpr SectionSpec kTextNotExecutable = {.name = ".text",
                                            .flags = SHF_ALLOC,
                                            .vaddr = kTextVaddr,
                                            .offset = kTextOffset,
                                            .size = kTextSize,
                                            .align = 4};

struct CodeFreeLayout {
  SectionSpec text = kTextAsData;
  uint32_t text_load_flags = kRead;
  std::optional<SymbolSpec> symbol = std::nullopt;
};

// The default layout with no code, as in a module that holds only device globals: no bytes in an
// executable section, no executable LOAD, and one loader relocation that stores a data address.
std::vector<uint8_t> make_code_free_elf(const CodeFreeLayout &layout) {
  std::vector<SectionSpec> sections = storage_sections();
  sections[0] = layout.text;
  const Elf64_Rela slot = relative64(kDataVaddr, kDataVaddr);
  const std::span record(reinterpret_cast<const uint8_t *>(&slot), sizeof(slot));
  // make_layout_elf() puts the symbol table right after the payload sections.
  sections.push_back({.name = ".rela.dyn",
                      .type = SHT_RELA,
                      .flags = SHF_ALLOC,
                      .vaddr = kRelocationsVaddr,
                      .offset = kRelocationsVaddr,
                      .size = record.size(),
                      .align = 8,
                      .link = static_cast<uint32_t>(sections.size() + 2),
                      .entsize = sizeof(Elf64_Rela),
                      .contents = record});
  std::vector<SegmentSpec> segments = storage_segments();
  segments[0].flags = layout.text_load_flags;
  std::vector<SymbolSpec> symbols = storage_symbols();
  if (layout.symbol) {
    symbols.push_back(*layout.symbol);
  }
  return make_layout_elf(sections, segments, symbols);
}

// An object whose executable sections hold no bytes and that defines no kernel descriptor ROCr
// loads has nothing to rewrite, whatever else it holds. ROCr loads an STT_OBJECT named `*.kd` that
// is not local, and any STT_AMDGPU_HSA_KERNEL symbol, and starts a kernel wherever a descriptor's
// entry points, so a descriptor without executable bytes in .text is an unsupported layout.
TEST(ElfAssumptions, ReportAnObjectWithNoCode) {
  struct Case {
    std::string_view name;
    CodeFreeLayout layout;
    ElfAssumption expected;
  };
  const auto descriptor = [](uint16_t section, uint8_t bind, uint8_t type = kElfSymbolTypeObject,
                             std::string_view name = "kernel.kd",
                             uint64_t size = sizeof(amdhsa::kernel_descriptor_t)) {
    return SymbolSpec{.section = section,
                      .value = kDataVaddr,
                      .name = name,
                      .type = type,
                      .size = size,
                      .bind = bind};
  };
  // A code object V2 kernel symbol names a 256-byte amd_kernel_code_t, and its st_size may be 0.
  constexpr uint64_t kLegacyKernelCodeSize = 256;
  constexpr uint8_t kHsaKernel = kElfSymbolTypeAmdGpuHsaKernel;
  for (const SectionSpec &text : {kTextAsData, kEmptyText, kTextNotExecutable}) {
    SCOPED_TRACE(std::string(text.name) + (text.size == 0 ? ", empty" : ""));
    const std::array cases = {
        Case{"data only", {.text = text}, ElfAssumption::ContainsCode},
        Case{"executable LOAD",
             {.text = text, .text_load_flags = kRead | PF_X},
             ElfAssumption::ContainsCode},
        Case{"function symbol",
             {.text = text,
              .symbol = SymbolSpec{.section = kDataIndex,
                                   .value = kDataVaddr,
                                   .type = kElfSymbolTypeFunc}},
             ElfAssumption::ContainsCode},
        Case{"local kernel descriptor symbol",
             {.text = text, .symbol = descriptor(kDataIndex, kElfSymbolBindLocal)},
             ElfAssumption::ContainsCode},
        Case{"undefined kernel descriptor symbol",
             {.text = text, .symbol = descriptor(SHN_UNDEF, kElfSymbolBindGlobal)},
             ElfAssumption::ContainsCode},
        Case{"undefined STT_AMDGPU_HSA_KERNEL symbol",
             {.text = text, .symbol = descriptor(SHN_UNDEF, kElfSymbolBindGlobal, kHsaKernel)},
             ElfAssumption::ContainsCode},
        Case{"kernel descriptor",
             {.text = text, .symbol = descriptor(kDataIndex, kElfSymbolBindGlobal)},
             ElfAssumption::OneExecutableText},
        Case{"STT_AMDGPU_HSA_KERNEL descriptor",
             {.text = text, .symbol = descriptor(kDataIndex, kElfSymbolBindGlobal, kHsaKernel)},
             ElfAssumption::OneExecutableText},
        Case{"local STT_AMDGPU_HSA_KERNEL descriptor",
             {.text = text, .symbol = descriptor(kDataIndex, kElfSymbolBindLocal, kHsaKernel)},
             ElfAssumption::OneExecutableText},
        Case{"STT_AMDGPU_HSA_KERNEL symbol not named *.kd",
             {.text = text,
              .symbol = descriptor(kDataIndex, kElfSymbolBindGlobal, kHsaKernel, "kernel")},
             ElfAssumption::OneExecutableText},
        Case{"STT_AMDGPU_HSA_KERNEL symbol of size 0",
             {.text = text,
              .symbol = descriptor(kDataIndex, kElfSymbolBindGlobal, kHsaKernel, "kernel.kd", 0)},
             ElfAssumption::OneExecutableText},
        Case{"STT_AMDGPU_HSA_KERNEL symbol for an amd_kernel_code_t",
             {.text = text,
              .symbol = descriptor(kDataIndex, kElfSymbolBindGlobal, kHsaKernel, "kernel.kd",
                                   kLegacyKernelCodeSize)},
             ElfAssumption::OneExecutableText},
    };
    for (const Case &test : cases) {
      SCOPED_TRACE(test.name);
      EXPECT_EQ(broken_assumption(make_code_free_elf(test.layout)), test.expected);
    }
  }
  SectionSpec code = kText;
  code.name = ".code";
  EXPECT_EQ(broken_assumption(make_code_free_elf({.text = code})),
            ElfAssumption::OneExecutableText);
}

// Every loader write lies in one allocated, non-executable section; a value it stores is neither
// the old .text end nor in the hole before the first moved byte (kDynamicVaddr).
TEST(ElfAssumptions, CheckLoaderRelocations) {
  struct Case {
    std::string_view name;
    Elf64_Rela record;
    RelocationLayout layout;
    std::optional<ElfAssumption> expected;
  };
  const std::array cases = {
      Case{"write ending at its section end",
           relative64(kDynamicVaddr + 0x18, kTextVaddr),
           {},
           std::nullopt},
      Case{"4-byte write ending at its section end",
           loader_record(kDynamicVaddr + 0x1c, R_AMDGPU_ABS32, 0, 0),
           {},
           std::nullopt},
      Case{"write crossing into the next section",
           relative64(kDataVaddr + 4, kTextVaddr),
           {},
           ElfAssumption::LoaderWritesInData},
      Case{"write no section covers",
           relative64(kDynamicVaddr + 0x20, kTextVaddr),
           {.dynamic_load_size = 0x40},
           ElfAssumption::LoaderWritesInData},
      Case{"write into .text",
           relative64(kTextVaddr, kTextVaddr),
           {},
           ElfAssumption::LoaderWritesInData},
      Case{"write of unknown width",
           loader_record(kDataVaddr, 99, 0, 0),
           {},
           ElfAssumption::LoaderWritesInData},
      Case{"addend inside .text", relative64(kDataVaddr, kTextVaddr + 0x10), {}, std::nullopt},
      Case{"addend at the old .text end",
           relative64(kDataVaddr, kTextEnd),
           {},
           ElfAssumption::NoPointerAtTextEnd},
      Case{"addend in the hole",
           relative64(kDataVaddr, 0x2000),
           {},
           ElfAssumption::NoPointerAtTextEnd},
      Case{"addend at the first moved byte",
           relative64(kDataVaddr, kDynamicVaddr),
           {},
           std::nullopt},
      Case{"addend at the old end, which is also the first moved byte",
           relative64(kDataVaddr, kTextEnd),
           {.dynamic_vaddr = kTextEnd},
           ElfAssumption::NoPointerAtTextEnd},
      Case{"symbol in moved storage",
           loader_record(kDataVaddr, R_AMDGPU_ABS64, kDataSymbol, 0),
           {},
           std::nullopt},
      Case{"symbol at the old .text end",
           loader_record(kDataVaddr, R_AMDGPU_ABS64, kTextEndSymbol, 0),
           {},
           ElfAssumption::NoPointerAtTextEnd},
      Case{"symbol plus addend in the hole",
           loader_record(kDataVaddr, R_AMDGPU_ABS64, kDataSymbol,
                         -static_cast<int64_t>(kDataVaddr - 0x2000)),
           {},
           ElfAssumption::NoPointerAtTextEnd},
      Case{"absolute symbol",
           loader_record(kDataVaddr, R_AMDGPU_ABS64, kAbsoluteSymbol, 0),
           {},
           ElfAssumption::NoAbsoluteSymbolRelocation},
      Case{"NONE",
           loader_record(kDataVaddr, R_AMDGPU_NONE, 0, 0),
           {},
           ElfAssumption::RelocationsRocrAccepts},
      Case{"target that names no section",
           relative64(kDataVaddr, kTextVaddr),
           {.relocations_target = 99},
           ElfAssumption::RelocationsRocrAccepts},
  };
  for (const Case &test : cases) {
    SCOPED_TRACE(test.name);
    const std::array records = {test.record};
    EXPECT_EQ(broken_assumption(make_relocation_elf(records, test.layout)), test.expected);
  }
}

// Readers ignore a partial trailing record, so the check does too.
TEST(ElfAssumptions, IgnoreAPartialTrailingRelocation) {
  const Elf64_Rela record = relative64(kDataVaddr, kTextVaddr);
  std::vector<uint8_t> bytes(sizeof(record) + 8, 0);
  std::memcpy(bytes.data(), &record, sizeof(record));
  EXPECT_EQ(broken_assumption(make_relocation_elf(bytes, {})), std::nullopt);
}

// A LOAD at or above the old .text end that maps file offset 0 would stay in place while the
// storage around it moves up by a page. One that reserves no memory holds no byte to collide with.
TEST(ElfAssumptions, RefuseALoadAboveTextThatPrecedesItInTheFile) {
  EXPECT_EQ(broken_assumption(
                make_relocation_elf(std::span<const Elf64_Rela>{}, {.load_left_in_place = true})),
            ElfAssumption::MovedLoadsFollowText);
  struct Case {
    std::string_view name;
    uint64_t file_size;
    uint64_t memory_size;
    std::optional<ElfAssumption> expected;
  };
  const std::array cases = {
      Case{"file-backed LOAD at the old .text end", 4, 4, ElfAssumption::MovedLoadsFollowText},
      Case{"zero-fill LOAD at the old .text end", 0, 4, ElfAssumption::MovedLoadsFollowText},
      Case{"empty LOAD at the old .text end", 0, 0, std::nullopt},
  };
  for (const Case &test : cases) {
    SCOPED_TRACE(test.name);
    std::vector<SegmentSpec> segments = storage_segments();
    segments.insert(segments.begin() + 1, {.flags = kRead,
                                           .offset = 0,
                                           .vaddr = kTextEnd,
                                           .filesz = test.file_size,
                                           .memsz = test.memory_size,
                                           .align = 1});
    EXPECT_EQ(broken_assumption(make_layout_elf(storage_sections(), segments, storage_symbols())),
              test.expected);
  }
}

// A loader write wholly inside .dynamic moves with it, from [0x2258, 0x2260) to
// [0x3258, 0x3260). A LOAD at 0x325c that maps file offset 0 would stay in place under only the
// end of the moved write, where a check of the write's first byte would not look.
TEST(ElfAssumptions, RefuseALoadLeftInPlaceUnderTheEndOfAMovedWrite) {
  constexpr uint64_t kPlace = kDynamicVaddr + 0x18;
  constexpr uint64_t kMovedPlace = kPlace + kDelta;
  constexpr uint64_t kStationary = kMovedPlace + 4;
  const std::array records = {relative64(kPlace, kTextVaddr)};
  const std::vector<uint8_t> admitted = make_relocation_elf(records);
  ASSERT_EQ(broken_assumption(admitted), std::nullopt);
  expect_place(plan_for(admitted, kGrowth), kPlace, kMovedPlace);
  static_assert(kStationary > kMovedPlace && kStationary < kMovedPlace + sizeof(uint64_t));
  EXPECT_EQ(broken_assumption(make_relocation_elf(
                records, {.load_left_in_place = true, .left_in_place_vaddr = kStationary})),
            ElfAssumption::MovedLoadsFollowText);
}

// A descriptor in moved storage must be one the patcher recognizes and repairs; one that stays in
// place may be anything.
// The storage layout plus a 64-byte `.rodata` that holds a kernel descriptor: in moved storage
// by default, or below .text, between the program headers and .text, where growth leaves it.
constexpr uint64_t kDescriptorsVaddr = 0x3500;
constexpr uint64_t kDescriptorsOffset = 0x500;
constexpr uint64_t kBelowTextVaddr = 0x1100;
constexpr uint64_t kBelowTextOffset = 0x100;
constexpr size_t kDescriptorsIndex = 5;

// A 64-byte `.rodata` at @p vaddr and file @p offset whose descriptor, at its start, has its
// entry at @p entry.
std::vector<uint8_t> make_descriptor_elf(const SymbolSpec &descriptor, uint64_t entry = kTextVaddr,
                                         uint64_t vaddr = kDescriptorsVaddr,
                                         uint64_t offset = kDescriptorsOffset) {
  std::array<uint8_t, sizeof(amdhsa::kernel_descriptor_t)> bytes = {};
  const int64_t entry_offset = static_cast<int64_t>(entry - vaddr);
  std::memcpy(bytes.data() + offsetof(amdhsa::kernel_descriptor_t, kernel_code_entry_byte_offset),
              &entry_offset, sizeof(entry_offset));
  std::vector<SectionSpec> sections = storage_sections();
  sections.push_back({.name = ".rodata",
                      .flags = SHF_ALLOC,
                      .vaddr = vaddr,
                      .offset = offset,
                      .size = 64,
                      .align = 64,
                      .contents = bytes});
  std::vector<SymbolSpec> symbols = storage_symbols();
  symbols.push_back(descriptor);
  return make_layout_elf(sections, storage_segments(), symbols);
}

TEST(ElfAssumptions, RequireMovedDescriptorsThePatcherRepairs) {
  struct Case {
    std::string_view name;
    SymbolSpec symbol;
    std::optional<ElfAssumption> expected;
    uint64_t vaddr = kDescriptorsVaddr;
    uint64_t offset = kDescriptorsOffset;
  };
  const std::array cases = {
      Case{"global descriptor in moved storage",
           {.section = kDescriptorsIndex,
            .value = kDescriptorsVaddr,
            .name = "k.kd",
            .type = kElfSymbolTypeObject,
            .size = 64},
           std::nullopt},
      Case{"weak descriptor in moved storage",
           {.section = kDescriptorsIndex,
            .value = kDescriptorsVaddr,
            .name = "k.kd",
            .type = kElfSymbolTypeObject,
            .size = 64,
            .bind = kElfSymbolBindWeak},
           ElfAssumption::RepairableMovedDescriptors},
      // ScannableKernelDescriptors refuses a declared descriptor of the wrong size first.
      Case{"descriptor of the wrong size in moved storage",
           {.section = kDescriptorsIndex,
            .value = kDescriptorsVaddr,
            .name = "k.kd",
            .type = kElfSymbolTypeObject},
           ElfAssumption::ScannableKernelDescriptors},
      Case{"weak descriptor below .text, which does not move",
           {.section = kDescriptorsIndex,
            .value = kBelowTextVaddr,
            .name = "k.kd",
            .type = kElfSymbolTypeObject,
            .size = 64,
            .bind = kElfSymbolBindWeak},
           std::nullopt,
           kBelowTextVaddr,
           kBelowTextOffset},
      Case{"weak object without the descriptor suffix",
           {.section = kDescriptorsIndex,
            .value = kDescriptorsVaddr,
            .name = "k.data",
            .type = kElfSymbolTypeObject,
            .size = 64,
            .bind = kElfSymbolBindWeak},
           std::nullopt},
  };
  for (const Case &test : cases) {
    SCOPED_TRACE(test.name);
    EXPECT_EQ(
        broken_assumption(make_descriptor_elf(test.symbol, kTextVaddr, test.vaddr, test.offset)),
        test.expected);
  }
}

// ROCr loads a kernel through any non-local object named `*.kd`; the descriptor scan reads only a
// global or weak 64-byte `<kernel>.kd` in its section's file bytes whose entry lies in .text, and
// a rewrite of .text would overwrite one stored there.
TEST(ElfAssumptions, RequireScannableKernelDescriptors) {
  struct Case {
    std::string_view name;
    SymbolSpec symbol;
    std::optional<ElfAssumption> expected;
    uint64_t entry = kTextVaddr;
    uint64_t vaddr = kDescriptorsVaddr;
    uint64_t offset = kDescriptorsOffset;
  };
  const SymbolSpec descriptor = {.section = kDescriptorsIndex,
                                 .value = kDescriptorsVaddr,
                                 .name = "k.kd",
                                 .type = kElfSymbolTypeObject,
                                 .size = 64};
  SymbolSpec past_end = descriptor;
  past_end.value = kDescriptorsVaddr + 8;
  SymbolSpec in_other_section = descriptor;
  in_other_section.section = kTextIndex;
  SymbolSpec absolute = descriptor;
  absolute.section = SHN_ABS;
  SymbolSpec undefined = descriptor;
  undefined.section = SHN_UNDEF;
  undefined.value = 0;
  // The scan reads only global and weak `.kd` symbols as descriptors. `.text` does not move, so
  // no other assumption reads this symbol.
  SymbolSpec local = in_other_section;
  local.bind = kElfSymbolBindLocal;
  SymbolSpec unsized = descriptor;
  unsized.size = 0;
  SymbolSpec weak = descriptor;
  weak.bind = kElfSymbolBindWeak;
  // .text's bytes are zero, so a descriptor read from them names the .text start.
  SymbolSpec in_text = descriptor;
  in_text.section = kTextIndex;
  in_text.value = kTextVaddr;
  SymbolSpec at_text_address = descriptor;
  at_text_address.value = kTextVaddr;
  SymbolSpec below_text = descriptor;
  below_text.value = kBelowTextVaddr;
  // Ends exactly where .text starts, in the file and at its address.
  SymbolSpec touching_text = descriptor;
  touching_text.value = kTextVaddr - 64;
  // ROCr loads any `*.kd` object that is not local; the scan reads only global and weak
  // `<kernel>.kd` ones. 10 is STB_LOOS, the first OS-specific binding.
  SymbolSpec os_binding = descriptor;
  os_binding.bind = 10;
  SymbolSpec bare = descriptor;
  bare.name = ".kd";
  const std::array cases = {
      Case{"descriptor in its section, entry at the .text start", descriptor, std::nullopt},
      Case{"entry at the old .text end", descriptor, ElfAssumption::ScannableKernelDescriptors,
           kTextEnd},
      Case{"entry in data storage", descriptor, ElfAssumption::ScannableKernelDescriptors,
           kDataVaddr},
      Case{"weak descriptor with its entry in data storage", weak,
           ElfAssumption::ScannableKernelDescriptors, kDataVaddr},
      Case{"declared descriptor of size 0", unsized, ElfAssumption::ScannableKernelDescriptors},
      Case{"descriptor reaching past its section's end", past_end,
           ElfAssumption::ScannableKernelDescriptors},
      Case{"value outside the section the symbol names", in_other_section,
           ElfAssumption::ScannableKernelDescriptors},
      Case{"absolute descriptor symbol", absolute, ElfAssumption::ScannableKernelDescriptors},
      Case{"undefined descriptor symbol", undefined, std::nullopt},
      Case{"local `.kd` symbol outside the section it names", local, std::nullopt},
      Case{"descriptor below .text", below_text, std::nullopt, kTextVaddr, kBelowTextVaddr,
           kBelowTextOffset},
      Case{"descriptor ending where .text starts", touching_text, std::nullopt, kTextVaddr,
           kTextVaddr - 64, kTextOffset - 64},
      Case{"descriptor stored in .text", in_text, ElfAssumption::ScannableKernelDescriptors},
      Case{"descriptor section on .text's file bytes", descriptor,
           ElfAssumption::ScannableKernelDescriptors, kTextVaddr, kDescriptorsVaddr, kTextOffset},
      Case{"descriptor with an OS-specific binding", os_binding,
           ElfAssumption::ScannableKernelDescriptors},
      Case{"descriptor named `.kd` alone", bare, ElfAssumption::ScannableKernelDescriptors},
      Case{"descriptor section at .text's addresses", at_text_address,
           ElfAssumption::ScannableKernelDescriptors, kTextVaddr, kTextVaddr, kDescriptorsOffset},
  };
  for (const Case &test : cases) {
    SCOPED_TRACE(test.name);
    EXPECT_EQ(
        broken_assumption(make_descriptor_elf(test.symbol, test.entry, test.vaddr, test.offset)),
        test.expected);
  }
}

// A zero-fill section has no file bytes; its nominal file offset may belong to another section,
// whose bytes the descriptor repair would otherwise rewrite. Only the owner's type changes here,
// so the bytes at that offset still hold a valid descriptor.
TEST(ElfAssumptions, RefuseADescriptorInAZeroFillSection) {
  const SymbolSpec descriptor = {.section = kDescriptorsIndex,
                                 .value = kDescriptorsVaddr,
                                 .name = "k.kd",
                                 .type = kElfSymbolTypeObject,
                                 .size = 64};
  std::vector<uint8_t> image = make_descriptor_elf(descriptor);
  ASSERT_EQ(broken_assumption(image), std::nullopt);
  const Elf64_Ehdr header = test_support::read_elf_struct_for_test<Elf64_Ehdr>(image, 0);
  const uint64_t owner_offset = header.e_shoff + kDescriptorsIndex * sizeof(Elf64_Shdr);
  Elf64_Shdr owner = test_support::read_elf_struct_for_test<Elf64_Shdr>(image, owner_offset);
  ASSERT_EQ(owner.sh_offset, kDescriptorsOffset);
  owner.sh_type = SHT_NOBITS;
  test_support::write_elf_struct_for_test(image, owner_offset, owner);
  EXPECT_EQ(broken_assumption(image), ElfAssumption::ScannableKernelDescriptors);
}

} // namespace
} // namespace rocjitsu
