// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/analysis/pc_links.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu {
namespace {

[[nodiscard]] PcLiteralOperands split_add(uint64_t low, std::optional<uint64_t> high) {
  PcLiteralOperands literals;
  literals.form = PcLiteralForm::SplitAdd;
  literals.low_offset = low;
  literals.high_offset = high;
  return literals;
}

[[nodiscard]] PcLink link_at(uint64_t getpc, int64_t target, bool resolved = true) {
  return {.getpc_offset = getpc,
          .target_text_offset = target,
          .resolved = resolved,
          .literals = split_add(getpc + 8, getpc + 16)};
}

TEST(PcLinkTable, OrdersByGetpcAndDropsDuplicates) {
  const PcLink later = link_at(0x40, 0x80);
  const PcLink earlier = link_at(0x10, 0x80);
  const PcLink partial = link_at(0x40, 0x80, /*resolved=*/false);
  const PcLinkTable table({later, earlier, later, partial});
  const std::vector<PcLink> expected = {earlier, partial, later};
  ASSERT_EQ(table.links().size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(table.links()[i], expected[i]) << "link " << i;
  }
}

TEST(PcLinkTable, LinksForNamesOneGetpc) {
  const PcLinkTable table({link_at(0x10, 0x80), link_at(0x40, 0x80), link_at(0x40, 0x90)});
  const std::span<const PcLink> links = table.links_for(0x40);
  ASSERT_EQ(links.size(), 2u);
  EXPECT_EQ(links[0].target_text_offset, 0x80);
  EXPECT_EQ(links[1].target_text_offset, 0x90);
  EXPECT_TRUE(table.links_for(0x20).empty());
  EXPECT_TRUE(PcLinkTable().links_for(0x40).empty());
}

// .rodata [0x800, 0x840), .text [0x1000, 0x1100), .data [0x2000, 0x2020),
// a non-allocated section and a second executable section.
class ClassifyPcLinkTarget : public ::testing::Test {
protected:
  static constexpr size_t kText = 1;
  static constexpr size_t kRodata = 2;
  static constexpr size_t kData = 3;

  void SetUp() override {
    place(kText, SHF_ALLOC | SHF_EXECINSTR, 0x1000, 0x100);
    place(kRodata, SHF_ALLOC, 0x800, 0x40);
    place(kData, SHF_ALLOC | SHF_WRITE, 0x2000, 0x20);
    place(4, 0, 0x3000, 0x10);
    place(5, SHF_ALLOC | SHF_EXECINSTR, 0x4000, 0x10);
  }

  void place(size_t index, uint64_t flags, uint64_t addr, uint64_t size) {
    sections_[index].sh_flags = flags;
    sections_[index].sh_addr = addr;
    sections_[index].sh_size = size;
  }

  [[nodiscard]] PcLinkTarget classify(int64_t target_text_offset, bool resolved = true) const {
    return classify_pc_link_target(link_at(0, target_text_offset, resolved), sections_, kText);
  }

  [[nodiscard]] PcLinkTargetKind classify_getpc(const std::vector<PcLink> &links) const {
    return classify_pc_getpc(links, sections_, kText).kind;
  }

  std::array<Elf64_Shdr, 6> sections_{};
};

TEST_F(ClassifyPcLinkTarget, TextOffsetsAreCode) {
  for (const int64_t offset : {int64_t{0}, int64_t{0x84}, int64_t{0xfc}}) {
    const PcLinkTarget target = classify(offset);
    EXPECT_EQ(target.kind, PcLinkTargetKind::Code) << offset;
    EXPECT_EQ(target.section_index, kText);
    EXPECT_EQ(target.section_offset, static_cast<uint64_t>(offset));
  }
}

TEST_F(ClassifyPcLinkTarget, AllocatedDataBeforeOrAfterTextIsData) {
  struct Case {
    int64_t text_offset;
    size_t section;
    uint64_t section_offset;
  };
  // Negative offsets reach .rodata below .text; one past a section's end still names it.
  for (const Case &test : {Case{-0x800, kRodata, 0}, Case{-0x7c0, kRodata, 0x40},
                           Case{0x1000, kData, 0}, Case{0x1020, kData, 0x20}}) {
    const PcLinkTarget target = classify(test.text_offset);
    EXPECT_EQ(target.kind, PcLinkTargetKind::Data) << test.text_offset;
    EXPECT_EQ(target.section_index, test.section);
    EXPECT_EQ(target.section_offset, test.section_offset);
  }
}

TEST_F(ClassifyPcLinkTarget, EverythingElseIsUnknown) {
  // Unresolved, past the end of .text with nothing there, between sections, in a
  // non-allocated or another executable section, and below address zero.
  EXPECT_EQ(classify(0x10, /*resolved=*/false).kind, PcLinkTargetKind::Unknown);
  for (const int64_t offset : {int64_t{0x100}, int64_t{0x800}, int64_t{0x1021}, int64_t{0x2000},
                               int64_t{0x3008}, int64_t{-0x1001}}) {
    EXPECT_EQ(classify(offset).kind, PcLinkTargetKind::Unknown) << offset;
  }
  EXPECT_EQ(classify_pc_link_target(link_at(0, 0), sections_, sections_.size()).kind,
            PcLinkTargetKind::Unknown);
}

TEST_F(ClassifyPcLinkTarget, AGetpcIsCodeOnlyDataOrUnknown) {
  EXPECT_EQ(classify_getpc({link_at(0, 0x10)}), PcLinkTargetKind::Code);
  EXPECT_EQ(classify_getpc({link_at(0, 0x4), link_at(0, 0x40)}), PcLinkTargetKind::Code);
  const std::vector<PcLink> data = {link_at(0, 0x1008)};
  const PcLinkTarget target = classify_pc_getpc(data, sections_, kText);
  EXPECT_EQ(target.kind, PcLinkTargetKind::Data);
  EXPECT_EQ(target.section_index, kData);
  EXPECT_EQ(target.section_offset, 0x8u);
  // A value seen both before and after its data delta, two data values, a partly built value,
  // and a getpc discovery never observed.
  EXPECT_EQ(classify_getpc({link_at(0, 0x4), link_at(0, 0x1008)}), PcLinkTargetKind::Unknown);
  EXPECT_EQ(classify_getpc({link_at(0, 0x1000), link_at(0, 0x1008)}), PcLinkTargetKind::Unknown);
  EXPECT_EQ(classify_getpc({link_at(0, 0x10, /*resolved=*/false)}), PcLinkTargetKind::Unknown);
  EXPECT_EQ(classify_getpc({}), PcLinkTargetKind::Unknown);
}

} // namespace
} // namespace rocjitsu
