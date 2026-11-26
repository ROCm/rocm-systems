// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "barrier_fixture.h"
#include "barrier_oracle.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace rocjitsu {
namespace {

TEST(FaultAtomicIntegrity, FixedFlatAndGlobalSamplesPreserveAdjacentTextAndSiblingDescriptor) {
  constexpr test::DropTargetRow target = {.name = "Gfx1201Wave64",
                                          .target = ROCJITSU_CODE_TARGET_GFX1201,
                                          .arch = IsaFamily::Rdna4,
                                          .wave_size = 64,
                                          .split = true};
  // Both kernel bodies contain a returning FLAT ADD, a returning GLOBAL ADD,
  // a wait and global_inv. Each positive observation uses raw SYS in exactly
  // one ADD of the first kernel; the input instructions have raw DEV.
  constexpr std::array<uint32_t, 3> flat_dev = {0xec0d407cu, 0x00980000u, 0x00000004u};
  constexpr std::array<uint32_t, 3> global_dev = {0xee158004u, 0x00980000u, 0x00000002u};
  const std::vector<uint32_t> words = {0xec0d407cu,
                                       0x00980000u,
                                       4u,
                                       0xee158004u,
                                       0x00980000u,
                                       2u,
                                       rdna4::build_sopp(rdna4::kSWaitLoadcntSopp)[0],
                                       0xee0ac07cu,
                                       0u,
                                       0u,
                                       test::checked_encoding(build_s_endpgm(target.arch))};
  const std::vector<uint8_t> image = test::make_barrier_elf_for_target(target, words, true);
  const FaultMutationContext source(image);
  ASSERT_TRUE(source.source().is_valid());
  ASSERT_EQ(source.source().text_sections().size(), 1u);
  const Section &text = *source.source().text_sections().front();
  const std::vector<KernelDescriptorInfo> descriptors =
      scan_kernel_descriptors(image, text.sectionOffset(), text.size(), text.sectionHeaderIndex());
  ASSERT_EQ(descriptors.size(), 2u);
  const std::vector<KernelDescriptorInfo>::const_iterator sibling =
      std::ranges::find(descriptors, "test_kernel1", &KernelDescriptorInfo::kernel_name);
  ASSERT_NE(sibling, descriptors.end());
  ASSERT_EQ(sibling->entry_text_offset, 256u);
  const std::vector<KernelDescriptorInfo>::const_iterator primary =
      std::ranges::find(descriptors, "test_kernel0", &KernelDescriptorInfo::kernel_name);
  ASSERT_NE(primary, descriptors.end());
  ASSERT_EQ(primary->entry_text_offset, 0u);

  for (size_t site : {0u, 12u}) {
    SCOPED_TRACE(site);
    const std::array<uint32_t, 3> &expected_source = site == 0 ? flat_dev : global_dev;
    auto matches = [&](const FaultMutationContext &reference, const std::vector<uint8_t> &bytes) {
      const FaultMutationContext observation(bytes);
      if (!reference.source().is_valid() || reference.source().text_sections().size() != 1 ||
          reference.source().target_id() != target.target || !observation.source().is_valid() ||
          observation.source().text_sections().size() != 1 ||
          observation.source().target_id() != target.target)
        return false;
      const Section &original = *reference.source().text_sections().front();
      const Section &observed = *observation.source().text_sections().front();
      if (observed.size() != original.size() || site + sizeof(expected_source) > original.size())
        return false;
      std::array<uint32_t, 3> before = {}, after = {};
      std::memcpy(before.data(), original.data() + site, sizeof(before));
      std::memcpy(after.data(), observed.data() + site, sizeof(after));
      return before == expected_source && before[0] == after[0] &&
             (before[1] ^ after[1]) == 0x00040000u && before[2] == after[2] &&
             test::unselected_text_preserved(original, observed,
                                             [&](uint64_t offset) {
                                               return offset >= site &&
                                                      offset - site < sizeof(before);
                                             }) &&
             test::descriptors_preserved(reference, observation);
    };
    EXPECT_FALSE(matches(source, image));
    const size_t text_start = text.sectionOffset();
    const size_t modifiers = text_start + site + 6;
    std::vector<uint8_t> positive = image;
    positive.at(modifiers) |= 0x04;
    ASSERT_TRUE(matches(source, positive));

    // A candidate with the expected SYS bytes cannot repair a bad input.
    EXPECT_FALSE(matches(FaultMutationContext(positive), positive));
    std::vector<uint8_t> nonreturning_source = image;
    nonreturning_source.at(modifiers) ^= 0x10;
    const FaultMutationContext nonreturning(nonreturning_source);
    EXPECT_FALSE(matches(nonreturning, positive));
    std::vector<uint8_t> nonreturning_observation = positive;
    nonreturning_observation.at(modifiers) ^= 0x10;
    EXPECT_FALSE(matches(nonreturning, nonreturning_observation));

    struct Corruption {
      const char *name;
      size_t byte;
      uint8_t mask;
    };
    const std::array<Corruption, 5> corruptions = {{
        {.name = "word 1 bit 16", .byte = text_start + site + 6, .mask = 1},
        {.name = "TH return bit 20", .byte = text_start + site + 6, .mask = 0x10},
        {.name = "wait", .byte = text_start + 24, .mask = 1},
        {.name = "global_inv", .byte = text_start + 28, .mask = 1},
        {.name = "sibling atomic", .byte = text_start + sibling->entry_text_offset + 8, .mask = 1},
    }};
    for (const Corruption &corruption : corruptions) {
      SCOPED_TRACE(corruption.name);
      std::vector<uint8_t> damaged = positive;
      damaged.at(corruption.byte) ^= corruption.mask;
      EXPECT_FALSE(matches(source, damaged));
    }
    std::vector<uint8_t> damaged = positive;
    damaged.at(sibling->descriptor_file_offset +
               offsetof(amdhsa::kernel_descriptor_t, private_segment_fixed_size)) ^= 4;
    EXPECT_FALSE(matches(source, damaged));
  }
}

} // namespace
} // namespace rocjitsu
