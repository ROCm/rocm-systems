// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "decode_test_util.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/builders/smem_builders.h"
#include "rocjitsu/code/code_object.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/code/patch/entry_prologue.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace rocjitsu {
namespace {

namespace kd = rocjitsu::amdhsa;
using KD = kd::kernel_descriptor_t;

constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;

// The probe-call return-link pair. Passed as `reserved` so a run may sit below
// it; the planner must not treat it as a floor.
constexpr uint16_t kLinkPairBase = 30;

class TestTextSection : public Section {
public:
  TestTextSection(std::unique_ptr<char[]> data, std::size_t size)
      : Section(".text", std::move(data)), size_(size) {}

  std::size_t size() const override { return size_; }
  uint32_t sectionHeaderNameIdx() const override { return 0; }
  uint64_t sectionOffset() const override { return 0; }

private:
  std::size_t size_;
};

class TestCodeObject : public CodeObject {
public:
  explicit TestCodeObject(const std::vector<uint32_t> &words) {
    const auto byte_size = words.size() * sizeof(uint32_t);
    image_.resize(byte_size);
    std::memcpy(image_.data(), words.data(), byte_size);

    auto data = std::make_unique<char[]>(byte_size);
    std::memcpy(data.get(), words.data(), byte_size);
    sections_.push_back(std::make_unique<TestTextSection>(std::move(data), byte_size));
    text_sections_.push_back(sections_.back().get());
  }
};

/// Decoded blocks plus the objects they borrow from, so a scope outlives the
/// expression that built it.
class Kernel {
public:
  explicit Kernel(const std::vector<uint32_t> &words, rocjitsu::IsaFamily arch = kArch)
      : co_(words) {
    decoder_ = Decoder::create(arch);
    if (decoder_ == nullptr) {
      ADD_FAILURE() << "no decoder for the test arch";
      return;
    }
    blocks_ = build_valid_blocks(co_, *decoder_, arch);
    for (const auto &block : blocks_) {
      scope_.push_back(block.get());
    }
  }

  [[nodiscard]] KernelBlockScope scope() const { return KernelBlockScope(scope_); }

private:
  TestCodeObject co_;
  std::unique_ptr<Decoder> decoder_;
  std::vector<std::unique_ptr<BasicBlock>> blocks_;
  std::vector<BasicBlock *> scope_;
};

/// A descriptor that enables the kernarg segment pointer, placing it at s[0:1]
/// when no earlier user-SGPR property is set.
[[nodiscard]] KD kernarg_descriptor(uint32_t kernarg_size = 0) {
  KD desc{};
  set_kernel_descriptor_user_sgpr_count(kArch, desc, 2);
  RJ_AMDHSA_BITS_SET(desc.kernel_code_properties,
                     kd::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
  desc.kernarg_size = kernarg_size;
  return desc;
}

/// A descriptor whose kernarg pointer follows an earlier user-SGPR property, so
/// the pair lands above s[0:1].
[[nodiscard]] KD kernarg_descriptor_at_slot(uint16_t expected_slot) {
  KD desc = kernarg_descriptor();
  RJ_AMDHSA_BITS_SET(desc.kernel_code_properties, kd::KERNEL_CODE_PROPERTY_ENABLE_SGPR_DISPATCH_PTR,
                     1);
  set_kernel_descriptor_user_sgpr_count(kArch, desc, 4);
  EXPECT_EQ(kernarg_segment_ptr_sgpr(desc).value_or(0xFFFF), expected_slot);
  return desc;
}

[[nodiscard]] KD descriptor(uint32_t user_sgpr_count, bool workgroup_id_x = false,
                            bool workgroup_id_y = false, bool workgroup_id_z = false) {
  KD desc{};
  set_kernel_descriptor_user_sgpr_count(kArch, desc, user_sgpr_count);
  // Name each field literally because RJ_AMDHSA_BITS_SET pastes _SHIFT onto it.
  if (workgroup_id_x) {
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc2, kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X, 1);
  }
  if (workgroup_id_y) {
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc2, kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y, 1);
  }
  if (workgroup_id_z) {
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc2, kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Z, 1);
  }
  return desc;
}

[[nodiscard]] RegisterSet link_pair() {
  RegisterSet set;
  set.expand({RegClass::SGPR, kLinkPairBase, 2});
  return set;
}

// Inline constant zero. Naming s0 as the source instead would put a second
// register in every fixture for no reason.
constexpr uint16_t kInlineZero = 128;

/// A kernel whose only explicitly named ordinary SGPR is `sgpr`.
util::FailureOr<std::vector<uint32_t>> kernel_naming_sgpr(uint16_t sgpr) {
  constexpr util::FailureOr<uint32_t> kEndpgmResult = build_s_endpgm(kArch);
  static_assert(kEndpgmResult.succeeded());

  const auto move = build_s_mov_b32(sgpr, kInlineZero, kArch);
  if (move.failed()) {
    return util::Result::failure();
  }
  return std::vector<uint32_t>{move.value(), kEndpgmResult.value()};
}

// The floor is the higher of the two inputs. Here the kernel's own registers
// reach past its ABI block.
TEST(DbiEntryStorageFloor, TakesTheOperandScanWhenItExceedsTheAbiBlock) {
  const auto words = kernel_naming_sgpr(24);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  EXPECT_EQ(dbi_entry_storage_floor(kernel.scope(), descriptor(/*user_sgpr_count=*/0), kArch), 25u);
}

TEST(DbiEntryStorageFloor, FoldsInUserSgprsAndEnabledWorkgroupIds) {
  constexpr util::FailureOr<uint32_t> kEndpgmResult = build_s_endpgm(kArch);
  static_assert(kEndpgmResult.succeeded());

  // Nothing named by the body, so the ABI block alone sets the floor: six user
  // SGPRs then two enabled workgroup dimensions, ending at s8.
  const Kernel kernel({kEndpgmResult.value()});
  const KD desc = descriptor(/*user_sgpr_count=*/6, /*workgroup_id_x=*/true,
                             /*workgroup_id_y=*/true, /*workgroup_id_z=*/false);
  EXPECT_EQ(dbi_entry_storage_floor(kernel.scope(), desc, kArch), 8u);
}

TEST(DbiEntryStorageFloor, DisabledWorkgroupDimensionsConsumeNoSgpr) {
  constexpr util::FailureOr<uint32_t> kEndpgmResult = build_s_endpgm(kArch);
  static_assert(kEndpgmResult.succeeded());

  const Kernel kernel({kEndpgmResult.value()});
  const KD none = descriptor(/*user_sgpr_count=*/6);
  const KD all = descriptor(/*user_sgpr_count=*/6, /*workgroup_id_x=*/true,
                            /*workgroup_id_y=*/true, /*workgroup_id_z=*/true);
  EXPECT_EQ(dbi_entry_storage_floor(kernel.scope(), none, kArch), 6u);
  EXPECT_EQ(dbi_entry_storage_floor(kernel.scope(), all, kArch), 9u);
}

// RDNA decoders name v_cmp_eq_u32_e64 s1's mask as s[1:2]. A Wave32 kernel
// writes s1 alone, so the floor is s2.
TEST(DbiEntryStorageFloor, CountsAWave32CompareMaskAsOneSgpr) {
  constexpr rocjitsu::IsaFamily kRdna4 = rocjitsu::IsaFamily::Rdna4;
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(kRdna4);
  static_assert(endpgm.succeeded());
  constexpr auto compare = rdna4::build_vop3(rdna4::kVCmpEqU32Vop3,
                                             {.vdst = 1, .src0 = kInlineZero, .src1 = kInlineZero});
  const Kernel kernel({compare[0], compare[1], endpgm.value()}, kRdna4);

  const KD wave64{};
  KD wave32{};
  RJ_AMDHSA_BITS_SET(wave32.kernel_code_properties,
                     kd::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
  EXPECT_EQ(dbi_entry_storage_floor(kernel.scope(), wave32, kRdna4), 2u);
  EXPECT_EQ(dbi_entry_storage_floor(kernel.scope(), wave64, kRdna4), 3u);
}

TEST(PlanDbiEntryStorage, PlacesTheRunAtTheFirstAlignedIndexAboveTheFloor) {
  const auto words = kernel_naming_sgpr(24);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  const auto storage = plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0),
                                              kArch, /*kernel_sgpr_count=*/40, link_pair());
  ASSERT_TRUE(storage.has_value());
  EXPECT_EQ(storage->persistent_base, 26u);
  EXPECT_EQ(storage->entry_temp_base, 28u);
}

// A CDNA allocation's top six SGPRs hold FLAT_SCRATCH, XNACK_MASK and VCC, so
// a 32-SGPR kernel leaves ordinary storage only below s26. A floor of 25 would
// otherwise place the run at s[26:27], which flat scratch aliases.
TEST(PlanDbiEntryStorage, RunInTheCdnaSpecialRegisterTailFailsClosed) {
  const auto words = kernel_naming_sgpr(24);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  std::string error;
  const auto storage =
      plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0), kArch,
                             /*kernel_sgpr_count=*/32, link_pair(), &error);
  EXPECT_FALSE(storage.has_value());
  EXPECT_NE(error.find("special registers"), std::string::npos) << error;
}

// Pin the tail size from both sides: a run ending at s25 fits a 32-SGPR
// allocation (fails if the tail grows past 6), and one ending at s27 does not
// (fails if it shrinks below 5).
TEST(PlanDbiEntryStorage, RunEndingSixBelowTheCdnaAllocationFits) {
  const auto words = kernel_naming_sgpr(21);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  const auto storage = plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0),
                                              kArch, /*kernel_sgpr_count=*/32, link_pair());
  ASSERT_TRUE(storage.has_value());
  EXPECT_EQ(storage->persistent_base, 22u);
}

TEST(PlanDbiEntryStorage, RunEndingFourBelowTheCdnaAllocationFailsClosed) {
  const auto words = kernel_naming_sgpr(23);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  EXPECT_FALSE(plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0), kArch,
                                      /*kernel_sgpr_count=*/32, link_pair())
                   .has_value());
}

// The same kernel with room below the tail places the run under the reserved
// link pair rather than treating s[30:31] as a floor.
TEST(PlanDbiEntryStorage, PlacesTheRunBelowTheCdnaSpecialRegisterTail) {
  const auto words = kernel_naming_sgpr(18);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  const auto storage = plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0),
                                              kArch, /*kernel_sgpr_count=*/32, link_pair());
  ASSERT_TRUE(storage.has_value());
  EXPECT_EQ(storage->persistent_base, 20u);
  EXPECT_EQ(storage->entry_temp_base, 22u);
}

// The tail is at the top of the allocation, not of the addressable range. A
// 112-SGPR allocation holds its special registers at s106..s111, so the
// ordinary SGPRs reach the addressable maximum and a run at s[96:99] fits.
TEST(PlanDbiEntryStorage, LargeCdnaAllocationKeepsTheTailAboveTheAddressableMaximum) {
  const auto words = kernel_naming_sgpr(94);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  const auto storage = plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0),
                                              kArch, /*kernel_sgpr_count=*/112, link_pair());
  ASSERT_TRUE(storage.has_value());
  EXPECT_EQ(storage->persistent_base, 96u);
}

// An allocation smaller than the tail leaves no ordinary SGPRs to search.
TEST(PlanDbiEntryStorage, CdnaAllocationSmallerThanTheTailFailsClosed) {
  constexpr util::FailureOr<uint32_t> kEndpgmResult = build_s_endpgm(kArch);
  static_assert(kEndpgmResult.succeeded());

  const Kernel kernel({kEndpgmResult.value()});
  std::string error;
  const auto storage =
      plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0), kArch,
                             /*kernel_sgpr_count=*/4, link_pair(), &error);
  EXPECT_FALSE(storage.has_value());
  EXPECT_NE(error.find("special registers"), std::string::npos) << error;
}

// RDNA's special registers sit outside the per-wave pool, so the same request
// that fails on CDNA places the run at s[26:27]. Only the tail depends on the
// arch here; the blocks are decoded as CDNA4.
TEST(PlanDbiEntryStorage, RdnaHasNoSpecialRegisterTail) {
  const auto words = kernel_naming_sgpr(24);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  const auto storage =
      plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0),
                             rocjitsu::IsaFamily::Rdna4, /*kernel_sgpr_count=*/32, link_pair());
  ASSERT_TRUE(storage.has_value());
  EXPECT_EQ(storage->persistent_base, 26u);
}

// A floor of 29 aligns to 30, where the run would cover the link pair. The
// planner must step past it rather than hand back overlapping storage.
TEST(PlanDbiEntryStorage, StepsPastAReservedPairTheRunWouldCover) {
  const auto words = kernel_naming_sgpr(28);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  const auto storage = plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0),
                                              kArch, /*kernel_sgpr_count=*/48, link_pair());
  ASSERT_TRUE(storage.has_value());
  EXPECT_EQ(storage->persistent_base, 32u);
  EXPECT_EQ(storage->entry_temp_base, 34u);
}

TEST(PlanDbiEntryStorage, FailsClosedWhenTheAllocationCannotHoldTheRun) {
  const auto words = kernel_naming_sgpr(28);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  std::string error;
  const auto storage =
      plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0), kArch,
                             /*kernel_sgpr_count=*/40, link_pair(), &error);
  EXPECT_FALSE(storage.has_value());
  EXPECT_NE(error.find("no free run"), std::string::npos) << error;
}

TEST(PlanDbiEntryStorage, FailsClosedWhenTheFloorIsAtOrPastTheAllocation) {
  const auto words = kernel_naming_sgpr(33);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  std::string error;
  const auto storage =
      plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0), kArch,
                             /*kernel_sgpr_count=*/32, link_pair(), &error);
  EXPECT_FALSE(storage.has_value());
  EXPECT_FALSE(error.empty());
}

// s_movreld writes the SGPR M0 selects, which the operand scan cannot see, so
// no run above the floor is provably unused.
TEST(PlanDbiEntryStorage, FailsClosedOnRelativeSgprAccess) {
  constexpr util::FailureOr<uint32_t> kEndpgmResult = build_s_endpgm(kArch);
  static_assert(kEndpgmResult.succeeded());

  constexpr uint32_t kSMovreldB32S4S2 = 0xBE842C02u; // s_movreld_b32 s4, s2
  const Kernel kernel({kSMovreldB32S4S2, kEndpgmResult.value()});
  std::string error;
  const auto storage =
      plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0), kArch,
                             /*kernel_sgpr_count=*/40, link_pair(), &error);
  EXPECT_FALSE(storage.has_value());
  EXPECT_NE(error.find("relative SGPR access"), std::string::npos) << error;
}

// The bound is the lower of the kernel's own allocation and the cross-ISA
// allocatable maximum, so a kernel advertising more SGPRs than any target
// allocates still cannot place storage past REGISTER_SET_ALLOCATABLE_SGPRS.
TEST(PlanDbiEntryStorage, ClampsTheBoundToTheAllocatableSgprMaximum) {
  const auto words = kernel_naming_sgpr(100);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  std::string error;
  const auto storage =
      plan_dbi_entry_storage(kernel.scope(), descriptor(/*user_sgpr_count=*/0), kArch,
                             /*kernel_sgpr_count=*/256, link_pair(), &error);
  EXPECT_FALSE(storage.has_value());
  EXPECT_FALSE(error.empty());
}

// The prologue is two loads through the kernarg pair, one wait, then the two
// moves that restore the guest's pointer over it. Asserted against the same
// builders rather than against hand-computed words, so this pins the order and
// the operands; smem_builder_test pins the encodings.
TEST(BuildDbiEntryPrologue, EmitsLoadsThenWaitThenRestore) {
  const KD desc = kernarg_descriptor(/*kernarg_size=*/16);
  constexpr DbiEntryStorage kStorage{.persistent_base = 26, .entry_temp_base = 28};

  std::string error;
  const auto prologue = build_dbi_entry_prologue(desc, kArch, kStorage, &error);
  ASSERT_TRUE(prologue.has_value()) << error;

  const auto payload_result =
      build_s_load_dwordx2(kStorage.persistent_base, 0, prologue->payload_byte_offset, kArch);
  ASSERT_TRUE(payload_result.succeeded());
  const auto payload = payload_result.value();
  const auto original_result = build_s_load_dwordx2(
      kStorage.entry_temp_base, 0, prologue->original_kernarg_pointer_offset, kArch);
  ASSERT_TRUE(original_result.succeeded());
  const auto original = original_result.value();
  const auto wait = build_wait_scalar_loads_complete(kArch);
  ASSERT_TRUE(wait.succeeded());
  constexpr util::FailureOr<uint32_t> restore_low =
      build_s_mov_b32(0, kStorage.entry_temp_base, kArch);
  static_assert(restore_low.succeeded());
  constexpr util::FailureOr<uint32_t> restore_high =
      build_s_mov_b32(1, static_cast<uint16_t>(kStorage.entry_temp_base + 1), kArch);
  static_assert(restore_high.succeeded());
  const std::vector<uint32_t> expected{
      payload[0],   payload[1],          original[0],          original[1],
      wait.value(), restore_low.value(), restore_high.value(),
  };
  EXPECT_EQ(prologue->words, expected);
}

// Every other test here, and every fixture the simulator suites build, puts the
// kernarg pair at s[0:1]. At slot 0 the SMEM SBASE field's halving is the
// identity and base+1 is trivially 1, so a regression that dropped the halving,
// applied it twice, or confused the slot with a register index would be
// invisible. One descriptor with an earlier user-SGPR property closes that.
TEST(BuildDbiEntryPrologue, AddressesThroughTheKernargPairWhereverTheAbiPutsIt) {
  const KD desc = kernarg_descriptor_at_slot(2);
  constexpr DbiEntryStorage kStorage{.persistent_base = 26, .entry_temp_base = 28};

  std::string error;
  const auto prologue = build_dbi_entry_prologue(desc, kArch, kStorage, &error);
  ASSERT_TRUE(prologue.has_value()) << error;

  const auto payload_result = build_s_load_dwordx2(kStorage.persistent_base, /*sbase=*/2,
                                                   prologue->payload_byte_offset, kArch);
  ASSERT_TRUE(payload_result.succeeded());
  const auto payload = payload_result.value();
  const auto original_result = build_s_load_dwordx2(
      kStorage.entry_temp_base, /*sbase=*/2, prologue->original_kernarg_pointer_offset, kArch);
  ASSERT_TRUE(original_result.succeeded());
  const auto original = original_result.value();
  const auto wait = build_wait_scalar_loads_complete(kArch);
  ASSERT_TRUE(wait.succeeded());
  constexpr util::FailureOr<uint32_t> restore_low =
      build_s_mov_b32(2, kStorage.entry_temp_base, kArch);
  static_assert(restore_low.succeeded());
  constexpr util::FailureOr<uint32_t> restore_high =
      build_s_mov_b32(3, static_cast<uint16_t>(kStorage.entry_temp_base + 1), kArch);
  static_assert(restore_high.succeeded());
  const std::vector<uint32_t> expected{
      payload[0],   payload[1],          original[0],          original[1],
      wait.value(), restore_low.value(), restore_high.value(),
  };
  EXPECT_EQ(prologue->words, expected);
}

// The two offsets must differ, and the payload must sit past the copied kernarg
// prefix. Equal offsets would load the same pointer twice and leave the payload
// unread; a payload inside the prefix would alias a guest kernarg.
TEST(BuildDbiEntryPrologue, PlacesThePayloadPastTheCopiedKernargPrefix) {
  constexpr uint32_t kKernargSize = 24;
  const auto prologue = build_dbi_entry_prologue(kernarg_descriptor(kKernargSize), kArch,
                                                 {.persistent_base = 26, .entry_temp_base = 28});
  ASSERT_TRUE(prologue.has_value());
  EXPECT_GE(prologue->original_kernarg_pointer_offset, kKernargSize);
  EXPECT_GT(prologue->payload_byte_offset, prologue->original_kernarg_pointer_offset);
  EXPECT_EQ(prologue->payload_byte_offset % kDbiEntryPayloadLayout.alignment, 0u);
}

// The reported offsets are read out of the emitted words, not from a second call
// to the layout helper, so a consumer re-deriving the layout is checking the
// prologue rather than the helper against itself.
TEST(BuildDbiEntryPrologue, ReportsTheOffsetsItEncoded) {
  const auto prologue = build_dbi_entry_prologue(kernarg_descriptor(/*kernarg_size=*/16), kArch,
                                                 {.persistent_base = 26, .entry_temp_base = 28});
  ASSERT_TRUE(prologue.has_value());
  ASSERT_GE(prologue->words.size(), 4u);

  auto decoder = Decoder::create(kArch);
  ASSERT_NE(decoder, nullptr);
  const auto offset_of = [&](size_t word_index) {
    std::array<rj_code_binary_inst_t, 2> words{prologue->words[word_index],
                                               prologue->words[word_index + 1]};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    EXPECT_NE(inst, nullptr);
    return inst == nullptr ? -1 : inst->src_operand(1)->encoding_value();
  };
  EXPECT_EQ(offset_of(0), static_cast<int>(prologue->payload_byte_offset));
  EXPECT_EQ(offset_of(2), static_cast<int>(prologue->original_kernarg_pointer_offset));
}

TEST(BuildDbiEntryPrologue, FailsClosedWithoutAKernargSegmentPointer) {
  std::string error;
  const auto prologue =
      build_dbi_entry_prologue(descriptor(/*user_sgpr_count=*/0), kArch,
                               {.persistent_base = 26, .entry_temp_base = 28}, &error);
  EXPECT_FALSE(prologue.has_value());
  EXPECT_FALSE(error.empty());
}

// Naming one pair twice makes the second load overwrite the payload pointer with
// the guest's. The value-initialized case is also caught by the kernarg-overlap
// check; the second case needs this check specifically.
TEST(BuildDbiEntryPrologue, FailsClosedOnStoragePairsThatAreNotOneRun) {
  const KD desc = kernarg_descriptor();
  std::string error;
  EXPECT_FALSE(build_dbi_entry_prologue(desc, kArch, DbiEntryStorage{}, &error).has_value());
  EXPECT_FALSE(error.empty());

  // Same pair named twice, clear of the kernarg pair, so only the run check can
  // reject it.
  EXPECT_FALSE(build_dbi_entry_prologue(desc, kArch, {.persistent_base = 26, .entry_temp_base = 26})
                   .has_value());
  // Right registers, wrong order.
  EXPECT_FALSE(build_dbi_entry_prologue(desc, kArch, {.persistent_base = 28, .entry_temp_base = 26})
                   .has_value());
  // Contiguous but not adjacent.
  EXPECT_FALSE(build_dbi_entry_prologue(desc, kArch, {.persistent_base = 26, .entry_temp_base = 30})
                   .has_value());
}

// Storage overlapping the kernarg pair would have the restore overwrite the
// payload pointer, or a load corrupt its own address.
TEST(BuildDbiEntryPrologue, FailsClosedOnStorageOverlappingTheKernargPair) {
  std::string error;
  // s[0:3] covers the kernarg pair at s[0:1] with its persistent half.
  EXPECT_FALSE(build_dbi_entry_prologue(kernarg_descriptor(), kArch,
                                        {.persistent_base = 0, .entry_temp_base = 2}, &error)
                   .has_value());
  EXPECT_FALSE(error.empty());
  // A kernarg pair inside the run's temp half is equally fatal, and is what a
  // per-pair check on the persistent half alone would miss.
  EXPECT_FALSE(build_dbi_entry_prologue(kernarg_descriptor_at_slot(2), kArch,
                                        {.persistent_base = 0, .entry_temp_base = 2})
                   .has_value());
}

// Not reachable from plan_dbi_entry_storage, which bounds the run. This guards
// the hand-built path.
TEST(BuildDbiEntryPrologue, FailsClosedOnStoragePastTheSdataField) {
  std::string error;
  EXPECT_FALSE(build_dbi_entry_prologue(
                   kernarg_descriptor(), kArch,
                   {.persistent_base = kMaxSmemSdata + 1, .entry_temp_base = kMaxSmemSdata + 3},
                   &error)
                   .has_value());
  EXPECT_FALSE(error.empty());
}

TEST(BuildDbiEntryPrologue, FailsClosedOnAKernargSizeThatOverflowsTheWrapper) {
  std::string error;
  EXPECT_FALSE(build_dbi_entry_prologue(kernarg_descriptor(0xFFFFFFF8u), kArch,
                                        {.persistent_base = 26, .entry_temp_base = 28}, &error)
                   .has_value());
  EXPECT_FALSE(error.empty());
}

TEST(BuildDbiEntryPrologue, UnsupportedArchReturnsNoPrologueAndReportsTheError) {
  for (const auto arch :
       {rocjitsu::IsaFamily::Rv32i, rocjitsu::IsaFamily::Rv64i, rocjitsu::IsaFamily::Invalid}) {
    std::string error;
    const auto prologue = build_dbi_entry_prologue(
        kernarg_descriptor(), arch, {.persistent_base = 26, .entry_temp_base = 28}, &error);
    EXPECT_FALSE(prologue.has_value());
    EXPECT_EQ(error, "unsupported target architecture for the SMEM offset range");
  }
}

TEST(BuildDbiEntryPrologue, FailsClosedOnAnOddStoragePair) {
  std::string error;
  EXPECT_FALSE(build_dbi_entry_prologue(kernarg_descriptor(), kArch,
                                        {.persistent_base = 27, .entry_temp_base = 29}, &error)
                   .has_value());
  EXPECT_FALSE(error.empty());
}

// A kernel with more kernarg bytes than the SMEM immediate can reach pushes the
// payload out of range. The field is signed, so the limit is one bit below the
// field width.
TEST(BuildDbiEntryPrologue, FailsClosedOnAWrapperPastTheSmemImmediateRange) {
  std::string error;
  const auto offset_max = max_smem_byte_offset(kArch);
  ASSERT_TRUE(offset_max.succeeded());
  const auto prologue =
      build_dbi_entry_prologue(kernarg_descriptor(offset_max.value()), kArch,
                               {.persistent_base = 26, .entry_temp_base = 28}, &error);
  EXPECT_FALSE(prologue.has_value());
  EXPECT_FALSE(error.empty());
}

// The composed planner hands back storage choice and words in one answer.
TEST(PlanDbiEntryPrologue, ReturnsTheStorageAndTheWordsItEncoded) {
  const auto words = kernel_naming_sgpr(4);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  std::string error;
  const auto plan =
      plan_dbi_entry_prologue(kernel.scope(), kernarg_descriptor(/*kernarg_size=*/16), kArch,
                              /*kernel_sgpr_count=*/32, link_pair(), &error);
  ASSERT_TRUE(plan.has_value()) << error;

  // Floor 5 (the kernel's s4) aligns to 6, and the run is contiguous.
  EXPECT_EQ(plan->storage.persistent_base, 6u);
  EXPECT_EQ(plan->storage.entry_temp_base, 8u);

  // The words are build_dbi_entry_prologue's, not a second encoding of them.
  const auto direct = build_dbi_entry_prologue(kernarg_descriptor(/*kernarg_size=*/16), kArch,
                                               plan->storage, &error);
  ASSERT_TRUE(direct.has_value()) << error;
  EXPECT_EQ(plan->prologue.words, direct->words);
  EXPECT_EQ(plan->prologue.payload_byte_offset, direct->payload_byte_offset);
  EXPECT_EQ(plan->prologue.original_kernarg_pointer_offset,
            direct->original_kernarg_pointer_offset);
}

KD gfx1250_preload_descriptor(uint32_t length = 26, uint32_t offset = 0) {
  KD desc = kernarg_descriptor();
  RJ_AMDHSA_BITS_SET(desc.kernel_code_properties, kd::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32,
                     1);
  set_kernel_descriptor_user_sgpr_count(rocjitsu::IsaFamily::Cdna5, desc, 2 + length);
  RJ_AMDHSA_BITS_SET(desc.kernarg_preload, kd::KERNARG_PRELOAD_SPEC_LENGTH, length);
  RJ_AMDHSA_BITS_SET(desc.kernarg_preload, kd::KERNARG_PRELOAD_SPEC_OFFSET, offset);
  desc.compute_pgm_rsrc2 |= kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X |
                            kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y |
                            kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Z;
  return desc;
}

TEST(BuildDbiEntryPrologue, Gfx1250RestoresExactly26OriginalPreloadWordsBeforeSnapshots) {
  constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna5;
  // Start at byte 72 so the last load ends exactly at the 176-byte extent.
  const KD desc = gfx1250_preload_descriptor(26, 18);
  const KD original = desc;
  std::string error;
  const std::optional<DbiEntryPrologue> prologue = build_dbi_entry_prologue(
      desc, arch, {.persistent_base = 92, .entry_temp_base = 94}, &error, 176);
  ASSERT_TRUE(prologue) << error;
  EXPECT_EQ(prologue->prepared_user_sgpr_count, 2u);
  ASSERT_EQ(prologue->words.size(), 34u);
  const std::unique_ptr<Decoder> decoder = Decoder::create(arch);
  ASSERT_NE(decoder, nullptr);
  for (size_t index = 0; index < 13; ++index) {
    const DecodeResult decoded = decoder->decode_window(
        std::span<const uint32_t>(prologue->words).subspan(7 + 2 * index, 2));
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value()->mnemonic(), "s_load_b64");
    const std::optional<RegisterRef> destination =
        decoded.value()->dst_operand(0)->to_register_ref();
    const std::optional<RegisterRef> address = decoded.value()->src_operand(0)->to_register_ref();
    ASSERT_TRUE(destination);
    ASSERT_TRUE(address);
    EXPECT_EQ(destination->cls, RegClass::SGPR);
    EXPECT_EQ(destination->index, 2 + 2 * index);
    EXPECT_EQ(destination->width, 2u);
    EXPECT_EQ(address->cls, RegClass::SGPR);
    EXPECT_EQ(address->index, 0u);
    EXPECT_EQ(address->width, 2u);
    EXPECT_EQ(decoded.value()->src_operand(1)->encoding_value(), 72 + 8 * index);
  }
  const util::FailureOr<uint32_t> wait = build_wait_scalar_loads_complete(arch);
  ASSERT_TRUE(wait.succeeded());
  EXPECT_EQ(prologue->words.back(), wait.value());
  EXPECT_EQ(std::memcmp(&desc, &original, sizeof(desc)), 0);
  EXPECT_FALSE(build_dbi_entry_prologue(desc, arch, {.persistent_base = 24, .entry_temp_base = 26},
                                        &error, 176));
  EXPECT_NE(error.find("overlaps"), std::string::npos);
}

TEST(PlanDbiKernargPreload, BoundedWindowsAndInputProtocolAreRequired) {
  constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna5;
  std::string error;
  EXPECT_TRUE(plan_dbi_kernarg_preload(gfx1250_preload_descriptor(30, 14), arch, 176, &error));
  EXPECT_TRUE(plan_dbi_kernarg_preload(gfx1250_preload_descriptor(26, 18), arch, 176, &error));
  for (const uint32_t variant : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u}) {
    SCOPED_TRACE(variant);
    KD desc = gfx1250_preload_descriptor();
    rocjitsu::IsaFamily target = arch;
    if (variant == 0)
      desc = gfx1250_preload_descriptor(25);
    if (variant == 1)
      desc = gfx1250_preload_descriptor(32);
    if (variant == 2)
      desc = gfx1250_preload_descriptor(26, 19);
    if (variant == 3)
      set_kernel_descriptor_user_sgpr_count(arch, desc, 27);
    if (variant == 4)
      desc.kernel_code_properties |= kd::KERNEL_CODE_PROPERTY_ENABLE_SGPR_DISPATCH_PTR;
    if (variant == 5)
      desc.compute_pgm_rsrc2 |= kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO;
    if (variant == 6)
      desc.private_segment_fixed_size = 4;
    if (variant == 7)
      desc.compute_pgm_rsrc2 |= kd::COMPUTE_PGM_RSRC2_ENABLE_PRIVATE_SEGMENT;
    if (variant == 8)
      RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc2, kd::COMPUTE_PGM_RSRC2_ENABLE_VGPR_WORKITEM_ID, 1);
    if (variant == 9)
      target = rocjitsu::IsaFamily::Cdna4;
    EXPECT_FALSE(plan_dbi_kernarg_preload(desc, target, 176, &error));
    EXPECT_FALSE(error.empty());
  }
}

TEST(BuildDbiEntryPrologue, ExplicitEffectiveSizeLeavesUnspecifiedDescriptorIntact) {
  const KD unspecified = kernarg_descriptor();
  const DbiEntryStorage storage = {.persistent_base = 26, .entry_temp_base = 28};
  std::string error;
  const std::optional<DbiEntryPrologue> effective =
      build_dbi_entry_prologue(unspecified, kArch, storage, &error, 20);
  ASSERT_TRUE(effective) << error;
  const std::optional<DbiEntryPrologue> explicit_size =
      build_dbi_entry_prologue(kernarg_descriptor(20), kArch, storage, &error);
  ASSERT_TRUE(explicit_size) << error;
  EXPECT_EQ(effective->words, explicit_size->words);
  EXPECT_EQ(effective->payload_byte_offset, explicit_size->payload_byte_offset);
  EXPECT_EQ(effective->original_kernarg_pointer_offset,
            explicit_size->original_kernarg_pointer_offset);
  EXPECT_EQ(effective->original_kernarg_size, 20u);
  EXPECT_EQ(unspecified.kernarg_size, 0u);
  EXPECT_FALSE(build_dbi_entry_prologue(kernarg_descriptor(12), kArch, storage, &error, 20));
  EXPECT_NE(error.find("disagrees"), std::string::npos);
}

// A preloading kernel has a second hardware entry 256 bytes past the
// descriptor's, which a prologue at the descriptor entry would not cover.
TEST(PlanDbiEntryPrologue, FailsClosedOnAKernargPreloadingKernel) {
  const auto words = kernel_naming_sgpr(4);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  KD desc = kernarg_descriptor(/*kernarg_size=*/16);
  RJ_AMDHSA_BITS_SET(desc.kernarg_preload, kd::KERNARG_PRELOAD_SPEC_LENGTH, 1);

  std::string error;
  const auto plan = plan_dbi_entry_prologue(kernel.scope(), desc, kArch,
                                            /*kernel_sgpr_count=*/32, link_pair(), &error);
  EXPECT_FALSE(plan.has_value());
  EXPECT_NE(error.find("preloads"), std::string::npos) << error;
}

// The reserved set reaches storage selection rather than being dropped on the
// way through. Without it the run would start at s6.
TEST(PlanDbiEntryPrologue, StepsPastTheReservedRegisters) {
  const auto words = kernel_naming_sgpr(4);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  RegisterSet reserved = link_pair();
  reserved.expand({RegClass::SGPR, 6, 4});

  std::string error;
  const auto plan =
      plan_dbi_entry_prologue(kernel.scope(), kernarg_descriptor(/*kernarg_size=*/16), kArch,
                              /*kernel_sgpr_count=*/32, reserved, &error);
  ASSERT_TRUE(plan.has_value()) << error;
  EXPECT_EQ(plan->storage.persistent_base, 10u);
  EXPECT_EQ(plan->storage.entry_temp_base, 12u);
}

// Either composed step failing fails the planner, not a partially-filled plan.
TEST(PlanDbiEntryPrologue, PropagatesStorageAndWordFailures) {
  const auto words = kernel_naming_sgpr(4);
  ASSERT_TRUE(words.succeeded());
  const Kernel kernel(words.value());
  std::string error;

  // No room for the run inside the allocation.
  EXPECT_FALSE(plan_dbi_entry_prologue(kernel.scope(), kernarg_descriptor(), kArch,
                                       /*kernel_sgpr_count=*/6, link_pair(), &error)
                   .has_value());
  EXPECT_FALSE(error.empty());

  // Storage is available, but the descriptor has no kernarg pointer to load through.
  error.clear();
  EXPECT_FALSE(plan_dbi_entry_prologue(kernel.scope(), descriptor(/*user_sgpr_count=*/2), kArch,
                                       /*kernel_sgpr_count=*/32, link_pair(), &error)
                   .has_value());
  EXPECT_FALSE(error.empty());
}

TEST(PlanDbiEntryBranch, IncludesTheWordIndexAndResetsTheErrorOnSuccess) {
  EntryPrologueErrorCode error = EntryPrologueErrorCode::UnsupportedControlTransferRange;
  const std::optional<int16_t> nearby = plan_dbi_entry_branch(0x100, 3, 0x114, &error);
  ASSERT_TRUE(nearby.has_value());
  EXPECT_EQ(*nearby, 1);
  EXPECT_EQ(error, EntryPrologueErrorCode::None);

  // The signed displacement limits apply after the architectural PC+4 bias.
  const std::optional<int16_t> forward = plan_dbi_entry_branch(0, 0, 131072, &error);
  ASSERT_TRUE(forward.has_value());
  EXPECT_EQ(*forward, std::numeric_limits<int16_t>::max());
  EXPECT_EQ(error, EntryPrologueErrorCode::None);
  const std::optional<int16_t> backward = plan_dbi_entry_branch(131068, 0, 0, &error);
  ASSERT_TRUE(backward.has_value());
  EXPECT_EQ(*backward, std::numeric_limits<int16_t>::min());
  EXPECT_EQ(error, EntryPrologueErrorCode::None);

  EXPECT_EQ(plan_dbi_entry_branch(0, 1, 8), 0);
}

TEST(PlanDbiEntryBranch, ClassifiesOnlyValidOutOfReachDisplacementsAsCapacity) {
  EntryPrologueErrorCode error = EntryPrologueErrorCode::None;
  EXPECT_FALSE(plan_dbi_entry_branch(0, 0, 131076, &error).has_value());
  EXPECT_EQ(error, EntryPrologueErrorCode::UnsupportedControlTransferRange);
  error = EntryPrologueErrorCode::None;
  EXPECT_FALSE(plan_dbi_entry_branch(131072, 0, 0, &error).has_value());
  EXPECT_EQ(error, EntryPrologueErrorCode::UnsupportedControlTransferRange);
}

TEST(PlanDbiEntryBranch, KeepsMalformedCoordinatesAndOverflowDistinctFromCapacity) {
  struct Coordinates {
    uint64_t stub_offset;
    std::size_t word_index;
    uint64_t target;
  };
  constexpr uint64_t kMaxUnsigned = std::numeric_limits<uint64_t>::max();
  constexpr uint64_t kMaxSigned = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  const std::array<Coordinates, 8> malformed = {{
      {.stub_offset = 1, .word_index = 0, .target = 4},
      {.stub_offset = 0, .word_index = 0, .target = 1},
      {.stub_offset = kMaxUnsigned - 3, .word_index = 0, .target = 0},
      {.stub_offset = 0, .word_index = 0, .target = kMaxUnsigned - 3},
      {.stub_offset = kMaxSigned - 3, .word_index = 0, .target = 0},
      {.stub_offset = kMaxSigned - 7, .word_index = 1, .target = 0},
      {.stub_offset = 4, .word_index = std::numeric_limits<std::size_t>::max(), .target = 0},
      {.stub_offset = 4,
       .word_index = std::numeric_limits<std::size_t>::max() / 4 + 1,
       .target = 0},
  }};
  for (const Coordinates &coordinates : malformed) {
    SCOPED_TRACE(coordinates.stub_offset);
    SCOPED_TRACE(coordinates.word_index);
    SCOPED_TRACE(coordinates.target);
    EntryPrologueErrorCode error = EntryPrologueErrorCode::UnsupportedControlTransferRange;
    EXPECT_FALSE(plan_dbi_entry_branch(coordinates.stub_offset, coordinates.word_index,
                                       coordinates.target, &error)
                     .has_value());
    EXPECT_EQ(error, EntryPrologueErrorCode::InvalidPlan);
  }
}

} // namespace
} // namespace rocjitsu
