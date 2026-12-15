// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/lds_banks/bank_model.h"

#include <gtest/gtest.h>

#include <functional>
#include <vector>

namespace rocjitsu::plugins::lds_banks {
namespace {

using AddressFn = std::function<uint64_t(uint32_t)>;

class Issue {
public:
  Issue(std::string_view mnemonic, bool is_load, uint32_t wave, uint32_t bytes,
        const AddressFn &address) {
    for (uint32_t lane = 0; lane < wave; ++lane)
      addresses.push_back(address(lane));
    ds.mnemonic = mnemonic;
    ds.is_load = is_load;
    ds.wave_size = wave;
    ds.lane_mask = wave == 64 ? ~0ull : (1ull << wave) - 1;
    ds.bytes_per_lane = bytes;
    ds.addresses = addresses;
  }

  void set_secondary(const AddressFn &address) {
    secondary.clear();
    for (uint32_t lane = 0; lane < ds.wave_size; ++lane)
      secondary.push_back(address(lane));
    ds.secondary_addresses = secondary;
    ds.secondary_lane_mask = ds.lane_mask;
  }

  std::vector<uint64_t> addresses;
  std::vector<uint64_t> secondary;
  DsIssue ds;
};

IssueCost cost950(std::string_view mnemonic, bool is_load, uint32_t bytes,
                  const AddressFn &address) {
  const Issue issue(mnemonic, is_load, 64, bytes, address);
  return issue_cost(Target::Gfx950, issue.ds);
}

IssueCost cost1250(std::string_view mnemonic, bool is_load, uint32_t bytes,
                   const AddressFn &address) {
  const Issue issue(mnemonic, is_load, 32, bytes, address);
  return issue_cost(Target::Gfx1250, issue.ds);
}

IssueCost atomic1250(std::string_view mnemonic, AtomicKind kind, uint32_t bytes,
                     const AddressFn &address, uint64_t lane_mask = 0xffffffff) {
  Issue issue(mnemonic, false, 32, bytes, address);
  issue.ds.atomic = kind;
  issue.ds.lane_mask = lane_mask;
  return issue_cost(Target::Gfx1250, issue.ds);
}

/// @brief Lanes `first` and `second` access dwords `dwords_apart` apart; every
///        other lane accesses one shared address in other banks.
AddressFn pair(uint32_t first, uint32_t second, uint32_t dwords_apart, uint64_t offset = 0) {
  return [=](uint32_t lane) -> uint64_t {
    if (lane == first)
      return offset;
    if (lane == second)
      return offset + 4 * dwords_apart;
    return offset + 4 * 528;
  };
}

TEST(LdsBankModel, Gfx950ReadB32Linear) {
  const auto cost = cost950("ds_read_b32", true, 4, [](uint32_t lane) { return 4 * lane; });
  EXPECT_EQ(cost.phases, 2u);
  EXPECT_EQ(cost.cycles, 2u);
  EXPECT_EQ(cost.extra_cycles(), 0u);
  EXPECT_FALSE(cost.inferred);
}

TEST(LdsBankModel, Gfx950ReadB32Broadcast) {
  const auto cost = cost950("ds_read_b32", true, 4, [](uint32_t) { return 256; });
  EXPECT_EQ(cost.extra_cycles(), 0u);
}

TEST(LdsBankModel, Gfx950ReadB32Period32) {
  // Lanes 32 dwords apart share a residue modulo the 32-dword period.
  const auto cost = cost950("ds_read_b32", true, 4, [](uint32_t lane) { return 128 * lane; });
  EXPECT_EQ(cost.cycles, 64u);
  EXPECT_EQ(cost.extra_cycles(), 62u);
  EXPECT_EQ(cost.example.extra_cycles, 31u);
  EXPECT_EQ(cost.example.lane_count, static_cast<uint32_t>(ConflictExample::kMaxLanes));
}

TEST(LdsBankModel, Gfx950SameDwordDifferentBytes) {
  const auto cost = cost950("ds_read_u16", true, 2, [](uint32_t lane) { return 2 * (lane % 2); });
  EXPECT_EQ(cost.extra_cycles(), 0u);
}

TEST(LdsBankModel, Gfx950ReadB128Phases) {
  const uint32_t phase_of_lane0[] = {1, 2, 3, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 26, 27};
  for (uint32_t lane : phase_of_lane0)
    EXPECT_EQ(cost950("ds_read_b128", true, 16, pair(0, lane, 64)).extra_cycles(), 1u)
        << "lane " << lane;
  for (uint32_t lane : {4u, 8u, 16u, 28u, 32u, 44u})
    EXPECT_EQ(cost950("ds_read_b128", true, 16, pair(0, lane, 64)).extra_cycles(), 0u)
        << "lane " << lane;
  // The period is 64 dwords: 32 apart is a different bank.
  EXPECT_EQ(cost950("ds_read_b128", true, 16, pair(0, 12, 32)).extra_cycles(), 0u);
}

TEST(LdsBankModel, Gfx950ReadB64Period) {
  EXPECT_EQ(cost950("ds_read_b64", true, 8, pair(0, 31, 64)).extra_cycles(), 1u);
  EXPECT_EQ(cost950("ds_read_b64", true, 8, pair(0, 31, 32)).extra_cycles(), 0u);
  EXPECT_EQ(cost950("ds_read_b64", true, 8, pair(0, 32, 64)).extra_cycles(), 0u);
}

TEST(LdsBankModel, Gfx950WriteB64Phases) {
  EXPECT_EQ(cost950("ds_write_b64", false, 8, pair(16, 31, 32)).extra_cycles(), 1u);
  EXPECT_EQ(cost950("ds_write_b64", false, 8, pair(15, 16, 32)).extra_cycles(), 0u);
}

TEST(LdsBankModel, Gfx950Linear128) {
  EXPECT_EQ(
      cost950("ds_read_b128", true, 16, [](uint32_t lane) { return 16 * lane; }).extra_cycles(),
      0u);
  const auto write = cost950("ds_write_b128", false, 16, [](uint32_t lane) { return 16 * lane; });
  EXPECT_EQ(write.phases, 8u);
  EXPECT_EQ(write.extra_cycles(), 0u);
}

TEST(LdsBankModel, Gfx950Read2) {
  Issue issue("ds_read2_b32", true, 64, 4, [](uint32_t lane) { return 4 * lane; });
  issue.set_secondary([](uint32_t lane) { return 4 * lane + 128; });
  const auto cost = issue_cost(Target::Gfx950, issue.ds);
  EXPECT_EQ(cost.ideal_cycles, 4u);
  EXPECT_EQ(cost.extra_cycles(), 0u);
}

// The SQ_LDS_BANK_CONFLICT counter is zero when lanes collide only across the
// two address sets.
TEST(LdsBankModel, Gfx950Read2SetsAreSeparatePasses) {
  Issue issue("ds_read2_b32", true, 64, 4, [](uint32_t lane) { return 4 * lane; });
  issue.set_secondary([](uint32_t lane) { return 4 * lane + 4 * 32 * 3; });
  EXPECT_EQ(issue_cost(Target::Gfx950, issue.ds).extra_cycles(), 0u);
  issue.secondary[1] = issue.secondary[0] + 4 * 32;
  EXPECT_EQ(issue_cost(Target::Gfx950, issue.ds).extra_cycles(), 1u);
}

TEST(LdsBankModel, Gfx950UnknownOpcodeIsInferred) {
  const auto cost = cost950("ds_read_b64_tr_b8", true, 8, [](uint32_t lane) { return 8 * lane; });
  EXPECT_TRUE(cost.inferred);
  EXPECT_EQ(cost.extra_cycles(), 0u);
}

TEST(LdsBankModel, Gfx950Misaligned) {
  EXPECT_TRUE(
      cost950("ds_read_b64", true, 8, [](uint32_t lane) { return 8 * lane + 4; }).misaligned);
}

TEST(LdsBankModel, Gfx1250LoadB32) {
  EXPECT_EQ(cost1250("ds_load_b32", true, 4, [](uint32_t lane) { return 8 * lane; }).extra_cycles(),
            0u);
  EXPECT_EQ(
      cost1250("ds_load_b32", true, 4, [](uint32_t lane) { return 256 * lane; }).extra_cycles(),
      31u);
  // One phase of 32 lanes and 64 banks: 32 dwords apart is a different bank.
  EXPECT_EQ(cost1250("ds_load_b32", true, 4, pair(0, 31, 64)).extra_cycles(), 1u);
  EXPECT_EQ(cost1250("ds_load_b32", true, 4, pair(0, 31, 32)).extra_cycles(), 0u);
}

TEST(LdsBankModel, Gfx1250LoadB128) {
  const auto linear = cost1250("ds_load_b128", true, 16, [](uint32_t lane) { return 16 * lane; });
  EXPECT_EQ(linear.phases, 2u);
  EXPECT_EQ(linear.extra_cycles(), 0u);
  const auto strided = cost1250("ds_load_b128", true, 16, [](uint32_t lane) { return 256 * lane; });
  EXPECT_EQ(strided.extra_cycles(), 30u);
  const auto align4 =
      cost1250("ds_load_b128", true, 16, [](uint32_t lane) { return 16 * lane + 4; });
  EXPECT_EQ(align4.phases, 4u);
  EXPECT_FALSE(align4.inferred);
  const auto align2 =
      cost1250("ds_load_b128", true, 16, [](uint32_t lane) { return 16 * lane + 2; });
  EXPECT_EQ(align2.phases, 16u);
  EXPECT_FALSE(align2.inferred);
}

TEST(LdsBankModel, Gfx1250LoadB96) {
  const auto align16 = cost1250("ds_load_b96", true, 12, [](uint32_t lane) { return 16 * lane; });
  EXPECT_EQ(align16.phases, 2u);
  // Below 16-byte alignment every lane moves one dword per cycle.
  for (uint64_t offset : {4u, 8u, 12u}) {
    const auto cost = cost1250("ds_load_b96", true, 12, pair(0, 5, 192, offset));
    EXPECT_EQ(cost.phases, 3u) << "offset " << offset;
    EXPECT_EQ(cost.extra_cycles(), 3u) << "offset " << offset;
    EXPECT_FALSE(cost.inferred) << "offset " << offset;
  }
  const auto align1 =
      cost1250("ds_load_b96", true, 12, [](uint32_t lane) { return 16 * lane + 1; });
  EXPECT_EQ(align1.phases, 16u);
  EXPECT_FALSE(align1.inferred);
}

TEST(LdsBankModel, Gfx1250StoreB96) {
  // Unlike loads, 96-bit stores below 16-byte alignment use phases of 8 lanes.
  const auto align12 = cost1250("ds_store_b96", false, 12, pair(0, 7, 192, 12));
  EXPECT_EQ(align12.extra_cycles(), 1u);
  EXPECT_FALSE(align12.inferred);
  EXPECT_EQ(cost1250("ds_store_b96", false, 12, pair(0, 8, 192, 12)).extra_cycles(), 0u);
}

TEST(LdsBankModel, Gfx1250UnmeasuredAlignmentIsInferred) {
  EXPECT_TRUE(
      cost1250("ds_store_b128", false, 16, [](uint32_t lane) { return 16 * lane + 2; }).inferred);
  EXPECT_TRUE(
      cost1250("ds_store_b128", false, 16, [](uint32_t lane) { return 16 * lane + 8; }).inferred);
  EXPECT_FALSE(
      cost1250("ds_store_b128", false, 16, [](uint32_t lane) { return 16 * lane + 4; }).inferred);
}

TEST(LdsBankModel, Gfx1250Transpose) {
  EXPECT_FALSE(
      cost1250("ds_load_tr16_b128", true, 16, [](uint32_t lane) { return 16 * lane; }).inferred);
  EXPECT_FALSE(
      cost1250("ds_load_tr8_b64", true, 8, [](uint32_t lane) { return 8 * lane; }).inferred);
  EXPECT_TRUE(
      cost1250("ds_load_tr4_b64", true, 8, [](uint32_t lane) { return 8 * lane; }).inferred);
}

TEST(LdsBankModel, Gfx1250TwoAddressSetsAreSeparatePasses) {
  Issue issue("ds_load_2addr_b32", true, 32, 4, pair(0, 31, 64));
  issue.set_secondary([&](uint32_t lane) { return issue.addresses[lane] + 4; });
  const auto both = issue_cost(Target::Gfx1250, issue.ds);
  EXPECT_EQ(both.extra_cycles(), 2u);
  EXPECT_FALSE(both.inferred);
  // Lane 31's second element lands in lane 0's first bank only across sets.
  Issue cross("ds_load_2addr_b32", true, 32, 4, pair(0, 31, 63));
  cross.set_secondary([&](uint32_t lane) { return cross.addresses[lane] + 4; });
  EXPECT_EQ(issue_cost(Target::Gfx1250, cross.ds).extra_cycles(), 0u);
}

TEST(LdsBankModel, Gfx1250Atomics) {
  const auto linear = [](uint32_t lane) -> uint64_t { return 4 * lane; };
  const auto add_u32 = atomic1250("ds_add_u32", AtomicKind::Integer, 4, linear);
  EXPECT_EQ(add_u32.phases, 1u);
  EXPECT_FALSE(add_u32.inferred);
  const auto add_f32 = atomic1250("ds_add_f32", AtomicKind::Float, 4, linear);
  EXPECT_EQ(add_f32.phases, 2u);
  EXPECT_FALSE(add_f32.inferred);
  const auto add_u64 =
      atomic1250("ds_add_u64", AtomicKind::Integer, 8, [](uint32_t lane) { return 8 * lane; });
  EXPECT_EQ(add_u64.phases, 2u);
  EXPECT_FALSE(add_u64.inferred);
  const auto min_u32 = atomic1250("ds_min_u32", AtomicKind::Integer, 4, linear);
  EXPECT_EQ(min_u32.phases, 1u);
  EXPECT_TRUE(min_u32.inferred);
  const auto cmpstore = atomic1250("ds_cmpstore_b32", AtomicKind::CompareSwap, 4, linear);
  EXPECT_EQ(cmpstore.phases, 2u);
  EXPECT_FALSE(cmpstore.inferred);
}

// Phases depend on the decoded operation, whatever the mnemonic's spelling.
TEST(LdsBankModel, Gfx1250AtomicKindFromOperation) {
  const auto pair_0_16 = [](uint32_t lane) -> uint64_t { return lane == 16 ? 256 : 0; };
  const uint64_t lanes = (1ull << 0) | (1ull << 16);
  EXPECT_EQ(atomic1250("ds_max_f32", AtomicKind::Float, 4, pair_0_16, lanes).extra_cycles(), 0u);
  EXPECT_EQ(atomic1250("ds_max_u32", AtomicKind::Integer, 4, pair_0_16, lanes).extra_cycles(), 1u);
}

// Measured on gfx1250 by timing 256 copies of the instruction in each of 16
// wave32s: with M the larger of the lane counts at even and at odd dwords,
// cycles are M from 10 lanes up; bank collisions within one parity add nothing.
TEST(LdsBankModel, Gfx1250PackedHalfAtomics) {
  for (std::string_view mnemonic : {"ds_pk_add_bf16", "ds_pk_add_f16"}) {
    const auto linear =
        atomic1250(mnemonic, AtomicKind::PackedHalf, 4, [](uint32_t lane) { return 4 * lane; });
    EXPECT_EQ(linear.cycles, 16u) << mnemonic;
    EXPECT_EQ(linear.extra_cycles(), 0u) << mnemonic;
    EXPECT_FALSE(linear.inferred) << mnemonic;
    // Lanes 0 to 7 in bank 0: 20 cycles.
    const auto hot8 = atomic1250(mnemonic, AtomicKind::PackedHalf, 4,
                                 [](uint32_t lane) { return lane < 8 ? 256 * lane : 4 * lane; });
    EXPECT_EQ(hot8.cycles, 20u) << mnemonic;
    EXPECT_EQ(hot8.extra_cycles(), 4u) << mnemonic;
    // Every lane at an even dword, each in its own bank: 32 cycles.
    EXPECT_EQ(
        atomic1250(mnemonic, AtomicKind::PackedHalf, 4, [](uint32_t lane) { return 8 * lane; })
            .cycles,
        32u)
        << mnemonic;
    // Lane 1 moved into lane 0's bank adds one cycle; lane 2 moved there adds none.
    EXPECT_EQ(atomic1250(mnemonic, AtomicKind::PackedHalf, 4,
                         [](uint32_t lane) { return lane == 1 ? 256 : 4 * lane; })
                  .extra_cycles(),
              1u)
        << mnemonic;
    EXPECT_EQ(atomic1250(mnemonic, AtomicKind::PackedHalf, 4,
                         [](uint32_t lane) { return lane == 2 ? 256 : 4 * lane; })
                  .extra_cycles(),
              0u)
        << mnemonic;
  }
  // Lanes 0 and 16 alone, both at even dwords of bank 0.
  const auto pair_0_16 = [](uint32_t lane) -> uint64_t { return lane == 16 ? 256 : 0; };
  EXPECT_EQ(
      atomic1250("ds_pk_add_bf16", AtomicKind::PackedHalf, 4, pair_0_16, (1ull << 0) | (1ull << 16))
          .extra_cycles(),
      0u);
  EXPECT_TRUE(atomic1250("ds_pk_add_rtn_bf16", AtomicKind::PackedHalf, 4, [](uint32_t lane) {
                return 4 * lane;
              }).inferred);
}

TEST(LdsBankModel, AtomicLanesOnOneDwordAreUnmodelled) {
  EXPECT_TRUE(atomic1250("ds_add_u32", AtomicKind::Integer, 4, [](uint32_t lane) {
                return lane < 2 ? 0 : 4 * lane;
              }).unmodelled);
  EXPECT_FALSE(atomic1250("ds_add_u32", AtomicKind::Integer, 4, [](uint32_t lane) {
                 return 4 * lane;
               }).unmodelled);
  EXPECT_FALSE(cost1250("ds_load_b32", true, 4, [](uint32_t) { return 0; }).unmodelled);
}

TEST(LdsBankModel, Gfx1250StoreB96At8Bytes) {
  const auto cost = cost1250("ds_store_b96", false, 12, pair(0, 8, 64, 8));
  EXPECT_EQ(cost.extra_cycles(), 0u);
  EXPECT_FALSE(cost.inferred);
  EXPECT_EQ(cost1250("ds_store_b96", false, 12, pair(0, 7, 64, 8)).extra_cycles(), 1u);
}

// Measured: a transposing load below its natural alignment takes the phases of
// the plain load of its size and alignment.
TEST(LdsBankModel, Gfx1250TransposeBelowNaturalAlignment) {
  const auto tr16_4 =
      cost1250("ds_load_tr16_b128", true, 16, [](uint32_t lane) { return 16 * lane + 4; });
  EXPECT_EQ(tr16_4.phases, 4u);
  EXPECT_FALSE(tr16_4.inferred);
  const auto tr8_4 =
      cost1250("ds_load_tr8_b64", true, 8, [](uint32_t lane) { return 8 * lane + 4; });
  EXPECT_EQ(tr8_4.phases, 2u);
  EXPECT_FALSE(tr8_4.inferred);
  EXPECT_TRUE(cost1250("ds_load_tr16_b128", true, 16, [](uint32_t lane) {
                return 16 * lane + 2;
              }).inferred);
}

TEST(LdsBankModel, SuppressedLanesAreNotCosted) {
  Issue issue("ds_read_b32", true, 64, 4, pair(0, 1, 32));
  EXPECT_EQ(issue_cost(Target::Gfx950, issue.ds).extra_cycles(), 1u);
  issue.ds.lane_mask &= ~2ull;
  EXPECT_EQ(issue_cost(Target::Gfx950, issue.ds).extra_cycles(), 0u);
  // Each address set has its own lanes.
  Issue dual("ds_read2_b32", true, 64, 4, [](uint32_t lane) { return 4 * lane; });
  dual.set_secondary([](uint32_t lane) { return lane == 1 ? 4 * 32 * 4 : 4 * lane + 4 * 32 * 3; });
  EXPECT_EQ(issue_cost(Target::Gfx950, dual.ds).extra_cycles(), 1u);
  dual.ds.secondary_lane_mask &= ~2ull;
  EXPECT_EQ(issue_cost(Target::Gfx950, dual.ds).extra_cycles(), 0u);
}

TEST(LdsBankModel, ClippedRequestIsInferred) {
  Issue issue("ds_load_b64", true, 32, 8, [](uint32_t lane) { return 8 * lane; });
  std::vector<uint32_t> retained(32, 8);
  retained[31] = 4;
  issue.ds.retained_bytes = retained;
  const auto cost = issue_cost(Target::Gfx1250, issue.ds);
  EXPECT_TRUE(cost.inferred);
  EXPECT_EQ(cost.extra_cycles(), 0u);
}

} // namespace
} // namespace rocjitsu::plugins::lds_banks
