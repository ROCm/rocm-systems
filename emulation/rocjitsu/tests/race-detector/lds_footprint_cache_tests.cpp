// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/race_detector/core/lds_footprint_cache.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace rocjitsu::plugins::race_detector;

namespace {

constexpr uint64_t kPc = 0x1000;

// Two waves of 64 lanes reading a row: lanes 0-31 at base + 4 * lane and
// lanes 32-63 at a second row 256 bytes later.
std::array<uint64_t, 64> rowAddresses(uint64_t base) {
  std::array<uint64_t, 64> addresses{};
  for (uint32_t lane = 0; lane < 64; ++lane) {
    addresses[lane] = base + 4 * (lane % 32) + (lane >= 32 ? 256 : 0);
  }
  return addresses;
}

IntervalSet footprintOf(const LdsFootprintCache::Access &access) {
  IntervalSet intervals;
  for (size_t set = 0; set < LdsFootprintCache::kMaxSets; ++set) {
    for (uint64_t lanes = access.lanes[set]; lanes; lanes &= lanes - 1) {
      const uint64_t address = access.addresses[set][std::countr_zero(lanes)];
      intervals.append(static_cast<int>(address), static_cast<int>(address + access.lane_bytes));
    }
  }
  intervals.finalize();
  return intervals;
}

std::vector<std::pair<int, int>> pairs(const IntervalSet &intervals) {
  std::vector<std::pair<int, int>> result;
  for (const Interval &interval : intervals) {
    result.emplace_back(interval.start, interval.end);
  }
  return result;
}

LdsFootprintCache::Access access(const std::array<uint64_t, 64> &first, uint64_t lanes,
                                 const std::array<uint64_t, 64> *second = nullptr,
                                 uint64_t secondLanes = 0) {
  LdsFootprintCache::Access result{kPc, 4, 64, {lanes, secondLanes}, {first, {}}};
  if (second) {
    result.addresses[1] = *second;
  }
  return result;
}

} // namespace

TEST(LdsFootprintCache, ReusesShapeAtShiftedBase) {
  LdsFootprintCache cache;
  const auto first = rowAddresses(1024);
  const auto stored = access(first, ~uint64_t{0});
  const uint64_t storedBase = *LdsFootprintCache::base(stored);
  EXPECT_EQ(cache.find(stored, storedBase), nullptr);
  cache.store(stored, storedBase, footprintOf(stored));

  const auto later = rowAddresses(3000);
  const auto shifted = access(later, ~uint64_t{0});
  const uint64_t base = *LdsFootprintCache::base(shifted);
  const auto *shape = cache.find(shifted, base);
  ASSERT_NE(shape, nullptr);
  EXPECT_EQ(base + shape->lowest(), 3000u);
  EXPECT_EQ(base + shape->highest(), 3000u + 256 + 31 * 4);
  IntervalSet reused;
  shape->appendTo(reused, base);
  reused.finalize();
  EXPECT_EQ(pairs(reused), pairs(footprintOf(shifted)));
}

TEST(LdsFootprintCache, MissesWhenOneLaneOffsetDiffers) {
  LdsFootprintCache cache;
  const auto first = rowAddresses(0);
  const auto stored = access(first, ~uint64_t{0});
  cache.store(stored, *LdsFootprintCache::base(stored), footprintOf(stored));

  auto changed = rowAddresses(512);
  changed[63] += 4;
  const auto other = access(changed, ~uint64_t{0});
  EXPECT_EQ(cache.find(other, *LdsFootprintCache::base(other)), nullptr);
}

TEST(LdsFootprintCache, MissesWhenActiveLanesOrSizeDiffer) {
  LdsFootprintCache cache;
  const auto addresses = rowAddresses(0);
  const auto stored = access(addresses, ~uint64_t{0});
  cache.store(stored, *LdsFootprintCache::base(stored), footprintOf(stored));

  const auto fewerLanes = access(addresses, ~uint64_t{0} >> 1);
  EXPECT_EQ(cache.find(fewerLanes, *LdsFootprintCache::base(fewerLanes)), nullptr);
  auto wider = stored;
  wider.lane_bytes = 8;
  EXPECT_EQ(cache.find(wider, *LdsFootprintCache::base(wider)), nullptr);
  auto otherPc = stored;
  otherPc.pc = kPc + 4;
  EXPECT_EQ(cache.find(otherPc, *LdsFootprintCache::base(otherPc)), nullptr);
}

// Inactive lanes can hold any address without affecting the match.
TEST(LdsFootprintCache, IgnoresInactiveLaneAddresses) {
  LdsFootprintCache cache;
  const uint64_t evenLanes = 0x5555555555555555ULL;
  const auto addresses = rowAddresses(64);
  const auto stored = access(addresses, evenLanes);
  cache.store(stored, *LdsFootprintCache::base(stored), footprintOf(stored));

  auto later = rowAddresses(640);
  for (uint32_t lane = 1; lane < 64; lane += 2) {
    later[lane] = 0xdead0000 + lane;
  }
  const auto shifted = access(later, evenLanes);
  const uint64_t base = *LdsFootprintCache::base(shifted);
  const auto *shape = cache.find(shifted, base);
  ASSERT_NE(shape, nullptr);
  IntervalSet reused;
  shape->appendTo(reused, base);
  reused.finalize();
  EXPECT_EQ(pairs(reused), pairs(footprintOf(shifted)));
}

// The second address set of a DS_*2 instruction is compared against the same base.
TEST(LdsFootprintCache, MatchesBothAddressSetsAgainstOneBase) {
  LdsFootprintCache cache;
  const auto first = rowAddresses(0);
  const auto second = rowAddresses(2048);
  const auto stored = access(first, ~uint64_t{0}, &second, ~uint64_t{0});
  cache.store(stored, *LdsFootprintCache::base(stored), footprintOf(stored));

  const auto laterFirst = rowAddresses(100);
  const auto laterSecond = rowAddresses(2148);
  const auto shifted = access(laterFirst, ~uint64_t{0}, &laterSecond, ~uint64_t{0});
  const uint64_t base = *LdsFootprintCache::base(shifted);
  const auto *shape = cache.find(shifted, base);
  ASSERT_NE(shape, nullptr);
  IntervalSet reused;
  shape->appendTo(reused, base);
  reused.finalize();
  EXPECT_EQ(pairs(reused), pairs(footprintOf(shifted)));

  const auto movedSecond = rowAddresses(2152);
  const auto apart = access(laterFirst, ~uint64_t{0}, &movedSecond, ~uint64_t{0});
  EXPECT_EQ(cache.find(apart, *LdsFootprintCache::base(apart)), nullptr);
}
