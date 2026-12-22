// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/race_detector/core/lds_flush.h"
#include <algorithm>
#include <cstdint>
#include <gtest/gtest.h>
#include <set>
#include <span>
#include <utility>
#include <vector>

using namespace rocjitsu;
using namespace rocjitsu::plugins::race_detector;

namespace {

/// A tracker for two waves whose ordering is a set of (wave, event) pairs.
class LdsFlushTrackerTest : public ::testing::Test {
protected:
  static constexpr uint32_t kWord = 0;

  /// Order `event` before every access by `wave`.
  void order(int wave, int event) { ordered_.insert({wave, event}); }
  void orderForAll(int event) {
    order(0, event);
    order(1, event);
  }

  void write(int wave, int event, int start, int end, uint64_t pc) {
    tracker.recordWrite(WaveId{wave}, EventId{event}, bytes(start, end), snapshot(pc));
  }

  void flush(int wave, int event) { tracker.recordFlush(WaveId{wave}, EventId{event}); }

  std::vector<LdsFlushTracker::Finding> copy(int wave, int start, int end) {
    return tracker.checkCopy(WaveId{wave}, bytes(start, end));
  }

  static IntervalSet bytes(int start, int end) {
    IntervalSet s;
    s.append(start, end);
    s.finalize();
    return s;
  }

  static InstructionSnapshot snapshot(uint64_t pc) {
    return InstructionSnapshot(pc, std::span<const uint32_t>(&kWord, 1));
  }

  std::set<std::pair<int, int>> ordered_;
  bool isOrdered(int wave, int event) const { return ordered_.contains({wave, event}); }

  LdsFlushTracker tracker{
      2, [this](WaveId wave, EventId event) { return isOrdered(wave.value, event.value); }};
};

TEST_F(LdsFlushTrackerTest, FlushCoveringNoWriteIsNotTracked) {
  for (int event = 0; event < 1000; ++event) {
    flush(0, event);
  }
  EXPECT_EQ(tracker.trackedFlushes(), 0u);
  EXPECT_TRUE(copy(0, 0, 4).empty());
  EXPECT_EQ(tracker.orderingQueries(), 0u);
}

// Flushes that never become ordered before the other wave stay tracked only
// while they cover a tracked write.
TEST_F(LdsFlushTrackerTest, FlushIsDroppedWithTheLastWriteItCovers) {
  write(0, 0, 32, 36, 0x100);
  orderForAll(0);
  flush(0, 1);
  EXPECT_EQ(tracker.trackedFlushes(), 1u);
  orderForAll(2);
  write(0, 2, 32, 36, 0x100);
  // The overwritten write, kept in case the overwriting issue is cancelled,
  // holds the flush until the wave's next write.
  EXPECT_EQ(tracker.trackedFlushes(), 1u);
  write(0, 3, 64, 68, 0x110);
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 2u);
  EXPECT_EQ(tracker.trackedFlushes(), 0u);
  flush(0, 4);
  EXPECT_EQ(tracker.trackedFlushes(), 1u);
  order(0, 3);
  order(0, 4);
  EXPECT_TRUE(copy(0, 32, 36).empty());
}

TEST_F(LdsFlushTrackerTest, RepeatedOrderedStoresKeepOneWrite) {
  for (int event = 0; event < 1000; ++event) {
    write(0, event, 32, 36, 0x100);
    orderForAll(event);
  }
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 1u);
  EXPECT_LT(tracker.orderingQueries(), 4000u);
  EXPECT_EQ(copy(1, 32, 36).size(), 1u);
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 1u);
}

// A loop with no barrier: wave 1 is never ordered after wave 0's stores or
// flushes, so the tracker must still bound the writes and flushes it holds.
TEST_F(LdsFlushTrackerTest, LoopWithoutABarrierKeepsTheQueriesLinear) {
  constexpr int kIterations = 2000;
  for (int i = 0; i < kIterations; ++i) {
    const int store = 2 * i;
    const int fl = 2 * i + 1;
    write(0, store, 32, 36, 0x100);
    order(0, store);
    flush(0, fl);
    order(0, fl);
    EXPECT_TRUE(copy(0, 32, 36).empty());
  }
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 1u);
  // The latest write's flush, and the flush of the write it overwrote.
  EXPECT_LE(tracker.trackedFlushes(), 2u);
  EXPECT_LT(tracker.orderingQueries(), 20u * kIterations);
}

// Two stores per iteration, to different bytes, with no barrier.
TEST_F(LdsFlushTrackerTest, TwoStoresPerIterationKeepFewWrites) {
  for (int i = 0; i < 1000; ++i) {
    write(0, 2 * i, 32, 36, 0x100);
    write(0, 2 * i + 1, 64, 68, 0x110);
    order(0, 2 * i);
    order(0, 2 * i + 1);
  }
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 2u);
}

// The later write is not yet ordered before wave 1, so wave 1's copy races
// with it; the earlier write is not checked.
TEST_F(LdsFlushTrackerTest, OverwrittenWriteIsDropped) {
  write(0, 0, 32, 36, 0x100);
  orderForAll(0);
  write(0, 1, 32, 36, 0x110);
  order(0, 1);
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 1u);
  EXPECT_TRUE(copy(1, 32, 36).empty());
  EXPECT_EQ(copy(0, 32, 36).size(), 1u);
}

TEST_F(LdsFlushTrackerTest, FlushOrderedBeforeTheCopyCovers) {
  write(0, 0, 32, 36, 0x100);
  order(0, 0);
  flush(0, 1);
  orderForAll(0);
  EXPECT_EQ(copy(1, 32, 36).size(), 1u);
  order(1, 1);
  EXPECT_TRUE(copy(1, 32, 36).empty());
}

// A cancelled flush covers neither wave's write, even once its retired event
// is ordered before every wave.
TEST_F(LdsFlushTrackerTest, CancelledFlushCoversNothing) {
  write(0, 0, 32, 36, 0x100);
  write(1, 1, 64, 68, 0x200);
  order(0, 1);
  flush(0, 2);
  EXPECT_EQ(tracker.trackedFlushes(), 1u);
  tracker.cancel(WaveId{0}, EventId{2});
  EXPECT_EQ(tracker.trackedFlushes(), 0u);
  orderForAll(2);
  EXPECT_EQ(copy(0, 32, 68).size(), 2u);
}

// Cancelling a write restores the write it overwrote, with its flush.
TEST_F(LdsFlushTrackerTest, CancelledWriteRestoresTheWriteItOverwrote) {
  write(0, 0, 32, 36, 0x100);
  flush(0, 1);
  order(0, 1);
  write(0, 2, 32, 36, 0x110);
  ASSERT_EQ(copy(0, 32, 36).size(), 1u);
  tracker.cancel(WaveId{0}, EventId{2});
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 1u);
  EXPECT_EQ(tracker.trackedFlushes(), 1u);
  EXPECT_TRUE(copy(0, 32, 36).empty());
}

// A later write drops only the bytes it overwrites from an earlier write.
TEST_F(LdsFlushTrackerTest, PartlyOverwrittenWriteKeepsItsOtherBytes) {
  IntervalSet two;
  two.append(32, 36);
  two.append(64, 68);
  tracker.recordWrite(WaveId{0}, EventId{0}, two, snapshot(0x100));
  write(0, 1, 32, 36, 0x110);
  auto findings = copy(0, 32, 36);
  ASSERT_EQ(findings.size(), 1u);
  EXPECT_EQ(findings[0].writer.pc(), 0x110u);
  findings = copy(0, 64, 68);
  ASSERT_EQ(findings.size(), 1u);
  EXPECT_EQ(findings[0].writer.pc(), 0x100u);
  write(0, 2, 64, 68, 0x120);
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 2u);
}

TEST_F(LdsFlushTrackerTest, CancelledWriteRestoresTheBytesItOverwrote) {
  write(0, 0, 32, 40, 0x100);
  write(0, 1, 36, 40, 0x110);
  tracker.cancel(WaveId{0}, EventId{1});
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 1u);
  const auto findings = copy(0, 36, 40);
  ASSERT_EQ(findings.size(), 1u);
  EXPECT_EQ(findings[0].writer.pc(), 0x100u);
  EXPECT_EQ(findings[0].bytes.start, 36);
}

TEST_F(LdsFlushTrackerTest, ReportOnlyTheFirstContiguousOverlap) {
  IntervalSet stores;
  stores.append(32, 96);
  stores.append(128, 192);
  stores.finalize();
  tracker.recordWrite(WaveId{0}, EventId{0}, stores, snapshot(0x100));

  const auto across_gap = copy(0, 48, 160);
  ASSERT_EQ(across_gap.size(), 1u);
  EXPECT_EQ(across_gap[0].bytes.start, 48);
  EXPECT_EQ(across_gap[0].bytes.end, 96);

  const auto from_gap = copy(0, 96, 160);
  ASSERT_EQ(from_gap.size(), 1u);
  EXPECT_EQ(from_gap[0].bytes.start, 128);
  EXPECT_EQ(from_gap[0].bytes.end, 160);
}

// Each iteration stores to two dwords of 256 and flushes, with no barrier, so
// no flush is ordered before wave 1. Each byte keeps at most one write.
TEST_F(LdsFlushTrackerTest, LoopOverManyAddressesKeepsTheQueriesLinear) {
  constexpr int kDwords = 256;
  int i = 0;
  const auto run = [&](int iterations) {
    for (const int end = i + iterations; i < end; ++i) {
      const int event = 2 * i;
      // The pair of dwords repeats only after kDwords * (kDwords - 1) iterations.
      const int a = 4 * ((i * 7) % kDwords);
      const int b = 4 * ((i * 7 + 1 + (i / kDwords) % (kDwords - 1)) % kDwords);
      IntervalSet lanes;
      lanes.append(std::min(a, b), std::min(a, b) + 4);
      lanes.append(std::max(a, b), std::max(a, b) + 4);
      lanes.finalize();
      tracker.recordWrite(WaveId{0}, EventId{event}, lanes, snapshot(0x100));
      order(0, event);
      flush(0, event + 1);
      order(0, event + 1);
      EXPECT_TRUE(copy(0, a, a + 4).empty());
    }
  };
  constexpr int kIterations = 4000;
  run(kIterations);
  const uint64_t first = tracker.orderingQueries();
  EXPECT_LE(tracker.trackedWrites(WaveId{0}), static_cast<size_t>(kDwords));
  run(kIterations);
  EXPECT_LE(tracker.trackedWrites(WaveId{0}), static_cast<size_t>(kDwords));
  EXPECT_LE(tracker.trackedFlushes(), static_cast<size_t>(2 * kDwords));
  EXPECT_LT(tracker.orderingQueries() - first, first + first / 4);
}

// Flush records are reused once no write references them.
TEST_F(LdsFlushTrackerTest, FlushRecordsAreReused) {
  for (int i = 0; i < 100000; ++i) {
    write(0, 3 * i, 32, 36, 0x100);
    order(0, 3 * i);
    flush(0, 3 * i + 1);
    order(0, 3 * i + 1);
    EXPECT_TRUE(copy(0, 32, 36).empty());
  }
  EXPECT_LE(tracker.flushCapacity(), 2u);
  for (int i = 100000; i < 100100; ++i) {
    write(0, 3 * i, 32, 36, 0x100);
    flush(0, 3 * i + 1);
    orderForAll(3 * i + 1);
    EXPECT_TRUE(copy(0, 32, 36).empty());
  }
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 0u);
  EXPECT_EQ(tracker.trackedFlushes(), 0u);
  EXPECT_LE(tracker.flushCapacity(), 2u);
}

// A write recorded once it accesses LDS, such as a mixed FLAT store, keeps its
// issue position: a later write of its wave stays the one checked.
TEST_F(LdsFlushTrackerTest, LateWriteDoesNotOverwriteALaterWrite) {
  write(0, 1, 32, 36, 0x110);
  write(0, 2, 64, 68, 0x120);
  tracker.recordLateWrite(WaveId{0}, EventId{0}, bytes(32, 40), snapshot(0x100), EventId{});
  auto findings = copy(0, 32, 36);
  ASSERT_EQ(findings.size(), 1u);
  EXPECT_EQ(findings[0].writer.pc(), 0x110u);
  findings = copy(0, 36, 40);
  ASSERT_EQ(findings.size(), 1u);
  EXPECT_EQ(findings[0].writer.pc(), 0x100u);
}

TEST_F(LdsFlushTrackerTest, LateWriteIsCoveredByTheFlushAfterIt) {
  write(0, 0, 64, 68, 0x100);
  flush(0, 2);
  tracker.recordLateWrite(WaveId{0}, EventId{1}, bytes(32, 36), snapshot(0x110), EventId{2});
  EXPECT_EQ(copy(0, 32, 36).size(), 1u);
  order(0, 2);
  EXPECT_TRUE(copy(0, 32, 68).empty());
  orderForAll(2);
  EXPECT_TRUE(copy(1, 32, 68).empty());
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 0u);
  EXPECT_EQ(tracker.trackedFlushes(), 0u);
}

// A late write recorded before the latest write is cancelled keeps its bytes
// when the cancel restores the overwritten write.
TEST_F(LdsFlushTrackerTest, LateWriteKeepsItsBytesWhenTheLatestWriteIsCancelled) {
  write(0, 0, 32, 36, 0x100);
  write(0, 3, 32, 36, 0x120);
  tracker.recordLateWrite(WaveId{0}, EventId{2}, bytes(32, 36), snapshot(0x110), EventId{});
  tracker.cancel(WaveId{0}, EventId{3});
  const auto findings = copy(0, 32, 36);
  ASSERT_EQ(findings.size(), 1u);
  EXPECT_EQ(findings[0].writer.pc(), 0x110u);
}

TEST_F(LdsFlushTrackerTest, LateWriteGivesWayToTheLatestWriteAtTheNextWrite) {
  write(0, 1, 32, 36, 0x110);
  tracker.recordLateWrite(WaveId{0}, EventId{0}, bytes(32, 36), snapshot(0x100), EventId{});
  write(0, 2, 64, 68, 0x120);
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 2u);
  const auto findings = copy(0, 32, 36);
  ASSERT_EQ(findings.size(), 1u);
  EXPECT_EQ(findings[0].writer.pc(), 0x110u);
}

} // namespace
