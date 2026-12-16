// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/race_detector/core/lds_flush.h"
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

  /// A six-lane OR to dword 0.
  bool flush(int wave, int event) {
    return tracker.recordAtomic(WaveId{wave}, EventId{event}, 0, LdsFlushTracker::kFlushLanes,
                                bytes(0, 4), snapshot(0xf00));
  }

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
    EXPECT_TRUE(flush(0, event));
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
  EXPECT_TRUE(flush(0, 1));
  EXPECT_EQ(tracker.trackedFlushes(), 1u);
  orderForAll(2);
  write(0, 2, 32, 36, 0x100);
  write(0, 3, 64, 68, 0x110);
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 2u);
  EXPECT_EQ(tracker.trackedFlushes(), 0u);
  EXPECT_TRUE(flush(0, 4));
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
    EXPECT_TRUE(flush(0, fl));
    order(0, fl);
    EXPECT_TRUE(copy(0, 32, 36).empty());
  }
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 1u);
  EXPECT_LE(tracker.trackedFlushes(), 1u);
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
  EXPECT_TRUE(flush(0, 1));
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
  EXPECT_TRUE(flush(0, 2));
  EXPECT_EQ(tracker.trackedFlushes(), 1u);
  tracker.cancel(WaveId{0}, EventId{2});
  EXPECT_EQ(tracker.trackedFlushes(), 0u);
  orderForAll(2);
  EXPECT_EQ(copy(0, 32, 68).size(), 2u);
}

// Cancelling a write restores the write it overwrote, with its flush.
TEST_F(LdsFlushTrackerTest, CancelledWriteRestoresTheWriteItOverwrote) {
  write(0, 0, 32, 36, 0x100);
  EXPECT_TRUE(flush(0, 1));
  order(0, 1);
  write(0, 2, 32, 36, 0x110);
  EXPECT_EQ(tracker.trackedFlushes(), 0u);
  ASSERT_EQ(copy(0, 32, 36).size(), 1u);
  tracker.cancel(WaveId{0}, EventId{2});
  EXPECT_EQ(tracker.trackedWrites(WaveId{0}), 1u);
  EXPECT_EQ(tracker.trackedFlushes(), 1u);
  EXPECT_TRUE(copy(0, 32, 36).empty());
}

} // namespace
