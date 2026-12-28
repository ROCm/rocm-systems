// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file simdojo_issue_queue_test.cpp
/// @brief Admission, ready cycles and in-order departure for Simdojo pipelines.

#include "simdojo/components/bounded_pipe.h"
#include "simdojo/components/issue_queue.h"
#include "simdojo/sim/sim_types.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

using namespace simdojo;

namespace {

TEST(IssueQueueTest, EntryLeavesFromItsReadyCycle) {
  IssueQueue<int> queue;
  EXPECT_TRUE(queue.empty());
  queue.push(7, 4);
  EXPECT_FALSE(queue.empty());
  EXPECT_FALSE(queue.ready(3));
  ASSERT_TRUE(queue.ready(4));
  EXPECT_TRUE(queue.ready(5));
  EXPECT_EQ(queue.pop(), 7);
  EXPECT_TRUE(queue.empty());
  EXPECT_FALSE(queue.ready(5));
}

TEST(IssueQueueTest, FixedLatencySustainsOneEntryPerCycle) {
  constexpr uint64_t kLatency = 3;
  IssueQueue<int> queue;
  std::vector<std::pair<uint64_t, int>> left;
  for (uint64_t cycle = 0; cycle < 8; ++cycle) {
    if (queue.ready(cycle)) {
      left.emplace_back(cycle, queue.pop());
    }
    queue.push(static_cast<int>(cycle), cycle + kLatency);
  }
  const std::vector<std::pair<uint64_t, int>> expected{{3, 0}, {4, 1}, {5, 2}, {6, 3}, {7, 4}};
  EXPECT_EQ(left, expected);
}

TEST(IssueQueueTest, YoungerEntryWaitsBehindAnOlderOne) {
  IssueQueue<int> queue;
  queue.push(1, 10);
  queue.push(2, 5);
  EXPECT_EQ(queue.next_ready_cycle(), 10u);
  EXPECT_FALSE(queue.ready(5));
  ASSERT_TRUE(queue.ready(10));
  EXPECT_EQ(queue.pop(), 1);
  EXPECT_EQ(queue.next_ready_cycle(), 5u);
  ASSERT_TRUE(queue.ready(10));
  EXPECT_EQ(queue.pop(), 2);
  EXPECT_EQ(queue.next_ready_cycle(), kMaxCycle);
}

TEST(IssueQueueTest, NextReadyCycleIsTheOldestEntrys) {
  IssueQueue<int> queue;
  EXPECT_EQ(queue.next_ready_cycle(), kMaxCycle);
  queue.push(1, 10);
  queue.push(2, 5);
  // The younger entry is ready earlier but leaves behind the older one.
  EXPECT_EQ(queue.next_ready_cycle(), 10u);
  (void)queue.pop();
  EXPECT_EQ(queue.next_ready_cycle(), 5u);
  (void)queue.pop();
  EXPECT_EQ(queue.next_ready_cycle(), kMaxCycle);
}

TEST(IssueQueueTest, CarriesMoveOnlyEntries) {
  IssueQueue<std::unique_ptr<int>> queue;
  queue.push(std::make_unique<int>(3), 1);
  ASSERT_TRUE(queue.ready(1));
  auto value = queue.pop();
  ASSERT_NE(value, nullptr);
  EXPECT_EQ(*value, 3);
}

TEST(BoundedPipeTest, ReservationHoldsCapacityUntilCancellationOrAdmission) {
  BoundedPipe<std::unique_ptr<int>> pipe(3, 1);
  pipe.reserve();
  EXPECT_FALSE(pipe.has_room());
  EXPECT_TRUE(pipe.empty());
  pipe.unreserve();
  EXPECT_TRUE(pipe.has_room());
  pipe.reserve();
  pipe.accept(std::make_unique<int>(8));
  EXPECT_FALSE(pipe.has_room());
  EXPECT_FALSE(pipe.tick(1));
  EXPECT_TRUE(pipe.has_room());
  EXPECT_FALSE(pipe.empty());
  EXPECT_EQ(pipe.next_event_cycle(1), 4u);
  EXPECT_FALSE(pipe.tick(3));
  auto completed = pipe.tick(4);
  ASSERT_TRUE(completed);
  EXPECT_EQ(**completed, 8);
  EXPECT_TRUE(pipe.empty());
}

TEST(BoundedPipeTest, QueuedAndOverdueRequestsEachAdvanceOncePerTick) {
  BoundedPipe<int> pipe(3, 3);
  EXPECT_FALSE(pipe.tick(1));
  for (int value : {2, 3, 4}) {
    pipe.reserve();
    pipe.accept(value);
  }
  EXPECT_EQ(pipe.next_event_cycle(1), 2u);
  EXPECT_FALSE(pipe.tick(2));
  EXPECT_FALSE(pipe.tick(3));
  EXPECT_EQ(pipe.next_event_cycle(3), 4u);
  // Both admitted requests are overdue. The third is still waiting for admission.
  EXPECT_EQ(pipe.tick(10), 2);
  EXPECT_EQ(pipe.next_event_cycle(10), 11u);
  EXPECT_EQ(pipe.tick(11), 3);
  EXPECT_EQ(pipe.next_event_cycle(11), 13u);
  EXPECT_EQ(pipe.tick(13), 4);
  EXPECT_EQ(pipe.next_event_cycle(13), kMaxCycle);
}

TEST(BoundedPipeTest, DeadlineBeyondLastCycleRemainsPending) {
  BoundedPipe<int> pipe(3, 1);
  pipe.reserve();
  pipe.accept(9);
  EXPECT_FALSE(pipe.tick(kMaxCycle - 2));
  EXPECT_TRUE(pipe.has_room());
  EXPECT_EQ(pipe.next_event_cycle(kMaxCycle - 2), kMaxCycle);
  EXPECT_FALSE(pipe.tick(kMaxCycle - 1));
  EXPECT_FALSE(pipe.tick(kMaxCycle));
  EXPECT_FALSE(pipe.empty());
  EXPECT_EQ(pipe.next_event_cycle(kMaxCycle), kMaxCycle);
}

TEST(BoundedPipeTest, DeadlineAtLastCycleCompletes) {
  BoundedPipe<int> pipe(3, 1);
  pipe.reserve();
  pipe.accept(9);
  EXPECT_FALSE(pipe.tick(kMaxCycle - 3));
  EXPECT_EQ(pipe.next_event_cycle(kMaxCycle - 3), kMaxCycle);
  EXPECT_FALSE(pipe.tick(kMaxCycle - 1));
  EXPECT_EQ(pipe.tick(kMaxCycle), 9);
  EXPECT_TRUE(pipe.empty());
  EXPECT_EQ(pipe.next_event_cycle(kMaxCycle), kMaxCycle);
}

} // namespace
