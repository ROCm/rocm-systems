// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file simdojo_bounded_pipe_test.cpp
/// @brief Tests for simdojo::BoundedPipe: reservation against its depth, one
/// admission and one completion per cycle, and latency counted from admission.

#include "simdojo/components/bounded_pipe.h"
#include "simdojo/sim/sim_types.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace simdojo;

namespace {

/// Tick @p pipe from @p first through @p last, recording (cycle, request) completions.
std::vector<std::pair<uint64_t, int>> drain(BoundedPipe<int> &pipe, uint64_t first, uint64_t last) {
  std::vector<std::pair<uint64_t, int>> completed;
  for (uint64_t cycle = first; cycle <= last; ++cycle) {
    if (std::optional<int> request = pipe.tick(cycle)) {
      completed.emplace_back(cycle, *request);
    }
  }
  return completed;
}

/// Reserve space in @p pipe and accept @p request into it.
void send(BoundedPipe<int> &pipe, int request) {
  pipe.reserve();
  pipe.accept(request);
}

TEST(BoundedPipeTest, CompletesARequestItsLatencyAfterAdmission) {
  BoundedPipe<int> pipe(3, 4);
  EXPECT_TRUE(pipe.empty());
  send(pipe, 7);
  EXPECT_FALSE(pipe.empty());
  // Admitted at cycle 0, complete at 3.
  EXPECT_EQ(drain(pipe, 0, 5), (std::vector<std::pair<uint64_t, int>>{{3, 7}}));
  EXPECT_TRUE(pipe.empty());
}

TEST(BoundedPipeTest, AdmitsAndCompletesOneRequestPerCycle) {
  BoundedPipe<int> pipe(2, 4);
  for (int request = 0; request < 3; ++request) {
    send(pipe, request);
  }
  // A burst of three leaves one per cycle, in order.
  EXPECT_EQ(drain(pipe, 0, 6), (std::vector<std::pair<uint64_t, int>>{{2, 0}, {3, 1}, {4, 2}}));
}

TEST(BoundedPipeTest, RequestAcceptedAfterTheCyclesTickIsAdmittedNextCycle) {
  BoundedPipe<int> pipe(3, 4);
  EXPECT_FALSE(pipe.tick(5).has_value());
  // Accepted in cycle 5 after its tick(): admitted in 6, complete in 5 + 3 + 1.
  send(pipe, 9);
  EXPECT_EQ(drain(pipe, 6, 12), (std::vector<std::pair<uint64_t, int>>{{9, 9}}));
}

TEST(BoundedPipeTest, CompletesOneRequestPerTickAfterSkippedCycles) {
  BoundedPipe<int> pipe(3, 4);
  for (int request = 0; request < 3; ++request) {
    send(pipe, request);
  }
  // Admit 0 (ready at 3) and 1 (ready at 4), leaving 2 queued.
  EXPECT_FALSE(pipe.tick(0).has_value());
  EXPECT_FALSE(pipe.tick(1).has_value());
  // The owner skips to cycle 10. Both 0 and 1 are ready, but one tick
  // completes only the oldest; 2 is admitted at 10, not before, and is ready
  // at 13.
  EXPECT_EQ(pipe.tick(10), std::optional<int>(0));
  EXPECT_EQ(pipe.tick(11), std::optional<int>(1));
  EXPECT_FALSE(pipe.tick(12).has_value());
  EXPECT_FALSE(pipe.empty()) << "2 is still in flight";
  EXPECT_EQ(pipe.tick(13), std::optional<int>(2));
  EXPECT_TRUE(pipe.empty());
}

TEST(BoundedPipeTest, NextEventCycleIsTheNextTickThatDoesAnything) {
  BoundedPipe<int> pipe(4, 4);
  EXPECT_EQ(pipe.next_event_cycle(0), kMaxCycle);
  send(pipe, 1);
  send(pipe, 2);
  // Queued requests are admitted on the next tick.
  EXPECT_EQ(pipe.next_event_cycle(0), 1u);
  EXPECT_FALSE(pipe.tick(1).has_value()); // Admits 1, done at 5.
  EXPECT_EQ(pipe.next_event_cycle(1), 2u);
  EXPECT_FALSE(pipe.tick(2).has_value()); // Admits 2, done at 6.
  EXPECT_EQ(pipe.next_event_cycle(2), 5u);
  // Ticks before the event change nothing.
  EXPECT_FALSE(pipe.tick(3).has_value());
  EXPECT_FALSE(pipe.tick(4).has_value());
  EXPECT_EQ(pipe.next_event_cycle(4), 5u);
  EXPECT_EQ(pipe.tick(5), std::optional<int>(1));
  EXPECT_EQ(pipe.next_event_cycle(5), 6u);
  // An owner that skipped past a completion ticks it on the next cycle.
  EXPECT_EQ(pipe.next_event_cycle(9), 10u);
  EXPECT_EQ(pipe.tick(10), std::optional<int>(2));
  EXPECT_EQ(pipe.next_event_cycle(10), kMaxCycle);
}

TEST(BoundedPipeTest, ReservedSpaceCountsAgainstTheDepth) {
  BoundedPipe<int> pipe(1, 2);
  pipe.reserve();
  pipe.reserve();
  EXPECT_FALSE(pipe.has_room());
  pipe.unreserve();
  EXPECT_TRUE(pipe.has_room());
  pipe.accept(1);
  EXPECT_TRUE(pipe.has_room());
  send(pipe, 2);
  EXPECT_FALSE(pipe.has_room());
  // Admission into the delay line frees queue space.
  EXPECT_FALSE(pipe.tick(0).has_value());
  EXPECT_TRUE(pipe.has_room());
  EXPECT_EQ(pipe.latency(), 1u);
  EXPECT_EQ(pipe.depth(), 2u);
}

} // namespace
