// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/race_detector/core/named_barrier_replay.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::plugins::race_detector;
using enum amdgpu::Operation;

// Wave 0 writes x, wave 1 consumes x. The others can signal without writing.
// Each named wait is bracketed by full workgroup rendezvous.
void rendezvous(NamedBarrierReplay &log, unsigned waves) {
  for (unsigned w = 0; w < waves; ++w) {
    ASSERT_TRUE(log.record(w, S_BARRIER_SIGNAL, -1));
  }
  for (unsigned w = 0; w < waves; ++w) {
    ASSERT_TRUE(log.record(w, S_BARRIER_WAIT, -1));
  }
}

void setup(NamedBarrierReplay &log, unsigned waves, unsigned threshold) {
  ASSERT_TRUE(log.record(0, S_BARRIER_INIT, 1, threshold));
  for (unsigned w = 0; w < waves; ++w) {
    ASSERT_TRUE(log.record(w, S_BARRIER_JOIN, 1));
  }
  rendezvous(log, waves);
}

using Conflict = NamedBarrierReplay::Conflict;
constexpr Conflict kWrite{0x100, 0x80, 1, 0, 2, false};

TEST(NamedBarrierReplay, LeaveOrdersOnlyAccessesCompletedBeforeTheRequiredDeparture) {
  NamedBarrierReplay log(3);
  setup(log, 3, 2);
  ASSERT_TRUE(log.record(0, S_BARRIER_LEAVE, 0, 0, 2));
  ASSERT_TRUE(log.record(2, S_BARRIER_SIGNAL, 1, 0, 2));
  ASSERT_TRUE(log.record(1, S_BARRIER_WAIT, 1));
  int reports = 0;
  ASSERT_TRUE(log.defer(kWrite, [&] { ADD_FAILURE() << "the writer had to leave"; }));
  EXPECT_TRUE(log.seen(kWrite));
  auto later = kWrite;
  ++later.epoch;
  EXPECT_FALSE(log.seen(later));
  ASSERT_TRUE(log.defer(later, [&] { ++reports; }));
  rendezvous(log, 3);
  EXPECT_EQ(reports, 0);
  log.finish(true);
  EXPECT_EQ(reports, 1);
}

TEST(NamedBarrierReplay, OptionalLeaveCannotOrderTheWriter) {
  NamedBarrierReplay log(4);
  setup(log, 4, 2);
  ASSERT_TRUE(log.record(2, S_BARRIER_SIGNAL, 1, 0, 2));
  ASSERT_TRUE(log.record(0, S_BARRIER_LEAVE, 0, 0, 2));
  ASSERT_TRUE(log.record(1, S_BARRIER_WAIT, 1));
  bool reported = false;
  ASSERT_TRUE(log.defer(kWrite, [&] { reported = true; }));
  ASSERT_TRUE(log.record(3, S_BARRIER_SIGNAL, 1, 0, 2));
  rendezvous(log, 4);
  log.finish(true);
  EXPECT_TRUE(reported);
}

// B writes x and releases A. B and A both signal 1. Nine more signals are
// independent. With threshold ten, C needs at least one of B and A. Either
// implies B has completed x. With nine, all these dependencies disappear.
TEST(NamedBarrierReplay, QuorumCanRequireProgressWithoutAUniqueSetOfSignallers) {
  for (const unsigned threshold : {9u, 10u}) {
    NamedBarrierReplay log(12);
    ASSERT_TRUE(log.record(0, S_BARRIER_INIT, 2, 1));
    setup(log, 12, threshold);
    ASSERT_TRUE(log.record(2, S_BARRIER_JOIN, 2));
    ASSERT_TRUE(log.record(0, S_BARRIER_SIGNAL, 2, 0, 2));
    ASSERT_TRUE(log.record(2, S_BARRIER_WAIT, 2));
    ASSERT_TRUE(log.record(0, S_BARRIER_SIGNAL, 1, 0, 3));
    for (unsigned w = 2; w < 12; ++w) {
      ASSERT_TRUE(log.record(w, S_BARRIER_SIGNAL, 1, 0, 2));
    }
    ASSERT_TRUE(log.record(1, S_BARRIER_WAIT, 1));
    bool reported = false;
    auto write = kWrite;
    write.observedOrdered = true;
    ASSERT_TRUE(log.defer(write, [&] { reported = true; }));
    rendezvous(log, 12);
    log.finish(true);
    EXPECT_EQ(reported, threshold == 9);
  }
}

TEST(NamedBarrierReplay, IncompletePathOrCancellationKeepsObservedVerdicts) {
  for (const bool cancelled : {false, true}) {
    NamedBarrierReplay log(3);
    setup(log, 3, 1);
    ASSERT_TRUE(log.record(0, S_BARRIER_SIGNAL, 1, 0, 2));
    ASSERT_TRUE(log.record(1, S_BARRIER_WAIT, 1));
    int reports = 0;
    auto observed = kWrite;
    observed.observedOrdered = true;
    ASSERT_TRUE(log.defer(observed, [&] { ADD_FAILURE() << "observed release"; }));
    ASSERT_TRUE(log.defer(kWrite, [&] { ++reports; }));
    ASSERT_TRUE(log.record(2, S_BARRIER_SIGNAL, 1, 0, 2));
    if (cancelled) {
      rendezvous(log, 3);
    }
    log.finish(!cancelled);
    EXPECT_EQ(reports, 1);
  }
}

TEST(NamedBarrierReplay, BoundsRequestFallbackBeforeDroppingEvidence) {
  NamedBarrierReplay log(2);
  for (size_t i = 0; i < NamedBarrierReplay::kMaxActions; ++i) {
    ASSERT_TRUE(log.record(0, S_BARRIER_JOIN, 1));
  }
  EXPECT_FALSE(log.record(0, S_BARRIER_JOIN, 1));
  for (size_t i = 0; i < NamedBarrierReplay::kMaxCompletions; ++i) {
    ASSERT_TRUE(log.completedAccess());
  }
  EXPECT_FALSE(log.completedAccess());
  size_t reports = 0;
  for (size_t i = 0; i < NamedBarrierReplay::kMaxCandidates; ++i) {
    ASSERT_TRUE(log.defer(kWrite, [&] { ++reports; }));
  }
  EXPECT_FALSE(log.defer(kWrite, [&] { ADD_FAILURE(); }));
  log.finish(false);
  EXPECT_EQ(reports, NamedBarrierReplay::kMaxCandidates);
}

TEST(NamedBarrierReplay, RetirementWaitsForEveryPeerToPassTheWorkgroupWait) {
  NamedBarrierReplay log(3);
  const std::array<uint32_t, 3> clock{2, 4, 6};
  log.workgroupWait(1, clock);
  EXPECT_EQ(log.acquired(1, 0), 2u);
  EXPECT_EQ(log.covered(0), 0u);
  log.workgroupWait(2, clock);
  EXPECT_EQ(log.covered(0), 2u);
  EXPECT_EQ(log.covered(1), 0u);
}
} // namespace
