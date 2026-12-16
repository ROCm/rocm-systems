// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/named_barrier_protocol.h"
#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <span>
#include <vector>

namespace rocjitsu {
namespace {
constexpr uint64_t kEntry = 0x1000;
constexpr uint32_t kSignal = 0xbe804e81;
constexpr std::array<uint32_t, 22> kKernel{
    0x7e080500,                         // v_readfirstlane_b32 s4, v0
    0xbf068004,                         // s_cmp_eq_u32 s4, 0
    0xbfa10003,                         // s_cbranch_scc0 join
    0xbefd00ff, 0x20001,                // s_mov_b32 m0, (2 << 16) | 1
    0xbe80517d,                         // s_barrier_init m0
    0xbefd0081,                         // join: s_mov_b32 m0, 1
    0xbe80527d,                         // s_barrier_join m0
    0xbe804ec1, 0xbf94ffff,             // workgroup rendezvous
    0xbf068004, 0xbfa20006,             // if lane zero's x == 0, go to signal
    0xbf06a004, 0xbfa20002,             // if lane zero's x == 32, go to leave
    0xbf940001, 0xbfa00003,             // wait, then go to done
    0xbf950000, 0xbfa00001,             // leave, then go to done
    kSignal,    0xbe804ec1, 0xbf94ffff, // done: workgroup rendezvous
    0xbfb00000,                         // s_endpgm
};

TEST(NamedBarrierPlanTest, ThresholdNeedsSignalAndLeave) {
  auto plan = analyze_named_barriers(kKernel, kEntry, 3, 4, {});
  ASSERT_TRUE(plan);
  ASSERT_EQ(plan->waits.size(), 1u);
  EXPECT_EQ(plan->waits[0].site, (NamedBarrierSite{2, kEntry + 14 * 4, 1}));
  EXPECT_EQ(plan->waits[0].releases,
            (std::vector<NamedBarrierSite>{{0, kEntry + 18 * 4, 1}, {1, kEntry + 16 * 4, 1}}));
}

TEST(NamedBarrierPlanTest, EitherSignalCanReleaseTheWait) {
  auto code = kKernel;
  code[4] = 0x10001;
  code[16] = kSignal;
  auto plan = analyze_named_barriers(code, kEntry, 3, 4, {});
  ASSERT_TRUE(plan);
  ASSERT_EQ(plan->waits.size(), 1u);
  EXPECT_TRUE(plan->waits[0].releases.empty());
}

TEST(NamedBarrierPlanTest, DeclinesTruncationAndCycles) {
  EXPECT_FALSE(analyze_named_barriers(std::span(kKernel).first(21), kEntry, 3, 4, {}));
  EXPECT_FALSE(analyze_named_barriers(std::span(kKernel).first(3), kEntry, 3, 4, {}));
  auto code = kKernel;
  code[15] = 0xbfa0ffff; // s_branch to itself
  EXPECT_FALSE(analyze_named_barriers(code, kEntry, 3, 4, {}));
}

// A read of a named barrier's signal count is acquired from the rounds the
// run counted, so the dispatch keeps that policy. A workgroup barrier's count
// does not affect the named-barrier plan.
TEST(NamedBarrierPlanTest, DeclinesReadsOfANamedBarriersCount) {
  auto with_read = [](uint32_t read) {
    std::vector<uint32_t> code = {read};
    code.insert(code.end(), kKernel.begin(), kKernel.end());
    return analyze_named_barriers(code, kEntry, 3, 4, {});
  };
  EXPECT_FALSE(with_read(0xbe865081)); // s_get_barrier_state s6, 1
  EXPECT_TRUE(with_read(0xbe8650c1));  // s_get_barrier_state s6, -1
}

TEST(NamedBarrierPlanTest, BranchIntoSkippedInstructionsKeepsItsTarget) {
  auto code = std::vector<uint32_t>(kKernel.begin(), kKernel.end());
  // Every wave branches into the middle of the leading NOPs before running the original program.
  code.insert(code.begin(), {0xbfa00002, 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000});
  auto plan = analyze_named_barriers(code, kEntry, 3, 4, {});
  ASSERT_TRUE(plan);
  ASSERT_EQ(plan->waits.size(), 1u);
  EXPECT_EQ(plan->waits[0].releases,
            (std::vector<NamedBarrierSite>{{0, kEntry + 23 * 4, 1}, {1, kEntry + 21 * 4, 1}}));
  code[0] = 0xbfa00008; // Branch into the literal in s_mov_b32 m0.
  EXPECT_FALSE(analyze_named_barriers(code, kEntry, 3, 4, {}));
  code[0] = 0xbfa00002;
  code[4] = 0xbfa0fffe; // Return to a NOP which falls through to this branch.
  EXPECT_FALSE(analyze_named_barriers(code, kEntry, 3, 4, {}));
}

TEST(NamedBarrierPlanTest, VectorCompareInvalidatesItsActualDestination) {
  auto check = [](std::initializer_list<uint32_t> compare, uint32_t branch) {
    std::vector<uint32_t> code = {0xbeea00c1}; // s_mov_b32 vcc_lo, -1
    code.insert(code.end(), compare);
    code.insert(code.end(), {branch, kSignal, 0xbefe00c1}); // Skip an extra signal, restore EXEC.
    code.insert(code.end(), kKernel.begin(), kKernel.end());
    return analyze_named_barriers(code, kEntry, 3, 4, {});
  };
  constexpr uint32_t vcc_nonzero = 0xbfa40001, exec_nonzero = 0xbfa60001;
  EXPECT_TRUE(check({0xd44a0005, 0x02020280}, vcc_nonzero));  // v_cmp_eq_u32_e64 s5, 0, v1
  EXPECT_FALSE(check({0xd44a006a, 0x02020280}, vcc_nonzero)); // v_cmp_eq_u32_e64 vcc_lo, 0, v1
  EXPECT_FALSE(check({0x7c940280}, vcc_nonzero));             // v_cmp_eq_u32_e32 vcc_lo, 0, v1
  EXPECT_TRUE(check({0x7d940280}, vcc_nonzero));              // v_cmpx_eq_u32_e32 0, v1
  EXPECT_FALSE(check({0x7d940280}, exec_nonzero));
}

TEST(NamedBarrierPlanTest, MemoryClausePreservesTheBarrierPath) {
  auto code = std::vector<uint32_t>(kKernel.begin(), kKernel.end());
  code.insert(code.begin(), {0xbf850001,                           // s_clause 1
                             0xee068004, 0x01010000, 0x00000001,   // global_store_b32
                             0xee06c006, 0x02010000, 0x00080001}); // global_store_b64
  auto plan = analyze_named_barriers(code, kEntry, 3, 4, {});
  ASSERT_TRUE(plan);
  ASSERT_EQ(plan->waits.size(), 1u);
  EXPECT_EQ(plan->waits.front().releases,
            (std::vector<NamedBarrierSite>{{0, kEntry + 25 * 4, 1}, {1, kEntry + 23 * 4, 1}}));
}

using enum amdgpu::Operation;

void rendezvous(std::span<NamedBarrierPath> paths) {
  for (auto &path : paths) {
    path.push_back({S_BARRIER_SIGNAL, -1, 0, 0});
    path.push_back({S_BARRIER_WAIT, -1, 0, 0});
  }
}

template <size_t WaveCount = 3>
std::array<NamedBarrierPath, WaveCount> initialized_paths(unsigned threshold = 2) {
  std::array<NamedBarrierPath, WaveCount> paths;
  paths[0].push_back({S_BARRIER_INIT, 1, threshold, 4});
  for (auto &path : paths) {
    path.push_back({S_BARRIER_JOIN, 1, 0, 8});
  }
  rendezvous(paths);
  return paths;
}

TEST(NamedBarrierProtocolTest, ReplacingThresholdAppliesBeforeItsSignal) {
  for (unsigned replacement : {2u, 3u}) {
    auto paths = initialized_paths();
    paths[0].push_back({S_BARRIER_SIGNAL, 1, 1, 16});
    paths[1].push_back({S_BARRIER_SIGNAL, 1, replacement, 20});
    paths[1].push_back({S_BARRIER_LEAVE, 0, 0, 24});
    paths[2].push_back({S_BARRIER_WAIT, 1, 0, 28});
    rendezvous(paths);
    auto plan = analyze_named_barrier_protocol(paths, 1);
    ASSERT_TRUE(plan);
    ASSERT_EQ(plan->waits.size(), 1u);
    std::vector<NamedBarrierSite> expected;
    if (replacement == 3) {
      expected.push_back({0, 16, 1});
    }
    EXPECT_EQ(plan->waits.front().releases, expected) << replacement;
  }
}

TEST(NamedBarrierProtocolTest, PartialArrivalsAndLatchedNotificationsCrossARendezvous) {
  for (unsigned signals = 0; signals <= 4; ++signals) {
    for (auto action : {S_NOP, S_BARRIER_WAIT, S_BARRIER_JOIN}) {
      if (action == S_BARRIER_WAIT && signals < 2) {
        continue;
      }
      auto paths = initialized_paths();
      for (unsigned i = 0; i < signals; ++i) {
        paths[0].push_back({S_BARRIER_SIGNAL, 1, 0, 16 + 4 * i});
      }
      rendezvous(paths);
      if (action != S_NOP) {
        paths[2].push_back({action, 1, 0, 40});
      }
      rendezvous(paths);
      paths[0].push_back({S_BARRIER_SIGNAL, 1, 0, 48});
      paths[1].push_back({S_BARRIER_LEAVE, 0, 0, 52});
      paths[2].push_back({S_BARRIER_WAIT, 1, 0, 56});
      rendezvous(paths);
      auto plan = analyze_named_barrier_protocol(paths, 1);
      ASSERT_TRUE(plan);
      ASSERT_FALSE(plan->waits.empty());
      const bool partial_arrival = signals % 2;
      const bool pending_notification = signals >= 2 && action == S_NOP;
      std::vector<NamedBarrierSite> expected;
      if (!partial_arrival && !pending_notification) {
        expected = {{0, 48, 1}, {1, 52, 1}};
      }
      EXPECT_EQ(plan->waits.back().releases, expected) << signals << " prior signals";
    }
  }
}

TEST(NamedBarrierProtocolTest, ResetDiscardsTheIssuingWavesEarlierArrival) {
  auto paths = initialized_paths(3);
  paths[0].push_back({S_BARRIER_SIGNAL, 1, 0, 16});
  paths[0].push_back({S_BARRIER_INIT, 1, 0, 20});
  paths[1].push_back({S_BARRIER_SIGNAL, 1, 0, 24});
  rendezvous(paths);
  // B's early signal may precede or follow A's reset. At most one arrival
  // survives. Even after B leaves, C needs at least A's first new signal.
  paths[0].push_back({S_BARRIER_SIGNAL, 1, 0, 36});
  paths[0].push_back({S_BARRIER_SIGNAL, 1, 0, 40});
  paths[1].push_back({S_BARRIER_LEAVE, 0, 0, 44});
  paths[2].push_back({S_BARRIER_WAIT, 1, 0, 48});
  rendezvous(paths);
  auto plan = analyze_named_barrier_protocol(paths, 1);
  ASSERT_TRUE(plan);
  ASSERT_EQ(plan->waits.size(), 1u);
  EXPECT_EQ(plan->waits.front().releases, (std::vector<NamedBarrierSite>{{0, 36, 1}}));
}

// A's final signal alone can release D. Whether B and C can also release D
// depends on the threshold, residual arrivals and D's notification at the rendezvous.
void expect_four_wave_handoff(std::array<NamedBarrierPath, 4> paths, bool requires_a) {
  rendezvous(paths);
  paths[0].push_back({S_BARRIER_SIGNAL, 1, 1, 48});
  paths[1].push_back({S_BARRIER_SIGNAL, 1, 0, 52});
  paths[2].push_back({S_BARRIER_SIGNAL, 1, 0, 56});
  paths[3].push_back({S_BARRIER_WAIT, 1, 0, 60});
  rendezvous(paths);
  auto plan = analyze_named_barrier_protocol(paths, 1);
  ASSERT_TRUE(plan);
  ASSERT_EQ(plan->waits.size(), 1u);
  std::vector<NamedBarrierSite> expected;
  if (requires_a) {
    expected.push_back({0, 48, 1});
  }
  EXPECT_EQ(plan->waits[0].releases, expected);
}

TEST(NamedBarrierProtocolTest, LastAssignmentFromEitherWaveCanWin) {
  for (unsigned early : {1u, 2u}) {
    for (unsigned competing : {2u, 3u, 4u}) {
      auto paths = initialized_paths<4>();
      paths[0].insert(paths[0].end(), {{S_BARRIER_SIGNAL, 1, early, 16},
                                       {S_BARRIER_INIT, 1, 0, 20},
                                       {S_BARRIER_INIT, 1, 4, 24}});
      paths[1].insert(paths[1].end(), 2, {S_BARRIER_INIT, 1, 0, 28});
      paths[2].insert(paths[2].end(),
                      {{S_BARRIER_INIT, 1, 0, 32}, {S_BARRIER_INIT, 1, competing, 36}});
      // An early signal at one already notifies D. At two its arrival is cleared by A's INIT.
      SCOPED_TRACE(::testing::Message() << "early " << early << ", competing " << competing);
      expect_four_wave_handoff(std::move(paths), early == 2 && competing > 2);
    }
  }
}

TEST(NamedBarrierProtocolTest, OnlyLeavesAfterTheLastAssignmentCanLowerIt) {
  for (bool leave_last : {false, true}) {
    auto paths = initialized_paths<4>();
    paths[0].insert(paths[0].end(), {{S_BARRIER_INIT, 1, 2, 16}, {S_BARRIER_INIT, 1, 3, 20}});
    paths[1].insert(paths[1].end(), 2, {S_BARRIER_INIT, 1, 0, 24});
    NamedBarrierAction leave{S_BARRIER_LEAVE, 0, 0, 28};
    if (!leave_last) {
      paths[2].push_back(leave);
    }
    paths[2].push_back({S_BARRIER_INIT, 1, 3, 32});
    if (leave_last) {
      paths[2].push_back(leave);
    }
    expect_four_wave_handoff(std::move(paths), !leave_last);
  }
}

TEST(NamedBarrierProtocolTest, LeavingWaveCannotReceiveItsOwnNotification) {
  auto paths = initialized_paths(1);
  paths[0].push_back({S_BARRIER_SIGNAL, 1, 3, 16});
  paths[1].push_back({S_BARRIER_LEAVE, 0, 0, 20});
  paths[1].push_back({S_BARRIER_JOIN, 1, 0, 24});
  rendezvous(paths);
  paths[0].push_back({S_BARRIER_SIGNAL, 1, 0, 36});
  paths[0].push_back({S_BARRIER_SIGNAL, 1, 0, 40});
  paths[1].push_back({S_BARRIER_WAIT, 1, 0, 44});
  paths[2].push_back({S_BARRIER_WAIT, 1, 0, 48});
  rendezvous(paths);
  auto plan = analyze_named_barrier_protocol(paths, 1);
  ASSERT_TRUE(plan);
  ASSERT_EQ(plan->waits.size(), 2u);
  EXPECT_EQ(plan->waits[0].releases, (std::vector<NamedBarrierSite>{{0, 36, 1}}));
  EXPECT_TRUE(plan->waits[1].releases.empty());
}

} // namespace
} // namespace rocjitsu
