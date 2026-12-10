// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file clocked_issue_cycle_test.cpp
/// @brief ComputeUnitCore::run_issue_cycle(): the per-cycle entry point for a
/// clocked driver that chooses which waves issue.

#include "compute_unit_test_util.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_memory_access.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "rocjitsu/vm/plugins/memory_access_observation.h"
#include "util/statistics.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;

constexpr uint64_t kProgram = 0x1000;
constexpr uint64_t kVectorProgram = 0x2000;
constexpr uint32_t kMovS5 = 0xBE850087u;      // s_mov_b32 s5, 7
constexpr uint32_t kNop = 0xBF800000u;        // s_nop 0
constexpr uint32_t kEndpgm = 0xBFB00000u;     // s_endpgm
constexpr uint32_t kMoveVector = 0x7E000281u; // v_mov_b32 v0, 1
constexpr uint64_t kLoadProgram = 0x3000;
constexpr std::array<uint32_t, 2> kLoad{0xF4000100u, 0xF8000000u}; // s_load_b32 s4, s[0:1], 0x0

constexpr uint32_t kSlots = 2;
constexpr uint32_t kSgprs = 104;
constexpr uint32_t kVgprs = 256;

/// Initialize the two-slot CU in @p cu over @p memory.
void make_cu(std::unique_ptr<ComputeUnitCore> &cu, GpuMemory &memory, L2Cache &l2,
             rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Rdna4,
             MemoryWaitDiagnostics wait_diagnostics = MemoryWaitDiagnostics::Warn) {
  l2.set_backing_memory(&memory);
  ComputeUnitCore::Config config{};
  config.arch = arch;
  config.memory_wait_diagnostics = wait_diagnostics;
  config.num_wf_slots = kSlots;
  config.sgprs_per_wf = kSgprs;
  config.vgprs_per_wf = kVgprs;
  config.lds_size_kb = 64;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "clocked_cu", config, &memory, &l2));
}

/// A statistics scope that records only the metrics named in @p include.
stats::ScopeHandle make_statistics_scope(std::vector<std::string> include) {
  stats::Config config;
  config.enabled = true;
  config.include = std::move(include);
  return stats::ScopeHandle::make("cu", "cu", stats::ConfigHandle::make(std::move(config)));
}

/// The value of counter @p name in @p scope, or -1 if the scope has no such counter.
int64_t counter_value(const stats::Scope &scope, std::string_view name) {
  std::ostringstream output;
  scope.write_samples(output);
  const std::string metric = "\"metric_id\":\"" + scope.name() + ":" + std::string(name) + "\"";
  const std::string value = "\"value\":\"";
  std::istringstream lines(output.str());
  for (std::string line; std::getline(lines, line);) {
    const size_t at = line.find(value);
    if (line.find(metric) != std::string::npos && at != std::string::npos) {
      return std::stoll(line.substr(at + value.size()));
    }
  }
  return -1;
}

/// Identity translation whose instruction fetches and reads can be made to retry.
class RetryingFetchTranslator final : public AddressSpaceTranslator {
public:
  VmTranslationResult translate(uint64_t address, std::size_t size,
                                VmAccessKind access) const override {
    if ((access == VmAccessKind::Execute && fetch_unavailable) ||
        (access == VmAccessKind::Read && read_unavailable)) {
      return {.outcome = VmAccessOutcome::Unavailable, .translation = {}};
    }
    return identity_.translate(address, size, access);
  }

  bool fetch_unavailable = true;
  bool read_unavailable = false;

private:
  IdentityAddressSpaceTranslator identity_;
};

class ClockedIssueCycleTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
    const std::array words{kMovS5, kNop, kEndpgm};
    for (size_t i = 0; i < words.size(); ++i) {
      memory.write32(kProgram + i * 4, words[i]);
    }
    for (size_t i = 0; i < 4; ++i) {
      memory.write32(kProgram + (words.size() + i) * 4, kEndpgm);
    }
    // Each wave is its own workgroup; slots fill in order.
    for (uint32_t slot = 0; slot < kSlots; ++slot) {
      waves[slot] = cu->dispatch_wf(/*wg_id=*/slot, kProgram, kSgprs, kVgprs);
      ASSERT_NE(waves[slot], nullptr);
      ASSERT_EQ(waves[slot]->wf_id(), slot);
    }
  }

  void TearDown() override {
    for (auto *wave : waves) {
      if (wave && !wave->is_halted()) {
        wave->halt();
      }
    }
  }

  GpuMemory memory{"clocked_memory"};
  L2Cache l2{"clocked_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  std::array<Wavefront *, kSlots> waves{};
};

TEST_F(ClockedIssueCycleTest, IssuesOnlySelectedSlots) {
  EXPECT_EQ(cu->run_issue_cycle(0b10), 0b10u);
  EXPECT_EQ(waves[0]->pc, kProgram);
  EXPECT_EQ(waves[1]->pc, kProgram + 4);
  EXPECT_EQ(cu->read_sgpr(waves[1]->sgpr_alloc().base + 5), 7u);

  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_EQ(waves[0]->pc, kProgram);
  EXPECT_EQ(waves[1]->pc, kProgram + 4);

  EXPECT_EQ(cu->run_issue_cycle(0b11), 0b11u);
  EXPECT_EQ(waves[0]->pc, kProgram + 4);
  EXPECT_EQ(waves[1]->pc, kProgram + 8);
}

TEST_F(ClockedIssueCycleTest, HaltedWaveDoesNotIssueAndLeavesItsSlot) {
  for (int cycle = 0; cycle < 3; ++cycle) {
    (void)cu->run_issue_cycle(0b01);
  }
  EXPECT_TRUE(waves[0]->is_halted());
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0u);
  EXPECT_FALSE(waves[1]->is_halted());
  EXPECT_EQ(waves[1]->pc, kProgram);
}

TEST_F(ClockedIssueCycleTest, SleepCountsDownWhetherOrNotSelected) {
  waves[0]->set_sleep_cycles(2);
  // Unselected: the sleep still burns one count per cycle.
  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_EQ(waves[0]->sleep_cycles(), 1u);
  // Selected while sleeping: the cycle is spent sleeping, not issuing.
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0u);
  EXPECT_EQ(waves[0]->sleep_cycles(), 0u);
  EXPECT_EQ(waves[0]->pc, kProgram);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(waves[0]->pc, kProgram + 4);
}

TEST_F(ClockedIssueCycleTest, WaitingWavesProgressWithNothingSelected) {
  // No counters are outstanding, so the wait is satisfied and the drain is done.
  waves[0]->set_state(WfState::WAITCNT);
  waves[1]->set_state(WfState::ENDING);
  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_EQ(waves[0]->state(), WfState::RUNNING);
  EXPECT_EQ(waves[0]->pc, kProgram);
  EXPECT_TRUE(waves[1]->is_halted());
}

TEST_F(ClockedIssueCycleTest, WaitsProgressAfterChangingWaitKindAndReusingSlot) {
  waves[0]->set_state(WfState::WAITCNT);
  waves[1]->set_state(WfState::WAITCNT);
  waves[0]->set_state(WfState::ENDING);
  waves[0]->halt();
  ASSERT_EQ(cu->dispatch_wf(/*wg_id=*/2, kProgram, kSgprs, kVgprs), waves[0]);
  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_EQ(waves[1]->state(), WfState::RUNNING);

  waves[0]->set_state(WfState::WAITCNT);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(waves[0]->pc, kProgram + 4);
}

TEST_F(ClockedIssueCycleTest, SkippedIdleCyclesMatchRunCycles) {
  // Two CUs in the same state: one runs idle cycles, the other skips them.
  GpuMemory other_memory{"clocked_memory_skip"};
  L2Cache other_l2{"clocked_l2_skip"};
  std::unique_ptr<ComputeUnitCore> other;
  ASSERT_NO_FATAL_FAILURE(make_cu(other, other_memory, other_l2));
  const std::array words{kMovS5, kNop, kEndpgm};
  for (size_t i = 0; i < words.size(); ++i) {
    other_memory.write32(kProgram + i * 4, words[i]);
  }
  std::array<Wavefront *, kSlots> other_waves{};
  for (uint32_t slot = 0; slot < kSlots; ++slot) {
    other_waves[slot] = other->dispatch_wf(/*wg_id=*/slot, kProgram, kSgprs, kVgprs);
    ASSERT_NE(other_waves[slot], nullptr);
  }
  for (auto *cu_waves : {&waves, &other_waves}) {
    // Wave 0's sleep burns only once its s_nop delay has passed.
    (*cu_waves)[0]->delay_nop_issue(2);
    (*cu_waves)[0]->set_sleep_cycles(5);
    (*cu_waves)[1]->set_sleep_cycles(2);
  }
  EXPECT_TRUE(cu->issue_cycle_idle());
  for (int cycle = 0; cycle < 5; ++cycle) {
    EXPECT_EQ(cu->run_issue_cycle(0), 0u);
    EXPECT_TRUE(cu->issue_cycle_idle());
  }
  const uint64_t before = other->cycle_count();
  other->skip_idle_issue_cycles(5);
  EXPECT_EQ(other->cycle_count(), before + 5);
  EXPECT_EQ(other->cycle_count(), cu->cycle_count());
  for (uint32_t slot = 0; slot < kSlots; ++slot) {
    EXPECT_EQ(other_waves[slot]->sleep_cycles(), waves[slot]->sleep_cycles());
    EXPECT_EQ(other_waves[slot]->pc, waves[slot]->pc);
  }
  EXPECT_EQ(waves[0]->sleep_cycles(), 2u);
  EXPECT_EQ(waves[1]->sleep_cycles(), 0u);
  for (auto *wave : other_waves) {
    wave->halt();
  }
}

TEST_F(ClockedIssueCycleTest, SkippingKeepsEndlessAndPausedSleep) {
  // An endless sleep never burns, and a paused wave's sleep waits for it to
  // resume, whether the CU runs its idle cycles or skips them.
  waves[0]->set_sleep_cycles(Wavefront::kSleepForever);
  waves[1]->set_sleep_cycles(5);
  waves[1]->set_debug_halted(true);
  ASSERT_TRUE(cu->issue_cycle_idle());
  cu->skip_idle_issue_cycles(200);
  EXPECT_EQ(waves[0]->sleep_cycles(), Wavefront::kSleepForever);
  EXPECT_EQ(waves[1]->sleep_cycles(), 5u);
  for (int cycle = 0; cycle < 3; ++cycle) {
    EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  }
  EXPECT_EQ(waves[0]->sleep_cycles(), Wavefront::kSleepForever);
  EXPECT_EQ(waves[1]->sleep_cycles(), 5u);
  waves[1]->set_debug_halted(false);
}

TEST_F(ClockedIssueCycleTest, SkippedIdleCyclesCountSchedulerSteps) {
  // Counting steps samples no wave, so it leaves the CU free to skip.
  const stats::ScopeHandle scope = make_statistics_scope({"scheduler.steps"});
  cu->set_statistics(scope);
  ASSERT_TRUE(cu->issue_cycle_idle());
  cu->skip_idle_issue_cycles(200);
  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_EQ(counter_value(scope->value, "scheduler.steps"), 201);
}

TEST_F(ClockedIssueCycleTest, WaveStatisticsSampleEveryCycle) {
  // Wave statistics sample every wave each cycle, so a sleeping wave is
  // counted in each cycle it sleeps rather than skipped over.
  const stats::ScopeHandle scope = make_statistics_scope({"scheduler.sleep_wave_steps"});
  cu->set_statistics(scope);
  waves[0]->set_sleep_cycles(3);
  for (int cycle = 0; cycle < 3; ++cycle) {
    EXPECT_FALSE(cu->issue_cycle_idle());
    EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  }
  EXPECT_EQ(waves[0]->sleep_cycles(), 0u);
  EXPECT_EQ(counter_value(scope->value, "scheduler.sleep_wave_steps"), 3);
}

TEST_F(ClockedIssueCycleTest, LongMemoryWaitIsIdleUntilALoadCompletes) {
  // Wave 0 waits in s_wait_loadcnt 1 with two loads outstanding, and wave 1
  // ends with two loads outstanding: the CU can skip the memory latency.
  for (auto *wave : waves) {
    wave->wait_counters().increment(WaitCounterType::LOADCNT);
    wave->wait_counters().increment(WaitCounterType::LOADCNT);
  }
  waves[0]->wait_for({.vmcnt = 1});
  ASSERT_EQ(waves[0]->state(), WfState::WAITCNT);
  waves[1]->set_state(WfState::ENDING);
  EXPECT_TRUE(cu->issue_cycle_idle());
  const uint64_t before = cu->cycle_count();
  cu->skip_idle_issue_cycles(200);
  EXPECT_EQ(cu->cycle_count(), before + 200);
  EXPECT_EQ(waves[0]->state(), WfState::WAITCNT);
  EXPECT_EQ(waves[1]->state(), WfState::ENDING);

  // One load completes for each wave. That satisfies wave 0's wait, so the
  // next cycle resumes it and the CU must run that cycle. Wave 1 still drains.
  for (auto *wave : waves) {
    wave->wait_counters().decrement(WaitCounterType::LOADCNT);
  }
  EXPECT_FALSE(cu->issue_cycle_idle());
  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_EQ(waves[0]->state(), WfState::RUNNING);
  EXPECT_EQ(waves[1]->state(), WfState::ENDING);
  EXPECT_TRUE(cu->issue_cycle_idle());
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(waves[0]->pc, kProgram + 4);

  // Wave 1's last load lets it halt at the next cycle.
  waves[1]->wait_counters().decrement(WaitCounterType::LOADCNT);
  EXPECT_FALSE(cu->issue_cycle_idle());
  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_TRUE(waves[1]->is_halted());
  waves[0]->wait_counters().decrement(WaitCounterType::LOADCNT);
}

TEST_F(ClockedIssueCycleTest, StateChangesAtCycleStartAreNotIdle) {
  EXPECT_TRUE(cu->issue_cycle_idle());
  // A satisfied wait resumes, and a drained s_endpgm halts, at the next cycle.
  waves[0]->set_state(WfState::WAITCNT);
  EXPECT_FALSE(cu->issue_cycle_idle());
  waves[0]->set_state(WfState::RUNNING);
  waves[1]->set_state(WfState::ENDING);
  EXPECT_FALSE(cu->issue_cycle_idle());
  waves[1]->set_state(WfState::RUNNING);
  // Each wave is its own workgroup, so one at a barrier releases it.
  waves[0]->set_state(WfState::BARRIER);
  EXPECT_FALSE(cu->issue_cycle_idle());
  (void)cu->run_issue_cycle(0);
  EXPECT_EQ(waves[0]->state(), WfState::RUNNING);
  EXPECT_TRUE(cu->issue_cycle_idle());
  // A GWS waiter is polled every cycle.
  waves[1]->set_state(WfState::GWS_WAIT);
  EXPECT_FALSE(cu->issue_cycle_idle());
  waves[1]->set_state(WfState::RUNNING);
  EXPECT_TRUE(cu->issue_cycle_idle());
}

TEST_F(ClockedIssueCycleTest, SleepIsIdleUnlessSingleStepCancelsIt) {
  waves[0]->set_sleep_cycles(3);
  EXPECT_TRUE(cu->issue_cycle_idle());
  // A single-step request cancels the sleep at the next cycle.
  waves[0]->set_debug_single_step(true);
  EXPECT_FALSE(cu->issue_cycle_idle());
  // A single-stepping wave that is not sleeping changes only when it issues.
  waves[0]->set_sleep_cycles(0);
  EXPECT_TRUE(cu->issue_cycle_idle());
  waves[0]->set_debug_single_step(false);
}

TEST_F(ClockedIssueCycleTest, SplitAndClusterBarrierWaitersAreIdle) {
  // A split workgroup barrier wait is released by another wave's signal, and
  // a cluster barrier wait by the CP, never by the cycle itself.
  waves[0]->restore_rdna4_checkpoint_barriers(0, kWorkgroupBarrierBit);
  waves[1]->restore_rdna4_checkpoint_barriers(0, kClusterBarrierBit);
  ASSERT_EQ(waves[0]->state(), WfState::BARRIER);
  ASSERT_EQ(waves[1]->state(), WfState::BARRIER);
  EXPECT_TRUE(cu->issue_cycle_idle());
  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_EQ(waves[0]->state(), WfState::BARRIER);
  EXPECT_EQ(waves[1]->state(), WfState::BARRIER);
}

TEST_F(ClockedIssueCycleTest, RetainedMemoryAccessIsNotIdle) {
  GpuVm vm;
  auto translator = std::make_shared<RetryingFetchTranslator>();
  translator->fetch_unavailable = false;
  translator->read_unavailable = true;
  const AddressSpaceHandle address_space =
      vm.register_address_space(0, translator, std::make_shared<GpuMemoryPhysicalAccess>(memory));
  ASSERT_TRUE(address_space);
  cu->set_gpu_vm(&vm);
  waves[0]->set_address_space(address_space);
  for (size_t i = 0; i < kLoad.size(); ++i) {
    memory.write32(kLoadProgram + i * 4, kLoad[i]);
  }
  memory.write32(kLoadProgram + kLoad.size() * 4, kEndpgm);
  waves[0]->pc = kLoadProgram;
  cu->write_sgpr(waves[0]->sgpr_alloc().base, static_cast<uint32_t>(kProgram));
  cu->write_sgpr(waves[0]->sgpr_alloc().base + 1, 0);

  // The load's backing is unavailable, so the scalar pipeline retains it.
  (void)cu->run_issue_cycle(0b01);
  EXPECT_EQ(waves[0]->state(), WfState::VM_RETRY);
  EXPECT_FALSE(cu->issue_cycle_idle());
  translator->read_unavailable = false;
  for (int cycle = 0; cycle < 8 && !cu->issue_cycle_idle(); ++cycle) {
    (void)cu->run_issue_cycle(0);
  }
  EXPECT_TRUE(cu->issue_cycle_idle());
  EXPECT_EQ(cu->read_sgpr(waves[0]->sgpr_alloc().base + 4), kMovS5);
}

TEST_F(ClockedIssueCycleTest, RetriedFetchDoesNotIssue) {
  GpuVm vm;
  auto translator = std::make_shared<RetryingFetchTranslator>();
  const AddressSpaceHandle address_space =
      vm.register_address_space(0, translator, std::make_shared<GpuMemoryPhysicalAccess>(memory));
  ASSERT_TRUE(address_space);
  cu->set_gpu_vm(&vm);
  waves[0]->set_address_space(address_space);

  EXPECT_EQ(cu->run_issue_cycle(0b01), 0u);
  EXPECT_EQ(waves[0]->state(), WfState::RUNNING);
  EXPECT_EQ(waves[0]->pc, kProgram);

  translator->fetch_unavailable = false;
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(waves[0]->pc, kProgram + 4);
  EXPECT_EQ(cu->read_sgpr(waves[0]->sgpr_alloc().base + 5), 7u);
}

TEST(ClockedIssueCycleVskipTest, SkippedInstructionDoesNotIssue) {
  GpuMemory memory{"vskip_memory"};
  L2Cache l2{"vskip_l2"};
  // VSKIP is a CDNA mode bit.
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2, rocjitsu::IsaFamily::Cdna3));
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kVectorProgram + i * 4, i == 0 ? kMoveVector : kNop);
  }
  Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kVectorProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  wave->set_mode_raw(wave->mode_raw() | Wavefront::VSKIP_BIT);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0u);
  EXPECT_EQ(wave->pc, kVectorProgram + 4);
  wave->set_mode_raw(wave->mode_raw() & ~Wavefront::VSKIP_BIT);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(wave->pc, kVectorProgram + 8);
  wave->halt();
}

TEST(ClockedIssueCycleReservationTest, ReservationHandlerSeesEachReservedSlot) {
  GpuMemory memory{"reservation_memory"};
  L2Cache l2{"reservation_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  std::vector<std::pair<uint32_t, uint64_t>> reserved;
  cu->set_wave_reservation_handler([&](Wavefront &wf) {
    reserved.emplace_back(wf.wf_id(), wf.dispatch_generation());
    EXPECT_EQ(wf.state(), WfState::RUNNING);
    EXPECT_EQ(wf.pc, kProgram);
  });
  Wavefront *first = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  Wavefront *second = cu->dispatch_wf(/*wg_id=*/1, kProgram, kSgprs, kVgprs);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_EQ(reserved.size(), 2u);
  EXPECT_EQ(reserved[0].first, 0u);
  EXPECT_EQ(reserved[1].first, 1u);
  // A slot reused after its wave halts is reserved again, with a new generation.
  const uint64_t generation = first->dispatch_generation();
  first->halt();
  // A third workgroup takes the slot the first wave freed.
  ASSERT_EQ(cu->dispatch_wf(/*wg_id=*/2, kProgram, kSgprs, kVgprs), first);
  ASSERT_EQ(reserved.size(), 3u);
  EXPECT_EQ(reserved[2].first, 0u);
  EXPECT_NE(reserved[2].second, generation);
  first->halt();
  second->halt();
}

/// flat_load_b32 v2, v[0:1] (gfx1201).
constexpr std::array<uint32_t, 3> kFlatLoadV2 = {0xEC05007Cu, 0x00000002u, 0x00000000u};
constexpr uint64_t kSharedAperture = uint64_t{1} << 40;
constexpr uint64_t kGlobalData = 0x20000;
constexpr uint32_t kLdsBase = 0x400;
constexpr uint32_t kLanes = 32;

/// What a RoutedMemoryListener saw of each routed access.
struct RoutedAccess {
  std::string_view mnemonic;
  MemoryRoute route = MemoryRoute::UNKNOWN;
  uint32_t wave = 0;
  bool is_load = false;
  bool normalized_to_local = false;
  uint64_t request_lane_mask = 0;
  uint64_t flat_local_lane_mask = 0;
  uint64_t flat_local_oob_lane_mask = 0;
  std::vector<uint64_t> addresses;
  std::vector<uint64_t> pre_routing_addresses;
};

class RecordingListener final : public ComputeUnitCore::RoutedMemoryListener {
public:
  void memory_routed(const MemoryAccessObservation &access, const Instruction & /*inst*/,
                     const Wavefront & /*wf*/) override {
    seen.push_back({
        .mnemonic = access.mnemonic,
        .route = access.route,
        .wave = access.wavefront_id,
        .is_load = access.is_load,
        .normalized_to_local = access.normalized_to_local,
        .request_lane_mask = access.request_lane_mask,
        .flat_local_lane_mask = access.flat_local_lane_mask,
        .flat_local_oob_lane_mask = access.flat_local_oob_lane_mask,
        .addresses = {access.addresses.begin(), access.addresses.end()},
        .pre_routing_addresses = {access.pre_routing_addresses.begin(),
                                  access.pre_routing_addresses.end()},
    });
  }
  std::vector<RoutedAccess> seen;
};

class IssueObserver final : public ExecutionPlugin, public AmdgpuRoutedMemoryIssueObserver {
public:
  IssueObserver() : ExecutionPlugin("issue_observer") {}
  void onAmdgpuRoutedMemoryIssue(const RoutedMemoryIssue &issue, const Instruction &,
                                 Wavefront &) override {
    seen.push_back(issue);
  }
  std::vector<RoutedMemoryIssue> seen;
};

class TrafficObserver final : public ExecutionPlugin {
public:
  explicit TrafficObserver(bool subscribed)
      : ExecutionPlugin("traffic_observer"), subscribed_(subscribed) {}
  bool observes_memory_routing() const override { return true; }
  bool observes_hot_hooks_for_wavefront(const Wavefront *) const override { return subscribed_; }
  void onAmdgpuMemoryAccessRouted(const MemoryAccessObservation &access, const Instruction &inst,
                                  Wavefront &wf) override {
    recorder.memory_routed(access, inst, wf);
  }
  RecordingListener recorder;

private:
  bool subscribed_;
};

/// Run a FLAT load of @p address + 4 * lane from every lane, with @p listener
/// set, until its wait counter drains; @p loaded receives each lane's v2.
/// Global memory at kGlobalData holds 0x100 + lane, and the wave's 128-byte
/// LDS allocation at kLdsBase holds 0x200 + lane.
void run_flat_load(uint64_t address, RecordingListener *listener,
                   std::array<uint32_t, kLanes> &loaded,
                   std::shared_ptr<ExecutionPluginGroup> plugins = nullptr) {
  GpuMemory memory{"routed_memory"};
  L2Cache l2{"routed_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  if (plugins) {
    cu->set_plugin_group(std::move(plugins));
  }
  cu->set_routed_memory_listener(listener);
  cu->set_apertures(kSharedAperture, kSharedAperture + 0xffffffff, 0, 0);
  for (size_t i = 0; i < kFlatLoadV2.size(); ++i) {
    memory.write32(kProgram + i * 4, kFlatLoadV2[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kProgram + (kFlatLoadV2.size() + i) * 4, kEndpgm);
  }
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    memory.write32(kGlobalData + lane * 4, 0x100 + lane);
  }
  Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  wave->set_lds_base(kLdsBase);
  wave->set_lds_size(kLanes * 4);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    cu->lds().write32(kLdsBase + lane * 4, 0x200 + lane);
  }
  wave->set_exec(0xffffffffu);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    cu->write_vgpr(wave->vgpr_alloc().base + 0, lane, static_cast<uint32_t>(address + lane * 4));
    cu->write_vgpr(wave->vgpr_alloc().base + 1, lane, static_cast<uint32_t>(address >> 32));
    cu->write_vgpr(wave->vgpr_alloc().base + 2, lane, 0xdeadbeefu);
  }
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  for (unsigned cycle = 0; cycle < 64 && !wave->wait_counters().empty(); ++cycle) {
    cu->run_issue_cycle(0);
  }
  ASSERT_TRUE(wave->wait_counters().empty());
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    loaded[lane] = cu->read_vgpr(wave->vgpr_alloc().base + 2, lane);
  }
  wave->halt();
}

TEST(ClockedRoutedMemoryTest, ListenerSeesAGlobalAccessWithItsLaneAddresses) {
  RecordingListener listener;
  std::array<uint32_t, kLanes> loaded{};
  ASSERT_NO_FATAL_FAILURE(run_flat_load(kGlobalData, &listener, loaded));
  ASSERT_EQ(listener.seen.size(), 1u);
  const RoutedAccess &access = listener.seen[0];
  EXPECT_EQ(access.route, MemoryRoute::GLOBAL);
  EXPECT_EQ(access.wave, 0u);
  EXPECT_TRUE(access.is_load);
  EXPECT_FALSE(access.normalized_to_local);
  EXPECT_EQ(access.request_lane_mask, 0xffffffffu);
  ASSERT_EQ(access.addresses.size(), kLanes);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    EXPECT_EQ(access.addresses[lane], kGlobalData + lane * 4) << "lane " << lane;
    EXPECT_EQ(loaded[lane], 0x100 + lane) << "lane " << lane;
  }
  EXPECT_TRUE(access.pre_routing_addresses.empty());
}

TEST(ClockedRoutedMemoryTest, ListenerSeesASharedApertureAccessAsLds) {
  // The listener runs after the FLAT rewrite: it sees the LDS route, and
  // each lane's LDS address, with the aperture addresses it came from.
  RecordingListener listener;
  std::array<uint32_t, kLanes> loaded{};
  ASSERT_NO_FATAL_FAILURE(run_flat_load(kSharedAperture, &listener, loaded));
  ASSERT_EQ(listener.seen.size(), 1u);
  const RoutedAccess &access = listener.seen[0];
  EXPECT_EQ(access.route, MemoryRoute::LOCAL);
  EXPECT_TRUE(access.normalized_to_local);
  EXPECT_EQ(access.flat_local_lane_mask, 0xffffffffu);
  EXPECT_EQ(access.flat_local_oob_lane_mask, 0u);
  ASSERT_EQ(access.addresses.size(), kLanes);
  ASSERT_EQ(access.pre_routing_addresses.size(), kLanes);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    EXPECT_EQ(access.addresses[lane], kLdsBase + lane * 4) << "lane " << lane;
    EXPECT_EQ(access.pre_routing_addresses[lane], kSharedAperture + lane * 4) << "lane " << lane;
    EXPECT_EQ(loaded[lane], 0x200 + lane) << "lane " << lane;
  }
}

TEST(ClockedRoutedMemoryTest, IssueAndTrafficObserversHaveSeparateSubscriptions) {
  struct Case {
    bool issue;
    bool traffic;
    bool listener;
  };
  // The 17-bit wrap distinguishes saving the original address from adding
  // the aperture base back to the effective LDS offset.
  constexpr uint64_t original = kSharedAperture + (uint64_t{1} << 17);
  for (const auto [issue, traffic, listen] : {Case{true, false, false}, Case{false, true, false},
                                              Case{true, true, true}, Case{true, false, true}}) {
    SCOPED_TRACE(::testing::Message() << issue << ", " << traffic << ", " << listen);
    auto plugins = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto dependencies = std::make_unique<IssueObserver>();
    auto *dependencies_ptr = dependencies.get();
    if (issue) {
      ASSERT_TRUE(plugins->add(std::move(dependencies)));
    }
    auto traffic_plugin = std::make_unique<TrafficObserver>(traffic);
    auto *traffic_ptr = traffic_plugin.get();
    ASSERT_TRUE(plugins->add(std::move(traffic_plugin)));
    RecordingListener listener;
    std::array<uint32_t, kLanes> loaded{};
    ASSERT_NO_FATAL_FAILURE(run_flat_load(original, listen ? &listener : nullptr, loaded, plugins));

    ASSERT_EQ(dependencies_ptr->seen.size(), issue ? 1u : 0u);
    if (issue) {
      const auto &routed = dependencies_ptr->seen.front();
      EXPECT_EQ(routed.route, MemoryRoute::LOCAL);
      EXPECT_EQ(routed.decoded_space, DecodedMemorySpace::FLAT);
      EXPECT_TRUE(routed.normalized_to_local);
      EXPECT_EQ(routed.request_lane_mask, 0xffffffffu);
      EXPECT_EQ(routed.flat_local_lane_mask, 0xffffffffu);
      ASSERT_TRUE(routed.lds_allocation);
      EXPECT_EQ(routed.lds_allocation->begin, kLdsBase);
      EXPECT_EQ(routed.lds_allocation->end, kLdsBase + kLanes * 4);
    }
    ASSERT_EQ(traffic_ptr->recorder.seen.size(), traffic ? 1u : 0u);
    ASSERT_EQ(listener.seen.size(), listen ? 1u : 0u);
    for (const auto *recorder : {&traffic_ptr->recorder, &listener}) {
      for (const auto &access : recorder->seen) {
        EXPECT_EQ(access.mnemonic, "flat_load_b32");
        EXPECT_EQ(access.route, MemoryRoute::LOCAL);
        ASSERT_EQ(access.addresses.size(), kLanes);
        ASSERT_EQ(access.pre_routing_addresses.size(), kLanes);
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
          EXPECT_EQ(access.addresses[lane], kLdsBase + lane * 4);
          EXPECT_EQ(access.pre_routing_addresses[lane], original + lane * 4);
        }
      }
    }
    EXPECT_EQ(loaded[0], 0x200u);
    EXPECT_EQ(loaded[kLanes - 1], 0x200u + kLanes - 1);
  }
}

TEST(ClockedRoutedMemoryTest, ListenerLeavesAnOrderedCountInBounds) {
  // ds_ordered_count v2, v1 offset1:3 gds (gfx1030): add v1 to the counter, release, done.
  constexpr std::array<uint32_t, 2> kOrderedCountV2 = {0xD8FE0300u, 0x02000001u};
  for (auto wait_diagnostics : {MemoryWaitDiagnostics::Off, MemoryWaitDiagnostics::Warn}) {
    SCOPED_TRACE(wait_diagnostics == MemoryWaitDiagnostics::Off ? "wait checks off"
                                                                : "wait checks on");
    GpuMemory memory{"ordered_memory"};
    L2Cache l2{"ordered_l2"};
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2, rocjitsu::IsaFamily::Rdna2, wait_diagnostics));
    RecordingListener listener;
    cu->set_routed_memory_listener(&listener);
    for (size_t i = 0; i < kOrderedCountV2.size(); ++i) {
      memory.write32(kProgram + i * 4, kOrderedCountV2[i]);
    }
    for (size_t i = 0; i < 4; ++i) {
      memory.write32(kProgram + (kOrderedCountV2.size() + i) * 4, kEndpgm);
    }
    Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs, kLanes);
    ASSERT_NE(wave, nullptr);
    // M0's low bits name the ordered wave (0), not a GDS allocation. Read as
    // one, they would put every lane out of range and raise MEM_VIOL. The
    // listener, and wait checks on their own, make the CU check GDS ranges.
    wave->set_mode_raw(wave->mode_raw() | Wavefront::kRdna2MemoryViolationEnable);
    wave->set_m0(0);
    wave->set_exec(0xffffffffu);
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      cu->write_vgpr(wave->vgpr_alloc().base + 1, lane, 5);
      cu->write_vgpr(wave->vgpr_alloc().base + 2, lane, 0xdeadbeefu);
    }
    EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
    for (unsigned cycle = 0; cycle < 64 && !wave->wait_counters().empty(); ++cycle) {
      cu->run_issue_cycle(0);
    }
    EXPECT_TRUE(wave->wait_counters().empty());
    EXPECT_EQ(wave->trapsts() & (1u << 8), 0u) << "TRAPSTS.MEM_VIOL";
    ASSERT_EQ(listener.seen.size(), 1u);
    EXPECT_EQ(listener.seen[0].route, MemoryRoute::LOCAL);
    // The counter starts at zero.
    EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 2, 0), 0u);
    wave->halt();
  }
}

TEST(ClockedRoutedMemoryTest, NoListenerRoutesAsBefore) {
  std::array<uint32_t, kLanes> loaded{};
  ASSERT_NO_FATAL_FAILURE(run_flat_load(kGlobalData, nullptr, loaded));
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    EXPECT_EQ(loaded[lane], 0x100 + lane) << "lane " << lane;
  }
}

} // namespace
