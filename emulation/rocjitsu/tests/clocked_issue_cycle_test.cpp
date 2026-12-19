// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file clocked_issue_cycle_test.cpp
/// @brief ComputeUnitCore::run_issue_cycle(): the per-cycle entry point for a
/// clocked driver that chooses which waves issue.

#include "compute_unit_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/instruction_timing.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/memory_wait_scoreboard.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront_slot.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_memory_access.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "rocjitsu/vm/plugins/memory_access_observation.h"
#include "simdojo/sim/clock_domain.h"
#include "simdojo/sim/simulation.h"
#include "util/statistics.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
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
             MemoryWaitDiagnostics wait_diagnostics = MemoryWaitDiagnostics::Warn,
             simdojo::ExecMode mode = simdojo::ExecMode::FUNCTIONAL) {
  l2.set_backing_memory(&memory);
  ComputeUnitCore::Config config{};
  config.arch = arch;
  config.memory_wait_diagnostics = wait_diagnostics;
  config.num_wf_slots = kSlots;
  config.sgprs_per_wf = kSgprs;
  config.vgprs_per_wf = kVgprs;
  config.lds_size_kb = 64;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "clocked_cu", config, &memory, &l2, mode));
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

void expect_shader_reads(IsaFamily arch, simdojo::Tick phase, simdojo::Tick restored_ticks,
                         uint64_t restored_cycles) {
  const auto domain = simdojo::ClockDomain::create("shader", 3'000'000'000, phase);
  ASSERT_TRUE(domain.succeeded());
  const auto &clock = domain.value();
  for (uint32_t threads : {1u, 2u}) {
    SCOPED_TRACE(threads);
    GpuMemory memory{"memory"};
    L2Cache l2{"l2"};
    std::unique_ptr<ComputeUnitCore> unit;
    ASSERT_NO_FATAL_FAILURE(
        make_cu(unit, memory, l2, arch, MemoryWaitDiagnostics::Warn, simdojo::ExecMode::CLOCKED));
    auto *cu = unit.get();
    ASSERT_TRUE(cu->bind_issue_driver(clock, [] {}).succeeded());
    cu->restore_model_realtime(restored_ticks);
    cu->restore_cycle_count(41);
    for (uint8_t i = 0; i < 3; ++i) {
      const auto dest = static_cast<uint8_t>(i * 2);
      if (arch == IsaFamily::Cdna5) {
        const auto read = cdna5::build_sop1(cdna5::kSGetShaderCyclesU64, {.sdst = dest});
        memory.write32(kProgram + i * 4, read[0]);
      } else {
        const auto read = cdna3::build_smem(cdna3::kSMemtime, {.sdata = dest});
        memory.write32(kProgram + i * 8, read[0]);
        memory.write32(kProgram + i * 8 + 4, read[1]);
      }
    }

    simdojo::SimulationEngine engine({.num_threads = threads});
    auto root = std::make_unique<simdojo::CompositeComponent>("root");
    root->add_child(std::move(unit));
    engine.topology().set_root(std::move(root));
    ASSERT_TRUE(engine.topology()
                    .partition_manual(
                        threads, [&](simdojo::Component *c) { return c == cu ? threads - 1 : 0; })
                    .succeeded());
    ASSERT_TRUE(engine.create().succeeded());
    Wavefront *wave = cu->dispatch_wf(0, kProgram, kSgprs, kVgprs);
    ASSERT_NE(wave, nullptr);

    constexpr uint64_t kFirstEdge = 301;
    uint64_t edge = kFirstEdge;
    simdojo::Event issue(
        cu, simdojo::EventType::TIMER_CALLBACK, [&](simdojo::Tick now, simdojo::Message *) {
          if (edge == kFirstEdge) {
            wave->delay_nop_issue(1);
            cu->skip_idle_issue_cycles(1);
          }
          EXPECT_EQ(cu->run_issue_cycle(1), 1u);
          EXPECT_EQ(wave->cu().shader_cycles(), restored_cycles + edge);
          EXPECT_EQ(wave->realtime_timestamp(),
                    (restored_ticks + now) / (simdojo::TICKS_PER_SECOND / 1'000'000'000));
          ++edge;
        });
    simdojo::Event later(engine.topology().root(), simdojo::EventType::TIMER_CALLBACK);
    for (unsigned i = 0; i < 3; ++i) {
      engine.schedule_event(&issue, clock.edge(kFirstEdge + i));
    }
    engine.schedule_event(&later, clock.edge(999));
    ASSERT_EQ(engine.run().reason, simdojo::ExitReason::COMPLETED);

    EXPECT_EQ(cu->cycle_count(), 45u);
    for (unsigned i = 0; i < 3; ++i) {
      const auto read =
          wave->debug_read_sgpr(i * 2) | (uint64_t{wave->debug_read_sgpr(i * 2 + 1)} << 32);
      EXPECT_EQ(read, restored_cycles + kFirstEdge + i) << "read " << i;
    }
    if (threads > 1) {
      // Only partition zero advanced past the shader's last edge.
      EXPECT_EQ(engine.global_time(), clock.edge(999));
      EXPECT_EQ(cu->model_realtime_timestamp(), restored_ticks + clock.edge(kFirstEdge + 2));
    }
    wave->halt();
  }
}

TEST(ClockedShaderTimeTest, SamplesTheIssuePartitionAndPreservesRelativeNopDelays) {
  expect_shader_reads(IsaFamily::Cdna3, 1700, 2 * simdojo::TICKS_PER_SECOND, 6'000'000'000);
}

TEST(ClockedShaderTimeTest, Gfx1250ReadsCyclesOnSuccessiveIssueEdges) {
  expect_shader_reads(IsaFamily::Cdna5, 1700, 0, 0);
}

TEST(ClockedShaderTimeTest, FractionalEpochPreservesUnitIncrements) {
  // With phase one, edge one of a 3 GHz domain falls at tick 334.
  for (const auto arch : {IsaFamily::Cdna3, IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    expect_shader_reads(arch, 1, 2 * simdojo::TICKS_PER_SECOND + 334, 6'000'000'001);
  }
}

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

TEST_F(ClockedIssueCycleTest, RecordsOnlyWhatIssuedAndOwnsTheEncoding) {
  std::array<ComputeUnitCore::IssueRecord, kSlots> records;
  EXPECT_EQ(cu->run_issue_cycle(1, records), 1u);
  const auto &first = records[0];
  EXPECT_EQ(first.pc, kProgram);
  EXPECT_EQ(first.generation, waves[0]->dispatch_generation());
  ASSERT_EQ(first.encoding().size(), 1u);
  EXPECT_EQ(first.encoding()[0], kMovS5);
  EXPECT_EQ(first.charges.size, 0);
  EXPECT_EQ(records[1].word_count, 0u);
  EXPECT_EQ(cu->run_issue_cycle(2, records), 2u);
  memory.write32(kProgram, kEndpgm);
  EXPECT_EQ(first.encoding()[0], kMovS5);
}

TEST_F(ClockedIssueCycleTest, FlatAllocatesBothCountersButOnlyAddressedDomainsRespond) {
  constexpr uint32_t address = 0x70000;
  // flat_load_b32 v0, v[2:3] from global memory, then an ordinary ALU instruction.
  memory.write32(kVectorProgram, 0xec05007c);
  memory.write32(kVectorProgram + 4, 0);
  memory.write32(kVectorProgram + 8, 2);
  memory.write32(kVectorProgram + 12, kMovS5);
  memory.write32(address, 42);
  Wavefront &wave = *waves[0];
  wave.pc = kVectorProgram;
  wave.set_exec(1);
  const uint32_t base = wave.vgpr_alloc().base;
  cu->write_vgpr(base + 2, 0, address);
  cu->write_vgpr(base + 3, 0, 0);
  std::array<ComputeUnitCore::IssueRecord, kSlots> records;
  ASSERT_EQ(cu->run_issue_cycle(1, records), 1u);
  EXPECT_EQ(cu->read_vgpr(base, 0), 42u);
  EXPECT_EQ(records[0].charges.size, 2);
  ASSERT_EQ(records[0].response_tokens().size, 1);
  EXPECT_EQ(records[0].response_tokens().types[0], WaitCounterType::LOADCNT);
  ASSERT_EQ(cu->run_issue_cycle(1, records), 1u);
  EXPECT_EQ(records[0].charges.size, 0);
  EXPECT_EQ(records[0].response_tokens().size, 0);
}

TEST_F(ClockedIssueCycleTest, RetirementStaysOnTheProducingThread) {
  waves[0]->set_dispatch_id(7);
  cu->begin_workgroup(7, 0, 1);
  unsigned completed = 0;
  const auto owner = std::this_thread::get_id();
  cu->set_retirement_handler([&](std::span<const ComputeUnitCore::RetiredWorkgroup> groups) {
    EXPECT_EQ(std::this_thread::get_id(), owner);
    ASSERT_EQ(groups.size(), 1u);
    EXPECT_EQ(groups.front().dispatch_id, 7u);
    ++completed;
  });
  cu->set_notification_flush_hook_for_testing([&] {
    // Queue teardown can take a wave guard between unlock and publication.
    std::thread teardown([&] { cu->with_wave_state_locked([] {}); });
    teardown.join();
    EXPECT_EQ(completed, 0u);
  });
  cu->with_wave_state_locked([&] { waves[0]->halt(); });
  EXPECT_EQ(completed, 1u);
  cu->set_retirement_handler({});
}

TEST_F(ClockedIssueCycleTest, IdleAdvanceHonorsNopSleepAndReadyWaiters) {
  waves[0]->delay_nop_issue(3);
  waves[0]->set_sleep_cycles(5);
  waves[1]->set_sleep_cycles(Wavefront::kSleepForever);
  ASSERT_TRUE(cu->issue_cycle_idle());
  cu->skip_idle_issue_cycles(5);
  EXPECT_EQ(cu->cycle_count(), 5u);
  EXPECT_EQ(waves[0]->sleep_cycles(), 3u);
  EXPECT_EQ(waves[1]->sleep_cycles(), Wavefront::kSleepForever);
  waves[0]->set_debug_suspended(true);
  cu->skip_idle_issue_cycles(10);
  EXPECT_EQ(waves[0]->sleep_cycles(), 3u);
  waves[0]->set_debug_suspended(false);
  waves[0]->set_state(WfState::WAITCNT);
  EXPECT_FALSE(cu->issue_cycle_idle());
  cu->run_issue_cycle(0);
  EXPECT_EQ(waves[0]->state(), WfState::RUNNING);
  waves[1]->set_state(WfState::BARRIER);
  EXPECT_FALSE(cu->issue_cycle_idle());
}

TEST_F(ClockedIssueCycleTest, HeldSlotsStayDormantAcrossPausesAndRejectStaleLaunches) {
  waves[0]->halt();
  const uint64_t old = waves[1]->dispatch_generation();
  waves[1]->halt();
  std::array<Wavefront *, kSlots> held;
  ASSERT_EQ(cu->dispatch_wfs(held, 0, kProgram, kSgprs, kVgprs, 0, UINT32_MAX,
                             ComputeUnitCore::Launch::Held),
            kSlots);
  auto &wave = *held[1];
  EXPECT_TRUE(cu->has_active_wfs());
  EXPECT_FALSE(cu->has_runnable_wfs());
  wave.set_runtime_suspended(true);
  EXPECT_FALSE(cu->has_runnable_wfs());
  wave.set_runtime_suspended(false);
  wave.set_debug_suspended(true);
  EXPECT_FALSE(cu->has_runnable_wfs());
  wave.set_debug_suspended(false);
  EXPECT_FALSE(cu->has_runnable_wfs());
  EXPECT_FALSE(cu->launch_wave(wave, old));
  EXPECT_EQ(cu->run_issue_cycle(3), 0u);
  EXPECT_TRUE(cu->launch_wave(wave, wave.dispatch_generation()));
  EXPECT_FALSE(cu->launch_wave(wave, wave.dispatch_generation()));
  EXPECT_TRUE(cu->has_runnable_wfs());
  EXPECT_EQ(cu->run_issue_cycle(3), 2u);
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

/// Identity translation whose data accesses at or above kGlobalData end in
/// @c data_outcome.
class DataOutcomeTranslator final : public AddressSpaceTranslator {
public:
  explicit DataOutcomeTranslator(VmAccessOutcome outcome) : data_outcome(outcome) {}

  VmTranslationResult translate(uint64_t address, std::size_t size,
                                VmAccessKind access) const override {
    if (access != VmAccessKind::Execute && address >= kGlobalData &&
        data_outcome != VmAccessOutcome::Complete) {
      return {.outcome = data_outcome, .translation = {}};
    }
    return identity_.translate(address, size, access);
  }

  VmAccessOutcome data_outcome;

private:
  IdentityAddressSpaceTranslator identity_;
};

/// Load the FLAT load program into @p memory and dispatch it on @p cu, every
/// lane loading @p address + 4 * lane.
void dispatch_flat_load(ComputeUnitCore &cu, GpuMemory &memory, uint64_t address,
                        Wavefront *&wave) {
  cu.set_apertures(kSharedAperture, kSharedAperture + 0xffffffff, 0, 0);
  for (size_t i = 0; i < kFlatLoadV2.size(); ++i) {
    memory.write32(kProgram + i * 4, kFlatLoadV2[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kProgram + (kFlatLoadV2.size() + i) * 4, kEndpgm);
  }
  wave = cu.dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  wave->set_exec(0xffffffffu);
  for (uint32_t lane = 0; lane < 32; ++lane) {
    cu.write_vgpr(wave->vgpr_alloc().base + 0, lane, static_cast<uint32_t>(address + lane * 4));
    cu.write_vgpr(wave->vgpr_alloc().base + 1, lane, static_cast<uint32_t>(address >> 32));
  }
}

/// Issue a FLAT load of @p address from every lane; @p charges receives what
/// it charged. Data accesses end in @p outcome.
void flat_load_charges(uint64_t address, MemoryPipeline::WaitCounterTokens &charges,
                       VmAccessOutcome outcome = VmAccessOutcome::Complete) {
  GpuMemory memory{"flat_memory"};
  L2Cache l2{"flat_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  GpuVm vm;
  const AddressSpaceHandle address_space =
      vm.register_address_space(0, std::make_shared<DataOutcomeTranslator>(outcome),
                                std::make_shared<GpuMemoryPhysicalAccess>(memory));
  ASSERT_TRUE(address_space);
  cu->set_gpu_vm(&vm);
  Wavefront *wave = nullptr;
  ASSERT_NO_FATAL_FAILURE(dispatch_flat_load(*cu, memory, address, wave));
  wave->set_address_space(address_space);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  charges = cu->issue_charges(0);
  if (!wave->is_halted()) {
    wave->halt();
  }
}

/// The counters in @p tokens, sorted.
std::vector<WaitCounterType> sorted_counters(const MemoryPipeline::WaitCounterTokens &tokens) {
  std::vector<WaitCounterType> types(tokens.types.begin(), tokens.types.begin() + tokens.size);
  std::ranges::sort(types);
  return types;
}

/// The counters an RDNA FLAT load charges wherever its addresses route: its
/// route issues both counter domains.
std::vector<WaitCounterType> flat_load_counters() {
  return sorted_counters({.types = {WaitCounterType::LOADCNT, WaitCounterType::DSCNT}, .size = 2});
}

TEST(ClockedIssueChargesTest, FlatReportsTheCountersItsRouteCharged) {
  for (const uint64_t address : {kGlobalData, kSharedAperture}) {
    MemoryPipeline::WaitCounterTokens charges;
    ASSERT_NO_FATAL_FAILURE(flat_load_charges(address, charges));
    EXPECT_EQ(sorted_counters(charges), flat_load_counters()) << "address " << address;
  }
}

TEST(ClockedIssueChargesTest, ARetriedAccessKeepsItsCharge) {
  // The pipeline retains an access that cannot proceed yet, with its counters.
  MemoryPipeline::WaitCounterTokens charges;
  ASSERT_NO_FATAL_FAILURE(flat_load_charges(kGlobalData, charges, VmAccessOutcome::Unavailable));
  EXPECT_EQ(sorted_counters(charges), flat_load_counters());
}

TEST(ClockedIssueChargesTest, AFaultedAccessChargesNothing) {
  // A faulted access releases the counters it took, so it charged none.
  MemoryPipeline::WaitCounterTokens charges;
  ASSERT_NO_FATAL_FAILURE(flat_load_charges(kGlobalData, charges, VmAccessOutcome::Faulted));
  EXPECT_EQ(charges.size, 0u);
}

TEST(ClockedIssueChargesTest, AFaultedFlatLoadHasNoResponse) {
  GpuMemory memory{"flat_memory"};
  L2Cache l2{"flat_l2"};
  GpuVm vm;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  const auto address_space = vm.register_address_space(
      0, std::make_shared<DataOutcomeTranslator>(VmAccessOutcome::Faulted),
      std::make_shared<GpuMemoryPhysicalAccess>(memory));
  ASSERT_TRUE(address_space);
  cu->set_gpu_vm(&vm);
  Wavefront *wave = nullptr;
  ASSERT_NO_FATAL_FAILURE(dispatch_flat_load(*cu, memory, kGlobalData, wave));
  wave->set_address_space(address_space);
  std::array<ComputeUnitCore::IssueRecord, kSlots> records;
  EXPECT_EQ(cu->run_issue_cycle(1, records), 1u);
  EXPECT_EQ(records[0].charges.size, 0);
  EXPECT_EQ(records[0].response_tokens().size, 0);
  if (!wave->is_halted()) {
    wave->halt();
  }
}

TEST(ClockedIssueChargesTest, EachInstructionStartsAFreshRecord) {
  // The clocked driver issues instruction after instruction from a slot; the
  // record holds only the latest one's charges.
  GpuMemory memory{"fresh_memory"};
  L2Cache l2{"fresh_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  std::vector<uint32_t> words;
  for (int i = 0; i < 12; ++i) {
    words.insert(words.end(), kFlatLoadV2.begin(), kFlatLoadV2.end());
  }
  for (size_t i = 0; i < words.size(); ++i) {
    memory.write32(kProgram + i * 4, words[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kProgram + (words.size() + i) * 4, kEndpgm);
  }
  Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  wave->set_exec(0xffffffffu);
  for (uint32_t lane = 0; lane < 32; ++lane) {
    cu->write_vgpr(wave->vgpr_alloc().base + 0, lane, kGlobalData + lane * 4);
    cu->write_vgpr(wave->vgpr_alloc().base + 1, lane, 0);
  }
  for (int i = 0; i < 12; ++i) {
    EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  }
  EXPECT_EQ(sorted_counters(cu->issue_charges(0)), flat_load_counters());
  wave->halt();
}

TEST(ClockedIssueChargesTest, FunctionalExecutionRecordsNothing) {
  // Only run_issue_cycle() records; step() issues the same load and leaves
  // the record empty.
  GpuMemory memory{"functional_memory"};
  L2Cache l2{"functional_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  Wavefront *wave = nullptr;
  ASSERT_NO_FATAL_FAILURE(dispatch_flat_load(*cu, memory, kGlobalData, wave));
  static_cast<void>(cu->step());
  EXPECT_EQ(wave->pc, kProgram + kFlatLoadV2.size() * 4);
  EXPECT_EQ(cu->issue_charges(0).size, 0u);
  EXPECT_TRUE(cu->issued_instruction(0).encoding.empty());
  if (!wave->is_halted()) {
    wave->halt();
  }
}

TEST_F(ClockedIssueCycleTest, ScalarInstructionChargesNothing) {
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(cu->issue_charges(0).size, 0u);
  EXPECT_EQ(cu->issue_charges(kSlots).size, 0u) << "a slot the CU lacks";
}

/// The counters a clocked driver reserves for @p encoding on @p arch, sorted.
std::vector<WaitCounterType> reserved_counters(rocjitsu::IsaFamily arch,
                                               std::span<const uint32_t> encoding) {
  const std::unique_ptr<Decoder> decoder = Decoder::create(arch);
  EXPECT_NE(decoder, nullptr);
  if (!decoder) {
    return {};
  }
  std::array<uint32_t, 4> words{};
  std::ranges::copy(encoding, words.begin());
  DecodeResult decoded = decoder->decode(words.data());
  EXPECT_TRUE(decoded.succeeded());
  if (!decoded.succeeded()) {
    return {};
  }
  const auto timing = InstructionTiming::classify(std::move(decoded.value()), arch, kProgram, 32);
  EXPECT_TRUE(timing.has_value());
  return timing ? sorted_counters(timing->counters) : std::vector<WaitCounterType>{};
}

/// Issue the one instruction @p encoding on an @p arch CU, from a wave whose
/// EXEC is @p exec in a workgroup of @p waves waves; @p charges receives what
/// it charged.
void issue_charges(rocjitsu::IsaFamily arch, std::span<const uint32_t> encoding, uint64_t exec,
                   MemoryPipeline::WaitCounterTokens &charges, uint32_t waves = 1) {
  GpuMemory memory{"issue_memory"};
  L2Cache l2{"issue_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2, arch));
  for (size_t i = 0; i < encoding.size(); ++i) {
    memory.write32(kProgram + i * 4, encoding[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kProgram + (encoding.size() + i) * 4, kEndpgm);
  }
  if (waves > 1) {
    cu->begin_workgroup(0, 0, waves);
  }
  std::vector<Wavefront *> members;
  for (uint32_t i = 0; i < waves; ++i) {
    members.push_back(cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs));
    ASSERT_NE(members.back(), nullptr);
    members.back()->set_exec(exec);
  }
  Wavefront *wave = members.front();
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  // The instruction executed and the wave moved on.
  EXPECT_EQ(wave->pc, kProgram + encoding.size() * 4);
  EXPECT_FALSE(wave->is_halted());
  charges = cu->issue_charges(0);
  for (Wavefront *member : members) {
    if (!member->is_halted()) {
      member->halt();
    }
  }
}

TEST(ClockedIssueChargesTest, InlineInstructionsReportWhatTheyCount) {
  // These count against wait counters but complete as they execute, outside
  // the memory pipeline; each reports what a clocked driver reserved for it.
  struct Case {
    std::string_view name;
    std::vector<uint32_t> encoding;
    std::vector<WaitCounterType> counters;
  };
  const std::array cases{
      // s_sendmsg_rtn_b32 s4, sendmsg(MSG_RTN_GET_DOORBELL): the send and the
      // returned value.
      Case{"s_sendmsg_rtn_b32", {0xBE844C80u}, {WaitCounterType::KMCNT, WaitCounterType::KMCNT}},
      // ds_bpermute_b32 v2, v0, v1.
      Case{"ds_bpermute_b32", {0xDACC0000u, 0x02000100u}, {WaitCounterType::DSCNT}},
  };
  for (const Case &test : cases) {
    SCOPED_TRACE(test.name);
    MemoryPipeline::WaitCounterTokens charges;
    ASSERT_NO_FATAL_FAILURE(
        issue_charges(rocjitsu::IsaFamily::Rdna4, test.encoding, 0xffffffffu, charges));
    EXPECT_EQ(sorted_counters(charges), test.counters);
    EXPECT_EQ(sorted_counters(charges),
              reserved_counters(rocjitsu::IsaFamily::Rdna4, test.encoding));
  }
}

TEST(ClockedIssueChargesTest, InlineInstructionsCountAsTheWaitCheckerDoes) {
  // Without decoded counter obligations, an inline instruction counts what the
  // wait checker's per-operation rules say, on its architecture's counters.
  struct Case {
    std::string_view name;
    rocjitsu::IsaFamily arch;
    std::vector<uint32_t> encoding;
    std::vector<WaitCounterType> counters;
    uint32_t waves = 1;
  };
  using enum rocjitsu::IsaFamily;
  constexpr std::array<uint32_t, 3> kGlobalWb{0xEE0B007Cu, 0, 0};
  constexpr std::array<uint32_t, 3> kGlobalWbinv{0xEE13C07Cu, 0, 0};
  const std::array cases{
      Case{"s_barrier_signal_isfirst -1", Rdna4, {0xBE804FC1u}, {WaitCounterType::KMCNT}, 2},
      Case{"s_get_barrier_state s2, -1", Rdna4, {0xBE8250C1u}, {WaitCounterType::KMCNT}},
      Case{"s_sendmsg sendmsg(MSG_INTERRUPT)", Rdna4, {0xBFB60001u}, {WaitCounterType::KMCNT}},
      Case{"s_sendmsg sendmsg(MSG_INTERRUPT)", Cdna3, {0xBF900001u}, {WaitCounterType::LGKMCNT}},
      Case{"global_wb", Rdna4, {kGlobalWb.begin(), kGlobalWb.end()}, {WaitCounterType::STORECNT}},
      Case{"global_wbinv",
           Rdna4,
           {kGlobalWbinv.begin(), kGlobalWbinv.end()},
           {WaitCounterType::STORECNT}},
      Case{"global_wb", Cdna5, {kGlobalWb.begin(), kGlobalWb.end()}, {WaitCounterType::STORECNT}},
      Case{"global_wbinv",
           Cdna5,
           {kGlobalWbinv.begin(), kGlobalWbinv.end()},
           {WaitCounterType::STORECNT}},
      Case{"ds_param_load v1, attr0.x", Rdna4, {0xCE000001u}, {WaitCounterType::EXPCNT}},
      // A prefetch needs no completion wait.
      Case{"s_prefetch_data s[0:1], 0x0, null, 1", Rdna4, {0xF404C040u, 0xF8000000u}, {}},
  };
  for (const Case &test : cases) {
    SCOPED_TRACE(testing::Message() << test.name << " on " << static_cast<int>(test.arch));
    MemoryPipeline::WaitCounterTokens charges;
    ASSERT_NO_FATAL_FAILURE(
        issue_charges(test.arch, test.encoding, 0xffffffffu, charges, test.waves));
    EXPECT_EQ(sorted_counters(charges), test.counters);
    EXPECT_EQ(reserved_counters(test.arch, test.encoding), test.counters);
  }
}

TEST(ClockedIssueChargesTest, ASingleWaveFirstSignalChargesNothing) {
  // RDNA4 treats a barrier signal in a single-wave workgroup as a no-op: it
  // writes no SCC and counts nothing, though a driver reserved its KMCNT.
  constexpr std::array<uint32_t, 1> kSignal{0xBE804FC1u}; // s_barrier_signal_isfirst -1
  MemoryPipeline::WaitCounterTokens charges;
  ASSERT_NO_FATAL_FAILURE(issue_charges(rocjitsu::IsaFamily::Rdna4, kSignal, 1, charges));
  EXPECT_EQ(charges.size, 0u);
  EXPECT_EQ(reserved_counters(rocjitsu::IsaFamily::Rdna4, kSignal),
            std::vector{WaitCounterType::KMCNT});
}

TEST(ClockedIssueChargesTest, AFirstSignalHoldsAKmcntWaitUntilItsResponse) {
  // From a two-wave RDNA4 workgroup:
  //   s_barrier_signal_isfirst -1
  //   s_wait_kmcnt 0
  // The wait holds in the slot until the signal's modeled response returns.
  constexpr uint32_t kSignal = 0xBE804FC1u;
  GpuMemory memory{"signal_memory"};
  L2Cache l2{"signal_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  WavefrontSlots slots(*cu, 0);
  const std::array<uint32_t, 4> code{kSignal, 0xBFC70000u /* s_wait_kmcnt 0 */, kEndpgm, kEndpgm};
  for (size_t i = 0; i < code.size(); ++i) {
    memory.write32(kProgram + i * 4, code[i]);
  }
  cu->begin_workgroup(0, 0, 2);
  Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  Wavefront *peer = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(peer, nullptr);
  WavefrontSlot &slot = slots[wave->wf_id()];
  ASSERT_TRUE(slot.active());

  const std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  std::array<uint32_t, 4> words{kSignal};
  DecodeResult decoded = decoder->decode(words.data());
  ASSERT_TRUE(decoded.succeeded());
  const auto signal = InstructionTiming::classify(std::move(decoded.value()),
                                                  rocjitsu::IsaFamily::Rdna4, kProgram, 32);
  ASSERT_TRUE(signal.has_value());
  slot.reserve(*signal, 1);
  const uint64_t selected = uint64_t{1} << wave->wf_id();
  EXPECT_EQ(cu->run_issue_cycle(selected), selected);
  EXPECT_TRUE(wave->read_scc()) << "the first signal of a multiwave workgroup";
  const MemoryPipeline::WaitCounterTokens charged = cu->issue_charges(wave->wf_id());
  slot.issued(1);
  slot.issued_memory(*signal, charged);

  WaitTarget wait;
  wait.kmcnt = 0;
  slot.waiting = wait;
  EXPECT_TRUE(slot.waiting_on_counters());
  slot.memory_returned(1, charged);
  EXPECT_FALSE(slot.waiting_on_counters());
  EXPECT_EQ(slot.memory_tokens, 0u);
  for (Wavefront *member : {wave, peer}) {
    if (!member->is_halted()) {
      member->halt();
    }
  }
}

TEST(ClockedIssueChargesTest, AnEmptyExecCdna4FlatChargesNothing) {
  // flat_load_dword v2, v[0:1] reserves both FLAT domains, but with EXEC
  // empty on CDNA4 it routes to neither and executes successfully, charging
  // nothing.
  constexpr std::array<uint32_t, 2> kCdnaFlatLoad{0xDC500000u, 0x027F0000u};
  EXPECT_EQ(reserved_counters(rocjitsu::IsaFamily::Cdna4, kCdnaFlatLoad).size(), 2u);
  MemoryPipeline::WaitCounterTokens charges;
  ASSERT_NO_FATAL_FAILURE(issue_charges(rocjitsu::IsaFamily::Cdna4, kCdnaFlatLoad, 0, charges));
  EXPECT_EQ(charges.size, 0u);
}

TEST(ClockedIssueChargesTest, TensorTransferReportsTheCounterItCharged) {
  // A tensor transfer counts TENSORCNT itself, outside the memory pipeline
  // that records charges; issue reports the charge all the same, and a
  // clocked driver reserves the same counter. The descriptor in s[0:3] is
  // disabled, so the transfer moves nothing.
  // tensor_load_to_lds and tensor_store_from_lds s[0:3], s[12:19], s[20:23], s[24:27].
  for (const uint32_t opcode : {0xD0710001u, 0xD0714001u}) {
    SCOPED_TRACE(opcode);
    const std::array words{opcode, 0x7C000000u, 0x18140C00u};
    EXPECT_EQ(reserved_counters(rocjitsu::IsaFamily::Cdna5, words),
              std::vector<WaitCounterType>{WaitCounterType::TENSORCNT});
    GpuMemory memory{"tensor_memory"};
    L2Cache l2{"tensor_l2"};
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2, rocjitsu::IsaFamily::Cdna5));
    for (size_t i = 0; i < words.size(); ++i) {
      memory.write32(kProgram + i * 4, words[i]);
    }
    for (size_t i = 0; i < 4; ++i) {
      memory.write32(kProgram + (words.size() + i) * 4, kEndpgm);
    }
    Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
    ASSERT_NE(wave, nullptr);
    for (uint32_t reg = 0; reg < 28; ++reg) {
      cu->write_sgpr(wave->sgpr_alloc().base + reg, 0);
    }
    EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
    EXPECT_EQ(wave->pc, kProgram + words.size() * 4);
    const MemoryPipeline::WaitCounterTokens charges = cu->issue_charges(0);
    ASSERT_EQ(charges.size, 1u);
    EXPECT_EQ(charges.types[0], WaitCounterType::TENSORCNT);
    wave->halt();
  }
}

TEST(ClockedIssueChargesTest, ADeferredTensorTransferKeepsItsCharge) {
  // A tensor load whose first read cannot proceed yet waits to retry, holding
  // its TENSORCNT; issue reports that charge.
  GpuMemory memory{"deferred_tensor_memory"};
  L2Cache l2{"deferred_tensor_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2, rocjitsu::IsaFamily::Cdna5));
  GpuVm vm;
  const AddressSpaceHandle address_space = vm.register_address_space(
      0, std::make_shared<DataOutcomeTranslator>(VmAccessOutcome::Unavailable),
      std::make_shared<GpuMemoryPhysicalAccess>(memory));
  ASSERT_TRUE(address_space);
  cu->set_gpu_vm(&vm);
  // tensor_load_to_lds s[0:3], s[12:19]: one dword from kGlobalData.
  const std::array words{0xD0710001u, 0x7C000000u, 0x7C7C0C00u};
  for (size_t i = 0; i < words.size(); ++i) {
    memory.write32(kProgram + i * 4, words[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kProgram + (words.size() + i) * 4, kEndpgm);
  }
  memory.write32(kGlobalData, 0x12345678u);
  Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  wave->set_address_space(address_space);
  wave->set_lds_base(cu->allocate_lds(256));
  wave->set_lds_size(256);
  wave->set_exec(1);
  const std::array<uint32_t, 4> group0{1, 0, static_cast<uint32_t>(kGlobalData), 0x80000000u};
  const std::array<uint32_t, 8> group1{2u << 16, 1u << 16, 0, 1u << 16, 0, 0, 0, 0};
  for (uint32_t reg = 0; reg < group0.size(); ++reg) {
    cu->write_sgpr(wave->sgpr_alloc().base + reg, group0[reg]);
  }
  for (uint32_t reg = 0; reg < group1.size(); ++reg) {
    cu->write_sgpr(wave->sgpr_alloc().base + 12 + reg, group1[reg]);
  }
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(wave->state(), WfState::VM_RETRY);
  const MemoryPipeline::WaitCounterTokens charges = cu->issue_charges(0);
  ASSERT_EQ(charges.size, 1u);
  EXPECT_EQ(charges.types[0], WaitCounterType::TENSORCNT);
  wave->halt();
}

TEST_F(ClockedIssueCycleTest, ReportsTheCopyOfTheCodeItIssued) {
  // s_delay_alu and s_wait_alu follow the move; the CU issues these hints
  // without decoding them, and reports them all the same.
  constexpr uint32_t kDelayAlu = 0xBF870001u; // s_delay_alu instid0(VALU_DEP_1)
  constexpr uint32_t kWaitAlu = 0xBF88FFFEu;  // s_wait_alu 0xfffe
  memory.write32(kProgram + 4, kDelayAlu);
  memory.write32(kProgram + 8, kWaitAlu);
  memory.write32(kProgram + 12, kNop);
  const std::array<std::pair<uint64_t, uint32_t>, 3> expected{
      {{kProgram, kMovS5}, {kProgram + 4, kDelayAlu}, {kProgram + 8, kWaitAlu}}};
  ComputeUnitCore::IssuedInstruction issued;
  for (const auto &[pc, word] : expected) {
    EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
    issued = cu->issued_instruction(0);
    EXPECT_EQ(issued.pc, pc);
    EXPECT_EQ(std::vector<uint32_t>(issued.encoding.begin(), issued.encoding.end()),
              std::vector<uint32_t>{word})
        << "pc " << pc;
  }
  // Rewritten in memory without an invalidation, the s_nop the instruction
  // cache holds is still what the CU issues, and what it reports.
  memory.write32(kProgram + 12, kEndpgm);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  issued = cu->issued_instruction(0);
  EXPECT_EQ(issued.pc, kProgram + 12);
  EXPECT_EQ(std::vector<uint32_t>(issued.encoding.begin(), issued.encoding.end()),
            std::vector<uint32_t>{kNop});
  EXPECT_FALSE(waves[0]->is_halted());
  // Another slot's record is its own; a slot the CU lacks has none.
  EXPECT_TRUE(cu->issued_instruction(1).encoding.empty());
  EXPECT_TRUE(cu->issued_instruction(kSlots).encoding.empty());
}

TEST(ClockedIssueRecordTest, Cdna5ScalarIntegerIssueMatchesDecodedExecution) {
  GpuMemory memory{"scalar_memory"};
  L2Cache l2{"scalar_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2, IsaFamily::Cdna5));
  std::vector<uint32_t> program;
  for (auto op :
       {cdna5::kSAddCoU32Sop2, cdna5::kSSubCoU32Sop2, cdna5::kSAddCoI32Sop2, cdna5::kSSubCoI32Sop2,
        cdna5::kSLshlB32Sop2, cdna5::kSLshrB32Sop2, cdna5::kSAshrI32Sop2, cdna5::kSMinI32Sop2,
        cdna5::kSMinU32Sop2, cdna5::kSMaxI32Sop2, cdna5::kSMaxU32Sop2, cdna5::kSAndB32Sop2,
        cdna5::kSOrB32Sop2, cdna5::kSXorB32Sop2}) {
    // Aliased and independent SGPRs, EXEC_LO, and integer inline boundaries.
    for (uint8_t src : {0, 1, 101, 126, 128, 192, 193, 208}) {
      program.push_back(cdna5::build_sop2(op, {.ssrc0 = 0, .ssrc1 = src, .sdst = 0})[0]);
    }
    for (auto fields : {cdna5::Sop2BuilderFields{0, 255}, {255, 0}, {255, 255}}) {
      program.push_back(cdna5::build_sop2(op, fields)[0]);
      program.push_back(0xcdef1234u);
    }
  }
  for (size_t i = 0; i < program.size(); ++i) {
    memory.write32(kProgram + 4 * i, program[i]);
  }
  auto *wave = cu->dispatch_wf(0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  wave->set_exec(0);
  wave->set_mode_raw(wave->mode_raw() | Wavefront::VSKIP_BIT);
  const auto base = wave->sgpr_alloc().base;
  auto decoder = Decoder::create(IsaFamily::Cdna5);
  cu->write_sgpr(base + 1, 0x7fffffffu);
  cu->write_sgpr(base + 101, 0x12345678u);
  size_t index = 0;
  while (index != program.size()) {
    SCOPED_TRACE(index);
    const auto words = std::span(program).subspan(index);
    auto decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    const size_t count = decoded.value()->size() / sizeof(uint32_t);
    cu->write_sgpr(base, 0x80000001u);
    ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wave).succeeded());
    const uint32_t expected = cu->read_sgpr(base);
    const bool scc = wave->read_scc();

    const auto pc = wave->pc;
    for (bool clocked : {false, true}) {
      SCOPED_TRACE(clocked);
      wave->pc = pc;
      cu->write_sgpr(base, 0x80000001u);
      wave->write_scc(!scc);
      wave->request_plugin_after_execute();
      wave->arm_setreg_vgpr_msb_hazard();
      if (clocked) {
        ASSERT_EQ(cu->run_issue_cycle(1), 1u);
      } else {
        ASSERT_TRUE(cu->step());
      }
      EXPECT_FALSE(wave->plugin_after_execute_requested());
      EXPECT_FALSE(wave->setreg_vgpr_msb_hazard());
      EXPECT_EQ(wave->pc, pc + 4 * count);
      EXPECT_EQ(cu->read_sgpr(base), expected);
      EXPECT_EQ(wave->read_scc(), scc);
    }
    const auto issued = cu->issued_instruction(0);
    EXPECT_EQ(issued.pc, pc);
    EXPECT_TRUE(std::ranges::equal(issued.encoding, words.first(count)));
    index += count;
  }
  wave->halt();
}

TEST(FunctionalScalarIssueTest, Cdna5ScalarIntegerIssueRejectsMixedLiteralWidths) {
  GpuMemory memory{"scalar_memory"};
  L2Cache l2{"scalar_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2, IsaFamily::Cdna5));
  memory.write32(kProgram, cdna5::build_sop2(cdna5::kSAddCoI32Sop2,
                                             {.ssrc0 = 255, .ssrc1 = 254, .sdst = 2})[0]);
  cu->set_illegal_inst_handler([](Wavefront &wave) {
    wave.set_debug_halted(true);
    return true;
  });
  auto *wave = cu->dispatch_wf(0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  cu->write_sgpr(wave->sgpr_alloc().base + 2, 17);
  (void)cu->step();
  EXPECT_TRUE(wave->debug_halted());
  EXPECT_EQ(wave->pc, kProgram);
  EXPECT_EQ(cu->read_sgpr(wave->sgpr_alloc().base + 2), 17u);
  wave->halt();
}

TEST(FunctionalScalarIssueTest, Cdna5ScalarIntegerIssueKeepsPendingDependencies) {
  GpuMemory memory{"scalar_memory"};
  L2Cache l2{"scalar_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2, IsaFamily::Cdna5));
  memory.write32(kProgram,
                 cdna5::build_sop2(cdna5::kSAddCoI32Sop2, {.ssrc0 = 0, .ssrc1 = 1, .sdst = 2})[0]);
  auto *wave = cu->dispatch_wf(0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  auto &state = wave->ensure_memory_wait_scoreboard();
  for (RegisterRef pending : {RegisterRef{RegClass::SGPR, 0, 1},
                              {RegClass::SGPR, 1, 1},
                              {RegClass::SGPR, 2, 1},
                              {RegClass::SCC, 0, 1},
                              {RegClass::SGPR, 3, 1}}) {
    SCOPED_TRACE(pending.index);
    for (auto counter : {WaitCounterKind::Km, WaitCounterKind::X}) {
      wave->pc = kProgram;
      state.clear();
      state.add({state.issue(counter, true), kProgram - 8, ~0ull, pending, counter, 0xf});
      const auto before = cu->memory_wait_diagnostic_count();
      const auto replay_before = cu->xcnt_diagnostic_count();
      ASSERT_TRUE(cu->step());
      // A held replay source conflicts only with writes.
      const bool writes = pending.cls == RegClass::SCC || pending.index == 2;
      EXPECT_EQ(cu->xcnt_diagnostic_count() - replay_before,
                counter == WaitCounterKind::X && writes ? 1u : 0u);
      EXPECT_EQ(cu->memory_wait_diagnostic_count() - before,
                counter == WaitCounterKind::Km && pending.index != 3 ? 1u : 0u);
    }
  }
  wave->halt();
}

TEST(FunctionalScalarIssueTest, Cdna5ScalarIntegerIssueNotifiesRegisterObservers) {
  class Observer final : public ExecutionPlugin {
  public:
    Observer() : ExecutionPlugin("scalar_observer") {}
    bool observes_before_execute_instruction() const override { return false; }
    bool observes_after_execute_instruction() const override { return false; }
    void onAmdgpuReadSgpr(const Wavefront *, uint32_t) override { ++reads; }
    void onAmdgpuWriteScalarRegister(const Wavefront *, RegisterRef reg) override {
      writes += reg.cls == RegClass::SGPR;
    }
    unsigned reads = 0;
    unsigned writes = 0;
  };
  GpuMemory memory{"scalar_memory"};
  L2Cache l2{"scalar_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2, IsaFamily::Cdna5));
  auto plugins = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto observer = std::make_unique<Observer>();
  auto &counts = *observer;
  ASSERT_TRUE(plugins->add(std::move(observer)));
  cu->set_plugin_group(std::move(plugins));
  memory.write32(kProgram,
                 cdna5::build_sop2(cdna5::kSAddCoI32Sop2, {.ssrc0 = 0, .ssrc1 = 1, .sdst = 2})[0]);
  auto *wave = cu->dispatch_wf(0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(counts.reads, 2u);
  EXPECT_EQ(counts.writes, 1u);
  wave->halt();
}

TEST(ClockedIssueRecordTest, ReportsALiteralWithItsInstruction) {
  // s_mov_b32 s5, 400 carries its immediate in a second word.
  constexpr std::array kMovS5Literal{0xBE8500FFu, 400u};
  GpuMemory memory{"literal_memory"};
  L2Cache l2{"literal_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  for (size_t i = 0; i < kMovS5Literal.size(); ++i) {
    memory.write32(kProgram + i * 4, kMovS5Literal[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kProgram + (kMovS5Literal.size() + i) * 4, kEndpgm);
  }
  Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  const ComputeUnitCore::IssuedInstruction issued = cu->issued_instruction(0);
  EXPECT_EQ(std::vector<uint32_t>(issued.encoding.begin(), issued.encoding.end()),
            std::vector<uint32_t>(kMovS5Literal.begin(), kMovS5Literal.end()));
  wave->halt();
}

TEST(ClockedFetchGeometryTest, ReadsAFifthWordOnlyForAnRdna2MimgThatNeedsIt) {
  constexpr uint32_t kMimgNsa3 = 0xf0000006u;
  constexpr uint32_t kMimgNsa1 = 0xf0000002u;
  using rocjitsu::IsaFamily;
  EXPECT_EQ(ComputeUnitCore::instruction_fetch_bytes(IsaFamily::Rdna2, kMimgNsa3), 20u);
  EXPECT_EQ(ComputeUnitCore::instruction_fetch_bytes(IsaFamily::Rdna1, kMimgNsa3), 20u);
  EXPECT_EQ(ComputeUnitCore::instruction_fetch_bytes(IsaFamily::Rdna2, kMimgNsa1), 16u);
  EXPECT_EQ(ComputeUnitCore::instruction_fetch_bytes(IsaFamily::Rdna4, kMimgNsa3), 16u);
  EXPECT_EQ(ComputeUnitCore::instruction_fetch_bytes(IsaFamily::Rdna2, kNop), 16u);
}

TEST_F(ClockedIssueCycleTest, TranslatesASpeculativeHighHalfPc) {
  // DRM maps the high half sign-extended; a PM4 branch leaves the raw PC.
  constexpr uint64_t kRaw = 0x0000800012345000ull;
  waves[0]->set_drm_shader_addresses(true);
  EXPECT_EQ(waves[0]->vm_instruction_pc(kRaw), 0xffff800012345000ull);
  EXPECT_EQ(waves[0]->vm_instruction_pc(kProgram), kProgram);
  EXPECT_EQ(waves[0]->vm_instruction_pc(), waves[0]->vm_instruction_pc(waves[0]->pc));
  waves[0]->set_drm_shader_addresses(false);
  EXPECT_EQ(waves[0]->vm_instruction_pc(kRaw), kRaw);
}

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
