// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "amdgpu_vm_test_util.h"
#include "rocjitsu/code/builders/instruction_builder.h"

#include "command_processor_placement_test_access.h"
#include "instruction_failure_test_util.h"
#include "rocjitsu/kmd/linux/kfd_process.h"
#include "rocjitsu/kmd/linux/legacy_gpu_vm.h"
#include "rocjitsu/vm/plugins/race_detector/plugin.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <format>
#include <future>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/amd_hsa_queue.h"
#include "uapi/linux/kfd_ioctl.h"
RJ_DIAGNOSTIC_POP

namespace rocjitsu::amdgpu {

class CommandProcessorCacheTestAccess {
public:
  static void flush_gpu_caches(CommandProcessor &cp) {
    std::lock_guard lock(cp.hw_queue_mutex_);
    EXPECT_EQ(cp.flush_gpu_caches(), VmAccessOutcome::Complete);
  }

  static void flush_completion_caches(CommandProcessor &cp) {
    std::lock_guard lock(cp.hw_queue_mutex_);
    EXPECT_EQ(cp.completion_->flush_caches(), VmAccessOutcome::Complete);
  }
};

} // namespace rocjitsu::amdgpu

namespace {

using namespace rocjitsu;
using namespace rocjitsu::vm_test;

std::vector<uint32_t> make_multi_quantum_nop_kernel() {
  std::vector<uint32_t> code(2048, SOPP_S_NOP);
  code.push_back(SOPP_S_ENDPGM);
  return code;
}

void step_until_first_quantum(VmFixture &fixture, amdgpu::ComputeUnitCore *cu) {
  for (uint32_t i = 0;
       i < 16 && (!cu->wf(0) || cu->wf(0)->trace_inst_count_ < cu->functional_quantum()); ++i) {
    ASSERT_TRUE(fixture.engine->step());
  }
  ASSERT_NE(cu->wf(0), nullptr);
  ASSERT_EQ(cu->wf(0)->trace_inst_count_, cu->functional_quantum());
  ASSERT_TRUE(cu->has_active_wfs());
}

class LiveSerializedHotHookPlugin final : public ExecutionPlugin {
public:
  LiveSerializedHotHookPlugin() : ExecutionPlugin("live_serial_hot_hook") {}
  bool requires_serial_hot_hooks() const override { return true; }
};

class LiveConcurrentHotHookPlugin final : public ExecutionPlugin {
public:
  LiveConcurrentHotHookPlugin() : ExecutionPlugin("live_concurrent_hot_hook") {}
  bool requires_serial_hot_hooks() const override { return false; }
};

class LiveHotHookSubscriptionPlugin final : public ExecutionPlugin {
public:
  explicit LiveHotHookSubscriptionPlugin(bool observes)
      : ExecutionPlugin(observes ? "live_subscribed_hot_hook" : "live_unsubscribed_hot_hook"),
        observes_(observes) {}

  bool observes_hot_hooks_for_wavefront(const amdgpu::Wavefront *) const override {
    return observes_;
  }
  bool observes_before_execute_instruction() const override { return false; }
  bool observes_after_execute_instruction() const override { return false; }
  bool observes_async_instruction_issued() const override { return false; }
  bool observes_memory_instruction_routing() const override { return false; }
  bool observes_vgpr_reads() const override { return false; }
  bool observes_vgpr_writes() const override { return false; }
  bool observes_scalar_register_writes() const override { return false; }
  void onAmdgpuReadSgpr(const amdgpu::Wavefront *, uint32_t) override { ++sgpr_reads; }

  uint32_t sgpr_reads = 0;

private:
  bool observes_ = false;
};

TEST(AqlDispatchTest, DebugPausedPoolWaveDoesNotKeepSchedulingContinuations) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/1, /*num_wf_slots=*/1));
  f.cp()->set_dispatch_threads(2);
  auto code = make_multi_quantum_nop_kernel();
  const uint64_t kernel = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, /*grid_size=*/64, /*workgroup_size=*/64);

  step_until_first_quantum(f, f.cu());
  auto *wave = f.cu()->wf(0);
  ASSERT_NE(wave, nullptr);
  wave->set_debug_suspended(true);

  ASSERT_TRUE(f.engine->step()); // Consume the already-armed continuation.
  EXPECT_FALSE(f.engine->step()) << "a debug-paused wave kept the pool continuation chain alive";
}

TEST(AqlDispatchTest, DebugResumeWakesQuiescedPoolDriver) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/1, /*num_wf_slots=*/1));
  f.cp()->set_dispatch_threads(2);
  auto code = make_multi_quantum_nop_kernel();
  const uint64_t kernel = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, /*grid_size=*/64, /*workgroup_size=*/64);

  step_until_first_quantum(f, f.cu());
  auto *wave = f.cu()->wf(0);
  ASSERT_NE(wave, nullptr);
  wave->set_debug_suspended(true);
  ASSERT_TRUE(f.engine->step()); // Consume the already-armed continuation.

  wave->set_debug_suspended(false);
  f.cu()->schedule_work_async();
  f.engine->run();

  EXPECT_TRUE(f.cu()->is_idle());
}

TEST(AqlDispatchTest, ActiveDispatchSurvivesSerialToPoolTransition) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/1, /*num_wf_slots=*/1));
  auto code = make_multi_quantum_nop_kernel();
  uint64_t kernel = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, /*grid_size=*/64, /*workgroup_size=*/64);

  step_until_first_quantum(f, f.cu());
  f.cp()->set_dispatch_threads(2);
  EXPECT_EQ(f.cp()->dispatch_threads(), 2u);

  f.engine->run();
  EXPECT_TRUE(f.cu()->is_idle());
}

TEST(AqlDispatchTest, ActiveDispatchSurvivesPoolToSerialTransition) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/1, /*num_wf_slots=*/1));
  f.cp()->set_dispatch_threads(2);
  auto code = make_multi_quantum_nop_kernel();
  uint64_t kernel = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, /*grid_size=*/64, /*workgroup_size=*/64);

  step_until_first_quantum(f, f.cu());
  f.cp()->set_dispatch_threads(1);
  EXPECT_EQ(f.cp()->dispatch_threads(), 1u);

  f.engine->run();
  EXPECT_TRUE(f.cu()->is_idle());
}

TEST(AqlDispatchTest, LivePluginReplacementPreservesPoolDuringActiveDispatch) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/2, /*num_wf_slots=*/1));
  f.soc_ptr->set_dispatch_threads(2);
  auto serial_group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(serial_group->add(std::make_unique<LiveSerializedHotHookPlugin>()));
  f.soc_ptr->set_plugin_group(serial_group);
  ASSERT_EQ(f.cp()->dispatch_threads(), 2u);

  auto code = make_multi_quantum_nop_kernel();
  uint64_t kernel = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, /*grid_size=*/64, /*workgroup_size=*/64);
  step_until_first_quantum(f, f.cu());

  auto parallel_group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(parallel_group->add(std::make_unique<LiveConcurrentHotHookPlugin>()));
  f.soc_ptr->set_plugin_group(parallel_group);
  EXPECT_EQ(f.soc_ptr->dispatch_threads(), 2u);
  EXPECT_EQ(f.cp()->dispatch_threads(), 2u);

  f.engine->run();
  EXPECT_TRUE(f.cu()->is_idle());
}

TEST(AqlDispatchTest, LivePluginReplacementRefreshesResidentWaveHotHookSubscriptions) {
  const auto run_case = [](bool initial_observes, bool replacement_observes) {
    SCOPED_TRACE(std::format("{} -> {}", initial_observes, replacement_observes));
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/1, /*num_wf_slots=*/1));
    f.soc_ptr->set_dispatch_threads(2);

    auto initial_group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto initial = std::make_unique<LiveHotHookSubscriptionPlugin>(initial_observes);
    auto *initial_ptr = initial.get();
    ASSERT_TRUE(initial_group->add(std::move(initial)));
    f.soc_ptr->set_plugin_group(initial_group);

    auto code = make_multi_quantum_nop_kernel();
    const uint64_t kernel = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
    test::AqlQueue queue(f.mem(), f.cp());
    queue.dispatch(kernel, /*grid_size=*/64, /*workgroup_size=*/64);
    step_until_first_quantum(f, f.cu());

    auto *wave = f.cu()->wf(0);
    ASSERT_NE(wave, nullptr);
    const uint32_t physical_sgpr = wave->sgpr_alloc().base;
    EXPECT_EQ(f.cu()->read_sgpr(physical_sgpr), 0u);
    EXPECT_EQ(initial_ptr->sgpr_reads, initial_observes ? 1u : 0u);

    auto replacement_group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto replacement = std::make_unique<LiveHotHookSubscriptionPlugin>(replacement_observes);
    auto *replacement_ptr = replacement.get();
    ASSERT_TRUE(replacement_group->add(std::move(replacement)));
    f.soc_ptr->set_plugin_group(replacement_group);

    EXPECT_EQ(f.cu()->read_sgpr(physical_sgpr), 0u);
    EXPECT_EQ(replacement_ptr->sgpr_reads, replacement_observes ? 1u : 0u);
    EXPECT_EQ(initial_ptr->sgpr_reads, initial_observes ? 1u : 0u);

    f.engine->run();
    EXPECT_TRUE(f.cu()->is_idle());
  };

  run_case(/*initial_observes=*/false, /*replacement_observes=*/true);
  run_case(/*initial_observes=*/true, /*replacement_observes=*/false);
}

uint64_t instructions_visible_at_tick_ten(VmFixture &f, uint32_t dispatch_threads) {
  f.cp()->set_dispatch_threads(dispatch_threads);
  auto code = make_multi_quantum_nop_kernel();
  uint64_t kernel = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, /*grid_size=*/64, /*workgroup_size=*/64);

  uint64_t observed = 0;
  simdojo::Event producer_event{
      f.cp(), simdojo::EventType::TIMER_CALLBACK,
      [&](simdojo::Tick, simdojo::Message *) { observed = f.cu()->wf(0)->trace_inst_count_; }};
  f.engine->schedule_event_async(&producer_event, 10);
  f.engine->run();
  return observed;
}

TEST(AqlDispatchTest, PoolPreservesSerialQuantumSpacingAroundPeerEvent) {
  for (uint32_t dispatch_threads : {1u, 2u}) {
    VmFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna4", /*num_cus=*/1, /*num_wf_slots=*/1));
    EXPECT_EQ(instructions_visible_at_tick_ten(fixture, dispatch_threads), 1024u);
  }
}

TEST(AqlDispatchTest, PoolDispatchIntoActiveCuPreservesResidentDueTick) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/1, /*num_wf_slots=*/2));
  f.cp()->set_dispatch_threads(2);
  auto code = make_multi_quantum_nop_kernel();
  const uint64_t kernel = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, /*grid_size=*/64, /*workgroup_size=*/64);

  step_until_first_quantum(f, f.cu());
  auto *resident = f.cu()->wf(0);
  ASSERT_NE(resident, nullptr);

  // Advance between the resident wave's first and second due ticks, then add a
  // second wave to its partially occupied CU. Scheduling the newcomer must not
  // pull the resident wave's already-established continuation forward.
  simdojo::Event advance_event{f.cp(), simdojo::EventType::TIMER_CALLBACK,
                               [](simdojo::Tick, simdojo::Message *) {}};
  f.engine->schedule_event_async(&advance_event, 10);
  ASSERT_TRUE(f.engine->step());

  queue.dispatch(kernel, /*grid_size=*/64, /*workgroup_size=*/64);
  ASSERT_TRUE(f.engine->step());
  ASSERT_EQ(f.cu()->num_wfs(), 2u);

  uint64_t resident_instructions = 0;
  bool sampled = false;
  simdojo::Event sample_event{f.cp(), simdojo::EventType::TIMER_CALLBACK,
                              [&](simdojo::Tick, simdojo::Message *) {
                                resident_instructions = resident->trace_inst_count_;
                                sampled = true;
                              }};
  f.engine->schedule_event_async(&sample_event, 20);
  for (uint32_t i = 0; i < 4 && !sampled; ++i) {
    ASSERT_TRUE(f.engine->step());
  }

  ASSERT_TRUE(sampled);
  EXPECT_EQ(resident_instructions, f.cu()->functional_quantum());
}

TEST(AqlDispatchTest, PoolTracksIndependentCuDueTicks) {
  constexpr uint32_t kSSleep = 0xBF8E0001u;
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/2, /*num_wf_slots=*/1));
  f.cp()->set_dispatch_threads(2);

  const uint32_t short_code[] = {kSSleep, SOPP_S_ENDPGM};
  auto long_code = make_multi_quantum_nop_kernel();
  uint64_t short_kernel = f.write_kernel(0x1000, short_code, sizeof(short_code));
  uint64_t long_kernel =
      f.write_kernel(0x4000, long_code.data(), long_code.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(short_kernel, /*grid_size=*/64, /*workgroup_size=*/64);
  queue.dispatch(long_kernel, /*grid_size=*/64, /*workgroup_size=*/64);

  uint32_t idle_cus = 0;
  uint32_t active_cus = 0;
  uint64_t active_instructions = 0;
  simdojo::Event observer_event{f.cp(), simdojo::EventType::TIMER_CALLBACK,
                                [&](simdojo::Tick, simdojo::Message *) {
                                  for (uint32_t i = 0; i < 2; ++i) {
                                    auto *cu = f.cu(i);
                                    if (cu->is_idle()) {
                                      ++idle_cus;
                                    } else {
                                      ++active_cus;
                                      active_instructions = cu->wf(0)->trace_inst_count_;
                                    }
                                  }
                                }};
  f.engine->schedule_event_async(&observer_event, 3);
  f.engine->run();

  EXPECT_EQ(idle_cus, 1u);
  EXPECT_EQ(active_cus, 1u);
  EXPECT_EQ(active_instructions, 1024u);
  EXPECT_TRUE(f.cu(0)->is_idle());
  EXPECT_TRUE(f.cu(1)->is_idle());
}

class BlockingInstructionPlugin final : public ExecutionPlugin {
public:
  BlockingInstructionPlugin() : ExecutionPlugin("blocking_instruction") {}

  void onAmdgpuBeforeExecuteInstruction(uint64_t, const Instruction &,
                                        amdgpu::Wavefront &) override {
    std::unique_lock<std::mutex> lock(mutex_);
    if (entered_) {
      return;
    }
    entered_ = true;
    cv_.notify_all();
    cv_.wait(lock, [this]() { return released_; });
  }

  bool wait_until_entered(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [this]() { return entered_; });
  }

  void release() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    cv_.notify_all();
  }

private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool entered_ = false;
  bool released_ = false;
};

amdgpu::ComputeQueueConfig make_inert_aql_queue(uint32_t queue_id, uint64_t ring_base,
                                                bool host_accessible = false) {
  amdgpu::ComputeQueueConfig queue{};
  queue.queue_id = queue_id;
  queue.ring_base_va = ring_base;
  queue.ring_size = amdgpu::kAqlPacketBytes;
  queue.read_ptr_va = ring_base + amdgpu::kAqlPacketBytes;
  queue.write_ptr_va = queue.read_ptr_va + sizeof(uint64_t);
  queue.doorbell_mode =
      host_accessible ? amdgpu::QueueDoorbellMode::HostPolled : amdgpu::QueueDoorbellMode::Explicit;
  queue.uses_kfd_queue_abi = host_accessible;
  return queue;
}

TEST(AqlDispatchTest, UnimplementedInstructionReportsFailureThroughEngineStep) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/2));
  f.cp()->set_dispatch_threads(2);
  uint64_t kernel = f.write_kernel(0x1000, test::kUnimplementedInstruction.data(),
                                   sizeof(test::kUnimplementedInstruction));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, /*grid_size=*/128, /*workgroup_size=*/64);

  ASSERT_TRUE(f.engine->step());
  EXPECT_FALSE(f.engine->step());
  const auto &exit = f.engine->last_exit();
  EXPECT_EQ(exit.reason, simdojo::ExitReason::EXIT_REQUEST);
  EXPECT_EQ(exit.code, 1);
  EXPECT_NE(exit.message.find(test::kUnimplementedInstructionMnemonic), std::string::npos);
  EXPECT_NE(exit.message.find("pc=0x1040"), std::string::npos);
  EXPECT_NE(exit.message.find("unimplemented instruction"), std::string::npos);
  EXPECT_TRUE(f.cu(0)->is_idle());
  EXPECT_TRUE(f.cu(1)->is_idle());
}

TEST(AqlDispatchTest, InstructionFailuresDoNotCompleteDispatchOrBarrier) {
  using namespace rocjitsu::plugins::race_detector;
  struct InstructionCase {
    std::span<const uint32_t> words;
    std::string_view detail;
    std::string_view diagnostic;
  };
  constexpr uint64_t kCompletionSignal = 0x3000;
  constexpr uint64_t kBarrierSignal = 0x3040;
  for (const auto instruction :
       {InstructionCase{test::kUnimplementedInstruction, test::kUnimplementedInstructionMnemonic,
                        "unimplemented instruction"},
        InstructionCase{std::span(&test::kUndecodableInstruction, 1),
                        test::kUndecodableInstructionText, "could not decode"}}) {
    SCOPED_TRACE(instruction.diagnostic);
    for (uint32_t threads : {1u, 2u}) {
      // The larger grid leaves queued workgroups behind the resident waves.
      for (uint32_t grid_size : {64u, 4096u}) {
        SCOPED_TRACE(std::format("threads={} grid_size={}", threads, grid_size));
        VmFixture f;
        ASSERT_NO_FATAL_FAILURE(
            f.initialize("cdna4", /*num_cus=*/2, /*num_wf_slots=*/10, /*lds_size_kb=*/60));
        f.cp()->set_dispatch_threads(threads);
        auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
        auto probe = std::make_unique<CancellationLifecyclePlugin>();
        auto *observations = probe.get();
        auto race_plugin = std::make_unique<RaceDetectorPlugin>();
        const auto *race = race_plugin.get();
        std::vector<std::weak_ptr<WaveRaceState>> detectors;
        observations->on_launch = [&](amdgpu::Wavefront &wave) {
          const auto *state =
              static_cast<RaceWavefrontState *>(wave.plugin_state(race->slot_index()));
          ASSERT_NE(state, nullptr);
          detectors.emplace_back(state->race_state);
        };
        ASSERT_TRUE(group->add(std::move(race_plugin)));
        ASSERT_TRUE(group->add(std::move(probe)));
        f.soc_ptr->set_plugin_group(group);
        const uint64_t kernel =
            f.write_kernel(0x1000, instruction.words.data(), instruction.words.size_bytes());
        test::AqlQueue queue(f.mem(), f.cp());
        init_completion_signal(f.mem(), kCompletionSignal);
        queue.submit(make_dispatch_packet(kernel, kCompletionSignal, grid_size));
        init_completion_signal(f.mem(), kBarrierSignal);
        hsa_kernel_dispatch_packet_t barrier{};
        barrier.header = HSA_PACKET_TYPE_BARRIER_AND | (1u << HSA_PACKET_HEADER_BARRIER);
        barrier.completion_signal.handle = kBarrierSignal;
        queue.submit(barrier);

        ASSERT_TRUE(f.engine->step());
        ASSERT_NE(f.cu(0)->wf(0), nullptr);
        const uint32_t dispatch_id = f.cu(0)->wf(0)->dispatch_id();
        ASSERT_TRUE(f.cp()->has_dispatch_for_test(1, 0, dispatch_id));
        EXPECT_FALSE(f.engine->step());
        const auto &exit = f.engine->last_exit();
        EXPECT_EQ(exit.reason, simdojo::ExitReason::EXIT_REQUEST);
        EXPECT_EQ(exit.code, 1);
        EXPECT_NE(exit.message.find(instruction.detail), std::string::npos);
        EXPECT_NE(exit.message.find("pc=0x1040"), std::string::npos);
        EXPECT_NE(exit.message.find("pid=0 qid=1 dispatch=" + std::to_string(dispatch_id)),
                  std::string::npos);
        EXPECT_NE(exit.message.find(instruction.diagnostic), std::string::npos);
        EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
        EXPECT_FALSE(f.cp()->has_dispatch_for_test(1, 0, dispatch_id));
        EXPECT_EQ(completion_signal_value(f.mem(), kCompletionSignal), 1);
        EXPECT_EQ(completion_signal_value(f.mem(), kBarrierSignal), 1);
        EXPECT_GT(observations->launches, 0u);
        EXPECT_EQ(observations->cancellations, observations->launches);
        EXPECT_TRUE(std::ranges::any_of(observations->cancellation_errors, [](auto error) {
          return error != amdgpu::InstructionExecutionError::None;
        }));
        EXPECT_EQ(observations->halts, 0u);
        EXPECT_EQ(observations->completed_workgroups, 0u);
        EXPECT_EQ(observations->completed_dispatches, 0u);
        ASSERT_EQ(detectors.size(), observations->launches);
        for (const auto &detector : detectors)
          EXPECT_TRUE(detector.expired());
        for (uint32_t cu = 0; cu < 2; ++cu) {
          EXPECT_TRUE(f.cu(cu)->is_idle());
          EXPECT_TRUE(f.cu(cu)->can_accept_workgroup(10, 60 * 1024));
        }
      }
    }
  }
}

TEST(AqlDispatchTest, DebuggerCanHandleDecodeRejectionWithoutCancellingDispatch) {
  constexpr uint64_t kCompletionSignal = 0x3000;
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/1));
  uint32_t handled = 0;
  f.cu(0)->set_illegal_inst_handler([&](amdgpu::Wavefront &wf) {
    ++handled;
    EXPECT_EQ(wf.pc, 0x1040u);
    wf.set_debug_halted(true);
    return true;
  });
  const uint64_t kernel =
      f.write_kernel(0x1000, &test::kUndecodableInstruction, sizeof(test::kUndecodableInstruction));
  test::AqlQueue queue(f.mem(), f.cp());
  init_completion_signal(f.mem(), kCompletionSignal);
  queue.submit(make_dispatch_packet(kernel, kCompletionSignal));

  ASSERT_TRUE(f.engine->step());
  auto *wave = f.cu(0)->wf(0);
  ASSERT_NE(wave, nullptr);
  const uint32_t dispatch_id = wave->dispatch_id();
  (void)f.engine->step();
  EXPECT_EQ(handled, 1u);
  EXPECT_TRUE(wave->debug_paused());
  EXPECT_FALSE(wave->is_halted());
  EXPECT_FALSE(wave->instruction_execution_failed());
  EXPECT_FALSE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_TRUE(f.cp()->has_dispatch_for_test(1, 0, dispatch_id));
  EXPECT_EQ(completion_signal_value(f.mem(), kCompletionSignal), 1);
}

TEST(AqlDispatchTest, RuntimeDecodeClaimStillFailsDispatchAndPreservesBarrier) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 2));
  auto lifecycle = std::make_unique<CancellationLifecyclePlugin>();
  auto *observed = lifecycle.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(lifecycle)));
  f.soc_ptr->set_plugin_group(group);
  uint32_t handled = 0;
  uint32_t queue_aborts = 0;
  for (uint32_t cu = 0; cu < 2; ++cu) {
    f.cu(cu)->set_execution_failure_handler([&](amdgpu::Wavefront &) {
      ++queue_aborts;
      return true;
    });
    f.cu(cu)->set_illegal_inst_handler([&](amdgpu::Wavefront &wave) {
      ++handled;
      // Queue-owner publication pauses waves without an architectural debug halt.
      wave.set_debug_suspended(true);
      return true;
    });
  }
  const uint64_t kernel =
      f.write_kernel(0x1000, &test::kUndecodableInstruction, sizeof(test::kUndecodableInstruction));
  test::AqlQueue queue(f.mem(), f.cp());
  init_completion_signal(f.mem(), 0x3000);
  init_completion_signal(f.mem(), 0x4000);
  queue.submit(make_dispatch_packet(kernel, 0x3000, 128, 64));
  hsa_barrier_and_packet_t barrier{};
  barrier.header = HSA_PACKET_TYPE_BARRIER_AND | (1u << HSA_PACKET_HEADER_BARRIER);
  barrier.completion_signal.handle = 0x4000;
  hsa_kernel_dispatch_packet_t raw{};
  std::memcpy(&raw, &barrier, sizeof(raw));
  queue.submit(raw);
  f.engine->run();
  EXPECT_EQ(handled, 1u);
  EXPECT_EQ(queue_aborts, 0u);
  EXPECT_EQ(f.engine->last_exit().code, 1);
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_FALSE(f.cp()->has_dispatch_for_test(1, 0, 1));
  EXPECT_EQ(completion_signal_value(f.mem(), 0x3000), 1);
  EXPECT_EQ(completion_signal_value(f.mem(), 0x4000), 1);
  EXPECT_EQ(observed->launches, 2u);
  EXPECT_EQ(observed->cancellations, 2u);
  EXPECT_EQ(observed->halts, 0u);
  EXPECT_EQ(observed->completed_workgroups, 0u);
  EXPECT_EQ(observed->completed_dispatches, 0u);
  EXPECT_EQ(std::ranges::count(observed->cancellation_errors,
                               amdgpu::InstructionExecutionError::DecodeFailure),
            1);
}

TEST(AqlDispatchTest, PrivateB64FlatAtomicOnMappedScratchPublishesTerminalQueueException) {
  constexpr uint64_t signal = 0x3000;
  constexpr uint64_t scratch = 0x20000;
  constexpr uint64_t private_base = uint64_t{4} << 32;
  for (bool gfx11 : {false, true}) {
    SCOPED_TRACE(gfx11);
    VmFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize(gfx11 ? "rdna3" : "rdna2", 1, 1));
    const std::array code = gfx11 ? std::array{0xdd0c4000u, 0x087c0402u, 0xbfb00000u}
                                  : std::array{0xdd490000u, 0x087d0402u, 0xbf810000u};
    const auto kernel = fixture.write_kernel(0x1000, code.data(), sizeof(code), 32, 16);
    auto *cu = fixture.cu();
    cu->set_functional_quantum(1);
    cu->set_execution_failure_handler([](auto &wave) {
      return wave.cu().signal_queue_exception(
          wave.queue_id(), wave.process_id(), amdgpu::kAqlQueueWaveAbort, false, false,
          amdgpu::QueueExceptionDeliveryPolicy::PublishAndCancel, false);
    });
    std::vector<uint64_t> exceptions;
    cu->set_queue_exception_handler([&](uint32_t, uint32_t, uint64_t status, bool,
                                        amdgpu::QueueExceptionDeliveryPolicy policy) {
      EXPECT_EQ(policy, amdgpu::QueueExceptionDeliveryPolicy::PublishAndCancel);
      exceptions.push_back(status);
      return true;
    });
    fixture.mem()->write32(scratch, 37);
    init_completion_signal(fixture.mem(), signal);
    test::AqlQueue queue(fixture.mem(), fixture.cp());
    queue.submit(make_dispatch_packet(kernel, signal, 32, 32));
    ASSERT_TRUE(fixture.engine->step());
    auto *wave = cu->wf(0);
    ASSERT_NE(wave, nullptr);
    const auto dispatch = wave->dispatch_id();
    wave->set_apertures(0, 0, private_base, private_base + UINT32_MAX, true);
    wave->set_scratch_base(scratch);
    wave->set_scratch_lane_size(256);
    wave->set_exec(1);
    const auto base = wave->vgpr_alloc().base;
    cu->write_vgpr(base + 2, 0, 0);
    cu->write_vgpr(base + 3, 0, private_base >> 32);
    cu->write_vgpr(base + 4, 0, 1);
    cu->write_vgpr(base + 5, 0, 0);
    fixture.engine->run();
    EXPECT_EQ(exceptions, (std::vector<uint64_t>{gfx11 ? amdgpu::kAqlQueueApertureViolation
                                                       : amdgpu::kAqlQueueWaveAbort}));
    EXPECT_EQ(fixture.engine->last_exit().code, 1);
    EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(1, 0));
    EXPECT_FALSE(fixture.cp()->has_dispatch_for_test(1, 0, dispatch));
    EXPECT_EQ(completion_signal_value(fixture.mem(), signal), 1);
    EXPECT_EQ(fixture.mem()->read32(scratch), 37u);
  }
}

TEST(AqlDispatchTest, FatalFailureUsesNonRetainingExceptionDelivery) {
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna4"));
  bool delivered = false;
  amdgpu::Wavefront *failed_wave = nullptr;
  fixture.cu()->set_execution_failure_handler([&](amdgpu::Wavefront &wave) {
    failed_wave = &wave;
    return wave.cu().signal_queue_exception(wave.queue_id(), wave.process_id(), 1, false, false,
                                            amdgpu::QueueExceptionDeliveryPolicy::PublishAndCancel,
                                            /*retain_wave=*/false);
  });
  fixture.cu()->set_queue_exception_handler(
      [&](uint32_t, uint32_t, uint64_t, bool, amdgpu::QueueExceptionDeliveryPolicy policy) {
        delivered = true;
        EXPECT_EQ(policy, amdgpu::QueueExceptionDeliveryPolicy::PublishAndCancel);
        EXPECT_TRUE(failed_wave->is_halted());
        return true;
      });
  const uint64_t kernel = fixture.write_kernel(0x1000, test::kUnimplementedInstruction.data(),
                                               sizeof(test::kUnimplementedInstruction));
  init_completion_signal(fixture.mem(), 0x3000);
  test::AqlQueue queue(fixture.mem(), fixture.cp());
  queue.submit(make_dispatch_packet(kernel, 0x3000, 32, 32));
  fixture.engine->run();
  ASSERT_TRUE(delivered);
  EXPECT_EQ(failed_wave->trap_runtime_exception_status(), 0u);
  EXPECT_EQ(fixture.engine->last_exit().code, 1);
  EXPECT_EQ(completion_signal_value(fixture.mem(), 0x3000), 1);
}

TEST(AqlDispatchTest, DelayedDispatchFaultDoesNotCancelRecreatedQueue) {
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna4", 1, 1));
  const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  const uint64_t kernel = fixture.write_kernel(0x1000, code, sizeof(code));
  fixture.cu()->set_functional_quantum(1);
  test::AqlQueue queue(fixture.mem(), fixture.cp());
  queue.dispatch(kernel, 32, 32);
  ASSERT_TRUE(fixture.engine->step());
  const uint32_t old_dispatch = fixture.cu()->wf(0)->dispatch_id();
  fixture.cp()->unregister_queue(1, 0);
  ASSERT_TRUE(fixture.cu()->is_idle());

  init_completion_signal(fixture.mem(), 0x3000);
  test::AqlQueue replacement(fixture.mem(), fixture.cp());
  replacement.submit(make_dispatch_packet(kernel, 0x3000, 32, 32));
  ASSERT_TRUE(fixture.engine->step());
  const uint32_t new_dispatch = fixture.cu()->wf(0)->dispatch_id();
  ASSERT_NE(old_dispatch, new_dispatch);
  fixture.cp()->notify_dispatch_vm_fault(1, 0, old_dispatch, amdgpu::VmAccessOutcome::Faulted);
  EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(1, 0));
  EXPECT_TRUE(fixture.cp()->has_dispatch_for_test(1, 0, new_dispatch));
  for (uint32_t iteration = 0;
       iteration < 100 && completion_signal_value(fixture.mem(), 0x3000) != 0; ++iteration) {
    (void)fixture.engine->step();
  }
  EXPECT_EQ(completion_signal_value(fixture.mem(), 0x3000), 0);
}

TEST(AqlDispatchTest, LaterVmFaultCancelsEarlierAdmittedDispatchAndPreservesBarrier) {
  for (uint32_t threads : {1u, 2u}) {
    SCOPED_TRACE(threads);
    VmFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna4", 2, 1, /*lds_size_kb=*/60));
    fixture.cp()->set_dispatch_threads(threads);
    auto plugin = std::make_unique<CancellationLifecyclePlugin>();
    auto *observed = plugin.get();
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    ASSERT_TRUE(group->add(std::move(plugin)));
    fixture.soc_ptr->set_plugin_group(group);
    for (uint32_t index = 0; index < 2; ++index) {
      fixture.cu(index)->set_functional_quantum(1);
    }
    std::array<uint32_t, 41> code;
    code.fill(SOPP_S_NOP);
    code.back() = SOPP_S_ENDPGM;
    const uint64_t kernel = fixture.write_kernel(0x1000, code.data(), sizeof(code));
    for (uint64_t signal : {0x3000, 0x4000, 0x5000, 0x6000}) {
      init_completion_signal(fixture.mem(), signal);
    }
    test::AqlQueue queue(fixture.mem(), fixture.cp());
    queue.submit(make_dispatch_packet(kernel, 0x3000, 32, 32));
    queue.submit(make_dispatch_packet(kernel, 0x4000, 32, 32));
    queue.submit(make_dispatch_packet(kernel, 0, 32, 32));
    hsa_kernel_dispatch_packet_t barrier{};
    barrier.header = HSA_PACKET_TYPE_BARRIER_AND | (1u << HSA_PACKET_HEADER_BARRIER);
    barrier.completion_signal.handle = 0x5000;
    queue.submit(barrier);
    ASSERT_TRUE(fixture.engine->step());
    ASSERT_EQ(observed->launches, 2u);
    ASSERT_TRUE(fixture.cp()->has_dispatch_for_test(1, 0, 1));
    ASSERT_TRUE(fixture.cp()->has_dispatch_for_test(1, 0, 2));
    fixture.cp()->notify_dispatch_vm_fault(1, 0, 2, amdgpu::VmAccessOutcome::Faulted);
    EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(1, 0));
    EXPECT_FALSE(fixture.cp()->has_dispatch_for_test(1, 0, 1));
    EXPECT_FALSE(fixture.cp()->has_dispatch_for_test(1, 0, 2));
    EXPECT_FALSE(fixture.cp()->has_dispatch_for_test(1, 0, 3));
    fixture.cp()->notify_dispatch_vm_fault(1, 0, 2, amdgpu::VmAccessOutcome::Faulted);
    EXPECT_EQ(observed->cancellations, observed->launches);
    EXPECT_EQ(observed->halts, 0u);
    EXPECT_EQ(observed->completed_dispatches, 0u);
    for (uint32_t index = 0; index < 2; ++index) {
      EXPECT_TRUE(fixture.cu(index)->is_idle());
      EXPECT_TRUE(fixture.cu(index)->can_accept_workgroup(1, 60 * 1024));
    }
    for (uint64_t signal : {0x3000, 0x4000, 0x5000}) {
      EXPECT_EQ(completion_signal_value(fixture.mem(), signal), 1);
    }

    // A recoverable VM fault must not strand another queue or its CU resources.
    test::AqlQueue independent(fixture.mem(), fixture.cp(), 0xf1000000, 4096, 0xf1010000,
                               0xf1010008, 0xf1010010, false, 2);
    independent.submit(make_dispatch_packet(kernel, 0x6000, 32, 32));
    for (uint32_t iteration = 0;
         iteration < 1000 && completion_signal_value(fixture.mem(), 0x6000) != 0; ++iteration) {
      (void)fixture.engine->step();
    }
    EXPECT_EQ(fixture.engine->last_exit().code, 0);
    EXPECT_EQ(completion_signal_value(fixture.mem(), 0x6000), 0);
    EXPECT_EQ(observed->launches, 3u);
    EXPECT_EQ(observed->halts, 1u);
    EXPECT_EQ(observed->completed_dispatches, 1u);
    EXPECT_EQ(completion_signal_value(fixture.mem(), 0x5000), 1);
  }
}

class AqlQueueFailureConcurrencyTest : public testing::TestWithParam<bool> {};

// Fail one queue while another queue's worker is paused mid-quantum. Cache
// maintenance for the failed queue must wait for that worker to join.
TEST_P(AqlQueueFailureConcurrencyTest, DefersCacheFlushUntilWorkersJoin) {
  using namespace std::chrono_literals;
  const bool vm_fault = GetParam();
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna4", 2));
  fixture.cp()->set_dispatch_threads(2);
  for (uint32_t index = 0; index < 2; ++index) {
    fixture.cu(index)->set_functional_quantum(64);
  }
  auto lifecycle = std::make_unique<CancellationLifecyclePlugin>();
  auto *observed = lifecycle.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(lifecycle)));
  fixture.soc_ptr->set_plugin_group(group);

  std::array<uint32_t, 35> failing_code;
  failing_code.fill(SOPP_S_NOP);
  if (!vm_fault) {
    std::ranges::copy(test::kUnimplementedInstruction, failing_code.begin() + 32);
  }
  failing_code.back() = SOPP_S_ENDPGM;
  const uint64_t failing_kernel =
      fixture.write_kernel(0x1000, failing_code.data(), sizeof(failing_code));
  std::array<uint32_t, 4001> busy_code;
  busy_code.fill(SOPP_S_NOP);
  busy_code.back() = SOPP_S_ENDPGM;
  const uint64_t busy_kernel = fixture.write_kernel(0x10000, busy_code.data(), sizeof(busy_code));
  constexpr uint64_t kFailureSignal = 0x3000;
  constexpr uint64_t kBarrierSignal = 0x4000;
  constexpr uint64_t kBusySignal = 0x5000;
  for (uint64_t signal : {kFailureSignal, kBarrierSignal, kBusySignal}) {
    init_completion_signal(fixture.mem(), signal);
  }

  test::AqlQueue failing_queue(fixture.mem(), fixture.cp());
  test::AqlQueue busy_queue(fixture.mem(), fixture.cp(), 0xf1000000, 4096, 0xf1010000, 0xf1010008,
                            0xf1010010, false, 2);
  fixture.cp()->set_queue_cu_selection(1, 0, std::vector{fixture.cu(0)});
  fixture.cp()->set_queue_cu_selection(2, 0, std::vector{fixture.cu(1)});
  failing_queue.submit(make_dispatch_packet(failing_kernel, kFailureSignal, 32, 32));
  hsa_kernel_dispatch_packet_t barrier{};
  barrier.header = HSA_PACKET_TYPE_BARRIER_AND | (1u << HSA_PACKET_HEADER_BARRIER);
  barrier.completion_signal.handle = kBarrierSignal;
  failing_queue.submit(barrier);
  busy_queue.submit(make_dispatch_packet(busy_kernel, kBusySignal, 128, 32));
  ASSERT_TRUE(fixture.engine->step());
  ASSERT_EQ(observed->launches, 5u);
  const uint32_t failed_dispatch = fixture.cu(0)->wf(0)->dispatch_id();

  std::promise<void> busy_entered;
  std::future<void> busy_ready = busy_entered.get_future();
  uint64_t busy_cache_epoch = 0;
  fixture.cu(1)->set_notification_flush_hook_for_testing([&] {
    // Pause outside the wave lock so queue cancellation can visit this CU.
    // The pool still owns this quantum until the callback returns.
    busy_cache_epoch = fixture.cu(1)->instruction_cache().epoch();
    busy_entered.set_value();
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!fixture.cp()->queue_faulted_for_test(1, 0) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    ASSERT_TRUE(fixture.cp()->queue_faulted_for_test(1, 0));
    EXPECT_EQ(fixture.cu(1)->instruction_cache().epoch(), busy_cache_epoch)
        << "Queue failure invalidated a cache before its worker joined";
  });
  fixture.cu(0)->set_notification_flush_hook_for_testing([&] {
    ASSERT_EQ(busy_ready.wait_for(5s), std::future_status::ready);
    if (vm_fault) {
      fixture.cp()->notify_dispatch_vm_fault(1, 0, failed_dispatch,
                                             amdgpu::VmAccessOutcome::Faulted);
    }
  });

  fixture.engine->run();
  EXPECT_EQ(fixture.engine->last_exit().code, vm_fault ? 0 : 1);
  EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(1, 0));
  EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(2, 0));
  EXPECT_EQ(observed->cancellations, 1u);
  EXPECT_EQ(observed->halts, vm_fault ? 4u : 0u);
  EXPECT_EQ(observed->completed_dispatches, vm_fault ? 1u : 0u);
  EXPECT_EQ(completion_signal_value(fixture.mem(), kFailureSignal), 1);
  EXPECT_EQ(completion_signal_value(fixture.mem(), kBarrierSignal), 1);
  EXPECT_EQ(completion_signal_value(fixture.mem(), kBusySignal), vm_fault ? 0 : 1);
  EXPECT_GT(fixture.cu(1)->instruction_cache().epoch(), busy_cache_epoch);
}

TEST(CommandProcessorTest, CacheMaintenanceSerializesWithRuntimeWaveStateFlush) {
  struct CpMaintenance {
    const char *name;
    void (*flush)(amdgpu::CommandProcessor &);
  };
  for (const auto [name, flush] :
       {CpMaintenance{"CP queue maintenance",
                      amdgpu::CommandProcessorCacheTestAccess::flush_gpu_caches},
        CpMaintenance{"CP completion flush",
                      amdgpu::CommandProcessorCacheTestAccess::flush_completion_caches}}) {
    SCOPED_TRACE(name);
    VmFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize());
    (void)fixture.engine->step();
    auto *cu = fixture.cu();
    const uint64_t initial_epoch = cu->instruction_cache().epoch();
    constexpr uint32_t kFlushCount = 1000;
    std::barrier start(2);
    std::thread cp_thread([&] {
      start.arrive_and_wait();
      for (uint32_t iteration = 0; iteration < kFlushCount; ++iteration) {
        flush(*fixture.cp());
      }
    });
    std::thread runtime_thread([&] {
      start.arrive_and_wait();
      for (uint32_t iteration = 0; iteration < kFlushCount; ++iteration) {
        cu->flush_l1();
      }
    });
    cp_thread.join();
    runtime_thread.join();
    EXPECT_EQ(cu->instruction_cache().epoch(), initial_epoch + 2 * kFlushCount);
  }
}

TEST(CommandProcessorTest, CacheMaintenanceLeavesPendingFailureWithItsProducer) {
  using namespace std::chrono_literals;
  struct CacheMaintenance {
    const char *name;
    void (*run)(VmFixture &);
  };
  for (const auto [name, run] : {
           CacheMaintenance{"CP queue maintenance",
                            [](VmFixture &fixture) {
                              amdgpu::CommandProcessorCacheTestAccess::flush_gpu_caches(
                                  *fixture.cp());
                            }},
           CacheMaintenance{"CP completion flush",
                            [](VmFixture &fixture) {
                              amdgpu::CommandProcessorCacheTestAccess::flush_completion_caches(
                                  *fixture.cp());
                            }},
           CacheMaintenance{"CU flush_l1", [](VmFixture &fixture) { fixture.cu()->flush_l1(); }},
           CacheMaintenance{"CU flush_all", [](VmFixture &fixture) { fixture.cu()->flush_all(); }},
       }) {
    SCOPED_TRACE(name);
    VmFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize());
    const uint64_t kernel = fixture.write_kernel(0x1000, &test::kUndecodableInstruction,
                                                 sizeof(test::kUndecodableInstruction));
    constexpr uint64_t kSignal = 0x3000;
    init_completion_signal(fixture.mem(), kSignal);
    test::AqlQueue queue(fixture.mem(), fixture.cp());
    queue.submit(make_dispatch_packet(kernel, kSignal, 32, 32));
    ASSERT_TRUE(fixture.engine->step());
    ASSERT_TRUE(fixture.cu()->has_active_wfs());
    const uint32_t dispatch_id = fixture.cu()->wf(0)->dispatch_id();

    std::promise<void> pending, release;
    auto pending_ready = pending.get_future();
    auto resume = release.get_future();
    fixture.cu()->set_notification_flush_hook_for_testing([&] {
      // Leave the real decode-failure notification queued after releasing the
      // CU lock, exactly where maintenance can otherwise steal its delivery.
      pending.set_value();
      resume.wait();
    });
    std::thread producer([&] { (void)fixture.cu()->step(); });
    const bool ready = pending_ready.wait_for(5s) == std::future_status::ready;
    EXPECT_TRUE(ready);
    if (ready) {
      EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(1, 0));
      run(fixture);
      EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(1, 0))
          << "Cache maintenance delivered a pending dispatch failure";
      EXPECT_TRUE(fixture.cp()->has_dispatch_for_test(1, 0, dispatch_id));
    }
    release.set_value();
    producer.join();
    EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(1, 0));
    EXPECT_FALSE(fixture.cp()->has_dispatch_for_test(1, 0, dispatch_id));
    EXPECT_EQ(completion_signal_value(fixture.mem(), kSignal), 1);
  }
}

INSTANTIATE_TEST_SUITE_P(FailureKinds, AqlQueueFailureConcurrencyTest, testing::Bool(),
                         [](const testing::TestParamInfo<bool> &info) {
                           return info.param ? "VmFault" : "InstructionFailure";
                         });

TEST(AqlDispatchTest, WorkerYieldReturnsToEventLoopBeforeResuming) {
  constexpr uint32_t kSSleep = 0xBF8E0001u;
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/2));
  f.cp()->set_dispatch_threads(2);

  const uint32_t code[] = {kSSleep, SOPP_S_ENDPGM};
  uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, /*grid_size=*/128, /*workgroup_size=*/64);

  bool peer_event_ran = false;
  bool peer_saw_yielded_waves = false;
  simdojo::Event peer_event{f.cp(), simdojo::EventType::TIMER_CALLBACK,
                            [&](simdojo::Tick, simdojo::Message *) {
                              peer_event_ran = true;
                              auto *wf0 = f.cu(0)->wf(0);
                              auto *wf1 = f.cu(1)->wf(0);
                              peer_saw_yielded_waves = wf0 && wf1 && wf0->trace_inst_count_ == 1 &&
                                                       wf1->trace_inst_count_ == 1;
                            }};
  f.engine->schedule_event_async(&peer_event, 2);

  ASSERT_TRUE(f.engine->step()); // Doorbell schedules both CUs for tick 1.
  EXPECT_FALSE(peer_event_ran);
  ASSERT_TRUE(f.engine->step()); // Both CUs stop after s_sleep.
  EXPECT_FALSE(peer_event_ran);
  ASSERT_TRUE(f.engine->step()); // Peer event runs before the tick-2 CU resume.
  EXPECT_TRUE(peer_event_ran);
  EXPECT_TRUE(peer_saw_yielded_waves);

  while (f.engine->step()) {
  }
  EXPECT_TRUE(f.cu(0)->is_idle());
  EXPECT_TRUE(f.cu(1)->is_idle());
}

TEST(AqlDispatchTest, QueueMutationWaitsForDispatchWorkerWindow) {
  using namespace std::chrono_literals;

  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/2));
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto blocking_plugin = std::make_unique<BlockingInstructionPlugin>();
  auto *blocker = blocking_plugin.get();
  ASSERT_TRUE(group->add(std::move(blocking_plugin)));
  f.soc_ptr->set_plugin_group(group);
  f.cp()->set_dispatch_threads(2);

  const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code));
  test::AqlQueue dispatch_queue(f.mem(), f.cp());
  amdgpu::ComputeQueueConfig removable_queue = make_inert_aql_queue(42, 0xF1000000);
  const uint64_t removable_registration = f.cp()->register_queue(removable_queue);
  ASSERT_NE(removable_registration, 0u);
  dispatch_queue.dispatch(kernel, /*grid_size=*/128, /*workgroup_size=*/64);

  ASSERT_TRUE(f.engine->step()); // Doorbell schedules the worker batch.
  auto step = std::async(std::launch::async, [&]() { return f.engine->step(); });
  const bool entered = blocker->wait_until_entered(2s);
  EXPECT_TRUE(entered) << "CU execution did not reach the blocking plugin";
  if (!entered) {
    blocker->release();
    return;
  }

  amdgpu::ComputeQueueConfig added_queue = make_inert_aql_queue(43, 0xF2000000);
  std::promise<void> registration_started_promise;
  auto registration_started = registration_started_promise.get_future();
  auto registration =
      std::async(std::launch::async, [cp = f.cp(), added_queue,
                                      started = std::move(registration_started_promise)]() mutable {
        started.set_value();
        return cp->register_queue(std::move(added_queue));
      });
  std::promise<void> removal_started_promise;
  auto removal_started = removal_started_promise.get_future();
  auto removal =
      std::async(std::launch::async, [cp = f.cp(), removable_registration,
                                      started = std::move(removal_started_promise)]() mutable {
        started.set_value();
        return cp->unregister_queue_registration(removable_registration);
      });

  registration_started.wait();
  removal_started.wait();

  EXPECT_EQ(registration.wait_for(50ms), std::future_status::timeout)
      << "queue structure changed while dispatch workers held live references";
  EXPECT_EQ(removal.wait_for(50ms), std::future_status::timeout)
      << "queue structure changed while dispatch workers held live references";

  blocker->release();
  EXPECT_TRUE(step.get());
  const uint64_t added_registration = registration.get();
  EXPECT_NE(added_registration, 0u);
  EXPECT_TRUE(removal.get());
  EXPECT_TRUE(f.cp()->unregister_queue_registration(added_registration));
}

TEST(DoorbellMonitorLifecycle, RetiresAfterLastQueueAndRestartsOnNewQueue) {
  // Regression for the idle CP doorbell poller: the monitor must stop and be joined
  // once the last host-accessible (KFD) queue is destroyed, and a later queue
  // registration must start a fresh monitor. Uses only the queue-registration
  // lifecycle (no dispatch), so the monitor thread runs on its own and its state
  // is observed through the test-only accessor.
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/1));
  amdgpu::CommandProcessor *cp = f.cp();

  auto wait_for_monitor = [&](bool expected) {
    // The loop retires on a 100us cadence; allow generous slack for CI load.
    for (int i = 0; i < 2000 && cp->doorbell_monitor_running_for_test() != expected; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return cp->doorbell_monitor_running_for_test();
  };

  EXPECT_FALSE(cp->doorbell_monitor_running_for_test())
      << "no monitor should run before any host-accessible queue is registered";

  amdgpu::ComputeQueueConfig queue = make_inert_aql_queue(7, 0xF1000000, true);
  const uint64_t registration = cp->register_queue(queue);
  ASSERT_NE(registration, 0u);
  EXPECT_TRUE(wait_for_monitor(true)) << "registering a KFD queue must start the monitor";

  EXPECT_TRUE(cp->unregister_queue_registration(registration));
  EXPECT_FALSE(cp->doorbell_monitor_running_for_test())
      << "monitor must stop after the last host-accessible queue is destroyed";
  EXPECT_FALSE(cp->doorbell_monitor_joinable_for_test())
      << "the stopped monitor must be joined before queue teardown returns";

  // A new queue landing on a CP whose monitor retired must get polling back.
  amdgpu::ComputeQueueConfig queue2 = make_inert_aql_queue(8, 0xF2000000, true);
  const uint64_t registration2 = cp->register_queue(queue2);
  ASSERT_NE(registration2, 0u);
  EXPECT_TRUE(wait_for_monitor(true)) << "a new KFD queue must restart a retired monitor";

  EXPECT_TRUE(cp->unregister_queue_registration(registration2));
  EXPECT_FALSE(cp->doorbell_monitor_running_for_test())
      << "monitor must retire again after the last queue";
  EXPECT_FALSE(cp->doorbell_monitor_joinable_for_test())
      << "the restarted monitor must also be joined during teardown";
}

TEST(DoorbellMonitorLifecycle, ConcurrentLastQueueRemovalAndRegistrationKeepsMonitorRunning) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/1));
  amdgpu::CommandProcessor *cp = f.cp();

  for (uint32_t iteration = 0; iteration < 50; ++iteration) {
    amdgpu::ComputeQueueConfig old_queue =
        make_inert_aql_queue(iteration * 2 + 1, 0xF1000000, true);
    const uint64_t old_registration = cp->register_queue(old_queue);
    ASSERT_NE(old_registration, 0u);

    amdgpu::ComputeQueueConfig new_queue =
        make_inert_aql_queue(iteration * 2 + 2, 0xF2000000, true);

    std::barrier start(3);
    std::thread remove_last([&] {
      start.arrive_and_wait();
      EXPECT_TRUE(cp->unregister_queue_registration(old_registration));
    });
    uint64_t new_registration = 0;
    std::thread register_next([&] {
      start.arrive_and_wait();
      new_registration = cp->register_queue(new_queue);
    });
    start.arrive_and_wait();
    remove_last.join();
    register_next.join();

    ASSERT_TRUE(cp->doorbell_monitor_running_for_test())
        << "registration racing last-queue removal lost the monitor at iteration " << iteration;
    ASSERT_NE(new_registration, 0u);
    ASSERT_TRUE(cp->unregister_queue_registration(new_registration));
    ASSERT_FALSE(cp->doorbell_monitor_running_for_test());
    ASSERT_FALSE(cp->doorbell_monitor_joinable_for_test());
  }
}

TEST(Pm4DispatchTest, ChecksArchitecturalLdsLimitBeforeDispatch) {
  using namespace rocjitsu::amdhsa;
  for (const char *arch : {"rdna1", "rdna2", "rdna3", "rdna3_5", "rdna4"}) {
    for (bool wgp : {false, true}) {
      for (const uint32_t blocks : {128u, 129u, 256u}) {
        SCOPED_TRACE(testing::Message()
                     << arch << " WGP_MODE=" << wgp << " 512-byte LDS blocks=" << blocks);
        VmFixture f;
        ASSERT_NO_FATAL_FAILURE(
            f.initialize(arch, 2, 10, /*lds_size_kb=*/wgp ? 64 : 128, /*sgprs_per_wf=*/128));
        constexpr uint32_t code = 0x8000, ib = 0x4000, queue_id = 71;
        auto end = build_s_endpgm(f.cu()->arch());
        ASSERT_TRUE(end.succeeded());
        f.mem()->write32(code, end.value());
        amdgpu::ComputeQueueConfig queue;
        queue.queue_id = queue_id;
        ASSERT_TRUE(f.cp()->register_drm_queue(std::move(queue)));
        std::vector<uint32_t> words;
        const auto packet = [&](amdgpu::Pm4Opcode opcode, std::initializer_list<uint32_t> payload) {
          words.push_back(0xC0000000u | ((payload.size() - 1) << 16) | (uint32_t(opcode) << 8));
          words.insert(words.end(), payload.begin(), payload.end());
        };
        uint32_t rsrc1 = 0, rsrc2 = 0;
        RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, wgp);
        RJ_AMDHSA_BITS_SET(rsrc2, COMPUTE_PGM_RSRC2_GRANULATED_LDS_SIZE, blocks);
        packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 32, 1, 1});
        packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmLo, code >> 8, 0});
        packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmRsrc1, rsrc1, rsrc2});
        packet(amdgpu::Pm4Opcode::DispatchDirect, {1, 1, 1, 1u | (1u << 15)});
        for (uint32_t i = 0; i < words.size(); ++i) {
          f.mem()->write32(ib + i * 4, words[i]);
        }
        amdgpu::Pm4Submission submission;
        submission.buffers.push_back({ib, uint32_t(words.size())});
        std::optional<bool> completed;
        submission.complete = [&](bool success) { completed = success; };
        ASSERT_TRUE(f.cp()->submit_pm4(queue_id, 0, std::move(submission)));
        for (unsigned i = 0; i < 100 && !completed; ++i) {
          f.engine->step();
        }
        EXPECT_EQ(completed, std::optional{blocks == 128});
        EXPECT_EQ(f.cp()->queue_faulted_for_test(queue_id, 0), blocks > 128);
      }
    }
  }
}

TEST(Pm4DispatchTest, BaseCoordinatesThreadgroupInfoAndIndirectZeroOrigin) {
  for (const auto *arch : {"rdna1", "rdna2", "rdna3", "rdna3_5", "rdna4"}) {
    for (uint32_t wave_size : {32u, 64u}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(wave_size);
      for (bool graphics_engine : {false, true}) {
        VmFixture f;
        ASSERT_NO_FATAL_FAILURE(
            f.initialize(arch, 1, 8, 64, 106, 256, /*num_shader_engines=*/1, /*max_ticks=*/0));
        auto *snapshots = f.capture_halts();
        amdgpu::ComputeQueueConfig queue;
        queue.queue_id = 71;
        ASSERT_TRUE(f.cp()->register_drm_queue(std::move(queue)));
        constexpr uint64_t code = 0x8000, ib = 0x4000, indirect = 0x6010;
        const bool unpacked_ids =
            std::string_view(arch) == "rdna1" || std::string_view(arch) == "rdna2";
        if (unpacked_ids) {
          f.mem()->write32(code, 0xbe86037c); // s_mov_b32 s6, m0
          f.mem()->write32(code + 4, SOPP_S_ENDPGM);
        } else {
          f.mem()->write32(code, 0xbfb00000); // s_endpgm
        }
        for (uint32_t i = 0; i < 3; ++i) {
          f.mem()->write32(indirect + i * 4, 1);
        }
        std::vector<uint32_t> words;
        auto packet = [&](amdgpu::Pm4Opcode opcode, std::initializer_list<uint32_t> payload) {
          words.push_back(0xc0000000 | ((payload.size() - 1) << 16) | (uint32_t(opcode) << 8));
          words.insert(words.end(), payload.begin(), payload.end());
        };
        const bool sgpr_ids = std::string_view(arch) != "rdna4";
        const bool rdna1 = std::string_view(arch) == "rdna1";
        const uint32_t initiator = 1u | (wave_size == 32 ? 1u << 15 : 0);
        const uint32_t size_x = wave_size == 32 ? 11 : 13;
        const uint32_t size_y = wave_size == 32 ? 3 : 5;
        packet(amdgpu::Pm4Opcode::SetShReg,
               {amdgpu::kPm4ComputeStartX, 2, 3, 4}); // COMPUTE_START_X/Y/Z.
        packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, size_x, size_y,
                                             2}); // Three waves, with a partial final wave.
        packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeUserData0, 0x12345678, 0xabcdef01});
        packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmLo, uint32_t(code >> 8), 0});
        packet(amdgpu::Pm4Opcode::SetShReg,
               {amdgpu::kPm4ComputePgmRsrc2, (2u << 1) | (7u << 7) | (1u << 10) | (2u << 11)});
        packet(amdgpu::Pm4Opcode::DispatchDirect, {3, 4, 5, initiator}); // One group at (2,3,4).
        packet(amdgpu::Pm4Opcode::LoadShRegIndex,
               {uint32_t(indirect), 0, amdgpu::kPm4ComputeUserData0, 3}); // LOAD_SH_REG_INDEX.
        if (graphics_engine) {
          packet(amdgpu::Pm4Opcode::SetBase,
                 {1, 0x6000, 0}); // SET_BASE for graphics DISPATCH_INDIRECT.
          packet(amdgpu::Pm4Opcode::DispatchIndirect, {0x10, initiator | 4});
        } else {
          packet(amdgpu::Pm4Opcode::DispatchIndirect, {uint32_t(indirect), 0, initiator | 4});
        }
        packet(amdgpu::Pm4Opcode::Nop, {0});
        for (uint32_t i = 0; i < words.size(); ++i) {
          f.mem()->write32(ib + i * 4, words[i]);
        }
        bool completed = false, succeeded = false;
        amdgpu::Pm4Submission submission;
        submission.graphics_engine = graphics_engine;
        submission.buffers.push_back({ib, uint32_t(words.size())});
        // The real driver keeps a VM primary alive while waiting for its fence.
        f.engine->register_as_primary();
        submission.complete = [&](bool success) {
          completed = true;
          succeeded = success;
          f.engine->primary_release();
        };
        ASSERT_TRUE(f.cp()->submit_pm4(71, 0, std::move(submission)));
        f.engine->run();
        ASSERT_TRUE(completed) << "snapshots=" << snapshots->snapshots().size();
        ASSERT_TRUE(succeeded);
        ASSERT_EQ(snapshots->snapshots().size(), 6u);
        std::array<uint32_t, 3> wave_counts{};
        for (size_t i = 0; i < 6; ++i) {
          const auto &wave = snapshots->snapshots()[i];
          const bool based = i < 3;
          EXPECT_EQ(wave.wf_size, wave_size);
          EXPECT_EQ(wave.sgpr(0), based ? 0x12345678u : 1u);
          EXPECT_EQ(wave.sgpr(1), based ? 0xabcdef01u : 1u);
          if (unpacked_ids) {
            EXPECT_EQ(wave.sgpr(6), 0u); // Ordinary GFX10 compute wave entry M0.
          }
          uint32_t wave_id;
          if (sgpr_ids) {
            EXPECT_EQ(wave.sgpr(2), based ? 2u : 0u);
            EXPECT_EQ(wave.sgpr(3), based ? 3u : 0u);
            EXPECT_EQ(wave.sgpr(4), based ? 4u : 0u);
            const uint32_t info = wave.sgpr(5);
            wave_id = (info >> 6) & 31;
            ASSERT_LT(wave_id, 3u);
            EXPECT_EQ(info, 3u | (wave_id << 6) | (rdna1 ? 0u : wave_id << 20) |
                                (wave_id == 0 ? 1u << 31 : 0));
          } else {
            EXPECT_EQ(wave.ttmp(9), based ? 2u : 0u);
            EXPECT_EQ(wave.ttmp(7), based ? (4u << 16) | 3u : 0u);
            wave_id = (wave.ttmp(8) >> 25) & 31;
            EXPECT_EQ(wave.sgpr(2), 3u | (wave_id << 6));
          }
          ASSERT_LT(wave_id, 3u);
          ++wave_counts[wave_id];
          for (uint32_t lane = 0; lane < wave_size; ++lane) {
            const uint32_t tid = wave_id * wave_size + lane;
            EXPECT_EQ(bool(wave.exec & (uint64_t{1} << lane)), tid < size_x * size_y * 2);
            if (!(wave.exec & (uint64_t{1} << lane))) {
              continue;
            }
            const uint32_t x = tid % size_x, y = (tid / size_x) % size_y,
                           z = tid / (size_x * size_y);
            if (unpacked_ids) {
              EXPECT_EQ(wave.vgpr(0, lane), x);
              EXPECT_EQ(wave.vgpr(1, lane), y);
              EXPECT_EQ(wave.vgpr(2, lane), z);
            } else {
              EXPECT_EQ(wave.vgpr(0, lane), x | (y << 10) | (z << 20));
            }
          }
        }
        EXPECT_EQ(wave_counts, (std::array<uint32_t, 3>{2, 2, 2}));
      }
    }
  }
}

TEST(Pm4DispatchTest, NativeRingFetchesRaw57BitBranchTarget) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5"));
  auto *halts = f.capture_halts();
  constexpr uint64_t code = 0x8000, ring = 0x9000, target_page = 0xa000;
  constexpr uint64_t target = (uint64_t{1} << 56) | target_page;
  constexpr uint64_t root = 0x1000, leaf_table = 0x5000;
  // The low ring and the high target share the lower four page-table levels.
  f.mem()->write64(root + (target >> 48) * sizeof(uint64_t), (root + 4096) | 1);
  for (uint64_t table = root; table < leaf_table; table += 4096) {
    f.mem()->write64(table, (table + 4096) | 1);
  }
  for (uint64_t page : {code, ring, target_page}) {
    f.mem()->write64(leaf_table + (page >> 12) * sizeof(uint64_t),
                     page | (uint64_t{1} << 63) | 0x71);
  }
  const auto space = f.soc_ptr->gpu_vm().register_unrouted_gfx12_address_space(
      77, root, std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*f.mem()));
  ASSERT_TRUE(space);
  const auto setpc = build_s_setpc_b64(0, f.cu()->arch());
  const auto endpgm = build_s_endpgm(f.cu()->arch());
  ASSERT_TRUE(setpc.succeeded());
  ASSERT_TRUE(endpgm.succeeded());
  f.mem()->write32(code, setpc.value());
  f.mem()->write32(target_page, endpgm.value());
  const uint32_t packets[] = {
      0xc0037600,
      amdgpu::kPm4ComputeNumThreadX,
      1,
      1,
      1,
      0xc0027600,
      amdgpu::kPm4ComputePgmLo,
      uint32_t(code >> 8),
      0,
      0xc0017600,
      amdgpu::kPm4ComputePgmRsrc2,
      2u << 1,
      0xc0027600,
      amdgpu::kPm4ComputeUserData0,
      uint32_t(target),
      uint32_t(target >> 32),
      0xc0031500,
      1,
      1,
      1,
      0x8001,
  };
  for (size_t i = 0; i < std::size(packets); ++i) {
    f.mem()->write32(ring + i * sizeof(uint32_t), packets[i]);
  }
  const auto registration =
      f.cp()->register_queue({.address_space = space,
                              .process_id = 77,
                              .queue_id = 71,
                              .ring_base_va = ring,
                              .ring_size = 256,
                              .read_ptr_va = ring + 256,
                              .packet_format = amdgpu::QueuePacketFormat::Pm4});
  ASSERT_NE(registration, 0u);
  ASSERT_EQ(f.cp()->notify_pm4_queue_doorbell(registration, std::size(packets)),
            amdgpu::QueueSubmissionStatus::Accepted);
  f.engine->run();
  EXPECT_FALSE(f.cp()->queue_faulted_for_test(71, 77));
  EXPECT_EQ(halts->snapshots().size(), 1u);
  EXPECT_TRUE(f.cp()->unregister_pm4_queue_registration(registration));
}

TEST(Pm4DispatchTest, Gfx10Wave64SharedVgprsAliasAcrossHalves) {
  const uint32_t shader[] = {
      0x4a040081, // v_add_nc_u32 v2, 1, v0 (lane + 1)
      0xbefe0380, // s_mov_b32 exec_lo, 0
      0x7e100302, // v_mov_b32 v8, v2 (upper half writes 33..64)
      0xbeff0380, // s_mov_b32 exec_hi, 0
      0xbefe03c1, // s_mov_b32 exec_lo, -1
      0x7e100302, // v_mov_b32 v8, v2 (lower half writes 1..32)
      0xbeff03c1, // s_mov_b32 exec_hi, -1
      0x7e060308, // v_mov_b32 v3, v8
      SOPP_S_ENDPGM,
  };
  for (auto arch : {"rdna1", "rdna2"}) {
    for (bool shared : {false, true}) {
      SCOPED_TRACE(::testing::Message() << arch << " shared=" << shared);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(arch));
      auto *halts = f.capture_halts();
      amdgpu::ComputeQueueConfig queue;
      queue.queue_id = 71;
      ASSERT_TRUE(f.cp()->register_drm_queue(std::move(queue)));
      f.mem()->load_image(reinterpret_cast<const uint8_t *>(shader), sizeof(shader), 0x8000);
      const uint32_t words[] = {
          0xc0037600,
          amdgpu::kPm4ComputeNumThreadX,
          64,
          1,
          1,
          0xc0027600,
          amdgpu::kPm4ComputePgmLo,
          0x80,
          0,
          0xc0017600,
          amdgpu::kPm4ComputePgmRsrc1,
          shared ? 1u : 3u, // 8 or 16 private VGPRs
          0xc0017600,
          amdgpu::kPm4ComputePgmRsrc3Gfx10,
          shared ? 1u : 0u,
          0xc0031500,
          1,
          1,
          1,
          1,
      };
      f.mem()->load_image(reinterpret_cast<const uint8_t *>(words), sizeof(words), 0x4000);
      amdgpu::Pm4Submission submission;
      submission.buffers.push_back({0x4000, std::size(words)});
      std::vector<bool> completions;
      submission.complete = [&](bool ok) { completions.push_back(ok); };
      ASSERT_TRUE(f.cp()->submit_pm4(71, 0, std::move(submission)));
      f.engine->run();
      ASSERT_EQ(completions, std::vector<bool>{true});
      ASSERT_EQ(halts->snapshots().size(), 1u);
      const auto &wave = halts->snapshots().back();
      for (unsigned lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(wave.vgpr(3, lane), (shared ? lane % 32 : lane) + 1) << lane;
      }
    }
  }
}

TEST(Pm4DispatchTest, Gfx10OrderedAppendReturnsCountsInGridOrder) {
  for (const auto *arch : {"rdna1", "rdna2"}) {
    for (bool per_group : {false, true}) {
      SCOPED_TRACE(::testing::Message() << arch << ", per_group=" << per_group);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(arch, /*num_cus=*/2));
      auto *halts = f.capture_halts();
      uint32_t completed = 0;
      // Submit two independent counter streams under the same process. The second
      // dispatch continues its ring's sequence. The last dispatch starts a new IB that resets it.
      const uint32_t ids_per_group = per_group ? 1 : 2;
      for (uint32_t stream = 0; stream < 2; ++stream) {
        const uint32_t queue_id = 71 + stream;
        const uint32_t code = 0x8000 + 0x100 * stream, ib = 0x4000 + 0x100 * stream;
        amdgpu::ComputeQueueConfig queue;
        queue.queue_id = queue_id;
        ASSERT_TRUE(f.cp()->register_drm_queue(std::move(queue)));

        std::vector<uint32_t> shader{
            0xbe83037c, // s_mov_b32 s3, m0 (capture launch state)
            0x93fcff02,
            0x000c0006, // s_bfe_u32 m0, s2, {offset=6, width=12}
        };
        if (per_group) {
          // Only the first wave releases the group's shared ordered ID.
          shader.push_back(0xbf0c9f02); // s_bitcmp0_b32 s2, 31
          shader.push_back(0xbf850004); // s_cbranch_scc1 to s_endpgm
        }
        const uint32_t count[] = {
            0x7e020281, // v_mov_b32 v1, 1
            0xd8fe0300 | (4 * stream),
            0x02000001, // ds_ordered_count v2, v1 release, done, gds
            0xbf8cc07f, // s_waitcnt lgkmcnt(0)
            SOPP_S_ENDPGM,
        };
        shader.insert(shader.end(), std::begin(count), std::end(count));
        f.mem()->load_image(reinterpret_cast<const uint8_t *>(shader.data()), shader.size() * 4,
                            code);
        std::vector<uint32_t> words;
        auto packet = [&](amdgpu::Pm4Opcode opcode, std::initializer_list<uint32_t> payload) {
          words.push_back(0xc0000000 | ((payload.size() - 1) << 16) | (uint32_t(opcode) << 8));
          words.insert(words.end(), payload);
        };
        packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 128, 1, 1});
        packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmLo, code >> 8, 0});
        // S0 = prior count, S1 = group X, S2 = group info.
        packet(amdgpu::Pm4Opcode::SetShReg,
               {amdgpu::kPm4ComputePgmRsrc2, (1u << 1) | (1u << 7) | (1u << 10)});
        const uint32_t initiator = 1 | (1u << 3) | (uint32_t(per_group) << 4);
        auto dispatch = [&](uint32_t groups, uint32_t prior_count) {
          packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeUserData0, prior_count});
          packet(amdgpu::Pm4Opcode::DispatchDirect, {groups, 1, 1, initiator});
        };
        dispatch(1, 0);
        dispatch(2, ids_per_group);
        const uint32_t reset_start = words.size();
        dispatch(1, 3 * ids_per_group);
        f.mem()->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, ib);
        amdgpu::Pm4Submission submission;
        submission.buffers.push_back({ib, reset_start});
        submission.buffers.push_back({.address = ib + 4 * reset_start,
                                      .dwords = uint32_t(words.size()) - reset_start,
                                      .reset_gds_wave_id = true});
        f.engine->register_as_primary();
        submission.complete = [&](bool ok) {
          EXPECT_TRUE(ok);
          ++completed;
          f.engine->primary_release();
        };
        ASSERT_TRUE(f.cp()->submit_pm4(queue_id, 0, std::move(submission)));
      }
      f.engine->run();
      EXPECT_EQ(completed, 2u);
      ASSERT_EQ(halts->snapshots().size(), 16u);
      for (const auto &wave : halts->snapshots()) {
        ASSERT_EQ(wave.wf_size, 64u);
        const uint32_t wave_in_group = wave.vgpr(0, 0) / 64;
        const uint32_t group = wave.sgpr(1);
        const uint32_t index = per_group ? group : 2 * group + wave_in_group;
        const uint32_t prior_count = wave.sgpr(0);
        const uint32_t start_id = prior_count == 3 * ids_per_group ? 0 : prior_count;
        EXPECT_EQ(wave.sgpr(3), 0u); // Guest code moves the SPI-provided term into M0.
        EXPECT_EQ((wave.sgpr(2) >> 6) & 0xfff, start_id + index);
        if (!per_group || wave_in_group == 0) {
          EXPECT_EQ(wave.vgpr(2, 0), prior_count + index);
        }
      }
      f.cu()->gws_device().access_gds(f.cu()->arch(), 0, [&](amdgpu::Lds &gds) {
        for (uint32_t address : {0u, 4u}) {
          EXPECT_EQ(gds.read32(address), 4 * ids_per_group);
        }
      });
    }
  }
}

TEST(Pm4DispatchTest, MaskedPredExecDoesNotReplaySkippedNativeRingTail) {
  for (const auto *arch : {"cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    for (uint64_t initial_cursor : {0u, 6u}) {
      SCOPED_TRACE(initial_cursor);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(arch));
      constexpr uint64_t kRing = 0x9000, kReadPointer = 0x8000;
      constexpr uint32_t kOutput = 0xb000, kRingDwords = 8;
      // XCD 0 skips the write selected only for XCD 1, up to the producer cursor.
      const uint32_t words[] = {0xc0002300, (1u << 25) | 5, 0xc0033700, 5u << 8, kOutput, 0, 99};
      for (size_t i = 0; i < std::size(words); ++i) {
        f.mem()->write32(kRing + (initial_cursor + i) % kRingDwords * 4, words[i]);
      }
      f.mem()->write32(kReadPointer, initial_cursor);
      const auto registration = f.cp()->register_pm4_queue({
          .address_space = {},
          .ring_base = kRing,
          .ring_size_bytes = kRingDwords * 4,
          .consumer_pointer_address = kReadPointer,
          .initial_consumer_cursor = initial_cursor,
      });
      ASSERT_NE(registration, 0u);
      const uint64_t producer = initial_cursor + std::size(words);
      ASSERT_EQ(f.cp()->notify_pm4_queue_doorbell(registration, producer),
                amdgpu::QueueSubmissionStatus::Accepted);
      f.engine->run();
      EXPECT_EQ(f.mem()->read32(kReadPointer), producer % kRingDwords);
      EXPECT_EQ(f.mem()->read32(kOutput), 0u);
      EXPECT_FALSE(f.cp()->queue_faulted_for_test(0, 0));
      EXPECT_TRUE(f.cp()->unregister_pm4_queue_registration(registration));
    }
  }
}

TEST(Pm4DispatchTest, CondExecDoesNotReplaySkippedNativeRingTail) {
  for (const auto *arch : {"rdna3", "rdna4", "cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    for (uint64_t initial_cursor : {0u, 14u}) {
      SCOPED_TRACE(initial_cursor);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(arch));
      constexpr uint64_t kRing = 0x9000, kReadPointer = 0x8000;
      constexpr uint32_t kOutput = 0xb000, kPredicate = 0xb010, kRingDwords = 16;
      const uint32_t words[] = {0xc0032200, kPredicate, 0,       0, 5,
                                0xc0033700, 5u << 8,    kOutput, 0, 99};
      f.mem()->write32(kPredicate, 0);
      for (size_t i = 0; i < std::size(words); ++i) {
        f.mem()->write32(kRing + (initial_cursor + i) % kRingDwords * 4, words[i]);
      }
      f.mem()->write32(kReadPointer, initial_cursor);
      const auto registration = f.cp()->register_pm4_queue({
          .address_space = {},
          .ring_base = kRing,
          .ring_size_bytes = kRingDwords * 4,
          .consumer_pointer_address = kReadPointer,
          .initial_consumer_cursor = initial_cursor,
      });
      ASSERT_NE(registration, 0u);
      const uint64_t producer = initial_cursor + std::size(words);
      ASSERT_EQ(f.cp()->notify_pm4_queue_doorbell(registration, producer),
                amdgpu::QueueSubmissionStatus::Accepted);
      f.engine->run();
      EXPECT_EQ(f.mem()->read32(kReadPointer), producer % kRingDwords);
      EXPECT_EQ(f.mem()->read32(kOutput), 0u);
      EXPECT_FALSE(f.cp()->queue_faulted_for_test(0, 0));
      EXPECT_TRUE(f.cp()->unregister_pm4_queue_registration(registration));
    }
  }
}

TEST(Pm4DispatchTest, BooleanPredicationOrdersReadsAndOnlySuppressesFlaggedPackets) {
  for (const auto *arch :
       {"rdna1", "rdna2", "rdna3", "rdna3_5", "rdna4", "cdna1", "cdna2", "cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, 8, 64, 106, 256, 1, 0));
    amdgpu::ComputeQueueConfig queue;
    queue.queue_id = 71;
    ASSERT_TRUE(f.cp()->register_drm_queue(std::move(queue)));
    constexpr uint64_t ib = 0x4000, predicate = 0x6000, output = 0x7000;
    std::vector<uint32_t> words;
    auto packet = [&](amdgpu::Pm4Opcode opcode, std::initializer_list<uint32_t> payload,
                      bool predicated = false) {
      words.push_back(0xc0000000 | ((payload.size() - 1) << 16) | (uint32_t(opcode) << 8) |
                      uint32_t(predicated));
      words.insert(words.end(), payload.begin(), payload.end());
    };
    std::vector<uint32_t> expected;
    const auto write = [&](bool predicated, bool executed) {
      const uint32_t address = output + expected.size() * 4;
      packet(amdgpu::Pm4Opcode::WriteData, {5u << 8, address, 0, 0x1234}, predicated);
      expected.push_back(executed ? 0x1234 : 0);
    };
    for (uint32_t operation : {3u, 4u}) {
      for (uint64_t value : {uint64_t{0}, uint64_t{1}, uint64_t{1} << 32}) {
        for (bool visible : {false, true}) {
          packet(amdgpu::Pm4Opcode::WriteData,
                 {5u << 8, predicate, 0, uint32_t(value), uint32_t(value >> 32)});
          packet(amdgpu::Pm4Opcode::SetPredication,
                 {(operation << 16) | (uint32_t(visible) << 8), predicate, 0});
          const bool nonzero = operation == 4 ? uint32_t(value) != 0 : value != 0;
          write(true, nonzero == visible);
          write(false, true);
          packet(amdgpu::Pm4Opcode::SetPredication, {0, 0, 0});
          write(true, true);
          // COND_EXEC reads only the low dword, independent of SET_PREDICATION width.
          packet(amdgpu::Pm4Opcode::CondExec, {predicate, 0, 0, 5});
          write(false, uint32_t(value) != 0);
          write(false, true);
        }
      }
    }
    for (uint32_t i = 0; i < words.size(); ++i) {
      f.mem()->write32(ib + i * 4, words[i]);
    }
    for (uint32_t i = 0; i < expected.size(); ++i) {
      f.mem()->write32(output + i * 4, 0);
    }
    bool completed = false, succeeded = false;
    amdgpu::Pm4Submission submission;
    submission.graphics_engine = true;
    submission.buffers.push_back({ib, uint32_t(words.size())});
    f.engine->register_as_primary();
    submission.complete = [&](bool success) {
      completed = true;
      succeeded = success;
      f.engine->primary_release();
    };
    ASSERT_TRUE(f.cp()->submit_pm4(71, 0, std::move(submission)));
    f.engine->run();
    ASSERT_TRUE(completed);
    ASSERT_TRUE(succeeded);
    for (uint32_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(f.mem()->read32(output + i * 4), expected[i]) << i;
    }
  }
}

TEST(Pm4DispatchTest, InstructionFailureReclaimsWgpReservationsForOtherQueues) {
  using namespace rocjitsu::amdhsa;
  constexpr uint32_t kSSubvectorLoopBegin = 0xBD800000u;

  constexpr uint32_t kFirstQueue = 71;
  for (uint32_t dispatch_threads : {1u, 2u}) {
    for (uint32_t failed_workgroups : {1u, 2u, 3u}) {
      for (uint32_t wgp_lds_bytes : {32u * 1024, 64u * 1024}) {
        // The recovery dispatch must consume the entire paired 128 KiB pool.
        const uint32_t recovery_workgroups = 128 * 1024 / wgp_lds_bytes;
        const uint32_t recovery_waves = 2 * recovery_workgroups;
        SCOPED_TRACE(std::format("threads={} workgroups={} wgp_lds_bytes={}", dispatch_threads,
                                 failed_workgroups, wgp_lds_bytes));
        VmFixture f;
        ASSERT_NO_FATAL_FAILURE(
            f.initialize("rdna1", 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
        f.cp()->set_dispatch_threads(dispatch_threads);
        auto *snapshots = f.capture_halts();
        auto lifecycle = std::make_unique<CancellationLifecyclePlugin>();
        auto *observed = lifecycle.get();
        ASSERT_TRUE(f.plugin_group_->add(std::move(lifecycle)));
        std::array<bool, 2> completed{};
        std::array<bool, 2> succeeded{};
        for (uint32_t index = 0; index < 2; ++index) {
          amdgpu::ComputeQueueConfig queue;
          queue.queue_id = kFirstQueue + index;
          ASSERT_TRUE(f.cp()->register_drm_queue(std::move(queue)));

          const uint64_t code = 0x8000 + index * 0x1000;
          const uint64_t ib = 0x4000 + index * 0x1000;
          f.mem()->write32(code, index == 0 ? kSSubvectorLoopBegin : SOPP_S_ENDPGM);
          std::vector<uint32_t> words;
          const auto packet = [&](amdgpu::Pm4Opcode opcode,
                                  std::initializer_list<uint32_t> payload) {
            words.push_back(0xC0000000u | ((payload.size() - 1) << 16) | (uint32_t(opcode) << 8));
            words.insert(words.end(), payload.begin(), payload.end());
          };
          uint32_t rsrc1 = 0, rsrc2 = 0;
          RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, 1);
          RJ_AMDHSA_BITS_SET(rsrc2, COMPUTE_PGM_RSRC2_GRANULATED_LDS_SIZE, wgp_lds_bytes / 512);
          packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 64, 1, 1});
          packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmLo, uint32_t(code >> 8), 0});
          packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmRsrc1, rsrc1, rsrc2});
          packet(amdgpu::Pm4Opcode::DispatchDirect,
                 {index == 0 ? failed_workgroups : recovery_workgroups, 1, 1,
                  1u | (1u << 15)}); // Wave32.
          for (uint32_t i = 0; i < words.size(); ++i) {
            f.mem()->write32(ib + i * 4, words[i]);
          }

          amdgpu::Pm4Submission submission;
          submission.buffers.push_back({ib, uint32_t(words.size())});
          // Keep the second queue pending until the first reports failure. The
          // first grid may also have workgroups that never found LDS capacity.
          submission.ready = [&, index](util::DiagnosticEmitter) -> util::FailureOr<bool> {
            return index == 0 || completed[0];
          };
          f.engine->register_as_primary();
          submission.complete = [&, index](bool success) {
            EXPECT_FALSE(completed[index]);
            completed[index] = true;
            succeeded[index] = success;
            EXPECT_TRUE(f.cu(0)->is_idle());
            EXPECT_TRUE(f.cu(1)->is_idle());
            f.engine->primary_release();
          };
          ASSERT_TRUE(f.cp()->submit_pm4(kFirstQueue + index, 0, std::move(submission)));
        }

        f.engine->run();
        EXPECT_EQ(completed, (std::array{true, true}));
        EXPECT_EQ(succeeded, (std::array{false, true}));
        EXPECT_TRUE(f.cp()->queue_faulted_for_test(kFirstQueue, 0));
        EXPECT_FALSE(f.cp()->queue_faulted_for_test(kFirstQueue + 1, 0));
        EXPECT_EQ(observed->halts, recovery_waves);
        EXPECT_EQ(observed->completed_workgroups, recovery_workgroups);
        EXPECT_EQ(observed->completed_dispatches, 1u);
        EXPECT_GT(observed->cancellations, 0u);
        EXPECT_EQ(observed->launches, observed->cancellations + observed->halts);
        if (wgp_lds_bytes == 64 * 1024 && failed_workgroups == 2) {
          EXPECT_EQ(observed->launches, 4u + recovery_waves);
          EXPECT_EQ(observed->cancellations, 4u);
        }
        ASSERT_EQ(snapshots->snapshots().size(), recovery_waves);
        for (const auto &wave : snapshots->snapshots()) {
          EXPECT_GE(wave.lds_size_bytes, wgp_lds_bytes);
        }
      }
    }
  }
}

TEST(AqlDispatchTest, ForcedCloseCancelsWavesAndReclaimsLdsWithoutCompletion) {
  using namespace rocjitsu::plugins::race_detector;
  for (std::string_view arch : {"cdna4", "rdna1", "cdna5"}) {
    SCOPED_TRACE(arch);
    const bool wgp = arch == "rdna1";
    const unsigned expected_waves = wgp ? 4u : 2u;
    const bool clustered = arch == "cdna5";
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 2, 10, /*lds_size_kb=*/60, 128));
    auto lifecycle = std::make_unique<CancellationLifecyclePlugin>();
    auto *observed = lifecycle.get();
    auto race_plugin = std::make_unique<RaceDetectorPlugin>();
    const auto *race = race_plugin.get();
    std::vector<std::weak_ptr<WaveRaceState>> detectors;
    observed->on_launch = [&](amdgpu::Wavefront &wave) {
      const auto *state = static_cast<RaceWavefrontState *>(wave.plugin_state(race->slot_index()));
      ASSERT_NE(state, nullptr);
      detectors.emplace_back(state->race_state);
    };
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    ASSERT_TRUE(group->add(std::move(race_plugin)));
    ASSERT_TRUE(group->add(std::move(lifecycle)));
    f.soc_ptr->set_plugin_group(group);
    const uint32_t code[] = {SOPP_S_NOP, clustered ? 0xBFB00000u : SOPP_S_ENDPGM};
    // The two workgroups fill both 60 KiB CU halves of the WGP.
    constexpr uint32_t lds_bytes = 60 * 1024;
    const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code), 128, 256, 2, lds_bytes, wgp);
    const auto submit = [&](test::AqlQueue &queue, uint64_t signal) {
      init_completion_signal(f.mem(), signal);
      if (clustered) {
        amdgpu::AmdExtKernelDispatchPacket packet{};
        packet.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
        packet.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
        packet.setup = 1;
        packet.workgroup_size_x = 32;
        packet.workgroup_size_y = packet.workgroup_size_z = 1;
        packet.cluster_count_x = packet.cluster_count_y = packet.cluster_count_z = 1;
        packet.cluster_size_x = 2;
        packet.cluster_size_y = packet.cluster_size_z = 1;
        packet.group_segment_size = lds_bytes;
        packet.kernel_object = kernel;
        packet.completion_signal.handle = signal;
        queue.submit(packet);
      } else {
        queue.submit(make_dispatch_packet(kernel, signal, 128, 64));
      }
    };
    test::AqlQueue first(f.mem(), f.cp());
    submit(first, 0x3000);
    ASSERT_TRUE(f.engine->step());
    ASSERT_EQ(observed->launches, expected_waves);
    EXPECT_EQ(observed->halts, 0u);
    f.cp()->unregister_queue(1, 0);
    EXPECT_EQ(observed->cancellations, expected_waves);
    EXPECT_EQ(observed->halts, 0u);
    EXPECT_EQ(observed->completed_workgroups, 0u);
    EXPECT_EQ(observed->completed_dispatches, 0u);
    EXPECT_EQ(completion_signal_value(f.mem(), 0x3000), 1);
    ASSERT_EQ(detectors.size(), observed->launches);
    for (const auto &detector : detectors)
      EXPECT_TRUE(detector.expired());
    EXPECT_TRUE(f.cu(0)->is_idle());
    EXPECT_TRUE(f.cu(1)->is_idle());
    EXPECT_TRUE(f.cp()->cluster_lds_targets(1, 0, 3).empty());

    // Reuse the same queue storage and the entire LDS capacity after close.
    test::AqlQueue second(f.mem(), f.cp(), test::AqlQueue::DEFAULT_RING_ADDR,
                          test::AqlQueue::DEFAULT_RING_SIZE, test::AqlQueue::DEFAULT_READ_PTR_ADDR,
                          test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
                          test::AqlQueue::DEFAULT_DOORBELL_ADDR, false, 2);
    submit(second, 0x4000);
    for (uint32_t step = 0; step < 1000 && f.engine->step(); ++step) {
    }
    EXPECT_EQ(completion_signal_value(f.mem(), 0x4000), 0);
    EXPECT_FALSE(f.cp()->queue_faulted_for_test(2, 0));
    EXPECT_EQ(observed->cancellations, expected_waves);
    EXPECT_EQ(observed->halts, expected_waves);
    EXPECT_EQ(observed->completed_workgroups, 2u);
    EXPECT_EQ(observed->completed_dispatches, 1u);
    EXPECT_EQ(observed->launches, observed->cancellations + observed->halts);
    ASSERT_EQ(detectors.size(), observed->launches);
    for (const auto &detector : detectors)
      EXPECT_TRUE(detector.expired());
  }
}

TEST(ClusterDispatchTest, RollbackCancellationWaitsForRuntimeWaveStateSnapshot) {
  using namespace std::chrono_literals;
  class SnapshotCancellationPlugin final : public CancellationLifecyclePlugin {
  public:
    std::promise<void> cancellation_entered;
    void onAmdgpuWavefrontCancelled(amdgpu::Wavefront &wave) override {
      CancellationLifecyclePlugin::onAmdgpuWavefrontCancelled(wave);
      cancellation_entered.set_value();
    }
  };
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize());
  auto plugin = std::make_unique<SnapshotCancellationPlugin>();
  auto *observed = plugin.get();
  auto cancelled = observed->cancellation_entered.get_future();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fixture.soc_ptr->set_plugin_group(group);
  const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  const uint64_t kernel = fixture.write_kernel(0x1000, code, sizeof(code));
  test::AqlQueue queue(fixture.mem(), fixture.cp());
  queue.dispatch(kernel, 32, 32);
  ASSERT_TRUE(fixture.engine->step());
  auto *wave = fixture.cu()->wf(0);
  ASSERT_NE(wave, nullptr);
  const uint32_t dispatch_id = wave->dispatch_id();
  const uint32_t workgroup_id = wave->wg_id();
  std::promise<void> rollback_started;
  auto started = rollback_started.get_future();
  std::thread rollback;
  fixture.cu()->with_wave_state_locked([&] {
    rollback = std::thread([&] {
      rollback_started.set_value();
      fixture.cu()->abort_workgroup(dispatch_id, workgroup_id);
    });
    started.wait();
    // Cancellation observers read live wave state, so they must wait for a
    // runtime snapshot to release the same mutex before the wave is retired.
    EXPECT_EQ(cancelled.wait_for(50ms), std::future_status::timeout);
  });
  rollback.join();
  EXPECT_EQ(cancelled.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(observed->cancellations, 1u);
  EXPECT_EQ(observed->halts, 0u);
  EXPECT_EQ(observed->completed_workgroups, 0u);
  EXPECT_TRUE(wave->is_halted());
}

TEST(ClusterDispatchTest, LaterPeerSetupRollbackCancelsOnlyThatWaveIncarnation) {
  using namespace rocjitsu::amdhsa;
  using namespace rocjitsu::plugins::race_detector;
  for (uint32_t dispatch_threads : {1u, 2u}) {
    SCOPED_TRACE(dispatch_threads);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 2, 1, 64, 128));
    f.cp()->set_dispatch_threads(dispatch_threads);
    constexpr uint32_t process_id = 77;
    auto physical = std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*f.mem());
    auto address_space = f.soc_ptr->gpu_vm().register_translated(
        process_id, std::make_shared<amdgpu::IdentityAddressSpaceTranslator>(), physical);
    ASSERT_TRUE(address_space);
    auto lifecycle = std::make_unique<CancellationLifecyclePlugin>();
    auto *observed = lifecycle.get();
    auto race_plugin = std::make_unique<RaceDetectorPlugin>();
    const auto *race = race_plugin.get();
    std::vector<std::weak_ptr<WaveRaceState>> detectors;
    uint32_t invalidations = 0;
    observed->on_launch = [&](amdgpu::Wavefront &wave) {
      const auto *state = static_cast<RaceWavefrontState *>(wave.plugin_state(race->slot_index()));
      ASSERT_NE(state, nullptr);
      if (observed->launches == 2) {
        EXPECT_TRUE(detectors.front().expired());
      }
      detectors.emplace_back(state->race_state);
      EXPECT_EQ(wave.debug_read_sgpr(0), 0x12345678u);
      if (invalidations == 0) {
        ASSERT_TRUE(f.soc_ptr->gpu_vm().invalidate(address_space));
        ++invalidations;
      }
    };
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    ASSERT_TRUE(group->add(std::move(race_plugin)));
    ASSERT_TRUE(group->add(std::move(lifecycle)));
    f.soc_ptr->set_plugin_group(group);
    const uint32_t end = 0xBFB00000u;
    const uint64_t kernel = f.write_kernel(0x1000, &end, sizeof(end), 128, 256, 1);
    uint16_t preload = 0;
    RJ_AMDHSA_BITS_SET(preload, KERNARG_PRELOAD_SPEC_LENGTH, 1);
    f.mem()->load_image(reinterpret_cast<const uint8_t *>(&preload), sizeof(preload),
                        kernel + offsetof(kernel_descriptor_t, kernarg_preload));
    f.mem()->write32(0x2000, 0x12345678u);
    init_completion_signal(f.mem(), 0x3000);
    test::AqlQueue queue(
        f.mem(), f.cp(), test::AqlQueue::DEFAULT_RING_ADDR, test::AqlQueue::DEFAULT_RING_SIZE,
        test::AqlQueue::DEFAULT_READ_PTR_ADDR, test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
        test::AqlQueue::DEFAULT_DOORBELL_ADDR, false, 1, address_space, process_id);
    amdgpu::AmdExtKernelDispatchPacket packet{};
    packet.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
    packet.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
    packet.setup = 1;
    packet.workgroup_size_x = 32;
    packet.workgroup_size_y = packet.workgroup_size_z = 1;
    packet.cluster_count_x = packet.cluster_count_y = packet.cluster_count_z = 1;
    packet.cluster_size_x = 2;
    packet.cluster_size_y = packet.cluster_size_z = 1;
    packet.group_segment_size = 64 * 1024;
    packet.kernel_object = kernel;
    packet.kernarg_address = reinterpret_cast<void *>(0x2000);
    packet.completion_signal.handle = 0x3000;
    queue.submit(packet);
    ASSERT_TRUE(f.engine->step());
    EXPECT_EQ(observed->cancellations, 1u);
    ASSERT_EQ(detectors.size(), 1u);
    EXPECT_TRUE(detectors.front().expired());
    // Retrying cleanup of the already-rolled-back workgroup cannot notify twice.
    for (uint32_t repeat = 0; repeat < 2; ++repeat) {
      for (uint32_t cu = 0; cu < 2; ++cu) {
        f.cu(cu)->abort_workgroup(1, 0);
      }
    }
    EXPECT_EQ(observed->cancellations, 1u);
    for (uint32_t step = 0; step < 1000 && f.engine->step(); ++step) {
    }
    EXPECT_EQ(invalidations, 1u);
    EXPECT_EQ(observed->launches, 3u);
    EXPECT_EQ(observed->cancellations, 1u);
    EXPECT_EQ(observed->halts, 2u);
    EXPECT_EQ(observed->completed_workgroups, 2u);
    EXPECT_EQ(observed->completed_dispatches, 1u);
    ASSERT_EQ(detectors.size(), 3u);
    for (const auto &detector : detectors)
      EXPECT_TRUE(detector.expired());
    EXPECT_EQ(completion_signal_value(f.mem(), 0x3000), 0);
    EXPECT_FALSE(f.cp()->queue_faulted_for_test(1, process_id));
    EXPECT_TRUE(f.cu(0)->is_idle());
    EXPECT_TRUE(f.cu(1)->is_idle());
    EXPECT_TRUE(f.cp()->cluster_lds_targets(1, 0, 3).empty());
  }
}

TEST(ClusterDispatchTest, RetriedSetupKeepsTheShaderEngineRotation) {
  using namespace rocjitsu::amdhsa;
  class EngineRecorder final : public ExecutionPlugin {
  public:
    explicit EngineRecorder(std::function<void()> before_second_dispatch)
        : ExecutionPlugin("record_shader_engines"),
          before_second_dispatch_(std::move(before_second_dispatch)) {}

    void onAmdgpuDispatchExecutionBegin(uint32_t) override {
      if (++dispatch_begins == 2) {
        before_second_dispatch_();
      }
    }
    void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wf) override {
      shader_engines.push_back(wf.shader_engine_id());
    }

    uint32_t dispatch_begins = 0;
    std::vector<uint32_t> shader_engines;

  private:
    std::function<void()> before_second_dispatch_;
  };

  // The second dispatch loses its address-space snapshot before its kernarg
  // preload, so its first setup attempt on shader engine 1 fails and is
  // retried. The retry must still go to engine 1, the next engine in turn.
  for (bool clustered : {false, true}) {
    SCOPED_TRACE(testing::Message() << "clustered=" << clustered);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 2, 10, 64, 128, 256, 2));
    constexpr uint32_t process_id = 77;
    auto physical = std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*f.mem());
    auto address_space = f.soc_ptr->gpu_vm().register_translated(
        process_id, std::make_shared<amdgpu::IdentityAddressSpaceTranslator>(), physical);
    ASSERT_TRUE(address_space);
    auto recorder = std::make_unique<EngineRecorder>(
        [&] { ASSERT_TRUE(f.soc_ptr->gpu_vm().invalidate(address_space)); });
    auto *recorded = recorder.get();
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    ASSERT_TRUE(group->add(std::move(recorder)));
    f.soc_ptr->set_plugin_group(group);

    const uint32_t end = 0xBFB00000u; // CDNA5 s_endpgm.
    const uint64_t kernel = f.write_kernel(0x1000, &end, sizeof(end), 128, 256, 1);
    uint16_t preload = 0;
    RJ_AMDHSA_BITS_SET(preload, KERNARG_PRELOAD_SPEC_LENGTH, 1);
    f.mem()->load_image(reinterpret_cast<const uint8_t *>(&preload), sizeof(preload),
                        kernel + offsetof(kernel_descriptor_t, kernarg_preload));
    f.mem()->write32(0x2000, 0x12345678u);
    test::AqlQueue queue(
        f.mem(), f.cp(), test::AqlQueue::DEFAULT_RING_ADDR, test::AqlQueue::DEFAULT_RING_SIZE,
        test::AqlQueue::DEFAULT_READ_PTR_ADDR, test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
        test::AqlQueue::DEFAULT_DOORBELL_ADDR, false, 1, address_space, process_id);

    for (const uint64_t signal : {uint64_t{0x3000}, uint64_t{0x3100}}) {
      init_completion_signal(f.mem(), signal);
      if (clustered) {
        amdgpu::AmdExtKernelDispatchPacket packet{};
        packet.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
        packet.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
        packet.setup = 1;
        packet.workgroup_size_x = 32;
        packet.workgroup_size_y = packet.workgroup_size_z = 1;
        packet.cluster_count_x = packet.cluster_count_y = packet.cluster_count_z = 1;
        packet.cluster_size_x = 2;
        packet.cluster_size_y = packet.cluster_size_z = 1;
        packet.kernel_object = kernel;
        packet.kernarg_address = reinterpret_cast<void *>(0x2000);
        packet.completion_signal.handle = signal;
        queue.submit(packet);
      } else {
        auto packet = make_dispatch_packet(kernel, signal, 32, 32);
        packet.kernarg_address = reinterpret_cast<void *>(0x2000);
        queue.submit(packet);
      }
      for (uint32_t step = 0;
           step < 1000 && completion_signal_value(f.mem(), signal) != 0 && f.engine->step();
           ++step) {
      }
      EXPECT_EQ(completion_signal_value(f.mem(), signal), 0);
    }

    EXPECT_FALSE(f.cp()->queue_faulted_for_test(1, process_id));
    EXPECT_GE(recorded->dispatch_begins, 2u);
    const std::vector<uint32_t> expected =
        clustered ? std::vector<uint32_t>{0, 0, 1, 1} : std::vector<uint32_t>{0, 1};
    EXPECT_EQ(recorded->shader_engines, expected);
  }
}

TEST(Pm4DispatchTest, CancellationFailsPendingSubmissionAndReleasesVmBinding) {
  KfdProcess process(7);
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna3"));
  amdgpu::LegacyGpuVmAdapter adapter(f.soc_ptr->gpu_vm(), f.mem());
  const auto address_space =
      adapter.register_address_space(7, {.page_table = &process.page_table_,
                                         .page_table_mutex = &process.page_table_mutex_,
                                         .page_table_generation = process.page_table_generation(),
                                         .request_mutex = process.page_table_request_mutex(),
                                         .mutation_epoch = process.page_table_mutation_epoch()});
  ASSERT_TRUE(address_space);
  amdgpu::ComputeQueueConfig queue;
  queue.address_space = address_space;
  queue.queue_id = 71;
  queue.process_id = 7;
  ASSERT_TRUE(f.cp()->register_drm_queue(std::move(queue)));
  EXPECT_FALSE(adapter.unregister_address_space(address_space));
  amdgpu::Pm4Submission submission;
  submission.ready = [](util::DiagnosticEmitter) -> util::FailureOr<bool> { return false; };
  uint32_t callbacks = 0;
  submission.complete = [&](bool success) {
    EXPECT_FALSE(success);
    ++callbacks;
  };
  ASSERT_TRUE(f.cp()->submit_pm4(71, 7, std::move(submission)));
  f.cp()->unregister_drm_queues(7);
  EXPECT_EQ(callbacks, 1u);
  EXPECT_TRUE(adapter.unregister_address_space(address_space));
  EXPECT_FALSE(f.cp()->has_registered_queues());
}

TEST(Pm4DispatchTest, ExactQueueRetirementPreservesOtherQueuesAndReleasesBindings) {
  KfdProcess process(7);
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna3"));
  amdgpu::LegacyGpuVmAdapter adapter(f.soc_ptr->gpu_vm(), f.mem());
  const auto address_space =
      adapter.register_address_space(7, {.page_table = &process.page_table_,
                                         .page_table_mutex = &process.page_table_mutex_,
                                         .page_table_generation = process.page_table_generation(),
                                         .request_mutex = process.page_table_request_mutex(),
                                         .mutation_epoch = process.page_table_mutation_epoch()});
  ASSERT_TRUE(address_space);
  std::array<uint32_t, 2> callbacks{};
  for (uint32_t i = 0; i < 2; ++i) {
    amdgpu::ComputeQueueConfig queue;
    queue.address_space = address_space;
    queue.queue_id = 71 + i;
    queue.process_id = 7;
    ASSERT_TRUE(f.cp()->register_drm_queue(std::move(queue)));
    amdgpu::Pm4Submission submission;
    submission.ready = [](util::DiagnosticEmitter) -> util::FailureOr<bool> { return false; };
    submission.complete = [&, i](bool success) {
      EXPECT_FALSE(success);
      ++callbacks[i];
    };
    ASSERT_TRUE(f.cp()->submit_pm4(71 + i, 7, std::move(submission)));
  }
  f.cp()->unregister_drm_queue(71, 8); // Wrong process cannot retire this queue.
  EXPECT_EQ(callbacks, (std::array<uint32_t, 2>{0, 0}));
  f.cp()->unregister_drm_queue(71, 7);
  EXPECT_EQ(callbacks, (std::array<uint32_t, 2>{1, 0}));
  EXPECT_TRUE(f.cp()->has_registered_queues());
  EXPECT_FALSE(adapter.unregister_address_space(address_space));
  f.cp()->unregister_drm_queue(71, 7);
  EXPECT_EQ(callbacks[0], 1u);
  f.cp()->unregister_drm_queue(72, 7);
  EXPECT_EQ(callbacks, (std::array<uint32_t, 2>{1, 1}));
  EXPECT_FALSE(f.cp()->has_registered_queues());
  EXPECT_TRUE(adapter.unregister_address_space(address_space));
}

TEST(Pm4DispatchTest, Gfx1030Rsrc2EnablesMemoryViolationsAtLaunch) {
  constexpr uint64_t shader = 0x8000, ib = 0x4000, output = 0x6000;
  constexpr uint64_t shared = 0x0001'0000'0000'0000;
  const uint32_t code[] = {
      0xb904f801,                           // s_getreg_b32 s4, HW_REG_MODE
      0x7e0002ff, output,       0x7e020280, // v[0:1] = output
      0x7e040204, 0xdc718000,   0x007d0200, // v2 = s4; global_store_dword v[0:1],v2,off glc
      0xbbfd0000,                           // s_waitcnt_vscnt null,0
      0x7e0002ff, 4096,         0x7e0202ff, shared >> 32, // outside the workgroup LDS allocation
      0xdc300000, 0x037d0000,                             // flat_load_dword v3,v[0:1]
      0xb905f803, SOPP_S_ENDPGM};                         // s5 = TRAPSTS; s_endpgm
  for (uint32_t width : {32u, 64u}) {
    for (bool enabled : {false, true}) {
      SCOPED_TRACE(::testing::Message() << width << " enabled=" << enabled);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize("rdna2", 1, 1, 64, 128, 64));
      f.cu()->set_apertures(shared, shared + 0xffff, 0, 0);
      auto *halts = f.capture_halts();
      amdgpu::ComputeQueueConfig queue;
      queue.queue_id = 71;
      ASSERT_TRUE(f.cp()->register_drm_queue(std::move(queue)));
      f.mem()->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), shader);
      f.mem()->write32(output, 0xdeadbeef);
      std::vector<uint32_t> words;
      const auto packet = [&](amdgpu::Pm4Opcode op, std::initializer_list<uint32_t> data) {
        words.push_back(0xc0000000 | ((data.size() - 1) << 16) | (uint32_t(op) << 8));
        words.insert(words.end(), data.begin(), data.end());
      };
      packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 1, 1, 1});
      packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmLo, uint32_t(shader >> 8), 0});
      // RSRC1 sets FP32 round mode=1. RSRC2 allocates one LDS unit and selects EXCP_EN_MSB[1].
      packet(amdgpu::Pm4Opcode::SetShReg,
             {amdgpu::kPm4ComputePgmRsrc1, 1u << 12, (1u << 15) | (uint32_t(enabled) << 14)});
      packet(amdgpu::Pm4Opcode::DispatchDirect, {1, 1, 1, width == 32 ? 0x8001u : 1u});
      f.mem()->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, ib);
      std::vector<bool> completions;
      amdgpu::Pm4Submission submission;
      submission.buffers.push_back({ib, uint32_t(words.size())});
      submission.complete = [&](bool success) { completions.push_back(success); };
      ASSERT_TRUE(f.cp()->submit_pm4(71, 0, std::move(submission)));
      f.engine->run();
      EXPECT_EQ(f.mem()->read32(output), 1u | (uint32_t(enabled) << 20));
      EXPECT_EQ(completions, std::vector<bool>{!enabled});
      EXPECT_EQ(f.cp()->queue_faulted_for_test(71, 0), enabled);
      if (enabled) {
        EXPECT_TRUE(halts->snapshots().empty());
      } else {
        ASSERT_EQ(halts->snapshots().size(), 1u);
        EXPECT_EQ(halts->snapshots()[0].wf_size, width);
        EXPECT_EQ(halts->snapshots()[0].sgpr(5), kGfx10TrapstsDpRate | 1u << 8);
      }
    }
  }
}

TEST(Pm4DispatchTest, ScratchExhaustionFailsQueueWithoutCompletionOrSuccessorEffects) {
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("rdna3", 1, 4));
  amdgpu::ComputeQueueConfig queue;
  queue.queue_id = 71;
  ASSERT_TRUE(fixture.cp()->register_drm_queue(std::move(queue)));
  auto plugin = std::make_unique<ScratchLeaseRace>([&] {
    return amdgpu::CommandProcessorPlacementTestAccess::pending_pm4_scratch(*fixture.cp());
  });
  ScratchLeaseRace *observed = plugin.get();
  auto plugins = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(plugins->add(std::move(plugin)));
  fixture.soc_ptr->set_plugin_group(plugins);
  constexpr uint64_t kCode = 0x8000;
  constexpr uint64_t kIb = 0x4000;
  constexpr uint64_t kOutput = 0x7000;
  fixture.mem()->write32(kCode, 0xbfb00000); // RDNA3 s_endpgm.
  std::vector<uint32_t> words;
  const auto packet = [&](amdgpu::Pm4Opcode opcode, std::initializer_list<uint32_t> payload) {
    words.push_back(0xc0000000 | ((payload.size() - 1) << 16) | (uint32_t(opcode) << 8));
    words.insert(words.end(), payload.begin(), payload.end());
  };
  packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 32, 1, 1});
  packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmLo, uint32_t(kCode >> 8), 0});
  packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmRsrc2, 1});
  packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeScratchLo, 0x100, 0});
  packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeTmpringSize, 1u | (1u << 12)});
  packet(amdgpu::Pm4Opcode::DispatchDirect, {1, 1, 1, 0x8001});
  packet(amdgpu::Pm4Opcode::WriteData, {5u << 8, uint32_t(kOutput), 0, 0x12345678});
  for (uint32_t index = 0; index < words.size(); ++index) {
    fixture.mem()->write32(kIb + index * 4, words[index]);
  }
  uint32_t completions = 0;
  amdgpu::Pm4Submission submission;
  submission.buffers.push_back({kIb, uint32_t(words.size())});
  submission.complete = [&](bool success) {
    EXPECT_FALSE(success);
    ++completions;
  };
  ASSERT_TRUE(fixture.cp()->submit_pm4(71, 0, std::move(submission)));
  fixture.engine->run();
  ASSERT_NE(observed->lease, nullptr);
  EXPECT_EQ(completions, 1u);
  EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(71, 0));
  EXPECT_EQ(fixture.mem()->read32(kOutput), 0u);
  EXPECT_EQ(observed->waves, 0u);
  EXPECT_EQ(observed->halts, 0u);
  EXPECT_TRUE(fixture.cu()->is_idle());
  observed->lease.reset();
  ASSERT_TRUE(observed->pool->available(1));
  util::FailureOr<std::shared_ptr<uint32_t>> reused = observed->pool->acquire();
  EXPECT_TRUE(reused.succeeded());
}

TEST(Pm4DispatchTest, OverlappingScratchQueuesSerializeAndPreserveContents) {
  class ScratchProbe final : public ExecutionPlugin {
  public:
    explicit ScratchProbe(std::span<uint8_t> bytes)
        : ExecutionPlugin("scratch_probe"), bytes_(bytes) {}
    void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wf) override {
      std::lock_guard lock(mutex_);
      ++active;
      max_active = std::max(max_active, active);
      const uint32_t value = wf.queue_id();
      EXPECT_EQ(wf.scratch_base() & 255, 0u);
      std::memcpy(bytes_.data() + wf.scratch_base() - 0x10000, &value, sizeof(value));
    }
    void onAmdgpuWavefrontHalted(amdgpu::Wavefront &wf) override {
      std::lock_guard lock(mutex_);
      uint32_t value = 0;
      std::memcpy(&value, bytes_.data() + wf.scratch_base() - 0x10000, sizeof(value));
      EXPECT_EQ(value, wf.queue_id());
      --active;
      ++halted;
    }
    uint32_t active = 0, max_active = 0, halted = 0;

  private:
    std::span<uint8_t> bytes_;
    std::mutex mutex_;
  };
  for (bool overlap : {true, false}) {
    SCOPED_TRACE(overlap);
    constexpr uint32_t pid = 7;
    constexpr uint64_t code = 0x8000, ib = 0x4000, scratch = 0x10000;
    KfdProcess process(pid);
    std::array<uint8_t, 4096> code_backing{}, ib_backing{}, scratch_backing{};
    process.map_pages(code, code_backing.data(), code_backing.size());
    process.map_pages(ib, ib_backing.data(), ib_backing.size());
    process.map_pages(scratch, scratch_backing.data(), scratch_backing.size());
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(
        f.initialize("rdna3", 1, 8, 64, 106, 256, /*num_shader_engines=*/1, /*max_ticks=*/0));
    amdgpu::LegacyGpuVmAdapter adapter(f.soc_ptr->gpu_vm(), f.mem());
    const auto address_space = adapter.register_address_space(
        pid, {.page_table = &process.page_table_,
              .page_table_mutex = &process.page_table_mutex_,
              .page_table_generation = process.page_table_generation(),
              .request_mutex = process.page_table_request_mutex(),
              .mutation_epoch = process.page_table_mutation_epoch()});
    ASSERT_TRUE(address_space);
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto probe = std::make_unique<ScratchProbe>(scratch_backing);
    auto *observed = probe.get();
    group->add(std::move(probe));
    f.soc_ptr->set_plugin_group(group);
    const uint32_t end_program = 0xbfb00000;
    std::memcpy(code_backing.data(), &end_program, sizeof(end_program));
    uint32_t completed = 0;
    for (uint32_t index = 0; index < 2; ++index) {
      amdgpu::ComputeQueueConfig queue;
      queue.address_space = address_space;
      queue.queue_id = 71 + index;
      queue.process_id = pid;
      ASSERT_TRUE(f.cp()->register_drm_queue(std::move(queue)));
      std::vector<uint32_t> words;
      auto packet = [&](amdgpu::Pm4Opcode op, std::initializer_list<uint32_t> payload) {
        words.push_back(0xc0000000 | ((payload.size() - 1) << 16) | (uint32_t(op) << 8));
        words.insert(words.end(), payload.begin(), payload.end());
      };
      packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 32, 1, 1});
      packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmLo, uint32_t(code >> 8), 0});
      packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmRsrc2, 1});
      packet(amdgpu::Pm4Opcode::SetShReg,
             {amdgpu::kPm4ComputeScratchLo, uint32_t((scratch + (overlap ? 0 : index * 256)) >> 8),
              0});
      packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeTmpringSize, 1u | (1u << 12)});
      packet(amdgpu::Pm4Opcode::DispatchDirect, {1, 1, 1, 0x8001});
      std::memcpy(ib_backing.data() + index * 256, words.data(), words.size() * 4);
      amdgpu::Pm4Submission submission;
      submission.buffers.push_back({ib + index * 256, uint32_t(words.size())});
      f.engine->register_as_primary();
      submission.complete = [&](bool success) {
        EXPECT_TRUE(success);
        ++completed;
        f.engine->primary_release();
      };
      ASSERT_TRUE(f.cp()->submit_pm4(71 + index, pid, std::move(submission)));
    }
    f.engine->run();
    EXPECT_EQ(completed, 2u);
    EXPECT_EQ(observed->halted, 2u);
    EXPECT_EQ(observed->max_active, overlap ? 1u : 2u);
    f.cp()->unregister_drm_queues(pid);
    EXPECT_TRUE(adapter.unregister_address_space(address_space));
  }
}

TEST(Pm4DispatchTest, ScratchUsesTargetRegisterLayout) {
  for (const auto *arch : {"rdna1", "rdna2", "rdna3", "rdna3_5", "rdna4"}) {
    SCOPED_TRACE(arch);
    const bool legacy = std::string_view(arch) == "rdna1" || std::string_view(arch) == "rdna2";
    for (uint32_t wave_size : {32u, 64u}) {
      for (uint32_t units : {1u, 0x8001u}) {
        if (units > 1 && std::string_view(arch) != "rdna4") {
          continue;
        }
        SCOPED_TRACE(wave_size);
        SCOPED_TRACE(units);
        constexpr uint64_t code = 0x8000, ib = 0x4000, scratch = 0x10000;
        constexpr uint32_t pid = 7;
        const uint32_t wave_bytes = units * (legacy ? 1024 : 256);
        KfdProcess process(pid);
        std::array<uint8_t, 4096> code_backing{}, ib_backing{};
        std::vector<uint8_t> scratch_backing(3 * wave_bytes);
        process.map_pages(code, code_backing.data(), code_backing.size());
        process.map_pages(ib, ib_backing.data(), ib_backing.size());
        process.map_pages(scratch, scratch_backing.data(), scratch_backing.size());
        VmFixture f;
        ASSERT_NO_FATAL_FAILURE(
            f.initialize(arch, 1, 8, 64, 106, 256, /*num_shader_engines=*/1, /*max_ticks=*/0));
        amdgpu::LegacyGpuVmAdapter adapter(f.soc_ptr->gpu_vm(), f.mem());
        const auto address_space = adapter.register_address_space(
            pid, {.page_table = &process.page_table_,
                  .page_table_mutex = &process.page_table_mutex_,
                  .page_table_generation = process.page_table_generation(),
                  .request_mutex = process.page_table_request_mutex(),
                  .mutation_epoch = process.page_table_mutation_epoch()});
        ASSERT_TRUE(address_space);
        auto *snapshots = f.capture_halts();
        amdgpu::ComputeQueueConfig queue;
        queue.address_space = address_space;
        queue.queue_id = 71;
        queue.process_id = pid;
        ASSERT_TRUE(f.cp()->register_drm_queue(std::move(queue)));
        const bool gfx11 = std::string_view(arch) == "rdna3" || std::string_view(arch) == "rdna3_5";
        const uint32_t end_program = legacy ? 0xbf810000 : 0xbfb00000;
        if (legacy) {
          // s_add_u32 s4, s0, s2; s_addc_u32 s5, s1, 0
          // s_setreg_b32 hwreg(HW_REG_FLAT_SCR_LO/HI), s4/s5
          const uint32_t prologue[] = {0x80040200, 0x82058001, 0xb984f814, 0xb985f815, end_program};
          std::memcpy(code_backing.data(), prologue, sizeof(prologue));
        } else if (gfx11) {
          // s_getreg_b32 s4, hwreg(HW_REG_STATUS, 29, 1)
          const uint32_t code_words[] = {0xb8840742, end_program};
          std::memcpy(code_backing.data(), code_words, sizeof(code_words));
        } else {
          std::memcpy(code_backing.data(), &end_program, sizeof(end_program));
        }
        std::vector<uint32_t> words;
        auto packet = [&](amdgpu::Pm4Opcode op, std::initializer_list<uint32_t> payload) {
          words.push_back(0xc0000000 | ((payload.size() - 1) << 16) | (uint32_t(op) << 8));
          words.insert(words.end(), payload.begin(), payload.end());
        };
        packet(amdgpu::Pm4Opcode::SetShReg,
               {amdgpu::kPm4ComputeNumThreadX, wave_size * 2 + 2, 1, 1});
        packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmLo, uint32_t(code >> 8), 0});
        if (legacy) {
          packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmRsrc2, 1u | (2u << 1)});
          packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeUserData0, uint32_t(scratch), 0});
        } else {
          packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmRsrc2, 1});
          packet(amdgpu::Pm4Opcode::SetShReg,
                 {amdgpu::kPm4ComputeScratchLo, uint32_t(scratch >> 8), 0});
        }
        packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeTmpringSize, 3u | (units << 12)});
        packet(amdgpu::Pm4Opcode::DispatchDirect, {1, 1, 1, 1u | (wave_size == 32 ? 1u << 15 : 0)});
        std::memcpy(ib_backing.data(), words.data(), words.size() * 4);
        bool completed = false, succeeded = false;
        amdgpu::Pm4Submission submission;
        submission.buffers.push_back({ib, uint32_t(words.size())});
        f.engine->register_as_primary();
        submission.complete = [&](bool success) {
          completed = true;
          succeeded = success;
          f.engine->primary_release();
        };
        ASSERT_TRUE(f.cp()->submit_pm4(71, pid, std::move(submission)));
        f.engine->run();
        ASSERT_TRUE(completed);
        ASSERT_TRUE(succeeded);
        ASSERT_EQ(snapshots->snapshots().size(), 3u);
        std::vector<uint64_t> bases;
        for (const auto &wave : snapshots->snapshots()) {
          EXPECT_EQ(wave.scratch_lane_size, wave_bytes / wave_size);
          if (gfx11) {
            EXPECT_EQ(wave.sgpr(4), 1u); // STATUS.SCRATCH_EN
          }
          bases.push_back(wave.scratch_base);
        }
        std::ranges::sort(bases);
        EXPECT_EQ(bases,
                  (std::vector<uint64_t>{scratch, scratch + wave_bytes, scratch + 2 * wave_bytes}));
        f.cp()->unregister_drm_queues(pid);
        EXPECT_TRUE(adapter.unregister_address_space(address_space));
      }
    }
  }
}

} // namespace
