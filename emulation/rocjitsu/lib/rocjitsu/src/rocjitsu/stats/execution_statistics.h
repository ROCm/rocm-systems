// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/stats/statistics.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/instruction_family.h"

#include <array>
#include <chrono>
#include <unordered_map>

namespace rocjitsu {

/// @brief Execution observation adapter sharing the VM's statistics session.
class ExecutionStatistics final : public ExecutionPlugin {
public:
  ExecutionStatistics(StatisticsSessionHandle session, uint32_t gpu);
  static bool requested(const StatisticsSession &session);
  bool observes_before_execute_instruction() const override { return count_instructions_; }
  bool observes_async_instruction_issued() const override { return count_instructions_; }
  bool observes_after_execute_instruction() const override { return false; }
  bool observes_memory_instruction_routing() const override { return false; }
  bool observes_vgpr_reads() const override { return false; }
  bool observes_vgpr_writes() const override { return false; }
  bool observes_sgpr_reads() const override { return false; }
  bool observes_scalar_register_writes() const override { return false; }
  bool supports_async_instructions() const override { return true; }

  void onAmdgpuDispatchPacketProcessed(const KernelDispatchInfo &info) override;
  void onAmdgpuDispatchExecutionBegin(uint32_t dispatch_id) override;
  void onAmdgpuDispatchExecutionEnd(uint32_t dispatch_id) override;
  void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wave) override;
  void onAmdgpuWavefrontHalted(amdgpu::Wavefront &wave) override;
  void onAmdgpuWavefrontCancelled(amdgpu::Wavefront &wave) override;
  void onAmdgpuBeforeExecuteInstruction(uint64_t, const Instruction &instruction,
                                        amdgpu::Wavefront &wave) override;
  void onAmdgpuAsyncInstructionIssued(uint64_t, const Instruction &instruction,
                                      amdgpu::Wavefront &wave) override;
  void onShutdown() override;

private:
  using Counts = std::array<stats::CounterHandle, plugins::kInstructionFamilyCount>;
  using Clock = std::chrono::steady_clock;
  class WaveState final : public WavefrontState {
  public:
    const ExecutionStatistics *owner = nullptr;
    Counts counts;
  };
  class DispatchState {
  public:
    Clock::time_point begin;
    bool begun = false;
    Counts counts;
    stats::ScopeHandle scope;
    stats::HistogramHandle duration;
    stats::CounterHandle started;
    stats::CounterHandle ended;
    stats::CounterHandle incomplete;
  };

  static Counts bind_counts(const stats::ScopeHandle &scope);
  static stats::HistogramHandle bind_duration(const stats::ScopeHandle &scope);
  void count(const Instruction &instruction, amdgpu::Wavefront &wave);

  StatisticsSessionHandle session_;
  uint32_t gpu_;
  bool count_instructions_ = false;
  bool shutdown_ = false;
  Counts counts_;
  stats::CounterHandle started_;
  stats::CounterHandle ended_;
  stats::CounterHandle incomplete_;
  stats::CounterHandle cancelled_waves_;
  stats::CounterHandle halted_waves_;
  stats::HistogramHandle duration_;
  std::unordered_map<uint32_t, DispatchState> dispatches_;
};

} // namespace rocjitsu
