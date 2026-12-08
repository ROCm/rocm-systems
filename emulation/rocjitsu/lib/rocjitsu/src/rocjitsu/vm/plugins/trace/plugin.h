// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/workgroup_trace.h"

namespace rocjitsu::plugins {

class TracePlugin final : public ExecutionPlugin {
public:
  TracePlugin();
  util::Result initialize(const char *config_json, util::DiagnosticEmitter diagnostic = {});

  bool observes_sgpr_reads() const override { return false; }
  bool observes_vgpr_reads() const override { return false; }
  bool observes_vgpr_writes() const override { return false; }
  bool observes_scalar_register_writes() const override { return false; }
  bool observes_after_execute_instruction() const override { return false; }
  bool observes_before_execute_instruction() const override {
    return enabled(InstructionEvent | Wait | Barrier | Lds);
  }
  bool observes_memory_routing() const override { return enabled(Memory | Lds); }
  bool observes_tensor_dma_issue() const override { return enabled(Lds); }
  bool observes_lds_direct_reads() const override { return enabled(Lds); }
  bool observes_hot_hooks_for_wavefront(const amdgpu::Wavefront *wave) const override;

  void onAmdgpuDispatchPacketProcessed(const KernelDispatchInfo &info) override;
  void onAmdgpuWorkgroupDispatched(uint32_t dispatch, uint32_t workgroup, uint32_t, uint32_t,
                                   std::span<amdgpu::Wavefront *> waves) override;
  void onAmdgpuWavefrontHalted(amdgpu::Wavefront &wave) override;
  void onAmdgpuWavefrontCancelled(amdgpu::Wavefront &wave) override;
  void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &inst,
                                        amdgpu::Wavefront &wave) override;
  void onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation &access,
                                  const Instruction &inst, amdgpu::Wavefront &wave) override;
  void onAmdgpuTensorDmaIssued(const amdgpu::TensorDmaIssueObservation &issue,
                               const amdgpu::Wavefront &wave) override;
  void onAmdgpuLdsDirectRead(const amdgpu::Wavefront &wave, uint32_t address, uint32_t bytes,
                             uint32_t lane) override;
  void onAmdgpuBarrierSignaled(const amdgpu::Wavefront &wave, const BarrierRound &round) override;
  void onAmdgpuBarrierWaitPassed(const amdgpu::Wavefront &wave, const BarrierRound &round) override;

private:
  enum Event : unsigned {
    InstructionEvent = 1 << 0,
    Memory = 1 << 1,
    Lds = 1 << 2,
    Wait = 1 << 3,
    Barrier = 1 << 4,
  };
  struct TraceWave : WavefrontState {
    explicit TraceWave(uint32_t wave_index) : index(wave_index) {}
    uint32_t index;
  };

  bool enabled(unsigned events) const { return events_ & events; }
  const TraceWave *state(const amdgpu::Wavefront &wave) const;
  void writeBarrier(const amdgpu::Wavefront &wave, const BarrierRound &round,
                    std::string_view event);

  TraceWorkgroup selection_{};
  unsigned events_ = Lds | Wait | Barrier;
};

} // namespace rocjitsu::plugins
