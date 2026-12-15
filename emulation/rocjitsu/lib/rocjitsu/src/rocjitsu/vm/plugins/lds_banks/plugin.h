// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file plugin.h
/// @brief Reports the LDS bank-conflict cycles of each DS instruction, by kernel and PC.
///
/// @details Costs come from bank_model.h for dispatches of gfx950 and gfx1250
/// code objects; other dispatches are not observed. Global and buffer loads to
/// LDS and stores from LDS have no bank model: the plugin counts them per PC as
/// unmodelled. It observes neither FLAT accesses to LDS nor tensor DMA.

#pragma once

#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/kernel_dispatch_info.h"
#include "rocjitsu/vm/plugins/lds_banks/bank_model.h"

#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace rocjitsu::plugins::lds_banks {

class PcStats {
public:
  void merge(const PcStats &other);

  std::string mnemonic;
  uint64_t issues = 0;
  uint64_t cycles = 0;
  uint64_t ideal_cycles = 0;
  uint64_t conflicted_issues = 0;
  /// The instruction is a DS instruction; its issues count in the dispatch totals.
  bool ds = false;
  bool inferred = false;
  bool misaligned = false;
  /// Some issue has no cost or an incomplete one: a load from global memory
  /// to LDS, ds_append, ds_consume, or an atomic with lanes on one dword.
  bool unmodelled = false;
  ConflictExample worst;
  /// LDS allocation base of the wave that produced @ref worst.
  uint64_t worst_lds_base = 0;
};

using PcMap = std::unordered_map<uint64_t, PcStats>;

struct LdsBanksWavefrontState final : WavefrontState {
  explicit LdsBanksWavefrontState(Target target) : target(target) {}

  Target target;
  PcMap pcs;
};

class LdsBanksPlugin final : public ExecutionPlugin {
public:
  explicit LdsBanksPlugin(const char *config_json = nullptr);
  ~LdsBanksPlugin() override;

  bool observes_sgpr_reads() const override { return false; }
  bool observes_memory_routing() const override { return true; }
  bool observes_before_execute_instruction() const override { return false; }
  bool observes_after_execute_instruction() const override { return false; }
  bool observes_async_instruction_issued() const override { return false; }
  bool observes_memory_instruction_routing() const override { return false; }
  bool observes_vgpr_reads() const override { return false; }
  bool observes_vgpr_writes() const override { return false; }
  bool observes_scalar_register_writes() const override { return false; }
  bool supports_async_instructions() const override { return true; }

  void onShutdown() override;
  void onAmdgpuDispatchPacketProcessed(const KernelDispatchInfo &info) override;
  void onAmdgpuDispatchExecutionEnd(uint32_t dispatch_id) override;
  void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wf) override;
  void onAmdgpuWavefrontHalted(amdgpu::Wavefront &wf) override;
  void onAmdgpuWavefrontCancelled(amdgpu::Wavefront &wf) override;
  void onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation &access,
                                  const Instruction &inst, amdgpu::Wavefront &wf) override;

private:
  struct DispatchState {
    KernelDispatchInfo info;
    /// Empty until the dispatch's first wave resolves an invalid code_target;
    /// a dispatch whose target stays empty is not reported.
    std::optional<Target> target;
    PcMap pcs;
  };

  /// @brief complete is false for a dispatch still running at shutdown; its
  ///        totals omit the waves still running.
  void emit(const DispatchState &state, bool complete);

  std::mutex mutex_;
  std::map<uint32_t, DispatchState> dispatches_;
};

} // namespace rocjitsu::plugins::lds_banks
