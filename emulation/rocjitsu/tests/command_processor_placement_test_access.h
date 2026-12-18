// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file command_processor_placement_test_access.h
/// @brief Test-only access to CommandProcessor workgroup placement.

#pragma once

#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/spi.h"
#include "rocjitsu/vm/amdgpu/dispatch_entry.h"
#include "rocjitsu/vm/amdgpu/pm4/pm4.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

namespace rocjitsu::amdgpu {

/// Places and retires workgroups below the queue packet path. Must live in
/// namespace rocjitsu::amdgpu so it names the same type as the friend
/// declaration in CommandProcessor, and in this one header so every test
/// translation unit sees the same definition.
class CommandProcessorPlacementTestAccess {
public:
  static const auto &spis(const CommandProcessor &cp) { return cp.spis_; }

  static std::pair<uint32_t, VmAccessOutcome> place(CommandProcessor &cp, DispatchEntry &entry) {
    std::lock_guard lock(cp.hw_queue_mutex_);
    const auto result = cp.dispatch_workgroups(entry);
    return {result.dispatched, result.outcome};
  }

  static bool fits_when_idle(const CommandProcessor &cp, const DispatchEntry &entry) {
    return cp.fits_when_idle(entry);
  }

  /// Splits @p entry across @p cp's XCD peers, leaving @p entry with @p cp's share.
  static void fan_out(CommandProcessor &cp, DispatchEntry &entry) {
    cp.fan_out_dispatch(entry, {});
  }

  static std::shared_ptr<Pm4ScratchPool> pending_pm4_scratch(CommandProcessor &cp) {
    std::lock_guard lock(cp.hw_queue_mutex_);
    for (auto &queue : cp.compute_queues_) {
      for (auto &entry : queue.dispatches.entries) {
        if (entry.pm4_scratch_pool) {
          return entry.pm4_scratch_pool;
        }
      }
    }
    return {};
  }

  static void retire(CommandProcessor &cp, const DispatchEntry &entry, uint32_t workgroup) {
    for (auto *cu : cp.cus_) {
      cu->abort_workgroup(entry.dispatch_id, workgroup);
    }
    for (auto *spi : cp.spis_) {
      spi->release_wgp_workgroup(entry.dispatch_id, workgroup);
    }
  }
};

} // namespace rocjitsu::amdgpu
