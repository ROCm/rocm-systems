// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file device_cache_maintenance.h
/// @brief Private group operations shared by the coordinator and its admission tests.

#pragma once

#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"

#include <chrono>
#include <span>

namespace rocjitsu::amdgpu {

class DeviceCacheCoherence::Maintenance {
public:
  static constexpr std::chrono::milliseconds kScopedAdmissionRetryBudget{100};
  [[nodiscard]] static util::FailureOr<CacheMaintenanceGroupResult> acquire_scoped_alias_group(
      std::span<const DeviceCacheDomain> domains, std::span<const DeviceCacheAliasScope> aliases,
      const PreparedWritebackResolver &resolve_writeback,
      const CanonicalLineWitnessResolver &resolve_witness,
      std::chrono::milliseconds admission_retry_budget, util::DiagnosticEmitter emit_error = {});

  [[nodiscard]] static util::FailureOr<CacheMaintenanceGroupResult> acquire_prepared_group(
      std::span<const DeviceCacheDomain> domains, DeviceCacheOperation operation,
      const PreparedWritebackResolver &resolve_writeback, util::DiagnosticEmitter emit_error,
      std::span<const DeviceCacheAliasScope> aliases, bool scoped,
      const CanonicalLineWitnessResolver &resolve_witness = {},
      std::chrono::milliseconds admission_retry_budget = kScopedAdmissionRetryBudget);
};

} // namespace rocjitsu::amdgpu
