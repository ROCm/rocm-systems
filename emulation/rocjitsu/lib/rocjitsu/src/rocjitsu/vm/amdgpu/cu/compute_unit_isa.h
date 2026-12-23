// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file compute_unit_isa.h
/// @brief Selecting a compute unit's ISA from its configured architecture.
/// @details Includes every ISA, and each create_compute_unit() instantiation
/// builds a compute unit class per ISA, so include it only where a model's
/// compute units are created.

#pragma once

#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "util/result.h"

#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#include "rocjitsu/cu_providers.inc"

namespace rocjitsu::amdgpu {

/// @brief Call `fn.template operator()<Isa>()` with the ISA of architecture @p arch.
/// @param fn Returns util::Result.
/// @returns @p fn's result, or a diagnosed failure for an architecture with no compute unit.
template <typename F>
util::Result with_compute_unit_isa(rocjitsu::IsaFamily arch, F &&fn,
                                   util::DiagnosticEmitter emit_error) {
  switch (arch) {
#define ROCJITSU_GET_ISA_TARGET_DESCRIPTOR(descriptor)                                             \
  case descriptor.family:                                                                          \
    return fn.template operator()<typename IsaTrait<descriptor.family>::type>();
#include "rocjitsu/cu_providers.inc"
#undef ROCJITSU_GET_ISA_TARGET_DESCRIPTOR
  default:
    return emit_error.emit() << "Unsupported architecture for ComputeUnit";
  }
}

/// @brief Create a compute unit whose execution shell is @p BaseComputeUnit.
/// @details Applies ComputeUnitCore::validate(), then completes @p BaseComputeUnit
/// with the ISA of @p config's architecture, as
/// IsaExecComputeUnit<BaseComputeUnit::kExecMode, Isa, BaseComputeUnit>, so a
/// model's CU class is a compute unit of any architecture rather than a wrapper
/// around one.
/// A functional @p BaseComputeUnit steps synchronously: unlike create(), this does
/// not step asynchronous MMA work on the configuration's helper threads.
/// @tparam BaseComputeUnit ExecComputeUnit<Mode>, or a class derived from it
///                         whose constructor takes @p base_args before
///                         ExecComputeUnit's arguments.
/// @param name Human-readable name (e.g., "cu0").
/// @param config CU configuration parameters.
/// @param memory Shared GPU memory (not owned).
/// @param l2 Shared L2 cache (not owned).
/// @param emit_error Destination for failure diagnostics.
/// @param base_args Arguments for @p BaseComputeUnit's own state.
/// @returns The compute unit, or null after diagnosing an invalid configuration.
template <typename BaseComputeUnit, typename... BaseArgs>
std::unique_ptr<BaseComputeUnit>
create_compute_unit(std::string name, const ComputeUnitCore::Config &config, GpuMemory *memory,
                    L2Cache *l2, util::DiagnosticEmitter emit_error, BaseArgs &&...base_args) {
  static_assert(std::is_base_of_v<ExecComputeUnit<BaseComputeUnit::kExecMode>, BaseComputeUnit>,
                "a compute unit's shell derives from ExecComputeUnit");
  if (ComputeUnitCore::validate(config, emit_error).failed()) {
    return nullptr;
  }
  std::unique_ptr<BaseComputeUnit> compute_unit;
  const util::Result result = with_compute_unit_isa(
      config.arch,
      [&]<GpuIsa Isa>() -> util::Result {
        compute_unit =
            std::make_unique<IsaExecComputeUnit<BaseComputeUnit::kExecMode, Isa, BaseComputeUnit>>(
                std::move(name), config, memory, l2, std::forward<BaseArgs>(base_args)...);
        return util::Result::success();
      },
      emit_error);
  return result.failed() ? nullptr : std::move(compute_unit);
}

} // namespace rocjitsu::amdgpu
