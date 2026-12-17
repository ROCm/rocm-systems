// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @brief Global arithmetic policy saved in checkpoints, and per-CU execution flags
/// rebuilt on restore for the current CPU.

#pragma once

#include "rocjitsu/base/host_cpu.h"
#include "util/result.h"

#include <cstdint>
#include <string_view>

namespace rocjitsu::amdgpu {
/// @brief rj-arith semantics modes, before placement in the flags bit field.
enum class ArithmeticSemantics : uint8_t {
  Loose = 0,
  BitExact = 1,
  BitExactNan = 2,
  BitExactNanFpStatus = 3,
};

/// @brief Simulation-wide arithmetic policy; omission selects Loose.
struct ArithmeticPolicy {
  ArithmeticSemantics semantics = ArithmeticSemantics::Loose;
  bool strict = false;
  bool operator==(const ArithmeticPolicy &) const = default;
};

/// @brief Parse an arithmetic semantics name, rejecting unknown or reserved modes.
util::FailureOr<ArithmeticPolicy> parse_arithmetic_policy(std::string_view semantics,
                                                          bool strict = false);

/// @brief Return the configuration spelling of an arithmetic semantics mode.
const char *arithmetic_semantics_name(ArithmeticSemantics semantics);

/// @brief Instruction-independent rj-arith policy initialized before CU execution.
class ArithmeticExecution {
public:
  explicit ArithmeticExecution(ArithmeticPolicy policy = {},
                               uint64_t cpu_flags = resolve_host_cpu_flags());

  /// @brief Cap the arithmetic CPU tier before execution. The simulation's configured level is the
  /// ceiling.
  void limit_cpu_level(uint64_t max_level);

  /// Host array dispatch retains the simulation level when the fuzzer limits arithmetic.
  uint64_t host_cpu_flags() const { return configured_cpu_; }

  /// @brief Return cached CPU/semantics flags for this CU.
  /// Guest instruction controls are added separately by the execution adapters.
  uint64_t flags() const { return flags_; }

private:
  uint64_t configured_cpu_;
  uint64_t flags_;
};
} // namespace rocjitsu::amdgpu
