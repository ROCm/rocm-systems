// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/arithmetic_policy.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_cpu/rj_cpu.h"

#include <cassert>
#include <cstdlib>

namespace rocjitsu::amdgpu {
namespace {

static_assert((uint64_t(ArithmeticSemantics::Loose) << 16) == RJ_ARITH_SEMANTICS_LOOSE);
static_assert((uint64_t(ArithmeticSemantics::BitExactBestEffort) << 16) ==
              RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT);
static_assert((uint64_t(ArithmeticSemantics::BitExactStrict) << 16) ==
              RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
static_assert((uint64_t(ArithmeticSemantics::BitExactStrictWithFpStatus) << 16) ==
              RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS);

static_assert((uint64_t(ArithmeticSemantics::Compatibility) << 16) ==
              RJ_ARITH_SEMANTICS_COMPATIBILITY);

// Detect once during CU construction, including construction by static initializers.
// Instruction execution reads the CU's cached word and never enters this guard.
uint64_t detected_cpu_flags() {
  static const uint64_t flags = rj_cpu_init_flags();
  return flags;
}

} // namespace

util::FailureOr<ArithmeticPolicy> parse_arithmetic_policy(std::string_view semantics) {
  for (auto mode :
       {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort,
        ArithmeticSemantics::BitExactStrict, ArithmeticSemantics::BitExactStrictWithFpStatus,
        ArithmeticSemantics::Compatibility}) {
    if (semantics == arithmetic_semantics_name(mode)) {
      return ArithmeticPolicy{mode};
    }
  }
  return util::Result::failure();
}

const char *arithmetic_semantics_name(ArithmeticSemantics semantics) {
  switch (semantics) {
  case ArithmeticSemantics::Compatibility:
    return "compatibility";
  case ArithmeticSemantics::Loose:
    return "loose";
  case ArithmeticSemantics::BitExactBestEffort:
    return "bit_exact_best_effort";
  case ArithmeticSemantics::BitExactStrict:
    return "bit_exact_strict";
  case ArithmeticSemantics::BitExactStrictWithFpStatus:
    return "bit_exact_strict_with_fp_status";
  }
  assert(false && "invalid arithmetic semantics");
  std::abort();
}

ArithmeticExecution::ArithmeticExecution(ArithmeticPolicy policy)
    : flags_(detected_cpu_flags() | (static_cast<uint64_t>(policy.semantics) << 16)) {
  static_assert(cpu_flags_mask == (RJ_CPU_LEVEL_MASK | RJ_CPU_FEATURES_MASK));
}

void ArithmeticExecution::limit_cpu_level(uint64_t max_level) {
  flags_ = (flags_ & ~cpu_flags_mask) | rj_arith_limit_cpu_flags(detected_cpu_flags(), max_level);
  force_scalar_ = max_level == RJ_CPU_BASELINE;
}

} // namespace rocjitsu::amdgpu
