// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_cpu/rj_cpu.h"

#include <cassert>
#include <cstdlib>

namespace rocjitsu::amdgpu {
namespace {
static_assert((uint64_t(ArithmeticSemantics::Loose) << 16) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE);
static_assert((uint64_t(ArithmeticSemantics::BitExactBestEffort) << 16) ==
              RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT);
static_assert((uint64_t(ArithmeticSemantics::BitExactStrict) << 16) ==
              RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT);
static_assert((uint64_t(ArithmeticSemantics::BitExactStrictWithFpStatus) << 16) ==
              RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS);

} // namespace

util::FailureOr<ArithmeticPolicy> parse_arithmetic_policy(std::string_view semantics) {
  for (auto mode :
       {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort,
        ArithmeticSemantics::BitExactStrict, ArithmeticSemantics::BitExactStrictWithFpStatus}) {
    if (semantics == arithmetic_semantics_name(mode)) {
      return ArithmeticPolicy{mode};
    }
  }
  return util::Result::failure();
}

const char *arithmetic_semantics_name(ArithmeticSemantics semantics) {
  switch (semantics) {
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

ArithmeticExecution::ArithmeticExecution(ArithmeticPolicy policy, uint64_t cpu_flags)
    : configured_cpu_(cpu_flags),
      flags_(cpu_flags | (static_cast<uint64_t>(policy.semantics) << 16)) {}

void ArithmeticExecution::limit_cpu_level(uint64_t max_level) {
  flags_ = (flags_ & ~(RJ_INTERNAL_CPU_LEVEL_MASK | RJ_INTERNAL_CPU_FEATURES_MASK)) |
           rj_internal_arith_limit_cpu_flags(configured_cpu_, max_level);
}
} // namespace rocjitsu::amdgpu
