// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <cassert>
#include <cstdlib>

namespace rocjitsu::amdgpu {
namespace {

static_assert((uint64_t(ArithmeticSemantics::Loose) << 16) == RJ_ARITH_SEMANTICS_LOOSE);
static_assert((uint64_t(ArithmeticSemantics::BitExactEmpiricalAllowLoose) << 16) ==
              RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_ALLOW_LOOSE);
static_assert((uint64_t(ArithmeticSemantics::BitExactEmpiricalNoFpStatus) << 16) ==
              RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_NO_FP_STATUS);
static_assert((uint64_t(ArithmeticSemantics::BitExactEmpirical) << 16) ==
              RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL);

static_assert((uint64_t(ArithmeticSemantics::Compatibility) << 16) ==
              RJ_ARITH_SEMANTICS_COMPATIBILITY);

// Detect once during CU construction, including construction by static initializers.
// Instruction execution reads the CU's cached word and never enters this guard.
uint64_t detected_cpu_flags() {
  static const uint64_t flags = rj_arith_init_cpu_flags();
  return flags;
}

} // namespace

util::FailureOr<ArithmeticPolicy> parse_arithmetic_policy(std::string_view semantics) {
  for (auto mode : {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactEmpiricalAllowLoose,
                    ArithmeticSemantics::BitExactEmpiricalNoFpStatus,
                    ArithmeticSemantics::BitExactEmpirical, ArithmeticSemantics::Compatibility}) {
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
  case ArithmeticSemantics::BitExactEmpiricalAllowLoose:
    return "bit_exact_empirical_allow_loose";
  case ArithmeticSemantics::BitExactEmpiricalNoFpStatus:
    return "bit_exact_empirical_no_fp_status";
  case ArithmeticSemantics::BitExactEmpirical:
    return "bit_exact_empirical";
  }
  assert(false && "invalid arithmetic semantics");
  std::abort();
}

ArithmeticExecution::ArithmeticExecution(ArithmeticPolicy policy)
    : flags_(detected_cpu_flags() | (static_cast<uint64_t>(policy.semantics) << 16)) {
  static_assert(cpu_flags_mask == (RJ_ARITH_CPU_MASK | RJ_ARITH_CPU_FEATURES_MASK));
}

void ArithmeticExecution::limit_cpu_level(uint64_t max_level) {
  flags_ = (flags_ & ~cpu_flags_mask) | rj_arith_limit_cpu_flags(detected_cpu_flags(), max_level);
  force_scalar_ = max_level == RJ_ARITH_CPU_BASELINE;
}

} // namespace rocjitsu::amdgpu
