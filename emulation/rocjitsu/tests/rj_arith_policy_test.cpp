// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rj_arith/rj_arith.h"
#include "rj_cpu/rj_cpu.h"
#include "rocjitsu/base/host_cpu.h"
#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"

#include <gtest/gtest.h>

namespace rocjitsu::amdgpu {
namespace {
TEST(ArithPolicyTest, DefaultForwardsLoose) {
  ArithmeticExecution execution;
  const uint64_t expected_cpu = resolve_host_cpu_flags();
  EXPECT_EQ(execution.flags() & RJ_INTERNAL_CPU_LEVEL_MASK,
            expected_cpu & RJ_INTERNAL_CPU_LEVEL_MASK);
  EXPECT_EQ(execution.flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK,
            RJ_INTERNAL_ARITH_SEMANTICS_LOOSE);
}

TEST(ArithPolicyTest, PerCuLimitPreservesSemanticsAndTheHostCeiling) {
  ArithmeticExecution execution({ArithmeticSemantics::BitExactNan, true});
  for (auto level :
       {RJ_INTERNAL_CPU_BASELINE, RJ_INTERNAL_CPU_X86_64_V3, RJ_INTERNAL_CPU_X86_64_ZEN4}) {
    execution.limit_cpu_level(level);
    EXPECT_EQ(execution.flags(),
              (RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN | RJ_INTERNAL_ARITH_STRICT) |
                  rj_internal_arith_limit_cpu_flags(resolve_host_cpu_flags(), level));
  }
}

TEST(ArithPolicyTest, ConfigurationNamesMapDirectlyToArithSemantics) {
  const struct {
    const char *name;
    uint64_t mode;
  } cases[] = {
      {"loose", RJ_INTERNAL_ARITH_SEMANTICS_LOOSE},
      {"bit_exact", RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT},
      {"bit_exact_nan", RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN},
      {"bit_exact_nan_fp_status", RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN_FP_STATUS},
  };
  for (const auto &sample : cases) {
    for (bool strict : {false, true}) {
      SCOPED_TRACE(sample.name);
      auto parsed_policy = parse_arithmetic_policy(sample.name, strict);
      ASSERT_TRUE(parsed_policy.succeeded());
      auto policy = parsed_policy.value();
      ArithmeticExecution execution(policy);
      EXPECT_EQ((static_cast<uint64_t>(policy.semantics) << 16), sample.mode);
      EXPECT_EQ(execution.flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK, sample.mode);
      EXPECT_EQ(bool(execution.flags() & RJ_INTERNAL_ARITH_STRICT), strict);
      EXPECT_STREQ(arithmetic_semantics_name(policy.semantics), sample.name);
      EXPECT_EQ(execution.flags() & RJ_INTERNAL_CPU_LEVEL_MASK,
                ArithmeticExecution().flags() & RJ_INTERNAL_CPU_LEVEL_MASK);
    }
  }
}

TEST(ArithPolicyTest, RejectsUnknownReservedAndRemovedNames) {
  for (auto name :
       {"bit_exact_best_effort", "bit_exact_strict", "bit_exact_strict_with_fp_status", "typo",
        "exact_empirical", "bit_exact_empirical", "bit_exact_empirical_allow_loose",
        "bit_exact_empirical_no_fp_status", "4", "7", ""}) {
    EXPECT_TRUE(parse_arithmetic_policy(name).failed());
  }
}
} // namespace
} // namespace rocjitsu::amdgpu
