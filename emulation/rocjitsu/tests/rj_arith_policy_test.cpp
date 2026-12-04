// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rj_arith/rj_arith.h"
#include "rj_cpu/rj_cpu.h"
#include "rocjitsu/vm/amdgpu/arithmetic_policy.h"
#include "util/simd_control.h"
#include "util/simd_test_hooks.h"

#include <gtest/gtest.h>

namespace rocjitsu::amdgpu {
namespace {

TEST(ArithPolicyTest, DefaultForwardsTemporaryCompatibility) {
  ArithmeticExecution execution;
  const uint64_t expected_cpu = util::force_scalar() ? RJ_CPU_BASELINE : rj_cpu_init_flags();
  EXPECT_EQ(execution.flags() & RJ_CPU_LEVEL_MASK, expected_cpu & RJ_CPU_LEVEL_MASK);
  EXPECT_EQ(execution.flags() & RJ_ARITH_SEMANTICS_MASK, RJ_ARITH_SEMANTICS_COMPATIBILITY);
}

TEST(ArithPolicyTest, ScalarOverrideAppliesToExistingExecution) {
  const bool original = util::force_scalar();
  ArithmeticExecution execution;
  util::set_force_scalar_for_testing(false);
  const uint64_t native = execution.flags();
  util::set_force_scalar_for_testing(true);
  EXPECT_EQ(execution.flags() & RJ_CPU_LEVEL_MASK, RJ_CPU_BASELINE);
  EXPECT_EQ(execution.flags() & RJ_ARITH_SEMANTICS_MASK, native & RJ_ARITH_SEMANTICS_MASK);
  util::set_force_scalar_for_testing(false);
  EXPECT_EQ(execution.flags(), native);
  util::set_force_scalar_for_testing(original);
}

TEST(ArithPolicyTest, ConfigurationNamesMapDirectlyToArithSemantics) {
  const struct {
    const char *name;
    uint64_t mode;
  } cases[] = {
      {"loose", RJ_ARITH_SEMANTICS_LOOSE},
      {"bit_exact_best_effort", RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT},
      {"bit_exact_strict", RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT},
      {"bit_exact_strict_with_fp_status", RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS},
      {"compatibility", RJ_ARITH_SEMANTICS_COMPATIBILITY},
  };
  for (const auto &sample : cases) {
    SCOPED_TRACE(sample.name);
    auto parsed_policy = parse_arithmetic_policy(sample.name);
    ASSERT_TRUE(parsed_policy.succeeded());
    auto policy = parsed_policy.value();
    ArithmeticExecution execution(policy);
    EXPECT_EQ((static_cast<uint64_t>(policy.semantics) << 16), sample.mode);
    EXPECT_EQ(execution.flags() & RJ_ARITH_SEMANTICS_MASK, sample.mode);
    EXPECT_STREQ(arithmetic_semantics_name(policy.semantics), sample.name);
    EXPECT_EQ(execution.flags() & RJ_CPU_LEVEL_MASK,
              ArithmeticExecution().flags() & RJ_CPU_LEVEL_MASK);
  }
}

TEST(ArithPolicyTest, RejectsUnknownReservedAndRemovedNames) {
  for (auto name :
       {"typo", "exact_empirical", "bit_exact_empirical", "bit_exact_empirical_allow_loose",
        "bit_exact_empirical_no_fp_status", "4", "7", ""}) {
    EXPECT_TRUE(parse_arithmetic_policy(name).failed());
  }
}

} // namespace
} // namespace rocjitsu::amdgpu
