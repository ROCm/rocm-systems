// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Arithmetic flag validation, compiled backend limits, test enumerations, and host NaN
// normalization.

#include "common/cpu.h"
#include "common/semantics.h"
#include "common/validation.h"
#include "fp/fp64_impl.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_cpu/rj_cpu.h"

#include <gtest/gtest.h>
#include <limits>
#include <stdint.h>
#include <vector>

// Check CPU-level masking independently of reserved feature bits.
TEST(Cpu, LevelAndReservedFeatures) {
  EXPECT_EQ(RJ_CPU_LEVEL_MASK, 0xfULL);
  EXPECT_EQ(RJ_CPU_FEATURES_MASK, 0xfff0ULL);
  for (uint64_t level : {RJ_CPU_BASELINE, RJ_CPU_X86_64_V3, RJ_CPU_X86_64_V4, RJ_CPU_X86_64_ZEN4}) {
    EXPECT_EQ(rocjitsu::arith::validate(level, 0), RJ_ARITH_SUCCESS);
    for (int bit = 4; bit < 16; ++bit) {
      EXPECT_EQ(rocjitsu::arith::validate(level | (1ULL << bit), 0), RJ_ARITH_ERROR_INVALID_FLAGS);
    }
  }
  for (uint64_t level = RJ_CPU_X86_64_ZEN4 + 1; level <= RJ_CPU_LEVEL_MASK; ++level) {
    EXPECT_EQ(rocjitsu::arith::validate(level, 0), RJ_ARITH_ERROR_INVALID_FLAGS);
  }
}

TEST(Cpu, BackendLimitHonorsDetectedLevelAndRequestedCap) {
  constexpr uint64_t compiled_levels[] = {
      RJ_CPU_BASELINE,
#if defined(RJ_ARITH_HAVE_X86_64_V3)
      RJ_CPU_X86_64_V3,
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
      RJ_CPU_X86_64_V4,
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4_BF16) || defined(RJ_ARITH_HAVE_AVX512VNNI)
      RJ_CPU_X86_64_ZEN4,
#endif
  };
  for (uint64_t detected = RJ_CPU_BASELINE; detected <= RJ_CPU_X86_64_ZEN4; ++detected) {
    for (uint64_t cap = RJ_CPU_BASELINE; cap <= RJ_CPU_X86_64_ZEN4; ++cap) {
      SCOPED_TRACE(detected);
      SCOPED_TRACE(cap);
      uint64_t expected = RJ_CPU_BASELINE;
      for (uint64_t compiled : compiled_levels) {
        if (compiled <= detected && compiled <= cap) {
          expected = compiled;
        }
      }
      EXPECT_EQ(rj_arith_limit_cpu_flags(detected, cap), expected);
    }
  }
}

// Check the shared CPU-level and semantics enumerations.
TEST(Cpu, SharedEnumerationHelpers) {
  std::vector<uint64_t> supported = rocjitsu::arith::test::supported_cpu_levels();
  ASSERT_FALSE(supported.empty());
  EXPECT_EQ(supported.front(), RJ_CPU_BASELINE);
  uint64_t detected = rj_cpu_init_flags(nullptr);
  EXPECT_EQ(supported.back() & RJ_CPU_LEVEL_MASK, detected & RJ_CPU_LEVEL_MASK);
  for (uint64_t level : supported) {
    EXPECT_EQ(level & ~RJ_CPU_LEVEL_MASK, 0U);
    EXPECT_TRUE(rocjitsu::arith::test::cpu_level_supported(level, detected | RJ_CPU_FEATURES_MASK));
  }
  const auto semantics = rocjitsu::arith::test::semantics_modes();
  ASSERT_EQ(semantics.size(), 4U);
  EXPECT_EQ(semantics.front(), RJ_ARITH_SEMANTICS_LOOSE);
  EXPECT_EQ(semantics.back(), RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS);
}

// x86 already produces negative NaN for opposite infinities. Supply a positive host result
// to exercise the same sign correction on every host.
TEST(Cpu, CanonicalizePositiveHostNanForFp64Add) {
  using namespace rocjitsu::arith;
  constexpr double inf = std::numeric_limits<double>::infinity();
  EXPECT_EQ(double_bits(fp64_nan_priority<false>(as_double(0x7ff8000000000000ULL), inf, -inf)),
            0xfff8000000000000ULL);
}
