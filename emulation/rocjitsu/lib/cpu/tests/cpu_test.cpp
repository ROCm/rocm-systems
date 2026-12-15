// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Physical CPU/OS gating and stable names, independent of consumer backends.
#include "cpu_decode.h"
#include "rj_cpu/rj_cpu.h"

#include <gtest/gtest.h>
#include <initializer_list>

TEST(Cpu, DetectionReturnsOnlyKnownCpuBits) {
  const uint64_t flags = rj_internal_cpu_init_flags(nullptr);
#ifdef RJ_TEST_MIN_CPU_LEVEL
  EXPECT_GE(flags & RJ_INTERNAL_CPU_LEVEL_MASK, RJ_TEST_MIN_CPU_LEVEL);
#endif
  EXPECT_LE(flags & RJ_INTERNAL_CPU_LEVEL_MASK, RJ_INTERNAL_CPU_X86_64_ZEN4);
  EXPECT_EQ(flags & ~RJ_INTERNAL_CPU_LEVEL_MASK, 0ULL);
}

TEST(Cpu, FeatureAndOsGating) {
  rocjitsu::cpu::CpuState s;
  EXPECT_EQ(rocjitsu::cpu::decode_cpu(s), RJ_INTERNAL_CPU_BASELINE);
  s.leaf1_ecx = s.leaf7_ebx = s.leaf7_ecx = s.leaf71_eax = s.ext1_ecx = UINT32_MAX;
  EXPECT_EQ(rocjitsu::cpu::decode_cpu(s), RJ_INTERNAL_CPU_BASELINE);
  s.xcr0 = 0x6;
  EXPECT_EQ(rocjitsu::cpu::decode_cpu(s), RJ_INTERNAL_CPU_X86_64_V3);
  s.xcr0 = 0xe6;
  EXPECT_EQ(rocjitsu::cpu::decode_cpu(s), RJ_INTERNAL_CPU_X86_64_ZEN4);
  s.leaf71_eax = 0;
  EXPECT_EQ(rocjitsu::cpu::decode_cpu(s), RJ_INTERNAL_CPU_X86_64_V4);
  s.leaf7_ebx &= ~(1u << 16);
  EXPECT_EQ(rocjitsu::cpu::decode_cpu(s), RJ_INTERNAL_CPU_X86_64_V3);
  s.leaf1_ecx &= ~(1u << 27);
  EXPECT_EQ(rocjitsu::cpu::decode_cpu(s), RJ_INTERNAL_CPU_BASELINE);
}

TEST(Cpu, EveryRequiredFeatureIsChecked) {
  using rocjitsu::cpu::CpuState;
  const CpuState full{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, 0xe6};
  auto check_missing = [&](auto field, std::initializer_list<int> bits, uint64_t expected) {
    for (int bit : bits) {
      auto state = full;
      state.*field &= ~(uint64_t{1} << bit);
      EXPECT_EQ(rocjitsu::cpu::decode_cpu(state), expected) << "missing bit " << bit;
    }
  };
  check_missing(&CpuState::leaf1_ecx, {0, 9, 12, 13, 19, 20, 22, 23, 26, 27, 28, 29},
                RJ_INTERNAL_CPU_BASELINE);
  check_missing(&CpuState::leaf7_ebx, {3, 5, 8}, RJ_INTERNAL_CPU_BASELINE);
  check_missing(&CpuState::ext1_ecx, {0, 5}, RJ_INTERNAL_CPU_BASELINE);
  check_missing(&CpuState::xcr0, {1, 2}, RJ_INTERNAL_CPU_BASELINE);
  check_missing(&CpuState::leaf7_ebx, {16, 17, 28, 30, 31}, RJ_INTERNAL_CPU_X86_64_V3);
  check_missing(&CpuState::xcr0, {5, 6, 7}, RJ_INTERNAL_CPU_X86_64_V3);
  check_missing(&CpuState::leaf7_ebx, {21}, RJ_INTERNAL_CPU_X86_64_V4);
  check_missing(&CpuState::leaf7_ecx, {1, 6, 8, 9, 10, 11, 12, 14}, RJ_INTERNAL_CPU_X86_64_V4);
  check_missing(&CpuState::leaf71_eax, {5}, RJ_INTERNAL_CPU_X86_64_V4);
}

TEST(Cpu, Names) {
  EXPECT_STREQ(rj_internal_cpu_name(RJ_INTERNAL_CPU_BASELINE), "scalar");
  EXPECT_STREQ(rj_internal_cpu_name(RJ_INTERNAL_CPU_X86_64_V3), "x86-64-v3");
  EXPECT_STREQ(rj_internal_cpu_name(RJ_INTERNAL_CPU_X86_64_V4), "x86-64-v4");
  EXPECT_STREQ(rj_internal_cpu_name(RJ_INTERNAL_CPU_X86_64_ZEN4), "x86-64-zen4");
  EXPECT_STREQ(rj_internal_cpu_name(RJ_INTERNAL_CPU_X86_64_ZEN4 | RJ_INTERNAL_CPU_FEATURES_MASK |
                                    (3ULL << 16)),
               "x86-64-zen4");
  EXPECT_STREQ(rj_internal_cpu_name(RJ_INTERNAL_CPU_LEVEL_MASK), "unknown");
}

TEST(Cpu, ExplicitLevel) {
  for (uint64_t level : {RJ_INTERNAL_CPU_BASELINE, RJ_INTERNAL_CPU_X86_64_V3,
                         RJ_INTERNAL_CPU_X86_64_V4, RJ_INTERNAL_CPU_X86_64_ZEN4}) {
    EXPECT_EQ(rj_internal_cpu_init_flags(rj_internal_cpu_name(level)), level);
  }
  EXPECT_EQ(rj_internal_cpu_init_flags(""), RJ_INTERNAL_CPU_BASELINE);
  EXPECT_EQ(rj_internal_cpu_init_flags("X86-64-v4"), RJ_INTERNAL_CPU_BASELINE);
}
