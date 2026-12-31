// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/arch/amdgpu/shared/memory_scope_encoded_fields.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>
#include <span>

namespace rocjitsu {
namespace {

constexpr std::array kTargets = {ROCJITSU_CODE_TARGET_GFX1201, ROCJITSU_CODE_TARGET_GFX1250};
using Words = std::array<uint32_t, 3>;

TEST(MemoryScopeEncodedFields, MatchesNativeWordsForEveryScope) {
  // llvm-mc -triple=amdgcn -mcpu={gfx1201,gfx1250} -show-encoding
  struct NativeCase {
    Words source;
    uint32_t scope;
    std::array<uint32_t, 4> word1_by_scope;
  };
  constexpr NativeCase cases[] = {
      // flat_atomic_add_u32 v1, v[0:1], v2 offset:-64 th:TH_ATOMIC_RETURN scope:SCOPE_DEV
      {{0xec0d407c, 0x01180001, 0xffffc000}, 2, {0x01100001, 0x01140001, 0x01180001, 0x011c0001}},
      // global_load_b32 v5, v1, s[2:3] offset:32 th:TH_LOAD_NT scope:SCOPE_SYS
      {{0xee050002, 0x001c0005, 0x00002001}, 3, {0x00100005, 0x00140005, 0x00180005, 0x001c0005}},
      // buffer_atomic_add_u32 v5, off, s[8:11], s3 offset:8388607 th:TH_ATOMIC_RETURN
      // scope:SCOPE_SE
      {{0xc40d4003, 0x00941005, 0x7fffff00}, 1, {0x00901005, 0x00941005, 0x00981005, 0x009c1005}},
  };
  for (rj_code_target_id_t target : kTargets) {
    SCOPED_TRACE(static_cast<int>(target));
    for (const NativeCase &fixture : cases) {
      SCOPED_TRACE(fixture.source[0]);
      EXPECT_EQ(amdgpu::read_vmem_raw_scope(target, fixture.source), fixture.scope);
      for (uint32_t from = 0; from < fixture.word1_by_scope.size(); ++from) {
        SCOPED_TRACE(from);
        const Words pristine = {fixture.source[0], fixture.word1_by_scope[from], fixture.source[2]};
        Words source = pristine;
        EXPECT_EQ(amdgpu::read_vmem_raw_scope(target, source), from);
        for (uint32_t to = 0; to < fixture.word1_by_scope.size(); ++to) {
          SCOPED_TRACE(to);
          const Words expected = {fixture.source[0], fixture.word1_by_scope[to], fixture.source[2]};
          EXPECT_EQ(amdgpu::replace_vmem_raw_scope(target, source, to), expected);
          EXPECT_EQ(source, pristine);
        }
      }
    }
  }
}

TEST(MemoryScopeEncodedFields, PreservesScaleIgnoredAndReservedBits) {
  // CDNA5 global_load_b32 with scale_offset, TH_LOAD_NT and SCOPE_SYS.
  const Words scaled = {0xee050002, 0x001d0005, 0x00002001};
  const Words scaled_cu = {0xee050002, 0x00110005, 0x00002001};
  EXPECT_EQ(amdgpu::replace_vmem_raw_scope(ROCJITSU_CODE_TARGET_GFX1250, scaled, 0), scaled_cu);

  for (rj_code_target_id_t target : kTargets) {
    // Exercise the full VBUFFER six-bit prefix and retain noncanonical operands and padding.
    for (uint32_t word0 :
         {0xecffffffu, 0xeeffffffu, 0xc4ffffffu, 0xc5ffffffu, 0xc6ffffffu, 0xc7ffffffu}) {
      const Words source = {word0, 0xffffffff, 0x7fffffa5};
      const Words cleared = {word0, 0xfff3ffff, 0x7fffffa5};
      EXPECT_EQ(amdgpu::read_vmem_raw_scope(target, source), 3u);
      EXPECT_EQ(amdgpu::replace_vmem_raw_scope(target, source, 0), cleared);
    }
    // VBUFFER with addressing off still carries the original, ignored VADDR byte.
    const Words ignored_addr = {0xc40d4003, 0x00941005, 0x7fffffa5};
    const Words ignored_addr_cu = {0xc40d4003, 0x00901005, 0x7fffffa5};
    EXPECT_EQ(amdgpu::replace_vmem_raw_scope(target, ignored_addr, 0), ignored_addr_cu);
  }
}

TEST(MemoryScopeEncodedFields, RejectsOtherTargetsFormatsExtentsAndOutOfRangeValues) {
  const Words pristine = {0xee050002, 0x001c0005, 0x00002001};
  Words source = pristine;
  for (auto target : {ROCJITSU_CODE_TARGET_GFX942, ROCJITSU_CODE_TARGET_GFX950,
                      ROCJITSU_CODE_TARGET_GFX1100, ROCJITSU_CODE_TARGET_GFX1200,
                      ROCJITSU_CODE_TARGET_GFX1251, static_cast<rj_code_target_id_t>(-1)}) {
    EXPECT_FALSE(amdgpu::read_vmem_raw_scope(target, source));
    EXPECT_FALSE(amdgpu::replace_vmem_raw_scope(target, source, 2));
  }
  for (rj_code_target_id_t target : kTargets) {
    auto expect_rejected = [target](std::span<const uint32_t> words) {
      EXPECT_FALSE(amdgpu::read_vmem_raw_scope(target, words));
      EXPECT_FALSE(amdgpu::replace_vmem_raw_scope(target, words, 2));
    };
    for (size_t size = 0; size < 3; ++size) {
      expect_rejected(std::span(source).first(size));
    }
    expect_rejected(std::array<uint32_t, 4>{source[0], source[1], source[2], 0});
    // VSCRATCH has the same extent and a neighboring prefix; DS has two words.
    expect_rejected(Words{0xed050002, source[1], source[2]});
    expect_rejected(std::array<uint32_t, 2>{0xd8000000, source[1]});
    for (uint32_t prefix : {0xd8000000u, 0xc3000000u, 0xc8000000u, 0xef000000u}) {
      expect_rejected(Words{prefix, source[1], source[2]});
    }
    for (uint64_t scope :
         {uint64_t{4}, uint64_t{256}, uint64_t{1} << 32, std::numeric_limits<uint64_t>::max()}) {
      EXPECT_FALSE(amdgpu::replace_vmem_raw_scope(target, source, scope));
    }
  }
  EXPECT_EQ(source, pristine);
}

} // namespace
} // namespace rocjitsu
