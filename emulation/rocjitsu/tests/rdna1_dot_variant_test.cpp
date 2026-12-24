// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace {
using namespace rocjitsu;

struct DotEncoding {
  const char *mnemonic;
  std::array<uint32_t, 3> words;
  uint32_t size;
};

// AMD LLVM encodings for v0, v1, v2[, v3] on gfx1011 and gfx1012.
constexpr std::array kDotEncodings{
    DotEncoding{"v_dot2_f32_f16", {0xcc134000, 0x1c0e0501, 0}, 8},
    DotEncoding{"v_dot2_i32_i16", {0xcc144000, 0x1c0e0501, 0}, 8},
    DotEncoding{"v_dot2_u32_u16", {0xcc154000, 0x1c0e0501, 0}, 8},
    DotEncoding{"v_dot4_i32_i8", {0xcc164000, 0x1c0e0501, 0}, 8},
    DotEncoding{"v_dot4_u32_u8", {0xcc174000, 0x1c0e0501, 0}, 8},
    DotEncoding{"v_dot8_i32_i4", {0xcc184000, 0x1c0e0501, 0}, 8},
    DotEncoding{"v_dot8_u32_u4", {0xcc194000, 0x1c0e0501, 0}, 8},
    DotEncoding{"v_dot2c_f32_f16_e32", {0x04000501, 0, 0}, 4},
    DotEncoding{"v_dot4c_i32_i8_e32", {0x1a000501, 0, 0}, 4},
    DotEncoding{"v_dot2c_f32_f16_e32", {0x040004fa, 0xff010101, 0}, 8},
    DotEncoding{"v_dot4c_i32_i8_e32", {0x1a0004e9, 0xde54c101, 0}, 8},
    DotEncoding{"v_dot4_i32_i8", {0xcc16c000, 0x1c0e04ff, 0x01020304}, 12},
};

TEST(Rdna1DotVariantTest, DecodesDotProductsOnlyOnSupportingTargets) {
  const auto &registry = default_isa_target_registry();
  for (const char *target : {"gfx1010", "gfx1011", "gfx1012", "gfx1013"}) {
    SCOPED_TRACE(target);
    auto decoder = Decoder::create(registry, target);
    ASSERT_NE(decoder, nullptr);
    const bool supports_dot =
        std::string_view(target) == "gfx1011" || std::string_view(target) == "gfx1012";
    for (const auto &encoding : kDotEncodings) {
      SCOPED_TRACE(encoding.mnemonic);
      std::string diagnostic;
      auto collect = [&](std::string_view message) { diagnostic.append(message); };
      auto decoded = decoder->decode(encoding.words.data(), DecodeErrorEmitter(collect));
      if (supports_dot) {
        ASSERT_TRUE(decoded.succeeded()) << diagnostic;
        EXPECT_EQ(decoded.value()->mnemonic(), encoding.mnemonic);
        EXPECT_EQ(decoded.value()->size(), encoding.size);
        EXPECT_NE(decoded.value()->execute, nullptr);
        EXPECT_TRUE(diagnostic.empty()) << diagnostic;
      } else {
        EXPECT_TRUE(decoded.failed());
        EXPECT_NE(diagnostic.find("unavailable target ISA features"), std::string::npos)
            << diagnostic;
      }
    }
  }
}

TEST(Rdna1DotVariantTest, ArchitectureDefaultKeepsGfx1010Legality) {
  auto decoder = Decoder::create(IsaFamily::Rdna1);
  ASSERT_NE(decoder, nullptr);
  for (const auto &encoding : kDotEncodings) {
    SCOPED_TRACE(encoding.mnemonic);
    EXPECT_TRUE(decoder->decode(encoding.words.data()).failed());
  }
}

TEST(Rdna1DotVariantTest, DotProductsExecuteInBothWaveSizesAndPreserveInactiveLanes) {
  constexpr std::array targets{ROCJITSU_CODE_TARGET_GFX1011, ROCJITSU_CODE_TARGET_GFX1012};
  constexpr std::array<uint32_t, 3> words{0xcc164000, 0x1c0e0501, 0};
  constexpr uint32_t sentinel = 0xdeadbeef;
  constexpr uint64_t active_lanes = 0xa55aa55a5aa55aa5ull;
  for (const auto target : targets) {
    SCOPED_TRACE(static_cast<int>(target));
    for (uint32_t wave_size : {32u, 64u}) {
      SCOPED_TRACE(wave_size);
      amdgpu::GpuMemory memory("rdna1_dot_memory");
      amdgpu::L2Cache cache("rdna1_dot_cache");
      amdgpu::ComputeUnitCore::Config cfg{};
      cfg.arch = IsaFamily::Rdna1;
      cfg.target = target;
      cfg.num_wf_slots = 1;
      cfg.sgprs_per_wf = 106;
      cfg.vgprs_per_wf = 8;
      cfg.lds_size_kb = 64;
      std::unique_ptr<amdgpu::ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(test::initialize_compute_unit(cu, "rdna1_dot", cfg, &memory, &cache));
      auto *wave = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf, wave_size);
      ASSERT_NE(wave, nullptr);
      wave->set_exec(active_lanes);
      wave->set_trapsts(0x10);
      auto decoder = Decoder::create(default_isa_target_registry(), target);
      ASSERT_NE(decoder, nullptr);
      std::unique_ptr<Instruction> instruction(decode_valid(*decoder, words.data()));
      ASSERT_NE(instruction, nullptr);
      const auto base = wave->vgpr_alloc().base;
      for (uint32_t lane = 0; lane < wave_size; ++lane) {
        cu->write_vgpr(base, lane, sentinel);
        // Signed bytes [1, -1, 127, -128] dot [127, 3, -1, 2] sum to -259.
        cu->write_vgpr(base + 1, lane, 0x807fff01);
        cu->write_vgpr(base + 2, lane, 0x02ff037f);
        cu->write_vgpr(base + 3, lane, static_cast<uint32_t>(int32_t(lane) * 13 - 500));
      }
      ASSERT_TRUE(cu->execute_instruction(instruction.get(), *wave).succeeded());
      for (uint32_t lane = 0; lane < wave_size; ++lane) {
        const uint32_t expected = (active_lanes & (uint64_t{1} << lane))
                                      ? static_cast<uint32_t>(int32_t(lane) * 13 - 759)
                                      : sentinel;
        EXPECT_EQ(cu->read_vgpr(base, lane), expected) << "lane " << lane;
      }
      EXPECT_EQ(wave->trapsts(), 0x10u);
      struct AccumulatingCase {
        std::array<uint32_t, 2> words;
        uint32_t a, b, old_dst, expected;
      };
      constexpr auto bits = [](float value) { return std::bit_cast<uint32_t>(value); };
      // DPP uses an identity lane permutation. NEG changes the low half and ABS the high half.
      constexpr AccumulatingCase cases[] = {
          {{0x1a000501, 0}, 0x807fff01, 0x02ff037f, 1000, 741},
          {{0x04000501, 0}, 0x40003c00, 0x44004200, bits(5), bits(16)},
          {{0x040004f2, 0}, 0, 0x3c003c00, bits(5), bits(6)}, // inline 1.0
          {{0x040004fa, 0xff10e401}, 0x40003c00, 0x3c003c00, bits(5), bits(6)},
          {{0x040004fa, 0xff20e401}, 0x40003c00, 0x3c003c00, bits(5), bits(4)},
      };
      for (const AccumulatingCase &c : cases) {
        SCOPED_TRACE(c.words[0]);
        SCOPED_TRACE(c.words[1]);
        std::unique_ptr<Instruction> dot(decode_valid(*decoder, c.words.data()));
        ASSERT_NE(dot, nullptr);
        for (uint32_t lane = 0; lane < wave_size; ++lane) {
          cu->write_vgpr(base, lane, c.old_dst);
          cu->write_vgpr(base + 1, lane, c.a);
          cu->write_vgpr(base + 2, lane, c.b);
        }
        std::string error;
        ASSERT_TRUE(cu->execute_instruction(dot.get(), *wave, &error).succeeded()) << error;
        for (uint32_t lane = 0; lane < wave_size; ++lane) {
          EXPECT_EQ(cu->read_vgpr(base, lane),
                    active_lanes & (uint64_t{1} << lane) ? c.expected : c.old_dst)
              << lane;
        }
      }
      wave->halt();
    }
  }
}

} // namespace
