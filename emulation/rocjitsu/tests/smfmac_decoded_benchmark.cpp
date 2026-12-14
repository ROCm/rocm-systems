// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file smfmac_decoded_benchmark.cpp
/// @brief Decoded CDNA3/4 sparse MFMA timings. Accumulators reset outside the timed interval.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "float_format_reference.h"
#include "mma_test_util.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace rocjitsu;
using Clock = std::chrono::steady_clock;

constexpr uint32_t WF_SIZE = mma_test::MFMA_WF_SIZE;
constexpr uint32_t A_OFF = 0;
constexpr uint32_t B_OFF = 32;
constexpr uint32_t INDEX_OFF = 64;
constexpr uint32_t D_OFF = 96;
constexpr int ITERATIONS = mma_test::BENCH_ITERATIONS / 20;

enum class Format { F16, BF16, FP8, BF8 };

struct Shape {
  rocjitsu::IsaFamily arch;
  uint32_t m, n, k;
  uint32_t a_regs, b_regs, d_regs;
  bool fp8;
  // For 16-bit inputs: F16, BF16. For 8-bit inputs: BF8/BF8,
  // BF8/FP8, FP8/BF8, FP8/FP8.
  std::array<uint16_t, 4> opcodes;
};

constexpr std::array SHAPES{
    Shape{rocjitsu::IsaFamily::Cdna3,
          16,
          16,
          32,
          2,
          4,
          4,
          false,
          {cdna3::kVSmfmacF3216x16x32F16Vop3pMfma, cdna3::kVSmfmacF3216x16x32Bf16Vop3pMfma, 0, 0}},
    Shape{rocjitsu::IsaFamily::Cdna3,
          32,
          32,
          16,
          2,
          4,
          16,
          false,
          {cdna3::kVSmfmacF3232x32x16F16Vop3pMfma, cdna3::kVSmfmacF3232x32x16Bf16Vop3pMfma, 0, 0}},
    Shape{rocjitsu::IsaFamily::Cdna4,
          16,
          16,
          64,
          4,
          8,
          4,
          false,
          {cdna4::kVSmfmacF3216x16x64F16Vop3pMfma, cdna4::kVSmfmacF3216x16x64Bf16Vop3pMfma, 0, 0}},
    Shape{rocjitsu::IsaFamily::Cdna4,
          32,
          32,
          32,
          4,
          8,
          16,
          false,
          {cdna4::kVSmfmacF3232x32x32F16Vop3pMfma, cdna4::kVSmfmacF3232x32x32Bf16Vop3pMfma, 0, 0}},
    Shape{rocjitsu::IsaFamily::Cdna3,
          16,
          16,
          64,
          2,
          4,
          4,
          true,
          {cdna3::kVSmfmacF3216x16x64Bf8Bf8Vop3pMfma, cdna3::kVSmfmacF3216x16x64Bf8Fp8Vop3pMfma,
           cdna3::kVSmfmacF3216x16x64Fp8Bf8Vop3pMfma, cdna3::kVSmfmacF3216x16x64Fp8Fp8Vop3pMfma}},
    Shape{rocjitsu::IsaFamily::Cdna3,
          32,
          32,
          32,
          2,
          4,
          16,
          true,
          {cdna3::kVSmfmacF3232x32x32Bf8Bf8Vop3pMfma, cdna3::kVSmfmacF3232x32x32Bf8Fp8Vop3pMfma,
           cdna3::kVSmfmacF3232x32x32Fp8Bf8Vop3pMfma, cdna3::kVSmfmacF3232x32x32Fp8Fp8Vop3pMfma}},
    Shape{rocjitsu::IsaFamily::Cdna4,
          16,
          16,
          128,
          4,
          8,
          4,
          true,
          {cdna4::kVSmfmacF3216x16x128Bf8Bf8Vop3pMfma, cdna4::kVSmfmacF3216x16x128Bf8Fp8Vop3pMfma,
           cdna4::kVSmfmacF3216x16x128Fp8Bf8Vop3pMfma, cdna4::kVSmfmacF3216x16x128Fp8Fp8Vop3pMfma}},
    Shape{rocjitsu::IsaFamily::Cdna4,
          32,
          32,
          64,
          4,
          8,
          16,
          true,
          {cdna4::kVSmfmacF3232x32x64Bf8Bf8Vop3pMfma, cdna4::kVSmfmacF3232x32x64Bf8Fp8Vop3pMfma,
           cdna4::kVSmfmacF3232x32x64Fp8Bf8Vop3pMfma, cdna4::kVSmfmacF3232x32x64Fp8Fp8Vop3pMfma}},
};

struct BenchFixture {
  amdgpu::GpuMemory gpu_mem{"smfmac_decoded_bench_mem"};
  amdgpu::L2Cache l2{"smfmac_decoded_bench_l2"};
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  amdgpu::Wavefront *wf = nullptr;
  uint32_t vbase = 0;

  explicit BenchFixture(rocjitsu::IsaFamily arch) {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = mma_test::SGPRS_PER_WF;
    cfg.vgprs_per_wf = mma_test::VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_smfmac_decoded_bench", cfg, &gpu_mem, &l2);
    if (cu) {
      wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
      if (wf) {
        vbase = wf->vgpr_alloc().base;
      }
    }
  }

  void seed(uint32_t off, uint32_t regs, Format fmt, uint32_t seed, rocjitsu::IsaFamily arch) {
    mma_test::SmallGen gen(seed);
    for (uint32_t reg = 0; reg < regs; ++reg) {
      for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
        uint32_t word = 0;
        if (fmt == Format::F16 || fmt == Format::BF16) {
          const auto pack = [&](float value) {
            return fmt == Format::F16 ? util::f32_to_f16(value) : util::f32_to_bf16(value);
          };
          word = pack(gen()) | (static_cast<uint32_t>(pack(gen())) << 16);
        } else {
          const auto pack = [&](float value) {
            if (fmt == Format::FP8) {
              return arch == rocjitsu::IsaFamily::Cdna3 ? util::f32_to_fp8_e4m3_fnuz_rne(value)
                                                        : util::f32_to_fp8_e4m3_rne(value);
            }
            return arch == rocjitsu::IsaFamily::Cdna3 ? util::f32_to_bf8_e5m2_fnuz_rne(value)
                                                      : util::f32_to_bf8_e5m2_rne(value);
          };
          for (uint32_t byte = 0; byte < 4; ++byte) {
            word |= static_cast<uint32_t>(pack(gen())) << (8 * byte);
          }
        }
        cu->write_vgpr(vbase + off + reg, lane, word);
      }
    }
  }

  void seed_accumulator(uint32_t regs, uint32_t seed) {
    mma_test::SmallGen gen(seed);
    for (uint32_t reg = 0; reg < regs; ++reg) {
      for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
        cu->write_vgpr(vbase + D_OFF + reg, lane, std::bit_cast<uint32_t>(gen()));
      }
    }
  }

  void seed_index() {
    // All six legal 2-of-4 selector pairs are used across lanes and nibbles.
    constexpr std::array<uint32_t, 6> pairs{0x4, 0x8, 0xC, 0x9, 0xD, 0xE};
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      uint32_t word = 0;
      for (uint32_t nibble = 0; nibble < 8; ++nibble) {
        word |= pairs[(lane + nibble) % pairs.size()] << (4 * nibble);
      }
      cu->write_vgpr(vbase + INDEX_OFF, lane, word);
    }
  }

  std::vector<uint32_t> snapshot(uint32_t regs) const {
    std::vector<uint32_t> words(static_cast<size_t>(regs) * WF_SIZE);
    for (uint32_t reg = 0; reg < regs; ++reg) {
      for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
        words[static_cast<size_t>(reg) * WF_SIZE + lane] = cu->read_vgpr(vbase + D_OFF + reg, lane);
      }
    }
    return words;
  }

  void restore(const std::vector<uint32_t> &words) {
    for (size_t i = 0; i < words.size(); ++i) {
      cu->write_vgpr(vbase + D_OFF + static_cast<uint32_t>(i / WF_SIZE),
                     static_cast<uint32_t>(i % WF_SIZE), words[i]);
    }
  }
};

std::array<uint32_t, 2> build_words(const Shape &shape, uint16_t opcode) {
  constexpr uint32_t a = 256 + A_OFF, b = 256 + B_OFF, idx = 256 + INDEX_OFF;
  if (shape.arch == rocjitsu::IsaFamily::Cdna3) {
    return cdna3::build_vop3p_mfma(opcode,
                                   {.vdst = D_OFF, .acc_cd = 0, .src0 = a, .src1 = b, .src2 = idx});
  }
  return cdna4::build_vop3p_mfma(opcode,
                                 {.vdst = D_OFF, .acc_cd = 0, .src0 = a, .src1 = b, .src2 = idx});
}

void benchmark_case(const Shape &shape, size_t variant) {
  const Format fmt_a = shape.fp8 ? (variant < 2 ? Format::BF8 : Format::FP8)
                                 : (variant == 0 ? Format::F16 : Format::BF16);
  const Format fmt_b = shape.fp8 ? (variant % 2 == 0 ? Format::BF8 : Format::FP8) : fmt_a;
  const char *fmt_name[] = {"f16", "bf16", "bf8_bf8", "bf8_fp8", "fp8_bf8", "fp8_fp8"};
  const char *suffix = shape.fp8 ? fmt_name[variant + 2] : fmt_name[variant];
  const std::string label = "v_smfmac_f32_" + std::to_string(shape.m) + "x" +
                            std::to_string(shape.n) + "x" + std::to_string(shape.k) + "_" + suffix;
  SCOPED_TRACE(label);

  BenchFixture fx(shape.arch);
  ASSERT_NE(fx.cu, nullptr);
  ASSERT_NE(fx.wf, nullptr);
  const uint32_t seed = 101 + static_cast<uint32_t>(variant) + 17 * shape.k;
  fx.seed(A_OFF, shape.a_regs, fmt_a, seed, shape.arch);
  fx.seed(B_OFF, shape.b_regs, fmt_b, seed + 1, shape.arch);
  fx.seed_index();
  fx.seed_accumulator(shape.d_regs, seed + 2);
  const auto initial = fx.snapshot(shape.d_regs);

  const auto words = build_words(shape, shape.opcodes[variant]);
  auto decoder = Decoder::create(shape.arch);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> instruction(decode_valid(*decoder, words.data()));
  ASSERT_NE(instruction, nullptr);

  bool execution_failed = false;
  const auto run = [&] {
    execution_failed |= !fx.cu->execute_instruction(instruction.get(), *fx.wf).succeeded();
  };

  run();
  ASSERT_NE(fx.snapshot(shape.d_regs), initial);
  for (int i = 0; i < 8; ++i) {
    fx.restore(initial);
    run();
  }
  std::chrono::nanoseconds elapsed{};
  for (int i = 0; i < ITERATIONS; ++i) {
    fx.restore(initial);
    const auto start = Clock::now();
    run();
    elapsed += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
  }
  const double ns = static_cast<double>(elapsed.count()) / ITERATIONS;
  std::printf("%s (%s): %.1f ns/instruction\n", label.c_str(),
              shape.arch == rocjitsu::IsaFamily::Cdna3 ? "gfx942" : "gfx950", ns);
  EXPECT_FALSE(execution_failed) << label;
}

} // namespace

TEST(SmfmacDecodedBenchmark, DecodedF32Forms) {

  for (const auto &shape : SHAPES) {
    const size_t variants = shape.fp8 ? 4 : 2;
    for (size_t variant = 0; variant < variants; ++variant) {
      benchmark_case(shape, variant);
      if (testing::Test::HasFatalFailure()) {
        return;
      }
    }
  }
}
