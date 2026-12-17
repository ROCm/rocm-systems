// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Decoded matrix microbenchmarks include operand routing and VGPR access.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "float_format_reference.h"
#include "mma_test_util.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/mma_exec.h"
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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace rocjitsu;
using Clock = std::chrono::steady_clock;

// Shared with the MFMA benchmark via mma_test_util.h (single source of truth).
constexpr uint32_t WF_SIZE = mma_test::WMMA_WF_SIZE;
constexpr uint32_t SGPRS_PER_WF = mma_test::SGPRS_PER_WF;
constexpr uint32_t VGPRS_PER_WF = mma_test::VGPRS_PER_WF;
constexpr int ITERATIONS = mma_test::BENCH_ITERATIONS;

// VGPR layout: A inputs at s0, B inputs at s1, accumulator/output at S2, sparse
// metadata at INDEX. The 32-register spacing clears the per-operand footprint of
// every shape benchmarked here.
constexpr uint32_t S0_OFF = 0;
constexpr uint32_t S1_OFF = 32;
constexpr uint32_t S2_OFF = 64;
constexpr uint32_t INDEX_OFF = 96;
constexpr uint32_t OUT_REGS = 8;

struct BenchFixture {
  amdgpu::GpuMemory gpu_mem;
  amdgpu::L2Cache l2;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  amdgpu::Wavefront *wf = nullptr;
  uint32_t vbase = 0;

  BenchFixture() : gpu_mem("wmma_decoded_bench_mem"), l2("wmma_decoded_bench_l2") {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Cdna5;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = SGPRS_PER_WF;
    cfg.vgprs_per_wf = VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_wmma_decoded", cfg, &gpu_mem, &l2);
    if (!cu) {
      return;
    }
    wf = cu->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
    if (wf) {
      vbase = wf->vgpr_alloc().base;
    }
  }

  // Pack `regs` words of small floats (bit_width 16/32 per element) into the
  // VGPR range [vbase+off ..). Both modes read the same bytes, so the exact WMMA
  // lane layout is irrelevant to the A/B comparison.
  template <typename Gen> void seed(uint32_t off, uint32_t regs, uint32_t bit_width, Gen gen) {
    for (uint32_t reg = 0; reg < regs; ++reg) {
      for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
        uint32_t word = 0;
        if (bit_width == 32) {
          word = std::bit_cast<uint32_t>(gen());
        } else { // 16-bit f16
          uint16_t lo = util::f32_to_f16(gen());
          uint16_t hi = util::f32_to_f16(gen());
          word = lo | (static_cast<uint32_t>(hi) << 16);
        }
        cu->write_vgpr(vbase + off + reg, lane, word);
      }
    }
  }

  // Pack `regs` words of small bf16 values into the VGPR range.
  template <typename Gen> void seed_bf16(uint32_t off, uint32_t regs, Gen gen) {
    for (uint32_t reg = 0; reg < regs; ++reg) {
      for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
        uint16_t lo = util::f32_to_bf16(gen());
        uint16_t hi = util::f32_to_bf16(gen());
        cu->write_vgpr(vbase + off + reg, lane, lo | (static_cast<uint32_t>(hi) << 16));
      }
    }
  }

  // Pack `regs` words of small fp8 (e4m3) codes into the VGPR range. Both modes
  // read the same bytes, so the codes are equally valid for the bf8 paths.
  template <typename Gen> void seed_f8(uint32_t off, uint32_t regs, Gen gen) {
    for (uint32_t reg = 0; reg < regs; ++reg) {
      for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
        uint32_t word = 0;
        for (uint32_t byte = 0; byte < 4; ++byte) {
          word |= static_cast<uint32_t>(util::f32_to_fp8_e4m3(gen())) << (byte * 8);
        }
        cu->write_vgpr(vbase + off + reg, lane, word);
      }
    }
  }

  template <typename Gen> void seed_i8(uint32_t off, uint32_t regs, Gen gen) {
    for (uint32_t reg = 0; reg < regs; ++reg) {
      for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
        uint32_t word = 0;
        for (uint32_t byte = 0; byte < 4; ++byte) {
          word |= (static_cast<uint32_t>(static_cast<uint8_t>(gen())) << (byte * 8));
        }
        cu->write_vgpr(vbase + off + reg, lane, word);
      }
    }
  }

  void seed_words(uint32_t off, uint32_t regs, uint32_t value) {
    for (uint32_t reg = 0; reg < regs; ++reg) {
      for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
        cu->write_vgpr(vbase + off + reg, lane, value);
      }
    }
  }
};

// Time a decoded matrix instruction after warming the execution path.
void bench(const char *label, const std::function<void()> &run, double macs) {
  for (int i = 0; i < 25; ++i) {
    run();
  }
  const auto start = Clock::now();
  for (int i = 0; i < ITERATIONS; ++i) {
    run();
  }
  const double ns =
      std::chrono::duration<double, std::nano>(Clock::now() - start).count() / ITERATIONS;
  std::printf("%s: %.1f ns/instruction, %.2f GMAC/s\n", label, ns, macs / ns);
}

} // namespace

// Mixed BF16/F32 WMMA includes decode dispatch and register access.
TEST(WmmaDecodedBenchmark, DecodedBf16F32_16x16x32_bf16) {
  BenchFixture fx;
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  constexpr uint32_t M = 16, N = 16, K = 32;
  fx.seed_bf16(S0_OFF, 8, mma_test::SmallGen(68));
  fx.seed_bf16(S1_OFF, 8, mma_test::SmallGen(69));
  fx.seed(INDEX_OFF, 8, /*bit_width=*/32, mma_test::SmallGen(70));

  const auto words = cdna5::build_vop3p(
      cdna5::kVWmmaBf16f3216x16x32Bf16Vop3p,
      {.vdst = S2_OFF, .src0 = 256 + S0_OFF, .src1 = 256 + S1_OFF, .src2 = 256 + INDEX_OFF});
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);
  ASSERT_EQ(std::string_view(inst->mnemonic()), "v_wmma_bf16f32_16x16x32_bf16");
  ASSERT_TRUE(fx.cu->execute_instruction(inst.get(), *fx.wf).succeeded());
  bool execution_failed = false;
  auto run = [&] {
    execution_failed |= !fx.cu->execute_instruction(inst.get(), *fx.wf).succeeded();
  };
  bench("decoded v_wmma_bf16f32_16x16x32_bf16", run, double(M) * N * K);
  ASSERT_FALSE(execution_failed);
}

TEST(WmmaDecodedBenchmark, DecodedScaleF32_16x16x128_fp4) {
  BenchFixture fx;
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  constexpr uint32_t M = 16, N = 16, K = 128;
  const uint32_t fp4_one = util::f32_to_fp4_e2m1_rne(1.0f);
  const uint32_t packed_fp4_one = fp4_one * 0x11111111u;
  fx.seed_words(S0_OFF, 8, packed_fp4_one);
  fx.seed_words(S1_OFF, 8, packed_fp4_one);
  fx.seed_words(S2_OFF, OUT_REGS, 0);

  constexpr auto prefix = cdna5::build_vop3p(0x35, {.src0 = 128, .src1 = 128, .src2 = 256});
  auto matrix = cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128F8f6f4Vop3p, {.vdst = S2_OFF,
                                                                          .opsel = 4,
                                                                          .src0 = 256 + S0_OFF,
                                                                          .src1 = 256 + S1_OFF,
                                                                          .src2 = 128,
                                                                          .opsel_hi = 0});
  matrix[0] |= 1u << 14;
  const std::array<uint32_t, 4> words = {prefix[0], prefix[1], matrix[0], matrix[1]};
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);
  auto run = [&] { (void)fx.cu->execute_instruction(inst.get(), *fx.wf); };
  bench("decoded v_wmma_scale_f32_16x16x128_fp4_fp4", run, double(M) * N * K);
}

TEST(WmmaDecodedBenchmark, DecodedScaleF32_32x16x128_fp4) {
  BenchFixture fx;
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  constexpr uint32_t M = 32, N = 16, K = 128;
  constexpr uint32_t kM32OutRegs = 16;
  const uint32_t fp4_one = util::f32_to_fp4_e2m1_rne(1.0f);
  const uint32_t packed_fp4_one = fp4_one * 0x11111111u;
  fx.seed_words(S0_OFF, 16, packed_fp4_one);
  fx.seed_words(S1_OFF, 8, packed_fp4_one);
  fx.seed_words(S2_OFF, kM32OutRegs, 0);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  for (const auto &[prefix_op, label] : std::array<std::pair<uint16_t, const char *>, 2>{
           {{0x35, "decoded v_wmma_scale_f32_32x16x128_fp4"},
            {0x3a, "decoded v_wmma_scale16_f32_32x16x128_fp4"}}}) {
    const auto prefix = cdna5::build_vop3p(prefix_op, {.src0 = 128, .src1 = 128, .src2 = 256});
    auto matrix = cdna5::build_vop3p(
        cdna5::kVWmmaF3232x16x128F4Vop3p,
        {.vdst = S2_OFF, .src0 = 256 + S0_OFF, .src1 = 256 + S1_OFF, .src2 = 128, .opsel_hi = 3});
    matrix[0] |= 1u << 14;
    const std::array<uint32_t, 4> words = {prefix[0], prefix[1], matrix[0], matrix[1]};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    auto run = [&] { (void)fx.cu->execute_instruction(inst.get(), *fx.wf); };
    bench(label, run, double(M) * N * K);
  }
}
