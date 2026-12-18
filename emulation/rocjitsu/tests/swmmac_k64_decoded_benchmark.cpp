// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file swmmac_k64_decoded_benchmark.cpp
/// @brief Decoded gfx1250 K=64 F16/BF16 sparse WMMA timings. Accumulators reset outside the timed
/// interval.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "mma_test_util.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/data_types.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

using namespace rocjitsu;
using Clock = std::chrono::steady_clock;

constexpr uint32_t WF_SIZE = mma_test::WMMA_WF_SIZE;
constexpr uint32_t A_OFF = 0;
constexpr uint32_t B_OFF = 32;
constexpr uint32_t ACC_OFF = 64;
constexpr uint32_t INDEX_OFF = 96;

enum class Format { F16, BF16, F32 };

struct BenchCase {
  uint16_t opcode;
  const char *label;
  Format input;
  Format accumulator;
  uint32_t accumulator_regs;
  uint32_t output_regs;
  uint32_t seed;
};

constexpr std::array BENCH_CASES{
    BenchCase{cdna5::kVSwmmacF3216x16x64F16Vop3p, "v_swmmac_f32_16x16x64_f16", Format::F16,
              Format::F32, 8, 8, 101},
    BenchCase{cdna5::kVSwmmacF3216x16x64Bf16Vop3p, "v_swmmac_f32_16x16x64_bf16", Format::BF16,
              Format::F32, 8, 8, 111},
    BenchCase{cdna5::kVSwmmacF1616x16x64F16Vop3p, "v_swmmac_f16_16x16x64_f16", Format::F16,
              Format::F16, 4, 4, 121},
    BenchCase{cdna5::kVSwmmacBf1616x16x64Bf16Vop3p, "v_swmmac_bf16_16x16x64_bf16", Format::BF16,
              Format::BF16, 4, 4, 131},
    // BF16F32 reads eight F32 C registers but writes four packed-BF16 D
    // registers. Keep those two widths distinct in both reset and comparison.
    BenchCase{cdna5::kVSwmmacBf16f3216x16x64Bf16Vop3p, "v_swmmac_bf16f32_16x16x64_bf16",
              Format::BF16, Format::F32, 8, 4, 141},
};

struct BenchFixture {
  amdgpu::GpuMemory gpu_mem{"swmmac_k64_bench_mem"};
  amdgpu::L2Cache l2{"swmmac_k64_bench_l2"};
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  amdgpu::Wavefront *wf = nullptr;
  uint32_t vbase = 0;

  BenchFixture() {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Cdna5;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = mma_test::SGPRS_PER_WF;
    cfg.vgprs_per_wf = mma_test::VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_swmmac_k64_bench", cfg, &gpu_mem, &l2);
    if (!cu) {
      return;
    }
    wf = cu->dispatch_wf(0, 0, mma_test::SGPRS_PER_WF, mma_test::VGPRS_PER_WF);
    if (wf) {
      vbase = wf->vgpr_alloc().base;
    }
  }

  void seed(uint32_t off, uint32_t regs, Format fmt, uint32_t seed) {
    mma_test::SmallGen gen(seed);
    for (uint32_t reg = 0; reg < regs; ++reg) {
      for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
        uint32_t word = 0;
        if (fmt == Format::F32) {
          word = std::bit_cast<uint32_t>(gen());
        } else {
          const auto pack = [&](float value) {
            return fmt == Format::F16 ? util::f32_to_f16(value) : util::f32_to_bf16(value);
          };
          word = pack(gen()) | (static_cast<uint32_t>(pack(gen())) << 16);
        }
        cu->write_vgpr(vbase + off + reg, lane, word);
      }
    }
  }

  void fill(uint32_t off, uint32_t regs, uint32_t word) {
    for (uint32_t reg = 0; reg < regs; ++reg) {
      for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
        cu->write_vgpr(vbase + off + reg, lane, word);
      }
    }
  }

  std::vector<uint32_t> snapshot(uint32_t off, uint32_t regs) const {
    std::vector<uint32_t> words(static_cast<size_t>(regs) * WF_SIZE);
    for (uint32_t reg = 0; reg < regs; ++reg) {
      for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
        words[static_cast<size_t>(reg) * WF_SIZE + lane] = cu->read_vgpr(vbase + off + reg, lane);
      }
    }
    return words;
  }
};

void benchmark_case(const BenchCase &test) {
  BenchFixture fx;
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  ASSERT_NE(fx.cu, nullptr);
  ASSERT_NE(fx.wf, nullptr);

  fx.seed(A_OFF, 8, test.input, test.seed);
  fx.seed(B_OFF, 16, test.input, test.seed + 1);
  fx.fill(INDEX_OFF, 1, 0xE4E4E4E4u); // alternating legal (0,1)/(2,3) 2:4 pairs

  const auto words = cdna5::build_vop3p(
      test.opcode,
      {.vdst = ACC_OFF, .src0 = 256 + A_OFF, .src1 = 256 + B_OFF, .src2 = 256 + INDEX_OFF});
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> instruction(decode_valid(*decoder, words.data()));
  ASSERT_NE(instruction, nullptr);

  auto reset_accumulator = [&] {
    fx.seed(ACC_OFF, test.accumulator_regs, test.accumulator, test.seed + 2);
  };
  bool execution_failed = false;
  auto run = [&] {
    execution_failed |= !fx.cu->execute_instruction(instruction.get(), *fx.wf).succeeded();
  };

  reset_accumulator();
  const auto result_before = fx.snapshot(ACC_OFF, test.output_regs);
  const auto upper_offset = ACC_OFF + test.output_regs;
  const auto upper_regs = test.accumulator_regs - test.output_regs;
  const auto upper_before = fx.snapshot(upper_offset, upper_regs);
  run();
  EXPECT_NE(fx.snapshot(ACC_OFF, test.output_regs), result_before);
  EXPECT_EQ(fx.snapshot(upper_offset, upper_regs), upper_before);
  for (int i = 0; i < 25; ++i) {
    reset_accumulator();
    run();
  }
  std::chrono::nanoseconds elapsed{};
  for (int i = 0; i < mma_test::BENCH_ITERATIONS; ++i) {
    reset_accumulator();
    const auto start = Clock::now();
    run();
    elapsed += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
  }
  const double ns = static_cast<double>(elapsed.count()) / mma_test::BENCH_ITERATIONS;
  std::printf("%s: %.1f ns/instruction\n", test.label, ns);
  EXPECT_FALSE(execution_failed);
}

} // namespace

TEST(SwmmacK64DecodedBenchmark, DecodedF16Bf16Forms) {

  for (const auto &test : BENCH_CASES) {
    SCOPED_TRACE(test.label);
    benchmark_case(test);
    if (testing::Test::HasFatalFailure()) {
      return;
    }
  }
}
