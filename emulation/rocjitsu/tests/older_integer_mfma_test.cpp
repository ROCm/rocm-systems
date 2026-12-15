// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Older CDNA integer MFMA broadcasts, accumulator banks and whole-wave execution.
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/execution_backend.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <random>

namespace rocjitsu::amdgpu {
namespace {
// The 4x4 batched form distinguishes adjacent-block and full-wave A broadcasts.
TEST(OlderIntegerMfma, BroadcastBanksAndInlineAccumulator) {
  std::array<std::array<std::array<uint32_t, 64>, 40>, 2> input;
  std::minstd_rand random;
  for (auto &bank : input) {
    for (auto &reg : bank) {
      for (auto &word : reg) {
        const auto first_draw = random();
        word = uint32_t(first_draw >> 15) << 16 | uint32_t(random() >> 15);
      }
    }
  }
  for (auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2}) {
    ScopedIsaExecutionBackend backend(arch == rocjitsu::IsaFamily::Cdna1
                                          ? &cdna1::execution_backend()
                                          : &cdna2::execution_backend());
    {
      ComputeUnitCore::Config config{};
      config.arch = arch;
      config.arithmetic = {ArithmeticSemantics::Loose};
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 104;
      config.vgprs_per_wf = 256;
      config.lds_size_kb = 64;
      GpuMemory memory("integer_mfma_memory");
      L2Cache l2("integer_mfma_l2");
      auto cu = ComputeUnitCore::create("integer_mfma", config, &memory, &l2);
      auto *wave = cu->dispatch_wf(0, 0, 104, 256);
      ASSERT_NE(wave, nullptr);
      auto decoder = Decoder::create(arch);
      const auto base = wave->vgpr_alloc().base;
      for (uint8_t destination : {16, 32}) {
        for (bool inline_c : {false, true}) {
          for (uint64_t exec_mask : {~0ULL, 0x800000010000000bULL, 0ULL}) {
            wave->set_exec(exec_mask);
            // gfx908 ignores FP16_OVFL; gfx90a saturates the final sum.
            wave->set_mode_raw(Wavefront::FP16_OVFL_BIT);
            wave->set_vcc_raw(0x123456789abcdef0ULL);
            wave->write_scc(true);
            for (unsigned bank = 0; bank < 2; ++bank) {
              for (unsigned reg = 0; reg < 40; ++reg) {
                for (unsigned lane = 0; lane < 64; ++lane) {
                  cu->write_vgpr(base + 256 * bank + reg, lane, input[bank][reg][lane]);
                }
              }
            }
            // Source encoding193 is inline -1, whose value also equals the old sentinel.
            const auto words =
                arch == rocjitsu::IsaFamily::Cdna1
                    ? cdna1::build_vop3p_mfma(cdna1::kVMfmaI324x4x4i8Vop3pMfma,
                                              {.vdst = destination,
                                               .cbsz = 2,
                                               .abid = 1,
                                               .src0 = 256,
                                               .src1 = 264,
                                               .src2 = uint16_t(inline_c ? 193 : 272),
                                               .blgp = 4})
                    : cdna2::build_vop3p_mfma(cdna2::kVMfmaI324x4x4i8Vop3pMfma,
                                              {.vdst = destination,
                                               .cbsz = 2,
                                               .abid = 1,
                                               .acc_cd = 1,
                                               .src0 = 256,
                                               .src1 = 264,
                                               .src2 = uint16_t(inline_c ? 193 : 272),
                                               .blgp = 4});
            auto decoded = decoder->decode_window(words);
            ASSERT_TRUE(decoded.succeeded());
            const auto diagnostics = cu->isa_diagnostic_count();
            ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wave).succeeded());
            EXPECT_EQ(cu->isa_diagnostic_count(), diagnostics);
            auto expected = input;
            for (unsigned batch = 0; batch < 16; ++batch) {
              for (unsigned row = 0; row < 4; ++row) {
                for (unsigned col = 0; col < 4; ++col) {
                  const unsigned a_lane = arch == rocjitsu::IsaFamily::Cdna2
                                              ? batch / 4 * 16 + 4 + row
                                              : (batch * 4 + row) % 16 + 16;
                  const unsigned b_lane = (batch * 4 + col) % 16;
                  const unsigned output_lane = batch * 4 + col;
                  int64_t sum = inline_c ? -1 : int32_t(input[1][16 + row][output_lane]);
                  for (unsigned k = 0; k < 4; ++k) {
                    auto byte = [](uint32_t word, unsigned i) {
                      return int(((word >> (8 * i)) & 0xffU) ^ 0x80U) - 0x80;
                    };
                    sum += byte(input[0][0][a_lane], k) * byte(input[0][8][b_lane], k);
                  }
                  if (arch == rocjitsu::IsaFamily::Cdna2) {
                    sum = std::clamp<int64_t>(sum, INT32_MIN, INT32_MAX);
                  }
                  expected[1][destination + row][output_lane] = uint32_t(sum);
                }
              }
            }
            for (unsigned bank = 0; bank < 2; ++bank) {
              for (unsigned reg = 0; reg < 40; ++reg) {
                for (unsigned lane = 0; lane < 64; ++lane) {
                  ASSERT_EQ(cu->read_vgpr(base + 256 * bank + reg, lane), expected[bank][reg][lane])
                      << arch << ',' << bank << ',' << reg << ',' << lane;
                }
              }
            }
            EXPECT_EQ(wave->exec(), exec_mask);
            EXPECT_EQ(wave->vcc(), 0x123456789abcdef0ULL);
            EXPECT_TRUE(wave->read_scc());
          }
        }
      }
    }
  }
}
// MI210 (gfx90a) under MODE.FP16_OVFL=1: C = 0x7fffffe0 and A = B = 0x7f7f7f7f
// give 0x7fffffff for every signed-byte form except 32x32x4_2b, which that capture
// lacks; its row is inferred from the shared final-sum model, which MI210 probes with
// other near-limit inputs match. Without FP16_OVFL, and on gfx908 (no capture), the
// sum wraps.
TEST(OlderIntegerMfma, OverflowModeSaturatesOnGfx90aHardwareWitness) {
  struct Form {
    uint16_t cdna1_opcode, cdna2_opcode;
    unsigned outputs;
    uint32_t wrapped;
  };
  constexpr Form forms[] = {
      {cdna1::kVMfmaI3232x32x4i8Vop3pMfma, cdna2::kVMfmaI3232x32x4i8Vop3pMfma, 32, 0x8000fbe4u},
      {cdna1::kVMfmaI3216x16x4i8Vop3pMfma, cdna2::kVMfmaI3216x16x4i8Vop3pMfma, 16, 0x8000fbe4u},
      {cdna1::kVMfmaI324x4x4i8Vop3pMfma, cdna2::kVMfmaI324x4x4i8Vop3pMfma, 4, 0x8000fbe4u},
      {cdna1::kVMfmaI3232x32x8i8Vop3pMfma, cdna2::kVMfmaI3232x32x8i8Vop3pMfma, 16, 0x8001f7e8u},
      {cdna1::kVMfmaI3216x16x16i8Vop3pMfma, cdna2::kVMfmaI3216x16x16i8Vop3pMfma, 4, 0x8003eff0u},
  };
  for (auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2}) {
    const bool cdna2 = arch == rocjitsu::IsaFamily::Cdna2;
    ScopedIsaExecutionBackend backend(cdna2 ? &cdna2::execution_backend()
                                            : &cdna1::execution_backend());
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.arithmetic = {ArithmeticSemantics::BitExactStrict};
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 104;
    config.vgprs_per_wf = 256;
    config.lds_size_kb = 64;
    GpuMemory memory("integer_mfma_ovfl_memory");
    L2Cache l2("integer_mfma_ovfl_l2");
    auto cu = ComputeUnitCore::create("integer_mfma_ovfl", config, &memory, &l2);
    auto *wave = cu->dispatch_wf(0, 0, 104, 256);
    ASSERT_NE(wave, nullptr);
    wave->set_exec(~0ULL);
    auto decoder = Decoder::create(arch);
    const auto base = wave->vgpr_alloc().base;
    for (const Form form : forms) {
      for (bool overflow_mode : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << arch << " outputs=" << form.outputs << " FP16_OVFL=" << overflow_mode);
        wave->set_mode_raw(overflow_mode ? Wavefront::FP16_OVFL_BIT : 0);
        // ArchVGPR v0 holds A and B; C/D is v[32:63] (gfx908 places D in AccVGPRs).
        for (unsigned lane = 0; lane < 64; ++lane) {
          cu->write_vgpr(base, lane, 0x7f7f7f7fu);
          for (unsigned reg = 0; reg < form.outputs; ++reg) {
            cu->write_vgpr(base + 32 + reg, lane, 0x7fffffe0u);
            cu->write_vgpr(base + 256 + 32 + reg, lane, 0x7fffffe0u);
          }
        }
        const auto words =
            cdna2 ? cdna2::build_vop3p_mfma(form.cdna2_opcode,
                                            {.vdst = 32, .src0 = 256, .src1 = 256, .src2 = 288})
                  : cdna1::build_vop3p_mfma(form.cdna1_opcode,
                                            {.vdst = 32, .src0 = 256, .src1 = 256, .src2 = 288});
        auto decoded = decoder->decode_window(words);
        ASSERT_TRUE(decoded.succeeded());
        ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wave).succeeded());
        const uint32_t expected = cdna2 && overflow_mode ? 0x7fffffffu : form.wrapped;
        for (unsigned reg = 0; reg < form.outputs; ++reg) {
          for (unsigned lane = 0; lane < 64; ++lane) {
            ASSERT_EQ(cu->read_vgpr(base + (cdna2 ? 0 : 256) + 32 + reg, lane), expected)
                << "reg " << reg << " lane " << lane;
          }
        }
      }
    }
  }
}
// MI210 (gfx90a) saturates after every 4-element K pass under MODE.FP16_OVFL=1. With
// A = 0x7f7f7f7f, B = 0x7f7f7f7f in lanes 0..31 and 0x81818181 in lanes 32..63 and
// C = 0x7ffffc17 the exact sum is C, but hardware returns 0x7fff03fb (32x32x8) and
// 0x7ffe07f7 (16x16x16): the first pass clamps to 0x7fffffff.
TEST(OlderIntegerMfma, OverflowModeSaturatesEachPassOnGfx90aHardwareWitness) {
  struct Form {
    uint16_t opcode;
    unsigned outputs;
    uint32_t saturated;
  };
  constexpr Form forms[] = {
      {cdna2::kVMfmaI3232x32x8i8Vop3pMfma, 16, 0x7fff03fbu},
      {cdna2::kVMfmaI3216x16x16i8Vop3pMfma, 4, 0x7ffe07f7u},
  };
  ScopedIsaExecutionBackend backend(&cdna2::execution_backend());
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Cdna2;
  config.arithmetic = {ArithmeticSemantics::BitExactStrict};
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 104;
  config.vgprs_per_wf = 256;
  config.lds_size_kb = 64;
  GpuMemory memory("integer_mfma_pass_memory");
  L2Cache l2("integer_mfma_pass_l2");
  auto cu = ComputeUnitCore::create("integer_mfma_pass", config, &memory, &l2);
  auto *wave = cu->dispatch_wf(0, 0, 104, 256);
  ASSERT_NE(wave, nullptr);
  wave->set_exec(~0ULL);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna2);
  const auto base = wave->vgpr_alloc().base;
  for (const Form form : forms) {
    for (bool overflow_mode : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "outputs=" << form.outputs << " FP16_OVFL=" << overflow_mode);
      wave->set_mode_raw(overflow_mode ? Wavefront::FP16_OVFL_BIT : 0);
      for (unsigned lane = 0; lane < 64; ++lane) {
        cu->write_vgpr(base, lane, 0x7f7f7f7fu);
        cu->write_vgpr(base + 1, lane, lane < 32 ? 0x7f7f7f7fu : 0x81818181u);
        for (unsigned reg = 0; reg < form.outputs; ++reg) {
          cu->write_vgpr(base + 32 + reg, lane, 0x7ffffc17u);
        }
      }
      const auto words =
          cdna2::build_vop3p_mfma(form.opcode, {.vdst = 32, .src0 = 256, .src1 = 257, .src2 = 288});
      auto decoded = decoder->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wave).succeeded());
      const uint32_t expected = overflow_mode ? form.saturated : 0x7ffffc17u;
      for (unsigned reg = 0; reg < form.outputs; ++reg) {
        for (unsigned lane = 0; lane < 64; ++lane) {
          ASSERT_EQ(cu->read_vgpr(base + 32 + reg, lane), expected)
              << "reg " << reg << " lane " << lane;
        }
      }
    }
  }
}
} // namespace
} // namespace rocjitsu::amdgpu
