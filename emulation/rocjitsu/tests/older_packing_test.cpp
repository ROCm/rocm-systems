// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Decoded older-profile byte/halfword packing: inherited arithmetic, guest
// controls, zero-extension/halfword preservation, aliases and masked stores.

#include "arith_policy_test_util.h"
#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/operand_adapters.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/execution_backend.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <random>

namespace rocjitsu::amdgpu {
namespace {
enum class Packing { Halves, Byte, Accumulate, Saturate };

// Return packed bits under guest controls, preserving unselected bytes of C.
uint32_t reference(Packing operation, uint32_t a, uint32_t b, uint32_t c, const Wavefront &wave,
                   unsigned absolute, unsigned negate, bool clamp = false) {
  if (operation == Packing::Saturate) {
    return uint32_t(std::clamp(int(int16_t(a)), 0, 255)) |
           (uint32_t(std::clamp(int(int16_t(a >> 16)), 0, 255)) << 8);
  }
  if (operation == Packing::Halves) {
    const auto prepare = [&](uint32_t raw, int source) {
      raw &= 0xffff;
      if (absolute & (1U << source)) {
        raw &= 0x7fff;
      }
      if (negate & (1U << source)) {
        raw ^= 0x8000;
      }
      if (!(wave.fp_denorm_mode_f16_f64() & 1) && (raw & 0x7fff) < 0x400) {
        raw &= 0x8000;
      }
      if (wave.ieee_mode() && (raw & 0x7fff) > 0x7c00) {
        raw |= 0x200;
      }
      // RDNA CLAMP: [0,1]; pre-gfx12 NaNs survive only with DX10_CLAMP clear.
      if (clamp) {
        if ((raw & 0x7fff) > 0x7c00) {
          return wave.dx10_clamp() ? 0u : raw;
        }
        return (raw & 0x8000) ? 0u : std::min(raw, 0x3c00u);
      }
      return raw;
    };
    return prepare(a, 0) | (prepare(b, 1) << 16);
  }
  // PKACCUM ignores modifiers and guest rounding/input flushing.
  if (operation == Packing::Byte) {
    if (absolute & 1) {
      a &= 0x7fffffff;
    }
    if (negate & 1) {
      a ^= 0x80000000;
    }
    if (!(wave.fp_denorm_mode_f32() & 1) && (a & 0x7fffffff) < 0x800000) {
      a &= 0x80000000;
    }
  }
  const float input = std::bit_cast<float>(a);
  double value = input != input ? 0 : std::clamp(double(input), 0.0, 255.0);
  switch (operation == Packing::Accumulate ? 3 : wave.fp_round_mode_f32()) {
  case 0:
    // The default host rounding mode supplies guest RNE for this reference.
    value = std::nearbyint(value);
    break;
  case 1:
    value = std::ceil(value);
    break;
  case 2:
    value = std::floor(value);
    break;
  default:
    break;
  }
  const uint32_t shift = (b & 3) * 8;
  return (c & ~(0xffU << shift)) | (uint32_t(value) << shift);
}

// Check all older packing forms against the inherited models and write footprints.
TEST(OlderPacking, Arithmetic) {
  struct Family {
    rocjitsu::IsaFamily arch;
    const IsaExecutionBackend *backend;
    // Halfword packing, byte packing, byte accumulation, and saturating narrowing.
    std::array<int, 4> vop3;
    uint16_t vop1;
  };
  const Family families[] = {
      {rocjitsu::IsaFamily::Cdna1,
       &cdna1::execution_backend(),
       {cdna1::kVPackB32F16Vop3, cdna1::kVCvtPkU8F32Vop3, cdna1::kVCvtPkaccumU8F32Vop3,
        cdna1::kVSatPkU8I16Vop3},
       cdna1::kVSatPkU8I16Vop1},
      {rocjitsu::IsaFamily::Cdna2,
       &cdna2::execution_backend(),
       {cdna2::kVPackB32F16Vop3, cdna2::kVCvtPkU8F32Vop3, cdna2::kVCvtPkaccumU8F32Vop3,
        cdna2::kVSatPkU8I16Vop3},
       cdna2::kVSatPkU8I16Vop1},
      {rocjitsu::IsaFamily::Rdna1,
       &rdna1::execution_backend(),
       {rdna1::kVPackB32F16Vop3, rdna1::kVCvtPkU8F32Vop3, -1, rdna1::kVSatPkU8I16Vop3},
       rdna1::kVSatPkU8I16Vop1},
      {rocjitsu::IsaFamily::Rdna2,
       &rdna2::execution_backend(),
       {rdna2::kVPackB32F16Vop3, rdna2::kVCvtPkU8F32Vop3, -1, rdna2::kVSatPkU8I16Vop3},
       rdna2::kVSatPkU8I16Vop1},
      {rocjitsu::IsaFamily::Rdna3_5,
       &rdna3_5::execution_backend(),
       {rdna3_5::kVPackB32F16Vop3, rdna3_5::kVCvtPkU8F32Vop3, -1, rdna3_5::kVSatPkU8I16Vop3},
       rdna3_5::kVSatPkU8I16Vop1},
  };
  enum class Form {
    Vop3,
    Vop1,
    HighHalf,
    E32HighHalf,
    HighRegister,
    E32HighRegister,
    ScalarSource,
    Sdwa,
    Dpp,
    SuppressedDpp,
    Vop3Dpp,
    Vop3HighHalfDpp
  };
  struct Scenario {
    Form form = Form::Vop3;
    uint32_t mode = 0xf0;
    unsigned absolute = 0, negate = 0, omod = 0;
    bool clamp = false;
  };
  const Scenario scenarios[] = {
      {},
      {.mode = 0xf1},
      {.mode = 0xf2},
      {.mode = 0xf3},
      {.mode = 0xc1},
      {.mode = 0x2f0},
      {.mode = 0},
      {.absolute = 1, .negate = 2},
      {.absolute = 2, .negate = 1, .omod = 3, .clamp = true},
      {Form::Vop1},
      {Form::HighHalf},
      {Form::E32HighHalf},
      {Form::HighRegister},
      {Form::E32HighRegister},
      {Form::ScalarSource},
      {Form::Sdwa},
      {Form::Dpp},
      {Form::SuppressedDpp},
      {Form::Vop3Dpp},
      {Form::Vop3HighHalfDpp},
  };
  constexpr uint32_t special[] = {0x7fc12345, 0x7f800000, 0xff800000, 0x80000000,
                                  0x3fc00000, 0x40200000, 0x3f000000, 0xbf000000,
                                  0x437f8000, 0x43800000, 1,          0x80000001,
                                  0x40400000, 0xc0400000, 0x7f800001, 0};
  constexpr uint32_t halves[] = {0x7e12, 0x7c00, 0xfc00, 0x8000, 0x0001, 0x8001, 0x3c00, 0xbc00,
                                 0x3801, 0xb801, 0x3bff, 0xbbff, 0x0400, 0x03ff, 0x7c01, 0};
  constexpr uint32_t integers[] = {0xffff0001, 0x0001ffff, 0x00ff0100, 0x010000ff,
                                   0x80007fff, 0x7fff8000, 0x00000000, 0xffffffff,
                                   0x007f0080, 0x00fe00ff, 0x01000101, 0xffff8000,
                                   0x8000ffff, 0x7fff0000, 0x00007fff, 0x11223344};
  for (const auto &family : families) {
    ScopedIsaExecutionBackend backend(family.backend);
    const bool cdna =
        family.arch == rocjitsu::IsaFamily::Cdna1 || family.arch == rocjitsu::IsaFamily::Cdna2;
    const bool gfx10 =
        family.arch == rocjitsu::IsaFamily::Rdna1 || family.arch == rocjitsu::IsaFamily::Rdna2;
    for (int lanes : {32, 64}) {
      if (cdna && lanes != 64) {
        continue;
      }
      for (auto semantics :
           {ArithmeticSemantics::BitExactNanFpStatus, ArithmeticSemantics::Loose}) {
        if (cdna && semantics != ArithmeticSemantics::Loose) {
          continue;
        }
        ComputeUnitCore::Config config{};
        config.arch = family.arch;
        config.arithmetic = capture_test_policy(semantics);
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 104;
        config.vgprs_per_wf = 144;
        config.lds_size_kb = 64;
        GpuMemory memory("packing_memory");
        L2Cache cache("packing_cache");
        cache.set_backing_memory(&memory);
        std::unique_ptr<ComputeUnitCore> cu;
        ASSERT_NO_FATAL_FAILURE(
            rocjitsu::test::initialize_compute_unit(cu, "packing", config, &memory, &cache));
        auto *wave = cu->dispatch_wf(0, 0, 104, 144, lanes);
        ASSERT_NE(wave, nullptr);
        auto decoder = Decoder::create(family.arch);
        const auto base = wave->vgpr_alloc().base;
        std::minstd_rand random;
        // Sequence high-bit draws to specify words independently of evaluation order.
        const auto random_word = [&] {
          const uint32_t high = uint32_t(random() >> 15);
          return (high << 16) | uint32_t(random() >> 15);
        };
        std::array<std::array<uint32_t, 64>, 3> raw{};
        for (auto &operand : raw) {
          for (int lane = 0; lane < lanes; ++lane) {
            operand[lane] = random_word();
          }
        }
        for (Packing operation :
             {Packing::Halves, Packing::Byte, Packing::Accumulate, Packing::Saturate}) {
          if (family.vop3[int(operation)] < 0) {
            continue;
          }
          const bool sat = operation == Packing::Saturate;
          auto input = raw;
          for (int lane = 0; lane < 16; ++lane) {
            input[0][lane] = sat ? integers[lane]
                             : operation == Packing::Halves
                                 ? halves[lane] | (halves[15 - lane] << 16)
                                 : special[lane];
            input[1][lane] = operation == Packing::Halves ? halves[15 - lane] | (halves[lane] << 16)
                                                          : 0xa5a50000U | uint32_t(lane);
            input[2][lane] = 0x11223344U ^ (uint32_t(lane) << 8);
          }
          for (const auto &sample : scenarios) {
            const bool sdwa = sample.form == Form::Sdwa;
            const bool vop3_dpp =
                sample.form == Form::Vop3Dpp || sample.form == Form::Vop3HighHalfDpp;
            const bool dpp =
                sample.form == Form::Dpp || sample.form == Form::SuppressedDpp || vop3_dpp;
            const bool e32_high = sample.form == Form::E32HighHalf;
            const bool high = sample.form == Form::HighHalf || sample.form == Form::Vop3HighHalfDpp;
            const bool e32_high_register = sample.form == Form::E32HighRegister;
            const bool vop3 = sample.form != Form::Vop1 && !sdwa && !(dpp && !vop3_dpp) &&
                              !e32_high && !e32_high_register;
            if ((vop3_dpp && family.arch != rocjitsu::IsaFamily::Rdna3_5) || (!sat && !vop3) ||
                (high && operation != Packing::Halves && !sat) ||
                (e32_high && family.arch != rocjitsu::IsaFamily::Rdna3_5) ||
                ((sdwa || e32_high_register) && family.arch == rocjitsu::IsaFamily::Rdna3_5)) {
              continue;
            }
            const bool sgpr = sample.form == Form::ScalarSource;
            const uint32_t first = sample.form == Form::HighRegister || e32_high_register ? 128 : 0;
            for (int aliasing_offset : {0, 1, 2, 3}) {
              SCOPED_TRACE(::testing::Message()
                           << family.arch << ':' << lanes << ':' << int(semantics) << ':'
                           << int(operation) << ':' << int(sample.form) << ':' << sample.mode << ':'
                           << aliasing_offset);
              const uint32_t destination = first + aliasing_offset;
              const uint64_t all = lanes == 64 ? ~0ULL : 0xffffffffULL;
              const uint64_t exec_mask = all & 0x800000038000ffffULL;
              wave->set_exec(dpp ? all : exec_mask);
              wave->set_vgpr_write_mask(dpp ? exec_mask : all);
              wave->set_mode_raw(sample.mode);
              wave->set_trapsts(0x100);
              wave->clear_pending_alu_causes();
              cu->write_sgpr(wave->sgpr_alloc().base, 0x3fc00000);
              for (int lane = 0; lane < lanes; ++lane) {
                cu->write_vgpr(base + destination, lane, 0xdeadbeef);
                for (int operand = 0; operand < 3; ++operand) {
                  cu->write_vgpr(base + first + operand, lane, input[operand][lane]);
                }
              }
              const uint32_t source = sgpr ? 0 : 256 + first;
              const uint32_t opsel = high ? (sat ? 8 : 3) : 0;
              const uint32_t source_b = operation != Packing::Saturate ? (256 + first + 1) << 9 : 0;
              const uint32_t source_c = operation == Packing::Byte ? (256 + first + 2) << 18 : 0;
              std::array<uint32_t, 3> words =
                  vop3 ? std::array<uint32_t, 3>{(cdna ? 0xd0000000U : 0xd4000000U) |
                                                     (uint32_t(family.vop3[int(operation)]) << 16) |
                                                     destination | (opsel << 11) |
                                                     (sample.absolute << 8) |
                                                     (sample.clamp ? 1U << 15 : 0),
                                                 source | source_b | source_c |
                                                     (sample.omod << 27) | (sample.negate << 29)}
                       : std::array<uint32_t, 3>{0x7e000000U |
                                                     ((destination + (e32_high ? 128 : 0)) << 17) |
                                                     (uint32_t(family.vop1) << 9) | source,
                                                 0};
              if (sdwa) {
                // Narrow the selected upper half, then place the packed bytes in WORD_1.
                words[0] = (words[0] & ~0x1ffU) | 249;
                words[1] = 0x00051500;
              } else if (dpp) {
                words[vop3 ? 1 : 0] = (words[vop3 ? 1 : 0] & ~0x1ffU) | 250;
                words[vop3 ? 2 : 1] = sample.form == Form::SuppressedDpp ? 0x0f00b100 : 0xff00b100;
              }
              std::unique_ptr<Instruction> instruction(decode_valid(*decoder, words.data()));
              ASSERT_NE(instruction, nullptr);
              ASSERT_TRUE(cu->execute_instruction(instruction.get(), *wave).succeeded());
              const uint32_t causes = wave->pending_alu_causes();
              EXPECT_EQ(wave->trapsts(), 0x100U | causes);
              if (cdna || semantics != ArithmeticSemantics::BitExactNanFpStatus ||
                  operation != Packing::Halves) {
                EXPECT_EQ(causes, 0u);
              } else if (sample.clamp) {
                EXPECT_EQ(causes, 0u);
              } else if (sample.form == Form::Vop3 && sample.mode == 0xf0) {
                EXPECT_EQ(causes, RJ_INTERNAL_ARITH_EXCEPTION_INVALID |
                                      RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM);
              } else {
                EXPECT_EQ(causes & ~(RJ_INTERNAL_ARITH_EXCEPTION_INVALID |
                                     RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM),
                          0u);
              }
              for (int lane = 0; lane < lanes; ++lane) {
                const uint32_t old =
                    aliasing_offset < 3 ? input[aliasing_offset][lane] : 0xdeadbeef;
                uint32_t expected = old;
                if ((exec_mask >> lane & 1) && sample.form != Form::SuppressedDpp) {
                  uint32_t a = sgpr ? 0x3fc00000 : input[0][dpp ? lane ^ 1 : lane],
                           b = input[1][lane];
                  if (high && operation == Packing::Halves) {
                    a >>= 16;
                    b >>= 16;
                  }
                  if (sdwa) {
                    a >>= 16;
                  }
                  const uint32_t value = reference(
                      operation, a, b, operation == Packing::Accumulate ? old : input[2][lane],
                      *wave, vop3 ? sample.absolute : 0, vop3 ? sample.negate : 0,
                      vop3 && sample.clamp && !cdna && operation == Packing::Halves);
                  if (sat && (sdwa || e32_high || (high && !gfx10))) {
                    expected = (old & 0xffff) | (value << 16);
                  } else if (sat && !cdna && !gfx10) {
                    expected = (old & 0xffff0000) | value;
                  } else {
                    expected = value;
                  }
                }
                EXPECT_EQ(cu->read_vgpr(base + destination, lane), expected) << "lane=" << lane;
              }
            }
          }
        }
        wave->halt();
      }
    }
  }
}

TEST(OlderPackingTest, Cdna3AndCdna4PackB32F16Dx10ClampTrapstsAndMode3) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    for (auto semantics :
         {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExact,
          ArithmeticSemantics::BitExactNan, ArithmeticSemantics::BitExactNanFpStatus}) {
      for (uint32_t mode_raw : {0x0f0U, 0x2f0U, 0x200U, 0x3f0U}) {
        GpuMemory memory("cdna_pack");
        L2Cache l2("cdna_pack");
        ComputeUnitCore::Config config{};
        config.arch = arch;
        config.arithmetic = capture_test_policy(semantics);
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 104;
        config.vgprs_per_wf = 8;
        auto cu = ComputeUnitCore::create("cdna_pack", config, &memory, &l2);
        auto decoder = Decoder::create(arch);
        ASSERT_NE(cu, nullptr);
        ASSERT_NE(decoder, nullptr);
        auto *wave = cu->dispatch_wf(0, 0, 104, 8, 64);
        ASSERT_NE(wave, nullptr);
        const auto base = wave->vgpr_alloc().base;

        // Lane 0: sNaN (high A) + 1.0 (low B) -> INVALID (0x01)
        // Lane 1: subnormal (high A) + 1.0 (low B) -> INPUT_DENORM (0x02) when !flush_in
        // Lane 2: subnormal (high A) + +Inf (low B) -> nonfinite suppresses INPUT_DENORM
        // Lane 3 (inactive): sNaN + subnormal -> ignored
        cu->write_vgpr(base, 0, 0x7c013800U);
        cu->write_vgpr(base + 1, 0, 0x00013c00U);
        cu->write_vgpr(base, 1, 0x00013800U);
        cu->write_vgpr(base + 1, 1, 0x7c013c00U);
        cu->write_vgpr(base, 2, 0x00013800U);
        cu->write_vgpr(base + 1, 2, 0x00007c00U);
        cu->write_vgpr(base, 3, 0x7c017c01U);
        cu->write_vgpr(base + 1, 3, 0x00010001U);
        for (uint32_t lane = 0; lane < 4; ++lane) {
          cu->write_vgpr(base + 2, lane, 0xdeadbeefU);
        }

        wave->set_mode_raw(mode_raw);
        wave->set_exec(0x7ULL);
        wave->set_trapsts(0x40U);

        const auto words =
            arch == rocjitsu::IsaFamily::Cdna3
                ? cdna3::build_vop3(cdna3::kVPackB32F16Vop3,
                                    {.vdst = 2, .op_sel = 1, .src0 = 256, .src1 = 257, .neg = 2})
                : cdna4::build_vop3(cdna4::kVPackB32F16Vop3,
                                    {.vdst = 2, .op_sel = 1, .src0 = 256, .src1 = 257, .neg = 2});
        auto inst = decoder->decode_window(words);
        ASSERT_TRUE(inst.succeeded());
        ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wave).succeeded());

        const bool ieee = (mode_raw & Wavefront::IEEE_BIT) != 0;
        const bool dx10 = (mode_raw & Wavefront::DX10_CLAMP_BIT) != 0;
        const bool keep_in = (mode_raw & 0x40U) != 0;
        EXPECT_EQ(cu->read_vgpr(base + 2, 0), ieee ? 0xbc007e01U : 0xbc007c01U);
        EXPECT_EQ(cu->read_vgpr(base + 2, 1), keep_in ? 0xbc000001U : 0xbc000000U);
        EXPECT_EQ(cu->read_vgpr(base + 2, 2), keep_in ? 0xfc000001U : 0xfc000000U);
        EXPECT_EQ(cu->read_vgpr(base + 2, 3), 0xdeadbeefU);

        const uint32_t want_causes =
            (semantics == ArithmeticSemantics::BitExactNanFpStatus && !dx10)
                ? (0x01U | (keep_in ? 0x02U : 0U))
                : 0U;
        EXPECT_EQ(wave->trapsts(), 0x40U | want_causes);

        // Instruction-level VOP3 clamp is uncaptured on CDNA3/CDNA4 and must fail in mode 3
        // without touching vdst or TRAPSTS on active waves (while empty EXEC stays a no-op).
        if (semantics == ArithmeticSemantics::BitExactNanFpStatus) {
          cu->write_vgpr(base, 0, 0x0000b800U);
          cu->write_vgpr(base + 1, 0, 0x00000001U);
          cu->write_vgpr(base + 2, 0, 0xdeadbeefU);
          wave->set_trapsts(0x40U);
          const auto clamped_words =
              arch == rocjitsu::IsaFamily::Cdna3
                  ? cdna3::build_vop3(cdna3::kVPackB32F16Vop3,
                                      {.vdst = 2, .clamp = true, .src0 = 256, .src1 = 257})
                  : cdna4::build_vop3(cdna4::kVPackB32F16Vop3,
                                      {.vdst = 2, .clamp = true, .src0 = 256, .src1 = 257});
          auto clamped_inst = decoder->decode_window(clamped_words);
          ASSERT_TRUE(clamped_inst.succeeded());

          wave->set_exec(0ULL);
          EXPECT_TRUE(cu->execute_instruction(clamped_inst.value().get(), *wave).succeeded());
          EXPECT_EQ(cu->read_vgpr(base + 2, 0), 0xdeadbeefU);
          EXPECT_EQ(wave->trapsts(), 0x40U);

          wave->set_exec(0x1ULL);
          wave->clear_instruction_execution_error();
          const auto clamped_res = cu->execute_instruction(clamped_inst.value().get(), *wave);
          EXPECT_FALSE(clamped_res.succeeded());
          EXPECT_EQ(wave->instruction_execution_error(),
                    InstructionExecutionError::UnsupportedOperandValue);
          EXPECT_EQ(cu->read_vgpr(base + 2, 0), 0xdeadbeefU);
          EXPECT_EQ(wave->trapsts(), 0x40U);
        }
        wave->halt();
      }
    }
  }
}
} // namespace
} // namespace rocjitsu::amdgpu
