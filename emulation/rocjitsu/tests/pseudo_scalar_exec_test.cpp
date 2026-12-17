// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file pseudo_scalar_exec_test.cpp
/// @brief Cross-architecture pseudo-scalar transcendental execution tests.

#include "arith_policy_test_util.h"
#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/test_encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/test_encodings.h"
#include "rocjitsu/isa/arch/amdgpu/shared/alu_exceptions.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/except.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace {
using namespace rocjitsu;

using BaseEncodingWords = std::array<uint32_t, 2>;
using InstructionWords = std::array<uint32_t, 3>;
using EncodingLookup = std::optional<BaseEncodingWords> (*)(std::string_view);

template <typename Entry, size_t N>
std::optional<BaseEncodingWords> find_test_encoding(const Entry (&encodings)[N],
                                                    std::string_view mnemonic) {
  for (const auto &encoding : encodings) {
    if (encoding.mnemonic == mnemonic) {
      return encoding.words;
    }
  }
  return std::nullopt;
}

std::optional<BaseEncodingWords> rdna4_encoding(std::string_view mnemonic) {
  return find_test_encoding(rdna4::test_data::ENCODINGS, mnemonic);
}

std::optional<BaseEncodingWords> gfx1250_encoding(std::string_view mnemonic) {
  return find_test_encoding(cdna5::test_data::ENCODINGS, mnemonic);
}

struct PseudoScalarProfile {
  rocjitsu::IsaFamily arch;
  std::string_view name;
  EncodingLookup find_encoding;
  uint32_t setreg_op;
  uint32_t setreg_imm_op;
};

constexpr std::array<PseudoScalarProfile, 2> kProfiles{{
    {rocjitsu::IsaFamily::Rdna4, "rdna4", rdna4_encoding, rdna4::kSSetregB32Sopk,
     rdna4::kSSetregImm32B32Sopk},
    {rocjitsu::IsaFamily::Cdna5, "gfx1250", gfx1250_encoding, cdna5::kSSetregB32Sopk,
     cdna5::kSSetregImm32B32Sopk},
}};

// Half test cases store the input in bits [15:0] and poison the unused half.
// gfx1201 reads bits [31:16] under OP_SEL[0]. The gfx1250 fallback reads [15:0].
uint32_t scalar_source(const PseudoScalarProfile &profile, uint32_t bits, bool opsel) {
  return opsel && profile.arch == rocjitsu::IsaFamily::Rdna4 ? std::rotl(bits, 16) : bits;
}

struct PseudoScalarCase {
  std::string_view mnemonic;
  uint32_t source;
  uint32_t expected;
  bool set_source_opsel = false;
};

constexpr uint32_t f32_bits(float value) { return std::bit_cast<uint32_t>(value); }

constexpr std::array<PseudoScalarCase, 10> kCases{{
    {"v_s_exp_f32", f32_bits(0.0f), f32_bits(1.0f)},
    {"v_s_log_f32", f32_bits(1.0f), f32_bits(0.0f)},
    {"v_s_rcp_f32", f32_bits(2.0f), f32_bits(0.5f)},
    {"v_s_rsq_f32", f32_bits(4.0f), f32_bits(0.5f)},
    {"v_s_sqrt_f32", f32_bits(4.0f), f32_bits(2.0f)},
    {"v_s_exp_f16", 0xCAFE0000u, 0x00003C00u, true},
    {"v_s_log_f16", 0xCAFE3C00u, 0x00000000u, true},
    {"v_s_rcp_f16", 0xCAFE4000u, 0x00003800u, true},
    {"v_s_rsq_f16", 0xCAFE4400u, 0x00003800u, true},
    {"v_s_sqrt_f16", 0xCAFE4400u, 0x00004000u, true},
}};

struct PseudoScalarParam {
  const PseudoScalarProfile *profile = nullptr;
  const PseudoScalarCase *test_case = nullptr;
};

constexpr auto make_parameters() {
  std::array<PseudoScalarParam, kProfiles.size() * kCases.size()> parameters{};
  std::size_t index = 0;
  for (const auto &profile : kProfiles) {
    for (const auto &test_case : kCases) {
      parameters[index++] = {&profile, &test_case};
    }
  }
  return parameters;
}

constexpr auto kParameters = make_parameters();

struct Vop3EncodingOptions {
  bool source_opsel = false;
  bool abs_src0 = false;
  bool neg_src0 = false;
  bool clamp = false;
  uint32_t omod = 0;
  bool use_literal = false;
  uint32_t literal = 0;
};

InstructionWords encode_vop3(const PseudoScalarProfile &profile, std::string_view mnemonic,
                             uint32_t destination_sgpr, uint32_t source_sgpr,
                             Vop3EncodingOptions options = {}) {
  const auto base_encoding = profile.find_encoding(mnemonic);
  if (!base_encoding) {
    ADD_FAILURE() << profile.name << " missing generated encoding for " << mnemonic;
    return {};
  }

  InstructionWords words{(*base_encoding)[0], (*base_encoding)[1], options.literal};
  words[0] = (words[0] & ~0xFFu) | (destination_sgpr & 0xFFu);
  words[1] = (words[1] & ~0x1FFu) | (options.use_literal ? 255u : (source_sgpr & 0x1FFu));
  if (options.source_opsel) {
    words[0] |= 1u << 11;
  }
  if (options.abs_src0) {
    words[0] |= 1u << 8;
  }
  if (options.neg_src0) {
    words[1] |= 1u << 29;
  }
  if (options.clamp) {
    words[0] |= 1u << 15;
  }
  words[1] |= (options.omod & 0x3u) << 27;
  return words;
}

constexpr uint32_t encode_hwreg(uint32_t id, uint32_t offset = 0, uint32_t size = 32) {
  return (id & 0x3fu) | ((offset & 0x1fu) << 6) | (((size - 1u) & 0x1fu) << 11);
}

constexpr BaseEncodingWords encode_sopk(uint32_t op, uint32_t sdst, uint32_t simm16,
                                        uint32_t literal = 0) {
  return {(0xbu << 28) | ((op & 0x1fu) << 23) | ((sdst & 0x7fu) << 16) | (simm16 & 0xffffu),
          literal};
}

struct PseudoScalarSpecialCase {
  std::string_view name;
  std::string_view mnemonic;
  uint32_t source;
  uint32_t expected;
  std::string_view expected_operand_name;
  Vop3EncodingOptions encoding;
  uint32_t mode = 0;
  // gfx1250 uses a Loose fallback for these instructions.
  std::optional<uint32_t> gfx1250_expected = std::nullopt;
};

constexpr std::array<PseudoScalarSpecialCase, 92> kSpecialCases{{
    {"literal_f32",
     "v_s_sqrt_f32",
     0,
     f32_bits(2.0f),
     "0x40800000",
     {.use_literal = true, .literal = f32_bits(4.0f)}},
    {"literal_f16_low_half",
     "v_s_sqrt_f16",
     0,
     0x00004000u,
     "0x4400",
     {.use_literal = true, .literal = 0xCAFE4400u}},
    {"abs_modifier", "v_s_sqrt_f32", f32_bits(-4.0f), f32_bits(2.0f), "", {.abs_src0 = true}},
    {"neg_modifier", "v_s_rcp_f32", f32_bits(2.0f), f32_bits(-0.5f), "", {.neg_src0 = true}},
    {"omod_modifier", "v_s_sqrt_f32", f32_bits(4.0f), f32_bits(1.0f), "", {.omod = 3}},
    {"clamp_modifier", "v_s_sqrt_f32", f32_bits(4.0f), f32_bits(1.0f), "", {.clamp = true}},
    {"fp16_ovfl_mode",
     "v_s_exp_f16",
     0xCAFE4C00u,
     0x00007BFFu,
     "",
     {.source_opsel = true},
     amdgpu::Wavefront::FP16_OVFL_BIT},
    // Physical gfx1201 scalar instructions match the vector hardware mappings.
    {"f32_exp_approximation", "v_s_exp_f32", 0xB6128C18u, 0x3F7FFFE6u, "", {}, 0, 0x3f7fffe7u},
    {"f32_log_approximation", "v_s_log_f32", 0x266D35EFu, 0xC248709Eu, "", {}, 0, 0xc248709du},
    {"f32_input_denorm_flush", "v_s_log_f32", 0x00000001u, 0xFF800000u, "", {}},
    {"f32_log_flushes_allowed_input_denorm",
     "v_s_log_f32",
     0x00000001u,
     0xFF800000u,
     "",
     {},
     1u << 4},
    {"f32_exp_flushes_allowed_output_denorm",
     "v_s_exp_f32",
     f32_bits(-149.0f),
     0x00000000u,
     "",
     {},
     1u << 5},
    {"f32_ignores_f16_output_denorm_mode",
     "v_s_exp_f32",
     f32_bits(-149.0f),
     0x00000000u,
     "",
     {},
     1u << 7},
    {"f16_input_denorm_allow",
     "v_s_log_f16",
     0xCAFE0001u,
     0x0000CE00u,
     "",
     {.source_opsel = true},
     1u << 6},
    {"f16_output_denorm_allow",
     "v_s_exp_f16",
     0xCAFECE00u,
     0x00000001u,
     "",
     {.source_opsel = true},
     1u << 7},
    {"f32_round_toward_positive", "v_s_exp_f32", f32_bits(0.5f), 0x3FB504F3u, "", {}, 1u},
    {"f16_round_toward_positive",
     "v_s_exp_f16",
     0xCAFE3800u,
     0x00003DA8u,
     "",
     {.source_opsel = true},
     1u << 2},
    {"f32_round_toward_negative", "v_s_sqrt_f32", f32_bits(5.0f), 0x400F1BBDu, "", {}, 2u},
    {"f32_round_toward_zero", "v_s_sqrt_f32", f32_bits(5.0f), 0x400F1BBDu, "", {}, 3u},
    {"f16_round_toward_negative",
     "v_s_sqrt_f16",
     0xCAFE4200u,
     0x00003EEEu,
     "",
     {.source_opsel = true},
     2u << 2},
    {"f16_round_toward_zero",
     "v_s_sqrt_f16",
     0xCAFE4200u,
     0x00003EEEu,
     "",
     {.source_opsel = true},
     3u << 2},
    {"f32_negative_round_toward_negative",
     "v_s_rcp_f32",
     f32_bits(-3.0f),
     0xBEAAAAAAu,
     "",
     {},
     2u,
     0xbeaaaaabu},
    {"f32_negative_round_toward_zero",
     "v_s_rcp_f32",
     f32_bits(-3.0f),
     0xBEAAAAAAu,
     "",
     {},
     3u,
     0xbeaaaaabu},
    {"f16_negative_round_toward_negative",
     "v_s_rcp_f16",
     0xCAFEC200u,
     0x0000B555u,
     "",
     {.source_opsel = true},
     2u << 2},
    {"f16_negative_round_toward_zero",
     "v_s_rcp_f16",
     0xCAFEC200u,
     0x0000B555u,
     "",
     {.source_opsel = true},
     3u << 2},
    {"f32_finite_overflow_round_toward_negative",
     "v_s_exp_f32",
     f32_bits(1024.0f),
     0x7F800000u,
     "",
     {},
     2u},
    {"f32_finite_overflow_round_toward_zero",
     "v_s_exp_f32",
     f32_bits(2000.0f),
     0x7F800000u,
     "",
     {},
     3u},
    {"f32_finite_overflow_round_to_nearest", "v_s_exp_f32", f32_bits(1024.0f), 0x7F800000u, "", {}},
    {"f32_finite_overflow_round_toward_positive",
     "v_s_exp_f32",
     f32_bits(1024.0f),
     0x7F800000u,
     "",
     {},
     1u},
    {"f32_finite_underflow_round_toward_positive",
     "v_s_exp_f32",
     f32_bits(-2000.0f),
     0x00000000u,
     "",
     {},
     1u | (1u << 5)},
    {"f32_finite_underflow_round_toward_negative",
     "v_s_exp_f32",
     f32_bits(-2000.0f),
     0x00000000u,
     "",
     {},
     2u | (1u << 5)},
    {"f32_finite_underflow_round_to_nearest",
     "v_s_exp_f32",
     f32_bits(-2000.0f),
     0x00000000u,
     "",
     {},
     1u << 5},
    {"f32_finite_underflow_round_toward_zero",
     "v_s_exp_f32",
     f32_bits(-2000.0f),
     0x00000000u,
     "",
     {},
     3u | (1u << 5)},
    {"f32_destination_overflow_round_to_nearest",
     "v_s_exp_f32",
     f32_bits(128.0f),
     0x7F800000u,
     "",
     {}},
    {"f32_destination_overflow_round_toward_positive",
     "v_s_exp_f32",
     f32_bits(128.0f),
     0x7F800000u,
     "",
     {},
     1u},
    {"f32_destination_overflow_round_toward_negative",
     "v_s_exp_f32",
     f32_bits(128.0f),
     0x7F800000u,
     "",
     {},
     2u},
    {"f32_destination_overflow_round_toward_zero",
     "v_s_exp_f32",
     f32_bits(128.0f),
     0x7F800000u,
     "",
     {},
     3u},
    {"f32_destination_underflow_round_to_nearest",
     "v_s_exp_f32",
     f32_bits(-150.0f),
     0x00000000u,
     "",
     {},
     1u << 5},
    {"f32_destination_underflow_round_toward_positive",
     "v_s_exp_f32",
     f32_bits(-150.0f),
     0x00000000u,
     "",
     {},
     1u | (1u << 5)},
    {"f32_destination_underflow_round_toward_negative",
     "v_s_exp_f32",
     f32_bits(-150.0f),
     0x00000000u,
     "",
     {},
     2u | (1u << 5)},
    {"f32_destination_underflow_round_toward_zero",
     "v_s_exp_f32",
     f32_bits(-150.0f),
     0x00000000u,
     "",
     {},
     3u | (1u << 5)},
    {"f16_destination_overflow_round_to_nearest",
     "v_s_exp_f16",
     0xCAFE4C00u,
     0x00007C00u,
     "",
     {.source_opsel = true}},
    {"f16_destination_overflow_round_toward_positive",
     "v_s_exp_f16",
     0xCAFE4C00u,
     0x00007C00u,
     "",
     {.source_opsel = true},
     1u << 2},
    {"f16_destination_overflow_round_toward_negative",
     "v_s_exp_f16",
     0xCAFE4C00u,
     0x00007C00u,
     "",
     {.source_opsel = true},
     2u << 2},
    {"f16_destination_overflow_round_toward_zero",
     "v_s_exp_f16",
     0xCAFE4C00u,
     0x00007C00u,
     "",
     {.source_opsel = true},
     3u << 2},
    {"f16_destination_underflow_round_to_nearest",
     "v_s_exp_f16",
     0xCAFECE40u,
     0x00000000u,
     "",
     {.source_opsel = true},
     1u << 7},
    {"f16_destination_underflow_round_toward_positive",
     "v_s_exp_f16",
     0xCAFECE40u,
     0x00000000u,
     "",
     {.source_opsel = true},
     (1u << 2) | (1u << 7)},
    {"f16_destination_underflow_round_toward_negative",
     "v_s_exp_f16",
     0xCAFECE40u,
     0x00000000u,
     "",
     {.source_opsel = true},
     (2u << 2) | (1u << 7)},
    {"f16_destination_underflow_round_toward_zero",
     "v_s_exp_f16",
     0xCAFECE40u,
     0x00000000u,
     "",
     {.source_opsel = true},
     (3u << 2) | (1u << 7)},
    {"f32_rcp_omod_destination_overflow_round_to_nearest",
     "v_s_rcp_f32",
     0x00800000u,
     0x7F800000u,
     "",
     {.omod = 2}},
    {"f32_rcp_omod_destination_overflow_round_toward_positive",
     "v_s_rcp_f32",
     0x00800000u,
     0x7F800000u,
     "",
     {.omod = 2},
     1u},
    {"f32_rcp_omod_destination_overflow_round_toward_negative",
     "v_s_rcp_f32",
     0x00800000u,
     0x7F800000u,
     "",
     {.omod = 2},
     2u},
    {"f32_rcp_omod_destination_overflow_round_toward_zero",
     "v_s_rcp_f32",
     0x00800000u,
     0x7F800000u,
     "",
     {.omod = 2},
     3u},
    {"f16_rcp_omod_destination_overflow_round_to_nearest",
     "v_s_rcp_f16",
     0xCAFE0400u,
     0x00007C00u,
     "",
     {.source_opsel = true, .omod = 2}},
    {"f16_rcp_omod_destination_overflow_round_toward_positive",
     "v_s_rcp_f16",
     0xCAFE0400u,
     0x00007C00u,
     "",
     {.source_opsel = true, .omod = 2},
     1u << 2},
    {"f16_rcp_omod_destination_overflow_round_toward_negative",
     "v_s_rcp_f16",
     0xCAFE0400u,
     0x00007C00u,
     "",
     {.source_opsel = true, .omod = 2},
     2u << 2},
    {"f16_rcp_omod_destination_overflow_round_toward_zero",
     "v_s_rcp_f16",
     0xCAFE0400u,
     0x00007C00u,
     "",
     {.source_opsel = true, .omod = 2},
     3u << 2},
    {"f32_true_positive_infinity", "v_s_exp_f32", 0x7F800000u, 0x7F800000u, "", {}, 3u},
    {"f32_true_negative_infinity", "v_s_exp_f32", 0xFF800000u, 0x00000000u, "", {}, 1u | (1u << 5)},
    {"f32_divide_by_zero", "v_s_rcp_f32", 0x00000000u, 0x7F800000u, "", {}},
    {"f32_negative_divide_by_zero", "v_s_rcp_f32", 0x80000000u, 0xFF800000u, "", {}},
    {"f32_log_negative_domain",
     "v_s_log_f32",
     f32_bits(-1.0f),
     0xFFC00000u,
     "",
     {},
     0,
     0x7fc00000u},
    {"f32_rsq_negative_domain",
     "v_s_rsq_f32",
     f32_bits(-1.0f),
     0xFFC00000u,
     "",
     {},
     0,
     0x7fc00000u},
    {"f32_sqrt_negative_domain",
     "v_s_sqrt_f32",
     f32_bits(-1.0f),
     0xFFC00000u,
     "",
     {},
     0,
     0x7fc00000u},
    {"f16_log_negative_domain",
     "v_s_log_f16",
     0xCAFEBC00u,
     0x0000FE00u,
     "",
     {.source_opsel = true},
     0,
     0x7e00u},
    {"f16_rsq_negative_domain",
     "v_s_rsq_f16",
     0xCAFEBC00u,
     0x0000FE00u,
     "",
     {.source_opsel = true},
     0,
     0x7e00u},
    {"f16_sqrt_negative_domain",
     "v_s_sqrt_f16",
     0xCAFEBC00u,
     0x0000FE00u,
     "",
     {.source_opsel = true},
     0,
     0x7e00u},
    {"f16_finite_overflow_round_toward_zero",
     "v_s_exp_f16",
     0xCAFE7BFFu,
     0x00007C00u,
     "",
     {.source_opsel = true},
     3u << 2},
    {"f16_finite_overflow_round_to_nearest",
     "v_s_exp_f16",
     0xCAFE7BFFu,
     0x00007C00u,
     "",
     {.source_opsel = true}},
    {"f16_finite_overflow_round_toward_positive",
     "v_s_exp_f16",
     0xCAFE7BFFu,
     0x00007C00u,
     "",
     {.source_opsel = true},
     1u << 2},
    {"f16_finite_overflow_round_toward_negative",
     "v_s_exp_f16",
     0xCAFE7BFFu,
     0x00007C00u,
     "",
     {.source_opsel = true},
     2u << 2},
    {"f16_finite_overflow_fp16_ovfl",
     "v_s_exp_f16",
     0xCAFE7BFFu,
     0x00007BFFu,
     "",
     {.source_opsel = true},
     amdgpu::Wavefront::FP16_OVFL_BIT},
    {"f16_finite_underflow_round_toward_positive",
     "v_s_exp_f16",
     0xCAFEFBFFu,
     0x00000000u,
     "",
     {.source_opsel = true},
     (1u << 2) | (1u << 7)},
    {"f16_finite_underflow_round_to_nearest",
     "v_s_exp_f16",
     0xCAFEFBFFu,
     0x00000000u,
     "",
     {.source_opsel = true},
     1u << 7},
    {"f16_finite_underflow_round_toward_negative",
     "v_s_exp_f16",
     0xCAFEFBFFu,
     0x00000000u,
     "",
     {.source_opsel = true},
     (2u << 2) | (1u << 7)},
    {"f16_finite_underflow_round_toward_zero",
     "v_s_exp_f16",
     0xCAFEFBFFu,
     0x00000000u,
     "",
     {.source_opsel = true},
     (3u << 2) | (1u << 7)},
    {"f16_true_positive_infinity_with_fp16_ovfl",
     "v_s_exp_f16",
     0xCAFE7C00u,
     0x00007C00u,
     "",
     {.source_opsel = true},
     amdgpu::Wavefront::FP16_OVFL_BIT | (3u << 2)},
    {"f16_divide_by_zero_with_fp16_ovfl",
     "v_s_rcp_f16",
     0xCAFE0000u,
     0x00007BFFu,
     "",
     {.source_opsel = true},
     amdgpu::Wavefront::FP16_OVFL_BIT},
    // Raw gfx1201 captures: half rounding/flush precedes OMOD; guest rounding is ignored.
    {"f16_exp_round_before_omod", "v_s_exp_f16", 0x4c00u, 0x7c00u, "", {.omod = 3}, 0x30u, 0x7800u},
    {"f16_exp_saturate_before_omod",
     "v_s_exp_f16",
     0x4c00u,
     0x77ffu,
     "",
     {.omod = 3},
     0x800030u,
     0x7800u},
    {"f16_exp_flush_before_omod", "v_s_exp_f16", 0xcb80u, 0x0000u, "", {.omod = 1}, 0xc0u, 0x0400u},
    {"f16_exp_ignores_guest_rounding", "v_s_exp_f16", 0x0001u, 0x3c00u, "", {}, 0xc4u},
    {"f16_log_zero_saturates", "v_s_log_f16", 0x0000u, 0xfbffu, "", {}, 0x8000c0u},
    {"f32_omod_flushes_output_denorm",
     "v_s_exp_f32",
     f32_bits(-149.0f),
     0x00000000u,
     "",
     {.omod = 1},
     1u << 5},
    {"f32_omod_normalizes_negative_zero",
     "v_s_sqrt_f32",
     0x80000000u,
     0x00000000u,
     "",
     {.omod = 1}},
    {"f32_clamp_maps_nan_to_zero",
     "v_s_sqrt_f32",
     f32_bits(-1.0f),
     0x00000000u,
     "",
     {.clamp = true}},
    {"f16_omod_flushes_output_denorm",
     "v_s_exp_f16",
     0xCAFECE00u,
     0x00000000u,
     "",
     {.source_opsel = true, .omod = 1},
     1u << 7},
    {"f16_clamp_maps_nan_to_zero",
     "v_s_sqrt_f16",
     0xCAFEBC00u,
     0x00000000u,
     "",
     {.source_opsel = true, .clamp = true}},
    {"f32_clamp_normalizes_negative_zero",
     "v_s_sqrt_f32",
     0x80000000u,
     0x00000000u,
     "",
     {.clamp = true}},
    {"f32_unclamped_preserves_negative_zero", "v_s_sqrt_f32", 0x80000000u, 0x80000000u, "", {}},
    {"f16_clamp_normalizes_negative_zero",
     "v_s_sqrt_f16",
     0xCAFE8000u,
     0x00000000u,
     "",
     {.source_opsel = true, .clamp = true}},
    {"f16_unclamped_preserves_negative_zero",
     "v_s_sqrt_f16",
     0xCAFE8000u,
     0x00008000u,
     "",
     {.source_opsel = true}},
}};

struct PseudoScalarSpecialParam {
  const PseudoScalarProfile *profile = nullptr;
  const PseudoScalarSpecialCase *test_case = nullptr;
};

constexpr auto make_special_parameters() {
  std::array<PseudoScalarSpecialParam, kProfiles.size() * kSpecialCases.size()> parameters{};
  std::size_t index = 0;
  for (const auto &profile : kProfiles) {
    for (const auto &test_case : kSpecialCases) {
      parameters[index++] = {&profile, &test_case};
    }
  }
  return parameters;
}

constexpr auto kSpecialParameters = make_special_parameters();

class PseudoScalarFixture {
public:
  explicit PseudoScalarFixture(
      const PseudoScalarProfile &profile, uint32_t wave_size = 0,
      amdgpu::ArithmeticSemantics semantics = amdgpu::ArithmeticSemantics::BitExact)
      : profile(profile), gpu_memory(std::string(profile.name) + "_pseudo_scalar_memory"),
        l2(std::string(profile.name) + "_pseudo_scalar_l2") {
    // Keep bitwise and FP-status checks independent of the application default.
    config.arithmetic = capture_test_policy(semantics);
    config.arch = profile.arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 256;
    config.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(compute_unit, std::string(profile.name), config,
                                            &gpu_memory, &l2);
    if (!compute_unit) {
      return;
    }
    decoder = Decoder::create(profile.arch);
    if (compute_unit) {
      wavefront =
          compute_unit->dispatch_wf(0, 0, config.sgprs_per_wf, config.vgprs_per_wf, wave_size);
    }
  }

  ~PseudoScalarFixture() {
    if (wavefront && !wavefront->is_halted()) {
      wavefront->halt();
    }
  }

  bool ready() const {
    return compute_unit != nullptr && decoder != nullptr && wavefront != nullptr;
  }

  uint32_t sgpr_base() const { return wavefront->sgpr_alloc().base; }

  const PseudoScalarProfile &profile;
  amdgpu::GpuMemory gpu_memory;
  amdgpu::L2Cache l2;
  amdgpu::ComputeUnitCore::Config config{};
  std::unique_ptr<amdgpu::ComputeUnitCore> compute_unit;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wavefront = nullptr;
};

class PseudoScalarExecTest : public ::testing::TestWithParam<PseudoScalarParam> {};
class PseudoScalarSpecialExecTest : public ::testing::TestWithParam<PseudoScalarSpecialParam> {};

std::string pseudo_scalar_param_name(const ::testing::TestParamInfo<PseudoScalarParam> &info) {
  return std::string(info.param.profile->name) + "_" + std::string(info.param.test_case->mnemonic);
}

std::string
pseudo_scalar_special_param_name(const ::testing::TestParamInfo<PseudoScalarSpecialParam> &info) {
  return std::string(info.param.profile->name) + "_" + std::string(info.param.test_case->name);
}

// A gfx1201 empty-EXEC capture of all ten V_S_* opcodes confirmed that both the
// full scalar destination and the sticky causes are written even when no lane executes.
TEST(PseudoScalarStatusTest, RaisesCausesAndWritesTheAliasedScalarDestinationAtEmptyExec) {
  const struct {
    const char *mnemonic;
    uint32_t input, output, causes;
  } cases[] = {
      {"v_s_exp_f16", 1, 0x3c00, 0x22},           {"v_s_exp_f32", 0x43000000, 0x7f800000, 0x28},
      {"v_s_log_f16", 0x8001, 0xfe00, 0x01},      {"v_s_log_f32", 1, 0xff800000, 0x04},
      {"v_s_rcp_f16", 1, 0x7c00, 0x2a},           {"v_s_rcp_f32", 0x7f000000, 0, 0x30},
      {"v_s_rsq_f16", 1, 0x6c00, 0x02},           {"v_s_rsq_f32", 0x40000000, 0x3f3504f3, 0x20},
      {"v_s_sqrt_f16", 0xcafe4880, 0x4200, 0x20}, {"v_s_sqrt_f32", 0x41100000, 0x40400000, 0x20}};
  const auto semantics = amdgpu::ArithmeticSemantics::BitExactNanFpStatus;
  for (unsigned width : {32U, 64U}) {
    PseudoScalarFixture fixture(kProfiles[0], width, semantics);
    ASSERT_TRUE(fixture.ready());
    fixture.wavefront->set_exec(0);
    fixture.wavefront->set_mode_raw(0xf0);
    for (const auto &c : cases) {
      SCOPED_TRACE(c.mnemonic);
      const auto words = encode_vop3(kProfiles[0], c.mnemonic, 4, 4);
      std::unique_ptr<Instruction> instruction(decode_valid(*fixture.decoder, words.data()));
      ASSERT_NE(instruction, nullptr);
      fixture.wavefront->set_trapsts(0x40);
      fixture.wavefront->clear_pending_alu_causes();
      fixture.compute_unit->write_sgpr(fixture.sgpr_base() + 4, c.input);
      ASSERT_TRUE(fixture.compute_unit->execute_instruction(instruction.get(), *fixture.wavefront)
                      .succeeded());
      EXPECT_EQ(fixture.compute_unit->read_sgpr(fixture.sgpr_base() + 4), c.output);
      EXPECT_EQ(fixture.wavefront->trapsts(), 0x40U | c.causes);
      EXPECT_EQ(fixture.wavefront->pending_alu_causes(), c.causes);
      EXPECT_EQ(fixture.wavefront->exec(), 0U);
    }
  }
}

// gfx1201, MODE=0xf0, EXEC=0: v_s_sqrt_f32(9.0) twice with INEXACT enabled only for the
// second. TRAPSTS stays 0x60, so only the fresh pending cause can request the trap.
TEST(PseudoScalarStatusTest, RepeatedCauseAtEmptyExecIsPendingAgainWhenAlreadySticky) {
  const auto semantics = amdgpu::ArithmeticSemantics::BitExactNanFpStatus;
  for (unsigned width : {32U, 64U}) {
    SCOPED_TRACE(width);
    PseudoScalarFixture fixture(kProfiles[0], width, semantics);
    ASSERT_TRUE(fixture.ready());
    const auto words = encode_vop3(kProfiles[0], "v_s_sqrt_f32", 4, 4);
    std::unique_ptr<Instruction> instruction(decode_valid(*fixture.decoder, words.data()));
    ASSERT_NE(instruction, nullptr);
    fixture.wavefront->set_exec(0);
    fixture.wavefront->set_mode_raw(0xf0);
    fixture.wavefront->set_trapsts(0x40);
    for (uint32_t enabled : {0x00U, 0x20U}) {
      SCOPED_TRACE(enabled);
      fixture.wavefront->set_gfx12_trap_ctrl_raw(enabled);
      fixture.wavefront->clear_pending_alu_causes();
      fixture.compute_unit->write_sgpr(fixture.sgpr_base() + 4, 0x41100000);
      ASSERT_TRUE(fixture.compute_unit->execute_instruction(instruction.get(), *fixture.wavefront)
                      .succeeded());
      EXPECT_EQ(fixture.compute_unit->read_sgpr(fixture.sgpr_base() + 4), 0x40400000U);
      EXPECT_EQ(fixture.wavefront->trapsts(), 0x60U);
      EXPECT_EQ(fixture.wavefront->pending_alu_causes(), 0x20U);
      EXPECT_EQ(fixture.wavefront->pending_alu_causes() &
                    amdgpu::alu_exception_trap_enables(*fixture.wavefront),
                enabled);
    }
  }
}

TEST_P(PseudoScalarExecTest, ExecutesAtExecZeroWithDestinationOpselZeroAndUsesLowF16Half) {
  constexpr uint32_t kSourceSgpr = 0;
  constexpr uint32_t kDestinationSgpr = 4;
  constexpr uint32_t kDestinationSentinel = 0xDEADBEEFu;
  constexpr uint32_t kDestinationOpselBit = 1u << 14;

  const PseudoScalarProfile &profile = *GetParam().profile;
  const PseudoScalarCase &test_case = *GetParam().test_case;
  PseudoScalarFixture fixture(profile);
  ASSERT_TRUE(fixture.ready()) << profile.name;

  const InstructionWords words =
      encode_vop3(profile, test_case.mnemonic, kDestinationSgpr, kSourceSgpr,
                  {.source_opsel = test_case.set_source_opsel});
  ASSERT_EQ(words[0] & kDestinationOpselBit, 0u) << "OPSEL[3] must select the low destination half";
  std::unique_ptr<Instruction> instruction(decode_valid(*fixture.decoder, words.data()));
  ASSERT_NE(instruction, nullptr) << profile.name << " " << test_case.mnemonic;
  ASSERT_EQ(std::string_view(instruction->mnemonic()), test_case.mnemonic) << profile.name;
  EXPECT_EQ(instruction->size(), 8u);

  fixture.compute_unit->write_sgpr(
      fixture.sgpr_base() + kSourceSgpr,
      scalar_source(profile, test_case.source, test_case.set_source_opsel));
  fixture.compute_unit->write_sgpr(fixture.sgpr_base() + kDestinationSgpr, kDestinationSentinel);
  fixture.wavefront->set_exec(0);

  EXPECT_TRUE(
      fixture.compute_unit->execute_instruction(instruction.get(), *fixture.wavefront).succeeded());

  EXPECT_EQ(fixture.compute_unit->read_sgpr(fixture.sgpr_base() + kDestinationSgpr),
            test_case.expected);
  EXPECT_EQ(fixture.wavefront->exec(), 0u);
}

TEST_P(PseudoScalarExecTest, ExecutesWithVccAsSourceAndDestination) {
  constexpr std::array<uint32_t, 2> kVccSelectors{{106u, 107u}};
  constexpr uint32_t kOtherHalfSentinel = 0xDEADBEEFu;

  const PseudoScalarProfile &profile = *GetParam().profile;
  const PseudoScalarCase &test_case = *GetParam().test_case;
  for (const uint32_t selector : kVccSelectors) {
    SCOPED_TRACE(selector);
    PseudoScalarFixture fixture(profile);
    ASSERT_TRUE(fixture.ready()) << profile.name;

    const InstructionWords words = encode_vop3(profile, test_case.mnemonic, selector, selector,
                                               {.source_opsel = test_case.set_source_opsel});
    std::unique_ptr<Instruction> instruction(decode_valid(*fixture.decoder, words.data()));
    ASSERT_NE(instruction, nullptr);

    const uint32_t bits = scalar_source(profile, test_case.source, test_case.set_source_opsel);
    const uint64_t source = selector == kVccSelectors[0]
                                ? (uint64_t{kOtherHalfSentinel} << 32) | bits
                                : (uint64_t{bits} << 32) | kOtherHalfSentinel;
    const uint64_t expected = selector == kVccSelectors[0]
                                  ? (uint64_t{kOtherHalfSentinel} << 32) | test_case.expected
                                  : (uint64_t{test_case.expected} << 32) | kOtherHalfSentinel;
    fixture.wavefront->set_vcc_raw(source);
    EXPECT_TRUE(fixture.compute_unit->execute_instruction(instruction.get(), *fixture.wavefront)
                    .succeeded());
    EXPECT_EQ(fixture.wavefront->vcc(), expected);
  }
}

TEST(PseudoScalarSpecialSourceTest, Rdna4HalfTranscendentalsReadSpecialScalarSources) {
  PseudoScalarFixture fixture(kProfiles[0], 64);
  ASSERT_TRUE(fixture.ready());
  fixture.wavefront->set_m0(0x4400u);
  fixture.wavefront->set_exec_raw(0x440000004400ull);
  fixture.wavefront->write_scc(true);
  fixture.wavefront->set_fp_denorm_mode(0xf);
  constexpr uint32_t dest = 4;
  // gfx1201 returns sqrt(4) for M0 and either EXEC half, and sqrt(2^-24) for SCC.
  for (uint32_t selector : {125u, 126u, 127u, 253u}) {
    SCOPED_TRACE(selector);
    const auto words = encode_vop3(fixture.profile, "v_s_sqrt_f16", dest, selector);
    std::unique_ptr<Instruction> inst(decode_valid(*fixture.decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    fixture.compute_unit->write_sgpr(fixture.sgpr_base() + dest, 0xdeadbeef);
    ASSERT_TRUE(
        fixture.compute_unit->execute_instruction(inst.get(), *fixture.wavefront).succeeded());
    EXPECT_EQ(fixture.compute_unit->read_sgpr(fixture.sgpr_base() + dest),
              selector == 253u ? 0x0c00u : 0x4000u);
  }
}

TEST(PseudoScalarDecodeTest, Gfx1201SelectsLiteralHalfAndReplicatesScalarDestination) {
  for (unsigned width : {32u, 64u}) {
    PseudoScalarFixture fixture(kProfiles[0], width);
    ASSERT_TRUE(fixture.ready());
    fixture.wavefront->set_exec_raw(0);
    for (unsigned sel : {0u, 1u, 8u, 9u}) {
      SCOPED_TRACE(sel);
      auto words = encode_vop3(fixture.profile, "v_s_sqrt_f16", 4, 0,
                               {.use_literal = true, .literal = 0x44003c00});
      words[0] |= sel << 11;
      std::unique_ptr<Instruction> inst(decode_valid(*fixture.decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      fixture.compute_unit->write_sgpr(fixture.sgpr_base() + 4, 0xdeadbeef);
      ASSERT_TRUE(
          fixture.compute_unit->execute_instruction(inst.get(), *fixture.wavefront).succeeded());
      const uint32_t half = (sel & 1) ? 0x4000u : 0x3c00u;
      EXPECT_EQ(fixture.compute_unit->read_sgpr(fixture.sgpr_base() + 4),
                (sel & 8) ? (half << 16) | half : half);
    }
  }
}

TEST(PseudoScalarDecodeTest, RejectsOutOfClassDestinations) {
  constexpr std::array<uint32_t, 4> kInvalidSelectors{{126u, 127u, 128u, 255u}};
  constexpr uint32_t kSourceSgpr = 0;

  for (const PseudoScalarProfile &profile : kProfiles) {
    SCOPED_TRACE(profile.name);
    std::unique_ptr<Decoder> decoder = Decoder::create(profile.arch);
    ASSERT_NE(decoder, nullptr);
    for (const PseudoScalarCase &test_case : kCases) {
      SCOPED_TRACE(test_case.mnemonic);
      for (const uint32_t selector : kInvalidSelectors) {
        SCOPED_TRACE(selector);
        const InstructionWords words =
            encode_vop3(profile, test_case.mnemonic, selector, kSourceSgpr);
        EXPECT_TRUE(decode_fails(*decoder, words.data()));
      }
    }
  }
}

TEST(PseudoScalarDecodeTest, RejectsDppAndDpp8Sources) {
  constexpr uint32_t kDestinationSgpr = 4;
  constexpr std::array<uint32_t, 2> kUnsupportedSources{{amdgpu::SRC_DPP, amdgpu::SRC_DPP8_FI_0}};

  for (const PseudoScalarProfile &profile : kProfiles) {
    std::unique_ptr<Decoder> decoder = Decoder::create(profile.arch);
    ASSERT_NE(decoder, nullptr) << profile.name;
    for (const uint32_t source : kUnsupportedSources) {
      const InstructionWords words = encode_vop3(profile, "v_s_sqrt_f32", kDestinationSgpr, source);
      EXPECT_TRUE(decode_fails(*decoder, words.data())) << profile.name << " source=" << source;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(AllProfilesAndInstructions, PseudoScalarExecTest,
                         ::testing::ValuesIn(kParameters), pseudo_scalar_param_name);

TEST_P(PseudoScalarSpecialExecTest, CoversLiteralModifierAndModeBehavior) {
  constexpr uint32_t kSourceSgpr = 0;
  constexpr uint32_t kDestinationSgpr = 4;
  constexpr uint32_t kDestinationSentinel = 0xDEADBEEFu;

  const PseudoScalarProfile &profile = *GetParam().profile;
  const PseudoScalarSpecialCase &test_case = *GetParam().test_case;
  PseudoScalarFixture fixture(profile);
  ASSERT_TRUE(fixture.ready()) << profile.name;

  const InstructionWords words =
      encode_vop3(profile, test_case.mnemonic, kDestinationSgpr, kSourceSgpr, test_case.encoding);
  std::unique_ptr<Instruction> instruction(decode_valid(*fixture.decoder, words.data()));
  ASSERT_NE(instruction, nullptr) << profile.name << " " << test_case.mnemonic;
  ASSERT_EQ(std::string_view(instruction->mnemonic()), test_case.mnemonic) << profile.name;
  EXPECT_EQ(instruction->size(), test_case.encoding.use_literal ? 12u : 8u);

  if (!test_case.expected_operand_name.empty()) {
    ASSERT_EQ(instruction->num_src_operands(), 1);
    ASSERT_NE(instruction->src_operand(0), nullptr);
    EXPECT_EQ(instruction->src_operand(0)->name(), test_case.expected_operand_name);
  }

  fixture.compute_unit->write_sgpr(
      fixture.sgpr_base() + kSourceSgpr,
      scalar_source(profile, test_case.source, test_case.encoding.source_opsel));
  fixture.compute_unit->write_sgpr(fixture.sgpr_base() + kDestinationSgpr, kDestinationSentinel);
  fixture.wavefront->set_mode_raw(test_case.mode);
  fixture.wavefront->set_exec(0);

  EXPECT_TRUE(
      fixture.compute_unit->execute_instruction(instruction.get(), *fixture.wavefront).succeeded());

  EXPECT_EQ(fixture.compute_unit->read_sgpr(fixture.sgpr_base() + kDestinationSgpr),
            profile.arch == rocjitsu::IsaFamily::Cdna5
                ? test_case.gfx1250_expected.value_or(test_case.expected)
                : test_case.expected);
  EXPECT_EQ(fixture.wavefront->exec(), 0u);
  EXPECT_EQ(fixture.wavefront->mode_raw(), test_case.mode);
}

INSTANTIATE_TEST_SUITE_P(AllProfilesAndSpecialCases, PseudoScalarSpecialExecTest,
                         ::testing::ValuesIn(kSpecialParameters), pseudo_scalar_special_param_name);

TEST(PseudoScalarModeIntegrationTest, SetregInstructionsUpdateModesConsumedByPseudoScalars) {
  constexpr uint32_t kSourceSgpr = 0;
  constexpr uint32_t kModeSgpr = 2;
  constexpr uint32_t kDestinationSgpr = 4;
  constexpr uint32_t kModeHwreg = 1;

  for (const PseudoScalarProfile &profile : kProfiles) {
    SCOPED_TRACE(profile.name);
    PseudoScalarFixture fixture(profile);
    ASSERT_TRUE(fixture.ready());

    const BaseEncodingWords set_round_words =
        encode_sopk(profile.setreg_op, kModeSgpr, encode_hwreg(kModeHwreg));
    std::unique_ptr<Instruction> set_round(decode_valid(*fixture.decoder, set_round_words.data()));
    ASSERT_NE(set_round, nullptr);
    ASSERT_EQ(std::string_view(set_round->mnemonic()), "s_setreg_b32");

    const InstructionWords exp_words =
        encode_vop3(profile, "v_s_exp_f32", kDestinationSgpr, kSourceSgpr);
    std::unique_ptr<Instruction> exp(decode_valid(*fixture.decoder, exp_words.data()));
    ASSERT_NE(exp, nullptr);

    fixture.wavefront->set_mode_raw(0);
    fixture.compute_unit->write_sgpr(fixture.sgpr_base() + kModeSgpr, 1u);
    fixture.compute_unit->write_sgpr(fixture.sgpr_base() + kSourceSgpr, f32_bits(0.5f));
    EXPECT_TRUE(
        fixture.compute_unit->execute_instruction(set_round.get(), *fixture.wavefront).succeeded());
    EXPECT_TRUE(
        fixture.compute_unit->execute_instruction(exp.get(), *fixture.wavefront).succeeded());
    EXPECT_EQ(fixture.wavefront->mode_raw(), 1u);
    EXPECT_EQ(fixture.compute_unit->read_sgpr(fixture.sgpr_base() + kDestinationSgpr), 0x3FB504F3u);

    const BaseEncodingWords set_denorm_words =
        encode_sopk(profile.setreg_imm_op, 0, encode_hwreg(kModeHwreg, 6, 2), 1u);
    std::unique_ptr<Instruction> set_denorm(
        decode_valid(*fixture.decoder, set_denorm_words.data()));
    ASSERT_NE(set_denorm, nullptr);
    ASSERT_EQ(std::string_view(set_denorm->mnemonic()), "s_setreg_imm32_b32");

    const InstructionWords log_words =
        encode_vop3(profile, "v_s_log_f16", kDestinationSgpr, kSourceSgpr, {.source_opsel = true});
    std::unique_ptr<Instruction> log(decode_valid(*fixture.decoder, log_words.data()));
    ASSERT_NE(log, nullptr);

    fixture.wavefront->set_mode_raw(0);
    fixture.compute_unit->write_sgpr(fixture.sgpr_base() + kSourceSgpr,
                                     scalar_source(profile, 0xCAFE0001u, true));
    EXPECT_TRUE(fixture.compute_unit->execute_instruction(set_denorm.get(), *fixture.wavefront)
                    .succeeded());
    EXPECT_TRUE(
        fixture.compute_unit->execute_instruction(log.get(), *fixture.wavefront).succeeded());
    EXPECT_EQ(fixture.wavefront->mode_raw(), 1u << 6);
    EXPECT_EQ(fixture.compute_unit->read_sgpr(fixture.sgpr_base() + kDestinationSgpr), 0x0000CE00u);
  }
}
} // namespace
