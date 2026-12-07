// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Captured witnesses for saturation between integer product groups.
#include "fixtures/float_dot/rdna_integer_samples.h"
#include "rdna_matrix_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/isa_family.h"
#include <algorithm>
#include <limits>
using namespace rocjitsu;
using namespace rocjitsu::matrix_test;

TEST(RdnaWmmaI32, IntermediateSaturation) {
  ForceScalarGuard guard;
  for (bool scalar : {false, true}) {
    SCOPED_TRACE(scalar);
    util::set_force_scalar_for_testing(scalar);
    // RDNA3 IU8: signed factors, CLAMP, C=v16, D=v24.
    check(rocjitsu::IsaFamily::Rdna3, 32, {0xcc44c018u, 0x7c421100u}, 0xf0,
          integer_input(32, false), kWmmaIu8Gfx11);
    // RDNA4 IU8: signed factors, CLAMP, C=v16, D=v24.
    check(rocjitsu::IsaFamily::Rdna4, 64, {0xcc44c018u, 0x7c421100u}, 0xf0, integer_input(64, true),
          {{0, 0x12335e33u},
           {31, 0x0000ba94u},
           {32, 0x7fffb643u},
           {63, 0xffffe324u},
           {128, 0x00001bbbu},
           {255, 0x80000000u}});
    // RDNA4 IU4_K32: signed factors, CLAMP, C=v16, D=v24.
    check(rocjitsu::IsaFamily::Rdna4, 32, {0xcc4ac018u, 0x7c421100u}, 0xf0, integer_input(32, true),
          {{0, 0x8000009fu},
           {31, 0xffffffa3u},
           {32, 0x8000003du},
           {63, 0x7fffefcdu},
           {128, 0x80000f9du},
           {255, 0x7fffffffu}});
    // Wave64 IU4_K32 retains the identity product order under CLAMP.
    check(rocjitsu::IsaFamily::Rdna4, 64, {0xcc4ac018u, 0x7c421100u}, 0xf0, integer_input(64, true),
          {{0, 0x1234560cu},
           {31, 0x0000010bu},
           {32, 0x7fffffcbu},
           {63, 0xffffffe1u},
           {128, 0x0000006fu},
           {255, 0x80000fe8u}});
    // RDNA3 IU4 saturates after each group of four products, not just at the end.
    Registers iu4{};
    for (uint32_t lane = 0; lane < 32; ++lane) {
      iu4[0][lane] = 0x88887777u;
      iu4[8][lane] = iu4[9][lane] = 0x77777777u;
      for (uint32_t reg = 16; reg < 24; ++reg) {
        iu4[reg][lane] = 0x7ffffff5u;
      }
    }
    check(rocjitsu::IsaFamily::Rdna3, 32, {0xcc45c018u, 0x7c421100u}, 0xf0, iu4,
          {{0, 0x7fffff1fu}, {255, 0x7fffff1fu}});
    // Inline -1 must not be confused with the sentinel for reading C from a VGPR.
    Registers inline_c{};
    for (uint32_t reg = 24; reg < 32; ++reg) {
      inline_c[reg].fill(0x55u);
    }
    check(rocjitsu::IsaFamily::Rdna4, 32, {0xcc444018u, 0x03061100u}, 0xf0, inline_c,
          {{0, 0xffffffffu}, {255, 0xffffffffu}});
  }
}

namespace {

void check_rdna4_integer_matrix(uint16_t opcode, uint32_t k_size, uint32_t bits, bool sparse,
                                uint32_t width, uint8_t signs, uint8_t clamp) {
  SCOPED_TRACE(testing::Message() << "opcode=" << opcode << " signs=" << unsigned(signs)
                                  << " clamp=" << unsigned(clamp));
  constexpr int32_t min = std::numeric_limits<int32_t>::min();
  constexpr int32_t max = std::numeric_limits<int32_t>::max();
  const bool signed_a = signs & 1;
  const bool signed_b = signs & 2;
  const uint32_t factor_lanes = width / 16;
  // These two IU4 forms consume A from the first two 16-lane blocks even
  // in wave64. Dense IU4 K16 uses that same layout for both factors.
  const uint32_t a_lanes =
      bits == 4 && (k_size == 16 || (sparse && k_size == 32)) ? 2 : factor_lanes;
  const uint32_t b_lanes = bits == 4 && k_size == 16 ? 2 : factor_lanes;
  const uint32_t a_slots = k_size / (a_lanes * (sparse ? 2 : 1));
  const uint32_t b_slots = k_size / b_lanes;
  const uint32_t mask = (1u << bits) - 1;
  const auto block = [width](uint32_t group) {
    return width == 32 ? group : ((group & 1) << 1) | (group >> 1);
  };
  const auto a_element = [signed_a, bits](uint32_t row, uint32_t reduction_index) {
    if (row == 0)
      return 1;
    if (row == 1 && signed_a)
      return -1;
    if (row == 2 && !signed_a)
      return (1 << (bits - 1));
    return static_cast<int32_t>((11 * row + 5 * reduction_index + (reduction_index >> 2)) % 7) -
           (signed_a ? 3 : -1);
  };
  const auto b_element = [signed_b, bits](uint32_t reduction_index, uint32_t col) {
    if (col == 0)
      return 1;
    if (col == 1 && signed_b)
      return -1;
    if (col == 2 && !signed_b)
      return (1 << (bits - 1));
    return static_cast<int32_t>((5 * reduction_index + 3 * col + (reduction_index >> 3)) % 7) -
           (signed_b ? 3 : -1);
  };
  const auto accumulator_element = [signed_a, signed_b](uint32_t row, uint32_t col) {
    if (row == 0 && col == 0)
      return max - 4;
    if ((row == 1 && col == 0 && signed_a) || (row == 0 && col == 1 && signed_b))
      return min + 4;
    return static_cast<int32_t>(13 * row + 7 * col) - 130;
  };
  const auto selector = [sparse](uint32_t row, uint32_t slot) {
    if (!sparse)
      return slot;
    constexpr std::array pairs{4u, 8u, 12u, 9u, 13u, 14u};
    const uint32_t group = slot / 2;
    const uint32_t pair = pairs[(row + group + group / 6) % pairs.size()];
    return 4 * group + ((pair >> (2 * (slot % 2))) & 3);
  };

  Registers input{};
  std::array<Sample, 256> expected{};
  for (uint32_t lane = 0; lane < width; ++lane) {
    const uint32_t coord = lane % 16;
    const uint32_t group = block(lane / 16);
    const uint32_t a_block = a_lanes == 2 ? lane / 16 : group;
    const uint32_t b_block = b_lanes == 2 ? lane / 16 : group;
    for (uint32_t slot = 0; a_block < a_lanes && slot < a_slots; ++slot) {
      const uint32_t reduction_index = selector(coord, a_block * a_slots + slot);
      const uint32_t bit = slot * bits;
      input[bit / 32][lane] |= (static_cast<uint32_t>(a_element(coord, reduction_index)) & mask)
                               << (bit % 32);
      if (sparse)
        input[32][lane] |= (reduction_index % 4) << (2 * slot);
    }
    for (uint32_t slot = 0; b_block < b_lanes && slot < b_slots; ++slot) {
      const uint32_t bit = slot * bits;
      input[8 + bit / 32][lane] |=
          (static_cast<uint32_t>(b_element(b_block * b_slots + slot, coord)) & mask) << (bit % 32);
    }
    for (uint32_t reg = 0; reg < 256 / width; ++reg) {
      const uint32_t row = group * (256 / width) + reg;
      input[(sparse ? 24 : 16) + reg][lane] =
          static_cast<uint32_t>(accumulator_element(row, coord));
      int64_t sum = accumulator_element(row, coord);
      for (uint32_t slot = 0; slot < a_lanes * a_slots; ++slot) {
        const uint32_t reduction_index = selector(row, slot);
        sum += a_element(row, reduction_index) * b_element(reduction_index, coord);
      }
      if (clamp)
        sum = std::clamp<int64_t>(sum, min, max);
      const uint32_t word = reg * width + lane;
      expected[word] = {word, static_cast<uint32_t>(sum)};
    }
  }

  const auto words =
      rocjitsu::rdna4::build_vop3p(opcode, {.vdst = 24,
                                            .clamp = clamp,
                                            .src0 = 256,
                                            .src1 = 264,
                                            .src2 = static_cast<uint16_t>(sparse ? 288 : 272),
                                            .neg = signs});
  check(IsaFamily::Rdna4, width, {words[0], words[1]}, 0xf0, input, expected);
}

} // namespace

TEST(RdnaWmmaI32, Rdna4DenseAndSparseSignsAndClamp) {
  struct Case {
    uint16_t opcode;
    uint32_t k_size;
    uint32_t bits;
    bool sparse;
  };
  using namespace rocjitsu::rdna4;
  constexpr Case cases[] = {
      {kVWmmaI3216x16x16Iu8Vop3p, 16, 8, false},  {kVWmmaI3216x16x16Iu4Vop3p, 16, 4, false},
      {kVWmmaI3216x16x32Iu4Vop3p, 32, 4, false},  {kVSwmmacI3216x16x32Iu8Vop3p, 32, 8, true},
      {kVSwmmacI3216x16x32Iu4Vop3p, 32, 4, true}, {kVSwmmacI3216x16x64Iu4Vop3p, 64, 4, true},
  };
  for (auto [opcode, k_size, bits, sparse] : cases)
    for (uint32_t width : {32, 64})
      for (uint8_t signs : {0, 1, 2, 3})
        for (uint8_t clamp : {0, 1})
          ASSERT_NO_FATAL_FAILURE(
              check_rdna4_integer_matrix(opcode, k_size, bits, sparse, width, signs, clamp));
}
