// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Wide scaled conversion bridges validate register ranges, borrow observed
// inputs, and publish only successfully computed active-lane results.
#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_vector_exec.h"
#include <array>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace rocjitsu::amdgpu::arith {
// Read the scale before data: exponent-255 lanes do not depend on seeds, and only
// signed finite-only narrowing (FP4) depends on source sign bits there.
// PairA describes FP4 stochastic pairs; PairD describes packed FP32 widening.
template <bool Narrow, bool Ternary, bool PairA = false, bool PairD = false,
          bool SignedSpecialScale = false, bool SeedB = false, typename Wave32, typename Wave64>
inline void execute_scaled_conversion(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                                      uint64_t modifiers, const Operand &destination,
                                      const Operand &source_a, const Operand *source_b,
                                      const Operand &scale_operand, uint8_t source_bytes,
                                      uint8_t destination_bytes, bool narrow_a = false,
                                      bool bf16_a = false) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 scale(registers, wave, scale_operand, exec_mask);
  uint64_t data_mask = exec_mask;
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (((scale.data[lane] >> 23) & 255) == 255) {
      data_mask &= ~(1ULL << lane);
    }
  }
  const bool observe_special_data =
      SignedSpecialScale || (Narrow &&
                             (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
                                 RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS &&
                             (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) != 0);
  const uint64_t a_mask = observe_special_data ? exec_mask : data_mask;
  const uint64_t b_mask = (observe_special_data && !SeedB) ? exec_mask : data_mask;
  using Input = std::conditional_t<PairA, VectorInput64, PackedFloatInput>;
  // Paired input uses all bytes; the single-register form selects its encoded bytes.
  auto read_a = [&]() {
    if constexpr (PairA) {
      return Input(registers, wave, source_a, a_mask);
    } else {
      return Input(registers, wave, source_a, a_mask, narrow_a, /*replicate=*/false, bf16_a,
                   source_bytes);
    }
  };
  Input a = read_a();
  std::optional<VectorInput32> b;
  if constexpr (Ternary) {
    b.emplace(registers, wave, *source_b, b_mask);
  }
  uint32_t causes = 0;
  auto invoke = [&](auto d, uint64_t lanes) {
    causes = 0;
    if constexpr (Ternary) {
      if constexpr (std::is_invocable_v<Wave32, uint64_t, uint32_t, uint64_t, decltype(d),
                                        decltype(a.operand()), const uint32_t *, const uint32_t *,
                                        uint32_t *>) {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(lanes), modifiers, d, a.operand(), b->data, scale.data,
                            &causes)
                   : wave64(flags, lanes, modifiers, d, a.operand(), b->data, scale.data, &causes);
      } else {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(lanes), modifiers, d, a.operand(), b->data, scale.data)
                   : wave64(flags, lanes, modifiers, d, a.operand(), b->data, scale.data);
      }
    } else {
      if constexpr (std::is_invocable_v<Wave32, uint64_t, uint32_t, uint64_t, decltype(d),
                                        decltype(a.operand()), const uint32_t *, uint32_t *>) {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(lanes), modifiers, d, a.operand(), scale.data, &causes)
                   : wave64(flags, lanes, modifiers, d, a.operand(), scale.data, &causes);
      } else {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(lanes), modifiers, d, a.operand(), scale.data)
                   : wave64(flags, lanes, modifiers, d, a.operand(), scale.data);
      }
    }
  };
  const bool wrote = [&] {
    if constexpr (PairD) {
      return write_vector64_result(wave, registers, destination, exec_mask, invoke);
    } else {
      return write_vector32_result(wave, registers, destination, exec_mask, invoke,
                                   /*allow_direct=*/destination_bytes == 0xf || Narrow,
                                   destination_bytes, /*preserve_destination=*/Narrow);
    }
  }();
  if (wrote && causes && !wave.instruction_execution_failed()) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Widen packed narrow registers using pre-resolved physical A/D bases.
// ByteScale selects gfx1250 PK8/PK16 and E8M0; special scales emit canonical NaN
// without reading source-A data on exponent-255 lanes. Decoded E8M0 lane/byte
// selection is gathered here so the arithmetic API consumes one selected scale per data lane.
// Decoders provide at most six input registers and 32 output registers.
template <bool ByteScale = false, typename Wave32, typename Wave64>
inline void execute_wide_scaled_widen(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                                      uint32_t destination, uint32_t source, const Operand &scale,
                                      uint32_t output_words, uint64_t mode = 0,
                                      uint32_t input_words = ByteScale ? 3 : 6,
                                      CvtScaleSelection selection = {}) {
  uint64_t exec_mask =
      wave.exec() & wave.vgpr_write_mask() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  RegisterAccess registers(wave);
  if (!exec_mask || wave.instruction_execution_failed() ||
      !registers.owns_vgpr_range(source, input_words) ||
      !registers.owns_vgpr_range(destination, output_words)) {
    return;
  }
  std::array<uint32_t, 64> selected_scales{};
  std::optional<VectorInput32> b;
  const uint32_t *scale_data;
  uint64_t data_mask = exec_mask;
  if constexpr (ByteScale) {
    // Each data half-wave shares a source half-wave and one observed scale byte.
    for (uint32_t half = 0; half < 2; ++half) {
      const uint64_t half_mask = exec_mask & (0xffffULL << (16 * half));
      if (!half_mask) {
        continue;
      }
      const unsigned byte = selection.byte(16 * half);
      const uint64_t read_mask = ((half_mask >> (16 * half)) << selection.lane_base);
      auto scales = registers.read_operand(scale, read_mask, 1u << byte);
      for (uint32_t lane = 16 * half; lane < 16 * (half + 1); ++lane) {
        if ((half_mask >> lane) & 1) {
          selected_scales[lane] = (scales.lane(selection.lane(lane)) >> (8 * byte)) & 0xff;
        }
      }
    }
    scale_data = selected_scales.data();
  } else {
    b.emplace(registers, wave, scale, exec_mask);
    scale_data = b->data;
    for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
      if (((scale_data[lane] >> 23) & 255) == 255) {
        data_mask &= ~(1ULL << lane);
      }
    }
  }
  if (wave.instruction_execution_failed()) {
    return;
  }
  std::array<uint32_t, 64> zero_words{};
  std::optional<decltype(registers.read_vgpr_region(source, input_words, data_mask))> input;
  std::array<const uint32_t *, 6> a;
  if (data_mask) {
    input.emplace(registers.read_vgpr_region(source, input_words, data_mask));
    for (uint32_t reg = 0; reg < input_words; ++reg) {
      auto lanes = input->lanes(reg);
      if (lanes.failed()) {
        return;
      }
      a[reg] = lanes.value().data();
    }
  } else {
    for (uint32_t reg = 0; reg < input_words; ++reg) {
      a[reg] = zero_words.data();
    }
  }
  uint32_t causes = 0;
  auto invoke = [&](uint32_t *const *d) {
    causes = 0;
    if constexpr (std::is_invocable_v<Wave32, uint64_t, uint32_t, uint64_t, uint32_t *const *,
                                      const uint32_t *, const uint32_t *>) {
      return wave32(flags, uint32_t(exec_mask), mode, d, a[0], scale_data);
    } else if constexpr (ByteScale) {
      return wave32(flags, uint32_t(exec_mask), mode, d, a.data(), scale_data);
    } else if constexpr (std::is_invocable_v<Wave32, uint64_t, uint32_t, uint64_t,
                                             uint32_t *const *, const uint32_t *const *,
                                             const uint32_t *, uint32_t *>) {
      return wave.wf_size() == 32
                 ? wave32(flags, uint32_t(exec_mask), mode, d, a.data(), scale_data, &causes)
                 : wave64(flags, exec_mask, mode, d, a.data(), scale_data, &causes);
    } else {
      return wave.wf_size() == 32
                 ? wave32(flags, uint32_t(exec_mask), mode, d, a.data(), scale_data)
                 : wave64(flags, exec_mask, mode, d, a.data(), scale_data);
    }
  };
  if (auto status = registers.try_bulk_write_vgprs<32>(destination, output_words, invoke)) {
    if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
      wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    } else if (causes && !wave.instruction_execution_failed()) {
      wave.set_trapsts(wave.trapsts() | causes);
      wave.raise_alu_causes(causes);
    }
    return;
  }
  // Observed writes are transactional. Only lanes in exec_mask are initialized
  // by the API and subsequently published; other lanes need no scratch copy.
  std::array<std::array<uint32_t, 64>, 32> result;
  std::array<uint32_t *, 32> d;
  for (uint32_t reg = 0; reg < output_words; ++reg) {
    d[reg] = result[reg].data();
  }
  if (invoke(d.data()) != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  auto output = registers.write_vgpr_region(destination, output_words, exec_mask);
  for (uint32_t reg = 0; reg < output_words; ++reg) {
    for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
      if ((exec_mask >> lane) & 1) {
        output.set_lane(reg, lane, result[reg][lane]);
      }
    }
  }
  if (causes && !wave.instruction_execution_failed()) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}
// Narrow 32 elements into six registers. Interleaved FP32 RNE consumes A16/B16;
// other gfx950 forms consume A16 or A32 and optionally a stochastic seed.
// gfx1250 narrows eight or 16 elements into one to three registers.
// Every active lane writes its result; special-scale lanes do not observe seeds.
template <bool Ternary, bool Gfx1250 = false, int OutputWords = Gfx1250 ? 3 : 6, typename Wave32,
          typename Wave64>
void execute_wide_scaled_narrow(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                                uint32_t destination, uint32_t source_a, uint32_t source_b,
                                uint32_t input_words, bool interleaved, const Operand *seed_operand,
                                const Operand &scale_operand) {
  constexpr uint32_t output_words = OutputWords;
  uint64_t exec_mask =
      wave.exec() & wave.vgpr_write_mask() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  RegisterAccess registers(wave);
  if (!exec_mask || wave.instruction_execution_failed() ||
      !registers.owns_vgpr_range(source_a, input_words) ||
      (interleaved && !registers.owns_vgpr_range(source_b, 16)) ||
      !registers.owns_vgpr_range(destination, output_words)) {
    return;
  }
  VectorInput32 scale(registers, wave, scale_operand, exec_mask);
  uint64_t seed_mask = exec_mask;
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (!Gfx1250 && ((scale.data[lane] >> 23) & 255) == 255) {
      seed_mask &= ~(1ULL << lane);
    }
  }
  if (wave.instruction_execution_failed()) {
    return;
  }
  auto input = registers.read_vgpr_region(source_a, input_words, exec_mask);
  std::array<const uint32_t *, 32> a;
  for (uint32_t reg = 0; reg < input_words; ++reg) {
    auto lanes = input.lanes(reg);
    if (lanes.failed()) {
      return;
    }
    a[reg] = lanes.value().data();
  }
  std::array<const uint32_t *, 16> b;
  std::optional<VectorInput32> seed;
  if (interleaved) {
    auto second = registers.read_vgpr_region(source_b, 16, exec_mask);
    for (uint32_t reg = 0; reg < 16; ++reg) {
      auto lanes = second.lanes(reg);
      if (lanes.failed()) {
        return;
      }
      b[reg] = lanes.value().data();
    }
  } else if (seed_operand) {
    seed.emplace(registers, wave, *seed_operand, seed_mask);
    b[0] = seed->data;
  }
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t causes = 0;
  auto invoke = [&](uint32_t *const *words) {
    causes = 0;
    auto d = [&] {
      if constexpr (OutputWords == 1) {
        return words[0];
      } else {
        return words;
      }
    }();
    auto run = [&](auto function, auto mask) {
      if constexpr (!Ternary) {
        if constexpr (std::is_invocable_v<decltype(function), uint64_t, decltype(mask), uint64_t,
                                          decltype(d), decltype(a.data()), const uint32_t *,
                                          uint32_t *>) {
          return function(flags, mask, 0, d, a.data(), scale.data, &causes);
        } else {
          return function(flags, mask, 0, d, a.data(), scale.data);
        }
      } else if constexpr (std::is_invocable_v<decltype(function), uint64_t, decltype(mask),
                                               uint64_t, decltype(d), decltype(a.data()),
                                               decltype(b.data()), const uint32_t *, uint32_t *>) {
        // Interleaved FP32 consumes a second data tuple and reports status.
        return function(flags, mask, 0, d, a.data(), b.data(), scale.data, &causes);
      } else if constexpr (std::is_invocable_v<decltype(function), uint64_t, decltype(mask),
                                               uint64_t, decltype(d), decltype(a.data()),
                                               decltype(b.data()), const uint32_t *>) {
        return function(flags, mask, 0, d, a.data(), b.data(), scale.data);
      } else if constexpr (std::is_invocable_v<decltype(function), uint64_t, decltype(mask),
                                               uint64_t, decltype(d), decltype(a.data()),
                                               const uint32_t *, const uint32_t *, uint32_t *>) {
        return function(flags, mask, 0, d, a.data(), b[0], scale.data, &causes);
      } else {
        return function(flags, mask, 0, d, a.data(), b[0], scale.data);
      }
    };
    if constexpr (Gfx1250) {
      return run(wave32, uint32_t(exec_mask));
    } else {
      return wave.wf_size() == 32 ? run(wave32, uint32_t(exec_mask)) : run(wave64, exec_mask);
    }
  };
  if (auto status =
          registers.try_bulk_write_vgprs<output_words>(destination, output_words, invoke)) {
    if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
      wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    } else if (causes && !wave.instruction_execution_failed()) {
      wave.set_trapsts(wave.trapsts() | causes);
      wave.raise_alu_causes(causes);
    }
    return;
  }
  // Observers receive writes only after successful arithmetic, with no reads
  // of inactive destination storage. gfx950 special-scale lanes remain excluded.
  std::array<std::array<uint32_t, 64>, output_words> result;
  std::array<uint32_t *, output_words> d;
  for (uint32_t reg = 0; reg < output_words; ++reg) {
    d[reg] = result[reg].data();
  }
  if (invoke(d.data()) != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  auto output = registers.write_vgpr_region(destination, output_words, exec_mask);
  for (uint32_t reg = 0; reg < output_words; ++reg) {
    for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
      if ((exec_mask >> lane) & 1) {
        output.set_lane(reg, lane, result[reg][lane]);
      }
    }
  }
  if (causes && !wave.instruction_execution_failed()) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}
} // namespace rocjitsu::amdgpu::arith
