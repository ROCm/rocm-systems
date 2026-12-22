// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rj_arith/detail/rj_arith_register.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_vector_exec.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <optional>

namespace rocjitsu::amdgpu::arith {

// Observe only the selected source lane. READFIRSTLANE selects lane zero when
// EXEC is zero; explicit READLANE indices wrap independently of EXEC.
template <bool First, typename Destination, typename Source>
inline void execute_read_lane(Wavefront &wave, uint64_t flags, const Destination &destination,
                              const Source &source, uint32_t lane = 0) {
  const uint64_t exec_mask = wave.exec();
  if constexpr (!First) {
    lane &= wave.wf_size() - 1;
  }
  RegisterAccess registers(wave);
  // Only generated sources opt in to direct access. A custom source may
  // identify a VGPR and still need its selected-lane callback.
  std::array<uint32_t, 64> values;
  const uint32_t *a = nullptr;
  if constexpr (requires { requires Source::kStaticRegisterAccess; }) {
    a = registers.try_read_ordinary_vgpr(source);
  }
  if (!a) {
    if constexpr (First) {
      lane = exec_mask ? std::countr_zero(exec_mask) : 0;
    }
    values[lane] = registers.read_scalar_selected_lane(source, lane);
    a = values.data();
  }
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result = 0;
  int status;
  if constexpr (First) {
    status =
        wave.wf_size() == 32
            ? rj_internal_arith_v_readfirstlane_b32_w32(flags, uint32_t(exec_mask), 0, &result, a)
            : rj_internal_arith_v_readfirstlane_b32_w64(flags, exec_mask, 0, &result, a);
  } else {
    status = wave.wf_size() == 32
                 ? rj_internal_arith_v_readlane_b32_w32(flags, 0, &result, a, lane)
                 : rj_internal_arith_v_readlane_b32_w64(flags, 0, &result, a, lane);
  }
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  if (RegisterAccess::has_static_backend(destination)) {
    registers.write_scalar(destination, result);
  } else {
    registers.write_scalar(static_cast<const Operand &>(destination), result);
  }
}

// WRITELANE ignores EXEC and vector destination masks. Stage its single result
// and use the scalar-lane writer, which also observes that independent write.
inline void execute_write_lane(Wavefront &wave, uint64_t flags, const Operand &destination,
                               const Operand &source, const Operand &selector) {
  RegisterAccess registers(wave);
  const uint32_t value = registers.read_scalar(source);
  const uint32_t lane = registers.read_scalar(selector) & (wave.wf_size() - 1);
  if (wave.instruction_execution_failed()) {
    return;
  }
  std::array<uint32_t, 64> result;
  uint32_t *d = result.data();
  const int status = wave.wf_size() == 32
                         ? rj_internal_arith_v_writelane_b32_w32(flags, 0, d, value, lane)
                         : rj_internal_arith_v_writelane_b32_w64(flags, 0, d, value, lane);
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  registers.write_scalar_selected_lane(destination, lane, result[lane]);
}

// Handle gfx1150's packed VOP1 halves on physical VGPRs when bulk access is permitted.
// Observed, delegated or out-of-allocation operands retain the logical operand path.
inline bool try_swap_gfx1150_packed_halves(Wavefront &wave, RegisterAccess &registers,
                                           uint64_t flags, uint64_t exec_mask,
                                           const Operand &destination, const Operand &source) {
  if (wave.instruction_execution_failed() || wave.cu().arch() != rocjitsu::IsaFamily::Rdna3_5 ||
      destination.delegate() || source.delegate() || destination.size_bits() != 16 ||
      source.size_bits() != 16 || !destination.reads_value() || !source.reads_value() ||
      !destination.is_writable() || !source.is_writable()) {
    return false;
  }
  const auto d_bytes = destination.register_byte_mask(), a_bytes = source.register_byte_mask();
  if ((d_bytes != 0x3 && d_bytes != 0xc) || (a_bytes != 0x3 && a_bytes != 0xc)) {
    return false;
  }
  const auto d_reg = destination.to_register_ref(), a_reg = source.to_register_ref();
  if (!d_reg || !a_reg || d_reg->cls != RegClass::VGPR || a_reg->cls != RegClass::VGPR) {
    return false;
  }
  const uint64_t halves = (d_bytes == 0xc ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0) |
                          (a_bytes == 0xc ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0);
  const uint32_t base = wave.vgpr_alloc().base;
  // These are normalized physical indices on gfx1150, which has no GPR_IDX mode.
  // Both acquisitions must succeed before the kernel can change either operand.
  auto status = registers.try_bulk_write_vgprs<1>(base + d_reg->index, 1, [&](uint32_t *const *d) {
    return registers.try_bulk_write_vgprs<1>(base + a_reg->index, 1, [&](uint32_t *const *a) {
      return wave.wf_size() == 32
                 ? rj_internal_arith_v_swap_b16_w32(flags, uint32_t(exec_mask), halves, d[0], a[0])
                 : rj_internal_arith_v_swap_b16_w64(flags, exec_mask, halves, d[0], a[0]);
    });
  });
  if (!status) {
    return false;
  }
  if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
  }
  return true;
}

// A plain word in the ordinary VGPR bank has the same physical address for
// reads and writes. CDNA5 can select an extended bank separately per operand.
inline std::optional<uint32_t> swap_vgpr(const Wavefront &wave, const Operand &operand) {
  const auto reg = operand.decoded_whole_vgpr();
  if (!reg || operand.size_bits() != 32) {
    return std::nullopt;
  }
  uint32_t index = *reg;
  if (wave.vgpr_msb_mode() && wave.cu().arch() == rocjitsu::IsaFamily::Cdna5) {
    index += wave.vgpr_msb_for_role(operand.vgpr_msb_role()) << 8;
  } else if (wave.vgpr_msb_mode() || !wave.vgpr_bank(false).contains(index)) {
    return std::nullopt;
  }
  return wave.vgpr_alloc().base + index;
}

// Acquire both writable registers before touching either. Observation, indexing
// and special register mappings retain the logical operand path.
template <typename Swap>
inline bool try_swap_in_place(Wavefront &wave, RegisterAccess &registers,
                              const Operand &destination, const Operand &source, uint64_t d_write,
                              uint64_t a_write, Swap swap) {
  if (wave.gpr_idx_en() || wave.instruction_execution_failed()) {
    return false;
  }
  const auto d_reg = swap_vgpr(wave, destination), a_reg = swap_vgpr(wave, source);
  if (!d_reg || !a_reg) {
    return false;
  }
  auto status =
      registers.try_masked_bulk_write_vgprs<1>(*d_reg, d_write, [&](uint32_t *const *d, uint64_t) {
        return registers.try_masked_bulk_write_vgprs<1>(
            *a_reg, a_write,
            [&](uint32_t *const *a, uint64_t) -> std::optional<int> { return swap(d, a); });
      });
  if (!status) {
    return false;
  }
  if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
  }
  return true;
}

// Exchange active lanes. Logical subword operands commit only the selected halves.
template <bool Half>
inline void execute_swap(Wavefront &wave, uint64_t flags, const Operand &destination,
                         const Operand &source) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  if constexpr (Half) {
    if (try_swap_gfx1150_packed_halves(wave, registers, flags, exec_mask, destination, source)) {
      return;
    }
  }
  const auto swap = [&](uint32_t *const *d, uint32_t *const *a) {
    if constexpr (Half) {
      return wave.wf_size() == 32
                 ? rj_internal_arith_v_swap_b16_w32(flags, uint32_t(exec_mask), 0, d[0], a[0])
                 : rj_internal_arith_v_swap_b16_w64(flags, exec_mask, 0, d[0], a[0]);
    } else {
      return wave.wf_size() == 32
                 ? rj_internal_arith_v_swap_b32_w32(flags, uint32_t(exec_mask), 0, d[0], a[0])
                 : rj_internal_arith_v_swap_b32_w64(flags, exec_mask, 0, d[0], a[0]);
    }
  };
  if constexpr (!Half) {
    if (try_swap_in_place(wave, registers, destination, source, exec_mask, exec_mask, swap)) {
      return;
    }
  }
  constexpr uint8_t bytes = Half ? 0x3 : 0xf;
  VectorInput32 old_d(registers, wave, destination, exec_mask, bytes);
  VectorInput32 old_a(registers, wave, source, exec_mask, bytes);
  if (wave.instruction_execution_failed()) {
    return;
  }
  std::array<uint32_t, 64> d_values, a_values;
  std::copy_n(old_d.data, wave.wf_size(), d_values.data());
  std::copy_n(old_a.data, wave.wf_size(), a_values.data());
  uint32_t *d = d_values.data(), *a = a_values.data();
  const int status = swap(&d, &a);
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  // Packed half operands expose physical storage, but their logical writes also
  // apply the encoded half selector. Raw storage views must not bypass it.
  if (!destination.supports_bulk_access() || !source.supports_bulk_access()) {
    for (unsigned lane = 0; lane < wave.wf_size(); ++lane) {
      if ((exec_mask >> lane) & 1) {
        registers.write_lane(destination, lane, d_values[lane]);
        registers.write_lane(source, lane, a_values[lane]);
      }
    }
    return;
  }
  auto output_d = registers.write_operand(destination, exec_mask, bytes);
  auto output_a = registers.write_operand(source, exec_mask, bytes);

  if (output_d.copy_from(0, d_values.data(), wave.wf_size(), exec_mask).failed()) {
    return;
  }
  if (output_a.copy_from(0, a_values.data(), wave.wf_size(), exec_mask).failed()) {
    return;
  }
}

// Exchange adjacent rows without requiring the source lane to be active.
// Read both operands before publishing either output; observation masks cover
// the opposite row consumed by each active destination.
template <int Stride>
inline void execute_active_permlane_swap(Wavefront &wave, uint64_t flags,
                                         const Operand &destination, const Operand &source,
                                         uint64_t exec_mask) {
  uint64_t low_rows = Stride == 16 ? 0x0000ffff0000ffffULL : 0x00000000ffffffffULL;
  uint64_t a_write = exec_mask & low_rows, d_write = exec_mask & ~low_rows;
  RegisterAccess registers(wave);
  // The kernel reads both rows before either store, even if A and D alias.
  const auto swap_rows = [&](uint32_t *const *d, uint32_t *const *a) {
    if constexpr (Stride == 16) {
      return wave.wf_size() == 32
                 ? rj_internal_arith_v_permlane16_swap_b32_w32(flags, uint32_t(exec_mask), 0, d[0],
                                                               a[0])
                 : rj_internal_arith_v_permlane16_swap_b32_w64(flags, exec_mask, 0, d[0], a[0]);
    } else {
      return rj_internal_arith_v_permlane32_swap_b32_w64(flags, exec_mask, 0, d[0], a[0]);
    }
  };
  if (try_swap_in_place(wave, registers, destination, source, d_write, a_write, swap_rows)) {
    return;
  }
  VectorInput32 old_a(registers, wave, source, d_write >> Stride);
  VectorInput32 old_d(registers, wave, destination, a_write << Stride);
  if (wave.instruction_execution_failed()) {
    return;
  }
  // In-place execution requires each consumed input to match its writable storage.
  const auto direct = registers.try_bulk_write_operand(
      destination, d_write, [&](uint32_t *const *d, uint64_t) -> std::optional<int> {
        if (a_write && old_d.data != d[0]) {
          return std::nullopt;
        }
        return registers.try_bulk_write_operand(
            source, a_write, [&](uint32_t *const *a, uint64_t) -> std::optional<int> {
              if (d_write && old_a.data != a[0]) {
                return std::nullopt;
              }
              return swap_rows(d, a);
            });
      });
  if (direct) {
    if (*direct != RJ_INTERNAL_ARITH_SUCCESS) {
      wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    }
    return;
  }
  std::array<uint32_t, 64> a_values, d_values;
  std::copy_n(old_a.data, wave.wf_size(), a_values.data());
  std::copy_n(old_d.data, wave.wf_size(), d_values.data());
  uint32_t *a = a_values.data(), *d = d_values.data();
  const int status = swap_rows(&d, &a);
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (unsigned lane = 0; lane < wave.wf_size(); ++lane) {
    if ((a_write >> lane) & 1) {
      registers.write_lane(source, lane, a_values[lane]);
    }
    if ((d_write >> lane) & 1) {
      registers.write_lane(destination, lane, d_values[lane]);
    }
  }
}

template <int Stride>
inline void execute_permlane_swap(Wavefront &wave, uint64_t flags, const Operand &destination,
                                  const Operand &source) {
  const uint64_t raw_exec = wave.exec_raw();
  if (!raw_exec) {
    return;
  }
  // The write mask excludes lanes beyond the wave width, including Wave32 EXEC_HI.
  const uint64_t exec_mask = raw_exec & wave.vgpr_write_mask();
  if (exec_mask && wave.wf_size() > Stride) {
    execute_active_permlane_swap<Stride>(wave, flags, destination, source, exec_mask);
  }
}

// Retain scalar group_width access and active-lane source observation for index generation.
inline void execute_permlane_index(Wavefront &wave, uint64_t flags, const Operand &destination,
                                   const Operand &source, const Operand &width_operand) {
  RegisterAccess registers(wave);
  uint32_t group_width = registers.read_scalar(width_operand);
  uint64_t exec_mask = wave.exec();
  if (!exec_mask || wave.instruction_execution_failed()) {
    return;
  }
  if (!width_operand.is_vgpr() && (!group_width || (group_width & (group_width - 1)))) {
    wave.report_undefined_behavior("permlane group width is not a power of two");
  }
  VectorInput32 a(registers, wave, source, exec_mask);
  write_vector32_result(
      wave, registers, destination, exec_mask, [&](uint32_t *d, uint64_t write_mask) {
        return wave.wf_size() == 32
                   ? rj_internal_arith_v_permlane_idx_gen_b32_w32(flags, uint32_t(write_mask), 0, d,
                                                                  a.data, group_width)
                   : rj_internal_arith_v_permlane_idx_gen_b32_w64(flags, write_mask, 0, d, a.data,
                                                                  group_width);
      });
}

// Wave32 is a no-op without operand access. Wave64 reads the opposite half,
// including inactive source lanes, and masks destination stores normally.
inline void execute_permlane64(Wavefront &wave, uint64_t flags, const Operand &destination,
                               const Operand &source) {
  if (wave.wf_size() == 32) {
    if (rj_internal_arith_v_permlane64_b32_w32(flags, 0, nullptr, nullptr) !=
        RJ_INTERNAL_ARITH_SUCCESS) {
      wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    }
    return;
  }
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, (exec_mask << 32) | (exec_mask >> 32));
  write_vector32_result(
      wave, registers, destination, exec_mask, [&](uint32_t *d, uint64_t write_mask) {
        return rj_internal_arith_v_permlane64_b32_w64(flags, write_mask, 0, d, a.data);
      });
}

// Permutation arithmetic stays in rj-arith. The observed/staged path calculates the
// destination write mask separately, since an unreadable source without FI or
// BOUND_CTRL preserves D and must not produce a write notification.
template <bool Cross, bool Variable, typename Wave32, typename Wave64>
inline void execute_permlane16(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                               uint64_t modifiers, const Operand &destination,
                               const Operand &source, const Operand &indices_or_lo,
                               const Operand *high = nullptr) {
  const uint64_t exec_mask = wave.exec();
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  std::optional<VectorInput32> indices;
  uint32_t lo = 0, hi = 0;
  if constexpr (Variable) {
    indices.emplace(registers, wave, indices_or_lo, exec_mask);
  } else {
    if (exec_mask & 0x00ff00ff00ff00ffULL) {
      lo = registers.read_scalar(indices_or_lo);
    }
    if (exec_mask & 0xff00ff00ff00ff00ULL) {
      hi = registers.read_scalar(*high);
    }
  }
  if (wave.instruction_execution_failed()) {
    return;
  }
  const auto permutation = valu_permutation_lanes(
      Cross ? ValuPermutation::X16 : ValuPermutation::Perm16, exec_mask, wave.wf_size(), 16, true,
      modifiers & RJ_INTERNAL_ARITH_PERMLANE_FI, modifiers & RJ_INTERNAL_ARITH_PERMLANE_BOUND_CTRL,
      [&](unsigned lane) {
        return Variable ? indices->data[lane] : ((lane & 8 ? hi : lo) >> ((lane & 7) * 4));
      });
  VectorInput32 a(registers, wave, source, permutation.read);
  const auto invoke = [&](uint32_t *d) {
    if constexpr (Variable) {
      return wave.wf_size() == 32
                 ? wave32(flags, uint32_t(exec_mask), modifiers, d, a.data, indices->data)
                 : wave64(flags, exec_mask, modifiers, d, a.data, indices->data);
    } else {
      return wave.wf_size() == 32 ? wave32(flags, uint32_t(exec_mask), modifiers, d, a.data, lo, hi)
                                  : wave64(flags, exec_mask, modifiers, d, a.data, lo, hi);
    }
  };
  // Unobserved ordinary destinations keep direct masked writes from rj-arith.
  if ((exec_mask & wave.vgpr_write_mask()) == exec_mask) {
    auto status = registers.try_bulk_write_operand(
        destination, exec_mask, [&](uint32_t *const *d, uint64_t) { return invoke(d[0]); });
    if (status) {
      if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
        wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
      }
      return;
    }
  }
  const uint64_t write_mask = permutation.write & wave.vgpr_write_mask();
  if (!write_mask) {
    return;
  }
  write_vector32_result(
      wave, registers, destination, write_mask, [&](uint32_t *d, uint64_t) { return invoke(d); },
      /*allow_direct=*/false);
}

// Observe the selected source lanes, including inactive sources, before allowing
// direct masked output. Decoder operands retain scalar and subword interpretation.
template <ValuPermutation Kind, typename Wave32, typename Wave64>
inline void execute_group_permutation(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                                      const Operand &destination, const Operand &source,
                                      uint32_t selector, uint32_t group_width) {
  uint64_t exec_mask = wave.exec();
  if (!exec_mask) {
    return;
  }
  uint64_t read_mask = 0;
  for (unsigned lane = 0; lane < wave.wf_size(); ++lane) {
    if ((exec_mask >> lane) & 1) {
      unsigned selected =
          valu_permutation_source(Kind, lane, selector, group_width, wave.wf_size());
      if (selected < wave.wf_size()) {
        read_mask |= uint64_t{1} << selected;
      }
    }
  }
  RegisterAccess registers(wave);
  VectorInput32 input(registers, wave, source, read_mask);
  write_vector32_result(
      wave, registers, destination, exec_mask & wave.vgpr_write_mask(),
      [&](uint32_t *d, uint64_t write_mask) {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), 0, d, input.data, selector, group_width)
                   : wave64(flags, write_mask, 0, d, input.data, selector, group_width);
      });
}

// Resolve numeric operand widths before invoking the packed permutation. Stage
// all result words so aliases and observed multi-register writes remain ordered.
template <int Bits, typename Wave32, typename Wave64, typename Destination>
inline void execute_packed_permutation(Wavefront &wave, Wave32 wave32, Wave64 wave64,
                                       uint64_t flags, const Destination &destination,
                                       const Operand &source_a, const Operand &source_b,
                                       const Operand &source_c) {
  uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  std::conditional_t<Bits == 8, VectorInput64, VectorInput32> a(registers, wave, source_a,
                                                                exec_mask);
  std::conditional_t<Bits == 4, VectorInput32, VectorInput64> b(registers, wave, source_b,
                                                                exec_mask);
  VectorInput64 c(registers, wave, source_c, exec_mask);
  if (wave.instruction_execution_failed()) {
    return;
  }
  std::array<uint32_t, 64> result[Bits / 2]{};
  uint32_t *d[Bits / 2];
  for (int word = 0; word < Bits / 2; ++word) {
    d[word] = result[word].data();
  }
  int status =
      wave.wf_size() == 32
          ? wave32(flags, uint32_t(exec_mask), 0, d, a.operand(), b.operand(), c.data.data())
          : wave64(flags, exec_mask, 0, d, a.operand(), b.operand(), c.data.data());
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  // Preserve the concrete ISA operand when adjusting its register index.
  Destination output = destination;
  output.size_bits_ = 32;
  for (int word = 0; word < Bits / 2; ++word) {
    output.encoding_value_ = destination.encoding_value_ + word;
    auto view = registers.write_operand(output, exec_mask);
    if (view.copy_from(0, d[word], wave.wf_size(), exec_mask).failed()) {
      return;
    }
  }
}

} // namespace rocjitsu::amdgpu::arith
