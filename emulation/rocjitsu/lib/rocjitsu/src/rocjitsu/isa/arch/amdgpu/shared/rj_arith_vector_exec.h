// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Generated vector handlers pass entry points from these operation families.
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_arith/detail/rj_arith_dot.h"
#include "rj_arith/detail/rj_arith_graphics.h"
#include "rj_arith/detail/rj_arith_integer.h"
#include "rj_arith/detail/rj_arith_register.h"
#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/isa/arch/amdgpu/shared/dpp_sdwa_ops.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_resolve.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "util/data_types.h"

#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <optional>

namespace rocjitsu::amdgpu::arith {

// Both encodings copy between whole physical VGPRs. The caller supplies the
// half selectors from VOP1 register bit 7 or the VOP3 OPSEL field.
inline bool try_move_vgpr_half(Wavefront &wave, const Operand &destination, const Operand &source,
                               uint64_t modifiers) {
  if (source.delegate() || destination.delegate() || wave.cu().observes_register_access() ||
      wave.instruction_execution_failed() || !wave.exec()) {
    return false;
  }
  RegisterAccess registers(wave);
  const auto input = registers.read_operand_region(source, wave.exec());
  const auto output = registers.destination_register(destination);
  if (!input || !output) {
    return false;
  }
  auto lanes = input->lanes();
  if (lanes.failed()) {
    return false;
  }
  const uint32_t *values = lanes.value().data();
  const auto flags = wave.cu().arithmetic_flags();
  const uint32_t base = wave.vgpr_alloc().base + output->index;
  auto status = registers.try_bulk_write_vgprs<1>(base, 1, [&](uint32_t *const *d) {
    return wave.wf_size() == 32
               ? rj_internal_arith_v_mov_b16_w32(flags, uint32_t(wave.exec()), modifiers, d,
                                                 &values)
               : rj_internal_arith_v_mov_b16_w64(flags, wave.exec(), modifiers, d, &values);
  });
  if (!status) {
    return false;
  }
  if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
  }
  return true;
}

// Plain VOP2 has a one-word count or mask and a one- or two-VGPR value.
// Borrow allocated registers, and broadcast a uniform operand once for the whole
// wave, including when the count is an inline constant.
template <size_t Words, bool HasVgprMsb = false, typename Wave32, typename Wave64>
inline bool try_vop2_logic(Wavefront &wave, uint32_t selector, const Operand &source,
                           const Operand &value, const Operand &destination, Wave32 wave32,
                           Wave64 wave64) {
  const bool vector_source = selector >= 256;
  const bool inline_integer = selector >= 128 && selector <= 192;
  if ((!vector_source && !inline_integer && selector >= kFlatScratchSelectorFirst &&
       selector != 255) ||
      source.delegate() || value.delegate() || destination.delegate() || wave.gpr_idx_en() ||
      wave.cu().observes_register_access() || wave.instruction_execution_failed()) {
    return false;
  }
  const uint64_t exec = wave.exec();
  if (!exec) {
    return true;
  }
  uint32_t count_reg = selector - 256;
  uint32_t src = value.encoding_value(), dst = destination.encoding_value();
  auto bank = wave.vgpr_bank(false);
  if constexpr (HasVgprMsb) {
    // Each encoded register names the first word of a tuple in its own bank.
    count_reg += wave.vgpr_msb_for_role(VgprMsbRole::Src0) << 8;
    src += wave.vgpr_msb_for_role(VgprMsbRole::Src1) << 8;
    dst += wave.vgpr_msb_for_role(VgprMsbRole::Dst) << 8;
    bank = {0, wave.num_vgprs()};
  }
  if (!bank.contains(src, Words) || !bank.contains(dst, Words) ||
      (vector_source && !bank.contains(count_reg))) {
    return false;
  }
  RegisterAccess registers(wave);
  const uint32_t base = wave.vgpr_alloc().base;
  alignas(64) std::array<uint32_t, 64> broadcast;
  const uint32_t *a;
  if (vector_source) {
    a = registers.try_bulk_read_vgpr(base + count_reg);
  } else {
    const uint32_t scalar = inline_integer ? selector - 128 : registers.read_lane(source, 0);
    if (wave.instruction_execution_failed()) {
      return true;
    }
    broadcast.fill(scalar);
    a = broadcast.data();
  }
  std::array<const uint32_t *, Words> b;
  for (size_t word = 0; word < Words; ++word) {
    b[word] = registers.try_bulk_read_vgpr(base + src + word);
  }
  const auto flags = wave.cu().arithmetic_flags();
  auto status = registers.try_masked_bulk_write_vgprs<Words>(
      base + dst, exec, [&](uint32_t *const *d, uint64_t mask) {
        return wave.wf_size() == 32 ? wave32(flags, uint32_t(mask), 0, d, &a, b.data())
                                    : wave64(flags, mask, 0, d, &a, b.data());
      });
  if (!status) {
    return false;
  }
  if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
  }
  return true;
}

// A normal VGPR uses observed storage directly. Uniform, subword or delegated
// operands use scratch storage; their existing implementation owns routing.
class VectorInput32 {
public:
  VectorInput32(RegisterAccess &registers, Wavefront &wave, const Operand &operand,
                uint64_t exec_mask, uint8_t byte_mask = 0xF) {
    // A uniform fallback would otherwise read its SGPR even with no consuming
    // lanes.
    if (!exec_mask) {
      values_.fill(0);
      data = values_.data();
      return;
    }
    if (byte_mask == 0xF) {
      if (auto value = registers.try_read_uniform_word(operand)) {
        values_.fill(*value);
        data = values_.data();
        return;
      }
    }
    const bool bulk = operand.decoded_whole_vgpr().has_value() || operand.supports_bulk_access();
    if (bulk && byte_mask == 0xF) {
      if (operand.size_bits() == 32 && !operand.delegate()) {
        if (const auto reg = operand.decoded_vgpr()) {
          // A word extracted from a tuple can retain the tuple's decoded base
          // even after its selector advances. Resolve those words individually.
          if (reg->width == 1 && !wave.gpr_idx_en() && !wave.vgpr_msb_mode() &&
              wave.vgpr_bank(false).contains(reg->index)) {
            data = registers.try_bulk_read_vgpr(wave.vgpr_alloc().base + reg->index);
            if (data) {
              return;
            }
          }
        } else if (static_cast<uint32_t>(operand.encoding_value()) < 256 &&
                   operand.has_register_selector()) {
          // The scalar half of the source selector space is uniform. Resolve
          // the lane value once, retaining SGPR observation and alias handling.
          values_.fill(registers.read_lane(operand, 0));
          data = values_.data();
          return;
        }
      }
      if (auto region = registers.read_operand_region(operand, exec_mask)) {
        auto lanes = region->lanes(0);
        if (lanes.succeeded()) {
          // The span refers to CU storage (or a static zero buffer), not the
          // view.
          data = lanes.value().data();
        } else {
          values_.fill(0);
          data = values_.data();
        }
        return;
      }
    }
    if (bulk) {
      auto view = registers.read_operand(operand, exec_mask, byte_mask);
      view.copy_to(values_.data(), 0, wave.wf_size());

    } else {
      values_.fill(0);
      registers.read_active_lanes(operand, exec_mask, values_.data());
    }
    data = values_.data();
  }

  // The packed integer API accepts half selectors and clamp. Materialize a
  // signed source before the call so two copies of one selected half can
  // receive different signs. Other operands can still use their direct views.
  void apply_packed_integer_signs(uint32_t lanes, unsigned index, uint32_t negations,
                                  uint64_t &modifiers) {
    const uint32_t signs = (negations >> index) & 0x00010001u;
    if (!signs) {
      return;
    }
    const uint64_t low_high = RJ_INTERNAL_ARITH_PK_LO_A_HIGH << index;
    const uint64_t high_low = RJ_INTERNAL_ARITH_PK_HI_A_LOW << index;
    for (unsigned lane = 0; lane < lanes; ++lane) {
      values_[lane] = select_packed_halves(data[lane], (modifiers & low_high) != 0,
                                           (modifiers & high_low) == 0, 0, signs);
    }
    data = values_.data();
    modifiers &= ~(low_high | high_low);
  }

  // CDNA ALIGN selects the count byte before the shared arithmetic call.
  void select_byte(uint32_t lanes, unsigned byte) {
    if (!byte) {
      return;
    }
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      values_[lane] = data[lane] >> (8 * byte);
    }
    data = values_.data();
  }

  const uint32_t *data;

private:
  alignas(64) std::array<uint32_t, 64> values_;
};

// rj-arith represents each 64-bit lane as low/high words in two separate VGPRs.
class VectorInput64 {
public:
  VectorInput64(RegisterAccess &registers, Wavefront &wave, const Operand &operand,
                uint64_t exec_mask, bool packed_words = false,
                ScalarPairMode scalar_mode = ScalarPairMode::Preserve) {
    if (!exec_mask) {
      broadcast(0);
      return;
    }
    if (!packed_words && operand.size_bits() == 64 &&
        operand.decoded_scalar_encoding() == Operand::ScalarEncoding::Selector) {
      const auto selector = static_cast<uint32_t>(operand.encoding_value());
      if (selector < kFlatScratchSelectorFirst || (selector >= 128 && selector <= 208) ||
          is_inline_float_src(selector)) {
        // Keep numeric widening and register-pair observation in the ISA resolver.
        broadcast(resolve_src_scalar64(wave, selector, scalar_m0_selector(wave.cu().arch())));
        return;
      }
    }
    if (auto reg = operand.decoded_whole_vgpr(); reg && operand.size_bits() == 64 &&
                                                 !wave.gpr_idx_en() && !wave.vgpr_msb_mode() &&
                                                 wave.vgpr_bank(false).contains(*reg, 2)) {
      // Partial tuples may remap either word. Only borrow a complete, unobserved pair.
      const auto base = wave.vgpr_alloc().base + *reg;
      if (registers.owns_vgpr_range(base, 2)) {
        data = {registers.try_bulk_read_vgpr(base), registers.try_bulk_read_vgpr(base + 1)};
        if (data[0] && data[1]) {
          return;
        }
      }
    }
    if (auto region = registers.read_operand_region(operand, exec_mask, 2)) {
      auto lo = region->lanes(0);
      auto hi = region->lanes(1);
      if (lo.succeeded() && hi.succeeded()) {
        data = {lo.value().data(), hi.value().data()};
      } else {
        broadcast(0);
      }
      return;
    }
    if (packed_words) {
      // Packed inline constants replicate their FP32 bits, rather than widening
      // to a numeric 64-bit value. Delegated operands retain pair32 routing.
      // A physical SGPR has the same value for every active lane. Preserve
      // individual reads for delegates and register observers.
      const auto reg = operand.to_register_ref();
      if (operand.const_value() || (!operand.delegate() && !wave.cu().observes_register_access() &&
                                    reg && reg->cls == RegClass::SGPR)) {
        const auto value =
            registers.read_lane_pair32(operand, std::countr_zero(exec_mask), scalar_mode);
        values_[0].fill(value.lo);
        values_[1].fill(value.hi);
      } else {
        values_[0].fill(0);
        values_[1].fill(0);
        for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
          if ((exec_mask >> lane) & 1) {
            const auto value = registers.read_lane_pair32(operand, lane, scalar_mode);
            values_[0][lane] = value.lo;
            values_[1][lane] = value.hi;
          }
        }
      }
      data = {values_[0].data(), values_[1].data()};
      return;
    }
    // A numeric 64-bit operand widens its scalar constant once; the packed
    // pair32 accessor instead repeats a 32-bit inline constant in both words.
    if (operand.const_value()) {
      broadcast(registers.read_lane64(operand, 0));
      return;
    }
    if (operand.supports_bulk_access()) {
      // Numeric scalar sources (including SCC) are widened, not replicated
      // pairs.
      auto view = registers.read_operand64(operand, exec_mask);
      if (!view.has_storage()) {
        broadcast(view.lane(0));
        return;
      }
      view.copy_words_to(values_[0].data(), values_[1].data(), 0, wave.wf_size());
    } else {
      values_[0].fill(0);
      values_[1].fill(0);
      for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
        if (!(exec_mask & (uint64_t{1} << lane))) {
          continue;
        }
        const uint64_t value = registers.read_lane64(operand, lane);
        values_[0][lane] = uint32_t(value);
        values_[1][lane] = uint32_t(value >> 32);
      }
    }
    data = {values_[0].data(), values_[1].data()};
  }

  std::array<const uint32_t *, 2> data;

private:
  void broadcast(uint64_t value) {
    values_[0].fill(uint32_t(value));
    values_[1].fill(uint32_t(value >> 32));
    data = {values_[0].data(), values_[1].data()};
  }

  std::array<std::array<uint32_t, 64>, 2> values_;
};

// Packed inline constants arrive either as FP32 words or already narrowed
// FP16/BF16 bits.
// Replication broadcasts the resulting low half into both components.
class PackedFloatInput {
public:
  PackedFloatInput(RegisterAccess &registers, Wavefront &wave, const Operand &operand,
                   uint64_t exec_mask, bool narrow, bool replicate, bool bf16 = false,
                   uint8_t source_bytes = 0xF)
      : source_(registers, wave, operand, exec_mask, narrow ? 0xF : source_bytes) {
    data = source_.data;
    if (!narrow && !replicate) {
      return;
    }
    for (unsigned lane = 0; lane < wave.wf_size(); ++lane) {
      uint32_t value = source_.data[lane];
      if (narrow) {
        value = bf16 ? util::f32_to_bf16(std::bit_cast<float>(value))
                     : util::f32_to_f16(std::bit_cast<float>(value));
      }
      values_[lane] = replicate ? (value & 0xffffu) * 0x10001u : value;
    }
    data = values_.data();
  }

  const uint32_t *data;

private:
  VectorInput32 source_;
  std::array<uint32_t, 64> values_;
};

// Direct stores are safe without observers: rj-arith preserves storage on
// rejection. Other destinations stage the result before acquiring an observed
// write view. preserve_destination is for APIs that may leave selected bytes
// unchanged and also preserve unselected bytes. Such APIs can safely use direct
// full-word stores; observed calls initialize scratch from the selected
// architectural bytes. Returns true on success, or reports an instruction error
// and returns false.
template <typename Invoke>
inline bool write_vector32_result(Wavefront &wave, RegisterAccess &registers,
                                  const Operand &destination, uint64_t exec_mask, Invoke invoke,
                                  bool allow_direct = true, uint8_t byte_mask = 0xF,
                                  bool preserve_destination = false) {
  if (wave.instruction_execution_failed()) {
    return false;
  }
  if (allow_direct && (byte_mask == 0xF || preserve_destination)) {
    if (auto status = registers.try_bulk_write_operand(destination, exec_mask, invoke)) {
      if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
        wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
      }
      return *status == RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
  std::array<uint32_t, 64> result{};
  if (preserve_destination) {
    VectorInput32 old(registers, wave, destination, exec_mask, byte_mask);
    for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
      result[lane] = old.data[lane];
    }
  }
  uint32_t *d = result.data();
  const int status = invoke(&d, exec_mask);
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return false;
  }
  if (destination.supports_bulk_access()) {
    auto output = registers.write_operand(destination, exec_mask, byte_mask);
    if (output.copy_from(0, result.data(), wave.wf_size(), exec_mask).failed()) {
      return false;
    }
  } else {
    for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
      if (exec_mask & (uint64_t{1} << lane)) {
        registers.write_lane(destination, lane, result[lane]);
      }
    }
  }
  return !wave.instruction_execution_failed();
}

// Select raw words or halves using a wave-wide condition mask. Acquire both
// sources before writes, and preserve the unused destination half for B16.
template <bool Half, typename Inst, typename Wave32, typename Wave64>
inline void execute_conditional(Inst &inst, Wavefront &wave, Wave32 wave32, Wave64 wave64,
                                uint64_t flags, uint64_t modifiers, const Operand &destination,
                                const Operand &lhs, const Operand &rhs, uint64_t condition) {
  // DPP filters destinations, not ordinary source reads on active lanes.
  const uint64_t exec_mask = wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, exec_mask & ~condition,
                  Half ? (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 0xc : 0x3) : 0xf);
  VectorInput32 b(registers, wave, rhs, exec_mask & condition,
                  Half ? (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 0xc : 0x3) : 0xf);
  auto invoke = [&](uint32_t *const *d, uint64_t write_mask) {
    return wave.wf_size() == 32
               ? wave32(flags, uint32_t(write_mask), modifiers, d, &a.data, &b.data,
                        uint32_t(condition))
               : wave64(flags, write_mask, modifiers, d, &a.data, &b.data, condition);
  };
  if constexpr (requires { inst.sdwa_dst_sel_; }) {
    if (inst.inst_.src0 == SRC_SDWA) {
      uint32_t result[64]{};
      uint32_t *d = result;
      if (invoke(&d, exec_mask) != RJ_INTERNAL_ARITH_SUCCESS) {
        wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
        return;
      }
      if (!wave.instruction_execution_failed()) {
        for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
          if ((exec_mask >> lane) & 1) {
            sdwa::write_lane(inst, wave, destination, lane, result[lane]);
          }
        }
      }
      return;
    }
  }
  write_vector32_result(wave, registers, destination, exec_mask & wave.vgpr_write_mask(), invoke,
                        /*allow_direct=*/!Half,
                        Half ? (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 0xc : 0x3) : 0xf);
}

// Consume the selected input halves and commit only the selected destination
// half. VOP1's packed operands instead supply/accept a resolved low-half value.
// SourceCount determines whether source_b and source_c must be provided.
// FullSources observes whole input words for narrowing operations such as byte
// packing. CDNA low-half destinations additionally clear the upper half when
// ZeroHigh is true.
template <unsigned SourceCount, bool ZeroHigh = false, bool FullSources = false, typename Wave32,
          typename Wave64>
inline void execute_integer16(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                              uint64_t modifiers, const Operand &destination,
                              const Operand &source_a, const Operand *source_b = nullptr,
                              const Operand *source_c = nullptr) {
  static_assert(SourceCount >= 1 && SourceCount <= 3);
  const uint64_t exec_mask = wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source_a, exec_mask,
                  FullSources                                ? 0xF
                  : modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 0xC
                                                             : 0x3);
  std::optional<VectorInput32> b, c;
  if constexpr (SourceCount >= 2) {
    b.emplace(registers, wave, *source_b, exec_mask,
              FullSources                                ? 0xF
              : modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 0xC
                                                         : 0x3);
  }
  if constexpr (SourceCount == 3) {
    c.emplace(registers, wave, *source_c, exec_mask,
              FullSources                                ? 0xF
              : modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 0xC
                                                         : 0x3);
  }
  write_vector32_result(
      wave, registers, destination, exec_mask,
      [&](uint32_t *const *d, uint64_t write_mask) {
        if constexpr (SourceCount == 1) {
          return wave.wf_size() == 32 ? wave32(flags, uint32_t(write_mask), modifiers, d, &a.data)
                                      : wave64(flags, write_mask, modifiers, d, &a.data);
        } else if constexpr (SourceCount == 2) {
          return wave.wf_size() == 32
                     ? wave32(flags, uint32_t(write_mask), modifiers, d, &a.data, &b->data)
                     : wave64(flags, write_mask, modifiers, d, &a.data, &b->data);
        } else {
          return wave.wf_size() == 32
                     ? wave32(flags, uint32_t(write_mask), modifiers, d, &a.data, &b->data,
                              &c->data)
                     : wave64(flags, write_mask, modifiers, d, &a.data, &b->data, &c->data);
        }
      },
      /*allow_direct=*/false,
      modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 0xC
      : ZeroHigh                               ? 0xF
                                               : 0x3);
}

// A two-word result uses one logical 64-bit write, preserving observation and
// invalid-pair behavior. Direct stores require a valid, unobserved VGPR pair.
template <typename Invoke>
inline bool write_vector64_result(Wavefront &wave, RegisterAccess &registers,
                                  const Operand &destination, uint64_t exec_mask, Invoke invoke,
                                  bool allow_direct = true) {
  if (wave.instruction_execution_failed()) {
    return false;
  }
  if (allow_direct) {
    if (auto status = registers.try_bulk_write_operand<2>(destination, exec_mask, invoke)) {
      if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
        wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
      }
      return *status == RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
  std::array<std::array<uint32_t, 64>, 2> result{};
  uint32_t *d[] = {result[0].data(), result[1].data()};
  if (invoke(d, exec_mask) != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return false;
  }
  if (destination.supports_bulk_access()) {
    auto output = registers.write_operand_pair32(destination, exec_mask);
    if (output.copy_from(0, result[0].data(), result[1].data(), wave.wf_size(), exec_mask)
            .failed()) {
      return false;
    }
  } else {
    for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
      if (exec_mask & (uint64_t{1} << lane)) {
        registers.write_lane64(destination, lane,
                               result[0][lane] | (uint64_t(result[1][lane]) << 32));
      }
    }
  }
  return !wave.instruction_execution_failed();
}
// Copy numeric register pairs; preserve scalar widening and delegated DPP
// sources. Packed MOV selects full words from two pairs, not replicated inline
// constants.
template <bool Packed>
inline void execute_pair_move(Wavefront &wave, uint64_t modifiers, const Operand &destination,
                              const Operand &first, const Operand *second) {
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput64 a(registers, wave, first, wave.exec());
  std::optional<VectorInput64> b;
  if constexpr (Packed) {
    b.emplace(registers, wave, *second, wave.exec());
  }
  const uint64_t flags = wave.cu().arithmetic_flags();
  write_vector64_result(
      wave, registers, destination, wave.exec() & wave.vgpr_write_mask(),
      [&](uint32_t *const *d, uint64_t exec_mask) {
        if constexpr (Packed) {
          return wave.wf_size() == 32
                     ? rj_internal_arith_v_pk_mov_b32_w32(flags, uint32_t(exec_mask), modifiers, d,
                                                          a.data.data(), b->data.data())
                     : rj_internal_arith_v_pk_mov_b32_w64(flags, exec_mask, modifiers, d,
                                                          a.data.data(), b->data.data());
        } else {
          return wave.wf_size() == 32 ? rj_internal_arith_v_mov_b64_w32(flags, uint32_t(exec_mask),
                                                                        modifiers, d, a.data.data())
                                      : rj_internal_arith_v_mov_b64_w64(flags, exec_mask, modifiers,
                                                                        d, a.data.data());
        }
      });
}

// Read two wide operands before publishing the resulting VGPR pair.
template <typename Wave32, typename Wave64>
inline void execute_binary64(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                             uint64_t modifiers, const Operand &destination,
                             const Operand &source_a, const Operand &source_b) {
  const uint64_t exec_mask = wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput64 a(registers, wave, source_a, exec_mask);
  VectorInput64 b(registers, wave, source_b, exec_mask);
  write_vector64_result(
      wave, registers, destination, exec_mask, [&](uint32_t *const *d, uint64_t write_mask) {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data.data(), b.data.data())
                   : wave64(flags, write_mask, modifiers, d, a.data.data(), b.data.data());
      });
}

// Read wide A/C and a narrow count before publishing a wide shift-add result.
template <typename Wave32, typename Wave64>
inline void execute_shift_add64(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                                uint64_t modifiers, const Operand &destination,
                                const Operand &source_a, const Operand &source_b,
                                const Operand &source_c) {
  const uint64_t exec_mask = wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput64 a(registers, wave, source_a, exec_mask);
  VectorInput32 b(registers, wave, source_b, exec_mask);
  VectorInput64 c(registers, wave, source_c, exec_mask);
  write_vector64_result(
      wave, registers, destination, exec_mask, [&](uint32_t *const *d, uint64_t write_mask) {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data.data(), &b.data,
                            c.data.data())
                   : wave64(flags, write_mask, modifiers, d, a.data.data(), &b.data, c.data.data());
      });
}

// Read the 32-bit count and both value words before committing an aliased pair.
template <typename Wave32, typename Wave64>
inline void execute_shift64(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                            uint64_t modifiers, const Operand &destination, const Operand &source_a,
                            const Operand &source_b) {
  const uint64_t exec_mask = wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source_a, exec_mask);
  VectorInput64 b(registers, wave, source_b, exec_mask);
  write_vector64_result(
      wave, registers, destination, exec_mask, [&](uint32_t *const *d, uint64_t write_mask) {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, &a.data, b.data.data())
                   : wave64(flags, write_mask, modifiers, d, &a.data, b.data.data());
      });
}

// Multiply two words and add a pair; commit the scalar side result only after
// both VGPR words succeed. Scalar carry includes all active EXEC lanes.
template <typename Wave32, typename Wave64, typename Commit>
inline void execute_mad64(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                          uint64_t modifiers, const Operand &destination, const Operand &source_a,
                          const Operand &source_b, const Operand &source_c, Commit commit) {
  const uint64_t exec_mask = wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  if (!exec_mask) {
    uint64_t carry64 = 0;
    uint32_t carry32 = 0;
    const int status =
        wave.wf_size() == 64
            ? wave64(flags, 0, modifiers, nullptr, &carry64, nullptr, nullptr, nullptr)
            : wave32(flags, 0, modifiers, nullptr, &carry32, nullptr, nullptr, nullptr);
    if (status != RJ_INTERNAL_ARITH_SUCCESS) {
      wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    } else {
      commit(0);
    }
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source_a, exec_mask), b(registers, wave, source_b, exec_mask);
  VectorInput64 c(registers, wave, source_c, exec_mask);
  uint64_t carry = 0;
  const bool success = write_vector64_result(
      wave, registers, destination, exec_mask,
      [&](uint32_t *const *d, uint64_t) {
        if (wave.wf_size() == 64) {
          return wave64(flags, exec_mask, modifiers, d, &carry, &a.data, &b.data, c.data.data());
        }
        uint32_t carry32 = 0;
        const int status = wave32(flags, uint32_t(exec_mask), modifiers, d, &carry32, &a.data,
                                  &b.data, c.data.data());
        carry = carry32;
        return status;
      },
      (exec_mask & ~wave.vgpr_write_mask()) == 0);
  if (success) {
    commit(carry);
  }
}

// Non-carry MAD observes two narrow factors and a wide accumulator; only VGPR
// writes are published.
template <typename Wave32, typename Wave64>
inline void execute_mad64_nc(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                             uint64_t modifiers, const Operand &destination,
                             const Operand &source_a, const Operand &source_b,
                             const Operand &source_c) {
  const uint64_t exec_mask = wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source_a, exec_mask), b(registers, wave, source_b, exec_mask);
  VectorInput64 c(registers, wave, source_c, exec_mask);
  write_vector64_result(
      wave, registers, destination, exec_mask, [&](uint32_t *const *d, uint64_t write_mask) {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, &a.data, &b.data,
                            c.data.data())
                   : wave64(flags, write_mask, modifiers, d, &a.data, &b.data, c.data.data());
      });
}

// gfx11/gfx12 mask carry with the vector destination. CDNA1-4 and RDNA1/2
// compute carry on EXEC (MaskCarry=false); the generated DPP commit then
// clears the row/bank-masked and source-suppressed bits on CDNA2-4 and RDNA1/2
// (dpp_masks_carry). Only CDNA1 keeps the old bits for suppressed sources. Sources use EXEC.
template <bool WithCarry, bool MaskCarry = true, typename Wave32, typename Wave64, typename Commit>
inline void execute_carry32(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                            uint64_t modifiers, const Operand &destination, const Operand &source_a,
                            const Operand &source_b, uint64_t input_carry, Commit commit) {
  const uint64_t exec_mask = wave.exec() & (MaskCarry ? wave.vgpr_write_mask() : ~0ULL) &
                             (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source_a, wave.exec()),
      b(registers, wave, source_b, wave.exec());
  uint64_t carry = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, exec_mask & wave.vgpr_write_mask(),
      [&](uint32_t *const *d, uint64_t) {
        if (wave.wf_size() == 32) {
          uint32_t carry32 = 0;
          int status;
          if constexpr (WithCarry) {
            status = wave32(flags, uint32_t(exec_mask), modifiers, d, &carry32, &a.data, &b.data,
                            uint32_t(input_carry));
          } else {
            status = wave32(flags, uint32_t(exec_mask), modifiers, d, &carry32, &a.data, &b.data);
          }
          carry = carry32;
          return status;
        }
        if constexpr (WithCarry) {
          return wave64(flags, exec_mask, modifiers, d, &carry, &a.data, &b.data, input_carry);
        } else {
          return wave64(flags, exec_mask, modifiers, d, &carry, &a.data, &b.data);
        }
      },
      (exec_mask & ~wave.vgpr_write_mask()) == 0);
  if (success) {
    commit(carry);
  }
}

// Compute SDWA carry arithmetic on EXEC, then place the VGPR result and commit
// VCC separately.
template <bool WithCarry, typename Inst, typename Wave32, typename Wave64, typename Commit>
inline void execute_sdwa_carry32(Inst &inst, Wavefront &wave, Wave32 wave32, Wave64 wave64,
                                 uint64_t flags, uint64_t modifiers, const Operand &destination,
                                 const Operand &source_a, const Operand &source_b,
                                 uint64_t input_carry, Commit commit) {
  const uint64_t exec_mask = wave.exec();
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source_a, exec_mask), b(registers, wave, source_b, exec_mask);
  uint32_t result[64]{};
  uint32_t *d = result;
  uint64_t carry = 0;
  int status;
  if (wave.wf_size() == 32) {
    uint32_t carry32 = 0;
    if constexpr (WithCarry) {
      status = wave32(flags, uint32_t(exec_mask), modifiers, &d, &carry32, &a.data, &b.data,
                      uint32_t(input_carry));
    } else {
      status = wave32(flags, uint32_t(exec_mask), modifiers, &d, &carry32, &a.data, &b.data);
    }
    carry = carry32;
  } else if constexpr (WithCarry) {
    status = wave64(flags, exec_mask, modifiers, &d, &carry, &a.data, &b.data, input_carry);
  } else {
    status = wave64(flags, exec_mask, modifiers, &d, &carry, &a.data, &b.data);
  }
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
  }
  if (!wave.instruction_execution_failed()) {
    const uint64_t write_mask = exec_mask & wave.vgpr_write_mask();
    if (write_mask) {
      if (destination.is_vgpr() && destination.supports_bulk_access() &&
          inst.dst_operand(0) == &destination) {
        // Resolve one write view for all lanes; selected-byte merging has no FP controls.
        const auto selection = inst.sdwa_dst_sel_;
        const auto unused = inst.sdwa_dst_unused_;
        if (selection != sdwa::DWORD) {
          for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
            result[lane] = sdwa::sdwa_dst_merge(result[lane], 0, selection, unused);
          }
        }
        auto output = registers.write_operand(destination, write_mask,
                                              sdwa::sdwa_dst_byte_mask(selection, unused));
        if (output.copy_from(0, result, wave.wf_size(), write_mask).failed()) {
          return;
        }
      } else {
        for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
          if ((write_mask >> lane) & 1) {
            sdwa::write_lane(inst, wave, destination, lane, result[lane]);
          }
        }
      }
    }
    commit(carry);
  }
}

using Binary32Function = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *const *,
                                 const uint32_t *const *, const uint32_t *const *);
using Binary64Function = int (*)(uint64_t, uint64_t, uint64_t, uint32_t *const *,
                                 const uint32_t *const *, const uint32_t *const *);

using Unary32Function = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *const *,
                                const uint32_t *const *);
using Unary64Function = int (*)(uint64_t, uint64_t, uint64_t, uint32_t *const *,
                                const uint32_t *const *);
using Ternary32Function = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *const *,
                                  const uint32_t *const *, const uint32_t *const *,
                                  const uint32_t *const *);
using Ternary64Function = int (*)(uint64_t, uint64_t, uint64_t, uint32_t *const *,
                                  const uint32_t *const *, const uint32_t *const *,
                                  const uint32_t *const *);

// Compare four overlapping byte windows. A is a pair, B a word, and C/D
// are two packed words or four U32 words. Four-word C must be a VGPR range.
// Keep the decoded operand type when copying individual register selectors.
template <typename DecodedOperand>
inline void execute_qsad(Wavefront &wave, Ternary32Function wave32, Ternary64Function wave64,
                         uint64_t flags, uint64_t modifiers, const DecodedOperand &destination,
                         const Operand &source_a, const Operand &source_b,
                         const DecodedOperand &source_c, bool packed) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput64 a(registers, wave, source_a, exec_mask);
  VectorInput32 b(registers, wave, source_b, exec_mask);
  std::optional<VectorInput64> packed_c;
  std::array<std::optional<VectorInput32>, 4> words_c;
  std::array<const uint32_t *, 4> c{};
  if (packed) {
    packed_c.emplace(registers, wave, source_c, exec_mask);
    c[0] = packed_c->data[0];
    c[1] = packed_c->data[1];
  } else if (auto region = registers.read_operand_region(source_c, exec_mask, 4)) {
    // Bulk reads are admitted only when the logical words resolve contiguously.
    for (unsigned reg = 0; reg < 4; ++reg) {
      auto lanes = region->lanes(reg);
      if (lanes.failed()) {
        return;
      }
      c[reg] = lanes.value().data();
    }
  } else {
    auto word = source_c;
    word.size_bits_ = 32;
    for (unsigned reg = 0; reg < 4; ++reg) {
      word.encoding_value_ = source_c.encoding_value_ + reg;
      words_c[reg].emplace(registers, wave, word, exec_mask);
      c[reg] = words_c[reg]->data;
    }
  }
  if (wave.instruction_execution_failed()) {
    return;
  }
  const auto invoke = [&](uint32_t *const *d, uint64_t write_mask) {
    return wave.wf_size() == 32
               ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data.data(), &b.data, c.data())
               : wave64(flags, write_mask, modifiers, d, a.data.data(), &b.data, c.data());
  };
  if (packed) {
    write_vector64_result(wave, registers, destination, exec_mask, invoke);
    return;
  }
  if (auto status = registers.try_bulk_write_operand<4>(destination, exec_mask, invoke)) {
    if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
      wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    }
    return;
  }
  auto word = destination;
  word.size_bits_ = 32;
  std::array<std::array<uint32_t, 64>, 4> result{};
  uint32_t *d[] = {result[0].data(), result[1].data(), result[2].data(), result[3].data()};
  if (invoke(d, exec_mask) != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (unsigned reg = 0; reg < 4; ++reg) {
    word.encoding_value_ = destination.encoding_value_ + reg;
    if (word.supports_bulk_access()) {
      auto output = registers.write_operand(word, exec_mask);
      if (output.copy_from(0, result[reg].data(), wave.wf_size(), exec_mask).failed()) {
        return;
      }
    } else {
      for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
        if ((exec_mask >> lane) & 1) {
          registers.write_lane(word, lane, result[reg][lane]);
        }
      }
    }
  }
}

// Handle integer SDWA destination placement after arithmetic. Ordinary
// encodings return false so their direct-storage path remains unchanged.
template <typename Inst, typename Wave32, typename Wave64, typename... Sources>
inline bool try_execute_sdwa_integer32(Inst &inst, Wavefront &wave, Wave32 wave32, Wave64 wave64,
                                       uint64_t flags, uint64_t modifiers,
                                       const Operand &destination, const Sources &...sources) {
  if constexpr (requires { inst.sdwa_dst_sel_; }) {
    if (inst.inst_.src0 == SRC_SDWA) {
      const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
      if (!exec_mask) {
        return true;
      }
      RegisterAccess registers(wave);
      VectorInput32 inputs[] = {VectorInput32(registers, wave, sources, exec_mask)...};
      uint32_t result[64]{};
      uint32_t *d = result;
      int status;
      if constexpr (sizeof...(Sources) == 1) {
        status = wave.wf_size() == 32
                     ? wave32(flags, uint32_t(exec_mask), modifiers, &d, &inputs[0].data)
                     : wave64(flags, exec_mask, modifiers, &d, &inputs[0].data);
      } else {
        static_assert(sizeof...(Sources) == 2);
        status = wave.wf_size() == 32
                     ? wave32(flags, uint32_t(exec_mask), modifiers, &d, &inputs[0].data,
                              &inputs[1].data)
                     : wave64(flags, exec_mask, modifiers, &d, &inputs[0].data, &inputs[1].data);
      }
      if (status != RJ_INTERNAL_ARITH_SUCCESS) {
        wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
      }
      if (!wave.instruction_execution_failed()) {
        if constexpr (requires {
                        inst.sdwa_dst_unused_;
                        inst.dst_operand(0);
                      }) {
          if (destination.is_vgpr() && destination.supports_bulk_access() &&
              inst.dst_operand(0) == &destination) {
            // Place selected bytes in scratch, then resolve and observe the destination once.
            // NONE has no FP scaling/clamping; PRESERVE is handled by the write view's byte mask.
            const auto selection = inst.sdwa_dst_sel_;
            const auto unused = inst.sdwa_dst_unused_;
            if (selection != sdwa::DWORD) {
              for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
                result[lane] = sdwa::sdwa_dst_merge(result[lane], 0, selection, unused);
              }
            }
            auto output = registers.write_operand(destination, exec_mask,
                                                  sdwa::sdwa_dst_byte_mask(selection, unused));
            if (output.copy_from(0, result, wave.wf_size(), exec_mask).failed()) {
              return true;
            }

            return true;
          }
        }
        for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
          if ((exec_mask >> lane) & 1) {
            sdwa::write_lane(inst, wave, destination, lane, result[lane]);
          }
        }
      }
      return true;
    }
  }
  return false;
}

// rj-arith preserves aliased source values. Direct stores and staged write
// views both honor EXEC and the decoder's DPP write mask.
inline void execute_binary32(Wavefront &wave, Binary32Function wave32, Binary64Function wave64,
                             uint64_t flags, uint64_t modifiers, const Operand &destination,
                             const Operand &source_a, const Operand &source_b,
                             uint8_t destination_bytes = 0xF, uint32_t packed_negations = 0,
                             uint8_t source_a_bytes = 0xF, bool preserve_destination = false) {
  const uint64_t exec_mask = wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source_a, exec_mask, source_a_bytes),
      b(registers, wave, source_b, exec_mask);
  if (packed_negations) {
    a.apply_packed_integer_signs(wave.wf_size(), 0, packed_negations, modifiers);
    b.apply_packed_integer_signs(wave.wf_size(), 1, packed_negations, modifiers);
  }
  write_vector32_result(
      wave, registers, destination, exec_mask,
      [&](uint32_t *const *d, uint64_t write_mask) {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, &a.data, &b.data)
                   : wave64(flags, write_mask, modifiers, d, &a.data, &b.data);
      },
      /*allow_direct=*/destination_bytes == 0xF || preserve_destination, destination_bytes,
      preserve_destination);
}

// Read the routed source before committing any destination lanes.
inline void execute_unary32(Wavefront &wave, Unary32Function wave32, Unary64Function wave64,
                            uint64_t flags, uint64_t modifiers, const Operand &destination,
                            const Operand &source, uint8_t source_bytes = 0xF,
                            uint8_t destination_bytes = 0xF) {
  const uint64_t exec_mask = wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, exec_mask, source_bytes);
  write_vector32_result(
      wave, registers, destination, exec_mask,
      [&](uint32_t *const *d, uint64_t write_mask) {
        return wave.wf_size() == 32 ? wave32(flags, uint32_t(write_mask), modifiers, d, &a.data)
                                    : wave64(flags, write_mask, modifiers, d, &a.data);
      },
      /*allow_direct=*/destination_bytes == 0xF, destination_bytes);
}

// Keep the original EXEC for FI and acquire physical source lanes before the
// destination can alias them. The arithmetic ABI performs the permutation.
struct NativeDpp {
  uint64_t descriptor;
  uint64_t source_mask;
  uint64_t write_mask;
};

template <typename Inst> inline NativeDpp decode_native_dpp(const Inst &inst, Wavefront &wave) {
  const auto exec = wave.exec();
  const auto size = wave.wf_size();
  uint64_t descriptor = inst.dpp_fi_ ? RJ_INTERNAL_ARITH_DPP_FI : 0;
  dpp::DppPlan plan;
  if (inst.inst_.src0 == SRC_DPP) {
    descriptor |= RJ_INTERNAL_ARITH_DPP16 |
                  (uint64_t{inst.dpp_ctrl_} << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                  (uint64_t{inst.dpp_row_mask_} << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT) |
                  (uint64_t{inst.dpp_bank_mask_} << RJ_INTERNAL_ARITH_DPP_BANK_SHIFT) |
                  (inst.dpp_bound_ctrl_ ? RJ_INTERNAL_ARITH_DPP_BOUND_CTRL : 0);
    plan = dpp::make_dpp_plan(size, inst.dpp_ctrl_, inst.dpp_row_mask_, inst.dpp_bank_mask_,
                              inst.dpp_bound_ctrl_, inst.dpp_fi_, exec, true);
  } else {
    descriptor |= RJ_INTERNAL_ARITH_DPP8 |
                  (uint64_t{inst.dpp8_lane_sel_} << RJ_INTERNAL_ARITH_DPP8_SELECT_SHIFT);
    plan = dpp::make_dpp8_plan(size, inst.dpp8_lane_sel_, inst.dpp_fi_, exec);
  }
  return {descriptor, dpp::dpp_physical_source_mask(plan, exec, size),
          exec & plan.row_bank_mask & plan.source_write_mask};
}

// ADD/SUB_CO_CI permute A, while integer SUBREV_CO_CI permutes B.
// Carry-in is captured before either architectural destination is written.
template <bool Reverse, typename Inst, typename Wave32, typename Wave64, typename Commit>
inline void execute_native_dpp_carry(const Inst &inst, Wavefront &wave, Wave32 wave32,
                                     Wave64 wave64, uint64_t modifiers, const Operand &destination,
                                     const Operand &lhs, const Operand &rhs, uint64_t input_carry,
                                     Commit commit) {
  const uint64_t exec = wave.exec();
  const auto route = decode_native_dpp(inst, wave);
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, Reverse ? exec : route.source_mask);
  VectorInput32 b(registers, wave, rhs, Reverse ? route.source_mask : exec);
  const uint64_t stores = route.write_mask & wave.vgpr_write_mask();
  const uint64_t flags = wave.cu().arithmetic_flags();
  uint64_t carry = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, stores,
      [&](uint32_t *const *d, uint64_t) {
        if (wave.wf_size() == 32) {
          uint32_t carry32 = 0;
          const int status = wave32(flags, uint32_t(exec), modifiers | route.descriptor, d,
                                    &carry32, &a.data, &b.data, uint32_t(input_carry));
          carry = carry32;
          return status;
        }
        return wave64(flags, exec, modifiers | route.descriptor, d, &carry, &a.data, &b.data,
                      input_carry);
      },
      /*allow_direct=*/stores == route.write_mask);
  if (success) {
    commit(carry);
  }
}

template <bool Half, typename Inst>
inline void execute_dpp_move(const Inst &inst, Wavefront &wave, const Operand &destination,
                             const Operand &source, uint64_t modifiers) {
  if (!wave.exec()) {
    return;
  }
  const NativeDpp dpp = decode_native_dpp(inst, wave);
  RegisterAccess registers(wave);
  // E32 True16 operands expose logical low-aligned halves through the
  // operand accessor. VOP3 uses an ordinary VGPR with explicit OPSEL.
  const uint8_t source_bytes = Half ? source.register_byte_mask() : 0xf;
  const uint8_t destination_bytes = Half ? destination.register_byte_mask() : 0xf;
  VectorInput32 a(registers, wave, source, dpp.source_mask, source_bytes);
  const auto flags = wave.cu().arithmetic_flags();
  const auto stores = dpp.write_mask & wave.vgpr_write_mask();
  write_vector32_result(
      wave, registers, destination, stores,
      [&](uint32_t *const *d, uint64_t) {
        constexpr auto wave32 =
            Half ? rj_internal_arith_v_mov_b16_w32 : rj_internal_arith_v_mov_b32_w32;
        constexpr auto wave64 =
            Half ? rj_internal_arith_v_mov_b16_w64 : rj_internal_arith_v_mov_b32_w64;
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(wave.exec()), modifiers | dpp.descriptor, d, &a.data)
                   : wave64(flags, wave.exec(), modifiers | dpp.descriptor, d, &a.data);
      },
      /*allow_direct=*/!Half && stores == dpp.write_mask, destination_bytes);
}

// Pack a staged SDWA source before applying integer destination placement.
// All source lanes are captured before any potentially aliased destination
// write.
template <typename Inst>
inline void execute_saturating_pack_sdwa(Inst &inst, Wavefront &wave, Unary32Function wave32,
                                         Unary64Function wave64, const Operand &destination,
                                         const Operand &source) {
  if (!wave.exec()) {
    return;
  }
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result[64]{};
  uint32_t *d = result;
  uint64_t flags = wave.cu().arithmetic_flags();
  const int error = wave.wf_size() == 32 ? wave32(flags, uint32_t(exec_mask), 0, &d, &a.data)
                                         : wave64(flags, exec_mask, 0, &d, &a.data);
  if (error != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
}

// Copy a routed word, retaining SDWA destination placement without FP
// interpretation.
template <typename Inst>
inline void execute_move32(Inst &inst, Wavefront &wave, const Operand &destination,
                           const Operand &source) {
  if constexpr (requires { inst.sdwa_dst_sel_; }) {
    if (inst.inst_.src0 == amdgpu::SRC_SDWA) {
      const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
      if (!exec_mask) {
        return;
      }
      RegisterAccess registers(wave);
      VectorInput32 input(registers, wave, source, exec_mask);
      if (wave.instruction_execution_failed()) {
        return;
      }
      std::array<uint32_t, 64> result{};
      uint32_t *d = result.data();
      const auto flags = wave.cu().arithmetic_flags();
      const int status =
          wave.wf_size() == 32
              ? rj_internal_arith_v_mov_b32_w32(flags, uint32_t(exec_mask), 0, &d, &input.data)
              : rj_internal_arith_v_mov_b32_w64(flags, exec_mask, 0, &d, &input.data);
      if (status != RJ_INTERNAL_ARITH_SUCCESS) {
        wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
        return;
      }
      for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
        if (exec_mask & (uint64_t{1} << lane)) {
          sdwa::write_lane(inst, wave, destination, lane, result[lane]);
        }
      }
      return;
    }
  }
  execute_unary32(wave, rj_internal_arith_v_mov_b32_w32, rj_internal_arith_v_mov_b32_w64,
                  wave.cu().arithmetic_flags(), 0, destination, source);
}

// CDNA screen partition is Wave64-only. SDWA commits selected bytes through the
// decoder; ordinary operands retain the direct bulk-write path.
template <typename Inst>
inline void execute_screen_partition(Inst &inst, Wavefront &wave, const Operand &destination,
                                     const Operand &source) {
  if constexpr (requires { inst.sdwa_dst_sel_; }) {
    if (inst.inst_.src0 == SRC_SDWA) {
      uint64_t exec_mask = wave.exec();
      if (!exec_mask) {
        return;
      }
      RegisterAccess registers(wave);
      VectorInput32 a(registers, wave, source, exec_mask);
      if (wave.instruction_execution_failed()) {
        return;
      }
      uint32_t result[64] = {};
      uint32_t *d = result;
      if (rj_internal_arith_v_screen_partition_4se_b32_w64(wave.cu().arithmetic_flags(), exec_mask,
                                                           0, &d,
                                                           &a.data) != RJ_INTERNAL_ARITH_SUCCESS) {
        wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
        return;
      }
      for (uint32_t lane = 0; lane < 64; ++lane) {
        if ((exec_mask >> lane) & 1) {
          sdwa::write_lane(inst, wave, destination, lane, result[lane]);
        }
      }
      return;
    }
  }
  execute_unary32(wave, nullptr, rj_internal_arith_v_screen_partition_4se_b32_w64,
                  wave.cu().arithmetic_flags(), 0, destination, source);
}

// Convert selected source bytes into two full VGPR results, reading the source
// before either destination word is committed.
inline void execute_widen32_to_pair(Wavefront &wave, Unary32Function wave32, Unary64Function wave64,
                                    uint64_t flags, uint64_t modifiers, const Operand &destination,
                                    const Operand &source, uint8_t source_bytes) {
  const uint64_t exec_mask = wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, exec_mask, source_bytes);
  write_vector64_result(
      wave, registers, destination, exec_mask, [&](uint32_t *const *d, uint64_t write_mask) {
        return wave.wf_size() == 32 ? wave32(flags, uint32_t(write_mask), modifiers, d, &a.data)
                                    : wave64(flags, write_mask, modifiers, d, &a.data);
      });
}

// Read live inputs before aliased stores. Integer callers observe EXEC; DOT4
// restricts source observations to its DPP-filtered destination lanes.
inline void execute_ternary32(Wavefront &wave, Ternary32Function wave32, Ternary64Function wave64,
                              uint64_t flags, uint64_t modifiers, const Operand &destination,
                              const Operand &source_a, const Operand &source_b,
                              const Operand &source_c, uint8_t a_bytes = 0xF, uint8_t b_bytes = 0xF,
                              uint64_t source_exec_mask = ~uint64_t{0},
                              uint32_t packed_negations = 0, unsigned count_byte = 0) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  source_exec_mask &= wave.exec();
  if (!source_exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source_a, source_exec_mask, a_bytes),
      b(registers, wave, source_b, source_exec_mask, b_bytes),
      c(registers, wave, source_c, source_exec_mask);
  if (packed_negations) {
    a.apply_packed_integer_signs(wave.wf_size(), 0, packed_negations, modifiers);
    b.apply_packed_integer_signs(wave.wf_size(), 1, packed_negations, modifiers);
    c.apply_packed_integer_signs(wave.wf_size(), 2, packed_negations, modifiers);
  }
  c.select_byte(wave.wf_size(), count_byte);
  write_vector32_result(
      wave, registers, destination, exec_mask, [&](uint32_t *const *d, uint64_t write_mask) {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, &a.data, &b.data, &c.data)
                   : wave64(flags, write_mask, modifiers, d, &a.data, &b.data, &c.data);
      });
}

// CUBE and floating DOT4 read B/C only for lanes where they produce a result. A is
// acquired at its physical VGPR lanes, and the public API performs the route.
inline void execute_dpp_ternary32(Wavefront &wave, Ternary32Function wave32,
                                  Ternary64Function wave64, uint64_t flags, uint64_t modifiers,
                                  const Operand &destination, const Operand &source_a,
                                  const Operand &source_b, const Operand &source_c,
                                  NativeDpp route) {
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source_a, route.source_mask);
  VectorInput32 b(registers, wave, source_b, route.write_mask);
  VectorInput32 c(registers, wave, source_c, route.write_mask);
  const uint64_t exec = wave.exec();
  const uint64_t stores = route.write_mask & wave.vgpr_write_mask();
  write_vector32_result(
      wave, registers, destination, stores,
      [&](uint32_t *const *d, uint64_t) {
        return wave.wf_size() == 32 ? wave32(flags, uint32_t(exec), modifiers | route.descriptor, d,
                                             &a.data, &b.data, &c.data)
                                    : wave64(flags, exec, modifiers | route.descriptor, d, &a.data,
                                             &b.data, &c.data);
      },
      stores == route.write_mask);
}

// For a VOP3 literal, the decoder replaces the selector field with the appended
// word in the control operand. On a 32-lane wave, borrow VGPR storage for the
// unmodified register form. Every other form takes the logical path.
[[gnu::always_inline]] inline bool try_rdna3_wave32_perm_b32_literal(Wavefront &wave,
                                                                     const Operand &destination,
                                                                     const Operand &source_a,
                                                                     const Operand &source_b,
                                                                     const Operand &control) {
  assert(wave.wf_size() == 32);
  if (wave.gpr_idx_en() || wave.cu().observes_register_access() ||
      wave.instruction_execution_failed() || destination.delegate() || source_a.delegate() ||
      source_b.delegate() || control.delegate()) {
    return false;
  }
  // EXEC_LO selects the lanes of a 32-lane wave.
  const uint64_t exec = static_cast<uint32_t>(wave.exec_raw());
  if (!exec) {
    return true;
  }
  const auto dest = destination.decoded_vgpr();
  const auto a = source_a.decoded_vgpr(), b = source_b.decoded_vgpr();
  const auto bank = wave.vgpr_bank(false);
  if (!dest || !a || !b || !bank.contains(dest->index) || !bank.contains(a->index) ||
      !bank.contains(b->index)) {
    return false;
  }
  RegisterAccess registers(wave);
  const auto base = wave.vgpr_alloc().base;
  const auto *lhs = registers.try_bulk_read_vgpr(base + a->index);
  const auto *rhs = registers.try_bulk_read_vgpr(base + b->index);
  if (!lhs || !rhs) {
    return false;
  }
  const auto flags = wave.cu().arithmetic_flags();
  const auto selector = static_cast<uint32_t>(control.encoding_value());
  const auto status = registers.try_masked_bulk_write_vgprs<1>(
      base + dest->index, exec, [=](uint32_t *const *d, uint64_t mask) {
        return rj_internal_arith_v_perm_b32_uniform_w32(flags, uint32_t(mask), d[0], lhs, rhs,
                                                        selector);
      });
  if (!status) {
    return false;
  }
  if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
  }
  return true;
}

// RDNA3 routes a VOP3 V_PERM_B32 with an appended literal selector here when the wave
// has 32 lanes. Keeping this handler out of line leaves the handler for every other
// selector and for Wave64 as it was, apart from the two comparisons that select this one.
RJ_NOINLINE inline void execute_rdna3_wave32_perm_b32_literal(Wavefront &wave, uint64_t modifiers,
                                                              const Operand &destination,
                                                              const Operand &source_a,
                                                              const Operand &source_b,
                                                              const Operand &control) {
  if (!try_rdna3_wave32_perm_b32_literal(wave, destination, source_a, source_b, control)) {
    execute_ternary32(wave, rj_internal_arith_v_perm_b32_w32, rj_internal_arith_v_perm_b32_w64,
                      wave.cu().arithmetic_flags(), modifiers, destination, source_a, source_b,
                      control);
  }
}

// The decoded CDNA4 VGPR indices can be used directly when there is no indexing,
// allocation remapping or operand delegation. A scalar selector needs just one read.
template <typename OperandT>
inline bool try_cdna4_perm_b32(Wavefront &wave, const OperandT &destination,
                               const OperandT &source_a, const OperandT &source_b,
                               const OperandT &control) {
  if (wave.wf_size() != 64 || wave.gpr_idx_en() || wave.cu().observes_register_access() ||
      wave.instruction_execution_failed() || destination.delegate() || source_a.delegate() ||
      source_b.delegate() || control.delegate()) {
    return false;
  }
  const auto bank = wave.vgpr_bank(false);
  const auto dest = destination.decoded_vgpr();
  if (!dest || !bank.contains(dest->index)) {
    return false;
  }
  RegisterAccess registers(wave);
  const uint32_t base = wave.vgpr_alloc().base;
  const uint64_t exec = wave.exec();
  // The guard above excluded register observers, so no read event is due and the
  // lanes can be borrowed without building a read region.
  auto read_vgpr = [&](uint32_t index) __attribute__((always_inline))->const uint32_t * {
    return bank.contains(index) ? registers.try_bulk_read_vgpr(base + index) : nullptr;
  };
  // The three CDNA4 VOP3 sources are full-width words. Every non-VGPR source
  // in these selector classes is uniform, including inline constants. They are
  // field-bearing selectors without literals, so one below FLAT_SCRATCH names an
  // SGPR word, which GFX9 redirects to s0 when it is not allocated.
  auto read_uniform = [&](const OperandT &operand) __attribute__((always_inline))->uint32_t {
    const auto selector = static_cast<uint32_t>(operand.encoding_value());
    if (selector < kFlatScratchSelectorFirst) {
      const uint32_t reg = scalar_gpr_out_of_range(wave, selector, 1) ? 0u : selector;
      if (const auto word = registers.try_bulk_read_sgpr(wave.sgpr_alloc().base + reg)) {
        return *word;
      }
    }
    return registers.read_scalar(operand);
  };
  auto broadcast_scalar = [&](const OperandT &operand, std::array<uint32_t, 64> &broadcast) {
    broadcast.fill(read_uniform(operand));
    return static_cast<const uint32_t *>(broadcast.data());
  };
  std::array<uint32_t, 64> broadcast_a, broadcast_b;
  const auto reg_a = source_a.decoded_vgpr(), reg_b = source_b.decoded_vgpr();
  const uint32_t *a = reg_a ? read_vgpr(reg_a->index) : broadcast_scalar(source_a, broadcast_a);
  const uint32_t *b = reg_b ? read_vgpr(reg_b->index) : broadcast_scalar(source_b, broadcast_b);
  const auto selector_reg = control.decoded_vgpr();
  const uint32_t *c = selector_reg ? read_vgpr(selector_reg->index) : nullptr;
  if (!a || !b || (selector_reg && !c)) {
    return false;
  }
  const uint32_t selector = selector_reg ? 0 : read_uniform(control);
  if (wave.instruction_execution_failed()) {
    return true;
  }
  const auto flags = wave.cu().arithmetic_flags();
  const auto status = registers.try_masked_bulk_write_vgprs<1>(
      base + dest->index, exec, [&](uint32_t *const *d, uint64_t mask) {
        return c ? rj_internal_arith_v_perm_b32_w64(flags, mask, 0, d, &a, &b, &c)
                 : rj_internal_arith_v_perm_b32_uniform_w64(flags, mask, d[0], a, b, selector);
      });
  if (!status) {
    return false;
  }
  if (*status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
  }
  return true;
}

// VOP3 address generation with a scalar addend and a two-bit shift.
inline bool try_add_shift2(Wavefront &wave, const Operand &destination, const Operand &scalar,
                           const Operand &source) {
  if (wave.wf_size() != 32 || wave.gpr_idx_en() || wave.cu().observes_register_access() ||
      source.delegate() || !source.supports_bulk_access() || wave.instruction_execution_failed())
    return false;
  const uint32_t active = static_cast<uint32_t>(wave.exec());
  if (!active)
    return true;
  RegisterAccess registers(wave);
  const uint32_t a = registers.read_scalar(scalar);
  const auto region = registers.read_operand_region(source, active);
  if (!region)
    return false;
  const auto words = region->lanes(0);
  if (wave.instruction_execution_failed())
    return true;
  if (words.failed())
    return false;
  const auto status =
      registers.try_bulk_write_operand(destination, active, [&](uint32_t *const *d, uint64_t mask) {
        return rj_internal_arith_v_add_lshl_u32_s_v_2_w32(wave.cu().arithmetic_flags(),
                                                          static_cast<uint32_t>(mask), d[0], a,
                                                          words.value().data());
      });
  if (status && *status != RJ_INTERNAL_ARITH_SUCCESS)
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
  return status.has_value();
}

// Select between the current destination and an inline -1.
inline bool try_cndmask_inplace_ones(Wavefront &wave, const Operand &destination,
                                     const Operand &source, uint64_t condition) {
  if (wave.wf_size() != 32 || wave.gpr_idx_en() || wave.cu().observes_register_access() ||
      source.delegate() || !source.supports_bulk_access() || wave.instruction_execution_failed())
    return false;
  RegisterAccess registers(wave);
  const uint32_t active = static_cast<uint32_t>(wave.exec());
  const uint32_t keep = active & static_cast<uint32_t>(condition);
  if (!keep)
    return false;
  const auto region = registers.read_operand_region(source, keep);
  if (!region)
    return false;
  const auto words = region->lanes(0);
  if (wave.instruction_execution_failed())
    return true;
  if (words.failed())
    return false;
  bool same_storage = false;
  const auto status =
      registers.try_bulk_write_operand(destination, active, [&](uint32_t *const *d, uint64_t mask) {
        same_storage = d[0] == words.value().data();
        return same_storage
                   ? rj_internal_arith_v_cndmask_b32_inplace_ones_w32(
                         wave.cu().arithmetic_flags(), static_cast<uint32_t>(mask) & ~keep, d[0])
                   : RJ_INTERNAL_ARITH_SUCCESS;
      });
  if (status && *status != RJ_INTERNAL_ARITH_SUCCESS)
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
  return status.has_value() && same_storage;
}

} // namespace rocjitsu::amdgpu::arith
