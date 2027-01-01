// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file operand.h
/// @brief Instruction operand base class with register read/write interface.

#ifndef ROCJITSU_ISA_OPERAND_H_
#define ROCJITSU_ISA_OPERAND_H_

#include "rj_array/rj_array.h"
#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/isa/arch/amdgpu/shared/vgpr_msb.h"
#include "rocjitsu/isa/register_set.h"
#include "rocjitsu/result.h"
#include "util/bit.h"
#include "util/diagnostic.h"

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>

namespace simdojo {
template <size_t NUM_ELEMS, typename VecElem> class VectorReg;
}

namespace rocjitsu {
template <typename Isa> class AmdgpuIsaOperand;

namespace amdgpu {
class ComputeUnitCore;
class InstructionComputeUnitView;
class RegisterAccess;
class Wavefront;

/// @brief Non-owning mutable view of one physical VGPR.
/// @details The view keeps register access independent of the ISA-specific
/// physical register width. gfx1250 stores 32 lanes while RDNA and CDNA store
/// up to 64; both use the same whole-array transport interface.
class VgprStorage {
public:
  VgprStorage() = default;
  VgprStorage(uint32_t *data, uint32_t lane_count, bool shared, uint64_t cpu_flags)
      : data_(data), lane_count_(lane_count), cpu_flags_(static_cast<uint16_t>(cpu_flags)),
        shared_(shared) {}

  explicit operator bool() const { return data_ != nullptr; }
  uint32_t lane_count() const { return lane_count_; }
  uint32_t operator[](size_t lane) const {
    assert(lane < lane_count_);
    return data_[lane];
  }

  // Keep both halves addressable by the ordinary wave-wide read views.
  void set_lane(size_t lane, uint32_t value) const {
    assert(lane < lane_count_);
    data_[lane] = value;
    if (shared_) {
      data_[lane ^ 32] = value;
    }
  }

  // Copy one checked lane window into caller-owned scratch storage.
  void copy_to(uint32_t *values, uint32_t lane_base, uint32_t count,
               uint32_t bit_mask = UINT32_MAX) const {
    assert(lane_base <= lane_count_ && count <= lane_count_ - lane_base);
    if (count == 0) {
      return;
    }
    rj_internal_array_copy_u32(cpu_flags_, values, data_ + lane_base, static_cast<int>(count),
                               bit_mask);
  }

  // Publish a complete window, retaining shared-register mirroring in this owner.
  [[gnu::always_inline]] void store_chunk(uint32_t lane_base, uint32_t count,
                                          const uint32_t *values, uint64_t mask,
                                          uint32_t bit_mask = UINT32_MAX) const {
    assert(lane_base <= lane_count_ && count <= lane_count_ - lane_base);
    if (!count || !bit_mask) {
      return;
    }
    if (!shared_) {
      // Single-lane and small tuple writes are cheaper inline than dispatching.
      if (count <= 4) {
        for (uint32_t i = 0; i < count; ++i) {
          if ((mask >> i) & 1) {
            data_[lane_base + i] = (data_[lane_base + i] & ~bit_mask) | (values[i] & bit_mask);
          }
        }
        return;
      }
      rj_internal_array_copy_masked_u32(cpu_flags_, data_ + lane_base, values,
                                        static_cast<int>(count), mask, bit_mask);
      return;
    }
    assert(lane_count_ == 64);
    mask &= util::mask<uint64_t>(static_cast<int>(count));
    if (!mask) {
      return;
    }
    // Preserve ordered alias behavior, and avoid two bulk calls for sparse writes.
    const uintptr_t source = reinterpret_cast<uintptr_t>(values);
    const uintptr_t storage = reinterpret_cast<uintptr_t>(data_);
    const bool aliases = source < storage + lane_count_ * sizeof(uint32_t) &&
                         storage < source + count * sizeof(uint32_t);
    if (aliases || std::popcount(mask) <= 2) {
      for (; mask; mask &= mask - 1) {
        const unsigned i = std::countr_zero(mask);
        const auto lane = lane_base + i;
        set_lane(lane, (data_[lane] & ~bit_mask) | (values[i] & bit_mask));
      }
      return;
    }
    // A later whole-word write of the high half supersedes its mirrored low write.
    if (count == 64 && bit_mask == UINT32_MAX) {
      mask &= ~(mask >> 32);
    }
    const auto cpu = cpu_flags_;
    for (uint32_t offset = 0; offset < count;) {
      const uint32_t lane = lane_base + offset;
      const uint32_t chunk = std::min(count - offset, 32U - lane % 32);
      const uint64_t selected = (mask >> offset) & util::mask<uint64_t>(chunk);
      if (selected) {
        rj_internal_array_copy_masked_u32(cpu, data_ + lane, values + offset,
                                          static_cast<int>(chunk), selected, bit_mask);
        // Mirror the complete updated word, including preserved bytes.
        rj_internal_array_copy_masked_u32(cpu, data_ + (lane ^ 32), data_ + lane,
                                          static_cast<int>(chunk), selected, UINT32_MAX);
      }
      offset += chunk;
    }
  }

private:
  uint32_t *data_ = nullptr;
  uint32_t lane_count_ = 0;
  uint16_t cpu_flags_ = 0;
  bool shared_ = false;
};

/// @brief Non-owning read-only view of one physical VGPR.
class ConstVgprStorage {
public:
  ConstVgprStorage() = default;
  ConstVgprStorage(const uint32_t *data, uint32_t lane_count, uint64_t cpu_flags)
      : data_(data), lane_count_(lane_count), cpu_flags_(static_cast<uint16_t>(cpu_flags)) {}

  explicit operator bool() const { return data_ != nullptr; }
  uint32_t lane_count() const { return lane_count_; }
  uint32_t operator[](size_t lane) const {
    assert(lane < lane_count_);
    return data_[lane];
  }
  // Copy a lane window without exposing the physical storage pointer.
  void copy_to(uint32_t *values, uint32_t lane_base, uint32_t count,
               uint32_t bit_mask = UINT32_MAX) const {
    assert(lane_base <= lane_count_ && count <= lane_count_ - lane_base);
    if (count == 0) {
      return;
    }
    rj_internal_array_copy_u32(cpu_flags_, values, data_ + lane_base, static_cast<int>(count),
                               bit_mask);
  }

private:
  const uint32_t *data_ = nullptr;
  uint32_t lane_count_ = 0;
  uint16_t cpu_flags_ = 0;
};

/// @brief A `{lo, hi}` pair of typed per-register VGPR storage views for a
/// 64-bit-lane operand. `lo` is the lower-numbered VGPR (reg N, bits [31:0]);
/// `hi` is reg N+1 (bits [63:32]). Either both are valid or both are nullptr.
struct VgprStoragePair64 {
  VgprStorage lo;
  VgprStorage hi;
};

/// @brief Read-only counterpart of `VgprStoragePair64`.
struct ConstVgprStoragePair64 {
  ConstVgprStorage lo;
  ConstVgprStorage hi;
};
} // namespace amdgpu

namespace detail {
template <typename Isa>
void amdgpu_isa_read_lane_chunk_base(const AmdgpuIsaOperand<Isa> &op, const amdgpu::Wavefront &wf,
                                     uint32_t lane_base, uint32_t count, uint32_t *out);
template <typename Isa>
void amdgpu_isa_write_lane_chunk_base(const AmdgpuIsaOperand<Isa> &op, amdgpu::Wavefront &wf,
                                      uint32_t lane_base, uint32_t count, const uint32_t *vals,
                                      uint64_t mask);
} // namespace detail

class ScopedOperandDelegate;

/// @brief Base class for an instruction operand with value resolution.
///
/// @details Instruction execution code treats Operand as a descriptor: it can
/// query names, register references, encoding values, widths, and bulk-access
/// capability. It must not read or write operand values directly. Value access
/// is private backend API used by amdgpu::RegisterAccess so all VGPR reads pass
/// through the observed register-access facade.
class Operand {
public:
  // RegisterAccess is the only instruction-facing facade allowed to enter the
  // operand value-access backend. Keep these hooks private so generated
  // instruction bodies cannot bypass read observation by calling them directly.
  friend class amdgpu::RegisterAccess;
  friend class ScopedOperandDelegate;
  template <typename Isa> friend class AmdgpuIsaOperand;

  Operand() = default;

  /// @brief Construct an operand with the given size and encoding value.
  /// @param size_bits Operand width in bits.
  /// @param encoding_value ISA-specific encoding value identifying the register or literal.
  Operand(int size_bits, int encoding_value)
      : size_bits_(size_bits), encoding_value_(encoding_value) {}
  virtual ~Operand() = default;

  /// Validate encoding constraints deferred until the complete instruction is
  /// decoded. Literal sentinels may replace their provisional operands first.
  Result validate_encoding(const util::DiagnosticEmitter &emit_error = {}) const {
    if (encoding_error_ == EncodingError::None) [[likely]] {
      return Result::success();
    }
    return emit_encoding_error(emit_error);
  }

  /// @brief Human-readable name for this operand (e.g. "v0", "s4", or a literal).
  virtual std::string name() const { return std::to_string(encoding_value_); }

  /// @brief Map this operand to an analysis register reference.
  ///
  /// @details Returns nullopt for literals, labels, waitcnt immediates, message
  /// IDs, and other non-register operands. ISA-specific subclasses override
  /// this using generated OperandType selector ranges so analysis never has to
  /// parse the display string returned by name().
  [[nodiscard]] virtual std::optional<RegisterRef> to_register_ref() const;

  /// @brief Whether encoding_value() belongs to the scalar/source selector namespace.
  [[nodiscard]] virtual bool has_register_selector() const { return false; }

  /// @brief Map this operand to the architectural special register it denotes.
  ///
  /// @details Returns the special RegClass (EXEC/VCC/SCC/M0/PC) for a fieldless
  /// architectural special operand, or nullopt for everything else. This is the
  /// special-register counterpart of to_register_ref(): special registers are
  /// recorded as singleton members of a RegisterSet, which scratch-allocation
  /// liveness projects out with ordinary_only() so they never look allocatable.
  /// ISA-specific subclasses override this from the generated fieldless operand
  /// policy effect column; the base returns nullopt.
  [[nodiscard]] virtual std::optional<RegClass> to_special_reg_class() const;

  /// @brief Raw encoding value from the instruction binary.
  int encoding_value() const { return encoding_value_; }

  /// @brief Full 64-bit literal value when this operand came from a literal64 encoding.
  [[nodiscard]] virtual std::optional<uint64_t> literal64_value() const { return std::nullopt; }

  /// @brief Compile-time constant value of this operand, resolved without any
  /// register/wavefront state, or nullopt for registers and other non-constant
  /// operands.
  ///
  /// @details Unlike `literal64_value()` (which only reports the literal64
  /// encoding), this also resolves inline constants — small integers and the
  /// inline float constants whose value is implied by the encoding. The base
  /// default covers only the literal case; ISA subclasses override it to add
  /// inline-constant resolution. Useful for static analysis (e.g. detecting
  /// `s_mov exec, -1`) where no wavefront is available.
  /// This is the raw scalar carrier, matching read_scalar(); precision-specific
  /// lane formatting and numeric scalar F16 reads may interpret it differently.
  [[nodiscard]] virtual std::optional<uint64_t> const_value() const { return literal64_value(); }

  /// @brief Operand width in bits.
  int size_bits() const { return size_bits_; }

  /// @brief Encoding-derived bytes used by a qualified sub-dword access plan.
  uint8_t register_byte_mask() const { return register_byte_mask_; }
  /// @brief Construction-only, after literal and extension operands are finalized.
  void set_register_byte_mask(uint8_t mask) { register_byte_mask_ = mask; }

  enum class LaneInlineFloatFormat : uint8_t { F16, F32, BF16 };

  /// @brief Format used for floating inline selectors in 16-bit lane reads.
  /// @details Set only during decoded-operand construction, after fixups.
  /// Synthetic operands default to F16, preserving their width-based behavior.
  /// Raw scalar reads, register carriers and literals are unaffected.
  LaneInlineFloatFormat lane_inline_float_format() const { return lane_inline_float_format_; }
  void set_lane_inline_float_format(LaneInlineFloatFormat format) {
    lane_inline_float_format_ = format;
  }

  /// @brief Preserve bytes outside the decoded destination's register byte mask.
  /// @details Construction-only; the decoder publishes immutable operands.
  bool preserve_unwritten_bytes() const { return preserve_unwritten_bytes_; }
  void set_preserve_unwritten_bytes() { preserve_unwritten_bytes_ = true; }

  /// @brief Whether this operand references a VGPR or AccVGPR.
  /// @details A construction-time capability flag. Field-bearing operands are
  /// classified by the ISA-specific subclass constructor using the generated
  /// is_vgpr_operand_type(); fieldless operands get their value from
  /// apply_fieldless_caps(). Accessors query the stored flag directly.
  [[nodiscard]] bool is_vgpr() const { return is_vgpr_; }

  /// @brief Whether this operand yields a real value through the normal read /
  /// bulk accessors. A construction-time capability flag: true for field-bearing
  /// operands and read-enabled fieldless operands. False for inert operands.
  [[nodiscard]] bool reads_value() const { return reads_value_; }

  /// @brief Whether this operand is a valid target for the normal write
  /// accessors. A construction-time capability flag: true for field-bearing
  /// operands and write-enabled fieldless operands. False for inert operands.
  [[nodiscard]] bool is_writable() const { return writable_; }

  /// @brief Whether this operand is fieldless
  /// @details Fieldless operands (has no encoding field in MR ISA) are
  /// constructed from a fixed canonical encoding value rather than a decoded
  /// field. This stays a structural marker: it drives disassembly suppression
  /// and ordinary to_register_ref() suppression, while runtime read/write/bulk
  /// behavior is driven by the capability flags above.
  [[nodiscard]] bool is_fieldless() const { return fieldless_; }

  /// @brief Mark this operand fieldless and apply its runtime capability
  /// policy. Emitted by generated constructors in place of a bare fieldless
  /// marker; the (reads_value, writable, is_vgpr) triple comes from the shared
  /// fieldless operand policy table.
  ///
  /// @warning Construction-only. Call exactly once, from a constructor,
  /// before the operand is observable by any reader. The capability flags are
  /// read locklessly on the CU thread and are assumed immutable after
  /// construction; mutating them on a live operand is a data race.
  void apply_fieldless_caps(bool reads_value, bool writable, bool is_vgpr) {
    assert(!fieldless_ && "apply_fieldless_caps must be called once, at construction");
    // Mirror the FieldlessCaps.__post_init__ invariant: writable/is_vgpr imply
    // reads_value. Otherwise the bulk access path (gated on reads_value via
    // supports_bulk_access/resolved_vgpr_offset) and the scalar write path would
    // disagree for a writable-but-!reads_value operand.
    assert((reads_value || (!writable && !is_vgpr)) &&
           "fieldless caps: writable/is_vgpr require reads_value");
    fieldless_ = true;
    decoded_vgpr_width_ = 0;
    scalar_encoding_ = ScalarEncoding::None;
    whole_vgpr_ = false;
    reads_value_ = reads_value;
    writable_ = writable;
    is_vgpr_ = is_vgpr;
  }

  /// @brief Whether this encoded operand is a wave mask: one bit per lane, so
  /// one SGPR in Wave32 and an SGPR pair in Wave64.
  /// @details A construction-time flag, generated from the MR ISA's
  /// FMT_NUM_M64 data format on Wave32-capable targets (RDNA and gfx1250), for
  /// a consumer that adjusts the operand's width to the wave size. The
  /// encoding does not carry the wave size, so an RDNA decoder sizes the
  /// operand for Wave64. Fieldless VCC and EXEC lane masks stay unmarked,
  /// except a VOPC destination that SDWA sd=1 turns into an encoded SGPR, so
  /// the flag does not find every lane-mask access: a VOPC e32 write of VCC
  /// is a lane mask but unmarked. CDNA1-4 are Wave64-only and leave the flag
  /// clear.
  [[nodiscard]] bool is_wave_mask() const { return wave_mask_; }

  /// @brief Mark this operand a wave mask.
  /// @warning Construction-only, and after any reassignment of the operand,
  /// which resets the flag.
  void set_wave_mask() { wave_mask_ = true; }

  /// @brief Assign the GFX12 VGPR high-bank role for this operand.
  void set_vgpr_msb_role(amdgpu::VgprMsbRole role) { vgpr_msb_role_ = role; }
  // Memory operands also have bank roles. Only VALU sources substitute
  // the whole tuple when a register exceeds the allocation.
  void set_valu_source_role(amdgpu::VgprMsbRole role) {
    vgpr_msb_role_ = role;
    valu_source_ = true;
  }
  void copy_vgpr_role(const Operand &other) {
    vgpr_msb_role_ = other.vgpr_msb_role_;
    valu_source_ = other.valu_source_;
    vopd_source_ = other.vopd_source_;
  }
  void set_vopd_source() { vopd_source_ = true; }
  [[nodiscard]] bool is_vopd_source() const { return vopd_source_; }

  /// @brief Return the GFX12 VGPR high-bank role for this operand.
  [[nodiscard]] amdgpu::VgprMsbRole vgpr_msb_role() const { return vgpr_msb_role_; }

  /// @brief Unified VGPR index for this operand (0-511).
  /// @details Maps AMDGPU encoding ranges to a unified index space:
  ///   VGPRs 0-255, AccVGPRs 256-511. Only valid when is_vgpr() is true.
  [[nodiscard]] uint16_t unified_vgpr_index() const {
    if (encoding_value_ >= 768) {
      return static_cast<uint16_t>(encoding_value_ - 512);
    }
    if (encoding_value_ >= 512) {
      return static_cast<uint16_t>(encoding_value_ - 256);
    }
    if (encoding_value_ >= 256) {
      return static_cast<uint16_t>(encoding_value_ - 256);
    }
    return static_cast<uint16_t>(encoding_value_);
  }

  /// @brief Decoded VGPR identity, with ACC in the unified 256+ register range.
  /// @details The current wave's MSB/GPR_IDX state is deliberately not applied here.
  [[nodiscard]] std::optional<RegisterRef> decoded_vgpr() const {
    if (!decoded_vgpr_width_) {
      return std::nullopt;
    }
    return RegisterRef{RegClass::VGPR, decoded_vgpr_index_, decoded_vgpr_width_};
  }

  enum class ScalarEncoding : uint8_t { None, Selector, Immediate };

  /// Executable scalar selectors and word immediates can share the same raw bits.
  /// A delegate supplies its own values regardless of the original encoding.
  [[nodiscard]] ScalarEncoding decoded_scalar_encoding() const {
    return delegate_ ? ScalarEncoding::None : scalar_encoding_;
  }

  /// Ordinary whole VGPRs with an execution backend have an eight-bit base index.
  /// Check the original selector and width because tuple extraction can adjust
  /// either without changing the decoded reference. Dynamic indexing and
  /// allocation bounds still have to be resolved against the issuing wave.
  [[nodiscard]] std::optional<uint8_t> decoded_whole_vgpr() const {
    if (!whole_vgpr_ || delegate_ || size_bits_ != 32 * decoded_vgpr_width_ ||
        encoding_value_ != decoded_vgpr_index_ + (biased_vgpr_selector_ ? 256 : 0)) {
      return std::nullopt;
    }
    return static_cast<uint8_t>(decoded_vgpr_index_);
  }

  /// @brief Number of consecutive VGPRs this operand spans.
  [[nodiscard]] uint16_t vgpr_count() const {
    return static_cast<uint16_t>(std::max(1, (size_bits_ + 31) / 32));
  }

private:
  Result emit_encoding_error(const util::DiagnosticEmitter &emit_error) const;

  // Value access is intentionally private. Instruction implementations use
  // RegisterAccess; Operand remains the ISA-specific resolver/backend.
  // The concrete operand must implement each accessor used by its execution
  // backend. Descriptor-only operands do not support value access, and staged
  // source delegates do not support writes. Calling an unimplemented base
  // accessor is a programmer error, not a rejected guest operand encoding.
  // Missing concrete backends retain a wavefront execution error. Any returned
  // scalar zero is a placeholder; direct callers must stop on that error.

  /// @brief Read this operand as a scalar 32-bit value.
  /// @param wf Wavefront providing register state.
  /// @returns The 32-bit scalar value.
  virtual uint32_t read_scalar(const amdgpu::Wavefront &wf) const;

  /// @brief Read this operand's value for a specific SIMD lane.
  ///
  /// @details For scalar operands, broadcasts the scalar value to all lanes.
  /// For vector operands, reads the lane from the vector register.
  /// @param wf Wavefront providing register state.
  /// @param lane SIMD lane index.
  /// @returns The 32-bit lane value.
  virtual uint32_t read_lane(const amdgpu::Wavefront &wf, uint32_t lane) const;

  /// @brief Write a scalar 32-bit value to this operand's destination.
  /// @param[in,out] wf Wavefront providing register state.
  /// @param val Value to write.
  virtual void write_scalar(amdgpu::Wavefront &wf, uint32_t val) const;

  /// @brief Write a 32-bit value to a specific SIMD lane of this operand.
  /// @param[in,out] wf Wavefront providing register state.
  /// @param lane SIMD lane index.
  /// @param val Value to write.
  virtual void write_lane(amdgpu::Wavefront &wf, uint32_t lane, uint32_t val) const;

  /// @brief Read a 64-bit value from a SIMD lane (VGPR pair).
  /// @param wf Wavefront providing register state.
  /// @param lane SIMD lane index.
  /// @returns The 64-bit lane value.
  virtual uint64_t read_lane64(const amdgpu::Wavefront &wf, uint32_t lane) const;

  /// @brief Write a 64-bit value to a SIMD lane (VGPR pair).
  /// @param[in,out] wf Wavefront providing register state.
  /// @param lane SIMD lane index.
  /// @param val Value to write.
  virtual void write_lane64(amdgpu::Wavefront &wf, uint32_t lane, uint64_t val) const;

  /// @brief Read this operand as a 64-bit scalar (e.g., SGPR pair, VCC, EXEC).
  /// @param wf Wavefront providing register state.
  /// @returns The 64-bit scalar value.
  virtual uint64_t read_scalar64(const amdgpu::Wavefront &wf) const;

  /// @brief Write a 64-bit scalar value (e.g., SGPR pair, VCC, EXEC).
  /// @param[in,out] wf Wavefront providing register state.
  /// @param val Value to write.
  virtual void write_scalar64(amdgpu::Wavefront &wf, uint64_t val) const;

public:
  /// @brief Return the active read delegate, if any.
  ///
  /// Delegate mutation is restricted to ScopedOperandDelegate so restoration
  /// cannot be skipped on exceptions or early returns.
  Operand *delegate() const { return delegate_; }

  /// @brief Whether this operand and its read delegate support value access.
  /// @details Generated execution callbacks check this when delegates are active,
  /// before reading any values. Decoded operands otherwise retain the backend
  /// captured alongside their instruction callback and must not be replaced.
  /// Model-only operands remain usable for decoding and analysis. The base
  /// descriptor has no value access; subclasses with value storage or callbacks
  /// must opt in and check their delegate chain.
  [[nodiscard]] virtual bool execution_backend_available() const { return false; }

  /// @brief Whether this operand supports reading or writing a contiguous chunk of lanes.
  ///
  /// @details Default is false. Arch subclasses override to return true for
  /// operands whose per-lane values can be read or written as a contiguous
  /// uint32_t buffer (VGPRs, SGPR/immediate/inline-const broadcasts, DPP/SDWA
  /// delegated operands). Kernels gate bulk access paths on this predicate; if
  /// any source/dest reports false, the kernel falls back to its scalar loop.
  virtual bool supports_bulk_access() const {
    if (delegate_) {
      return delegate_->supports_bulk_access();
    }
    return false;
  }

private:
  void set_delegate(Operand *delegate) { delegate_ = delegate; }

  /// @brief Fill `out[0..count)` with operand values for lanes
  /// `[lane_base, lane_base + count)`.
  ///
  /// @details Default implementation calls `read_lane` per element so any
  /// operand stays correct without an override. Arch subclasses override with
  /// memcpy-based VGPR reads or scalar broadcasts.
  virtual void read_lane_chunk(const amdgpu::Wavefront &wf, uint32_t lane_base, uint32_t count,
                               uint32_t *out) const {
    if (delegate_) {
      delegate_->read_lane_chunk(wf, lane_base, count, out);
      return;
    }
    for (uint32_t i = 0; i < count; ++i) {
      out[i] = read_lane(wf, lane_base + i);
    }
  }

  /// @brief Apply masked write of `vals[0..count)` to lanes
  /// `[lane_base, lane_base + count)`. Bit `i` of `mask` enables lane `i`.
  virtual void write_lane_chunk(amdgpu::Wavefront &wf, uint32_t lane_base, uint32_t count,
                                const uint32_t *vals, uint64_t mask) const {
    for (uint32_t i = 0; i < count; ++i) {
      if (mask & (1ULL << i)) {
        write_lane(wf, lane_base + i, vals[i]);
      }
    }
  }

public:
  // These stay public: subclass constructors and decode/disassembly paths read
  // and set size_bits_/encoding_value_/vgpr_msb_role_ directly. The capability
  // flags below are protected instead because they are construction-only and
  // read locklessly on the hot path, so only the class hierarchy may set them.
  int size_bits_ = 0;
  int encoding_value_ = 0;
  amdgpu::VgprMsbRole vgpr_msb_role_ = amdgpu::VgprMsbRole::None;
  uint8_t register_byte_mask_ = 0xf;

protected:
  /// @brief Record MissingExecutionBackend on the wavefront without throwing.
  static void report_missing_execution_backend(const amdgpu::Wavefront &wf);

  enum class EncodingError : uint8_t {
    None,
    InvalidSelector,
    InvalidScalarRegisterSelector,
    InvalidLaneSelector,
    InvalidExecSelector,
    InvalidVgprSourceSelector,
    InvalidScalarSourceSelector,
  };

  void defer_encoding_error(EncodingError error) { encoding_error_ = error; }

  /// Called only with a captured AMDGPU execution backend. Keep the kind,
  /// since a copy extracted from a wider operand can advance its selector.
  void initialize_scalar_encoding(bool immediate, bool selector) {
    if (immediate) {
      scalar_encoding_ = ScalarEncoding::Immediate;
    } else if (selector && static_cast<uint32_t>(encoding_value_) < 256) {
      scalar_encoding_ = ScalarEncoding::Selector;
    }
  }

  /// Construction-only normalization of a selector into its decoded register.
  void initialize_vgpr_reference(uint16_t index) {
    decoded_vgpr_index_ = index;
    assert(size_bits_ >= 0);
    decoded_vgpr_width_ = static_cast<uint8_t>(std::max(1u, unsigned(size_bits_) / 32));
    biased_vgpr_selector_ = encoding_value_ == index + 256;
    whole_vgpr_ = index < 256 && size_bits_ == 32 * decoded_vgpr_width_ &&
                  (encoding_value_ == index || biased_vgpr_selector_) &&
                  execution_backend_available();
  }

  /// @brief Capability/role flags, immutable after decoded operands are ready.
  /// Subclass constructors set is_vgpr_; fieldless operands get their capability
  /// triple from apply_fieldless_caps(), and generated constructors mark wave
  /// masks with set_wave_mask(). Construction-only setters finish source formats
  /// and write windows after literal/extension fixups. CU readers rely on these
  /// flags remaining immutable once decoding publishes the operand.
  ///
  /// Defaults describe a normal field-bearing operand (readable, writable,
  /// not fieldless, not a wave mask).
  uint16_t decoded_vgpr_index_ = 0;
  uint8_t decoded_vgpr_width_ = 0;
  bool is_vgpr_ : 1 = false;
  bool reads_value_ : 1 = true;
  bool writable_ : 1 = true;
  bool fieldless_ : 1 = false;
  bool wave_mask_ : 1 = false;
  LaneInlineFloatFormat lane_inline_float_format_ : 2 = LaneInlineFloatFormat::F16;
  bool preserve_unwritten_bytes_ : 1 = false;
  EncodingError encoding_error_ = EncodingError::None;
  bool vopd_source_ : 1 = false;
  ScalarEncoding scalar_encoding_ : 2 = ScalarEncoding::None;
  bool whole_vgpr_ : 1 = false;
  bool biased_vgpr_selector_ : 1 = false;
  bool valu_source_ : 1 = false;

private:
  // Bulk operand access backend for RegisterAccess.
  //
  // Instruction emulators should not call these hooks directly. They acquire
  // read/write/read-write views from `amdgpu::RegisterAccess`, which centralizes
  // plugin read observation and destination write resolution. These hooks remain
  // as the operand-specific storage/notification backend for that facade.

  std::optional<uint32_t> vgpr_base(const amdgpu::Wavefront &wf) const {
    if (delegate_) {
      return delegate_->vgpr_base(wf);
    }
    return vgpr_base_impl(wf);
  }

  std::optional<uint32_t> vgpr_base_mut(amdgpu::Wavefront &wf) const {
    return vgpr_base_mut_impl(wf);
  }

  amdgpu::ConstVgprStorage vgpr_storage(const amdgpu::Wavefront &wf) const {
    if (delegate_) {
      return delegate_->vgpr_storage(wf);
    }
    return vgpr_storage_impl(wf);
  }

  amdgpu::VgprStorage vgpr_storage_mut(amdgpu::Wavefront &wf) const {
    return vgpr_storage_mut_impl(wf);
  }

  void notify_vgpr_read(const amdgpu::Wavefront &wf, uint64_t lane_mask, uint8_t byte_mask) const {
    if (delegate_) {
      delegate_->notify_vgpr_read(wf, lane_mask, byte_mask);
      return;
    }
    notify_vgpr_read_impl(wf, lane_mask, byte_mask);
  }

  void notify_vgpr_read64(const amdgpu::Wavefront &wf, uint64_t lane_mask,
                          uint8_t byte_mask) const {
    if (delegate_) {
      delegate_->notify_vgpr_read64(wf, lane_mask, byte_mask);
      return;
    }
    notify_vgpr_read64_impl(wf, lane_mask, byte_mask);
  }

  void notify_vgpr_write_mut(amdgpu::Wavefront &wf, uint64_t lane_mask, uint8_t byte_mask) const {
    notify_vgpr_write_mut_impl(wf, lane_mask, byte_mask);
  }

  void notify_vgpr_write64_mut(amdgpu::Wavefront &wf, uint64_t lane_mask, uint8_t byte_mask) const {
    notify_vgpr_write64_mut_impl(wf, lane_mask, byte_mask);
  }

  amdgpu::ConstVgprStoragePair64 vgpr_storage64(const amdgpu::Wavefront &wf) const {
    if (delegate_) {
      return delegate_->vgpr_storage64(wf);
    }
    return vgpr_storage64_impl(wf);
  }

  amdgpu::VgprStoragePair64 vgpr_storage64_mut(amdgpu::Wavefront &wf) const {
    return vgpr_storage64_mut_impl(wf);
  }

  /// @brief If this operand resolves to per-lane VGPR storage, return its
  /// physical register index (`wf.vgpr_alloc().base + offset`). Otherwise
  /// nullopt (SGPR/imm/inline-const/DPP) — the caller broadcasts a scalar.
  /// RegisterAccess passes this index to the plugin read-notification hook with
  /// the full register extent.
  virtual std::optional<uint32_t> vgpr_base_impl(const amdgpu::Wavefront &wf) const {
    (void)wf;
    return std::nullopt;
  }

  /// @brief Mutable-destination counterpart of `vgpr_base_impl`.
  ///
  /// Write-side resolution is separate because GPR indexing can select a
  /// different physical register for destination operands than for sources.
  virtual std::optional<uint32_t> vgpr_base_mut_impl(amdgpu::Wavefront &wf) const {
    (void)wf;
    return std::nullopt;
  }

  /// @brief If this operand resolves to per-lane VGPR storage, return a typed
  /// const view of that register. Otherwise an empty view — the caller falls
  /// back to a scalar broadcast via `read_scalar`. Resolves the storage in a
  /// single virtual call without a
  /// raw pointer crossing the instruction-facing RegisterAccess API.
  virtual amdgpu::ConstVgprStorage vgpr_storage_impl(const amdgpu::Wavefront &wf) const {
    (void)wf;
    return {};
  }

  /// @brief Mutable counterpart of `vgpr_storage` for the dst write path
  /// (no delegate — a dst is never DPP/SDWA).
  virtual amdgpu::VgprStorage vgpr_storage_mut_impl(amdgpu::Wavefront &wf) const {
    (void)wf;
    return {};
  }

  /// @brief Notify the plugin system that this operand's VGPR was read
  /// by lanes in `lane_mask`. No-op for non-VGPR operands.
  virtual void notify_vgpr_read_impl(const amdgpu::Wavefront & /*wf*/, uint64_t /*lane_mask*/,
                                     uint8_t /*byte_mask*/) const {}

  /// @brief 64-bit counterpart of `notify_vgpr_read`; a per-lane f64/i64 read
  /// consumes two consecutive VGPRs, so VGPR operands notify both halves.
  virtual void notify_vgpr_read64_impl(const amdgpu::Wavefront & /*wf*/, uint64_t /*lane_mask*/,
                                       uint8_t /*byte_mask*/) const {}

  /// @brief Notify that this mutable destination operand's VGPR was written.
  /// No-op for non-VGPR operands.
  virtual void notify_vgpr_write_mut_impl(amdgpu::Wavefront & /*wf*/, uint64_t /*lane_mask*/,
                                          uint8_t /*byte_mask*/) const {}

  /// @brief 64-bit counterpart of `notify_vgpr_write_mut`.
  virtual void notify_vgpr_write64_mut_impl(amdgpu::Wavefront & /*wf*/, uint64_t /*lane_mask*/,
                                            uint8_t /*byte_mask*/) const {}

  /// @brief 64-bit-lane counterpart of `vgpr_storage`. A per-lane f64/i64
  /// value occupies two consecutive VGPRs (reg N + reg N+1), so this returns a
  /// `{lo, hi}` pair of typed register views (lo = reg N, hi = reg N+1) in a
  /// SINGLE virtual dispatch. Returns empty views when the operand is
  /// not contiguous VGPR storage — the caller broadcasts via `read_scalar64`.
  virtual amdgpu::ConstVgprStoragePair64 vgpr_storage64_impl(const amdgpu::Wavefront &wf) const {
    (void)wf;
    return {};
  }

  /// @brief Mutable counterpart of `vgpr_storage64` for the 64-bit dst
  /// write path; returns writable `{lo, hi}` register views or
  /// empty views.
  virtual amdgpu::VgprStoragePair64 vgpr_storage64_mut_impl(amdgpu::Wavefront &wf) const {
    (void)wf;
    return {};
  }

private:
  Operand *delegate_ = nullptr;
};

/// @brief Return the register reference with a Wave32 SGPR wave mask narrowed
///        to one register.
/// @details A wave mask is one SGPR in Wave32, where decoders may name the
/// Wave64 pair. Every other operand, and every operand in Wave64, keeps its
/// decoded width.
[[nodiscard]] inline RegisterRef wave_sized_register(const Operand &op, RegisterRef ref,
                                                     uint32_t wave_size) {
  if (wave_size == 32 && ref.cls == RegClass::SGPR && op.is_wave_mask()) {
    ref.width = 1;
  }
  return ref;
}

/// @brief ISA-parameterized operand that adds an ISA-specific operand type tag.
/// @tparam Isa ISA traits type providing an OperandType enum or type alias.
template <typename Isa> class IsaOperand : public Operand {
public:
  IsaOperand() = default;

  /// @brief Construct an ISA operand with size, type, and encoding value.
  /// @param size_bits Operand width in bits.
  /// @param opr_type ISA-specific operand type (e.g. SGPR, VGPR, literal).
  /// @param encoding_value ISA-specific encoding value identifying the register or literal.
  IsaOperand(int size_bits, typename Isa::OperandType opr_type, int encoding_value = 0)
      : Operand(size_bits, encoding_value), opr_type_(opr_type) {}

  /// @brief ISA-specific operand type tag.
  typename Isa::OperandType opr_type_{};
};

/// @brief AMDGPU-flavored `IsaOperand` that provides the bulk-access
/// overrides (`supports_bulk_access`, `read_lane_chunk`, `write_lane_chunk`,
/// `vgpr_storage`, `vgpr_storage_mut`, the 64-bit pair forms, and
/// `vgpr_base`) so per-arch `Operand` subclasses do
/// not duplicate the same body across 9 ISAs. The implementations live
/// in `isa_operand_bulk_inl.h` and call into the per-arch `Isa::`
/// traits struct (`resolved_vgpr_offset`, `is_immediate_type`,
/// `can_resolve_src_scalar`, `resolve_src_scalar`). Non-AMDGPU arches
/// (e.g. RISC-V) inherit directly from `IsaOperand` and use the base
/// `Operand` defaults.
///
/// This remains as the generator fallback for AMDGPU profiles that opt out of
/// split execution sources. Built-in AMDGPU targets use `IsaOperand` plus a
/// per-target execution table instead. Execution-only fallback definitions live
/// in `isa_operand_bulk_inl.h`.
///
/// @tparam Isa AMDGPU arch ISA traits for operand classification and register resolution.
template <typename Isa> class AmdgpuIsaOperand : public IsaOperand<Isa> {
public:
  using IsaOperand<Isa>::IsaOperand;

  bool supports_bulk_access() const override;

private:
  template <typename OtherIsa>
  friend void detail::amdgpu_isa_read_lane_chunk_base(const AmdgpuIsaOperand<OtherIsa> &op,
                                                      const amdgpu::Wavefront &wf,
                                                      uint32_t lane_base, uint32_t count,
                                                      uint32_t *out);
  template <typename OtherIsa>
  friend void detail::amdgpu_isa_write_lane_chunk_base(const AmdgpuIsaOperand<OtherIsa> &op,
                                                       amdgpu::Wavefront &wf, uint32_t lane_base,
                                                       uint32_t count, const uint32_t *vals,
                                                       uint64_t mask);

  void read_lane_chunk(const amdgpu::Wavefront &wf, uint32_t lane_base, uint32_t count,
                       uint32_t *out) const override;
  void write_lane_chunk(amdgpu::Wavefront &wf, uint32_t lane_base, uint32_t count,
                        const uint32_t *vals, uint64_t mask) const override;

  std::optional<uint32_t> vgpr_base_impl(const amdgpu::Wavefront &wf) const override;
  std::optional<uint32_t> vgpr_base_mut_impl(amdgpu::Wavefront &wf) const override;
  amdgpu::ConstVgprStorage vgpr_storage_impl(const amdgpu::Wavefront &wf) const override;
  amdgpu::VgprStorage vgpr_storage_mut_impl(amdgpu::Wavefront &wf) const override;
  amdgpu::ConstVgprStoragePair64 vgpr_storage64_impl(const amdgpu::Wavefront &wf) const override;
  amdgpu::VgprStoragePair64 vgpr_storage64_mut_impl(amdgpu::Wavefront &wf) const override;
  void notify_vgpr_read_impl(const amdgpu::Wavefront &wf, uint64_t lane_mask,
                             uint8_t byte_mask) const override;
  void notify_vgpr_read64_impl(const amdgpu::Wavefront &wf, uint64_t lane_mask,
                               uint8_t byte_mask) const override;
  void notify_vgpr_write_mut_impl(amdgpu::Wavefront &wf, uint64_t lane_mask,
                                  uint8_t byte_mask) const override;
  void notify_vgpr_write64_mut_impl(amdgpu::Wavefront &wf, uint64_t lane_mask,
                                    uint8_t byte_mask) const override;
};

/// @brief Temporarily redirect operand reads through another operand.
///
/// Restores the previous delegate on scope exit, including exception and early
/// return paths. A null delegate leaves the operand unchanged.
/// @details Delegates may be installed before a decoded execution callback or
/// temporarily inside execute_impl. Bindings and execution must stay on the same
/// thread; the decoded instruction must not be used concurrently while bound.
class ScopedOperandDelegate {
public:
  ScopedOperandDelegate(Operand &operand, Operand *delegate) noexcept {
    if (!delegate) {
      return;
    }
    operand_ = &operand;
    previous_ = operand.delegate();
    operand.set_delegate(delegate);
    ++active_count();
  }

  ~ScopedOperandDelegate() noexcept { restore(); }

  /// @brief Whether this thread has bindings requiring execution preflight.
  [[nodiscard]] static bool active() noexcept { return active_count() != 0; }

  ScopedOperandDelegate(const ScopedOperandDelegate &) = delete;
  ScopedOperandDelegate &operator=(const ScopedOperandDelegate &) = delete;
  ScopedOperandDelegate(ScopedOperandDelegate &&) = delete;
  ScopedOperandDelegate &operator=(ScopedOperandDelegate &&) = delete;

private:
  void restore() noexcept {
    if (!operand_) {
      return;
    }
    operand_->set_delegate(previous_);
    --active_count();
    operand_ = nullptr;
  }

  // One exported accessor keeps module-local inline bindings visible to preflight.
  RJ_API_EXPORT static size_t &active_count() noexcept;
  Operand *operand_ = nullptr;
  Operand *previous_ = nullptr;
};

} // namespace rocjitsu

#endif // ROCJITSU_ISA_OPERAND_H_
