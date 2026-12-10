// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_ISA_AMDGPU_SHARED_SCALAR_OPERAND_RESOLVE_H_
#define ROCJITSU_ISA_AMDGPU_SHARED_SCALAR_OPERAND_RESOLVE_H_

#include "rocjitsu/isa/arch/amdgpu/shared/flat_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_static_resolve.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include <cstdint>
#include <optional>

namespace rocjitsu {
namespace amdgpu {

// GFX9 SALU redirects an unallocated source tuple to s[0:width) and discards its destination.
inline bool scalar_gpr_out_of_range(const Wavefront &wf, uint32_t selector, uint32_t width) {
  return (selector < kFlatScratchSelectorFirst || wf.cu().arch() == rocjitsu::IsaFamily::Cdna4) &&
         wf.exceeds_rounded_sgpr_allocation(selector, width);
}

inline uint64_t resolve_flat_scratch_base(const Wavefront &wf) {
  return wf.cu().arch() == rocjitsu::IsaFamily::Cdna5 ? gfx1250_flat_scratch_base(wf)
                                                      : wf.scratch_base();
}

inline bool scalar_pair_crosses_register_region(const Wavefront &wf, int ev) {
  if (ev == static_cast<int>(kScalarSgprSelectorLast) || ev == static_cast<int>(kVccSelectorLast) ||
      ev == static_cast<int>(kTtmpSelectorLast) || ev == static_cast<int>(kExecSelectorLast)) {
    return true;
  }
  const bool legacy = arch_uses_legacy_flat_scratch_sgprs(wf.cu().arch());
  return legacy ? ev == 101 || ev == static_cast<int>(kFlatScratchSelectorLast)
                : ev == static_cast<int>(kFlatScratchBaseSelectorLast);
}

// resolve_src_scalar_statically() (the wavefront-free inline-constant subset) is
// defined in scalar_static_resolve.h, included above, so model-side code can use
// it without depending on the vm/ simulator layer. Keep the encoding-value
// handling in resolve_src_scalar() below in sync with it.

// The value of a scalar source operand resolvable from wavefront state alone
// (SGPR/VCC/EXEC/M0 reads plus inline constants). `m0_ev` is the M0 encoding
// value for this arch (124 on most arches; 125 on RDNA 3 / RDNA 3.5 / RDNA4
// / GFX1250, where 124 is the NULL slot).
// Compile-time readers preserve the three-argument execution ABI. Passing
// capturing callbacks at runtime would spill wave references on every broadcast.
template <auto ReadSgpr, auto ReadTtmp>
inline uint32_t resolve_src_scalar_value(const Wavefront &wf, int ev, int m0_ev) {
  if (arch_uses_legacy_flat_scratch_sgprs(wf.cu().arch()) &&
      ev == static_cast<int>(kFlatScratchSelectorFirst)) {
    return static_cast<uint32_t>(wf.scratch_base());
  }
  if (arch_uses_legacy_flat_scratch_sgprs(wf.cu().arch()) &&
      ev == static_cast<int>(kFlatScratchSelectorLast)) {
    return static_cast<uint32_t>(wf.scratch_base() >> 32);
  }
  if (ev <= static_cast<int>(kScalarSgprSelectorLast)) {
    return ReadSgpr(wf, scalar_gpr_out_of_range(wf, ev, 1) ? 0u : static_cast<uint32_t>(ev));
  }
  if (ev == static_cast<int>(kVccSelectorFirst)) {
    return static_cast<uint32_t>(wf.vcc());
  }
  if (ev == static_cast<int>(kVccSelectorLast)) {
    return static_cast<uint32_t>(wf.vcc() >> 32);
  }
  // TTMP0-15 are the trap handler's private scratch registers. They are NOT
  // part of the wave's SGPR allocation: hardware banks them separately, the CP
  // seeds them with the dispatch/queue identity that rocm-dbgapi reads back out
  // of the CWSR area, and a shader that never enters a trap must not be able to
  // clobber them through an SGPR write.
  if (ev >= static_cast<int>(kTtmpSelectorFirst) && ev <= static_cast<int>(kTtmpSelectorLast)) {
    return wf.shader_can_access_ttmp()
               ? ReadTtmp(wf, static_cast<uint32_t>(ev) - kTtmpSelectorFirst)
               : 0u;
  }
  if (scalar_selector_is_null(wf.cu().arch(), static_cast<uint32_t>(ev))) {
    return 0u; // NULL
  }
  if (ev == m0_ev) {
    return wf.m0();
  }
  if (ev == static_cast<int>(kExecSelectorFirst)) {
    return static_cast<uint32_t>(wf.exec_raw());
  }
  if (ev == static_cast<int>(kExecSelectorLast)) {
    return static_cast<uint32_t>(wf.exec_raw() >> 32);
  }
  if (ev >= 128 && ev <= 192) {
    return static_cast<uint32_t>(ev - 128);
  }
  if (ev >= 193 && ev <= 208) {
    return static_cast<uint32_t>(static_cast<int32_t>(-(ev - 192)));
  }
  if (ev == static_cast<int>(kFlatScratchBaseSelectorFirst)) {
    return static_cast<uint32_t>(resolve_flat_scratch_base(wf)); // SRC_FLAT_SCRATCH_BASE_LO
  }
  if (ev == static_cast<int>(kFlatScratchBaseSelectorLast)) {
    return static_cast<uint32_t>(resolve_flat_scratch_base(wf) >> 32); // SRC_FLAT_SCRATCH_BASE_HI
  }
  if (ev == 240) {
    return 0x3F000000u; // 0.5f
  }
  if (ev == 241) {
    return 0xBF000000u; // -0.5f
  }
  if (ev == 242) {
    return 0x3F800000u; // 1.0f
  }
  if (ev == 243) {
    return 0xBF800000u; // -1.0f
  }
  if (ev == 244) {
    return 0x40000000u; // 2.0f
  }
  if (ev == 245) {
    return 0xC0000000u; // -2.0f
  }
  if (ev == 246) {
    return 0x40800000u; // 4.0f
  }
  if (ev == 247) {
    return 0xC0800000u; // -4.0f
  }
  if (ev == 248) {
    return 0x3E22F983u; // 1/(2*pi)
  }
  // On gfx10.3 these operands contain 64-bit addresses. B32 reads the low
  // dword; software that needs the aperture tag uses the upper half of a B64 move.
  const auto aperture_word = [&](uint64_t address) {
    return static_cast<uint32_t>(wf.cu().arch() == rocjitsu::IsaFamily::Rdna2 ? address
                                                                              : address >> 32);
  };
  if (ev == 235) {
    return aperture_word(wf.shared_aperture_base()); // SRC_SHARED_BASE
  }
  if (ev == 236) {
    return aperture_word(wf.shared_aperture_limit()); // SRC_SHARED_LIMIT
  }
  if (ev == 237) {
    return aperture_word(wf.private_aperture_base()); // SRC_PRIVATE_BASE
  }
  if (ev == 238) {
    return aperture_word(wf.private_aperture_limit()); // SRC_PRIVATE_LIMIT
  }
  if (ev == 239) {
    return 0u; // No ordered pixel waves in a compute dispatch.
  }
  if (ev == 250) {
    return 0u; // NULL
  }
  if (ev == 251) {
    return wf.vcc_mask() == 0 ? 1u : 0u; // VCCZ
  }
  if (ev == 252) {
    return wf.exec() == 0 ? 1u : 0u; // EXECZ
  }
  if (ev == 253) {
    return wf.read_scc() ? 1u : 0u; // SCC
  }
  wf.report_instruction_execution_error(InstructionExecutionError::InvalidInstructionEncoding);
  return 0u;
}

inline uint32_t resolve_src_scalar(const Wavefront &wf, int ev, int m0_ev) {
  if (wf.has_direct_sgprs(static_cast<uint32_t>(ev), 1)) {
    return RegisterAccess(wf).read_sgpr(wf.sgpr_alloc().base + static_cast<uint32_t>(ev));
  }
  observe_scalar_selector_alias(wf, ev, 1, false);
  return resolve_src_scalar_value<[](const Wavefront &wave, uint32_t reg) {
    return RegisterAccess(wave).read_sgpr(wave.sgpr_alloc().base + reg);
  },
                                  [](const Wavefront &wave, uint32_t reg) {
                                    return RegisterAccess(wave).read_ttmp(reg);
                                  }>(wf, ev, m0_ev);
}

inline std::optional<uint32_t>
resolve_lane_inline_float_statically(int ev, Operand::LaneInlineFloatFormat format) {
  switch (format) {
  case Operand::LaneInlineFloatFormat::F16:
    return resolve_inline_float16_statically(ev);
  case Operand::LaneInlineFloatFormat::BF16:
    return resolve_inline_bfloat16_statically(ev);
  case Operand::LaneInlineFloatFormat::F32:
    if (is_inline_float_src(ev)) {
      return static_cast<uint32_t>(*resolve_src_scalar_statically(ev));
    }
    return std::nullopt;
  }
  return std::nullopt;
}

// Only floating inline selectors depend on the lane's numeric format.
// Registers, integer inlines and literals retain their raw carriers.
inline uint32_t resolve_src_scalar16(const Wavefront &wf, int ev, int m0_ev,
                                     Operand::LaneInlineFloatFormat format) {
  if (auto value = resolve_lane_inline_float_statically(ev, format)) {
    return *value;
  }
  return resolve_src_scalar(wf, ev, m0_ev);
}

// Must stay in sync with resolve_src_scalar above. This returns true for exactly
// the encoding values that resolve without reporting UnsupportedOperandValue.
// Isa::supports_bulk_access_value() uses it to keep the bulk access path off operands whose
// scalar broadcast would report a guest execution failure.
inline bool can_resolve_src_scalar(int ev, rocjitsu::IsaFamily arch) {
  const int m0_ev = static_cast<int>(scalar_m0_selector(arch));
  bool ok =
      (ev >= 0 && ev <= static_cast<int>(kVccSelectorLast)) ||
      (ev >= static_cast<int>(kTtmpSelectorFirst) && ev <= static_cast<int>(kTtmpSelectorLast)) ||
      ev == static_cast<int>(kLegacyM0Selector) ||
      (ev >= static_cast<int>(kExecSelectorFirst) && ev <= static_cast<int>(kExecSelectorLast)) ||
      (ev >= 128 && ev <= 208) || (ev >= 235 && ev <= 248) || (ev >= 250 && ev <= 253) ||
      scalar_selector_is_null(arch, static_cast<uint32_t>(ev));
  if (m0_ev == static_cast<int>(kModernM0Selector)) {
    ok = ok || ev == static_cast<int>(kModernM0Selector) ||
         ev == static_cast<int>(kFlatScratchBaseSelectorFirst) ||
         ev == static_cast<int>(kFlatScratchBaseSelectorLast);
  }
  return ok;
}

inline uint64_t resolve_src_scalar64(const Wavefront &wf, int ev, int m0_ev) {
  if (wf.has_direct_sgprs(static_cast<uint32_t>(ev), 2)) {
    return RegisterAccess(wf).read_sgpr64(wf.sgpr_alloc().base + static_cast<uint32_t>(ev));
  }
  observe_scalar_selector_alias(wf, ev, 2, false);
  if (scalar_pair_crosses_register_region(wf, ev)) {
    wf.report_undefined_behavior("64-bit scalar source crosses a register region");
    return 0u;
  }
  if (is_src_scalar_register_pair(ev)) {
    if (arch_uses_legacy_flat_scratch_sgprs(wf.cu().arch()) &&
        ev == static_cast<int>(kFlatScratchSelectorFirst)) {
      return wf.scratch_base();
    }
    if (ev <= static_cast<int>(kScalarSgprSelectorLast)) {
      return RegisterAccess(wf).read_sgpr64(
          wf.sgpr_alloc().base +
          (scalar_gpr_out_of_range(wf, ev, 2) ? 0u : static_cast<uint32_t>(ev)));
    }
    if (ev == static_cast<int>(kVccSelectorFirst)) {
      return wf.vcc();
    }
    if (ev >= static_cast<int>(kTtmpSelectorFirst) &&
        ev < static_cast<int>(kTtmpSelectorLast)) { // TTMP pair; see resolve_src_scalar()
      return RegisterAccess(wf).read_ttmp64(static_cast<uint32_t>(ev) - kTtmpSelectorFirst);
    }
    if (ev == static_cast<int>(kExecSelectorFirst)) {
      return wf.exec_raw();
    }
    if (ev == static_cast<int>(kFlatScratchBaseSelectorFirst)) {
      return resolve_flat_scratch_base(wf); // SRC_FLAT_SCRATCH_BASE
    }
    wf.report_instruction_execution_error(InstructionExecutionError::InvalidInstructionEncoding);
    return 0u;
  }
  if (scalar_selector_is_null(wf.cu().arch(), static_cast<uint32_t>(ev))) {
    return 0u; // NULL
  }
  if (ev == m0_ev) {
    return wf.m0();
  }
  if (ev >= 128 && ev <= 192) {
    return static_cast<uint64_t>(ev - 128);
  }
  if (ev >= 193 && ev <= 208) {
    return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(-(ev - 192))));
  }
  if (ev == 240) {
    return 0x3FE0000000000000ULL; // 0.5
  }
  if (ev == 241) {
    return 0xBFE0000000000000ULL; // -0.5
  }
  if (ev == 242) {
    return 0x3FF0000000000000ULL; // 1.0
  }
  if (ev == 243) {
    return 0xBFF0000000000000ULL; // -1.0
  }
  if (ev == 244) {
    return 0x4000000000000000ULL; // 2.0
  }
  if (ev == 245) {
    return 0xC000000000000000ULL; // -2.0
  }
  if (ev == 246) {
    return 0x4010000000000000ULL; // 4.0
  }
  if (ev == 247) {
    return 0xC010000000000000ULL; // -4.0
  }
  if (ev == 248) {
    // LLVM defines the 64-bit inline value at this permanent revision:
    // https://github.com/llvm/llvm-project/blob/3bcd9a803184e2d3657b9d5cc2a1773e9ce0f116/llvm/lib/Target/AMDGPU/Disassembler/AMDGPUDisassembler.cpp#L1856-L1876
    return 0x3FC45F306DC9C882ULL; // 1/(2*pi)
  }
  if (ev == 235) {
    return wf.shared_aperture_base(); // SRC_SHARED_BASE
  }
  if (ev == 236) {
    return wf.shared_aperture_limit(); // SRC_SHARED_LIMIT
  }
  if (ev == 237) {
    return wf.private_aperture_base(); // SRC_PRIVATE_BASE
  }
  if (ev == 238) {
    return wf.private_aperture_limit(); // SRC_PRIVATE_LIMIT
  }
  if (ev == 239 || (ev >= 251 && ev <= 253)) {
    return resolve_src_scalar(wf, ev, m0_ev);
  }
  wf.report_instruction_execution_error(InstructionExecutionError::InvalidInstructionEncoding);
  return 0u;
}

inline void resolve_dst_write(Wavefront &wf, int ev, uint32_t val, int m0_ev) {
  if (wf.has_direct_sgprs(static_cast<uint32_t>(ev), 1)) {
    (void)RegisterAccess(wf).write_sgpr(wf.sgpr_alloc().base + static_cast<uint32_t>(ev), val);
    return;
  }
  observe_scalar_selector_alias(wf, ev, 1, true);
  if (arch_uses_legacy_flat_scratch_sgprs(wf.cu().arch()) &&
      ev == static_cast<int>(kFlatScratchSelectorFirst)) {
    uint64_t sb = wf.scratch_base();
    wf.set_scratch_base((sb & 0xFFFFFFFF00000000ULL) | val);
    return;
  }
  if (arch_uses_legacy_flat_scratch_sgprs(wf.cu().arch()) &&
      ev == static_cast<int>(kFlatScratchSelectorLast)) {
    uint64_t sb = wf.scratch_base();
    wf.set_scratch_base((sb & 0x00000000FFFFFFFFULL) | (static_cast<uint64_t>(val) << 32));
    return;
  }
  if (ev <= static_cast<int>(kScalarSgprSelectorLast)) {
    if (scalar_gpr_out_of_range(wf, ev, 1)) {
      return;
    }
    if (RegisterAccess(wf)
            .write_sgpr(wf.sgpr_alloc().base + static_cast<uint32_t>(ev), val)
            .failed()) {
      return;
    }
    return;
  }
  if (ev == static_cast<int>(kVccSelectorFirst)) {
    wf.set_vcc_raw((wf.vcc() & 0xFFFFFFFF00000000ULL) | val);
    return;
  }
  if (ev == static_cast<int>(kVccSelectorLast)) {
    wf.set_vcc_raw((wf.vcc() & 0x00000000FFFFFFFFULL) | (static_cast<uint64_t>(val) << 32));
    return;
  }
  if (ev >= static_cast<int>(kTtmpSelectorFirst) &&
      ev <= static_cast<int>(kTtmpSelectorLast)) { // see resolve_src_scalar()
    RegisterAccess(wf).write_ttmp(static_cast<uint32_t>(ev) - kTtmpSelectorFirst, val);
    return;
  }
  if (scalar_selector_is_null(wf.cu().arch(), static_cast<uint32_t>(ev))) {
    return; // NULL
  }
  if (ev == m0_ev) {
    wf.set_m0(val);
    return;
  }
  if (ev == static_cast<int>(kExecSelectorFirst)) {
    wf.write_exec_lo(val);
    return;
  }
  if (ev == static_cast<int>(kExecSelectorLast)) {
    wf.write_exec_hi(val);
    return;
  }
  wf.report_instruction_execution_error(InstructionExecutionError::InvalidInstructionEncoding);
}

inline void resolve_dst_write64(Wavefront &wf, int ev, uint64_t val) {
  if (wf.has_direct_sgprs(static_cast<uint32_t>(ev), 2)) {
    (void)RegisterAccess(wf).write_sgpr64(wf.sgpr_alloc().base + static_cast<uint32_t>(ev), val);
    return;
  }
  observe_scalar_selector_alias(wf, ev, 2, true);
  if (scalar_pair_crosses_register_region(wf, ev)) {
    wf.report_undefined_behavior("64-bit scalar destination crosses a register region");
    return;
  }
  if (arch_uses_legacy_flat_scratch_sgprs(wf.cu().arch()) &&
      ev == static_cast<int>(kFlatScratchSelectorFirst)) {
    wf.set_scratch_base(val);
    return;
  }
  if (ev <= static_cast<int>(kScalarSgprSelectorLast)) {
    if (scalar_gpr_out_of_range(wf, ev, 2)) {
      return;
    }
    if (RegisterAccess(wf)
            .write_sgpr64(wf.sgpr_alloc().base + static_cast<uint32_t>(ev), val)
            .failed()) {
      return;
    }
    return;
  }
  if (ev == static_cast<int>(kVccSelectorFirst)) {
    wf.set_vcc_raw(val);
    return;
  }
  if (ev >= static_cast<int>(kTtmpSelectorFirst) &&
      ev < static_cast<int>(kTtmpSelectorLast)) { // TTMP pair; see resolve_src_scalar()
    RegisterAccess(wf).write_ttmp64(static_cast<uint32_t>(ev) - kTtmpSelectorFirst, val);
    return;
  }
  if (scalar_selector_is_null(wf.cu().arch(), static_cast<uint32_t>(ev))) {
    return;
  }
  if (ev == static_cast<int>(kExecSelectorFirst)) {
    wf.write_exec(val);
    return;
  }
  wf.report_instruction_execution_error(InstructionExecutionError::InvalidInstructionEncoding);
}

} // namespace amdgpu
} // namespace rocjitsu

#endif // ROCJITSU_ISA_AMDGPU_SHARED_SCALAR_OPERAND_RESOLVE_H_
