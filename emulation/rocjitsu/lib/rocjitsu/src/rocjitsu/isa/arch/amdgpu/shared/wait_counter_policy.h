// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter.h"
#include "rocjitsu/isa/isa_family.h"
#include "util/result.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>

namespace rocjitsu {
class Instruction;
class Operand;
} // namespace rocjitsu

namespace rocjitsu::amdgpu {

/// GFX11 and GFX12 exports retire in independent target streams.
[[nodiscard]] constexpr bool has_typed_export_waits(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
         arch == rocjitsu::IsaFamily::Rdna4;
}

/// @brief Architectural wait-counter domains.
///
/// @details GFX12 targets use the split counter names directly. Legacy gfx9
/// style targets reuse Load for vmcnt, Ds for lgkmcnt, and Exp for expcnt.
enum class WaitCounterKind : uint8_t {
  Load = 0,
  Store,
  Ds,
  Km,
  Sample,
  Bvh,
  Exp,
  X,
  Async,
  Tensor,
  VmVsrc,
  VaVdst,
  Depctr,
  Count,
};

[[nodiscard]] std::string_view wait_counter_name(WaitCounterKind counter);

inline constexpr size_t kWaitCounterCount = static_cast<size_t>(WaitCounterKind::Count);
using WaitFields = std::array<std::optional<uint32_t>, kWaitCounterCount>;

enum class WaitcntModel { LegacyNoVscnt, LegacyVscnt, SplitGfx12 };

// Reject unsupported architectures before selecting any target policies.
[[nodiscard]] inline util::FailureOr<WaitcntModel> waitcnt_model(rocjitsu::IsaFamily arch) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
  case rocjitsu::IsaFamily::Cdna2:
  case rocjitsu::IsaFamily::Cdna3:
  case rocjitsu::IsaFamily::Cdna4:
    return WaitcntModel::LegacyNoVscnt;
  case rocjitsu::IsaFamily::Rdna1:
  case rocjitsu::IsaFamily::Rdna2:
  case rocjitsu::IsaFamily::Rdna3:
  case rocjitsu::IsaFamily::Rdna3_5:
    return WaitcntModel::LegacyVscnt;
  case rocjitsu::IsaFamily::Rdna4:
  case rocjitsu::IsaFamily::Cdna5:
    return WaitcntModel::SplitGfx12;
  default:
    return util::Result::failure();
  }
}

[[nodiscard]] constexpr bool uses_legacy_waitcnt(WaitcntModel model) {
  return model != WaitcntModel::SplitGfx12;
}

/// @brief Name of `counter` as written in `model`'s wait instructions.
/// @details GFX9-GFX11 models name the Load, Store and Ds domains vmcnt, vscnt
/// and lgkmcnt.
[[nodiscard]] std::string_view wait_counter_name(WaitCounterKind counter, WaitcntModel model);

[[nodiscard]] constexpr bool has_legacy_vscnt(WaitcntModel model) {
  return model == WaitcntModel::LegacyVscnt;
}

[[nodiscard]] inline bool supports_expert_scheduling(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
}

// RDNA3 ISA section 5.6, Data Dependency Resolution: VMcnt decrements in issue
// order even when the VGPR writes return out of order. GFX10 uses the same
// counter model. LLVM SIInsertWaitcnts also merges the read event kinds here.
[[nodiscard]] constexpr bool has_ordered_vmem_reads(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2 ||
         arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5;
}

enum class VmemWriteback : uint8_t { Ordinary, Sample, Bvh, GenericFlat, PointSample };

[[nodiscard]] constexpr bool ordered_vmem_writebacks(VmemWriteback first, VmemWriteback second) {
  return first == second && first != VmemWriteback::PointSample;
}

[[nodiscard]] constexpr VmemWriteback vmem_read_type(rocjitsu::IsaFamily arch,
                                                     std::string_view mnemonic) {
  // On gfx1150 these opcodes can use either the sampler or the ordinary VMEM
  // writeback path. LLVM's PointSampleAccel rule requires a wait even for a
  // second eligible sample because the two requests can use different paths.
  if (arch == rocjitsu::IsaFamily::Rdna3_5 &&
      (mnemonic == "image_sample" || mnemonic == "image_sample_l" ||
       mnemonic == "image_sample_lz")) {
    return VmemWriteback::PointSample;
  }
  if (mnemonic == "image_msaa_load" || mnemonic == "image_get_lod" ||
      mnemonic.starts_with("image_sample") || mnemonic.starts_with("image_gather")) {
    return VmemWriteback::Sample;
  }
  if (mnemonic.starts_with("image_bvh")) {
    return VmemWriteback::Bvh;
  }
  return VmemWriteback::Ordinary;
}

// VMEM loads of the same type write their VGPR results in issue order. CDNA1-4
// section 4.4. RDNA1/2 section 4.4 and RDNA3/3.5 section 5.6 say VGPR data can
// be written out of order, but we follow LLVM's vmem-write-vgpr-in-order
// feature, which covers GFX9-GFX11.
[[nodiscard]] inline bool has_ordered_vmem_writeback(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2 ||
         arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4 ||
         arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2 ||
         arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5;
}

// GFX10 ISA section 4.4 orders VGPR returns within GDS, separately from LDS.
// EXPCNT tracks outgoing data and has no bearing on that writeback order.
[[nodiscard]] constexpr bool has_ordered_gds_writeback(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2;
}

// GFX10 GDS keeps EXEC and its outgoing VGPR sources live until EXPCNT retires.
[[nodiscard]] constexpr bool checks_gds_source_lifetime(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2;
}

// FLAT's LDS route stays in order with indexed LDS: RDNA3/3.5 FLAT ordering
// and RDNA4/CDNA5 sections 5.7.1.3-4. The independently completing VMEM route
// can still race LDS writes to the same VGPR, so this applies only to LDS lanes.
// CDNA5 10.1.1 also warns about unordered VGPR writes despite ordered counters;
// interpret it in that mixed-route context, preserving the explicit within-LDS
// guarantee in 5.7.1.3-4. No hardware divergence within the LDS route is known.
[[nodiscard]] inline bool has_ordered_flat_lds_writeback(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
         arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
}

// RDNA3/3.5 parameter-load hazard rules and RDNA4's EXPcnt table track these
// loads through VGPR delivery, in order within their class but not with exports.
// CDNA5 has neither LDS-direct/parameter instructions nor their EXPcnt class.
[[nodiscard]] inline bool has_ordered_lds_direct_writeback(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
         arch == rocjitsu::IsaFamily::Rdna4;
}

[[nodiscard]] constexpr WaitCounterKind smem_wait_counter(WaitcntModel model) {
  return uses_legacy_waitcnt(model) ? WaitCounterKind::Ds : WaitCounterKind::Km;
}

[[nodiscard]] constexpr WaitCounterKind vmem_store_wait_counter(WaitcntModel model) {
  return model == WaitcntModel::LegacyNoVscnt ? WaitCounterKind::Load : WaitCounterKind::Store;
}

[[nodiscard]] inline WaitCounterKind image_sample_wait_counter(WaitcntModel model) {
  return uses_legacy_waitcnt(model) ? WaitCounterKind::Load : WaitCounterKind::Sample;
}

[[nodiscard]] inline WaitCounterKind image_bvh_wait_counter(WaitcntModel model) {
  return uses_legacy_waitcnt(model) ? WaitCounterKind::Load : WaitCounterKind::Bvh;
}

struct LegacyWaitcnt {
  uint32_t vmcnt = 0;
  uint32_t expcnt = 0;
  uint32_t lgkmcnt = 0;
};

[[nodiscard]] inline LegacyWaitcnt decode_gfx9_waitcnt(uint32_t value) {
  return {
      (value & 0xFu) | (((value >> 14u) & 0x3u) << 4u),
      (value >> 4u) & 0x7u,
      (value >> 8u) & 0xFu,
  };
}

[[nodiscard]] inline LegacyWaitcnt decode_gfx11_waitcnt(uint32_t value) {
  return {
      (value >> 10u) & 0x3Fu,
      value & 0x7u,
      (value >> 4u) & 0x3Fu,
  };
}

[[nodiscard]] inline LegacyWaitcnt decode_legacy_waitcnt(uint32_t value, rocjitsu::IsaFamily arch) {
  if (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) {
    return decode_gfx11_waitcnt(value);
  }
  LegacyWaitcnt fields = decode_gfx9_waitcnt(value);
  // GFX10 retains the GFX9 positions but widens LGKM to six bits.
  if (arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2) {
    fields.lgkmcnt = (value >> 8u) & 0x3fu;
  }
  return fields;
}

/// Map a runtime memory-pipeline counter to its architectural diagnostic domain.
/// Requires a runtime tag supported by the model:
/// - LegacyNoVscnt: VMCNT, LGKMCNT, EXPCNT.
/// - LegacyVscnt: those tags plus VSCNT and the GFX11 internal LOADCNT,
///   STORECNT, DSCNT, KMCNT subsets.
/// - SplitGfx12: LOADCNT, STORECNT, DSCNT, KMCNT, EXPCNT, SAMPLECNT, BVHCNT, and CDNA5's
///   ASYNCCNT/TENSORCNT. Aggregate VMCNT/VSCNT/LGKMCNT tags are not supported.
/// Mapping a supported tag back with memory_wait_counter_type produces a wait
/// that covers the original event, including subsets of aggregate counters.
[[nodiscard]] constexpr WaitCounterKind canonical_wait_counter(WaitCounterType counter,
                                                               WaitcntModel model) {
  switch (counter) {
  case WaitCounterType::VMCNT:
  case WaitCounterType::LOADCNT:
    return WaitCounterKind::Load;
  case WaitCounterType::VSCNT:
  case WaitCounterType::STORECNT:
    return vmem_store_wait_counter(model);
  case WaitCounterType::LGKMCNT:
  case WaitCounterType::DSCNT:
    return WaitCounterKind::Ds;
  case WaitCounterType::KMCNT:
    return smem_wait_counter(model);
  case WaitCounterType::EXPCNT:
    return WaitCounterKind::Exp;
  case WaitCounterType::BVHCNT:
    return WaitCounterKind::Bvh;
  case WaitCounterType::SAMPLECNT:
    return WaitCounterKind::Sample;
  case WaitCounterType::ASYNCCNT:
    return WaitCounterKind::Async;
  case WaitCounterType::TENSORCNT:
    return WaitCounterKind::Tensor;
  }
  return WaitCounterKind::Count;
}

/// Returns nullopt for domains without a corresponding memory-pipeline counter.
/// Callers must leave unrelated counters unchanged for those domains. Sample
/// has a separate GFX12 counter; Bvh must not alias ordinary LOADCNT events.
[[nodiscard]] constexpr std::optional<WaitCounterType>
memory_wait_counter_type(WaitCounterKind counter, WaitcntModel model) {
  switch (counter) {
  case WaitCounterKind::Load:
    return model == WaitcntModel::SplitGfx12 ? WaitCounterType::LOADCNT : WaitCounterType::VMCNT;
  case WaitCounterKind::Store:
    if (model == WaitcntModel::LegacyNoVscnt) {
      return std::nullopt;
    }
    return model == WaitcntModel::SplitGfx12 ? WaitCounterType::STORECNT : WaitCounterType::VSCNT;
  case WaitCounterKind::Ds:
    return model == WaitcntModel::SplitGfx12 ? WaitCounterType::DSCNT : WaitCounterType::LGKMCNT;
  case WaitCounterKind::Km:
    if (model == WaitcntModel::SplitGfx12) {
      return WaitCounterType::KMCNT;
    }
    return std::nullopt;
  case WaitCounterKind::Exp:
    return WaitCounterType::EXPCNT;
  case WaitCounterKind::Async:
    if (model == WaitcntModel::SplitGfx12) {
      return WaitCounterType::ASYNCCNT;
    }
    return std::nullopt;
  case WaitCounterKind::Bvh:
    if (model == WaitcntModel::SplitGfx12) {
      return WaitCounterType::BVHCNT;
    }
    return std::nullopt;
  case WaitCounterKind::Sample:
    if (model == WaitcntModel::SplitGfx12) {
      return WaitCounterType::SAMPLECNT;
    }
    return std::nullopt;
  case WaitCounterKind::Tensor:
    if (model == WaitcntModel::SplitGfx12) {
      return WaitCounterType::TENSORCNT;
    }
    return std::nullopt;
  default:
    return std::nullopt;
  }
}

/// Architectural wait encodings and counter limits.
struct WaitCounterPolicy {
  /// Full issue and counter drain, including RDNA4's compatibility S_WAITCNT.
  [[nodiscard]] static bool waits_for_idle(const Instruction &inst, rocjitsu::IsaFamily arch);

  [[nodiscard]] static size_t counter_index(WaitCounterKind counter);

  [[nodiscard]] static util::FailureOr<uint32_t> maximum_dependency_wait(rocjitsu::IsaFamily arch,
                                                                         WaitCounterKind counter);
  [[nodiscard]] static constexpr uint32_t maximum_dependency_wait(WaitcntModel model,
                                                                  WaitCounterKind counter) {
    // LLVM caps a dependency score at the largest non-sentinel wait value.
    // The all-ones encoding means "no wait", so the largest useful value is
    // one less than the hardware counter mask.
    switch (counter) {
    case WaitCounterKind::Load:
    case WaitCounterKind::Store:
      return 62;
    case WaitCounterKind::Ds:
      return model == WaitcntModel::LegacyNoVscnt ? 14 : 62;
    case WaitCounterKind::Km:
      return 30;
    case WaitCounterKind::Sample:
      return 62;
    case WaitCounterKind::Bvh:
    case WaitCounterKind::Exp:
    case WaitCounterKind::VmVsrc:
      return 6;
    case WaitCounterKind::X:
    case WaitCounterKind::Async:
    case WaitCounterKind::Tensor:
      return 62;
    case WaitCounterKind::VaVdst:
      return 14;
    case WaitCounterKind::Depctr:
    case WaitCounterKind::Count:
      return std::numeric_limits<uint32_t>::max();
    }
    return std::numeric_limits<uint32_t>::max();
  }

  [[nodiscard]] static util::FailureOr<std::optional<uint32_t>>
  counter_no_wait_value(rocjitsu::IsaFamily arch, WaitCounterKind counter);

  // Absent fields leave their counters unchanged. An engaged result with no
  // active fields can mean a no-wait sentinel or an unresolved GFX10 SOPK
  // scalar operand. Runtime checking supplies the executed limit.
  [[nodiscard]] static util::FailureOr<std::optional<WaitFields>>
  explicit_wait_fields(const Instruction &inst, rocjitsu::IsaFamily arch);
  [[nodiscard]] static util::FailureOr<std::optional<WaitFields>>
  executed_wait_fields(const Instruction &inst, rocjitsu::IsaFamily arch,
                       const WaitFields &executed_limits);
  [[nodiscard]] static bool is_gfx10_sopk_wait(const Instruction &inst, rocjitsu::IsaFamily arch);
  // Static analysis may supply reaching SGPR values for a guaranteed limit.
  [[nodiscard]] static util::FailureOr<std::optional<WaitFields>>
  explicit_wait_fields(const Instruction &inst, rocjitsu::IsaFamily arch,
                       std::span<const uint32_t> relative_scalar_values);
  /// GFX10 SOPK waits compare against (SGPR + SIMM16) modulo the counter width.
  /// The null selector contributes zero and needs no register lookup.
  [[nodiscard]] static const Operand *relative_wait_operand(const Instruction &inst,
                                                            rocjitsu::IsaFamily arch);

  [[nodiscard]] static uint32_t depctr_field(uint32_t value, uint32_t shift, uint32_t width);
};

} // namespace rocjitsu::amdgpu
