// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_VM_AMDGPU_WAIT_COUNTERS_H_
#define ROCJITSU_VM_AMDGPU_WAIT_COUNTERS_H_

#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace rocjitsu {
namespace amdgpu {

/// @brief Outstanding memory operation counters for a wavefront.
///
/// Unified counter set that covers all ISA families.  CDNA1-4 use only
/// vmcnt/lgkmcnt/expcnt.  RDNA1/2 add vscnt.  RDNA3/3.5/4 use the
/// fine-grained counters (loadcnt/storecnt/dscnt/kmcnt/expcnt) which
/// are stored in the same fields as aliases:
///   loadcnt → vmcnt, storecnt → vscnt, dscnt + kmcnt → lgkmcnt.
///
/// RDNA4 additionally exposes samplecnt for sampler instructions.
///
/// For RDNA3+, the split counters (dscnt, kmcnt) are tracked independently
/// but their sum is also reflected in lgkmcnt for backward compatibility
/// with the monolithic S_WAITCNT instruction that RDNA3/3.5 still support.
struct WaitCounters {
  // GFX9/10 counters (primary)
  uint8_t vmcnt = 0;   ///< VMEM load count (GFX9/10) / loadcnt alias (GFX11+).
  uint8_t lgkmcnt = 0; ///< LDS+GDS+K+M count (GFX9/10) / sum of dscnt+kmcnt (GFX11+).
  uint8_t expcnt = 0;  ///< Export count (all ISAs).
  uint8_t vscnt = 0;   ///< Vector store count (GFX10) / storecnt alias (GFX11+).

  // GFX11+ fine-grained counters
  uint8_t dscnt = 0;     ///< DS (LDS/GDS) count (GFX11+).
  uint8_t kmcnt = 0;     ///< Scalar/constant memory count (GFX11+).
  uint8_t tensorcnt = 0; ///< Tensor data mover count (GFX12.5).
  uint8_t asynccnt = 0;  ///< Async global/cluster LDS transfer count (GFX12.5).
  uint8_t samplecnt = 0; ///< Image sample/gather count (GFX12).

  uint8_t bvhcnt = 0; ///< Ray-intersection count (GFX12).

  /// @brief Check whether all counters are zero (no outstanding memory ops).
  bool empty() const {
    return vmcnt == 0 && lgkmcnt == 0 && expcnt == 0 && vscnt == 0 && dscnt == 0 && kmcnt == 0 &&
           tensorcnt == 0 && asynccnt == 0 && samplecnt == 0 && bvhcnt == 0;
  }

  /// Storage maxima covering every supported ISA. Architecture-specific
  /// VMCNT/LGKMCNT issue capacities live in generated IsaProperties.
  static constexpr uint8_t VMCNT_MAX = 63;
  static constexpr uint8_t LGKMCNT_MAX = 63;
  static constexpr uint8_t EXPCNT_MAX = 7;
  static constexpr uint8_t VSCNT_MAX = 63;
  static constexpr uint8_t DSCNT_MAX = 63;
  static constexpr uint8_t KMCNT_MAX = 31;
  static constexpr uint8_t TENSORCNT_MAX = 63;
  static constexpr uint8_t ASYNCCNT_MAX = 63;
  static constexpr uint8_t SAMPLECNT_MAX = 63;
  static constexpr uint8_t BVHCNT_MAX = 7;

  void increment(WaitCounterType type) {
    switch (type) {
    case WaitCounterType::VMCNT:
    case WaitCounterType::LOADCNT:
      vmcnt = std::min<uint8_t>(vmcnt + 1, VMCNT_MAX);
      break;
    case WaitCounterType::LGKMCNT:
      lgkmcnt = std::min<uint8_t>(lgkmcnt + 1, LGKMCNT_MAX);
      break;
    case WaitCounterType::EXPCNT:
      expcnt = std::min<uint8_t>(expcnt + 1, EXPCNT_MAX);
      break;
    case WaitCounterType::VSCNT:
    case WaitCounterType::STORECNT:
      vscnt = std::min<uint8_t>(vscnt + 1, VSCNT_MAX);
      break;
    case WaitCounterType::DSCNT:
      dscnt = std::min<uint8_t>(dscnt + 1, DSCNT_MAX);
      lgkmcnt = std::min<uint8_t>(lgkmcnt + 1, LGKMCNT_MAX);
      break;
    case WaitCounterType::KMCNT:
      kmcnt = std::min<uint8_t>(kmcnt + 1, KMCNT_MAX);
      lgkmcnt = std::min<uint8_t>(lgkmcnt + 1, LGKMCNT_MAX);
      break;
    case WaitCounterType::TENSORCNT:
      tensorcnt = std::min<uint8_t>(tensorcnt + 1, TENSORCNT_MAX);
      break;
    case WaitCounterType::ASYNCCNT:
      asynccnt = std::min<uint8_t>(asynccnt + 1, ASYNCCNT_MAX);
      break;
    case WaitCounterType::BVHCNT:
      bvhcnt = std::min<uint8_t>(bvhcnt + 1, BVHCNT_MAX);
      break;
    case WaitCounterType::SAMPLECNT:
      samplecnt = std::min<uint8_t>(samplecnt + 1, SAMPLECNT_MAX);
      break;
    }
  }

  void decrement(WaitCounterType type) {
    switch (type) {
    case WaitCounterType::VMCNT:
    case WaitCounterType::LOADCNT:
      assert(vmcnt > 0 && "VMCNT underflow");
      --vmcnt;
      break;
    case WaitCounterType::LGKMCNT:
      assert(lgkmcnt > 0 && "LGKMCNT underflow");
      --lgkmcnt;
      break;
    case WaitCounterType::EXPCNT:
      assert(expcnt > 0 && "EXPCNT underflow");
      --expcnt;
      break;
    case WaitCounterType::VSCNT:
    case WaitCounterType::STORECNT:
      assert(vscnt > 0 && "VSCNT underflow");
      --vscnt;
      break;
    case WaitCounterType::DSCNT:
      assert(dscnt > 0 && "DSCNT underflow");
      --dscnt;
      assert(lgkmcnt > 0 && "LGKMCNT underflow from DSCNT");
      --lgkmcnt;
      break;
    case WaitCounterType::KMCNT:
      assert(kmcnt > 0 && "KMCNT underflow");
      --kmcnt;
      assert(lgkmcnt > 0 && "LGKMCNT underflow from KMCNT");
      --lgkmcnt;
      break;
    case WaitCounterType::TENSORCNT:
      assert(tensorcnt > 0 && "TENSORCNT underflow");
      --tensorcnt;
      break;
    case WaitCounterType::ASYNCCNT:
      assert(asynccnt > 0 && "ASYNCCNT underflow");
      --asynccnt;
      break;
    case WaitCounterType::BVHCNT:
      assert(bvhcnt > 0 && "BVHCNT underflow");
      --bvhcnt;
      break;
    case WaitCounterType::SAMPLECNT:
      assert(samplecnt > 0 && "SAMPLECNT underflow");
      --samplecnt;
      break;
    }
  }
};

/// @brief The most wait-counter increments a wave records for one issued
/// instruction; see Wavefront::issue_charges().
/// @details Equal to MemoryPipeline::MAX_WAIT_COUNTER_TOKENS, which asserts it,
/// so the record holds everything one memory access charges.
inline constexpr size_t kMaxIssueCharges = 6;

/// @brief Target counter thresholds for s_waitcnt and split-wait instructions.
///
/// A wavefront stalls until all of its WaitCounters are at or below the
/// corresponding target value. Max values mean "don't wait on this counter".
struct WaitTarget {
  uint8_t vmcnt = WaitCounters::VMCNT_MAX;
  uint8_t lgkmcnt = WaitCounters::LGKMCNT_MAX;
  uint8_t expcnt = WaitCounters::EXPCNT_MAX;
  uint8_t vscnt = WaitCounters::VSCNT_MAX;
  uint8_t dscnt = WaitCounters::DSCNT_MAX;
  uint8_t kmcnt = WaitCounters::KMCNT_MAX;
  uint8_t tensorcnt = WaitCounters::TENSORCNT_MAX;
  uint8_t asynccnt = WaitCounters::ASYNCCNT_MAX;
  uint8_t samplecnt = WaitCounters::SAMPLECNT_MAX;
  uint8_t bvhcnt = WaitCounters::BVHCNT_MAX;

  /// Architectural limits installed by a GFX10 SOPK wait after reading SDST.
  [[nodiscard]] WaitFields gfx10_wait_fields() const {
    WaitFields fields{};
    if (vmcnt < WaitCounters::VMCNT_MAX) {
      fields[static_cast<size_t>(WaitCounterKind::Load)] = vmcnt;
    }
    if (vscnt < WaitCounters::VSCNT_MAX) {
      fields[static_cast<size_t>(WaitCounterKind::Store)] = vscnt;
    }
    if (lgkmcnt < WaitCounters::LGKMCNT_MAX) {
      fields[static_cast<size_t>(WaitCounterKind::Ds)] = lgkmcnt;
    }
    if (expcnt < WaitCounters::EXPCNT_MAX) {
      fields[static_cast<size_t>(WaitCounterKind::Exp)] = expcnt;
    }
    return fields;
  }

  /// @brief Check whether the given counters satisfy all thresholds.
  bool satisfied(const WaitCounters &c) const {
    return c.vmcnt <= vmcnt && c.lgkmcnt <= lgkmcnt && c.expcnt <= expcnt && c.vscnt <= vscnt &&
           c.dscnt <= dscnt && c.kmcnt <= kmcnt && c.tensorcnt <= tensorcnt &&
           c.asynccnt <= asynccnt && c.samplecnt <= samplecnt && c.bvhcnt <= bvhcnt;
  }
};

} // namespace amdgpu
} // namespace rocjitsu

#endif // ROCJITSU_VM_AMDGPU_WAIT_COUNTERS_H_
