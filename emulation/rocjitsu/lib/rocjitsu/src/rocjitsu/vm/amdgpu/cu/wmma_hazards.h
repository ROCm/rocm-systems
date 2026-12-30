// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file wmma_hazards.h
/// @brief Per-wave check of the instruction spacing required after gfx1250 WMMAs.

#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/wmma_hazard_policy.h"
#include "rocjitsu/isa/register_set.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace rocjitsu {
class Instruction;
namespace amdgpu {
class Wavefront;

/// @brief Checks issued instructions against the WMMA data-hazard table.
/// @details The hardware does not detect dependencies between a multi-cycle XDL
/// WMMA and later instructions of the same wave that co-execute with it. Each
/// XDL WMMA or SWMMAC opens a window measured in later VALU issues, including
/// V_NOPs and other WMMAs. A VALU that reads D, or writes D, A, B or the SWMMAC
/// index, inside that window is a hazard, as is a later XDL instruction that
/// reads D as its A, B or index. Register numbers are physical, after VGPR-MSB
/// and relative addressing. Functional execution still uses eager values, so a
/// reported hazard does not change the emulated result.
class WmmaHazardTracker {
public:
  /// The WMMA operand that the later instruction accessed.
  enum class Operand : uint8_t { D, A, B, Index };

  struct Hazard {
    uint64_t producer_pc;
    uint64_t consumer_pc;
    /// Physical VGPRs accessed by both instructions.
    RegisterRef reg;
    Operand producer_operand;
    /// The later instruction writes reg; otherwise it reads it.
    bool write;
    /// The later instruction is an XDL WMMA reading reg as A, B or index.
    bool matrix_consumer;
    /// VALU issues between the two instructions.
    uint8_t intervening;
    uint8_t required;
    std::string_view rule;
  };
  using Reporter = void (*)(void *, const Hazard &);

  bool empty() const { return live_ == 0; }
  void clear() { live_ = 0; }

  /// @brief Check one issued instruction against older WMMAs, then record it.
  /// @details Call once per issue, before execution changes the register state.
  void issue(const Instruction &inst, Wavefront &wf, void *context, Reporter report);

private:
  struct Span {
    uint16_t first = 0;
    uint16_t count = 0;
    bool overlaps(Span other) const {
      return count && other.count && first < other.first + other.count &&
             other.first < first + count;
    }
  };
  struct Producer {
    uint64_t pc = 0;
    std::array<Span, 4> operands{}; // Indexed by Operand.
    WmmaHazardRule rule{};
    uint8_t intervening = 0;
    bool reported = false;
  };
  // Each XDL issue fills one slot of every older window, and no window
  // exceeds nine slots, so at most nine producers can be live.
  static constexpr size_t kCapacity = 9;
  std::array<Producer, kCapacity> producers_{};
  uint8_t live_ = 0;
};

} // namespace amdgpu
} // namespace rocjitsu
