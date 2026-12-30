// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file expert_wait_hazards.h
/// @brief Per-wave check of VA_VDST dependencies in gfx1250 expert scheduling mode 2.

#pragma once

#include "rocjitsu/isa/register_set.h"

#include <array>
#include <cstdint>
#include <deque>

namespace rocjitsu {
class Instruction;
namespace amdgpu {
class Wavefront;

/// @brief Checks memory instructions against VALUs whose VA_VDST position may be outstanding.
/// @details With WAVE_SCHED_MODE.DEP_MODE = 2 the hardware no longer delays a vector memory
/// instruction that reads a VGPR an older VALU writes, or that writes a VGPR an older VALU
/// reads or writes. The program must wait with `s_wait_alu depctr_va_vdst(N)`. VALUs complete
/// in order within their pipe (core, transcendental, double precision, XDL), and an XDL
/// writing at least eight VGPRs completes after every older VALU. A wait for N therefore
/// proves a VALU complete when at least N younger positions must complete after it. VALU to
/// VALU dependencies stay interlocked and are not checked. A VALU skipped for an empty EXEC
/// mask takes no position.
class ExpertWaitTracker {
public:
  enum class Access : uint8_t { Raw, Waw, War };

  struct Hazard {
    uint64_t producer_pc;
    uint64_t consumer_pc;
    /// Physical VGPRs accessed by both instructions.
    RegisterRef reg;
    Access access;
    /// VA_VDST positions issued after the VALU.
    uint32_t issued;
    /// Positions issued after the VALU that must complete after it.
    uint32_t ordered;
    /// The largest `depctr_va_vdst` threshold that proves the VALU complete.
    uint32_t required;
  };
  using Reporter = void (*)(void *, const Hazard &);

  bool empty() const;
  void clear();

  /// @brief Check one issued instruction against outstanding VALUs, then record it.
  /// @details Call once per issue, before execution changes the register state.
  void issue(const Instruction &inst, Wavefront &wf, void *context, Reporter report);

private:
  enum Pipe : uint8_t { Core, Trans, DoublePrecision, Matrix, kPipes };
  struct Span {
    uint16_t first = 0;
    uint16_t count = 0;
    bool overlaps(Span other) const {
      return count && other.count && first < other.first + other.count &&
             other.first < first + count;
    }
  };
  struct Ticket {
    uint64_t pc = 0;
    // Counters just after this VALU's positions.
    uint64_t pipe_position = 0;
    uint64_t ordered_position = 0;
    uint64_t total_position = 0;
    std::array<Span, 2> writes{};
    std::array<Span, 8> reads{};
    bool reported = false;
  };
  // Positions after `ticket` that must complete after it.
  uint64_t ordered_after(const Ticket &ticket, Pipe pipe) const;
  void wait(uint32_t threshold);

  // Older VALUs beyond this many positions of their own pipe are forgotten
  // without proof, so a dependency that distant is not reported.
  static constexpr size_t kHorizon = 64;
  std::array<std::deque<Ticket>, kPipes> pending_;
  std::array<uint64_t, kPipes> issued_{};
  uint64_t ordered_issued_ = 0;
  uint64_t total_issued_ = 0;
};

} // namespace amdgpu
} // namespace rocjitsu
