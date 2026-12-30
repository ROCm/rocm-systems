// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file expert_wait_hazards.h
/// @brief Per-wave check of VA_VDST and VM_VSRC dependencies in gfx1250 expert scheduling
/// mode 2.

#pragma once

#include "rocjitsu/isa/register_set.h"

#include <array>
#include <cstdint>
#include <deque>
#include <optional>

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
///
/// The VM_VSRC interlock is off too: a VALU or memory instruction can overwrite a VGPR
/// before an older memory instruction has read it. LDS instructions and other vector
/// memory instructions form separate in-order groups, and FLAT belongs to both.
/// `s_wait_alu depctr_vm_vsrc(N)` proves an instruction's sources read when at least N
/// younger instructions of its group have issued. Completion, proven by a wait on every
/// counter the instruction occupies, also proves them read. A memory instruction of the
/// same group needs the wait too: nothing documents that its write follows the older
/// read, and LLVM and StinkyTofu both wait for VM_VSRC before any VGPR overwrite.
class ExpertWaitTracker {
public:
  enum class Access : uint8_t { Raw, Waw, War };
  /// The counter that resolves the dependency.
  enum class Counter : uint8_t { VaVdst, VmVsrc };

  struct Hazard {
    uint64_t producer_pc;
    uint64_t consumer_pc;
    /// Physical VGPRs accessed by both instructions.
    RegisterRef reg;
    Access access;
    Counter counter;
    /// For VA_VDST, the producer is a VALU and the consumer a memory instruction. For
    /// VM_VSRC, the producer is a memory instruction and the consumer may be either.
    bool valu_consumer;
    /// Positions of the counter issued after the producer.
    uint32_t issued;
    /// Positions issued after the producer that must retire after it.
    uint32_t ordered;
    /// The largest wait threshold that proves the producer done.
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
  enum Group : uint8_t { Lds, Vmem, kGroups };
  // Completion counters that can prove a memory instruction's sources read.
  enum Completion : uint8_t { Ds, Load, Store, kCompletions };
  struct SourceTicket {
    uint64_t pc = 0;
    // Group counters just after this instruction, or zero outside the group.
    std::array<uint64_t, kGroups> group_position{};
    // Completion counters just after this instruction, or zero if it takes none.
    std::array<uint64_t, kCompletions> completion_position{};
    std::array<bool, kCompletions> completed{};
    std::array<Span, 8> reads{};
    bool reported = false;
  };
  // Positions after `ticket` that must complete after it.
  uint64_t ordered_after(const Ticket &ticket, Pipe pipe) const;
  // Younger instructions of a group that reads in order with `source`, excluding a memory
  // writer of `writer_group` that has already taken its positions.
  uint64_t sources_read_after(const SourceTicket &source,
                              std::optional<Group> writer_group = std::nullopt) const;
  void wait(uint32_t threshold);
  void wait_sources(const std::array<std::optional<uint32_t>, kCompletions> &completion,
                    std::optional<uint32_t> vm_vsrc);
  // Report an overwrite of a source that a pending memory instruction may still read.
  void check_sources(Span written, std::optional<Group> writer_group, uint64_t pc, void *context,
                     Reporter report);

  // Older VALUs beyond this many positions of their own pipe are forgotten
  // without proof, so a dependency that distant is not reported.
  static constexpr size_t kHorizon = 64;
  std::array<std::deque<Ticket>, kPipes> pending_;
  std::array<uint64_t, kPipes> issued_{};
  uint64_t ordered_issued_ = 0;
  uint64_t total_issued_ = 0;
  // Likewise, at most this many memory instructions with unread sources are kept.
  std::deque<SourceTicket> sources_;
  std::array<uint64_t, kGroups> group_issued_{};
  std::array<uint64_t, kCompletions> completion_issued_{};
  uint32_t max_vm_vsrc_wait_ = 0;
};

} // namespace amdgpu
} // namespace rocjitsu
