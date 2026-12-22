// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/generated/shared/operations.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace rocjitsu::plugins::race_detector {

/// One dynamic occurrence. Repeated executions of a PC have different steps.
struct NamedBarrierAction {
  amdgpu::Operation op;
  int id;
  unsigned count;
  unsigned step;
};

/// Replay the synchronization of one workgroup after seeing all its barrier paths.
/// The live detector keeps its usual clocks for fallback. Until a full workgroup
/// wait, even a peer access ordered by a named round can still be a candidate.
class NamedBarrierReplay {
public:
  static constexpr unsigned kMaxWaves = 16;
  static constexpr size_t kMaxActions = 1024;
  static constexpr size_t kMaxCandidates = 256;
  static constexpr size_t kMaxCompletions = 4096;
  using Clock = std::array<uint32_t, kMaxWaves>;

  explicit NamedBarrierReplay(unsigned waves);

  /// Record a resolved barrier operand. Supply the owner's epoch at SIGNAL and LEAVE.
  /// A WAIT is recorded when it passes, even if it blocked earlier. A false return
  /// asks the caller to finish with the observed ordering.
  bool record(unsigned wave, amdgpu::Operation op, int id, unsigned count = 0, uint32_t epoch = 0);
  bool completedAccess() { return ++completions_ <= kMaxCompletions; }

  /// Everything released to a full workgroup wait is ordered in both analyses.
  void workgroupWait(unsigned wave, std::span<const uint32_t> clock);
  uint32_t acquired(unsigned wave, unsigned owner) const { return floor_[wave][owner]; }
  uint32_t covered(unsigned owner) const;

  /// Reports with the same PCs and ordering test share one diagnostic across lanes.
  struct Conflict {
    uint64_t pc;
    uint64_t previous;
    unsigned wave;
    unsigned owner;
    uint32_t epoch;
    bool observedOrdered;
    bool operator==(const Conflict &) const = default;
  };

  /// A report can outlive the wave and its events. Build its delivery callback
  /// while both instructions and the trace are available.
  bool seen(const Conflict &conflict) const;
  bool defer(const Conflict &conflict, std::function<void()> report);
  void finish(bool complete);

private:
  struct Candidate {
    Conflict conflict;
    unsigned wait;
    std::function<void()> report;
  };
  using Path = std::vector<NamedBarrierAction>;

  /// Chronological index zero means no named wait since the last rendezvous.
  /// At a release we save the wave's epoch. At a wait we first compute the last
  /// required release index per owner, then replace these indices by epochs.
  struct Step {
    unsigned wave;
    uint32_t epoch;
    Clock clock{};
  };
  bool replay();

  std::vector<Path> paths_;
  std::vector<Clock> floor_;
  std::vector<Step> steps_;
  std::array<unsigned, kMaxWaves> latestWait_{};
  std::vector<Candidate> candidates_;
  size_t actions_ = 0;
  size_t completions_ = 0;
};

} // namespace rocjitsu::plugins::race_detector
