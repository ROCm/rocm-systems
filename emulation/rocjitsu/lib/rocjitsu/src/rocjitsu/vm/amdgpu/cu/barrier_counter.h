// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>

namespace rocjitsu::amdgpu {

/// @brief The signal counter of one workgroup or named barrier.
/// @details A round completes when the signals counted reach the member count.
/// The compute unit executes barrier instructions through these transitions, and
/// the named-barrier analysis replays them to consider other wave schedules.
class BarrierCounter {
public:
  BarrierCounter() = default;
  BarrierCounter(uint32_t member_count, uint32_t signal_count)
      : member_count_(member_count), signal_count_(signal_count) {}

  uint32_t member_count() const { return member_count_; }
  uint32_t signal_count() const { return signal_count_; }
  /// The current round. Advances when a round completes and on
  /// S_BARRIER_INIT, which discards the signals counted so far.
  uint64_t generation() const { return generation_; }

  /// S_BARRIER_INIT: apply a nonzero @p replacement member count, discard the
  /// counted signals and start a new round.
  void initialize(uint32_t replacement) {
    replace_member_count(replacement);
    signal_count_ = 0;
    ++generation_;
  }

  /// S_BARRIER_SIGNAL: apply a nonzero @p replacement member count, then count
  /// the signal. Returns false without counting when the barrier has no members.
  bool signal(uint32_t replacement) {
    replace_member_count(replacement);
    if (member_count_ == 0) {
      return false;
    }
    signal_count_ = std::min(signal_count_ + 1, kCountMask);
    return true;
  }

  /// S_BARRIER_LEAVE or the end of a member wave: remove one member, if any.
  void leave() {
    if (member_count_ != 0) {
      --member_count_;
    }
  }

  /// Whether the counted signals complete the round.
  bool reached_threshold() const { return signal_count_ >= member_count_; }

  /// Complete the round: discard its signals and return its generation.
  uint64_t complete_round() {
    signal_count_ = 0;
    return generation_++;
  }

private:
  /// Member and signal counts are seven-bit fields (CDNA5 ISA 15.3, S_GET_BARRIER_STATE).
  static constexpr uint32_t kCountMask = 0x7fu;

  void replace_member_count(uint32_t replacement) {
    if (replacement != 0) {
      member_count_ = replacement & kCountMask;
    }
  }

  uint32_t member_count_ = 0;
  uint32_t signal_count_ = 0;
  uint64_t generation_ = 0;
};

} // namespace rocjitsu::amdgpu
