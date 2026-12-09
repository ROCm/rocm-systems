// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>

namespace rocjitsu::amdgpu {

struct BarrierCounter {
  uint32_t member_count = 0;
  uint32_t signal_count = 0;
  uint64_t generation = 0;

  void initialize(uint32_t replacement) {
    replace_threshold(replacement);
    signal_count = 0;
    ++generation;
  }

  bool signal(uint32_t replacement) {
    replace_threshold(replacement);
    if (!member_count)
      return false;
    signal_count = std::min(signal_count + 1, 0x7fu);
    return true;
  }

  void leave() {
    if (member_count)
      --member_count;
  }

  bool reached_threshold() const { return signal_count >= member_count; }

private:
  void replace_threshold(uint32_t replacement) {
    if (replacement)
      member_count = replacement & 0x7fu;
  }
};

} // namespace rocjitsu::amdgpu
