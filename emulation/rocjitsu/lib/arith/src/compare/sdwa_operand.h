// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <stdint.h>

namespace rocjitsu::arith {

inline uint32_t compare_sdwa_word(uint32_t src, unsigned sel, bool sign_extend) {
  if (sel == 6) {
    return src;
  }
  const unsigned width = sel < 4 ? 8 : 16;
  const unsigned shift = sel < 4 ? sel * 8 : (sel - 4) * 16;
  uint32_t value = (src >> shift) & ((1u << width) - 1);
  if (sign_extend) {
    const uint32_t sign = 1u << (width - 1);
    value = (value ^ sign) - sign;
  }
  return value;
}

} // namespace rocjitsu::arith
