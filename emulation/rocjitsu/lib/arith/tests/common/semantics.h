// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rj_arith/detail/rj_arith_common.h"

#include <stdint.h>
#include <vector>

namespace rocjitsu::arith::test {
inline constexpr uint64_t kStrictNan =
    RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN | RJ_INTERNAL_ARITH_STRICT;
inline constexpr uint64_t kStrictFpStatus =
    RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN_FP_STATUS | RJ_INTERNAL_ARITH_STRICT;

inline std::vector<uint64_t> semantics_modes() {
  return {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT, kStrictNan,
          kStrictFpStatus};
}

// Callers of this helper compare complete numerical result encodings.
inline std::vector<uint64_t> hardware_semantics() { return {kStrictNan}; }
} // namespace rocjitsu::arith::test
