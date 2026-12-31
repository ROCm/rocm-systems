// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rj_arith/detail/rj_arith_common.h"

#include <stdint.h>
#include <vector>

namespace rocjitsu::arith::test {
inline std::vector<uint64_t> semantics_modes() {
  return {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS};
}

// Loose and mode 1 may take approximate shortcuts.
inline std::vector<uint64_t> hardware_semantics() {
  return {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT};
}
} // namespace rocjitsu::arith::test
