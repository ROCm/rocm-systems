// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/validation.h"

namespace rocjitsu::arith {

// The surrounding CDNA adapter owns the profile's validation order and SDWA
// policy. Its inherited numeric callback retains the pre-RDNA-status contract.
template <auto Numeric>
constexpr auto cdna_numeric_sfu =
    [](uint64_t flags, auto mask, uint64_t mode, auto d, auto a, uint32_t *) {
      if (int error =
              rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN)) {
        return error;
      }
      return Numeric(flags, mask, mode, d, a, nullptr);
    };

} // namespace rocjitsu::arith
