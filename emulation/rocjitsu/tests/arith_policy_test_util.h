// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"

namespace rocjitsu::amdgpu {
// The hardware-capture cases use fallback for the ordinary bit-exact request and
// require the full encoding and status for the two stronger reference cases.
constexpr ArithmeticPolicy capture_test_policy(ArithmeticSemantics level) {
  return {.semantics = level, .strict = level >= ArithmeticSemantics::BitExactNan};
}
} // namespace rocjitsu::amdgpu
