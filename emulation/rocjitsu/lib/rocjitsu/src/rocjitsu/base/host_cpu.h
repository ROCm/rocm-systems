// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Module-local host capabilities for non-arithmetic algorithms; no queries on hot calls.
#pragma once
#include "rj_cpu/rj_cpu.h"
#include "util/simd_control.h"

namespace rocjitsu {
// Zero-initialization provides the safe baseline if used before dynamic initialization.
extern const uint64_t host_cpu_capabilities;

// Apply the existing per-module scalar override without a local-static guard.
inline uint64_t host_cpu_flags() {
  return util::force_scalar() ? RJ_CPU_BASELINE : host_cpu_capabilities;
}
} // namespace rocjitsu
