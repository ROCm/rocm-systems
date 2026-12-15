// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Host dispatch for standalone operations and simulation configuration.
#pragma once

#include "rj_cpu/rj_cpu.h"

namespace rocjitsu {
// A name is a trusted override. Only automatic selection caches native detection.
uint64_t resolve_host_cpu_flags(const char *level = nullptr);
} // namespace rocjitsu
