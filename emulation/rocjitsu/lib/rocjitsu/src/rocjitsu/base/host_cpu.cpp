// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Detect once at module initialization; arithmetic retains its constructor-safe cache.
#include "rocjitsu/base/host_cpu.h"

namespace rocjitsu {
const uint64_t host_cpu_capabilities = rj_cpu_init_flags();
} // namespace rocjitsu
