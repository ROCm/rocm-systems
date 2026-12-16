// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/base/host_cpu.h"

namespace rocjitsu {
uint64_t resolve_host_cpu_flags(const char *level) {
  if (level) {
    return rj_internal_cpu_init_flags(level);
  }
  static const uint64_t native = rj_internal_cpu_init_flags(nullptr);
  return native;
}
} // namespace rocjitsu
