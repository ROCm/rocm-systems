// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Standalone CPU-feature diagnostic printing detected flags and their name.

#include "rj_cpu/rj_cpu.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

// Print detected CPU flags as hexadecimal and a readable CPU-level name.
int main(void) {
  const uint64_t flags = rj_internal_cpu_init_flags(nullptr);
  printf("0x%016" PRIx64 " (%s)\n", flags, rj_internal_cpu_name(flags));
  return 0;
}
