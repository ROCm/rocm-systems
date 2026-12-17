// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Standalone C/C++ compilation of the public umbrella header.

// Deliberately test that the umbrella exposes both public components.
#include "@rj_arith_source_dir@/include/rj_arith/rj_arith.h"

// Repeated inclusion must be harmless.
#include "@rj_arith_source_dir@/include/rj_arith/rj_arith.h"

#include <stddef.h>
#include <stdint.h>

// Provide a complete translation unit for standalone header compilation.
int main(void) {
  uint32_t words[32] = {0};
  return rj_internal_arith_v_fma_f32_w32(rj_internal_cpu_init_flags(nullptr), 1, 0, words, words,
                                         words, words, NULL) != RJ_INTERNAL_ARITH_SUCCESS;
}
