// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Runtime-dispatched operations on caller-owned arrays; no vector types cross this API.
#ifndef RJ_ARRAY_H_
#define RJ_ARRAY_H_

#include "rj_cpu/rj_cpu.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Count consecutive words equal to values[0] + i * stride, stopping before wrap.
// count is nonnegative and stride is positive. Only natural alignment is required.
// Empty input returns zero and permits a null pointer. No padding is accessed.
int rj_array_strided_prefix_u64(uint64_t cpu_flags, const uint64_t *values, int count,
                                uint32_t stride);

#ifdef __cplusplus
}
#endif
#endif // RJ_ARRAY_H_
