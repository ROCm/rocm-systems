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

// All calls are reentrant: no allocation, synchronization, system calls, CPU
// detection, or FP-control changes. cpu_flags selects a host-supported RJ_CPU
// level (or lower); backends not compiled into this library fall back.

// Count consecutive words equal to values[0] + i * stride, stopping before wrap.
// count is nonnegative and stride is positive. Only natural alignment is required.
// Empty input returns zero and permits a null pointer. No padding is accessed.
int rj_array_strided_prefix_u64(uint64_t cpu_flags, const uint64_t *values, int count,
                                uint32_t stride);

// Copy count words, applying bit_mask to each source word. count is nonnegative;
// empty arrays may be null. Source and destination are identical or disjoint.
// Only natural alignment is required, and no padding is accessed.
void rj_array_copy_u32(uint64_t cpu_flags, uint32_t *destination, const uint32_t *source, int count,
                       uint32_t bit_mask);

// Merge (source[i] & bit_mask) into each selected destination[i], retaining its
// other bits. count is in [0, 64]; out-of-range mask bits are ignored.
// Unselected elements are not accessed. Selected writes follow ascending index
// order, including when source and destination overlap.
// Only natural alignment is required, without padding. Empty arrays may be null.
void rj_array_copy_masked_u32(uint64_t cpu_flags, uint32_t *destination, const uint32_t *source,
                              int count, uint64_t element_mask, uint32_t bit_mask);

#ifdef __cplusplus
}
#endif
#endif // RJ_ARRAY_H_
