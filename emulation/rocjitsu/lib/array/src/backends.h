// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Private pointer-only backend ABI. Each callable carries its compilation tier.
#pragma once
#include <stdint.h>

extern "C" {
// The dispatcher passes a nonempty prefix whose expected addresses cannot wrap.
int rj_array_stride_baseline(const uint64_t *values, int count, uint32_t stride);
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
int rj_array_stride_x86_64_v3(const uint64_t *values, int count, uint32_t stride);
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
int rj_array_stride_x86_64_v4(const uint64_t *values, int count, uint32_t stride);
#endif
void rj_array_copy_u32_baseline(uint32_t *, const uint32_t *, int, uint32_t);
void rj_array_copy_masked_u32_baseline(uint32_t *, const uint32_t *, int, uint64_t, uint32_t);
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
void rj_array_copy_u32_x86_64_v3(uint32_t *, const uint32_t *, int, uint32_t);
void rj_array_copy_masked_u32_x86_64_v3(uint32_t *, const uint32_t *, int, uint64_t, uint32_t);
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
void rj_array_copy_u32_x86_64_v4(uint32_t *, const uint32_t *, int, uint32_t);
void rj_array_copy_masked_u32_x86_64_v4(uint32_t *, const uint32_t *, int, uint64_t, uint32_t);
#endif
}
