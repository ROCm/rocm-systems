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
}
