// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Explicit unrolling for the short array kernels; emits no symbols.
#pragma once
#define RJ_ARRAY_PRAGMA_IMPL(x) _Pragma(#x)
#if defined(__clang__)
#define RJ_ARRAY_UNROLL(count) RJ_ARRAY_PRAGMA_IMPL(unroll count)
#elif defined(__GNUC__)
#define RJ_ARRAY_UNROLL(count) RJ_ARRAY_PRAGMA_IMPL(GCC unroll count)
#else
#define RJ_ARRAY_UNROLL(count)
#endif
