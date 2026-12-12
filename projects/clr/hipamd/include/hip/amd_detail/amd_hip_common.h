/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef HIP_INCLUDE_HIP_AMD_DETAIL_HIP_COMMON_H
#define HIP_INCLUDE_HIP_AMD_DETAIL_HIP_COMMON_H

#if defined(__clang__) && defined(__HIP__)
#define __HIP_CLANG_ONLY__ 1
#else
#define __HIP_CLANG_ONLY__ 0
#endif

// GCC < 11 lacks __builtin_bit_cast
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 11
#define __HIP_HAS_BUILTIN_BIT_CAST__ 0
#else
#define __HIP_HAS_BUILTIN_BIT_CAST__ 1
#endif

#endif  // HIP_INCLUDE_HIP_AMD_DETAIL_HIP_COMMON_H
