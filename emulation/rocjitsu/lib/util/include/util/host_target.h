// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file host_target.h
/// @brief Compile-time host capabilities and SIMD backend selection.

#pragma once

/// @brief Architecture predicates retain the host spellings used by existing
/// execution helpers, including the x86-wide MSVC spelling. All checks use #if
/// because every predicate is defined, including when its value is zero.
#if defined(__x86_64__) || defined(_M_X64)
#define RJ_HOST_ARCH_X86_64 1
#else
#define RJ_HOST_ARCH_X86_64 0
#endif

#if RJ_HOST_ARCH_X86_64 || defined(__i386__)
#define RJ_HOST_ARCH_X86 1
#else
#define RJ_HOST_ARCH_X86 0
#endif

#if defined(__aarch64__)
#define RJ_HOST_ARCH_AARCH64 1
#else
#define RJ_HOST_ARCH_AARCH64 0
#endif

/// @brief Small-model x86-64 ELF uses raw function addresses and can resolve signed
/// 32-bit code offsets at link time.
#if RJ_HOST_ARCH_X86_64 && defined(__ELF__) && defined(__code_model_small__) &&                    \
    defined(__LP64__) && (defined(__GNUC__) || defined(__clang__))
#define RJ_HOST_HAS_X86_64_ELF_REL32 1
#else
#define RJ_HOST_HAS_X86_64_ELF_REL32 0
#endif

/// @brief Individual ISA features remain independent, so a partial target does
/// not acquire other capabilities merely by enabling AVX-512 or AVX2.
#if defined(__AVX2__)
#define RJ_HOST_HAS_AVX2 1
#else
#define RJ_HOST_HAS_AVX2 0
#endif

/// @brief Availability of the GNU x86 pause builtin used by bounded spin loops.
/// Architecture support alone is insufficient for this compiler-specific entry point.
#if RJ_HOST_ARCH_X86 && (defined(__GNUC__) || defined(__clang__))
#define RJ_HOST_HAS_GNU_X86_PAUSE_BUILTIN 1
#else
#define RJ_HOST_HAS_GNU_X86_PAUSE_BUILTIN 0
#endif
