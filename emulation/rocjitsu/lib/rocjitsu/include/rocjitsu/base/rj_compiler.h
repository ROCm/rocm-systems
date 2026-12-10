// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file rj_compiler.h
/// @brief Compiler-specific macros for the rocjitsu C API.

#ifndef ROCJITSU_BASE_RJ_COMPILER_H_
#define ROCJITSU_BASE_RJ_COMPILER_H_

/// @brief Marks a symbol for export from the shared library.
#if defined(_WIN32) || defined(__CYGWIN__)
#define RJ_API_EXPORT __declspec(dllexport)
#else
#define RJ_API_EXPORT __attribute__((visibility("default")))
#endif

/// @brief Export RTTI and vtables used by polymorphic types across shared libraries.
/// Clang can expose type metadata without exposing the class's member functions.
/// GCC and Windows use the class visibility as the fallback.
#if defined(__clang__) && !defined(_WIN32) && !defined(__CYGWIN__)
#define RJ_API_TYPE_EXPORT __attribute__((type_visibility("default")))
#else
#define RJ_API_TYPE_EXPORT RJ_API_EXPORT
#endif

/// @brief Marks a libc entry point interposed by the LD_PRELOAD shim for export.
#define RJ_INTERPOSER_EXPORT RJ_API_EXPORT

/// @brief Prevent a helper from being inlined into a performance-sensitive caller.
#if defined(_MSC_VER)
#define RJ_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define RJ_NOINLINE __attribute__((noinline))
#else
#define RJ_NOINLINE
#endif

/// @brief Force a small helper to inline into its performance-sensitive caller.
/// @details The GNU attribute form also applies to lambdas, where it follows the
/// parameter list: `[&](int lane) RJ_ALWAYS_INLINE { ... }`. Clang is tested
/// first because clang-cl also defines _MSC_VER but rejects __forceinline there.
#if defined(__GNUC__) || defined(__clang__)
#define RJ_ALWAYS_INLINE __attribute__((always_inline))
#elif defined(_MSC_VER)
#define RJ_ALWAYS_INLINE __forceinline
#else
#define RJ_ALWAYS_INLINE
#endif

// Compiler hints use literal counts and never affect correctness.
#define RJ_PRAGMA_IMPL(directive) _Pragma(#directive)
#if defined(__clang__)
#define RJ_UNROLL(count) RJ_PRAGMA_IMPL(unroll count)
#elif defined(__GNUC__)
#define RJ_UNROLL(count) RJ_PRAGMA_IMPL(GCC unroll count)
#else
#define RJ_UNROLL(count)
#endif

/// @brief Suppress specific compiler warnings around third-party headers.
///
/// Usage:
/// @code
///   RJ_DIAGNOSTIC_PUSH
///   RJ_DIAGNOSTIC_IGNORE_PEDANTIC
///   #include "third_party/header.h"
///   RJ_DIAGNOSTIC_POP
/// @endcode
#if defined(__clang__)
#define RJ_DIAGNOSTIC_PUSH _Pragma("GCC diagnostic push")
#define RJ_DIAGNOSTIC_POP _Pragma("GCC diagnostic pop")
#define RJ_DIAGNOSTIC_IGNORE_PEDANTIC _Pragma("GCC diagnostic ignored \"-Wpedantic\"")
#define RJ_DIAGNOSTIC_IGNORE_NONNULL_COMPARE                                                       \
  _Pragma("GCC diagnostic ignored \"-Wpointer-bool-conversion\"")
#define RJ_DIAGNOSTIC_IGNORE_CLOBBERED // Clang does not have -Wclobbered.
#define RJ_DIAGNOSTIC_IGNORE_NESTED_ANON_TYPES                                                     \
  _Pragma("clang diagnostic ignored \"-Wnested-anon-types\"")
#elif defined(__GNUC__)
#define RJ_DIAGNOSTIC_PUSH _Pragma("GCC diagnostic push")
#define RJ_DIAGNOSTIC_POP _Pragma("GCC diagnostic pop")
#define RJ_DIAGNOSTIC_IGNORE_PEDANTIC _Pragma("GCC diagnostic ignored \"-Wpedantic\"")
#define RJ_DIAGNOSTIC_IGNORE_NONNULL_COMPARE _Pragma("GCC diagnostic ignored \"-Wnonnull-compare\"")
#define RJ_DIAGNOSTIC_IGNORE_CLOBBERED _Pragma("GCC diagnostic ignored \"-Wclobbered\"")
#define RJ_DIAGNOSTIC_IGNORE_NESTED_ANON_TYPES // Clang-only warning.
#elif defined(_MSC_VER)
#define RJ_DIAGNOSTIC_PUSH __pragma(warning(push))
#define RJ_DIAGNOSTIC_POP __pragma(warning(pop))
#define RJ_DIAGNOSTIC_IGNORE_PEDANTIC __pragma(warning(disable : 4200))
#define RJ_DIAGNOSTIC_IGNORE_NONNULL_COMPARE
#define RJ_DIAGNOSTIC_IGNORE_CLOBBERED
#define RJ_DIAGNOSTIC_IGNORE_NESTED_ANON_TYPES
#else
static_assert(false, "Unsupported compiler: define RJ_DIAGNOSTIC macros for your toolchain");
#endif

#endif // ROCJITSU_BASE_RJ_COMPILER_H_
