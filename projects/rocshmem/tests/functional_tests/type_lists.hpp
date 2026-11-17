/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#ifndef _TYPE_LISTS_HPP_
#define _TYPE_LISTS_HPP_

#include <hip/hip_version.h>

#include <string>

/**
 * Maps a C++ type to its human-readable name string for test output headers.
 * Primary template is intentionally undefined; only the specializations below
 * are valid, matching exactly the types used in the X-macro type lists.
 */
template <typename T>
inline std::string type_name();

template <>
inline std::string type_name<float>() {
  return "float";
}
template <>
inline std::string type_name<double>() {
  return "double";
}
template <>
inline std::string type_name<char>() {
  return "char";
}
template <>
inline std::string type_name<signed char>() {
  return "signed char";
}
template <>
inline std::string type_name<short>() {
  return "short";
}
template <>
inline std::string type_name<int>() {
  return "int";
}
template <>
inline std::string type_name<long>() {
  return "long";
}
template <>
inline std::string type_name<long long>() {
  return "long long";
}
template <>
inline std::string type_name<unsigned char>() {
  return "unsigned char";
}
template <>
inline std::string type_name<unsigned short>() {
  return "unsigned short";
}
template <>
inline std::string type_name<unsigned int>() {
  return "unsigned int";
}
template <>
inline std::string type_name<unsigned long>() {
  return "unsigned long";
}
template <>
inline std::string type_name<unsigned long long>() {
  return "unsigned long long";
}
template <>
inline std::string type_name<__half>() {
  return "half";
}
template <>
inline std::string type_name<__hip_bfloat16>() {
  return "bfloat16";
}
// int32_t / int64_t are aliases of int / long on LP64; no duplicate specializations needed.

/**
 * Type lists used by Tester::create() to decide which typed tester
 * instances to dispatch for a given TypeCoverage mode.
 *
 * Each list is an X-macro taking X(T, "name"):
 *   T     - the C++ type to instantiate the tester with
 *   name  - the string a user passes to -types to select that type
 *
 * Every list contains exactly the types the corresponding tester .cpp
 * actually compiles specializations for. Adding a type here without adding
 * the matching device-side specialization will fail to link.
 *
 * Lists are suffixed by the backends they are valid on:
 *   _ALWAYS - dispatched on every backend
 *   _NONGDA - skipped on GDA (it implements 8-byte atomics only)
 *   _NONRO  - skipped on RO (__hip_bfloat16 and __half are not implemented on
 *             the RO backend, so those testers are silently dropped there --
 *             the rest of the type coverage for the test still runs)
 * The call site in Tester::create() owns the backend check, so the split lives
 * here rather than behind a runtime predicate.
 */

// ---------------------------------------------------------------------------
// Collective type lists
// ---------------------------------------------------------------------------

// team_broadcast, team_fcollect, fcollect_wave, team_alltoall, team_alltoallv
// Note: int64_t is an alias of long on LP64, so it is covered by X(long, ...).
#define ROCSHMEM_COLL_TYPES_ALWAYS(X) \
  X(float, "float")                   \
  X(double, "double")                 \
  X(char, "char")                     \
  X(signed char, "signed char")       \
  X(short, "short")                   \
  X(int, "int")                       \
  X(long, "long")                     \
  X(long long, "long long")           \
  X(unsigned char, "unsigned char")   \
  X(unsigned short, "unsigned short") \
  X(unsigned int, "unsigned int")     \
  X(unsigned long, "unsigned long")   \
  X(unsigned long long, "unsigned long long")

#define ROCSHMEM_COLL_TYPES_NONRO(X) \
  X(__half, "half")                  \
  X(__hip_bfloat16, "bfloat16")

// ---------------------------------------------------------------------------
// Typed RMA type list
//
// Get/GetNBI/Put/PutNBI/P/G are driven by PrimitiveTester, which goes through
// the byte-oriented putmem/getmem path and so never touches rocshmem_ctx_T_put
// & co. TypedRMATester covers those entry points, but only for the element
// types it compiles device-side specializations for in typed_rma_tester.cpp --
// adding a type here without adding the matching TYPED_*_DEF will fail to link.
// ---------------------------------------------------------------------------
#define ROCSHMEM_RMA_TYPES_ALWAYS(X)  \
  X(float, "float")                   \
  X(double, "double")                 \
  X(char, "char")                     \
  X(signed char, "signed char")       \
  X(short, "short")                   \
  X(int, "int")                       \
  X(long, "long")                     \
  X(long long, "long long")           \
  X(unsigned char, "unsigned char")   \
  X(unsigned short, "unsigned short") \
  X(unsigned int, "unsigned int")     \
  X(unsigned long, "unsigned long")   \
  X(unsigned long long, "unsigned long long")

#define ROCSHMEM_RMA_TYPES_NONRO(X) \
  X(__half, "half")                 \
  X(__hip_bfloat16, "bfloat16")

// ---------------------------------------------------------------------------
// AMO type lists
//
// The GDA backend only implements 8-byte atomics -- see the
// "not implemented for non-64bit types" aborts in
// src/gda/context_gda_tmpl_device.hpp. Types narrower than 8 bytes therefore
// live in a separate _NONGDA list that the call site dispatches only when the
// active backend is not GDA.
// ---------------------------------------------------------------------------

// AMO Standard: fetch_add, fetch_inc, fetch_cswap, add, inc
#define ROCSHMEM_AMO_STD_TYPES_ALWAYS(X) \
  X(long long, "long long")              \
  X(long, "long")                        \
  X(unsigned long, "unsigned long")      \
  X(unsigned long long, "unsigned long long")

#define ROCSHMEM_AMO_STD_TYPES_NONGDA(X) \
  X(int, "int")                          \
  X(unsigned int, "unsigned int")

// AMO Extended: fetch, set, swap -- adds float/double over the standard set
#define ROCSHMEM_AMO_EXT_TYPES_ALWAYS(X)      \
  X(long long, "long long")                   \
  X(long, "long")                             \
  X(unsigned long, "unsigned long")           \
  X(unsigned long long, "unsigned long long") \
  X(double, "double")

#define ROCSHMEM_AMO_EXT_TYPES_NONGDA(X) \
  X(int, "int")                          \
  X(unsigned int, "unsigned int")        \
  X(float, "float")

// AMO Bitwise: fetch_and/or/xor, and/or/xor
#define ROCSHMEM_AMO_BIT_TYPES_ALWAYS(X)      \
  X(unsigned long long, "unsigned long long") \
  X(unsigned long, "unsigned long")           \
  X(int64_t, "int64_t")

#define ROCSHMEM_AMO_BIT_TYPES_NONGDA(X) \
  X(unsigned int, "unsigned int")        \
  X(int32_t, "int32_t")

// ---------------------------------------------------------------------------
// Reduction push helpers
//
// Reduction testers take two typed lambdas, so they cannot be dispatched with
// the plain "Tester<T>(args)" shape the other lists use. Like PUSH_TESTER in
// tester.cpp, these queue a factory rather than a constructed tester. Two
// variants:
//   ARITH - integer types; casts through long long to format the error string
//   FLOAT - floating-point types; formats directly
// Only ROCSHMEM_SUM is exercised; operation coverage is a separate concern.
// ---------------------------------------------------------------------------

#define ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, T, args, testers)                                   \
  (testers).push_back([a = (args)]() -> Tester* {                                                 \
    return new TESTER<T, ROCSHMEM_SUM>(                                                           \
        a,                                                                                        \
        [](T& f1, T& f2) {                                                                        \
          f1 = static_cast<T>(1);                                                                 \
          f2 = static_cast<T>(1);                                                                 \
        },                                                                                        \
        [](T v, T n_pes) {                                                                        \
          return (v == n_pes)                                                                     \
                     ? std::make_pair(true, std::string(""))                                      \
                     : std::make_pair(false, "Got " + std::to_string(static_cast<long long>(v)) + \
                                                 ", Expect " +                                    \
                                                 std::to_string(static_cast<long long>(n_pes)));  \
        });                                                                                       \
  });

#define ROCSHMEM_PUSH_REDUCTION_FLOAT(TESTER, T, args, testers)                                  \
  (testers).push_back([a = (args)]() -> Tester* {                                                \
    return new TESTER<T, ROCSHMEM_SUM>(                                                          \
        a,                                                                                       \
        [](T& f1, T& f2) {                                                                       \
          f1 = static_cast<T>(1);                                                                \
          f2 = static_cast<T>(1);                                                                \
        },                                                                                       \
        [](T v, T n_pes) {                                                                       \
          return (v == n_pes) ? std::make_pair(true, std::string(""))                            \
                              : std::make_pair(false, "Got " + std::to_string(v) + ", Expect " + \
                                                          std::to_string(n_pes));                \
        });                                                                                      \
  });

// All types compiled by team_reduction / team_reduce_scatter / reduce_wave /
// team_reduce_scatter_wave, each gated the same way the X-macro lists are.
// Mirrors ROCSHMEM_COLL_TYPES_ALWAYS; half/bfloat16 are in the _NONRO variant.
#define ROCSHMEM_PUSH_REDUCTION_ALWAYS(TESTER, args, testers)                                    \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("float")) {              \
    ROCSHMEM_PUSH_REDUCTION_FLOAT(TESTER, float, args, testers)                                  \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("double")) {             \
    ROCSHMEM_PUSH_REDUCTION_FLOAT(TESTER, double, args, testers)                                 \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("char")) {               \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, char, args, testers)                                   \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("signed char")) {        \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, signed char, args, testers)                            \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("short")) {              \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, short, args, testers)                                  \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("int")) {                \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, int, args, testers)                                    \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("long")) {               \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, long, args, testers)                                   \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("long long")) {          \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, long long, args, testers)                              \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("unsigned char")) {      \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, unsigned char, args, testers)                          \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("unsigned short")) {     \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, unsigned short, args, testers)                         \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("unsigned int")) {       \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, unsigned int, args, testers)                           \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("unsigned long")) {      \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, unsigned long, args, testers)                          \
  }                                                                                              \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("unsigned long long")) { \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, unsigned long long, args, testers)                     \
  }

// bfloat16 reductions (reduce, reduce_wave, reduce_scatter, reduce_scatter_wave,
// reduce_on_stream) are compiled out of the library and the tester .cpp files
// on HIP 7.16/7.17 due to a compiler bug (cannot select v2bf16
// scalar_to_vector). The guard must match the one in src/rocshmem.cpp,
// src/rocshmem_gpu.cpp and utils/header_files_gen/COLL.py. On those HIP
// versions bfloat16 is dropped from the reduction lists -- even if requested
// explicitly with -types -- so a tester is never instantiated against the
// generic no-op device stub. Tester::create() reports the skip.
#if !(HIP_VERSION_MAJOR == 7 && (HIP_VERSION_MINOR == 16 || HIP_VERSION_MINOR == 17))
#define ROCSHMEM_BF16_REDUCE_SUPPORTED 1
#else
#define ROCSHMEM_BF16_REDUCE_SUPPORTED 0
#endif

#if ROCSHMEM_BF16_REDUCE_SUPPORTED
#define ROCSHMEM_PUSH_REDUCTION_BF16(TESTER, args, testers)                            \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("bfloat16")) { \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, __hip_bfloat16, args, testers)               \
  }
#else
#define ROCSHMEM_PUSH_REDUCTION_BF16(TESTER, args, testers)
#endif

#define ROCSHMEM_PUSH_REDUCTION_NONRO(TESTER, args, testers)                       \
  if ((args).type_coverage == TypeCoverage::Full || (args).type_enabled("half")) { \
    ROCSHMEM_PUSH_REDUCTION_ARITH(TESTER, __half, args, testers)                   \
  }                                                                                \
  ROCSHMEM_PUSH_REDUCTION_BF16(TESTER, args, testers)

#endif  // _TYPE_LISTS_HPP_
