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
#include <type_traits>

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
 * BUILD_FUNCTIONAL_TEST_TYPES gates every type outside a tester's minimal set.
 * It is set from the CMake option of the same name; default to the minimal
 * build when a TU is compiled without it.
 */
#ifndef BUILD_FUNCTIONAL_TEST_TYPES
#define BUILD_FUNCTIONAL_TEST_TYPES 0
#endif

/**
 * Type lists: the single source of truth for which element types each typed
 * tester is compiled and dispatched for.
 *
 * Each list is an X-macro taking (X, A) and expanding X(A, T, TNAME, "name"):
 *   A      - pass-through argument for X (the tester template in tester.cpp,
 *            or the DEF_GEN macro in a tester .cpp -- see ROCSHMEM_DEF_TYPE)
 *   T      - the C++ type
 *   TNAME  - the type's token in rocSHMEM API names (rocshmem_ctx_TNAME_...)
 *   name   - the string a user passes to -types to select that type
 *
 * Every family has a _MINIMAL list (always built; run by -types minimal) and
 * an _EXTENDED list (built only with -DBUILD_FUNCTIONAL_TEST_TYPES=ON). The
 * same lists drive both the device-side DEF_GEN specializations in each tester
 * .cpp and the dispatch in Tester::create(), so a tester can never be
 * dispatched for a type whose specialization was compiled out -- that would
 * silently fall back to the generic no-op device stub.
 *
 * Suffixes name the backends a list is valid on:
 *   (none)   - every backend
 *   _NONGDA  - not GDA (it implements 8-byte atomics only)
 *   _NONRO   - not RO (__hip_bfloat16 and __half are not implemented there)
 * The call site in Tester::create() owns the backend check.
 */

/**
 * Expand a type list into DEF_GEN(T, TNAME) calls:
 *   ROCSHMEM_BCAST_TYPES_MINIMAL(ROCSHMEM_DEF_TYPE, TEAM_BROADCAST_DEF_GEN)
 */
#define ROCSHMEM_DEF_TYPE(DEF_GEN, T, TNAME, name) DEF_GEN(T, TNAME)

// half / bfloat16, shared by every non-reduction collective and typed RMA.
#define ROCSHMEM_LOW_PRECISION_TYPES(X, A) \
  X(A, __half, half, "half")               \
  X(A, __hip_bfloat16, bfloat16, "bfloat16")

// ---------------------------------------------------------------------------
// Collective type lists
// ---------------------------------------------------------------------------

// team_broadcast, team_fcollect, fcollect_wave
// Note: int64_t is an alias of long on LP64, so it is covered by long.
#define ROCSHMEM_BCAST_TYPES_MINIMAL(X, A) \
  X(A, long, long, "long")                 \
  X(A, int, int, "int")                    \
  X(A, long long, longlong, "long long")   \
  X(A, float, float, "float")              \
  X(A, double, double, "double")           \
  X(A, char, char, "char")                 \
  X(A, unsigned char, uchar, "unsigned char")

#define ROCSHMEM_BCAST_TYPES_EXTENDED(X, A)      \
  X(A, signed char, schar, "signed char")        \
  X(A, short, short, "short")                    \
  X(A, unsigned short, ushort, "unsigned short") \
  X(A, unsigned int, uint, "unsigned int")       \
  X(A, unsigned long, ulong, "unsigned long")    \
  X(A, unsigned long long, ulonglong, "unsigned long long")

#define ROCSHMEM_BCAST_TYPES_EXTENDED_NONRO(X, A) ROCSHMEM_LOW_PRECISION_TYPES(X, A)

// broadcast_wave
#define ROCSHMEM_BWAVE_TYPES_MINIMAL(X, A) \
  X(A, int, int, "int")                    \
  X(A, long long, longlong, "long long")   \
  X(A, float, float, "float")              \
  X(A, double, double, "double")

#define ROCSHMEM_BWAVE_TYPES_EXTENDED(X, A)      \
  X(A, char, char, "char")                       \
  X(A, signed char, schar, "signed char")        \
  X(A, short, short, "short")                    \
  X(A, long, long, "long")                       \
  X(A, unsigned char, uchar, "unsigned char")    \
  X(A, unsigned short, ushort, "unsigned short") \
  X(A, unsigned int, uint, "unsigned int")       \
  X(A, unsigned long, ulong, "unsigned long")    \
  X(A, unsigned long long, ulonglong, "unsigned long long")

#define ROCSHMEM_BWAVE_TYPES_EXTENDED_NONRO(X, A) ROCSHMEM_LOW_PRECISION_TYPES(X, A)

// team_alltoall, team_alltoallv
#define ROCSHMEM_A2A_TYPES_MINIMAL(X, A) X(A, float, float, "float")

#define ROCSHMEM_A2A_TYPES_EXTENDED(X, A)        \
  X(A, double, double, "double")                 \
  X(A, char, char, "char")                       \
  X(A, signed char, schar, "signed char")        \
  X(A, short, short, "short")                    \
  X(A, int, int, "int")                          \
  X(A, long, long, "long")                       \
  X(A, long long, longlong, "long long")         \
  X(A, unsigned char, uchar, "unsigned char")    \
  X(A, unsigned short, ushort, "unsigned short") \
  X(A, unsigned int, uint, "unsigned int")       \
  X(A, unsigned long, ulong, "unsigned long")    \
  X(A, unsigned long long, ulonglong, "unsigned long long")

#define ROCSHMEM_A2A_TYPES_EXTENDED_NONRO(X, A) ROCSHMEM_LOW_PRECISION_TYPES(X, A)

// alltoall_wave
#define ROCSHMEM_A2AWAVE_TYPES_MINIMAL(X, A) \
  X(A, float, float, "float")                \
  X(A, char, char, "char")                   \
  X(A, int, int, "int")

#define ROCSHMEM_A2AWAVE_TYPES_EXTENDED(X, A)    \
  X(A, double, double, "double")                 \
  X(A, signed char, schar, "signed char")        \
  X(A, short, short, "short")                    \
  X(A, long, long, "long")                       \
  X(A, long long, longlong, "long long")         \
  X(A, unsigned char, uchar, "unsigned char")    \
  X(A, unsigned short, ushort, "unsigned short") \
  X(A, unsigned int, uint, "unsigned int")       \
  X(A, unsigned long, ulong, "unsigned long")    \
  X(A, unsigned long long, ulonglong, "unsigned long long")

#define ROCSHMEM_A2AWAVE_TYPES_EXTENDED_NONRO(X, A) ROCSHMEM_LOW_PRECISION_TYPES(X, A)

// ---------------------------------------------------------------------------
// Typed RMA type lists
//
// Get/GetNBI/Put/PutNBI/P/G are driven by PrimitiveTester, which goes through
// the byte-oriented putmem/getmem path and so never touches rocshmem_ctx_T_put
// & co. TypedRMATester covers those entry points. It has no minimal set: the
// minimal run is PrimitiveTester alone, so the whole tester is gated.
// ---------------------------------------------------------------------------
#define ROCSHMEM_RMA_TYPES_MINIMAL(X, A)

#define ROCSHMEM_RMA_TYPES_EXTENDED(X, A)        \
  X(A, float, float, "float")                    \
  X(A, double, double, "double")                 \
  X(A, char, char, "char")                       \
  X(A, signed char, schar, "signed char")        \
  X(A, short, short, "short")                    \
  X(A, int, int, "int")                          \
  X(A, long, long, "long")                       \
  X(A, long long, longlong, "long long")         \
  X(A, unsigned char, uchar, "unsigned char")    \
  X(A, unsigned short, ushort, "unsigned short") \
  X(A, unsigned int, uint, "unsigned int")       \
  X(A, unsigned long, ulong, "unsigned long")    \
  X(A, unsigned long long, ulonglong, "unsigned long long")

#define ROCSHMEM_RMA_TYPES_EXTENDED_NONRO(X, A) ROCSHMEM_LOW_PRECISION_TYPES(X, A)

// ---------------------------------------------------------------------------
// AMO type lists
//
// The GDA backend only implements 8-byte atomics -- see the
// "not implemented for non-64bit types" aborts in
// src/gda/context_gda_tmpl_device.hpp. Types narrower than 8 bytes therefore
// live in _NONGDA lists that the call site dispatches only off GDA.
// ---------------------------------------------------------------------------

// AMO Standard: fetch_add, fetch_inc, fetch_cswap, add, inc
#define ROCSHMEM_AMO_STD_TYPES_MINIMAL(X, A) \
  X(A, long long, longlong, "long long")     \
  X(A, long, long, "long")

#define ROCSHMEM_AMO_STD_TYPES_MINIMAL_NONGDA(X, A) X(A, int, int, "int")

#define ROCSHMEM_AMO_STD_TYPES_EXTENDED(X, A) \
  X(A, unsigned long, ulong, "unsigned long") \
  X(A, unsigned long long, ulonglong, "unsigned long long")

#define ROCSHMEM_AMO_STD_TYPES_EXTENDED_NONGDA(X, A) X(A, unsigned int, uint, "unsigned int")

// AMO Extended: fetch, set, swap -- adds float/double over the standard set
#define ROCSHMEM_AMO_EXT_TYPES_MINIMAL(X, A) ROCSHMEM_AMO_STD_TYPES_MINIMAL(X, A)

#define ROCSHMEM_AMO_EXT_TYPES_MINIMAL_NONGDA(X, A) ROCSHMEM_AMO_STD_TYPES_MINIMAL_NONGDA(X, A)

#define ROCSHMEM_AMO_EXT_TYPES_EXTENDED(X, A) \
  ROCSHMEM_AMO_STD_TYPES_EXTENDED(X, A)       \
  X(A, double, double, "double")

#define ROCSHMEM_AMO_EXT_TYPES_EXTENDED_NONGDA(X, A) \
  ROCSHMEM_AMO_STD_TYPES_EXTENDED_NONGDA(X, A)       \
  X(A, float, float, "float")

// AMO Bitwise: fetch_and/or/xor, and/or/xor
#define ROCSHMEM_AMO_BIT_TYPES_MINIMAL(X, A)                \
  X(A, unsigned long long, ulonglong, "unsigned long long") \
  X(A, unsigned long, ulong, "unsigned long")

#define ROCSHMEM_AMO_BIT_TYPES_MINIMAL_NONGDA(X, A) X(A, unsigned int, uint, "unsigned int")

#define ROCSHMEM_AMO_BIT_TYPES_EXTENDED(X, A) X(A, int64_t, int64, "int64_t")

#define ROCSHMEM_AMO_BIT_TYPES_EXTENDED_NONGDA(X, A) X(A, int32_t, int32, "int32_t")

// ---------------------------------------------------------------------------
// Reduction type lists
//
// team_reduction, team_reduce_scatter, reduce_wave, team_reduce_scatter_wave.
// Split into _INT and _FLOAT because the testers' DEF_GEN specializations
// differ: integer types also get the bitwise operations.
// ---------------------------------------------------------------------------

#define ROCSHMEM_REDUCE_FLOAT_TYPES_MINIMAL(X, A) X(A, float, float, "float")

#define ROCSHMEM_REDUCE_FLOAT_TYPES_EXTENDED(X, A) X(A, double, double, "double")

#define ROCSHMEM_REDUCE_INT_TYPES_EXTENDED(X, A) \
  X(A, char, char, "char")                       \
  X(A, signed char, schar, "signed char")        \
  X(A, short, short, "short")                    \
  X(A, int, int, "int")                          \
  X(A, long, long, "long")                       \
  X(A, long long, longlong, "long long")         \
  X(A, unsigned char, uchar, "unsigned char")    \
  X(A, unsigned short, ushort, "unsigned short") \
  X(A, unsigned int, uint, "unsigned int")       \
  X(A, unsigned long, ulong, "unsigned long")    \
  X(A, unsigned long long, ulonglong, "unsigned long long")

// bfloat16 reductions (reduce, reduce_wave, reduce_scatter, reduce_scatter_wave,
// reduce_on_stream) are compiled out of the library on HIP 7.16/7.17 due to a
// compiler bug (cannot select v2bf16 scalar_to_vector). The guard must match
// the one in src/rocshmem.cpp, src/rocshmem_gpu.cpp and
// utils/header_files_gen/COLL.py. On those HIP versions bfloat16 is dropped
// from the reduction list -- even if requested explicitly with -types -- and
// Tester::create() reports the skip.
#if !(HIP_VERSION_MAJOR == 7 && (HIP_VERSION_MINOR == 16 || HIP_VERSION_MINOR == 17))
#define ROCSHMEM_BF16_REDUCE_SUPPORTED 1
#define ROCSHMEM_REDUCE_FLOAT_TYPES_EXTENDED_NONRO(X, A) \
  X(A, __half, half, "half")                             \
  X(A, __hip_bfloat16, bfloat16, "bfloat16")
#else
#define ROCSHMEM_BF16_REDUCE_SUPPORTED                   0
#define ROCSHMEM_REDUCE_FLOAT_TYPES_EXTENDED_NONRO(X, A) X(A, __half, half, "half")
#endif

/**
 * Format a reduction result for an error message. Integer and low-precision
 * types go through long long; float/double format directly.
 */
template <typename T>
inline std::string reduction_value_str(T v) {
  if constexpr (std::is_floating_point<T>::value) {
    return std::to_string(v);
  } else {
    return std::to_string(static_cast<long long>(v));
  }
}

/**
 * Queue a reduction tester. Reduction testers take two typed lambdas, so they
 * cannot be dispatched with the plain "Tester<T>(args)" shape the other lists
 * use. Like PUSH_TESTER in tester.cpp, this queues a factory rather than a
 * constructed tester. Only ROCSHMEM_SUM is exercised; operation coverage is a
 * separate concern.
 */
#define ROCSHMEM_PUSH_REDUCTION(TESTER, T, args, testers)                                    \
  (testers).push_back([a = (args)]() -> Tester* {                                            \
    return new TESTER<T, ROCSHMEM_SUM>(                                                      \
        a,                                                                                   \
        [](T& f1, T& f2) {                                                                   \
          f1 = static_cast<T>(1);                                                            \
          f2 = static_cast<T>(1);                                                            \
        },                                                                                   \
        [](T v, T n_pes) {                                                                   \
          return (v == n_pes)                                                                \
                     ? std::make_pair(true, std::string(""))                                 \
                     : std::make_pair(false, "Got " + reduction_value_str(v) + ", Expect " + \
                                                 reduction_value_str(n_pes));                \
        });                                                                                  \
  });

#endif  // _TYPE_LISTS_HPP_
