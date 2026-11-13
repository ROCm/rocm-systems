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

#ifndef LIBRARY_INCLUDE_ROCSHMEM_COLL_HPP
#define LIBRARY_INCLUDE_ROCSHMEM_COLL_HPP

#include <hip/hip_version.h>

namespace rocshmem {

/**
 * @name SHMEM_ALLTOALL
 * @brief Exchanges a fixed amount of contiguous data blocks between all pairs
 * of PEs participating in the collective routine.
 *
 * This function must be called as a work-group collective.
 *
 * @param[in] ctx          The ROCSHMEM context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Number of data blocks transferred per pair of PEs.
 */
__device__ ATTR_NO_INLINE void rocshmem_ctx_float_alltoall_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, float* dest,
                                                              const float* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_double_alltoall_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, double* dest,
                                                               const double* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_char_alltoall_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, char* dest,
                                                             const char* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_schar_alltoall_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              signed char* dest,
                                                              const signed char* source,
                                                              int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_short_alltoall_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, short* dest,
                                                              const short* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int_alltoall_wg(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, int* dest,
                                                            const int* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_long_alltoall_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, long* dest,
                                                             const long* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_longlong_alltoall_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long long* dest, const long long* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uchar_alltoall_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned char* dest,
                                                              const unsigned char* source,
                                                              int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ushort_alltoall_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned short* dest,
                                                               const unsigned short* source,
                                                               int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint_alltoall_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team,
                                                             unsigned int* dest,
                                                             const unsigned int* source,
                                                             int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ulong_alltoall_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned long* dest,
                                                              const unsigned long* source,
                                                              int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ulonglong_alltoall_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  unsigned long long* dest,
                                                                  const unsigned long long* source,
                                                                  int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_half_alltoall_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, __half* dest,
                                                             const __half* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_bfloat16_alltoall_wg(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 __hip_bfloat16* dest,
                                                                 const __hip_bfloat16* source,
                                                                 int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int8_alltoall_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, int8_t* dest,
                                                             const int8_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int16_alltoall_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int16_t* dest,
                                                              const int16_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int32_alltoall_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int32_t* dest,
                                                              const int32_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int64_alltoall_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int64_t* dest,
                                                              const int64_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint8_alltoall_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, uint8_t* dest,
                                                              const uint8_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint16_alltoall_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint16_t* dest,
                                                               const uint16_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint32_alltoall_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint32_t* dest,
                                                               const uint32_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint64_alltoall_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint64_t* dest,
                                                               const uint64_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_size_alltoall_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, size_t* dest,
                                                             const size_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ptrdiff_alltoall_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, ptrdiff_t* dest, const ptrdiff_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_float_alltoall_wg(rocshmem_team_t team, float* dest,
                                                          const float* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_double_alltoall_wg(rocshmem_team_t team, double* dest,
                                                           const double* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_char_alltoall_wg(rocshmem_team_t team, char* dest,
                                                         const char* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_schar_alltoall_wg(rocshmem_team_t team, signed char* dest,
                                                          const signed char* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_short_alltoall_wg(rocshmem_team_t team, short* dest,
                                                          const short* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_int_alltoall_wg(rocshmem_team_t team, int* dest,
                                                        const int* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_long_alltoall_wg(rocshmem_team_t team, long* dest,
                                                         const long* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_longlong_alltoall_wg(rocshmem_team_t team, long long* dest,
                                                             const long long* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_uchar_alltoall_wg(rocshmem_team_t team, unsigned char* dest,
                                                          const unsigned char* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ushort_alltoall_wg(rocshmem_team_t team,
                                                           unsigned short* dest,
                                                           const unsigned short* source,
                                                           int nelems);

__device__ ATTR_NO_INLINE void rocshmem_uint_alltoall_wg(rocshmem_team_t team, unsigned int* dest,
                                                         const unsigned int* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ulong_alltoall_wg(rocshmem_team_t team, unsigned long* dest,
                                                          const unsigned long* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ulonglong_alltoall_wg(rocshmem_team_t team,
                                                              unsigned long long* dest,
                                                              const unsigned long long* source,
                                                              int nelems);

__device__ ATTR_NO_INLINE void rocshmem_half_alltoall_wg(rocshmem_team_t team, __half* dest,
                                                         const __half* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_bfloat16_alltoall_wg(rocshmem_team_t team,
                                                             __hip_bfloat16* dest,
                                                             const __hip_bfloat16* source,
                                                             int nelems);

__device__ ATTR_NO_INLINE void rocshmem_int8_alltoall_wg(rocshmem_team_t team, int8_t* dest,
                                                         const int8_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_int16_alltoall_wg(rocshmem_team_t team, int16_t* dest,
                                                          const int16_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_int32_alltoall_wg(rocshmem_team_t team, int32_t* dest,
                                                          const int32_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_int64_alltoall_wg(rocshmem_team_t team, int64_t* dest,
                                                          const int64_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_uint8_alltoall_wg(rocshmem_team_t team, uint8_t* dest,
                                                          const uint8_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_uint16_alltoall_wg(rocshmem_team_t team, uint16_t* dest,
                                                           const uint16_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_uint32_alltoall_wg(rocshmem_team_t team, uint32_t* dest,
                                                           const uint32_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_uint64_alltoall_wg(rocshmem_team_t team, uint64_t* dest,
                                                           const uint64_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_size_alltoall_wg(rocshmem_team_t team, size_t* dest,
                                                         const size_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ptrdiff_alltoall_wg(rocshmem_team_t team, ptrdiff_t* dest,
                                                            const ptrdiff_t* source, int nelems);

/**
 * @name ROCSHMEM_ALLTOALLMEM_WG
 * @brief Exchanges a fixed amount of contiguous data blocks between all pairs
 * of PEs participating in the collective routine.
 *
 * This function must be called as a work-group collective.
 *
 * @param[in] ctx          The ROCSHMEM context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Number of data blocks transferred per pair of PEs.
 */
__device__ void rocshmem_ctx_alltoallmem_wg(rocshmem_ctx_t ctx, rocshmem_team_t team, void* dest,
                                            const void* source, int nelems);

__device__ void rocshmem_alltoallmem_wg(rocshmem_team_t team, void* dest, const void* source,
                                        int nelems);

/**
 * @name ROCSHMEM_CTX_ALLTOALL_WAVE
 * @brief Exchanges a fixed amount of contiguous data blocks between all pairs
 * of PEs participating in the collective routine.
 *
 * This function must be called as a wave-level collective.
 *
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Number of data blocks transferred per pair of PEs.
 *
 * @return int: zero on success, non-zero otherwise
 */
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_alltoall_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, float* dest,
                                                               const float* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_double_alltoall_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, double* dest,
                                                                const double* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_char_alltoall_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, char* dest,
                                                              const char* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_alltoall_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               signed char* dest,
                                                               const signed char* source,
                                                               int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_short_alltoall_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, short* dest,
                                                               const short* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int_alltoall_wave(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, int* dest,
                                                             const int* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_long_alltoall_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long* dest,
                                                              const long* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_alltoall_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long long* dest, const long long* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_alltoall_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned char* dest,
                                                               const unsigned char* source,
                                                               int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_alltoall_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned short* dest,
                                                                const unsigned short* source,
                                                                int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_alltoall_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned int* dest,
                                                              const unsigned int* source,
                                                              int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_alltoall_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long* dest,
                                                               const unsigned long* source,
                                                               int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_alltoall_wave(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   unsigned long long* dest,
                                                                   const unsigned long long* source,
                                                                   int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_half_alltoall_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, __half* dest,
                                                              const __half* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_alltoall_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  __hip_bfloat16* dest,
                                                                  const __hip_bfloat16* source,
                                                                  int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_alltoall_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int8_t* dest,
                                                              const int8_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_alltoall_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int16_t* dest,
                                                               const int16_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_alltoall_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int32_t* dest,
                                                               const int32_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_alltoall_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int64_t* dest,
                                                               const int64_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_alltoall_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint8_t* dest,
                                                               const uint8_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_alltoall_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                uint16_t* dest,
                                                                const uint16_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_alltoall_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                uint32_t* dest,
                                                                const uint32_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_alltoall_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                uint64_t* dest,
                                                                const uint64_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_size_alltoall_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, size_t* dest,
                                                              const size_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_alltoall_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, ptrdiff_t* dest, const ptrdiff_t* source, int nelems);

/**
 * @name ROCSHMEM_ALLTOALLMEM_WAVE
 * @brief Exchanges a fixed amount of contiguous data blocks between all pairs
 * of PEs participating in the collective routine.
 *
 * This function must be called as a wave collective.
 *
 * @param[in] ctx          The ROCSHMEM context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Number of data blocks transferred per pair of PEs.
 *
 * @return int; zero on success, non-zero otherwise
 */
__device__ int rocshmem_ctx_alltoallmem_wave(rocshmem_ctx_t ctx, rocshmem_team_t team, void* dest,
                                             const void* source, int nelems);
__device__ ATTR_NO_INLINE int rocshmem_float_alltoall_wave(rocshmem_team_t team, float* dest,
                                                           const float* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_double_alltoall_wave(rocshmem_team_t team, double* dest,
                                                            const double* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_char_alltoall_wave(rocshmem_team_t team, char* dest,
                                                          const char* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_schar_alltoall_wave(rocshmem_team_t team, signed char* dest,
                                                           const signed char* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_short_alltoall_wave(rocshmem_team_t team, short* dest,
                                                           const short* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_int_alltoall_wave(rocshmem_team_t team, int* dest,
                                                         const int* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_long_alltoall_wave(rocshmem_team_t team, long* dest,
                                                          const long* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_longlong_alltoall_wave(rocshmem_team_t team, long long* dest,
                                                              const long long* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_uchar_alltoall_wave(rocshmem_team_t team,
                                                           unsigned char* dest,
                                                           const unsigned char* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ushort_alltoall_wave(rocshmem_team_t team,
                                                            unsigned short* dest,
                                                            const unsigned short* source,
                                                            int nelems);

__device__ ATTR_NO_INLINE int rocshmem_uint_alltoall_wave(rocshmem_team_t team, unsigned int* dest,
                                                          const unsigned int* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ulong_alltoall_wave(rocshmem_team_t team,
                                                           unsigned long* dest,
                                                           const unsigned long* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ulonglong_alltoall_wave(rocshmem_team_t team,
                                                               unsigned long long* dest,
                                                               const unsigned long long* source,
                                                               int nelems);

__device__ ATTR_NO_INLINE int rocshmem_half_alltoall_wave(rocshmem_team_t team, __half* dest,
                                                          const __half* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_bfloat16_alltoall_wave(rocshmem_team_t team,
                                                              __hip_bfloat16* dest,
                                                              const __hip_bfloat16* source,
                                                              int nelems);

__device__ ATTR_NO_INLINE int rocshmem_int8_alltoall_wave(rocshmem_team_t team, int8_t* dest,
                                                          const int8_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_int16_alltoall_wave(rocshmem_team_t team, int16_t* dest,
                                                           const int16_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_int32_alltoall_wave(rocshmem_team_t team, int32_t* dest,
                                                           const int32_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_int64_alltoall_wave(rocshmem_team_t team, int64_t* dest,
                                                           const int64_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_uint8_alltoall_wave(rocshmem_team_t team, uint8_t* dest,
                                                           const uint8_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_uint16_alltoall_wave(rocshmem_team_t team, uint16_t* dest,
                                                            const uint16_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_uint32_alltoall_wave(rocshmem_team_t team, uint32_t* dest,
                                                            const uint32_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_uint64_alltoall_wave(rocshmem_team_t team, uint64_t* dest,
                                                            const uint64_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_size_alltoall_wave(rocshmem_team_t team, size_t* dest,
                                                          const size_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ptrdiff_alltoall_wave(rocshmem_team_t team, ptrdiff_t* dest,
                                                             const ptrdiff_t* source, int nelems);

/**
 * @name ROCSHMEM_ALLTOALLMEM_WAVE
 * @brief Exchanges a fixed amount of contiguous data blocks between all pairs
 * of PEs participating in the collective routine.
 *
 * This function must be called as a wave collective.
 *
 * @param[in] ctx          The ROCSHMEM context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Number of data blocks transferred per pair of PEs.
 *
 * @return int; zero on success, non-zero otherwise
 */
__device__ int rocshmem_ctx_alltoallmem_wave(rocshmem_ctx_t ctx, rocshmem_team_t team, void* dest,
                                             const void* source, int nelems);

__device__ int rocshmem_alltoallmem_wave(rocshmem_team_t team, void* dest, const void* source,
                                         int nelems);

/**
 * @name SHMEM_ALLTOALLV
 * @brief PE i sends source_nelems[j] of data from source + source_displs[j] to PE j.
 * At the same time, PE i receives dest_nelems[j] of data from PE j to be placed at dest + dest_displs[j].
 *
 * This function must be called as a work-group collective.
 *
 * @param[in] team          The team participating in the collective.
 * @param[in] dest          Destination address. Must be an address on the symmetric heap.
 * @param[in] dest_nelems   Array containing number of elements to receive from each participating PE
 * @param[in] dest_displs   Array of offsets into dest buffer for each participating PE
 * @param[in] source        Source address. Must be an address on the symmetric heap.
 * @param[in] source_nelems Array containing number of elements to send from each participating PE
 * @param[in] source_displs Array of offsets into source buffer for each participating PE
 */

__device__ ATTR_NO_INLINE void rocshmem_float_alltoallv_wg(
    rocshmem_team_t team, float* dest, const size_t dest_nelems[], const size_t dest_displs[],
    float* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_double_alltoallv_wg(
    rocshmem_team_t team, double* dest, const size_t dest_nelems[], const size_t dest_displs[],
    double* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_char_alltoallv_wg(rocshmem_team_t team, char* dest,
                                                          const size_t dest_nelems[],
                                                          const size_t dest_displs[], char* source,
                                                          const size_t source_nelems[],
                                                          const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_schar_alltoallv_wg(
    rocshmem_team_t team, signed char* dest, const size_t dest_nelems[], const size_t dest_displs[],
    signed char* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_short_alltoallv_wg(
    rocshmem_team_t team, short* dest, const size_t dest_nelems[], const size_t dest_displs[],
    short* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_int_alltoallv_wg(rocshmem_team_t team, int* dest,
                                                         const size_t dest_nelems[],
                                                         const size_t dest_displs[], int* source,
                                                         const size_t source_nelems[],
                                                         const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_long_alltoallv_wg(rocshmem_team_t team, long* dest,
                                                          const size_t dest_nelems[],
                                                          const size_t dest_displs[], long* source,
                                                          const size_t source_nelems[],
                                                          const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_longlong_alltoallv_wg(
    rocshmem_team_t team, long long* dest, const size_t dest_nelems[], const size_t dest_displs[],
    long long* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_uchar_alltoallv_wg(
    rocshmem_team_t team, unsigned char* dest, const size_t dest_nelems[],
    const size_t dest_displs[], unsigned char* source, const size_t source_nelems[],
    const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_ushort_alltoallv_wg(
    rocshmem_team_t team, unsigned short* dest, const size_t dest_nelems[],
    const size_t dest_displs[], unsigned short* source, const size_t source_nelems[],
    const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_uint_alltoallv_wg(rocshmem_team_t team, unsigned int* dest,
                                                          const size_t dest_nelems[],
                                                          const size_t dest_displs[],
                                                          unsigned int* source,
                                                          const size_t source_nelems[],
                                                          const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_ulong_alltoallv_wg(
    rocshmem_team_t team, unsigned long* dest, const size_t dest_nelems[],
    const size_t dest_displs[], unsigned long* source, const size_t source_nelems[],
    const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_ulonglong_alltoallv_wg(
    rocshmem_team_t team, unsigned long long* dest, const size_t dest_nelems[],
    const size_t dest_displs[], unsigned long long* source, const size_t source_nelems[],
    const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_half_alltoallv_wg(
    rocshmem_team_t team, __half* dest, const size_t dest_nelems[], const size_t dest_displs[],
    __half* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_bfloat16_alltoallv_wg(
    rocshmem_team_t team, __hip_bfloat16* dest, const size_t dest_nelems[],
    const size_t dest_displs[], __hip_bfloat16* source, const size_t source_nelems[],
    const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_int8_alltoallv_wg(
    rocshmem_team_t team, int8_t* dest, const size_t dest_nelems[], const size_t dest_displs[],
    int8_t* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_int16_alltoallv_wg(
    rocshmem_team_t team, int16_t* dest, const size_t dest_nelems[], const size_t dest_displs[],
    int16_t* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_int32_alltoallv_wg(
    rocshmem_team_t team, int32_t* dest, const size_t dest_nelems[], const size_t dest_displs[],
    int32_t* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_int64_alltoallv_wg(
    rocshmem_team_t team, int64_t* dest, const size_t dest_nelems[], const size_t dest_displs[],
    int64_t* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_uint8_alltoallv_wg(
    rocshmem_team_t team, uint8_t* dest, const size_t dest_nelems[], const size_t dest_displs[],
    uint8_t* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_uint16_alltoallv_wg(
    rocshmem_team_t team, uint16_t* dest, const size_t dest_nelems[], const size_t dest_displs[],
    uint16_t* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_uint32_alltoallv_wg(
    rocshmem_team_t team, uint32_t* dest, const size_t dest_nelems[], const size_t dest_displs[],
    uint32_t* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_uint64_alltoallv_wg(
    rocshmem_team_t team, uint64_t* dest, const size_t dest_nelems[], const size_t dest_displs[],
    uint64_t* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_size_alltoallv_wg(
    rocshmem_team_t team, size_t* dest, const size_t dest_nelems[], const size_t dest_displs[],
    size_t* source, const size_t source_nelems[], const size_t source_displs[]);

__device__ ATTR_NO_INLINE void rocshmem_ptrdiff_alltoallv_wg(
    rocshmem_team_t team, ptrdiff_t* dest, const size_t dest_nelems[], const size_t dest_displs[],
    ptrdiff_t* source, const size_t source_nelems[], const size_t source_displs[]);

/**
 * @name SHMEM_BROADCAST
 * @brief Perform a broadcast between PEs in the active set. The caller
 * is blocked until the broadcast completes.
 *
 * This function must be called as a work-group collective.
 *
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Size of the buffer to participate in the broadcast.
 * @param[in] PE_root      Zero-based ordinal of the PE, with respect to the
 *                         active set, from which the data is copied
 * @param[in] PE_start     PE to start the reduction.
 * @param[in] logPE_stride Stride of PEs participating in the reduction.
 * @param[in] PE_size      Number PEs participating in the reduction.
 * @param[in] pSync        Temporary sync buffer provided to ROCSHMEM. Must
 *                         be of size at least ROCSHMEM_REDUCE_SYNC_SIZE.
 */
__device__ ATTR_NO_INLINE void rocshmem_ctx_float_broadcast_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, float* dest,
                                                               const float* source, int nelems,
                                                               int pe_root);
__host__ void rocshmem_ctx_float_broadcast(rocshmem_ctx_t ctx, float* dest, const float* source,
                                           int nelems, int pe_root, int pe_start, int log_pe_stride,
                                           int pe_size, long* p_sync);
__host__ void rocshmem_ctx_float_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest,
                                           const float* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_double_broadcast_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, double* dest,
                                                                const double* source, int nelems,
                                                                int pe_root);
__host__ void rocshmem_ctx_double_broadcast(rocshmem_ctx_t ctx, double* dest, const double* source,
                                            int nelems, int pe_root, int pe_start,
                                            int log_pe_stride, int pe_size, long* p_sync);
__host__ void rocshmem_ctx_double_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest,
                                            const double* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_char_broadcast_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, char* dest,
                                                              const char* source, int nelems,
                                                              int pe_root);
__host__ void rocshmem_ctx_char_broadcast(rocshmem_ctx_t ctx, char* dest, const char* source,
                                          int nelems, int pe_root, int pe_start, int log_pe_stride,
                                          int pe_size, long* p_sync);
__host__ void rocshmem_ctx_char_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest,
                                          const char* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_schar_broadcast_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               signed char* dest,
                                                               const signed char* source,
                                                               int nelems, int pe_root);
__host__ void rocshmem_ctx_schar_broadcast(rocshmem_ctx_t ctx, signed char* dest,
                                           const signed char* source, int nelems, int pe_root,
                                           int pe_start, int log_pe_stride, int pe_size,
                                           long* p_sync);
__host__ void rocshmem_ctx_schar_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           signed char* dest, const signed char* source, int nelems,
                                           int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_short_broadcast_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, short* dest,
                                                               const short* source, int nelems,
                                                               int pe_root);
__host__ void rocshmem_ctx_short_broadcast(rocshmem_ctx_t ctx, short* dest, const short* source,
                                           int nelems, int pe_root, int pe_start, int log_pe_stride,
                                           int pe_size, long* p_sync);
__host__ void rocshmem_ctx_short_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest,
                                           const short* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int_broadcast_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, int* dest,
                                                             const int* source, int nelems,
                                                             int pe_root);
__host__ void rocshmem_ctx_int_broadcast(rocshmem_ctx_t ctx, int* dest, const int* source,
                                         int nelems, int pe_root, int pe_start, int log_pe_stride,
                                         int pe_size, long* p_sync);
__host__ void rocshmem_ctx_int_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, int* dest,
                                         const int* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_long_broadcast_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long* dest,
                                                              const long* source, int nelems,
                                                              int pe_root);
__host__ void rocshmem_ctx_long_broadcast(rocshmem_ctx_t ctx, long* dest, const long* source,
                                          int nelems, int pe_root, int pe_start, int log_pe_stride,
                                          int pe_size, long* p_sync);
__host__ void rocshmem_ctx_long_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest,
                                          const long* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_longlong_broadcast_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  long long* dest,
                                                                  const long long* source,
                                                                  int nelems, int pe_root);
__host__ void rocshmem_ctx_longlong_broadcast(rocshmem_ctx_t ctx, long long* dest,
                                              const long long* source, int nelems, int pe_root,
                                              int pe_start, int log_pe_stride, int pe_size,
                                              long* p_sync);
__host__ void rocshmem_ctx_longlong_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              long long* dest, const long long* source, int nelems,
                                              int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uchar_broadcast_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned char* dest,
                                                               const unsigned char* source,
                                                               int nelems, int pe_root);
__host__ void rocshmem_ctx_uchar_broadcast(rocshmem_ctx_t ctx, unsigned char* dest,
                                           const unsigned char* source, int nelems, int pe_root,
                                           int pe_start, int log_pe_stride, int pe_size,
                                           long* p_sync);
__host__ void rocshmem_ctx_uchar_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned char* dest, const unsigned char* source,
                                           int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ushort_broadcast_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned short* dest,
                                                                const unsigned short* source,
                                                                int nelems, int pe_root);
__host__ void rocshmem_ctx_ushort_broadcast(rocshmem_ctx_t ctx, unsigned short* dest,
                                            const unsigned short* source, int nelems, int pe_root,
                                            int pe_start, int log_pe_stride, int pe_size,
                                            long* p_sync);
__host__ void rocshmem_ctx_ushort_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            unsigned short* dest, const unsigned short* source,
                                            int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint_broadcast_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned int* dest,
                                                              const unsigned int* source,
                                                              int nelems, int pe_root);
__host__ void rocshmem_ctx_uint_broadcast(rocshmem_ctx_t ctx, unsigned int* dest,
                                          const unsigned int* source, int nelems, int pe_root,
                                          int pe_start, int log_pe_stride, int pe_size,
                                          long* p_sync);
__host__ void rocshmem_ctx_uint_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                          unsigned int* dest, const unsigned int* source,
                                          int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ulong_broadcast_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long* dest,
                                                               const unsigned long* source,
                                                               int nelems, int pe_root);
__host__ void rocshmem_ctx_ulong_broadcast(rocshmem_ctx_t ctx, unsigned long* dest,
                                           const unsigned long* source, int nelems, int pe_root,
                                           int pe_start, int log_pe_stride, int pe_size,
                                           long* p_sync);
__host__ void rocshmem_ctx_ulong_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned long* dest, const unsigned long* source,
                                           int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ulonglong_broadcast_wg(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   unsigned long long* dest,
                                                                   const unsigned long long* source,
                                                                   int nelems, int pe_root);
__host__ void rocshmem_ctx_ulonglong_broadcast(rocshmem_ctx_t ctx, unsigned long long* dest,
                                               const unsigned long long* source, int nelems,
                                               int pe_root, int pe_start, int log_pe_stride,
                                               int pe_size, long* p_sync);
__host__ void rocshmem_ctx_ulonglong_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                               unsigned long long* dest,
                                               const unsigned long long* source, int nelems,
                                               int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_half_broadcast_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, __half* dest,
                                                              const __half* source, int nelems,
                                                              int pe_root);
__host__ void rocshmem_ctx_half_broadcast(rocshmem_ctx_t ctx, __half* dest, const __half* source,
                                          int nelems, int pe_root, int pe_start, int log_pe_stride,
                                          int pe_size, long* p_sync);
__host__ void rocshmem_ctx_half_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest,
                                          const __half* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_bfloat16_broadcast_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  __hip_bfloat16* dest,
                                                                  const __hip_bfloat16* source,
                                                                  int nelems, int pe_root);
__host__ void rocshmem_ctx_bfloat16_broadcast(rocshmem_ctx_t ctx, __hip_bfloat16* dest,
                                              const __hip_bfloat16* source, int nelems, int pe_root,
                                              int pe_start, int log_pe_stride, int pe_size,
                                              long* p_sync);
__host__ void rocshmem_ctx_bfloat16_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              __hip_bfloat16* dest, const __hip_bfloat16* source,
                                              int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int8_broadcast_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int8_t* dest,
                                                              const int8_t* source, int nelems,
                                                              int pe_root);
__host__ void rocshmem_ctx_int8_broadcast(rocshmem_ctx_t ctx, int8_t* dest, const int8_t* source,
                                          int nelems, int pe_root, int pe_start, int log_pe_stride,
                                          int pe_size, long* p_sync);
__host__ void rocshmem_ctx_int8_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest,
                                          const int8_t* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int16_broadcast_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int16_t* dest,
                                                               const int16_t* source, int nelems,
                                                               int pe_root);
__host__ void rocshmem_ctx_int16_broadcast(rocshmem_ctx_t ctx, int16_t* dest, const int16_t* source,
                                           int nelems, int pe_root, int pe_start, int log_pe_stride,
                                           int pe_size, long* p_sync);
__host__ void rocshmem_ctx_int16_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest,
                                           const int16_t* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int32_broadcast_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int32_t* dest,
                                                               const int32_t* source, int nelems,
                                                               int pe_root);
__host__ void rocshmem_ctx_int32_broadcast(rocshmem_ctx_t ctx, int32_t* dest, const int32_t* source,
                                           int nelems, int pe_root, int pe_start, int log_pe_stride,
                                           int pe_size, long* p_sync);
__host__ void rocshmem_ctx_int32_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest,
                                           const int32_t* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int64_broadcast_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int64_t* dest,
                                                               const int64_t* source, int nelems,
                                                               int pe_root);
__host__ void rocshmem_ctx_int64_broadcast(rocshmem_ctx_t ctx, int64_t* dest, const int64_t* source,
                                           int nelems, int pe_root, int pe_start, int log_pe_stride,
                                           int pe_size, long* p_sync);
__host__ void rocshmem_ctx_int64_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest,
                                           const int64_t* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint8_broadcast_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint8_t* dest,
                                                               const uint8_t* source, int nelems,
                                                               int pe_root);
__host__ void rocshmem_ctx_uint8_broadcast(rocshmem_ctx_t ctx, uint8_t* dest, const uint8_t* source,
                                           int nelems, int pe_root, int pe_start, int log_pe_stride,
                                           int pe_size, long* p_sync);
__host__ void rocshmem_ctx_uint8_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest,
                                           const uint8_t* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint16_broadcast_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                uint16_t* dest,
                                                                const uint16_t* source, int nelems,
                                                                int pe_root);
__host__ void rocshmem_ctx_uint16_broadcast(rocshmem_ctx_t ctx, uint16_t* dest,
                                            const uint16_t* source, int nelems, int pe_root,
                                            int pe_start, int log_pe_stride, int pe_size,
                                            long* p_sync);
__host__ void rocshmem_ctx_uint16_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint16_t* dest, const uint16_t* source, int nelems,
                                            int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint32_broadcast_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                uint32_t* dest,
                                                                const uint32_t* source, int nelems,
                                                                int pe_root);
__host__ void rocshmem_ctx_uint32_broadcast(rocshmem_ctx_t ctx, uint32_t* dest,
                                            const uint32_t* source, int nelems, int pe_root,
                                            int pe_start, int log_pe_stride, int pe_size,
                                            long* p_sync);
__host__ void rocshmem_ctx_uint32_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint32_t* dest, const uint32_t* source, int nelems,
                                            int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint64_broadcast_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                uint64_t* dest,
                                                                const uint64_t* source, int nelems,
                                                                int pe_root);
__host__ void rocshmem_ctx_uint64_broadcast(rocshmem_ctx_t ctx, uint64_t* dest,
                                            const uint64_t* source, int nelems, int pe_root,
                                            int pe_start, int log_pe_stride, int pe_size,
                                            long* p_sync);
__host__ void rocshmem_ctx_uint64_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint64_t* dest, const uint64_t* source, int nelems,
                                            int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_size_broadcast_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, size_t* dest,
                                                              const size_t* source, int nelems,
                                                              int pe_root);
__host__ void rocshmem_ctx_size_broadcast(rocshmem_ctx_t ctx, size_t* dest, const size_t* source,
                                          int nelems, int pe_root, int pe_start, int log_pe_stride,
                                          int pe_size, long* p_sync);
__host__ void rocshmem_ctx_size_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest,
                                          const size_t* source, int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ptrdiff_broadcast_wg(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 ptrdiff_t* dest,
                                                                 const ptrdiff_t* source,
                                                                 int nelems, int pe_root);
__host__ void rocshmem_ctx_ptrdiff_broadcast(rocshmem_ctx_t ctx, ptrdiff_t* dest,
                                             const ptrdiff_t* source, int nelems, int pe_root,
                                             int pe_start, int log_pe_stride, int pe_size,
                                             long* p_sync);
__host__ void rocshmem_ctx_ptrdiff_broadcast(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                             ptrdiff_t* dest, const ptrdiff_t* source, int nelems,
                                             int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_float_broadcast_wg(rocshmem_team_t team, float* dest,
                                                           const float* source, int nelems,
                                                           int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_double_broadcast_wg(rocshmem_team_t team, double* dest,
                                                            const double* source, int nelems,
                                                            int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_char_broadcast_wg(rocshmem_team_t team, char* dest,
                                                          const char* source, int nelems,
                                                          int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_schar_broadcast_wg(rocshmem_team_t team, signed char* dest,
                                                           const signed char* source, int nelems,
                                                           int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_short_broadcast_wg(rocshmem_team_t team, short* dest,
                                                           const short* source, int nelems,
                                                           int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_int_broadcast_wg(rocshmem_team_t team, int* dest,
                                                         const int* source, int nelems,
                                                         int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_long_broadcast_wg(rocshmem_team_t team, long* dest,
                                                          const long* source, int nelems,
                                                          int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_longlong_broadcast_wg(rocshmem_team_t team, long long* dest,
                                                              const long long* source, int nelems,
                                                              int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_uchar_broadcast_wg(rocshmem_team_t team,
                                                           unsigned char* dest,
                                                           const unsigned char* source, int nelems,
                                                           int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ushort_broadcast_wg(rocshmem_team_t team,
                                                            unsigned short* dest,
                                                            const unsigned short* source,
                                                            int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_uint_broadcast_wg(rocshmem_team_t team, unsigned int* dest,
                                                          const unsigned int* source, int nelems,
                                                          int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ulong_broadcast_wg(rocshmem_team_t team,
                                                           unsigned long* dest,
                                                           const unsigned long* source, int nelems,
                                                           int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ulonglong_broadcast_wg(rocshmem_team_t team,
                                                               unsigned long long* dest,
                                                               const unsigned long long* source,
                                                               int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_half_broadcast_wg(rocshmem_team_t team, __half* dest,
                                                          const __half* source, int nelems,
                                                          int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_bfloat16_broadcast_wg(rocshmem_team_t team,
                                                              __hip_bfloat16* dest,
                                                              const __hip_bfloat16* source,
                                                              int nelems, int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_int8_broadcast_wg(rocshmem_team_t team, int8_t* dest,
                                                          const int8_t* source, int nelems,
                                                          int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_int16_broadcast_wg(rocshmem_team_t team, int16_t* dest,
                                                           const int16_t* source, int nelems,
                                                           int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_int32_broadcast_wg(rocshmem_team_t team, int32_t* dest,
                                                           const int32_t* source, int nelems,
                                                           int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_int64_broadcast_wg(rocshmem_team_t team, int64_t* dest,
                                                           const int64_t* source, int nelems,
                                                           int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_uint8_broadcast_wg(rocshmem_team_t team, uint8_t* dest,
                                                           const uint8_t* source, int nelems,
                                                           int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_uint16_broadcast_wg(rocshmem_team_t team, uint16_t* dest,
                                                            const uint16_t* source, int nelems,
                                                            int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_uint32_broadcast_wg(rocshmem_team_t team, uint32_t* dest,
                                                            const uint32_t* source, int nelems,
                                                            int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_uint64_broadcast_wg(rocshmem_team_t team, uint64_t* dest,
                                                            const uint64_t* source, int nelems,
                                                            int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_size_broadcast_wg(rocshmem_team_t team, size_t* dest,
                                                          const size_t* source, int nelems,
                                                          int pe_root);

__device__ ATTR_NO_INLINE void rocshmem_ptrdiff_broadcast_wg(rocshmem_team_t team, ptrdiff_t* dest,
                                                             const ptrdiff_t* source, int nelems,
                                                             int pe_root);

/**
 * @name ROCSHMEM_CTX_BROADCASTMEM_WG
 * @brief Perform a broadcast between PEs in the active set. The caller
 * is blocked until the broadcast completes.
 *
 * This function must be called as a work-group collective.
 *
 * @param[in] ctx          The ROCSHMEM context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Size of buffer to participate in the broadcast.
 * @param[in] PE_root      Root PE (relative to team) from which to broadcast.
 *
 */
__device__ void rocshmem_ctx_broadcastmem_wg(rocshmem_ctx_t ctx, rocshmem_team_t team, void* dest,
                                             const void* source, int nelems, int PE_root);

__device__ void rocshmem_broadcastmem_wg(rocshmem_team_t team, void* dest, const void* source,
                                         int nelems, int PE_root);

/**
 * @name ROCSHMEM_CTX_TYPE_BROADCAST_WAVE
 * @brief Perform a broadcast between PEs in the active set. The caller
 * is blocked until the broadcast completes.
 *
 * This function must be called as a work-group collective.
 *
 * @param[in] ctx          The ROCSHMEM context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Number of elements to participate in the broadcast.
 * @param[in] PE_root      Root PE (relative to team) from which to broadcast.
 *
 *
 * @return int; zero when sucessful, non-zero otherwise
 */
__device__ int rocshmem_ctx_float_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 float* dest, const float* source, int nelems,
                                                 int PE_root);

__device__ int rocshmem_ctx_double_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  double* dest, const double* source, int nelems,
                                                  int PE_root);

__device__ int rocshmem_ctx_char_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                char* dest, const char* source, int nelems,
                                                int PE_root);

__device__ int rocshmem_ctx_schar_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 signed char* dest, const signed char* source,
                                                 int nelems, int PE_root);

__device__ int rocshmem_ctx_short_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 short* dest, const short* source, int nelems,
                                                 int PE_root);

__device__ int rocshmem_ctx_int_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team, int* dest,
                                               const int* source, int nelems, int PE_root);

__device__ int rocshmem_ctx_long_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                long* dest, const long* source, int nelems,
                                                int PE_root);

__device__ int rocshmem_ctx_longlong_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    long long* dest, const long long* source,
                                                    int nelems, int PE_root);

__device__ int rocshmem_ctx_uchar_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 unsigned char* dest, const unsigned char* source,
                                                 int nelems, int PE_root);

__device__ int rocshmem_ctx_ushort_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  unsigned short* dest,
                                                  const unsigned short* source, int nelems,
                                                  int PE_root);

__device__ int rocshmem_ctx_uint_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                unsigned int* dest, const unsigned int* source,
                                                int nelems, int PE_root);

__device__ int rocshmem_ctx_ulong_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 unsigned long* dest, const unsigned long* source,
                                                 int nelems, int PE_root);

__device__ int rocshmem_ctx_ulonglong_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     unsigned long long* dest,
                                                     const unsigned long long* source, int nelems,
                                                     int PE_root);

__device__ int rocshmem_ctx_half_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                __half* dest, const __half* source, int nelems,
                                                int PE_root);

__device__ int rocshmem_ctx_bfloat16_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    __hip_bfloat16* dest,
                                                    const __hip_bfloat16* source, int nelems,
                                                    int PE_root);

__device__ int rocshmem_ctx_int8_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                int8_t* dest, const int8_t* source, int nelems,
                                                int PE_root);

__device__ int rocshmem_ctx_int16_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 int16_t* dest, const int16_t* source, int nelems,
                                                 int PE_root);

__device__ int rocshmem_ctx_int32_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 int32_t* dest, const int32_t* source, int nelems,
                                                 int PE_root);

__device__ int rocshmem_ctx_int64_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 int64_t* dest, const int64_t* source, int nelems,
                                                 int PE_root);

__device__ int rocshmem_ctx_uint8_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 uint8_t* dest, const uint8_t* source, int nelems,
                                                 int PE_root);

__device__ int rocshmem_ctx_uint16_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  uint16_t* dest, const uint16_t* source,
                                                  int nelems, int PE_root);

__device__ int rocshmem_ctx_uint32_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  uint32_t* dest, const uint32_t* source,
                                                  int nelems, int PE_root);

__device__ int rocshmem_ctx_uint64_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  uint64_t* dest, const uint64_t* source,
                                                  int nelems, int PE_root);

__device__ int rocshmem_ctx_size_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                size_t* dest, const size_t* source, int nelems,
                                                int PE_root);

__device__ int rocshmem_ctx_ptrdiff_broadcast_wave(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   ptrdiff_t* dest, const ptrdiff_t* source,
                                                   int nelems, int PE_root);

__device__ int rocshmem_float_broadcast_wave(rocshmem_team_t team, float* dest, const float* source,
                                             int nelems, int PE_root);

__device__ int rocshmem_double_broadcast_wave(rocshmem_team_t team, double* dest,
                                              const double* source, int nelems, int PE_root);

__device__ int rocshmem_char_broadcast_wave(rocshmem_team_t team, char* dest, const char* source,
                                            int nelems, int PE_root);

__device__ int rocshmem_schar_broadcast_wave(rocshmem_team_t team, signed char* dest,
                                             const signed char* source, int nelems, int PE_root);

__device__ int rocshmem_short_broadcast_wave(rocshmem_team_t team, short* dest, const short* source,
                                             int nelems, int PE_root);

__device__ int rocshmem_int_broadcast_wave(rocshmem_team_t team, int* dest, const int* source,
                                           int nelems, int PE_root);

__device__ int rocshmem_long_broadcast_wave(rocshmem_team_t team, long* dest, const long* source,
                                            int nelems, int PE_root);

__device__ int rocshmem_longlong_broadcast_wave(rocshmem_team_t team, long long* dest,
                                                const long long* source, int nelems, int PE_root);

__device__ int rocshmem_uchar_broadcast_wave(rocshmem_team_t team, unsigned char* dest,
                                             const unsigned char* source, int nelems, int PE_root);

__device__ int rocshmem_ushort_broadcast_wave(rocshmem_team_t team, unsigned short* dest,
                                              const unsigned short* source, int nelems,
                                              int PE_root);

__device__ int rocshmem_uint_broadcast_wave(rocshmem_team_t team, unsigned int* dest,
                                            const unsigned int* source, int nelems, int PE_root);

__device__ int rocshmem_ulong_broadcast_wave(rocshmem_team_t team, unsigned long* dest,
                                             const unsigned long* source, int nelems, int PE_root);

__device__ int rocshmem_ulonglong_broadcast_wave(rocshmem_team_t team, unsigned long long* dest,
                                                 const unsigned long long* source, int nelems,
                                                 int PE_root);

__device__ int rocshmem_half_broadcast_wave(rocshmem_team_t team, __half* dest,
                                            const __half* source, int nelems, int PE_root);

__device__ int rocshmem_bfloat16_broadcast_wave(rocshmem_team_t team, __hip_bfloat16* dest,
                                                const __hip_bfloat16* source, int nelems,
                                                int PE_root);

__device__ int rocshmem_int8_broadcast_wave(rocshmem_team_t team, int8_t* dest,
                                            const int8_t* source, int nelems, int PE_root);

__device__ int rocshmem_int16_broadcast_wave(rocshmem_team_t team, int16_t* dest,
                                             const int16_t* source, int nelems, int PE_root);

__device__ int rocshmem_int32_broadcast_wave(rocshmem_team_t team, int32_t* dest,
                                             const int32_t* source, int nelems, int PE_root);

__device__ int rocshmem_int64_broadcast_wave(rocshmem_team_t team, int64_t* dest,
                                             const int64_t* source, int nelems, int PE_root);

__device__ int rocshmem_uint8_broadcast_wave(rocshmem_team_t team, uint8_t* dest,
                                             const uint8_t* source, int nelems, int PE_root);

__device__ int rocshmem_uint16_broadcast_wave(rocshmem_team_t team, uint16_t* dest,
                                              const uint16_t* source, int nelems, int PE_root);

__device__ int rocshmem_uint32_broadcast_wave(rocshmem_team_t team, uint32_t* dest,
                                              const uint32_t* source, int nelems, int PE_root);

__device__ int rocshmem_uint64_broadcast_wave(rocshmem_team_t team, uint64_t* dest,
                                              const uint64_t* source, int nelems, int PE_root);

__device__ int rocshmem_size_broadcast_wave(rocshmem_team_t team, size_t* dest,
                                            const size_t* source, int nelems, int PE_root);

__device__ int rocshmem_ptrdiff_broadcast_wave(rocshmem_team_t team, ptrdiff_t* dest,
                                               const ptrdiff_t* source, int nelems, int PE_root);

/**
 * @name ROCSHMEM_CTX_BROADCASTMEM_WAVE
 * @brief Perform a broadcast between PEs in the active set. The caller
 * is blocked until the broadcast completes.
 *
 * This function must be called as a wave collective.
 *
 * @param[in] ctx          The ROCSHMEM context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Size of buffer to participate in the broadcast.
 * @param[in] PE_root      Root PE (relative to team) from which to broadcast.
 *
 *
 * @return int; zero when successful, non-zero otherwise
 */
__device__ int rocshmem_ctx_broadcastmem_wave(rocshmem_ctx_t ctx, rocshmem_team_t team, void* dest,
                                              const void* source, int nelems, int PE_root);

__device__ int rocshmem_broadcastmem_wave(rocshmem_team_t team, void* dest, const void* source,
                                          int nelems, int PE_root);

/**
 * @name SHMEM_FCOLLECT
 * @brief Concatenates blocks of data from multiple PEs to an array in every
 * PE participating in the collective routine.
 *
 * This function must be called as a work-group collective.
 *
 * @param[in] ctx          The context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Number of data blocks in source array.
 */
__device__ ATTR_NO_INLINE void rocshmem_ctx_float_fcollect_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, float* dest,
                                                              const float* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_double_fcollect_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, double* dest,
                                                               const double* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_char_fcollect_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, char* dest,
                                                             const char* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_schar_fcollect_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              signed char* dest,
                                                              const signed char* source,
                                                              int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_short_fcollect_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, short* dest,
                                                              const short* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int_fcollect_wg(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, int* dest,
                                                            const int* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_long_fcollect_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, long* dest,
                                                             const long* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_longlong_fcollect_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long long* dest, const long long* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uchar_fcollect_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned char* dest,
                                                              const unsigned char* source,
                                                              int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ushort_fcollect_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned short* dest,
                                                               const unsigned short* source,
                                                               int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint_fcollect_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team,
                                                             unsigned int* dest,
                                                             const unsigned int* source,
                                                             int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ulong_fcollect_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned long* dest,
                                                              const unsigned long* source,
                                                              int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ulonglong_fcollect_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  unsigned long long* dest,
                                                                  const unsigned long long* source,
                                                                  int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_half_fcollect_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, __half* dest,
                                                             const __half* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_bfloat16_fcollect_wg(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 __hip_bfloat16* dest,
                                                                 const __hip_bfloat16* source,
                                                                 int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int8_fcollect_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, int8_t* dest,
                                                             const int8_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int16_fcollect_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int16_t* dest,
                                                              const int16_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int32_fcollect_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int32_t* dest,
                                                              const int32_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_int64_fcollect_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int64_t* dest,
                                                              const int64_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint8_fcollect_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, uint8_t* dest,
                                                              const uint8_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint16_fcollect_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint16_t* dest,
                                                               const uint16_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint32_fcollect_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint32_t* dest,
                                                               const uint32_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_uint64_fcollect_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint64_t* dest,
                                                               const uint64_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_size_fcollect_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, size_t* dest,
                                                             const size_t* source, int nelems);

__device__ ATTR_NO_INLINE void rocshmem_ctx_ptrdiff_fcollect_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, ptrdiff_t* dest, const ptrdiff_t* source, int nelems);

/**
 * @name ROCSHMEM_CTX_FCOLLECTMEM_WG
 * @brief Concatenates @p nelems bytes from each PE's @p source into every PE's
 * @p dest buffer.
 * Must be called as a work-group collective.
 *
 * @param[in] ctx          The context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Number of bytes contributed by each PE.
 */
__device__ ATTR_NO_INLINE void rocshmem_ctx_fcollectmem_wg(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           void* dest, const void* source,
                                                           int nelems);

/**
 * @name ROCSHMEM_CTX_FCOLLECT_WAVE
 * @brief Concatenates blocks of data from multiple PEs to an array in every
 * PE participating in the collective routine.
 *
 * This function must be called as a wave-front collective.
 *
 * @param[in] ctx          The context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Number of data elements contributed by each PE.
 *
 * @return int (Zero on successful local completion. Nonzero otherwise.)
 */
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_fcollect_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, float* dest,
                                                               const float* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_double_fcollect_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, double* dest,
                                                                const double* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_char_fcollect_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, char* dest,
                                                              const char* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_fcollect_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               signed char* dest,
                                                               const signed char* source,
                                                               int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_short_fcollect_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, short* dest,
                                                               const short* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int_fcollect_wave(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, int* dest,
                                                             const int* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_long_fcollect_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long* dest,
                                                              const long* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_fcollect_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long long* dest, const long long* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_fcollect_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned char* dest,
                                                               const unsigned char* source,
                                                               int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_fcollect_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned short* dest,
                                                                const unsigned short* source,
                                                                int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_fcollect_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned int* dest,
                                                              const unsigned int* source,
                                                              int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_fcollect_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long* dest,
                                                               const unsigned long* source,
                                                               int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_fcollect_wave(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   unsigned long long* dest,
                                                                   const unsigned long long* source,
                                                                   int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_half_fcollect_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, __half* dest,
                                                              const __half* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_fcollect_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  __hip_bfloat16* dest,
                                                                  const __hip_bfloat16* source,
                                                                  int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_fcollect_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int8_t* dest,
                                                              const int8_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_fcollect_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int16_t* dest,
                                                               const int16_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_fcollect_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int32_t* dest,
                                                               const int32_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_fcollect_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int64_t* dest,
                                                               const int64_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_fcollect_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint8_t* dest,
                                                               const uint8_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_fcollect_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                uint16_t* dest,
                                                                const uint16_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_fcollect_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                uint32_t* dest,
                                                                const uint32_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_fcollect_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                uint64_t* dest,
                                                                const uint64_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_size_fcollect_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, size_t* dest,
                                                              const size_t* source, int nelems);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_fcollect_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, ptrdiff_t* dest, const ptrdiff_t* source, int nelems);

/**
 * @name ROCSHMEM_CTX_FCOLLECTMEM_WAVE
 * @brief Concatenates @p nelems bytes from each PE's @p source into every PE's
 * @p dest buffer.
 * Must be called as a wave-level collective.
 *
 * @param[in] ctx          The context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nelems       Number of bytes contributed by each PE.
 *
 * @return int (Zero on successful local completion. Nonzero otherwise.)
 */
__device__ ATTR_NO_INLINE int rocshmem_ctx_fcollectmem_wave(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, void* dest,
                                                            const void* source, int nelems);

/**
 * @name SHMEM_REDUCE_SCATTER
 * @brief Perform a reduce-scatter between PEs in the team. Each PE contributes
 * nreduce * n_pes elements from source; after reduction across all PEs,
 * PE i receives the nreduce elements corresponding to block i.
 *
 * This function must be called as a work-group collective.
 *
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address (nreduce elements). Must be an
 *                         address on the symmetric heap.
 * @param[in] source       Source address (nreduce * n_pes elements). Must be
 *                         an address on the symmetric heap.
 * @param[in] nreduce      Number of elements each PE receives.
 *
 * @return int (Zero on successful local completion. Nonzero otherwise.)
 */
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_or_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                     rocshmem_team_t team,
                                                                     char* dest, const char* source,
                                                                     int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_sum_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       signed char* dest,
                                                                       const signed char* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_min_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       signed char* dest,
                                                                       const signed char* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_max_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       signed char* dest,
                                                                       const signed char* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_prod_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        signed char* dest,
                                                                        const signed char* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_or_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                      rocshmem_team_t team,
                                                                      signed char* dest,
                                                                      const signed char* source,
                                                                      int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_and_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       signed char* dest,
                                                                       const signed char* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_xor_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       signed char* dest,
                                                                       const signed char* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_or_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_sum_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                     rocshmem_team_t team,
                                                                     int* dest, const int* source,
                                                                     int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_min_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                     rocshmem_team_t team,
                                                                     int* dest, const int* source,
                                                                     int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_max_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                     rocshmem_team_t team,
                                                                     int* dest, const int* source,
                                                                     int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_prod_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                      rocshmem_team_t team,
                                                                      int* dest, const int* source,
                                                                      int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_or_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                    rocshmem_team_t team, int* dest,
                                                                    const int* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_and_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                     rocshmem_team_t team,
                                                                     int* dest, const int* source,
                                                                     int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_xor_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                     rocshmem_team_t team,
                                                                     int* dest, const int* source,
                                                                     int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_or_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                     rocshmem_team_t team,
                                                                     long* dest, const long* source,
                                                                     int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_sum_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                          rocshmem_team_t team,
                                                                          long long* dest,
                                                                          const long long* source,
                                                                          int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_min_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                          rocshmem_team_t team,
                                                                          long long* dest,
                                                                          const long long* source,
                                                                          int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_max_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                          rocshmem_team_t team,
                                                                          long long* dest,
                                                                          const long long* source,
                                                                          int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_prod_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                           rocshmem_team_t team,
                                                                           long long* dest,
                                                                           const long long* source,
                                                                           int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_or_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         long long* dest,
                                                                         const long long* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_and_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                          rocshmem_team_t team,
                                                                          long long* dest,
                                                                          const long long* source,
                                                                          int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_xor_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                          rocshmem_team_t team,
                                                                          long long* dest,
                                                                          const long long* source,
                                                                          int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_sum_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned char* dest,
                                                                       const unsigned char* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_min_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned char* dest,
                                                                       const unsigned char* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_max_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned char* dest,
                                                                       const unsigned char* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_prod_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        unsigned char* dest,
                                                                        const unsigned char* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_or_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                      rocshmem_team_t team,
                                                                      unsigned char* dest,
                                                                      const unsigned char* source,
                                                                      int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_and_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned char* dest,
                                                                       const unsigned char* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_xor_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned char* dest,
                                                                       const unsigned char* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_or_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned short* dest,
                                                                       const unsigned short* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_sum_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                      rocshmem_team_t team,
                                                                      unsigned int* dest,
                                                                      const unsigned int* source,
                                                                      int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_min_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                      rocshmem_team_t team,
                                                                      unsigned int* dest,
                                                                      const unsigned int* source,
                                                                      int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_max_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                      rocshmem_team_t team,
                                                                      unsigned int* dest,
                                                                      const unsigned int* source,
                                                                      int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_prod_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned int* dest,
                                                                       const unsigned int* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_or_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                     rocshmem_team_t team,
                                                                     unsigned int* dest,
                                                                     const unsigned int* source,
                                                                     int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_and_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                      rocshmem_team_t team,
                                                                      unsigned int* dest,
                                                                      const unsigned int* source,
                                                                      int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_xor_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                      rocshmem_team_t team,
                                                                      unsigned int* dest,
                                                                      const unsigned int* source,
                                                                      int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_sum_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned long* dest,
                                                                       const unsigned long* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_min_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned long* dest,
                                                                       const unsigned long* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_max_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned long* dest,
                                                                       const unsigned long* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_prod_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        unsigned long* dest,
                                                                        const unsigned long* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_or_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                      rocshmem_team_t team,
                                                                      unsigned long* dest,
                                                                      const unsigned long* source,
                                                                      int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_and_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned long* dest,
                                                                       const unsigned long* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_xor_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned long* dest,
                                                                       const unsigned long* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_or_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_or_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_or_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_or_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_or_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_or_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_or_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_or_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_or_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_or_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_and_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_xor_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_sum_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         ptrdiff_t* dest,
                                                                         const ptrdiff_t* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_min_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         ptrdiff_t* dest,
                                                                         const ptrdiff_t* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_max_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         ptrdiff_t* dest,
                                                                         const ptrdiff_t* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_prod_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                          rocshmem_team_t team,
                                                                          ptrdiff_t* dest,
                                                                          const ptrdiff_t* source,
                                                                          int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_or_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        ptrdiff_t* dest,
                                                                        const ptrdiff_t* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_and_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         ptrdiff_t* dest,
                                                                         const ptrdiff_t* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_xor_reduce_scatter_wg(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         ptrdiff_t* dest,
                                                                         const ptrdiff_t* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest, const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest, const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest, const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest, const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest, const __half* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest, const __half* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest, const __half* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest, const __half* source, int nreduce);
#if !(HIP_VERSION_MAJOR == 7 && (HIP_VERSION_MINOR == 16 || HIP_VERSION_MINOR == 17))
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_sum_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __hip_bfloat16* dest, const __hip_bfloat16* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_min_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __hip_bfloat16* dest, const __hip_bfloat16* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_max_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __hip_bfloat16* dest, const __hip_bfloat16* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_prod_reduce_scatter_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __hip_bfloat16* dest, const __hip_bfloat16* source,
    int nreduce);
#endif

/**
 * @name SHMEM_REDUCE_SCATTER_WAVE device-side (wave-level)
 * @brief Wave-level reduce-scatter: PE i receives the element-wise reduction
 * of source[i*nreduce..(i+1)*nreduce-1] across all PEs in the team.
 * Only the wave (wavefront) participates. Returns ROCSHMEM_SUCCESS on success.
 */
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest, const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_sum_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         signed char* dest,
                                                                         const signed char* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_min_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         signed char* dest,
                                                                         const signed char* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_max_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         signed char* dest,
                                                                         const signed char* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_prod_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                          rocshmem_team_t team,
                                                                          signed char* dest,
                                                                          const signed char* source,
                                                                          int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_or_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        signed char* dest,
                                                                        const signed char* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_and_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         signed char* dest,
                                                                         const signed char* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_xor_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         signed char* dest,
                                                                         const signed char* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest, const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_sum_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       int* dest, const int* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_min_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       int* dest, const int* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_max_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       int* dest, const int* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int* dest, const int* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_or_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                      rocshmem_team_t team,
                                                                      int* dest, const int* source,
                                                                      int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_and_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       int* dest, const int* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_xor_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       int* dest, const int* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest, const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_sum_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                            rocshmem_team_t team,
                                                                            long long* dest,
                                                                            const long long* source,
                                                                            int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_min_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                            rocshmem_team_t team,
                                                                            long long* dest,
                                                                            const long long* source,
                                                                            int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_max_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                            rocshmem_team_t team,
                                                                            long long* dest,
                                                                            const long long* source,
                                                                            int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, long long* dest, const long long* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_or_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                           rocshmem_team_t team,
                                                                           long long* dest,
                                                                           const long long* source,
                                                                           int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_and_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                            rocshmem_team_t team,
                                                                            long long* dest,
                                                                            const long long* source,
                                                                            int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_xor_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                            rocshmem_team_t team,
                                                                            long long* dest,
                                                                            const long long* source,
                                                                            int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned char* dest, const unsigned char* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned char* dest, const unsigned char* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned char* dest, const unsigned char* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned char* dest, const unsigned char* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_or_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        unsigned char* dest,
                                                                        const unsigned char* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned char* dest, const unsigned char* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned char* dest, const unsigned char* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned short* dest, const unsigned short* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_sum_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        unsigned int* dest,
                                                                        const unsigned int* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_min_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        unsigned int* dest,
                                                                        const unsigned int* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_max_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        unsigned int* dest,
                                                                        const unsigned int* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_prod_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                         rocshmem_team_t team,
                                                                         unsigned int* dest,
                                                                         const unsigned int* source,
                                                                         int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_or_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                       rocshmem_team_t team,
                                                                       unsigned int* dest,
                                                                       const unsigned int* source,
                                                                       int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_and_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        unsigned int* dest,
                                                                        const unsigned int* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_xor_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        unsigned int* dest,
                                                                        const unsigned int* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long* dest, const unsigned long* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long* dest, const unsigned long* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long* dest, const unsigned long* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long* dest, const unsigned long* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_or_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                        rocshmem_team_t team,
                                                                        unsigned long* dest,
                                                                        const unsigned long* source,
                                                                        int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long* dest, const unsigned long* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long* dest, const unsigned long* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest, const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_or_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_and_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_xor_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest, const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_sum_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                           rocshmem_team_t team,
                                                                           ptrdiff_t* dest,
                                                                           const ptrdiff_t* source,
                                                                           int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_min_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                           rocshmem_team_t team,
                                                                           ptrdiff_t* dest,
                                                                           const ptrdiff_t* source,
                                                                           int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_max_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                           rocshmem_team_t team,
                                                                           ptrdiff_t* dest,
                                                                           const ptrdiff_t* source,
                                                                           int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_prod_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                            rocshmem_team_t team,
                                                                            ptrdiff_t* dest,
                                                                            const ptrdiff_t* source,
                                                                            int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_or_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                          rocshmem_team_t team,
                                                                          ptrdiff_t* dest,
                                                                          const ptrdiff_t* source,
                                                                          int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_and_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                           rocshmem_team_t team,
                                                                           ptrdiff_t* dest,
                                                                           const ptrdiff_t* source,
                                                                           int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_xor_reduce_scatter_wave(rocshmem_ctx_t ctx,
                                                                           rocshmem_team_t team,
                                                                           ptrdiff_t* dest,
                                                                           const ptrdiff_t* source,
                                                                           int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest, const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest, const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest, const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest, const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest, const __half* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest, const __half* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest, const __half* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest, const __half* source, int nreduce);
#if !(HIP_VERSION_MAJOR == 7 && (HIP_VERSION_MINOR == 16 || HIP_VERSION_MINOR == 17))
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_sum_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __hip_bfloat16* dest, const __hip_bfloat16* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_min_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __hip_bfloat16* dest, const __hip_bfloat16* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_max_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __hip_bfloat16* dest, const __hip_bfloat16* source,
    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_prod_reduce_scatter_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, __hip_bfloat16* dest, const __hip_bfloat16* source,
    int nreduce);
#endif

/**
 * @name SHMEM_REDUCE_SCATTER host-side
 * @brief Host-side reduce-scatter: PE i receives the element-wise reduction
 * of source[i*nreduce..(i+1)*nreduce-1] across all PEs.
 */
__host__ int rocshmem_ctx_char_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  char* dest, const char* source, int nreduce);
__host__ int rocshmem_ctx_char_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  char* dest, const char* source, int nreduce);
__host__ int rocshmem_ctx_char_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  char* dest, const char* source, int nreduce);
__host__ int rocshmem_ctx_char_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   char* dest, const char* source, int nreduce);
__host__ int rocshmem_ctx_char_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 char* dest, const char* source, int nreduce);
__host__ int rocshmem_ctx_char_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  char* dest, const char* source, int nreduce);
__host__ int rocshmem_ctx_char_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  char* dest, const char* source, int nreduce);
__host__ int rocshmem_ctx_schar_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   signed char* dest, const signed char* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_schar_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   signed char* dest, const signed char* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_schar_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   signed char* dest, const signed char* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_schar_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    signed char* dest, const signed char* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_schar_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  signed char* dest, const signed char* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_schar_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   signed char* dest, const signed char* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_schar_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   signed char* dest, const signed char* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_short_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   short* dest, const short* source, int nreduce);
__host__ int rocshmem_ctx_short_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   short* dest, const short* source, int nreduce);
__host__ int rocshmem_ctx_short_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   short* dest, const short* source, int nreduce);
__host__ int rocshmem_ctx_short_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    short* dest, const short* source, int nreduce);
__host__ int rocshmem_ctx_short_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  short* dest, const short* source, int nreduce);
__host__ int rocshmem_ctx_short_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   short* dest, const short* source, int nreduce);
__host__ int rocshmem_ctx_short_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   short* dest, const short* source, int nreduce);
__host__ int rocshmem_ctx_int_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 int* dest, const int* source, int nreduce);
__host__ int rocshmem_ctx_int_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 int* dest, const int* source, int nreduce);
__host__ int rocshmem_ctx_int_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 int* dest, const int* source, int nreduce);
__host__ int rocshmem_ctx_int_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  int* dest, const int* source, int nreduce);
__host__ int rocshmem_ctx_int_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team, int* dest,
                                                const int* source, int nreduce);
__host__ int rocshmem_ctx_int_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 int* dest, const int* source, int nreduce);
__host__ int rocshmem_ctx_int_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 int* dest, const int* source, int nreduce);
__host__ int rocshmem_ctx_long_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  long* dest, const long* source, int nreduce);
__host__ int rocshmem_ctx_long_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  long* dest, const long* source, int nreduce);
__host__ int rocshmem_ctx_long_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  long* dest, const long* source, int nreduce);
__host__ int rocshmem_ctx_long_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   long* dest, const long* source, int nreduce);
__host__ int rocshmem_ctx_long_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 long* dest, const long* source, int nreduce);
__host__ int rocshmem_ctx_long_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  long* dest, const long* source, int nreduce);
__host__ int rocshmem_ctx_long_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  long* dest, const long* source, int nreduce);
__host__ int rocshmem_ctx_longlong_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                      long long* dest, const long long* source,
                                                      int nreduce);
__host__ int rocshmem_ctx_longlong_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                      long long* dest, const long long* source,
                                                      int nreduce);
__host__ int rocshmem_ctx_longlong_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                      long long* dest, const long long* source,
                                                      int nreduce);
__host__ int rocshmem_ctx_longlong_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                       long long* dest, const long long* source,
                                                       int nreduce);
__host__ int rocshmem_ctx_longlong_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     long long* dest, const long long* source,
                                                     int nreduce);
__host__ int rocshmem_ctx_longlong_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                      long long* dest, const long long* source,
                                                      int nreduce);
__host__ int rocshmem_ctx_longlong_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                      long long* dest, const long long* source,
                                                      int nreduce);
__host__ int rocshmem_ctx_uchar_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned char* dest, const unsigned char* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uchar_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned char* dest, const unsigned char* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uchar_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned char* dest, const unsigned char* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uchar_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    unsigned char* dest,
                                                    const unsigned char* source, int nreduce);
__host__ int rocshmem_ctx_uchar_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  unsigned char* dest, const unsigned char* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_uchar_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned char* dest, const unsigned char* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uchar_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned char* dest, const unsigned char* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_ushort_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    unsigned short* dest,
                                                    const unsigned short* source, int nreduce);
__host__ int rocshmem_ctx_ushort_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    unsigned short* dest,
                                                    const unsigned short* source, int nreduce);
__host__ int rocshmem_ctx_ushort_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    unsigned short* dest,
                                                    const unsigned short* source, int nreduce);
__host__ int rocshmem_ctx_ushort_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     unsigned short* dest,
                                                     const unsigned short* source, int nreduce);
__host__ int rocshmem_ctx_ushort_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned short* dest,
                                                   const unsigned short* source, int nreduce);
__host__ int rocshmem_ctx_ushort_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    unsigned short* dest,
                                                    const unsigned short* source, int nreduce);
__host__ int rocshmem_ctx_ushort_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    unsigned short* dest,
                                                    const unsigned short* source, int nreduce);
__host__ int rocshmem_ctx_uint_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  unsigned int* dest, const unsigned int* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_uint_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  unsigned int* dest, const unsigned int* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_uint_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  unsigned int* dest, const unsigned int* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_uint_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned int* dest, const unsigned int* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uint_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 unsigned int* dest, const unsigned int* source,
                                                 int nreduce);
__host__ int rocshmem_ctx_uint_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  unsigned int* dest, const unsigned int* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_uint_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  unsigned int* dest, const unsigned int* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_ulong_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned long* dest, const unsigned long* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_ulong_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned long* dest, const unsigned long* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_ulong_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned long* dest, const unsigned long* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_ulong_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    unsigned long* dest,
                                                    const unsigned long* source, int nreduce);
__host__ int rocshmem_ctx_ulong_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  unsigned long* dest, const unsigned long* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_ulong_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned long* dest, const unsigned long* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_ulong_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   unsigned long* dest, const unsigned long* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_ulonglong_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                       unsigned long long* dest,
                                                       const unsigned long long* source,
                                                       int nreduce);
__host__ int rocshmem_ctx_ulonglong_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                       unsigned long long* dest,
                                                       const unsigned long long* source,
                                                       int nreduce);
__host__ int rocshmem_ctx_ulonglong_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                       unsigned long long* dest,
                                                       const unsigned long long* source,
                                                       int nreduce);
__host__ int rocshmem_ctx_ulonglong_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                        unsigned long long* dest,
                                                        const unsigned long long* source,
                                                        int nreduce);
__host__ int rocshmem_ctx_ulonglong_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                      unsigned long long* dest,
                                                      const unsigned long long* source,
                                                      int nreduce);
__host__ int rocshmem_ctx_ulonglong_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                       unsigned long long* dest,
                                                       const unsigned long long* source,
                                                       int nreduce);
__host__ int rocshmem_ctx_ulonglong_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                       unsigned long long* dest,
                                                       const unsigned long long* source,
                                                       int nreduce);
__host__ int rocshmem_ctx_int8_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  int8_t* dest, const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  int8_t* dest, const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  int8_t* dest, const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int8_t* dest, const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 int8_t* dest, const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  int8_t* dest, const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  int8_t* dest, const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int16_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int16_t* dest, const int16_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int16_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int16_t* dest, const int16_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int16_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int16_t* dest, const int16_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int16_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    int16_t* dest, const int16_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_int16_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  int16_t* dest, const int16_t* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_int16_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int16_t* dest, const int16_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int16_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int16_t* dest, const int16_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int32_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int32_t* dest, const int32_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int32_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int32_t* dest, const int32_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int32_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int32_t* dest, const int32_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int32_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    int32_t* dest, const int32_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_int32_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  int32_t* dest, const int32_t* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_int32_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int32_t* dest, const int32_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int32_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int32_t* dest, const int32_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int64_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int64_t* dest, const int64_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int64_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int64_t* dest, const int64_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int64_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int64_t* dest, const int64_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int64_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    int64_t* dest, const int64_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_int64_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  int64_t* dest, const int64_t* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_int64_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int64_t* dest, const int64_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_int64_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   int64_t* dest, const int64_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uint8_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   uint8_t* dest, const uint8_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uint8_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   uint8_t* dest, const uint8_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uint8_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   uint8_t* dest, const uint8_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uint8_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint8_t* dest, const uint8_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint8_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  uint8_t* dest, const uint8_t* source,
                                                  int nreduce);
__host__ int rocshmem_ctx_uint8_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   uint8_t* dest, const uint8_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uint8_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   uint8_t* dest, const uint8_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uint16_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint16_t* dest, const uint16_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint16_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint16_t* dest, const uint16_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint16_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint16_t* dest, const uint16_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint16_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     uint16_t* dest, const uint16_t* source,
                                                     int nreduce);
__host__ int rocshmem_ctx_uint16_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   uint16_t* dest, const uint16_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uint16_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint16_t* dest, const uint16_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint16_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint16_t* dest, const uint16_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint32_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint32_t* dest, const uint32_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint32_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint32_t* dest, const uint32_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint32_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint32_t* dest, const uint32_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint32_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     uint32_t* dest, const uint32_t* source,
                                                     int nreduce);
__host__ int rocshmem_ctx_uint32_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   uint32_t* dest, const uint32_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uint32_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint32_t* dest, const uint32_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint32_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint32_t* dest, const uint32_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint64_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint64_t* dest, const uint64_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint64_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint64_t* dest, const uint64_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint64_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint64_t* dest, const uint64_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint64_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     uint64_t* dest, const uint64_t* source,
                                                     int nreduce);
__host__ int rocshmem_ctx_uint64_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   uint64_t* dest, const uint64_t* source,
                                                   int nreduce);
__host__ int rocshmem_ctx_uint64_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint64_t* dest, const uint64_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_uint64_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    uint64_t* dest, const uint64_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_size_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  size_t* dest, const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  size_t* dest, const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  size_t* dest, const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   size_t* dest, const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                 size_t* dest, const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  size_t* dest, const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  size_t* dest, const size_t* source, int nreduce);
__host__ int rocshmem_ctx_ptrdiff_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     ptrdiff_t* dest, const ptrdiff_t* source,
                                                     int nreduce);
__host__ int rocshmem_ctx_ptrdiff_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     ptrdiff_t* dest, const ptrdiff_t* source,
                                                     int nreduce);
__host__ int rocshmem_ctx_ptrdiff_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     ptrdiff_t* dest, const ptrdiff_t* source,
                                                     int nreduce);
__host__ int rocshmem_ctx_ptrdiff_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                      ptrdiff_t* dest, const ptrdiff_t* source,
                                                      int nreduce);
__host__ int rocshmem_ctx_ptrdiff_or_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    ptrdiff_t* dest, const ptrdiff_t* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_ptrdiff_and_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     ptrdiff_t* dest, const ptrdiff_t* source,
                                                     int nreduce);
__host__ int rocshmem_ctx_ptrdiff_xor_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     ptrdiff_t* dest, const ptrdiff_t* source,
                                                     int nreduce);
__host__ int rocshmem_ctx_float_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   float* dest, const float* source, int nreduce);
__host__ int rocshmem_ctx_float_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   float* dest, const float* source, int nreduce);
__host__ int rocshmem_ctx_float_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   float* dest, const float* source, int nreduce);
__host__ int rocshmem_ctx_float_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    float* dest, const float* source, int nreduce);
__host__ int rocshmem_ctx_double_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    double* dest, const double* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_double_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    double* dest, const double* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_double_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                    double* dest, const double* source,
                                                    int nreduce);
__host__ int rocshmem_ctx_double_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                     double* dest, const double* source,
                                                     int nreduce);
__host__ int rocshmem_ctx_half_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  __half* dest, const __half* source, int nreduce);
__host__ int rocshmem_ctx_half_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  __half* dest, const __half* source, int nreduce);
__host__ int rocshmem_ctx_half_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                  __half* dest, const __half* source, int nreduce);
__host__ int rocshmem_ctx_half_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                   __half* dest, const __half* source, int nreduce);
#if !(HIP_VERSION_MAJOR == 7 && (HIP_VERSION_MINOR == 16 || HIP_VERSION_MINOR == 17))
__host__ int rocshmem_ctx_bfloat16_sum_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                      __hip_bfloat16* dest,
                                                      const __hip_bfloat16* source, int nreduce);
__host__ int rocshmem_ctx_bfloat16_min_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                      __hip_bfloat16* dest,
                                                      const __hip_bfloat16* source, int nreduce);
__host__ int rocshmem_ctx_bfloat16_max_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                      __hip_bfloat16* dest,
                                                      const __hip_bfloat16* source, int nreduce);
__host__ int rocshmem_ctx_bfloat16_prod_reduce_scatter(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                       __hip_bfloat16* dest,
                                                       const __hip_bfloat16* source, int nreduce);
#endif

/**
 * @name SHMEM_REDUCTIONS
 * @brief Perform an allreduce between PEs in the active set. The caller
 * is blocked until the reduction completes.
 *
 * This function must be called as a work-group collective.
 *
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nreduce      Size of the buffer to participate in the reduction.
 *
 * @return int (Zero on successful local completion. Nonzero otherwise.)
 */
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, char* dest,
                                                              const char* source, int nreduce);
__host__ int rocshmem_ctx_char_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest,
                                          const char* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_char_min_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, char* dest,
                                                              const char* source, int nreduce);
__host__ int rocshmem_ctx_char_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest,
                                          const char* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_char_max_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, char* dest,
                                                              const char* source, int nreduce);
__host__ int rocshmem_ctx_char_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest,
                                          const char* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_char_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, char* dest,
                                                               const char* source, int nreduce);
__host__ int rocshmem_ctx_char_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest,
                                           const char* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_char_or_reduce_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, char* dest,
                                                             const char* source, int nreduce);
__host__ int rocshmem_ctx_char_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest,
                                         const char* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_char_and_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, char* dest,
                                                              const char* source, int nreduce);
__host__ int rocshmem_ctx_char_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest,
                                          const char* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_char_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, char* dest,
                                                              const char* source, int nreduce);
__host__ int rocshmem_ctx_char_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, char* dest,
                                          const char* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               signed char* dest,
                                                               const signed char* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_schar_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           signed char* dest, const signed char* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_min_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               signed char* dest,
                                                               const signed char* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_schar_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           signed char* dest, const signed char* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_max_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               signed char* dest,
                                                               const signed char* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_schar_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           signed char* dest, const signed char* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                signed char* dest,
                                                                const signed char* source,
                                                                int nreduce);
__host__ int rocshmem_ctx_schar_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            signed char* dest, const signed char* source,
                                            int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_or_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              signed char* dest,
                                                              const signed char* source,
                                                              int nreduce);
__host__ int rocshmem_ctx_schar_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                          signed char* dest, const signed char* source,
                                          int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_and_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               signed char* dest,
                                                               const signed char* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_schar_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           signed char* dest, const signed char* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               signed char* dest,
                                                               const signed char* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_schar_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           signed char* dest, const signed char* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_short_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, short* dest,
                                                               const short* source, int nreduce);
__host__ int rocshmem_ctx_short_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest,
                                           const short* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_short_min_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, short* dest,
                                                               const short* source, int nreduce);
__host__ int rocshmem_ctx_short_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest,
                                           const short* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_short_max_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, short* dest,
                                                               const short* source, int nreduce);
__host__ int rocshmem_ctx_short_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest,
                                           const short* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_short_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, short* dest,
                                                                const short* source, int nreduce);
__host__ int rocshmem_ctx_short_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest,
                                            const short* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_short_or_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, short* dest,
                                                              const short* source, int nreduce);
__host__ int rocshmem_ctx_short_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest,
                                          const short* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_short_and_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, short* dest,
                                                               const short* source, int nreduce);
__host__ int rocshmem_ctx_short_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest,
                                           const short* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_short_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, short* dest,
                                                               const short* source, int nreduce);
__host__ int rocshmem_ctx_short_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, short* dest,
                                           const short* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, int* dest,
                                                             const int* source, int nreduce);
__host__ int rocshmem_ctx_int_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int* dest,
                                         const int* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int_min_reduce_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, int* dest,
                                                             const int* source, int nreduce);
__host__ int rocshmem_ctx_int_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int* dest,
                                         const int* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int_max_reduce_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, int* dest,
                                                             const int* source, int nreduce);
__host__ int rocshmem_ctx_int_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int* dest,
                                         const int* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int* dest,
                                                              const int* source, int nreduce);
__host__ int rocshmem_ctx_int_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int* dest,
                                          const int* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int_or_reduce_wg(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, int* dest,
                                                            const int* source, int nreduce);
__host__ int rocshmem_ctx_int_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int* dest,
                                        const int* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int_and_reduce_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, int* dest,
                                                             const int* source, int nreduce);
__host__ int rocshmem_ctx_int_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int* dest,
                                         const int* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, int* dest,
                                                             const int* source, int nreduce);
__host__ int rocshmem_ctx_int_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int* dest,
                                         const int* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_long_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long* dest,
                                                              const long* source, int nreduce);
__host__ int rocshmem_ctx_long_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest,
                                          const long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_long_min_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long* dest,
                                                              const long* source, int nreduce);
__host__ int rocshmem_ctx_long_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest,
                                          const long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_long_max_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long* dest,
                                                              const long* source, int nreduce);
__host__ int rocshmem_ctx_long_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest,
                                          const long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_long_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, long* dest,
                                                               const long* source, int nreduce);
__host__ int rocshmem_ctx_long_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest,
                                           const long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_long_or_reduce_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, long* dest,
                                                             const long* source, int nreduce);
__host__ int rocshmem_ctx_long_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest,
                                         const long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_long_and_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long* dest,
                                                              const long* source, int nreduce);
__host__ int rocshmem_ctx_long_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest,
                                          const long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_long_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long* dest,
                                                              const long* source, int nreduce);
__host__ int rocshmem_ctx_long_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, long* dest,
                                          const long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  long long* dest,
                                                                  const long long* source,
                                                                  int nreduce);
__host__ int rocshmem_ctx_longlong_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              long long* dest, const long long* source,
                                              int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_min_reduce_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  long long* dest,
                                                                  const long long* source,
                                                                  int nreduce);
__host__ int rocshmem_ctx_longlong_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              long long* dest, const long long* source,
                                              int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_max_reduce_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  long long* dest,
                                                                  const long long* source,
                                                                  int nreduce);
__host__ int rocshmem_ctx_longlong_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              long long* dest, const long long* source,
                                              int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   long long* dest,
                                                                   const long long* source,
                                                                   int nreduce);
__host__ int rocshmem_ctx_longlong_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                               long long* dest, const long long* source,
                                               int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_or_reduce_wg(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 long long* dest,
                                                                 const long long* source,
                                                                 int nreduce);
__host__ int rocshmem_ctx_longlong_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                             long long* dest, const long long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_and_reduce_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  long long* dest,
                                                                  const long long* source,
                                                                  int nreduce);
__host__ int rocshmem_ctx_longlong_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              long long* dest, const long long* source,
                                              int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  long long* dest,
                                                                  const long long* source,
                                                                  int nreduce);
__host__ int rocshmem_ctx_longlong_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              long long* dest, const long long* source,
                                              int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned char* dest,
                                                               const unsigned char* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_uchar_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned char* dest, const unsigned char* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_min_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned char* dest,
                                                               const unsigned char* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_uchar_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned char* dest, const unsigned char* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_max_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned char* dest,
                                                               const unsigned char* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_uchar_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned char* dest, const unsigned char* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned char* dest,
                                                                const unsigned char* source,
                                                                int nreduce);
__host__ int rocshmem_ctx_uchar_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            unsigned char* dest, const unsigned char* source,
                                            int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_or_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned char* dest,
                                                              const unsigned char* source,
                                                              int nreduce);
__host__ int rocshmem_ctx_uchar_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                          unsigned char* dest, const unsigned char* source,
                                          int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_and_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned char* dest,
                                                               const unsigned char* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_uchar_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned char* dest, const unsigned char* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned char* dest,
                                                               const unsigned char* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_uchar_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned char* dest, const unsigned char* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned short* dest,
                                                                const unsigned short* source,
                                                                int nreduce);
__host__ int rocshmem_ctx_ushort_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            unsigned short* dest, const unsigned short* source,
                                            int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_min_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned short* dest,
                                                                const unsigned short* source,
                                                                int nreduce);
__host__ int rocshmem_ctx_ushort_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            unsigned short* dest, const unsigned short* source,
                                            int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_max_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned short* dest,
                                                                const unsigned short* source,
                                                                int nreduce);
__host__ int rocshmem_ctx_ushort_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            unsigned short* dest, const unsigned short* source,
                                            int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned short* dest,
                                                                 const unsigned short* source,
                                                                 int nreduce);
__host__ int rocshmem_ctx_ushort_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                             unsigned short* dest, const unsigned short* source,
                                             int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_or_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned short* dest,
                                                               const unsigned short* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_ushort_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned short* dest, const unsigned short* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_and_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned short* dest,
                                                                const unsigned short* source,
                                                                int nreduce);
__host__ int rocshmem_ctx_ushort_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            unsigned short* dest, const unsigned short* source,
                                            int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned short* dest,
                                                                const unsigned short* source,
                                                                int nreduce);
__host__ int rocshmem_ctx_ushort_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            unsigned short* dest, const unsigned short* source,
                                            int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned int* dest,
                                                              const unsigned int* source,
                                                              int nreduce);
__host__ int rocshmem_ctx_uint_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                          unsigned int* dest, const unsigned int* source,
                                          int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_min_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned int* dest,
                                                              const unsigned int* source,
                                                              int nreduce);
__host__ int rocshmem_ctx_uint_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                          unsigned int* dest, const unsigned int* source,
                                          int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_max_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned int* dest,
                                                              const unsigned int* source,
                                                              int nreduce);
__host__ int rocshmem_ctx_uint_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                          unsigned int* dest, const unsigned int* source,
                                          int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned int* dest,
                                                               const unsigned int* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_uint_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned int* dest, const unsigned int* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_or_reduce_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team,
                                                             unsigned int* dest,
                                                             const unsigned int* source,
                                                             int nreduce);
__host__ int rocshmem_ctx_uint_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                         unsigned int* dest, const unsigned int* source,
                                         int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_and_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned int* dest,
                                                              const unsigned int* source,
                                                              int nreduce);
__host__ int rocshmem_ctx_uint_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                          unsigned int* dest, const unsigned int* source,
                                          int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned int* dest,
                                                              const unsigned int* source,
                                                              int nreduce);
__host__ int rocshmem_ctx_uint_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                          unsigned int* dest, const unsigned int* source,
                                          int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long* dest,
                                                               const unsigned long* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_ulong_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned long* dest, const unsigned long* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_min_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long* dest,
                                                               const unsigned long* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_ulong_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned long* dest, const unsigned long* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_max_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long* dest,
                                                               const unsigned long* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_ulong_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned long* dest, const unsigned long* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned long* dest,
                                                                const unsigned long* source,
                                                                int nreduce);
__host__ int rocshmem_ctx_ulong_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            unsigned long* dest, const unsigned long* source,
                                            int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_or_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned long* dest,
                                                              const unsigned long* source,
                                                              int nreduce);
__host__ int rocshmem_ctx_ulong_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                          unsigned long* dest, const unsigned long* source,
                                          int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_and_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long* dest,
                                                               const unsigned long* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_ulong_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned long* dest, const unsigned long* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long* dest,
                                                               const unsigned long* source,
                                                               int nreduce);
__host__ int rocshmem_ctx_ulong_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                           unsigned long* dest, const unsigned long* source,
                                           int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   unsigned long long* dest,
                                                                   const unsigned long long* source,
                                                                   int nreduce);
__host__ int rocshmem_ctx_ulonglong_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                               unsigned long long* dest,
                                               const unsigned long long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_min_reduce_wg(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   unsigned long long* dest,
                                                                   const unsigned long long* source,
                                                                   int nreduce);
__host__ int rocshmem_ctx_ulonglong_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                               unsigned long long* dest,
                                               const unsigned long long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_max_reduce_wg(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   unsigned long long* dest,
                                                                   const unsigned long long* source,
                                                                   int nreduce);
__host__ int rocshmem_ctx_ulonglong_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                               unsigned long long* dest,
                                               const unsigned long long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_prod_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__host__ int rocshmem_ctx_ulonglong_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                unsigned long long* dest,
                                                const unsigned long long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_or_reduce_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  unsigned long long* dest,
                                                                  const unsigned long long* source,
                                                                  int nreduce);
__host__ int rocshmem_ctx_ulonglong_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              unsigned long long* dest,
                                              const unsigned long long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_and_reduce_wg(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   unsigned long long* dest,
                                                                   const unsigned long long* source,
                                                                   int nreduce);
__host__ int rocshmem_ctx_ulonglong_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                               unsigned long long* dest,
                                               const unsigned long long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   unsigned long long* dest,
                                                                   const unsigned long long* source,
                                                                   int nreduce);
__host__ int rocshmem_ctx_ulonglong_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                               unsigned long long* dest,
                                               const unsigned long long* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int8_t* dest,
                                                              const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest,
                                          const int8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_min_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int8_t* dest,
                                                              const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest,
                                          const int8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_max_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int8_t* dest,
                                                              const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest,
                                          const int8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int8_t* dest,
                                                               const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest,
                                           const int8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_or_reduce_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, int8_t* dest,
                                                             const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest,
                                         const int8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_and_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int8_t* dest,
                                                              const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest,
                                          const int8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int8_t* dest,
                                                              const int8_t* source, int nreduce);
__host__ int rocshmem_ctx_int8_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int8_t* dest,
                                          const int8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int16_t* dest,
                                                               const int16_t* source, int nreduce);
__host__ int rocshmem_ctx_int16_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest,
                                           const int16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_min_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int16_t* dest,
                                                               const int16_t* source, int nreduce);
__host__ int rocshmem_ctx_int16_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest,
                                           const int16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_max_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int16_t* dest,
                                                               const int16_t* source, int nreduce);
__host__ int rocshmem_ctx_int16_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest,
                                           const int16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int16_t* dest,
                                                                const int16_t* source, int nreduce);
__host__ int rocshmem_ctx_int16_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest,
                                            const int16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_or_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int16_t* dest,
                                                              const int16_t* source, int nreduce);
__host__ int rocshmem_ctx_int16_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest,
                                          const int16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_and_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int16_t* dest,
                                                               const int16_t* source, int nreduce);
__host__ int rocshmem_ctx_int16_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest,
                                           const int16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int16_t* dest,
                                                               const int16_t* source, int nreduce);
__host__ int rocshmem_ctx_int16_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest,
                                           const int16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int32_t* dest,
                                                               const int32_t* source, int nreduce);
__host__ int rocshmem_ctx_int32_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest,
                                           const int32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_min_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int32_t* dest,
                                                               const int32_t* source, int nreduce);
__host__ int rocshmem_ctx_int32_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest,
                                           const int32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_max_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int32_t* dest,
                                                               const int32_t* source, int nreduce);
__host__ int rocshmem_ctx_int32_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest,
                                           const int32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int32_t* dest,
                                                                const int32_t* source, int nreduce);
__host__ int rocshmem_ctx_int32_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest,
                                            const int32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_or_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int32_t* dest,
                                                              const int32_t* source, int nreduce);
__host__ int rocshmem_ctx_int32_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest,
                                          const int32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_and_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int32_t* dest,
                                                               const int32_t* source, int nreduce);
__host__ int rocshmem_ctx_int32_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest,
                                           const int32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int32_t* dest,
                                                               const int32_t* source, int nreduce);
__host__ int rocshmem_ctx_int32_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest,
                                           const int32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int64_t* dest,
                                                               const int64_t* source, int nreduce);
__host__ int rocshmem_ctx_int64_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest,
                                           const int64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_min_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int64_t* dest,
                                                               const int64_t* source, int nreduce);
__host__ int rocshmem_ctx_int64_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest,
                                           const int64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_max_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int64_t* dest,
                                                               const int64_t* source, int nreduce);
__host__ int rocshmem_ctx_int64_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest,
                                           const int64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int64_t* dest,
                                                                const int64_t* source, int nreduce);
__host__ int rocshmem_ctx_int64_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest,
                                            const int64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_or_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int64_t* dest,
                                                              const int64_t* source, int nreduce);
__host__ int rocshmem_ctx_int64_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest,
                                          const int64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_and_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int64_t* dest,
                                                               const int64_t* source, int nreduce);
__host__ int rocshmem_ctx_int64_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest,
                                           const int64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int64_t* dest,
                                                               const int64_t* source, int nreduce);
__host__ int rocshmem_ctx_int64_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest,
                                           const int64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint8_t* dest,
                                                               const uint8_t* source, int nreduce);
__host__ int rocshmem_ctx_uint8_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest,
                                           const uint8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_min_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint8_t* dest,
                                                               const uint8_t* source, int nreduce);
__host__ int rocshmem_ctx_uint8_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest,
                                           const uint8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_max_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint8_t* dest,
                                                               const uint8_t* source, int nreduce);
__host__ int rocshmem_ctx_uint8_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest,
                                           const uint8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, uint8_t* dest,
                                                                const uint8_t* source, int nreduce);
__host__ int rocshmem_ctx_uint8_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest,
                                            const uint8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_or_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, uint8_t* dest,
                                                              const uint8_t* source, int nreduce);
__host__ int rocshmem_ctx_uint8_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest,
                                          const uint8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_and_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint8_t* dest,
                                                               const uint8_t* source, int nreduce);
__host__ int rocshmem_ctx_uint8_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest,
                                           const uint8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint8_t* dest,
                                                               const uint8_t* source, int nreduce);
__host__ int rocshmem_ctx_uint8_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest,
                                           const uint8_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_sum_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__host__ int rocshmem_ctx_uint16_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint16_t* dest, const uint16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_min_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__host__ int rocshmem_ctx_uint16_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint16_t* dest, const uint16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_max_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__host__ int rocshmem_ctx_uint16_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint16_t* dest, const uint16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_prod_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__host__ int rocshmem_ctx_uint16_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                             uint16_t* dest, const uint16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_or_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint16_t* dest,
                                                               const uint16_t* source, int nreduce);
__host__ int rocshmem_ctx_uint16_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest,
                                           const uint16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_and_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__host__ int rocshmem_ctx_uint16_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint16_t* dest, const uint16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_xor_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__host__ int rocshmem_ctx_uint16_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint16_t* dest, const uint16_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_sum_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__host__ int rocshmem_ctx_uint32_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint32_t* dest, const uint32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_min_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__host__ int rocshmem_ctx_uint32_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint32_t* dest, const uint32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_max_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__host__ int rocshmem_ctx_uint32_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint32_t* dest, const uint32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_prod_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__host__ int rocshmem_ctx_uint32_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                             uint32_t* dest, const uint32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_or_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint32_t* dest,
                                                               const uint32_t* source, int nreduce);
__host__ int rocshmem_ctx_uint32_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest,
                                           const uint32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_and_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__host__ int rocshmem_ctx_uint32_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint32_t* dest, const uint32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_xor_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__host__ int rocshmem_ctx_uint32_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint32_t* dest, const uint32_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_sum_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__host__ int rocshmem_ctx_uint64_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint64_t* dest, const uint64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_min_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__host__ int rocshmem_ctx_uint64_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint64_t* dest, const uint64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_max_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__host__ int rocshmem_ctx_uint64_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint64_t* dest, const uint64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_prod_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__host__ int rocshmem_ctx_uint64_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                             uint64_t* dest, const uint64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_or_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, uint64_t* dest,
                                                               const uint64_t* source, int nreduce);
__host__ int rocshmem_ctx_uint64_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest,
                                           const uint64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_and_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__host__ int rocshmem_ctx_uint64_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint64_t* dest, const uint64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_xor_reduce_wg(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__host__ int rocshmem_ctx_uint64_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            uint64_t* dest, const uint64_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_size_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, size_t* dest,
                                                              const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest,
                                          const size_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_size_min_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, size_t* dest,
                                                              const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest,
                                          const size_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_size_max_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, size_t* dest,
                                                              const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest,
                                          const size_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_size_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, size_t* dest,
                                                               const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest,
                                           const size_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_size_or_reduce_wg(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, size_t* dest,
                                                             const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest,
                                         const size_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_size_and_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, size_t* dest,
                                                              const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest,
                                          const size_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_size_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, size_t* dest,
                                                              const size_t* source, int nreduce);
__host__ int rocshmem_ctx_size_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, size_t* dest,
                                          const size_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 ptrdiff_t* dest,
                                                                 const ptrdiff_t* source,
                                                                 int nreduce);
__host__ int rocshmem_ctx_ptrdiff_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                             ptrdiff_t* dest, const ptrdiff_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_min_reduce_wg(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 ptrdiff_t* dest,
                                                                 const ptrdiff_t* source,
                                                                 int nreduce);
__host__ int rocshmem_ctx_ptrdiff_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                             ptrdiff_t* dest, const ptrdiff_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_max_reduce_wg(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 ptrdiff_t* dest,
                                                                 const ptrdiff_t* source,
                                                                 int nreduce);
__host__ int rocshmem_ctx_ptrdiff_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                             ptrdiff_t* dest, const ptrdiff_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  ptrdiff_t* dest,
                                                                  const ptrdiff_t* source,
                                                                  int nreduce);
__host__ int rocshmem_ctx_ptrdiff_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              ptrdiff_t* dest, const ptrdiff_t* source,
                                              int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_or_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                ptrdiff_t* dest,
                                                                const ptrdiff_t* source,
                                                                int nreduce);
__host__ int rocshmem_ctx_ptrdiff_or_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                            ptrdiff_t* dest, const ptrdiff_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_and_reduce_wg(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 ptrdiff_t* dest,
                                                                 const ptrdiff_t* source,
                                                                 int nreduce);
__host__ int rocshmem_ctx_ptrdiff_and_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                             ptrdiff_t* dest, const ptrdiff_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_xor_reduce_wg(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 ptrdiff_t* dest,
                                                                 const ptrdiff_t* source,
                                                                 int nreduce);
__host__ int rocshmem_ctx_ptrdiff_xor_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                             ptrdiff_t* dest, const ptrdiff_t* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_float_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, float* dest,
                                                               const float* source, int nreduce);
__host__ int rocshmem_ctx_float_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest,
                                           const float* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_float_min_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, float* dest,
                                                               const float* source, int nreduce);
__host__ int rocshmem_ctx_float_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest,
                                           const float* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_float_max_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, float* dest,
                                                               const float* source, int nreduce);
__host__ int rocshmem_ctx_float_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest,
                                           const float* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_float_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, float* dest,
                                                                const float* source, int nreduce);
__host__ int rocshmem_ctx_float_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, float* dest,
                                            const float* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_double_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, double* dest,
                                                                const double* source, int nreduce);
__host__ int rocshmem_ctx_double_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest,
                                            const double* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_double_min_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, double* dest,
                                                                const double* source, int nreduce);
__host__ int rocshmem_ctx_double_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest,
                                            const double* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_double_max_reduce_wg(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, double* dest,
                                                                const double* source, int nreduce);
__host__ int rocshmem_ctx_double_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest,
                                            const double* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_double_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, double* dest,
                                                                 const double* source, int nreduce);
__host__ int rocshmem_ctx_double_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest,
                                             const double* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_half_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, __half* dest,
                                                              const __half* source, int nreduce);
__host__ int rocshmem_ctx_half_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest,
                                          const __half* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_half_min_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, __half* dest,
                                                              const __half* source, int nreduce);
__host__ int rocshmem_ctx_half_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest,
                                          const __half* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_half_max_reduce_wg(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, __half* dest,
                                                              const __half* source, int nreduce);
__host__ int rocshmem_ctx_half_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest,
                                          const __half* source, int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_half_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, __half* dest,
                                                               const __half* source, int nreduce);
__host__ int rocshmem_ctx_half_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team, __half* dest,
                                           const __half* source, int nreduce);

#if !(HIP_VERSION_MAJOR == 7 && (HIP_VERSION_MINOR == 16 || HIP_VERSION_MINOR == 17))
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_sum_reduce_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  __hip_bfloat16* dest,
                                                                  const __hip_bfloat16* source,
                                                                  int nreduce);
__host__ int rocshmem_ctx_bfloat16_sum_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              __hip_bfloat16* dest, const __hip_bfloat16* source,
                                              int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_min_reduce_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  __hip_bfloat16* dest,
                                                                  const __hip_bfloat16* source,
                                                                  int nreduce);
__host__ int rocshmem_ctx_bfloat16_min_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              __hip_bfloat16* dest, const __hip_bfloat16* source,
                                              int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_max_reduce_wg(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  __hip_bfloat16* dest,
                                                                  const __hip_bfloat16* source,
                                                                  int nreduce);
__host__ int rocshmem_ctx_bfloat16_max_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                              __hip_bfloat16* dest, const __hip_bfloat16* source,
                                              int nreduce);

__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_prod_reduce_wg(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   __hip_bfloat16* dest,
                                                                   const __hip_bfloat16* source,
                                                                   int nreduce);
__host__ int rocshmem_ctx_bfloat16_prod_reduce(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                               __hip_bfloat16* dest, const __hip_bfloat16* source,
                                               int nreduce);

#endif
/**
 * @name ROCSHMEM_CTX_REDUCE_WAVE
 * @brief Perform an allreduce between PEs in the active set. The caller
 * is blocked until the reduction completes.
 *
 * This function must be called as a wave-level collective.
 *
 * @param[in] ctx          The context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nreduce      Size of the buffer to participate in the reduction.
 *
 * @return int (Zero on successful local completion. Nonzero otherwise.)
 */
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, char* dest,
                                                                const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, char* dest,
                                                                const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, char* dest,
                                                                const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, char* dest,
                                                                 const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_or_reduce_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, char* dest,
                                                               const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, char* dest,
                                                                const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_char_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, char* dest,
                                                                const char* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 signed char* dest,
                                                                 const signed char* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 signed char* dest,
                                                                 const signed char* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 signed char* dest,
                                                                 const signed char* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  signed char* dest,
                                                                  const signed char* source,
                                                                  int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_or_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                signed char* dest,
                                                                const signed char* source,
                                                                int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 signed char* dest,
                                                                 const signed char* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_schar_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 signed char* dest,
                                                                 const signed char* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, short* dest,
                                                                 const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, short* dest,
                                                                 const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, short* dest,
                                                                 const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team, short* dest,
                                                                  const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_or_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, short* dest,
                                                                const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, short* dest,
                                                                 const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_short_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, short* dest,
                                                                 const short* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int* dest,
                                                               const int* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_min_reduce_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int* dest,
                                                               const int* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_max_reduce_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int* dest,
                                                               const int* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int* dest,
                                                                const int* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_or_reduce_wave(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, int* dest,
                                                              const int* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_and_reduce_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int* dest,
                                                               const int* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int* dest,
                                                               const int* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, long* dest,
                                                                const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, long* dest,
                                                                const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, long* dest,
                                                                const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, long* dest,
                                                                 const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_or_reduce_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, long* dest,
                                                               const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, long* dest,
                                                                const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_long_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, long* dest,
                                                                const long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                    rocshmem_team_t team,
                                                                    long long* dest,
                                                                    const long long* source,
                                                                    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                    rocshmem_team_t team,
                                                                    long long* dest,
                                                                    const long long* source,
                                                                    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                    rocshmem_team_t team,
                                                                    long long* dest,
                                                                    const long long* source,
                                                                    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                     rocshmem_team_t team,
                                                                     long long* dest,
                                                                     const long long* source,
                                                                     int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_or_reduce_wave(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   long long* dest,
                                                                   const long long* source,
                                                                   int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                    rocshmem_team_t team,
                                                                    long long* dest,
                                                                    const long long* source,
                                                                    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_longlong_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                    rocshmem_team_t team,
                                                                    long long* dest,
                                                                    const long long* source,
                                                                    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned char* dest,
                                                                 const unsigned char* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned char* dest,
                                                                 const unsigned char* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned char* dest,
                                                                 const unsigned char* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  unsigned char* dest,
                                                                  const unsigned char* source,
                                                                  int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_or_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned char* dest,
                                                                const unsigned char* source,
                                                                int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned char* dest,
                                                                 const unsigned char* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uchar_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned char* dest,
                                                                 const unsigned char* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  unsigned short* dest,
                                                                  const unsigned short* source,
                                                                  int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  unsigned short* dest,
                                                                  const unsigned short* source,
                                                                  int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  unsigned short* dest,
                                                                  const unsigned short* source,
                                                                  int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   unsigned short* dest,
                                                                   const unsigned short* source,
                                                                   int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_or_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned short* dest,
                                                                 const unsigned short* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  unsigned short* dest,
                                                                  const unsigned short* source,
                                                                  int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ushort_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  unsigned short* dest,
                                                                  const unsigned short* source,
                                                                  int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned int* dest,
                                                                const unsigned int* source,
                                                                int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned int* dest,
                                                                const unsigned int* source,
                                                                int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned int* dest,
                                                                const unsigned int* source,
                                                                int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned int* dest,
                                                                 const unsigned int* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_or_reduce_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned int* dest,
                                                               const unsigned int* source,
                                                               int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned int* dest,
                                                                const unsigned int* source,
                                                                int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned int* dest,
                                                                const unsigned int* source,
                                                                int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned long* dest,
                                                                 const unsigned long* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned long* dest,
                                                                 const unsigned long* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned long* dest,
                                                                 const unsigned long* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  unsigned long* dest,
                                                                  const unsigned long* source,
                                                                  int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_or_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned long* dest,
                                                                const unsigned long* source,
                                                                int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned long* dest,
                                                                 const unsigned long* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulong_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team,
                                                                 unsigned long* dest,
                                                                 const unsigned long* source,
                                                                 int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_sum_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_min_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_max_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_prod_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_or_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_and_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ulonglong_xor_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, unsigned long long* dest,
    const unsigned long long* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int8_t* dest,
                                                                const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int8_t* dest,
                                                                const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int8_t* dest,
                                                                const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, int8_t* dest,
                                                                 const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_or_reduce_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, int8_t* dest,
                                                               const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int8_t* dest,
                                                                const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int8_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int8_t* dest,
                                                                const int8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_sum_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_min_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_max_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_prod_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_or_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int16_t* dest,
                                                                const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_and_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int16_xor_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int16_t* dest, const int16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_sum_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_min_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_max_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_prod_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_or_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int32_t* dest,
                                                                const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_and_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int32_xor_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int32_t* dest, const int32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_sum_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_min_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_max_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_prod_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_or_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, int64_t* dest,
                                                                const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_and_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_int64_xor_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, int64_t* dest, const int64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_sum_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_min_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_max_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_prod_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_or_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, uint8_t* dest,
                                                                const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_and_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint8_xor_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint8_t* dest, const uint8_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_sum_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_min_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_max_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_prod_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_or_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_and_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint16_xor_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint16_t* dest, const uint16_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_sum_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_min_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_max_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_prod_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_or_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_and_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint32_xor_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint32_t* dest, const uint32_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_sum_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_min_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_max_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_prod_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_or_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_and_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_uint64_xor_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, uint64_t* dest, const uint64_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, size_t* dest,
                                                                const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, size_t* dest,
                                                                const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, size_t* dest,
                                                                const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, size_t* dest,
                                                                 const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_or_reduce_wave(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team, size_t* dest,
                                                               const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, size_t* dest,
                                                                const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_size_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, size_t* dest,
                                                                const size_t* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   ptrdiff_t* dest,
                                                                   const ptrdiff_t* source,
                                                                   int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   ptrdiff_t* dest,
                                                                   const ptrdiff_t* source,
                                                                   int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   ptrdiff_t* dest,
                                                                   const ptrdiff_t* source,
                                                                   int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                    rocshmem_team_t team,
                                                                    ptrdiff_t* dest,
                                                                    const ptrdiff_t* source,
                                                                    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_or_reduce_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team,
                                                                  ptrdiff_t* dest,
                                                                  const ptrdiff_t* source,
                                                                  int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_and_reduce_wave(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   ptrdiff_t* dest,
                                                                   const ptrdiff_t* source,
                                                                   int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_xor_reduce_wave(rocshmem_ctx_t ctx,
                                                                   rocshmem_team_t team,
                                                                   ptrdiff_t* dest,
                                                                   const ptrdiff_t* source,
                                                                   int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, float* dest,
                                                                 const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, float* dest,
                                                                 const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, float* dest,
                                                                 const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_float_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                  rocshmem_team_t team, float* dest,
                                                                  const float* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_sum_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_min_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_max_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_double_prod_reduce_wave(
    rocshmem_ctx_t ctx, rocshmem_team_t team, double* dest, const double* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, __half* dest,
                                                                const __half* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, __half* dest,
                                                                const __half* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team, __half* dest,
                                                                const __half* source, int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_half_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                 rocshmem_team_t team, __half* dest,
                                                                 const __half* source, int nreduce);
#if !(HIP_VERSION_MAJOR == 7 && (HIP_VERSION_MINOR == 16 || HIP_VERSION_MINOR == 17))
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_sum_reduce_wave(rocshmem_ctx_t ctx,
                                                                    rocshmem_team_t team,
                                                                    __hip_bfloat16* dest,
                                                                    const __hip_bfloat16* source,
                                                                    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_min_reduce_wave(rocshmem_ctx_t ctx,
                                                                    rocshmem_team_t team,
                                                                    __hip_bfloat16* dest,
                                                                    const __hip_bfloat16* source,
                                                                    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_max_reduce_wave(rocshmem_ctx_t ctx,
                                                                    rocshmem_team_t team,
                                                                    __hip_bfloat16* dest,
                                                                    const __hip_bfloat16* source,
                                                                    int nreduce);
__device__ ATTR_NO_INLINE int rocshmem_ctx_bfloat16_prod_reduce_wave(rocshmem_ctx_t ctx,
                                                                     rocshmem_team_t team,
                                                                     __hip_bfloat16* dest,
                                                                     const __hip_bfloat16* source,
                                                                     int nreduce);
#endif

/**
 * @brief kernel for performing a barrier synchronization.
 * Caller enqueues the kernel on given stream
 */
__global__ ATTR_NO_INLINE void rocshmem_barrier_all_kernel();

/**
 * @brief kernel for performing a team-scoped barrier synchronization.
 * Caller enqueues the kernel on given stream.
 *
 * @param[in] team  The team participating in the barrier.
 */
__global__ ATTR_NO_INLINE void rocshmem_barrier_kernel(rocshmem_team_t team);

/**
 * @brief kernel for performing a sync_all operation.
 * Caller enqueues the kernel on given stream
 */
__global__ ATTR_NO_INLINE void rocshmem_sync_all_kernel();

/**
 * @brief kernel for performing a team-scoped sync operation.
 * Caller enqueues the kernel on given stream.
 *
 * @param[in] team  The team participating in the sync.
 */
__global__ ATTR_NO_INLINE void rocshmem_team_sync_kernel(rocshmem_team_t team);

/**
 * @brief kernel for performing an alltoall collective operation.
 * Caller enqueues the kernel on given stream
 *
 * @param[in] team    The team participating in the collective.
 * @param[in] dest    Destination address. Must be an address on the symmetric
 *                    heap.
 * @param[in] source  Source address. Must be an address on the symmetric heap.
 * @param[in] size    Number of bytes to transfer per pair of PEs.
 */
__global__ ATTR_NO_INLINE void rocshmem_alltoallmem_kernel(rocshmem_team_t team, void* dest,
                                                           const void* source, size_t size);

/**
 * @brief kernel for performing a reduce on stream operation.
 *
 * @param[in] team     The team participating in the collective.
 * @param[in] dest     Destination address. Must be an address on the symmetric
 *                     heap.
 * @param[in] source   Source address. Must be an address on the symmetric heap.
 * @param[in] nreduce  Number of elements to reduce.
 */
template <typename T, ROCSHMEM_OP Op>
__global__ ATTR_NO_INLINE void rocshmem_reduce_on_stream_kernel(rocshmem_team_t team, T* dest,
                                                                const T* source, int nreduce);

/**
 * @brief kernel for performing a broadcast collective operation.
 * Caller enqueues the kernel on given stream
 *
 * @param[in] team    The team participating in the collective.
 * @param[in] dest    Destination address. Must be an address on the symmetric
 *                    heap.
 * @param[in] source  Source address. Must be an address on the symmetric heap.
 * @param[in] nelems  Number of bytes to broadcast.
 * @param[in] pe_root Root PE (relative to team) from which to broadcast.
 */
__global__ ATTR_NO_INLINE void rocshmem_broadcastmem_kernel(rocshmem_team_t team, void* dest,
                                                            const void* source, size_t nelems,
                                                            int pe_root);

/**
 * @brief perform a collective barrier between all PEs in the system.
 * The caller is blocked until the barrier is resolved.
 *
 * This function must be invoked by a single thread within the PE.
 */
__device__ ATTR_NO_INLINE void rocshmem_barrier_all();

/**
 * @brief perform a collective barrier between all PEs in the system.
 * The caller is blocked until the barrier is resolved.
 *
 * This function must be called as a wave-front collective.
 */
__device__ ATTR_NO_INLINE void rocshmem_barrier_all_wave();

/**
 * @brief perform a collective barrier between all PEs in the system.
 * The caller is blocked until the barrier is resolved.
 *
 * This function must be called as a work-group collective.
 */
__device__ ATTR_NO_INLINE void rocshmem_barrier_all_wg();

/**
 * @brief perform a collective barrier between all PEs in the team.
 * The caller is blocked until the barrier is resolved.
 *
 * This function must be invoked by a single thread within the PE.
 *
 * @param[in] ctx    Context with which to perform this collective.
 *
 * @param[in] team The team on which to perform barrier synchronization
 */
__device__ void rocshmem_ctx_barrier(rocshmem_ctx_t ctx, rocshmem_team_t team);

/**
 * @brief perform a collective barrier between all PEs in the team.
 * The caller is blocked until the barrier is resolved.
 *
 * This function must be called as a wave-front collective.
 *
 * @param[in] ctx    Context with which to perform this collective.
 *
 * @param[in] team The team on which to perform barrier synchronization
 */
__device__ void rocshmem_ctx_barrier_wave(rocshmem_ctx_t ctx, rocshmem_team_t team);

/**
 * @brief perform a collective barrier between all PEs in the team.
 * The caller is blocked until the barrier is resolved.
 *
 * This function must be called as a work-group collective.
 *
 * @param[in] ctx    Context with which to perform this collective.
 *
 * @param[in] team The team on which to perform barrier synchronization
 */
__device__ void rocshmem_ctx_barrier_wg(rocshmem_ctx_t ctx, rocshmem_team_t team);

/**
 * @brief perform a collective barrier between all PEs in the team world.
 * The caller is blocked until the barrier is resolved.
 *
 * This function must be invoked by a single thread within the PE.
 */
__device__ void rocshmem_barrier();

/**
 * @brief perform a collective barrier between all PEs in the team world.
 * The caller is blocked until the barrier is resolved.
 *
 * This function must be called as a wave-front collective.
 */
__device__ void rocshmem_barrier_wave();

/**
 * @brief perform a collective barrier between all PEs in the team world.
 * The caller is blocked until the barrier is resolved.
 *
 * This function must be called as a work-group collective.
 */
__device__ void rocshmem_barrier_wg();

/**
 * @brief registers the arrival of a PE at a barrier.
 * The caller is blocked until the synchronization is resolved.
 *
 * In contrast with the shmem_barrier_all routine, shmem_sync_all only ensures
 * completion and visibility of previously issued memory stores and does not
 * ensure completion of remote memory updates issued via OpenSHMEM routines.
 *
 * This function must be invoked by a single thread within the PE.
 */
__device__ ATTR_NO_INLINE void rocshmem_sync_all();

/**
 * @brief registers the arrival of a PE at a barrier.
 * The caller is blocked until the synchronization is resolved.
 *
 * In contrast with the shmem_barrier_all routine, shmem_sync_all only ensures
 * completion and visibility of previously issued memory stores and does not
 * ensure completion of remote memory updates issued via OpenSHMEM routines.
 *
 * This function must be called as a wave-front collective.
 */
__device__ ATTR_NO_INLINE void rocshmem_sync_all_wave();

/**
 * @brief registers the arrival of a PE at a barrier.
 * The caller is blocked until the synchronization is resolved.
 *
 * In contrast with the shmem_barrier_all routine, shmem_sync_all only ensures
 * completion and visibility of previously issued memory stores and does not
 * ensure completion of remote memory updates issued via OpenSHMEM routines.
 *
 * This function must be called as a work-group collective.
 */
__device__ ATTR_NO_INLINE void rocshmem_sync_all_wg();

/**
 * @brief registers the arrival of a PE at a barrier.
 * The caller is blocked until the synchronization is resolved.
 *
 * In contrast with the shmem_barrier_all routine, shmem_team_sync only ensures
 * completion and visibility of previously issued memory stores and does not
 * ensure completion of remote memory updates issued via OpenSHMEM routines.
 *
 * This function must be invoked by a single thread within the PE.
 *
 * @param[in] ctx    Context with which to perform this collective.
 * @param[in] team  Handle of the team being synchronized
 */
__device__ ATTR_NO_INLINE void rocshmem_ctx_sync(rocshmem_ctx_t ctx, rocshmem_team_t team);

/**
 * @brief registers the arrival of a PE at a barrier.
 * The caller is blocked until the synchronization is resolved.
 *
 * In contrast with the shmem_barrier_all routine, shmem_team_sync only ensures
 * completion and visibility of previously issued memory stores and does not
 * ensure completion of remote memory updates issued via OpenSHMEM routines.
 *
 * This function must be called as a wave-front collective.
 *
 * @param[in] ctx    Context with which to perform this collective.
 * @param[in] team  Handle of the team being synchronized
 */
__device__ ATTR_NO_INLINE void rocshmem_ctx_sync_wave(rocshmem_ctx_t ctx, rocshmem_team_t team);

/**
 * @brief registers the arrival of a PE at a barrier.
 * The caller is blocked until the synchronization is resolved.
 *
 * In contrast with the shmem_barrier_all routine, shmem_team_sync only ensures
 * completion and visibility of previously issued memory stores and does not
 * ensure completion of remote memory updates issued via OpenSHMEM routines.
 *
 * This function must be called as a work-group collective.
 *
 * @param[in] ctx    Context with which to perform this collective.
 * @param[in] team  Handle of the team being synchronized
 */
__device__ ATTR_NO_INLINE void rocshmem_ctx_sync_wg(rocshmem_ctx_t ctx, rocshmem_team_t team);

/**
 * @name ROCSHMEM_REDUCE_ON_STREAM
 * @brief Performs a reduction across all PEs in a team on the specified HIP
 *        stream.
 *
 * @param[in] ctx          The ROCSHMEM context associated with this operation.
 * @param[in] team         The team participating in the collective.
 * @param[in] dest         Destination address. Must be an address on the
 *                         symmetric heap.
 * @param[in] source       Source address. Must be an address on the symmetric
 *                         heap.
 * @param[in] nreduce      Size of the buffer to participate in the reduction.
 * @param[in] stream       HIP stream on which the reduction is issued.
 *
 * @return int (Zero on successful local completion. Nonzero otherwise.)
 */
ATTR_NO_INLINE int rocshmem_ctx_char_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          char* dest, const char* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_char_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          char* dest, const char* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_char_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          char* dest, const char* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_char_prod_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           char* dest, const char* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_char_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                         char* dest, const char* source,
                                                         int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_char_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          char* dest, const char* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_char_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          char* dest, const char* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_schar_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           signed char* dest,
                                                           const signed char* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_schar_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           signed char* dest,
                                                           const signed char* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_schar_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           signed char* dest,
                                                           const signed char* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_schar_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, signed char* dest,
                                                            const signed char* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_schar_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          signed char* dest,
                                                          const signed char* source, int nreduce,
                                                          hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_schar_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           signed char* dest,
                                                           const signed char* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_schar_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           signed char* dest,
                                                           const signed char* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_short_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           short* dest, const short* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_short_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           short* dest, const short* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_short_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           short* dest, const short* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_short_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, short* dest,
                                                            const short* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_short_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          short* dest, const short* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_short_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           short* dest, const short* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_short_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           short* dest, const short* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                         int* dest, const int* source, int nreduce,
                                                         hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                         int* dest, const int* source, int nreduce,
                                                         hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                         int* dest, const int* source, int nreduce,
                                                         hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int_prod_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          int* dest, const int* source, int nreduce,
                                                          hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                        int* dest, const int* source, int nreduce,
                                                        hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                         int* dest, const int* source, int nreduce,
                                                         hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                         int* dest, const int* source, int nreduce,
                                                         hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_long_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          long* dest, const long* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_long_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          long* dest, const long* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_long_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          long* dest, const long* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_long_prod_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           long* dest, const long* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_long_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                         long* dest, const long* source,
                                                         int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_long_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          long* dest, const long* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_long_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          long* dest, const long* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_longlong_sum_reduce_on_stream(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long long* dest,
                                                              const long long* source, int nreduce,
                                                              hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_longlong_min_reduce_on_stream(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long long* dest,
                                                              const long long* source, int nreduce,
                                                              hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_longlong_max_reduce_on_stream(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long long* dest,
                                                              const long long* source, int nreduce,
                                                              hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_longlong_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               long long* dest,
                                                               const long long* source, int nreduce,
                                                               hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_longlong_or_reduce_on_stream(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, long long* dest,
                                                             const long long* source, int nreduce,
                                                             hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_longlong_and_reduce_on_stream(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long long* dest,
                                                              const long long* source, int nreduce,
                                                              hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_longlong_xor_reduce_on_stream(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, long long* dest,
                                                              const long long* source, int nreduce,
                                                              hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uchar_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned char* dest,
                                                           const unsigned char* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uchar_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned char* dest,
                                                           const unsigned char* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uchar_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned char* dest,
                                                           const unsigned char* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uchar_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team,
                                                            unsigned char* dest,
                                                            const unsigned char* source,
                                                            int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uchar_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          unsigned char* dest,
                                                          const unsigned char* source, int nreduce,
                                                          hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uchar_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned char* dest,
                                                           const unsigned char* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uchar_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned char* dest,
                                                           const unsigned char* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ushort_sum_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team,
                                                            unsigned short* dest,
                                                            const unsigned short* source,
                                                            int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ushort_min_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team,
                                                            unsigned short* dest,
                                                            const unsigned short* source,
                                                            int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ushort_max_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team,
                                                            unsigned short* dest,
                                                            const unsigned short* source,
                                                            int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ushort_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team,
                                                             unsigned short* dest,
                                                             const unsigned short* source,
                                                             int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ushort_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned short* dest,
                                                           const unsigned short* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ushort_and_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team,
                                                            unsigned short* dest,
                                                            const unsigned short* source,
                                                            int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ushort_xor_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team,
                                                            unsigned short* dest,
                                                            const unsigned short* source,
                                                            int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          unsigned int* dest,
                                                          const unsigned int* source, int nreduce,
                                                          hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          unsigned int* dest,
                                                          const unsigned int* source, int nreduce,
                                                          hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          unsigned int* dest,
                                                          const unsigned int* source, int nreduce,
                                                          hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint_prod_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned int* dest,
                                                           const unsigned int* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                         unsigned int* dest,
                                                         const unsigned int* source, int nreduce,
                                                         hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          unsigned int* dest,
                                                          const unsigned int* source, int nreduce,
                                                          hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          unsigned int* dest,
                                                          const unsigned int* source, int nreduce,
                                                          hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulong_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned long* dest,
                                                           const unsigned long* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulong_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned long* dest,
                                                           const unsigned long* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulong_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned long* dest,
                                                           const unsigned long* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulong_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team,
                                                            unsigned long* dest,
                                                            const unsigned long* source,
                                                            int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulong_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          unsigned long* dest,
                                                          const unsigned long* source, int nreduce,
                                                          hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulong_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned long* dest,
                                                           const unsigned long* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulong_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           unsigned long* dest,
                                                           const unsigned long* source, int nreduce,
                                                           hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulonglong_sum_reduce_on_stream(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long long* dest,
                                                               const unsigned long long* source,
                                                               int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulonglong_min_reduce_on_stream(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long long* dest,
                                                               const unsigned long long* source,
                                                               int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulonglong_max_reduce_on_stream(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long long* dest,
                                                               const unsigned long long* source,
                                                               int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulonglong_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                                rocshmem_team_t team,
                                                                unsigned long long* dest,
                                                                const unsigned long long* source,
                                                                int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulonglong_or_reduce_on_stream(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              unsigned long long* dest,
                                                              const unsigned long long* source,
                                                              int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulonglong_and_reduce_on_stream(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long long* dest,
                                                               const unsigned long long* source,
                                                               int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ulonglong_xor_reduce_on_stream(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               unsigned long long* dest,
                                                               const unsigned long long* source,
                                                               int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int8_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          int8_t* dest, const int8_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int8_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          int8_t* dest, const int8_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int8_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          int8_t* dest, const int8_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int8_prod_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int8_t* dest, const int8_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int8_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                         int8_t* dest, const int8_t* source,
                                                         int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int8_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          int8_t* dest, const int8_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int8_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          int8_t* dest, const int8_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int16_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int16_t* dest, const int16_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int16_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int16_t* dest, const int16_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int16_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int16_t* dest, const int16_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int16_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, int16_t* dest,
                                                            const int16_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int16_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          int16_t* dest, const int16_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int16_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int16_t* dest, const int16_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int16_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int16_t* dest, const int16_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int32_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int32_t* dest, const int32_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int32_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int32_t* dest, const int32_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int32_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int32_t* dest, const int32_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int32_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, int32_t* dest,
                                                            const int32_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int32_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          int32_t* dest, const int32_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int32_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int32_t* dest, const int32_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int32_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int32_t* dest, const int32_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int64_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int64_t* dest, const int64_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int64_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int64_t* dest, const int64_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int64_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int64_t* dest, const int64_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int64_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, int64_t* dest,
                                                            const int64_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int64_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          int64_t* dest, const int64_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int64_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int64_t* dest, const int64_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_int64_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           int64_t* dest, const int64_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint8_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           uint8_t* dest, const uint8_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint8_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           uint8_t* dest, const uint8_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint8_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           uint8_t* dest, const uint8_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint8_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint8_t* dest,
                                                            const uint8_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint8_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          uint8_t* dest, const uint8_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint8_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           uint8_t* dest, const uint8_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint8_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           uint8_t* dest, const uint8_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint16_sum_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint16_t* dest,
                                                            const uint16_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint16_min_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint16_t* dest,
                                                            const uint16_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint16_max_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint16_t* dest,
                                                            const uint16_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint16_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, uint16_t* dest,
                                                             const uint16_t* source, int nreduce,
                                                             hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint16_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           uint16_t* dest, const uint16_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint16_and_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint16_t* dest,
                                                            const uint16_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint16_xor_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint16_t* dest,
                                                            const uint16_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint32_sum_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint32_t* dest,
                                                            const uint32_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint32_min_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint32_t* dest,
                                                            const uint32_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint32_max_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint32_t* dest,
                                                            const uint32_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint32_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, uint32_t* dest,
                                                             const uint32_t* source, int nreduce,
                                                             hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint32_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           uint32_t* dest, const uint32_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint32_and_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint32_t* dest,
                                                            const uint32_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint32_xor_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint32_t* dest,
                                                            const uint32_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint64_sum_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint64_t* dest,
                                                            const uint64_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint64_min_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint64_t* dest,
                                                            const uint64_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint64_max_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint64_t* dest,
                                                            const uint64_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint64_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, uint64_t* dest,
                                                             const uint64_t* source, int nreduce,
                                                             hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint64_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           uint64_t* dest, const uint64_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint64_and_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint64_t* dest,
                                                            const uint64_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_uint64_xor_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, uint64_t* dest,
                                                            const uint64_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_size_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          size_t* dest, const size_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_size_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          size_t* dest, const size_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_size_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          size_t* dest, const size_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_size_prod_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           size_t* dest, const size_t* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_size_or_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                         size_t* dest, const size_t* source,
                                                         int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_size_and_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          size_t* dest, const size_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_size_xor_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          size_t* dest, const size_t* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_sum_reduce_on_stream(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, ptrdiff_t* dest,
                                                             const ptrdiff_t* source, int nreduce,
                                                             hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_min_reduce_on_stream(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, ptrdiff_t* dest,
                                                             const ptrdiff_t* source, int nreduce,
                                                             hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_max_reduce_on_stream(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, ptrdiff_t* dest,
                                                             const ptrdiff_t* source, int nreduce,
                                                             hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team, ptrdiff_t* dest,
                                                              const ptrdiff_t* source, int nreduce,
                                                              hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_or_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, ptrdiff_t* dest,
                                                            const ptrdiff_t* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_and_reduce_on_stream(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, ptrdiff_t* dest,
                                                             const ptrdiff_t* source, int nreduce,
                                                             hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_ptrdiff_xor_reduce_on_stream(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, ptrdiff_t* dest,
                                                             const ptrdiff_t* source, int nreduce,
                                                             hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_float_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           float* dest, const float* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_float_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           float* dest, const float* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_float_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           float* dest, const float* source,
                                                           int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_float_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, float* dest,
                                                            const float* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_double_sum_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, double* dest,
                                                            const double* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_double_min_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, double* dest,
                                                            const double* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_double_max_reduce_on_stream(rocshmem_ctx_t ctx,
                                                            rocshmem_team_t team, double* dest,
                                                            const double* source, int nreduce,
                                                            hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_double_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                             rocshmem_team_t team, double* dest,
                                                             const double* source, int nreduce,
                                                             hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_half_sum_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          __half* dest, const __half* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_half_min_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          __half* dest, const __half* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_half_max_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                          __half* dest, const __half* source,
                                                          int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_half_prod_reduce_on_stream(rocshmem_ctx_t ctx, rocshmem_team_t team,
                                                           __half* dest, const __half* source,
                                                           int nreduce, hipStream_t stream);

#if !(HIP_VERSION_MAJOR == 7 && (HIP_VERSION_MINOR == 16 || HIP_VERSION_MINOR == 17))
ATTR_NO_INLINE int rocshmem_ctx_bfloat16_sum_reduce_on_stream(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              __hip_bfloat16* dest,
                                                              const __hip_bfloat16* source,
                                                              int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_bfloat16_min_reduce_on_stream(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              __hip_bfloat16* dest,
                                                              const __hip_bfloat16* source,
                                                              int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_bfloat16_max_reduce_on_stream(rocshmem_ctx_t ctx,
                                                              rocshmem_team_t team,
                                                              __hip_bfloat16* dest,
                                                              const __hip_bfloat16* source,
                                                              int nreduce, hipStream_t stream);

ATTR_NO_INLINE int rocshmem_ctx_bfloat16_prod_reduce_on_stream(rocshmem_ctx_t ctx,
                                                               rocshmem_team_t team,
                                                               __hip_bfloat16* dest,
                                                               const __hip_bfloat16* source,
                                                               int nreduce, hipStream_t stream);

#endif
}  // namespace rocshmem

#endif  // LIBRARY_INCLUDE_ROCSHMEM_COLL_HPP
