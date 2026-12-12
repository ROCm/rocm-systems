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

#ifndef LIBRARY_SRC_ROCSHMEM_CALC_HPP_
#define LIBRARY_SRC_ROCSHMEM_CALC_HPP_

namespace rocshmem {

// clang-format off
NOWARN(-Wunused-parameter,
template <ROCSHMEM_OP Op>
struct OpWrap {
  template <typename T>
  __device__ static void Calc(T *src, T *dst, int i) {
    static_assert(true, "Unimplemented ipc collective.");
  }
};
)
// clang-format on

/******************************************************************************
 ************************** TEMPLATE SPECIALIZATIONS **************************
 *****************************************************************************/
template <>
struct OpWrap<ROCSHMEM_SUM> {
  template <typename T>
  __device__ static void Calc(T *src, T *dst, int i) {
    dst[i] += src[i];
  }
};

template <>
struct OpWrap<ROCSHMEM_MAX> {
  template <typename T>
  __device__ static void Calc(T *src, T *dst, int i) {
    dst[i] = max(dst[i], src[i]);
  }
};

template <>
struct OpWrap<ROCSHMEM_MIN> {
  template <typename T>
  __device__ static void Calc(T *src, T *dst, int i) {
    dst[i] = min(dst[i], src[i]);
  }
};

template <>
struct OpWrap<ROCSHMEM_PROD> {
  template <typename T>
  __device__ static void Calc(T *src, T *dst, int i) {
    dst[i] *= src[i];
  }
};

template <>
struct OpWrap<ROCSHMEM_AND> {
  template <typename T>
  __device__ static void Calc(T *src, T *dst, int i) {
    dst[i] &= src[i];
  }
};

template <>
struct OpWrap<ROCSHMEM_OR> {
  template <typename T>
  __device__ static void Calc(T *src, T *dst, int i) {
    dst[i] |= src[i];
  }
};

template <>
struct OpWrap<ROCSHMEM_XOR> {
  template <typename T>
  __device__ static void Calc(T *src, T *dst, int i) {
    dst[i] ^= src[i];
  }
};

/******************************************************************************
 ************************** VECTORIZED REDUCE HELPERS *************************
 * Modeled on the RCCL LSA allreduce (lsaReduceVec / lsaColumnResolve):
 *  - move 16 bytes (uint4) per thread per access instead of one element;
 *  - double-buffer the per-PE loads so the next PE's load is in flight while
 *    the current PE's contribution is being combined;
 *  - resolve every PE's buffer as base + k * stride once, outside the loop.
 * The vector path needs every pointer (and the per-PE stride) 16B aligned;
 * otherwise the same loop runs element by element.
 *****************************************************************************/

template <typename T>
inline constexpr bool kReduceVecOk =
    sizeof(T) <= sizeof(uint4) && sizeof(uint4) % sizeof(T) == 0;

template <typename T>
inline constexpr int kReduceVecElems =
    kReduceVecOk<T> ? static_cast<int>(sizeof(uint4) / sizeof(T)) : 1;

__device__ __forceinline__ bool reduce_vec_aligned(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & (sizeof(uint4) - 1)) == 0;
}

// Combine val into acc element-wise, treating each uint4 as
// kReduceVecElems<T> values of T.
template <typename T, ROCSHMEM_OP Op>
__device__ __forceinline__ uint4 reduce_vec_calc(uint4 acc, uint4 val) {
  T a[kReduceVecElems<T>];
  T v[kReduceVecElems<T>];
  __builtin_memcpy(a, &acc, sizeof(uint4));
  __builtin_memcpy(v, &val, sizeof(uint4));
#pragma unroll
  for (int k = 0; k < kReduceVecElems<T>; k++) {
    OpWrap<Op>::Calc(v, a, k);
  }
  __builtin_memcpy(&acc, a, sizeof(uint4));
  return acc;
}

// dst[i] = dst[i] Op src[i] for i in [0, size), threads tid, tid+nthreads, ...
template <typename T, ROCSHMEM_OP Op>
__device__ __forceinline__ void reduce_vec_into(T *src, T *dst, int size,
                                                int tid, int nthreads) {
  int done = 0;
  if constexpr (kReduceVecOk<T>) {
    if (reduce_vec_aligned(src) && reduce_vec_aligned(dst)) {
      constexpr int VEC = kReduceVecElems<T>;
      const int nvec = size / VEC;
      const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
      uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
      for (int v = tid; v < nvec; v += nthreads) {
        dst4[v] = reduce_vec_calc<T, Op>(dst4[v], src4[v]);
      }
      done = nvec * VEC;
    }
  }
  for (int i = done + tid; i < size; i += nthreads) {
    OpWrap<Op>::Calc(src, dst, i);
  }
}

// dst[i] = src[i] for i in [0, size), threads tid, tid+nthreads, ...
template <typename T>
__device__ __forceinline__ void copy_vec(T *dst, const T *src, int size,
                                         int tid, int nthreads) {
  int done = 0;
  if constexpr (kReduceVecOk<T>) {
    if (reduce_vec_aligned(src) && reduce_vec_aligned(dst)) {
      constexpr int VEC = kReduceVecElems<T>;
      const int nvec = size / VEC;
      const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
      uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
      for (int v = tid; v < nvec; v += nthreads) {
        dst4[v] = src4[v];
      }
      done = nvec * VEC;
    }
  }
  for (int i = done + tid; i < size; i += nthreads) {
    dst[i] = src[i];
  }
}

// Contributions of every PE in a team, resolved once: PE k's buffer is
// base + k * stride (elements), except this PE (k == self), whose
// contribution is read from self_src. Mirrors RCCL's LsaColumn.
template <typename T>
struct ReduceSlots {
  const T *base;
  size_t stride;
  const T *self_src;
  int self;
  int n;

  __device__ __forceinline__ const T *pe(int k) const {
    return (k == self) ? self_src : base + static_cast<size_t>(k) * stride;
  }
};

// dst[i] = slot(0)[i] Op slot(1)[i] Op ... Op slot(n-1)[i].
// Always combines in team order 0..n-1, so every PE produces the same bits.
template <typename T, ROCSHMEM_OP Op>
__device__ __forceinline__ void reduce_slots(const ReduceSlots<T> &slots,
                                             T *dst, int size, int tid,
                                             int nthreads) {
  const int n = slots.n;
  int done = 0;
  if constexpr (kReduceVecOk<T>) {
    if (reduce_vec_aligned(dst) && reduce_vec_aligned(slots.self_src) &&
        reduce_vec_aligned(slots.base) &&
        (slots.stride * sizeof(T)) % sizeof(uint4) == 0) {
      constexpr int VEC = kReduceVecElems<T>;
      const int nvec = size / VEC;
      uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
      for (int v = tid; v < nvec; v += nthreads) {
        uint4 bufs[2];
        bufs[0] = reinterpret_cast<const uint4 *>(slots.pe(0))[v];
        uint4 acc = bufs[0];
        if (n > 1) {
          bufs[1] = reinterpret_cast<const uint4 *>(slots.pe(1))[v];
#pragma unroll 8
          for (int k = 1; k < n - 1; k++) {
            // Issue PE k+1's load before combining PE k.
            bufs[(k + 1) & 1] =
                reinterpret_cast<const uint4 *>(slots.pe(k + 1))[v];
            acc = reduce_vec_calc<T, Op>(acc, bufs[k & 1]);
          }
          acc = reduce_vec_calc<T, Op>(acc, bufs[(n - 1) & 1]);
        }
        dst4[v] = acc;
      }
      done = nvec * VEC;
    }
  }
  for (int i = done + tid; i < size; i += nthreads) {
    T acc = slots.pe(0)[i];
    for (int k = 1; k < n; k++) {
      T val = slots.pe(k)[i];
      OpWrap<Op>::Calc(&val, &acc, 0);
    }
    dst[i] = acc;
  }
}

}
#endif // LIBRARY_SRC_ROCSHMEM_CALC_HPP_
