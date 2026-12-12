/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
*/

/**
 * @file reduceOpPerf.h
 *
 * Throughput benchmark for the FP8 reduction paths a collective would use.
 *
 * Each variant implements the same logical operation — upcast two FP8 operands,
 * add, downcast back to FP8 — using a different hardware path, so the timings
 * are directly comparable per element.
 *
 * The data stays in registers and the inner loop runs 4 independent chains, so
 * this measures ALU throughput of the conversion path, not memory bandwidth and
 * not single-chain latency.
 */

#ifndef REDUCE_OP_PERF_H_
#define REDUCE_OP_PERF_H_

#include <stdint.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>

typedef float float2_t __attribute__((ext_vector_type(2)));
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef short shortx2_t __attribute__((ext_vector_type(2)));

// Independent chains per thread, enough to keep the conversion pipe busy.
#define REDUCE_OP_ILP_WAYS 4

__device__ inline uint32_t ropShortx2ToU32(shortx2_t v) {
  union {
    shortx2_t s;
    uint32_t u32;
  } u{v};
  return u.u32;
}

__device__ inline half2_t ropU32ToHalf2(uint32_t v) {
  union {
    uint32_t u32;
    half2_t h;
  } u{v};
  return u.h;
}

// ---------------------------------------------------------------------------
// Variants. Each exposes:
//   available() - is the path usable on this offload target
//   step(acc, src) - one reduce op over the packed FP8 lanes of acc and src
// ---------------------------------------------------------------------------

// e4m3 via f32: cvt_pk_f32_fp8 -> add -> cvt_pk_fp8_f32. 4 elements per step.
struct OpF32Pk2E4m3 {
#if __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8) && \
    __has_builtin(__builtin_amdgcn_cvt_pk_fp8_f32)
  static __device__ bool available() {
    return __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_pk_f32_fp8) &&
           __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_pk_fp8_f32);
  }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    float2_t alo = __builtin_amdgcn_cvt_pk_f32_fp8(acc, false);
    float2_t ahi = __builtin_amdgcn_cvt_pk_f32_fp8(acc, true);
    float2_t slo = __builtin_amdgcn_cvt_pk_f32_fp8(src, false);
    float2_t shi = __builtin_amdgcn_cvt_pk_f32_fp8(src, true);
    float2_t rlo = alo + slo;
    float2_t rhi = ahi + shi;
    uint32_t out = 0;
    out = __builtin_amdgcn_cvt_pk_fp8_f32(rlo[0], rlo[1], out, false);
    out = __builtin_amdgcn_cvt_pk_fp8_f32(rhi[0], rhi[1], out, true);
    return out;
  }
#else
  static __device__ bool available() { return false; }
  static __device__ uint32_t step(uint32_t acc, uint32_t) { return acc; }
#endif
};

// e5m2 via f32: cvt_pk_f32_bf8 -> add -> cvt_pk_bf8_f32. 4 elements per step.
struct OpF32Pk2E5m2 {
#if __has_builtin(__builtin_amdgcn_cvt_pk_f32_bf8) && \
    __has_builtin(__builtin_amdgcn_cvt_pk_bf8_f32)
  static __device__ bool available() {
    return __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_pk_f32_bf8) &&
           __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_pk_bf8_f32);
  }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    float2_t alo = __builtin_amdgcn_cvt_pk_f32_bf8(acc, false);
    float2_t ahi = __builtin_amdgcn_cvt_pk_f32_bf8(acc, true);
    float2_t slo = __builtin_amdgcn_cvt_pk_f32_bf8(src, false);
    float2_t shi = __builtin_amdgcn_cvt_pk_f32_bf8(src, true);
    float2_t rlo = alo + slo;
    float2_t rhi = ahi + shi;
    uint32_t out = 0;
    out = __builtin_amdgcn_cvt_pk_bf8_f32(rlo[0], rlo[1], out, false);
    out = __builtin_amdgcn_cvt_pk_bf8_f32(rhi[0], rhi[1], out, true);
    return out;
  }
#else
  static __device__ bool available() { return false; }
  static __device__ uint32_t step(uint32_t acc, uint32_t) { return acc; }
#endif
};

// e4m3 via f16 block-scale: cvt_scalef32_pk_f16_fp8 -> add -> cvt_scalef32_pk_fp8_f16.
struct OpF16ScaleE4m3 {
#if __has_builtin(__builtin_amdgcn_cvt_scalef32_pk_f16_fp8) && \
    __has_builtin(__builtin_amdgcn_cvt_scalef32_pk_fp8_f16)
  static __device__ bool available() {
    return __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_scalef32_pk_f16_fp8) &&
           __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_scalef32_pk_fp8_f16);
  }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    half2_t alo = __builtin_amdgcn_cvt_scalef32_pk_f16_fp8(acc, 1.f, false);
    half2_t ahi = __builtin_amdgcn_cvt_scalef32_pk_f16_fp8(acc, 1.f, true);
    half2_t slo = __builtin_amdgcn_cvt_scalef32_pk_f16_fp8(src, 1.f, false);
    half2_t shi = __builtin_amdgcn_cvt_scalef32_pk_f16_fp8(src, 1.f, true);
    half2_t rlo = alo + slo;
    half2_t rhi = ahi + shi;
    return ropShortx2ToU32(
        __builtin_amdgcn_cvt_scalef32_pk_fp8_f16(rlo, rhi, 1.f, false));
  }
#else
  static __device__ bool available() { return false; }
  static __device__ uint32_t step(uint32_t acc, uint32_t) { return acc; }
#endif
};

// e5m2 via f16 block-scale.
struct OpF16ScaleE5m2 {
#if __has_builtin(__builtin_amdgcn_cvt_scalef32_pk_f16_bf8) && \
    __has_builtin(__builtin_amdgcn_cvt_scalef32_pk_bf8_f16)
  static __device__ bool available() {
    return __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_scalef32_pk_f16_bf8) &&
           __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_scalef32_pk_bf8_f16);
  }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    half2_t alo = __builtin_amdgcn_cvt_scalef32_pk_f16_bf8(acc, 1.f, false);
    half2_t ahi = __builtin_amdgcn_cvt_scalef32_pk_f16_bf8(acc, 1.f, true);
    half2_t slo = __builtin_amdgcn_cvt_scalef32_pk_f16_bf8(src, 1.f, false);
    half2_t shi = __builtin_amdgcn_cvt_scalef32_pk_f16_bf8(src, 1.f, true);
    half2_t rlo = alo + slo;
    half2_t rhi = ahi + shi;
    return ropShortx2ToU32(
        __builtin_amdgcn_cvt_scalef32_pk_bf8_f16(rlo, rhi, 1.f, false));
  }
#else
  static __device__ bool available() { return false; }
  static __device__ uint32_t step(uint32_t acc, uint32_t) { return acc; }
#endif
};

// e4m3 through the HIP type, i.e. whatever the compiler emits without
// hand-picked intrinsics. Useful as the "write the obvious code" reference.
struct OpHipTypeE4m3 {
  static __device__ bool available() { return true; }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    uint32_t out = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      __hip_fp8_e4m3 a, s;
      a.__x = (unsigned char)((acc >> (8 * b)) & 0xffu);
      s.__x = (unsigned char)((src >> (8 * b)) & 0xffu);
      __hip_fp8_e4m3 r(static_cast<float>(a) + static_cast<float>(s));
      out |= (uint32_t)r.__x << (8 * b);
    }
    return out;
  }
};

struct OpHipTypeE5m2 {
  static __device__ bool available() { return true; }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    uint32_t out = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      __hip_fp8_e5m2 a, s;
      a.__x = (unsigned char)((acc >> (8 * b)) & 0xffu);
      s.__x = (unsigned char)((src >> (8 * b)) & 0xffu);
      __hip_fp8_e5m2 r(static_cast<float>(a) + static_cast<float>(s));
      out |= (uint32_t)r.__x << (8 * b);
    }
    return out;
  }
};

// ---------------------------------------------------------------------------
// Min and max over the same conversion routes the sum paths above use. Each is
// templated on IsMin so the two share one body: they differ only in v_min
// versus v_max.
// ---------------------------------------------------------------------------

__device__ inline float ropCmpF32(float a, float b, bool isMin) {
  return isMin ? fminf(a, b) : fmaxf(a, b);
}

// Through the HIP type: widen each lane on its own, compare, narrow, one lane
// at a time, i.e. whatever the compiler emits without hand-picked intrinsics.
template <bool IsMin>
struct OpCmpScalarE4m3 {
  static __device__ bool available() { return true; }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    uint32_t out = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      __hip_fp8_e4m3 x, y;
      x.__x = (unsigned char)((acc >> (8 * b)) & 0xffu);
      y.__x = (unsigned char)((src >> (8 * b)) & 0xffu);
      __hip_fp8_e4m3 r(ropCmpF32(static_cast<float>(x), static_cast<float>(y),
                                 IsMin));
      out |= (uint32_t)r.__x << (8 * b);
    }
    return out;
  }
};

template <bool IsMin>
struct OpCmpScalarE5m2 {
  static __device__ bool available() { return true; }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    uint32_t out = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      __hip_fp8_e5m2 x, y;
      x.__x = (unsigned char)((acc >> (8 * b)) & 0xffu);
      y.__x = (unsigned char)((src >> (8 * b)) & 0xffu);
      __hip_fp8_e5m2 r(ropCmpF32(static_cast<float>(x), static_cast<float>(y),
                                 IsMin));
      out |= (uint32_t)r.__x << (8 * b);
    }
    return out;
  }
};

// Packed f32 converts: two lanes per convert instruction.
template <bool IsMin>
struct OpCmpPk2E4m3 {
#if __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8) && \
    __has_builtin(__builtin_amdgcn_cvt_pk_fp8_f32)
  static __device__ bool available() {
    return __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_pk_f32_fp8) &&
           __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_pk_fp8_f32);
  }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    float2_t alo = __builtin_amdgcn_cvt_pk_f32_fp8(acc, false);
    float2_t blo = __builtin_amdgcn_cvt_pk_f32_fp8(src, false);
    float2_t ahi = __builtin_amdgcn_cvt_pk_f32_fp8(acc, true);
    float2_t bhi = __builtin_amdgcn_cvt_pk_f32_fp8(src, true);
    uint32_t out = 0;
    out = __builtin_amdgcn_cvt_pk_fp8_f32(ropCmpF32(alo[0], blo[0], IsMin),
                                          ropCmpF32(alo[1], blo[1], IsMin),
                                          out, false);
    out = __builtin_amdgcn_cvt_pk_fp8_f32(ropCmpF32(ahi[0], bhi[0], IsMin),
                                          ropCmpF32(ahi[1], bhi[1], IsMin),
                                          out, true);
    return out;
  }
#else
  static __device__ bool available() { return false; }
  static __device__ uint32_t step(uint32_t acc, uint32_t) { return acc; }
#endif
};

template <bool IsMin>
struct OpCmpPk2E5m2 {
#if __has_builtin(__builtin_amdgcn_cvt_pk_f32_bf8) && \
    __has_builtin(__builtin_amdgcn_cvt_pk_bf8_f32)
  static __device__ bool available() {
    return __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_pk_f32_bf8) &&
           __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_pk_bf8_f32);
  }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    float2_t alo = __builtin_amdgcn_cvt_pk_f32_bf8(acc, false);
    float2_t blo = __builtin_amdgcn_cvt_pk_f32_bf8(src, false);
    float2_t ahi = __builtin_amdgcn_cvt_pk_f32_bf8(acc, true);
    float2_t bhi = __builtin_amdgcn_cvt_pk_f32_bf8(src, true);
    uint32_t out = 0;
    out = __builtin_amdgcn_cvt_pk_bf8_f32(ropCmpF32(alo[0], blo[0], IsMin),
                                          ropCmpF32(alo[1], blo[1], IsMin),
                                          out, false);
    out = __builtin_amdgcn_cvt_pk_bf8_f32(ropCmpF32(ahi[0], bhi[0], IsMin),
                                          ropCmpF32(ahi[1], bhi[1], IsMin),
                                          out, true);
    return out;
  }
#else
  static __device__ bool available() { return false; }
  static __device__ uint32_t step(uint32_t acc, uint32_t) { return acc; }
#endif
};

// f16 scalef32 converts. CDNA has no packed f32 min or max, so the f32 paths
// above spend one v_min_f32 or v_max_f32 per lane, where f16 has v_pk_min_f16
// and v_pk_max_f16. f16 holds every e4m3 and e5m2 value exactly (wider
// exponent range, more mantissa bits) and the result is always one of the
// operands, so narrowing back is exact too.

// minnum/maxnum where the toolchain has them, plain elementwise min/max
// otherwise. They differ only in NaN payload, not in cost.
//
// Either form costs three instructions, not one. Under default IEEE rules the
// backend canonicalizes both operands first, emitting v_max_f32 vX, vA, vA (or
// the packed f16 form) per operand ahead of the compare. Confirmed by
// -ffinite-math-only, which drops the pair and leaves a single compare. So
// every min and max figure here carries that overhead; it applies equally to
// all compare paths, so the ratios between them still hold.
#if __has_builtin(__builtin_elementwise_minnum) && \
    __has_builtin(__builtin_elementwise_maxnum)
#define REDUCE_OP_HAVE_MINNUM 1
#else
#define REDUCE_OP_HAVE_MINNUM 0
#endif

template <bool IsMin>
__device__ inline half2_t ropCmp2(half2_t a, half2_t b) {
#if REDUCE_OP_HAVE_MINNUM
  return IsMin ? __builtin_elementwise_minnum(a, b)
               : __builtin_elementwise_maxnum(a, b);
#else
  return IsMin ? __builtin_elementwise_min(a, b)
               : __builtin_elementwise_max(a, b);
#endif
}

template <bool IsMin>
struct OpCmpF16E4m3 {
#if __has_builtin(__builtin_amdgcn_cvt_scalef32_pk_f16_fp8) && \
    __has_builtin(__builtin_amdgcn_cvt_scalef32_pk_fp8_f16)
  static __device__ bool available() {
    return __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_scalef32_pk_f16_fp8) &&
           __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_scalef32_pk_fp8_f16);
  }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    half2_t alo = __builtin_amdgcn_cvt_scalef32_pk_f16_fp8(acc, 1.f, false);
    half2_t ahi = __builtin_amdgcn_cvt_scalef32_pk_f16_fp8(acc, 1.f, true);
    half2_t slo = __builtin_amdgcn_cvt_scalef32_pk_f16_fp8(src, 1.f, false);
    half2_t shi = __builtin_amdgcn_cvt_scalef32_pk_f16_fp8(src, 1.f, true);
    half2_t rlo = ropCmp2<IsMin>(alo, slo);
    half2_t rhi = ropCmp2<IsMin>(ahi, shi);
    return ropShortx2ToU32(
        __builtin_amdgcn_cvt_scalef32_pk_fp8_f16(rlo, rhi, 1.f, false));
  }
#else
  static __device__ bool available() { return false; }
  static __device__ uint32_t step(uint32_t acc, uint32_t) { return acc; }
#endif
};

template <bool IsMin>
struct OpCmpF16E5m2 {
#if __has_builtin(__builtin_amdgcn_cvt_scalef32_pk_f16_bf8) && \
    __has_builtin(__builtin_amdgcn_cvt_scalef32_pk_bf8_f16)
  static __device__ bool available() {
    return __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_scalef32_pk_f16_bf8) &&
           __builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_scalef32_pk_bf8_f16);
  }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    half2_t alo = __builtin_amdgcn_cvt_scalef32_pk_f16_bf8(acc, 1.f, false);
    half2_t ahi = __builtin_amdgcn_cvt_scalef32_pk_f16_bf8(acc, 1.f, true);
    half2_t slo = __builtin_amdgcn_cvt_scalef32_pk_f16_bf8(src, 1.f, false);
    half2_t shi = __builtin_amdgcn_cvt_scalef32_pk_f16_bf8(src, 1.f, true);
    half2_t rlo = ropCmp2<IsMin>(alo, slo);
    half2_t rhi = ropCmp2<IsMin>(ahi, shi);
    return ropShortx2ToU32(
        __builtin_amdgcn_cvt_scalef32_pk_bf8_f16(rlo, rhi, 1.f, false));
  }
#else
  static __device__ bool available() { return false; }
  static __device__ uint32_t step(uint32_t acc, uint32_t) { return acc; }
#endif
};

// The registry needs plain identifiers, so name each instantiation.
using OpMinScalarE4m3 = OpCmpScalarE4m3<true>;
using OpMaxScalarE4m3 = OpCmpScalarE4m3<false>;
using OpMinScalarE5m2 = OpCmpScalarE5m2<true>;
using OpMaxScalarE5m2 = OpCmpScalarE5m2<false>;
using OpMinPk2E4m3 = OpCmpPk2E4m3<true>;
using OpMaxPk2E4m3 = OpCmpPk2E4m3<false>;
using OpMinPk2E5m2 = OpCmpPk2E5m2<true>;
using OpMaxPk2E5m2 = OpCmpPk2E5m2<false>;
using OpMinF16E4m3 = OpCmpF16E4m3<true>;
using OpMaxF16E4m3 = OpCmpF16E4m3<false>;
using OpMinF16E5m2 = OpCmpF16E5m2<true>;
using OpMaxF16E5m2 = OpCmpF16E5m2<false>;

// Reference ceiling: packed f16 add with no conversion at all. 2 elements per
// step, so it is normalised the same way and shows what the add alone costs.
struct OpF16AddOnly {
  static __device__ bool available() { return true; }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    half2_t a = ropU32ToHalf2(acc);
    half2_t s = ropU32ToHalf2(src);
    half2_t r = a + s;
    union {
      half2_t h;
      uint32_t u32;
    } u{r};
    return u.u32;
  }
};

// Reference ceiling for the compare paths, matching OpF16AddOnly.
template <bool IsMin>
struct OpF16CmpOnly {
  static __device__ bool available() { return true; }
  static __device__ uint32_t step(uint32_t acc, uint32_t src) {
    half2_t r = ropCmp2<IsMin>(ropU32ToHalf2(acc), ropU32ToHalf2(src));
    union {
      half2_t h;
      uint32_t u32;
    } u{r};
    return u.u32;
  }
};

using OpF16MinOnly = OpF16CmpOnly<true>;
using OpF16MaxOnly = OpF16CmpOnly<false>;

// ---------------------------------------------------------------------------
// Registry. One list drives the device availability kernel and the host table,
// so the two can never drift out of order.
//   X(type, operation, name, description, elements processed per step)
//
// The operation matters for reporting: a sum and a min do different work, so
// they are ranked separately rather than in one combined table.
// ---------------------------------------------------------------------------

enum ReduceOpKind {
  REDUCE_OP_SUM = 0,
  REDUCE_OP_MIN,
  REDUCE_OP_MAX,
  REDUCE_OP_NUM_KINDS
};

static const char* const kReduceOpKindName[REDUCE_OP_NUM_KINDS] = {"sum", "min",
                                                                   "max"};

// Each row carries what the path does and the builtins it actually calls.
// -i prints both under the measured figure. Both describe source, so neither
// can drift from the hardware. ROP_MIN2/ROP_MAX2 track the fallback in
// ropCmp2, so the printed name matches what this toolchain compiled.
#if REDUCE_OP_HAVE_MINNUM
#define ROP_MIN2 "__builtin_elementwise_minnum"
#define ROP_MAX2 "__builtin_elementwise_maxnum"
#else
#define ROP_MIN2 "__builtin_elementwise_min"
#define ROP_MAX2 "__builtin_elementwise_max"
#endif

#define REDUCE_OP_VARIANTS(X) \
  X(OpF32Pk2E4m3, REDUCE_OP_SUM, "e4m3 sum: f32 pk2", \
    "unpack 4 e4m3 to f32 -> v_pk_add_f32 -> pack back to e4m3", \
"__builtin_amdgcn_cvt_pk_f32_fp8\n" \
    "+" \
    "\n__builtin_amdgcn_cvt_pk_fp8_f32", 4) \
  X(OpF32Pk2E5m2, REDUCE_OP_SUM, "e5m2 sum: f32 pk2", \
    "unpack 4 e5m2 to f32 -> v_pk_add_f32 -> pack back to e5m2", \
"__builtin_amdgcn_cvt_pk_f32_bf8\n" \
    "+" \
    "\n__builtin_amdgcn_cvt_pk_bf8_f32", 4) \
  X(OpF16ScaleE4m3, REDUCE_OP_SUM, "e4m3 sum: f16 scalef32", \
    "unpack 4 e4m3 to f16 -> v_pk_add_f16 -> pack back to e4m3", \
"__builtin_amdgcn_cvt_scalef32_pk_f16_fp8\n" \
    "+" \
    "\n__builtin_amdgcn_cvt_scalef32_pk_fp8_f16", 4) \
  X(OpF16ScaleE5m2, REDUCE_OP_SUM, "e5m2 sum: f16 scalef32", \
    "unpack 4 e5m2 to f16 -> v_pk_add_f16 -> pack back to e5m2", \
"__builtin_amdgcn_cvt_scalef32_pk_f16_bf8\n" \
    "+" \
    "\n__builtin_amdgcn_cvt_scalef32_pk_bf8_f16", 4) \
  X(OpHipTypeE4m3, REDUCE_OP_SUM, "e4m3 sum: __hip_fp8_e4m3", \
    "plain C++ on __hip_fp8_e4m3, no intrinsic written by hand", \
"none, the compiler picks the sequence", 4) \
  X(OpHipTypeE5m2, REDUCE_OP_SUM, "e5m2 sum: __hip_fp8_e5m2", \
    "plain C++ on __hip_fp8_e5m2, no intrinsic written by hand", \
"none, the compiler picks the sequence", 4) \
  X(OpF16AddOnly, REDUCE_OP_SUM, "reference: f16 add, no convert", \
    "f16 already in registers, v_pk_add_f16 only", \
"none, plain + on a half2 vector", 2) \
  X(OpMinPk2E4m3, REDUCE_OP_MIN, "e4m3 min: f32 pk2", \
    "unpack 4 e4m3 to f32 -> v_min_f32 -> pack back to e4m3", \
"__builtin_amdgcn_cvt_pk_f32_fp8\n" \
    "fminf" \
    "\n__builtin_amdgcn_cvt_pk_fp8_f32", 4) \
  X(OpMinPk2E5m2, REDUCE_OP_MIN, "e5m2 min: f32 pk2", \
    "unpack 4 e5m2 to f32 -> v_min_f32 -> pack back to e5m2", \
"__builtin_amdgcn_cvt_pk_f32_bf8\n" \
    "fminf" \
    "\n__builtin_amdgcn_cvt_pk_bf8_f32", 4) \
  X(OpMinF16E4m3, REDUCE_OP_MIN, "e4m3 min: f16 scalef32", \
    "unpack 4 e4m3 to f16 -> v_pk_min_f16 -> pack back to e4m3", \
"__builtin_amdgcn_cvt_scalef32_pk_f16_fp8\n" \
    ROP_MIN2 \
    "\n__builtin_amdgcn_cvt_scalef32_pk_fp8_f16", 4) \
  X(OpMinF16E5m2, REDUCE_OP_MIN, "e5m2 min: f16 scalef32", \
    "unpack 4 e5m2 to f16 -> v_pk_min_f16 -> pack back to e5m2", \
"__builtin_amdgcn_cvt_scalef32_pk_f16_bf8\n" \
    ROP_MIN2 \
    "\n__builtin_amdgcn_cvt_scalef32_pk_bf8_f16", 4) \
  X(OpMinScalarE4m3, REDUCE_OP_MIN, "e4m3 min: __hip_fp8_e4m3", \
    "plain C++ on __hip_fp8_e4m3, no intrinsic written by hand", \
"none, the compiler picks the sequence", 4) \
  X(OpMinScalarE5m2, REDUCE_OP_MIN, "e5m2 min: __hip_fp8_e5m2", \
    "plain C++ on __hip_fp8_e5m2, no intrinsic written by hand", \
"none, the compiler picks the sequence", 4) \
  X(OpF16MinOnly, REDUCE_OP_MIN, "reference: f16 min, no convert", \
    "f16 already in registers, v_pk_min_f16 only", \
ROP_MIN2, 2) \
  X(OpMaxPk2E4m3, REDUCE_OP_MAX, "e4m3 max: f32 pk2", \
    "unpack 4 e4m3 to f32 -> v_max_f32 -> pack back to e4m3", \
"__builtin_amdgcn_cvt_pk_f32_fp8\n" \
    "fmaxf" \
    "\n__builtin_amdgcn_cvt_pk_fp8_f32", 4) \
  X(OpMaxPk2E5m2, REDUCE_OP_MAX, "e5m2 max: f32 pk2", \
    "unpack 4 e5m2 to f32 -> v_max_f32 -> pack back to e5m2", \
"__builtin_amdgcn_cvt_pk_f32_bf8\n" \
    "fmaxf" \
    "\n__builtin_amdgcn_cvt_pk_bf8_f32", 4) \
  X(OpMaxF16E4m3, REDUCE_OP_MAX, "e4m3 max: f16 scalef32", \
    "unpack 4 e4m3 to f16 -> v_pk_max_f16 -> pack back to e4m3", \
"__builtin_amdgcn_cvt_scalef32_pk_f16_fp8\n" \
    ROP_MAX2 \
    "\n__builtin_amdgcn_cvt_scalef32_pk_fp8_f16", 4) \
  X(OpMaxF16E5m2, REDUCE_OP_MAX, "e5m2 max: f16 scalef32", \
    "unpack 4 e5m2 to f16 -> v_pk_max_f16 -> pack back to e5m2", \
"__builtin_amdgcn_cvt_scalef32_pk_f16_bf8\n" \
    ROP_MAX2 \
    "\n__builtin_amdgcn_cvt_scalef32_pk_bf8_f16", 4) \
  X(OpMaxScalarE4m3, REDUCE_OP_MAX, "e4m3 max: __hip_fp8_e4m3", \
    "plain C++ on __hip_fp8_e4m3, no intrinsic written by hand", \
"none, the compiler picks the sequence", 4) \
  X(OpMaxScalarE5m2, REDUCE_OP_MAX, "e5m2 max: __hip_fp8_e5m2", \
    "plain C++ on __hip_fp8_e5m2, no intrinsic written by hand", \
"none, the compiler picks the sequence", 4) \
  X(OpF16MaxOnly, REDUCE_OP_MAX, "reference: f16 max, no convert", \
    "f16 already in registers, v_pk_max_f16 only", \
ROP_MAX2, 2)
enum {
#define X(Op, kind, name, desc, uses, n) REDUCE_OP_IDX_##Op,
  REDUCE_OP_VARIANTS(X)
#undef X
      REDUCE_OP_NUM_VARIANTS
};

__global__ void reduceOpAvailKernel(int* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
#define X(Op, kind, name, desc, uses, n) \
  out[REDUCE_OP_IDX_##Op] = Op::available() ? 1 : 0;
  REDUCE_OP_VARIANTS(X)
#undef X
}

// ---------------------------------------------------------------------------
// Timing kernel
// ---------------------------------------------------------------------------

template <typename Op>
__global__ __launch_bounds__(256) void reduceOpPerfKernel(
    const uint32_t* __restrict__ in, uint32_t* __restrict__ out, int iters) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t src = in[tid];

  // Independent chains: the accumulators never feed each other inside the loop,
  // so the measurement is throughput rather than dependent-issue latency.
  uint32_t v0 = src;
  uint32_t v1 = src ^ 0x01010101u;
  uint32_t v2 = src ^ 0x02020202u;
  uint32_t v3 = src ^ 0x03030303u;

  // Rotating the shared operand keeps it loop-variant. Without this the
  // compiler hoists its upcast out of the loop and only one of the two
  // operands gets converted per step, overstating every conversion path.
  uint32_t s = src;
  for (int i = 0; i < iters; ++i) {
    s = (s << 8) | (s >> 24);
    v0 = Op::step(v0, s);
    v1 = Op::step(v1, s);
    v2 = Op::step(v2, s);
    v3 = Op::step(v3, s);
  }

  // Consuming every chain keeps the loop from being optimised away.
  out[tid] = v0 ^ v1 ^ v2 ^ v3;
}

typedef void (*ReduceOpLaunchFn)(const uint32_t*, uint32_t*, int, int, int);

template <typename Op>
void reduceOpLaunch(const uint32_t* in, uint32_t* out, int iters, int blocks,
                    int threads) {
  hipLaunchKernelGGL(reduceOpPerfKernel<Op>, dim3(blocks), dim3(threads), 0, 0,
                     in, out, iters);
}

struct ReduceOpVariant {
  const char* name;
  const char* detail;
  const char* uses;
  ReduceOpKind kind;
  int elemsPerStep;
  ReduceOpLaunchFn launch;
};

static const ReduceOpVariant kReduceOpVariants[REDUCE_OP_NUM_VARIANTS] = {
#define X(Op, kind, name, desc, uses, n) \
  {name, desc, uses, kind, n, &reduceOpLaunch<Op>},
    REDUCE_OP_VARIANTS(X)
#undef X
};

#endif  // REDUCE_OP_PERF_H_
