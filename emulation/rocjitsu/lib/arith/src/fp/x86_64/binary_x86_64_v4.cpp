// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Sixteen-lane loose FP32 ADD/SUB/MUL, including DX9 zero products.
// Source modifiers, guest flushing, OMOD and masked writes stay vectorized.

#include "common/x86_64/alu_x86_64_v4.h"
#include "fp/binary.h"
#include "fp/scalar_repair.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {

// Apply power-of-two output scaling with guest-directed overflow encodings.
// OMOD flushes tiny inputs independently of the guest denormal controls.
__m512 scale_omod(__m512 value, uint32_t instruction_flags, unsigned rounding) {
  const unsigned omod = (instruction_flags >> 6) & 3;
  value = prepare_omod_f32(value, instruction_flags);
  auto bits = _mm512_castps_si512(value);
  auto magnitude = _mm512_and_si512(bits, _mm512_set1_epi32(INT32_MAX));
  auto normal = _mm512_cmpgt_epi32_mask(magnitude, _mm512_setzero_si512()) &
                _mm512_cmplt_epi32_mask(magnitude, _mm512_set1_epi32(0x7f800000));
  auto scaled = _mm512_add_epi32(bits, _mm512_set1_epi32(omod == 3 ? -0x800000 : int(omod << 23)));
  if (omod != 3) {
    auto overflow =
        _mm512_cmpgt_epi32_mask(magnitude, _mm512_set1_epi32(0x7f800000 - int(omod << 23) - 1));
    auto negative = _mm512_cmplt_epi32_mask(bits, _mm512_setzero_si512());
    __mmask16 infinity = rounding == 0   ? __mmask16(0xffff)
                         : rounding == 1 ? __mmask16(~negative)
                         : rounding == 2 ? negative
                                         : __mmask16(0);
    auto limit = _mm512_or_si512(_mm512_and_si512(bits, _mm512_set1_epi32(INT32_MIN)),
                                 _mm512_mask_blend_epi32(infinity, _mm512_set1_epi32(0x7f7fffff),
                                                         _mm512_set1_epi32(0x7f800000)));
    scaled = _mm512_mask_mov_epi32(scaled, overflow, limit);
  }
  return _mm512_castsi512_ps(_mm512_mask_mov_epi32(bits, normal, scaled));
}

// Evaluate one validated operation, allowing D to alias either complete input VGPR.
template <Binary Op>
void run(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags, uint32_t *d,
         const uint32_t *a, const uint32_t *b) {
  auto ka = _mm512_set1_epi32(instruction_flags & RJ_ARITH_ALU_ABS_A ? INT32_MAX : -1);
  auto kb = _mm512_set1_epi32(instruction_flags & RJ_ARITH_ALU_ABS_B ? INT32_MAX : -1);
  auto na = _mm512_set1_epi32(instruction_flags & RJ_ARITH_ALU_NEG_A ? INT32_MIN : 0);
  auto nb = _mm512_set1_epi32(instruction_flags & RJ_ARITH_ALU_NEG_B ? INT32_MIN : 0);
  for (int lane = 0; lane < 32; lane += 16) {
    auto x = _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_and_si512(_mm512_loadu_si512(a + lane), ka), na));
    auto y = _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_and_si512(_mm512_loadu_si512(b + lane), kb), nb));
    if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      x = flush_denorm_f32(x);
      y = flush_denorm_f32(y);
    }
    __m512 value;
    if constexpr (Op == Binary::Add) {
      value = _mm512_add_ps(x, y);
    } else if constexpr (Op == Binary::Sub) {
      value = _mm512_sub_ps(x, y);
    } else if constexpr (Op == Binary::Subrev) {
      value = _mm512_sub_ps(y, x);
    } else {
      value = _mm512_mul_ps(x, y);
      if constexpr (Op == Binary::MulDx9Zero) {
        auto has_zero = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_EQ_OQ) |
                        _mm512_cmp_ps_mask(y, _mm512_setzero_ps(), _CMP_EQ_OQ);
        value = _mm512_mask_mov_ps(value, has_zero, _mm512_setzero_ps());
      }
    }
    if (instruction_flags & RJ_ARITH_ALU_OMOD_MASK) {
      value =
          scale_omod(value, instruction_flags, unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24));
    }
    if (instruction_flags & RJ_ARITH_ALU_CLAMP) {
      value = clamp_f32(value, flags & RJ_ARITH_FP_DX10_CLAMP_OFF);
    }
    if (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS) {
      value = flush_denorm_f32(value);
    }
    _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), _mm512_castps_si512(value));
  }
}

// Evaluate one validated arithmetic operation and accumulate its causes, sixteen lanes at
// a time. A separate template from run() above rather than a Report parameter on it, so
// the values-only instantiation keeps its exact body and costs a non-reporting caller
// nothing.
//
// The INEXACT decision never forms a round-to-odd injection. For MUL every FP32 product is
// exact in FP64, so one widened compare settles it eight lanes at a time. For ADD/SUB the
// ordered FastTwoSum residual is exact in FP32 itself -- for |hi| >= |lo|, value - hi
// recovers lo exactly if and only if the sum was exact -- so that test runs on all sixteen
// lanes at once. OVERFLOW and UNDERFLOW are never decided here: the admitted window stops
// at 0x1p127 and at the smallest normal, and everything outside it goes to the scalar
// classifier, which is where the injection and its one-ulp thresholds live.
template <Binary Op>
void run_status(uint64_t flags, uint32_t exec_mask, uint32_t modifiers, uint32_t *d,
                const uint32_t *a, const uint32_t *b, uint32_t *state, bool rdna3) {
  static_assert(Op == Binary::Add || Op == Binary::Sub || Op == Binary::Subrev ||
                Op == Binary::Mul);
  uint32_t causes = *state;
  const auto ka = _mm512_set1_epi32(modifiers & RJ_ARITH_ALU_ABS_A ? INT32_MAX : -1);
  const auto kb = _mm512_set1_epi32(modifiers & RJ_ARITH_ALU_ABS_B ? INT32_MAX : -1);
  const auto na = _mm512_set1_epi32(modifiers & RJ_ARITH_ALU_NEG_A ? INT32_MIN : 0);
  const auto nb = _mm512_set1_epi32(modifiers & RJ_ARITH_ALU_NEG_B ? INT32_MIN : 0);
  const auto magnitude = [](__m512 v) {
    return _mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(INT32_MAX));
  };
  // Strictly between low and high, so the subnormal and 0x1p127 boundaries are excluded.
  const auto interior = [](__m512i mag, int low, int high) {
    return __mmask16(_mm512_cmpgt_epu32_mask(mag, _mm512_set1_epi32(low)) &
                     _mm512_cmplt_epu32_mask(mag, _mm512_set1_epi32(high)));
  };
  for (int lane = 0; lane < 32; lane += 16) {
    auto x = _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_and_si512(_mm512_loadu_si512(a + lane), ka), na));
    auto y = _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_and_si512(_mm512_loadu_si512(b + lane), kb), nb));
    const auto raw_x = x, raw_y = y;
    if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      x = flush_denorm_f32(x);
      y = flush_denorm_f32(y);
    }
    __m512 value;
    if constexpr (Op == Binary::Add) {
      value = _mm512_add_ps(x, y);
    } else if constexpr (Op == Binary::Sub) {
      value = _mm512_sub_ps(x, y);
    } else if constexpr (Op == Binary::Subrev) {
      value = _mm512_sub_ps(y, x);
    } else {
      value = _mm512_mul_ps(x, y);
    }
    if (modifiers & RJ_ARITH_ALU_OMOD_MASK) {
      value = scale_omod(value, modifiers, unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24));
    }
    if (modifiers & RJ_ARITH_ALU_CLAMP) {
      value = clamp_f32(value, flags & RJ_ARITH_FP_DX10_CLAMP_OFF);
    }
    if (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS) {
      value = flush_denorm_f32(value);
    }

    const __mmask16 normal = __mmask16(interior(magnitude(raw_x), 0x007fffff, 0x7f800000) &
                                       interior(magnitude(raw_y), 0x007fffff, 0x7f800000) &
                                       interior(magnitude(value), 0x00800000, 0x7f000000));
    const __mmask16 active = __mmask16(exec_mask >> lane);
    const __mmask16 fast = __mmask16(active & normal);
    if (fast && !(causes & RJ_ARITH_EXCEPTION_INEXACT)) {
      __mmask16 lost;
      if constexpr (Op == Binary::Mul) {
        const auto widened = [](__m256 p, __m256 q, __m256 nearest) {
          return _mm512_cmp_pd_mask(_mm512_mul_pd(_mm512_cvtps_pd(p), _mm512_cvtps_pd(q)),
                                    _mm512_cvtps_pd(nearest), _CMP_NEQ_OQ);
        };
        const auto low = widened(_mm512_castps512_ps256(x), _mm512_castps512_ps256(y),
                                 _mm512_castps512_ps256(value));
        const auto high = widened(_mm512_extractf32x8_ps(x, 1), _mm512_extractf32x8_ps(y, 1),
                                  _mm512_extractf32x8_ps(value, 1));
        lost = __mmask16(unsigned(low) | (unsigned(high) << 8));
      } else {
        const auto order = _mm512_cmpgt_epu32_mask(magnitude(x), magnitude(y));
        const auto sign = _mm512_set1_ps(-0.0f);
        const auto sx = Op == Binary::Subrev ? _mm512_xor_ps(x, sign) : x;
        const auto sy = Op == Binary::Sub ? _mm512_xor_ps(y, sign) : y;
        const auto hi = _mm512_mask_blend_ps(order, sy, sx);
        const auto lo = _mm512_mask_blend_ps(order, sx, sy);
        lost = _mm512_cmp_ps_mask(_mm512_sub_ps(value, hi), lo, _CMP_NEQ_UQ);
      }
      if (fast & lost) {
        causes |= RJ_ARITH_EXCEPTION_INEXACT;
      }
    }
    // Stage before the masked store so repaired lanes still read the original sources
    // when D aliases one of them.
    if (const __mmask16 hard = __mmask16(active & ~normal)) {
      uint32_t staged[16];
      _mm512_storeu_si512(staged, _mm512_castps_si512(value));
      for (unsigned m = unsigned(hard); m; m &= m - 1) {
        const unsigned i = unsigned(__builtin_ctz(m));
        staged[i] =
            repair_binary_f32(Op, a[lane + i], b[lane + i], flags, modifiers, rdna3, causes);
      }
      value = _mm512_castsi512_ps(_mm512_loadu_si512(staged));
    }
    _mm512_mask_storeu_epi32(d + lane, active, _mm512_castps_si512(value));
  }
  *state = causes;
}

} // namespace

// Exact nearest-even RDNA ADD/SUB/SUBREV/MUL with active-lane status. Companion to
// binary_status_x86_64_v3 with the same contract, sixteen lanes at a time.
void binary_status_x86_64_v4(Binary op, uint64_t flags, uint32_t exec, uint32_t modifiers,
                             uint32_t *d, const uint32_t *a, const uint32_t *b, uint32_t *state,
                             bool rdna3) {
  switch (op) {
  case Binary::Add:
    return run_status<Binary::Add>(flags, exec, modifiers, d, a, b, state, rdna3);
  case Binary::Sub:
    return run_status<Binary::Sub>(flags, exec, modifiers, d, a, b, state, rdna3);
  case Binary::Subrev:
    return run_status<Binary::Subrev>(flags, exec, modifiers, d, a, b, state, rdna3);
  case Binary::Mul:
    return run_status<Binary::Mul>(flags, exec, modifiers, d, a, b, state, rdna3);
  default:
    __builtin_unreachable();
  }
}

// Execute only ADD/SUB/SUBREV/MUL/DX9-MUL with validated flags and AVX-512 available.
void binary_x86_64_v4(Binary op, uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                      uint32_t *d, const uint32_t *a, const uint32_t *b) {
  switch (op) {
  case Binary::Add:
    return run<Binary::Add>(flags, exec_mask, instruction_flags, d, a, b);
  case Binary::Sub:
    return run<Binary::Sub>(flags, exec_mask, instruction_flags, d, a, b);
  case Binary::Subrev:
    return run<Binary::Subrev>(flags, exec_mask, instruction_flags, d, a, b);
  case Binary::Mul:
    return run<Binary::Mul>(flags, exec_mask, instruction_flags, d, a, b);
  case Binary::MulDx9Zero:
    return run<Binary::MulDx9Zero>(flags, exec_mask, instruction_flags, d, a, b);
  default:
    __builtin_unreachable();
  }
}

} // namespace rocjitsu::arith
