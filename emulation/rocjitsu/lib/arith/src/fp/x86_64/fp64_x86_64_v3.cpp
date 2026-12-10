// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 FP64 arithmetic with split-word VGPR operands and guest FP policies.
// Also implements legacy, number-preferring and NaN-propagating min/max selection.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/x86_64/alu_x86_64_v3.h"
#include "fp/fp64_impl.h"
#include "fp/fp64_round.h"
#include "fp/x86_64/minmax_x86_64_v3.h"
#include "math/x86_64/fract_x86_64_v3.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {
// Load source values in the vector layout expected by this kernel.
__m256d load(const uint32_t *const *v, int lane, __m256i keep, __m256i flip) {
  auto low = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i *>(v[0] + lane)));
  auto high =
      _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i *>(v[1] + lane)));
  auto bits = _mm256_or_si256(low, _mm256_slli_epi64(high, 32));
  return _mm256_castsi256_pd(_mm256_xor_si256(_mm256_and_si256(bits, keep), flip));
}

// Re-evaluate the selected lanes with the integer model. Kept out of line so that the
// common case carries no stack frame for it.
[[gnu::cold, gnu::noinline]] __m256d flush_tiny_lanes(__m256d value, __m256d x, __m256d y,
                                                      __m256d z, unsigned lanes) {
  uint64_t result[4], a[4], b[4], c[4];
  _mm256_storeu_pd(reinterpret_cast<double *>(result), value);
  _mm256_storeu_pd(reinterpret_cast<double *>(a), x);
  _mm256_storeu_pd(reinterpret_cast<double *>(b), y);
  _mm256_storeu_pd(reinterpret_cast<double *>(c), z);
  for (; lanes; lanes &= lanes - 1) {
    int i = __builtin_ctz(lanes);
    result[i] = fma_flush_tiny_f64(result[i], a[i], b[i], c[i], 0);
  }
  return _mm256_loadu_pd(reinterpret_cast<const double *>(result));
}

// A product rounded to the smallest normal may still be tiny after rounding. Such lanes are
// rare, so only they leave the SIMD path. This path rounds to nearest even.
inline __m256d flush_tiny_products(__m256d value, __m256d x, __m256d y, __m256d z) {
  auto magnitude = _mm256_and_si256(_mm256_castpd_si256(value), _mm256_set1_epi64x(INT64_MAX));
  unsigned boundary = unsigned(_mm256_movemask_pd(_mm256_castsi256_pd(
      _mm256_cmpeq_epi64(magnitude, _mm256_set1_epi64x(INT64_C(0x0010000000000000))))));
  return __builtin_expect(boundary != 0, 0) ? flush_tiny_lanes(value, x, y, z, boundary) : value;
}

// Apply fp64_nan_priority to four lanes.
template <bool Fma>
__m256d nan_priority(__m256d value, __m256d x, __m256d y, __m256d z, bool quiet_snan) {
  auto quiet =
      _mm256_castsi256_pd(_mm256_set1_epi64x(quiet_snan ? INT64_C(0x0008000000000000) : 0));
  if constexpr (Fma) {
    value = _mm256_blendv_pd(value, _mm256_or_pd(z, quiet), _mm256_cmp_pd(z, z, _CMP_UNORD_Q));
    auto magnitude = _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MAX));
    auto inf = _mm256_set1_pd(__builtin_inf()), zero = _mm256_setzero_pd();
    auto invalid =
        _mm256_or_pd(_mm256_and_pd(_mm256_cmp_pd(x, zero, _CMP_EQ_OQ),
                                   _mm256_cmp_pd(_mm256_and_pd(y, magnitude), inf, _CMP_EQ_OQ)),
                     _mm256_and_pd(_mm256_cmp_pd(_mm256_and_pd(x, magnitude), inf, _CMP_EQ_OQ),
                                   _mm256_cmp_pd(y, zero, _CMP_EQ_OQ)));
    value = _mm256_blendv_pd(
        value, _mm256_castsi256_pd(_mm256_set1_epi64x(int64_t(0xfff8000000000000ULL))), invalid);
  }
  value = _mm256_blendv_pd(value, _mm256_or_pd(y, quiet), _mm256_cmp_pd(y, y, _CMP_UNORD_Q));
  return _mm256_blendv_pd(value, _mm256_or_pd(x, quiet), _mm256_cmp_pd(x, x, _CMP_UNORD_Q));
}

constexpr bool is_arithmetic(Fp64 op) {
  return op == Fp64::Add || op == Fp64::Mul || op == Fp64::Fma;
}

// Evaluate all lanes into result with already-validated controls. NanPriority applies
// nan_priority to ADD/MUL/FMA; otherwise host NaNs are kept, and a false return value proves
// that no ADD/MUL/FMA lane produced one.
template <Fp64 Op, bool NanPriority, bool NativeMath>
bool evaluate(uint64_t flags, uint32_t mode, const uint32_t *const *a, const uint32_t *const *b,
              const uint32_t *const *c, uint32_t (&result)[2][32], bool quiet_snan, bool cdna,
              bool skip_tiny_products) {
  // MUL/FMA results at the smallest normal need rechecking only when output flushing or OMOD
  // would act on a tiny result.
  const bool flush_tiny =
      (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS) || (mode & RJ_ARITH_ALU_OMOD_MASK);
  auto ka = _mm256_set1_epi64x(mode & RJ_ARITH_ALU_ABS_A ? INT64_MAX : -1);
  auto kb = _mm256_set1_epi64x(mode & RJ_ARITH_ALU_ABS_B ? INT64_MAX : -1);
  auto kc = _mm256_set1_epi64x(mode & RJ_ARITH_ALU_ABS_C ? INT64_MAX : -1);
  auto na = _mm256_set1_epi64x(mode & RJ_ARITH_ALU_NEG_A ? INT64_MIN : 0);
  auto nb = _mm256_set1_epi64x(mode & RJ_ARITH_ALU_NEG_B ? INT64_MIN : 0);
  auto nc = _mm256_set1_epi64x(mode & RJ_ARITH_ALU_NEG_C ? INT64_MIN : 0);
  const double scales[] = {1, 2, 4, 0.5};
  auto scale = _mm256_set1_pd(scales[(mode >> 6) & 3]);
  auto sum = _mm256_setzero_pd();
  for (int lane = 0; lane < 32; lane += 4) {
    auto x = load(a, lane, ka, na), y = _mm256_setzero_pd(), z = _mm256_setzero_pd();
    if constexpr (fp64_sources(Op) >= 2) {
      y = load(b, lane, kb, nb);
    }
    if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      x = flush_denorm_f64(x);
      y = flush_denorm_f64(y);
    }
    __m256d value;
    if constexpr (Op == Fp64::Add) {
      value = _mm256_add_pd(x, y);
    }
    if constexpr (Op == Fp64::Mul) {
      value = _mm256_mul_pd(x, y);
    }
    if constexpr (Op == Fp64::Fma) {
      z = load(c, lane, kc, nc);
      if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        z = flush_denorm_f64(z);
      }
      value = _mm256_fmadd_pd(x, y, z);
    }
    if constexpr (Op == Fp64::Mul || Op == Fp64::Fma) {
      if (flush_tiny && !skip_tiny_products) {
        value = flush_tiny_products(value, x, y, z);
      }
    }
    if constexpr (is_arithmetic(Op) && NanPriority) {
      value = nan_priority<Op == Fp64::Fma>(value, x, y, z, quiet_snan);
    } else if constexpr (is_arithmetic(Op)) {
      // A running sum keeps any NaN at one add per group; opposite infinities only add a pass.
      sum = _mm256_add_pd(sum, value);
    }
    if constexpr (Op == Fp64::MinLegacyCdna || Op == Fp64::MaxLegacyCdna || Op == Fp64::MinLegacy ||
                  Op == Fp64::MaxLegacy) {
      value = minmax_legacy < Op == Fp64::MaxLegacy || Op == Fp64::MaxLegacyCdna,
      Op != Fp64::MinLegacyCdna &&
          Op != Fp64::MaxLegacyCdna > (x, y, flags & RJ_ARITH_FP_IEEE_MODE);
    }
    if constexpr (Op == Fp64::MinNum) {
      value = minmax<false, false>(x, y);
    }
    if constexpr (Op == Fp64::MaxNum) {
      value = minmax<true, false>(x, y);
    }
    if constexpr (Op == Fp64::Minimum) {
      value = minmax<false, true>(x, y);
    }
    if constexpr (Op == Fp64::Maximum) {
      value = minmax<true, true>(x, y);
    }
    if constexpr (Op == Fp64::FrexpMant) {
      auto original = _mm256_castpd_si256(x);
      auto magnitude = _mm256_and_si256(original, _mm256_set1_epi64x(INT64_MAX));
      auto subnormal =
          _mm256_cmpgt_epi64(_mm256_set1_epi64x(INT64_C(0x0010000000000000)), magnitude);
      auto normalized = _mm256_blendv_pd(x, _mm256_mul_pd(x, _mm256_set1_pd(0x1p54)),
                                         _mm256_castsi256_pd(subnormal));
      auto mantissa =
          _mm256_or_si256(_mm256_and_si256(_mm256_castpd_si256(normalized),
                                           _mm256_set1_epi64x(int64_t(0x800fffffffffffffULL))),
                          _mm256_set1_epi64x(INT64_C(0x3fe0000000000000)));
      auto special = _mm256_or_si256(
          _mm256_cmpeq_epi64(magnitude, _mm256_setzero_si256()),
          _mm256_cmpgt_epi64(magnitude, _mm256_set1_epi64x(INT64_C(0x7ff0000000000000) - 1)));
      // Quiet NaNs while preserving their sign and payload, as the scalar path does.
      auto nan = _mm256_cmpgt_epi64(magnitude, _mm256_set1_epi64x(0x7ff0000000000000LL));
      original = _mm256_or_si256(
          original,
          _mm256_and_si256(nan, _mm256_set1_epi64x(quiet_snan ? 0x0008000000000000LL : 0)));
      value = _mm256_castsi256_pd(_mm256_blendv_epi8(mantissa, original, special));
    }
    if constexpr (Op == Fp64::Trunc) {
      value = _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    }
    if constexpr (Op == Fp64::Ceil) {
      value = _mm256_round_pd(x, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    }
    if constexpr (Op == Fp64::Rndne) {
      value = _mm256_round_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
    if constexpr (Op == Fp64::Floor) {
      value = _mm256_round_pd(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    }
    if constexpr (Op == Fp64::Sqrt || Op == Fp64::Rsq) {
      value = _mm256_sqrt_pd(x);
    }
    if constexpr (Op == Fp64::Rcp) {
      value = _mm256_div_pd(_mm256_set1_pd(1), x);
    }
    if constexpr (Op == Fp64::Rsq) {
      value = _mm256_div_pd(_mm256_set1_pd(1), value);
    }
    if constexpr (Op == Fp64::Fract) {
      value =
          fract_value_x86_64_v3(x, unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24), quiet_snan);
    }
    if constexpr (Op == Fp64::Trunc || Op == Fp64::Ceil || Op == Fp64::Rndne || Op == Fp64::Floor ||
                  Op == Fp64::Fract) {
      // Host rounding quiets a NaN source; keep it signaling when quiet_snan is clear.
      if (!quiet_snan) {
        value = _mm256_blendv_pd(value, x, _mm256_cmp_pd(x, x, _CMP_UNORD_Q));
      }
    }
    if constexpr (NativeMath) {
      if constexpr (Op == Fp64::Sqrt || Op == Fp64::Rsq) {
        // Canonicalize invalid results as bits; source NaNs are restored below.
        auto bits = _mm256_castpd_si256(value);
        auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi64x(INT64_MAX));
        auto nan = _mm256_cmpgt_epi64(magnitude, _mm256_set1_epi64x(0x7ff0000000000000ULL));
        value = _mm256_castsi256_pd(
            _mm256_blendv_epi8(bits, _mm256_set1_epi64x(0x7ff8000000000000ULL), nan));
      }
      // Match the scalar core's generation-specific NaN quieting before OMOD.
      auto selected =
          quiet_snan
              ? _mm256_or_pd(x, _mm256_castsi256_pd(_mm256_set1_epi64x(0x0008000000000000ULL)))
              : x;
      value = _mm256_blendv_pd(value, selected, _mm256_cmp_pd(x, x, _CMP_UNORD_Q));
    }
    if (mode & RJ_ARITH_ALU_OMOD_MASK) {
      if constexpr (NativeMath) {
        // Legacy CDNA math scales before flushing, so a subnormal may become normal.
        value = flush_denorm_f64(_mm256_mul_pd(value, scale));
        value = _mm256_blendv_pd(value, _mm256_setzero_pd(),
                                 _mm256_cmp_pd(value, _mm256_setzero_pd(), _CMP_EQ_OQ));
      } else if (cdna && Op == Fp64::Fma) {
        // FMA guest-flushes the core, then canonicalizes tiny scaled results.
        if (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS) {
          value = flush_denorm_f64(value);
        }
        auto scaled = _mm256_mul_pd(value, scale);
        scaled = _mm256_blendv_pd(scaled, value, _mm256_cmp_pd(value, value, _CMP_UNORD_Q));
        scaled = flush_denorm_f64(scaled);
        scaled = _mm256_blendv_pd(scaled, _mm256_setzero_pd(),
                                  _mm256_cmp_pd(scaled, _mm256_setzero_pd(), _CMP_EQ_OQ));
        if (!skip_tiny_products && (mode & RJ_ARITH_ALU_OMOD_MASK) == RJ_ARITH_ALU_OMOD_HALF) {
          // DIV:2 of a nonzero result below 2^-1021 is tiny before rounding and keeps its sign.
          auto magnitude = _mm256_and_pd(value, _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MAX)));
          auto tiny = _mm256_and_pd(
              _mm256_cmp_pd(magnitude, _mm256_setzero_pd(), _CMP_NEQ_OQ),
              _mm256_cmp_pd(magnitude,
                            _mm256_castsi256_pd(_mm256_set1_epi64x(0x0020000000000000LL)),
                            _CMP_LT_OQ));
          scaled = _mm256_blendv_pd(
              scaled, _mm256_and_pd(value, _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MIN))),
              tiny);
        }
        value = scaled;
      } else {
        value = prepare_omod_f64(value, mode);
        if constexpr (rocjitsu::arith::is_selection(Op) || Op == Fp64::Trunc || Op == Fp64::Ceil ||
                      Op == Fp64::Rndne || Op == Fp64::Floor || Op == Fp64::Fract ||
                      Op == Fp64::FrexpMant || Op == Fp64::Rcp || Op == Fp64::Rsq ||
                      Op == Fp64::Sqrt) {
          value = selection_omod_round(value, _mm256_mul_pd(value, scale), flags);
          if constexpr (Op == Fp64::MinLegacy || Op == Fp64::MaxLegacy) {
            if (!(flags & RJ_ARITH_FP_IEEE_MODE)) {
              auto both_nan = _mm256_and_pd(_mm256_cmp_pd(x, x, _CMP_UNORD_Q),
                                            _mm256_cmp_pd(y, y, _CMP_UNORD_Q));
              value = _mm256_blendv_pd(value, x, both_nan);
            }
          }
          if constexpr (Op == Fp64::Trunc || Op == Fp64::Ceil || Op == Fp64::Rndne ||
                        Op == Fp64::Floor || Op == Fp64::Fract || Op == Fp64::FrexpMant) {
            // The host multiply quiets sNaNs even when GFX10/11 keeps the payload signaling.
            if (!quiet_snan) {
              value = _mm256_blendv_pd(value, x, _mm256_cmp_pd(x, x, _CMP_UNORD_Q));
            }
          }
        } else {
          auto scaled = _mm256_mul_pd(value, scale);
          // Scaling keeps the selected NaN encoding, as in the scalar path.
          value = NanPriority
                      ? _mm256_blendv_pd(scaled, value, _mm256_cmp_pd(value, value, _CMP_UNORD_Q))
                      : scaled;
        }
      }
    }
    if (mode & RJ_ARITH_ALU_CLAMP) {
      auto clamped = _mm256_min_pd(_mm256_max_pd(value, _mm256_setzero_pd()), _mm256_set1_pd(1));
      if (flags & RJ_ARITH_FP_DX10_CLAMP_OFF) {
        clamped = _mm256_blendv_pd(clamped, value, _mm256_cmp_pd(value, value, _CMP_UNORD_Q));
      }
      value = clamped;
    }
    // Selection preserves a selected subnormal; arithmetic/unary outputs flush.
    constexpr bool selection = rocjitsu::arith::is_selection(Op);
    if (!selection && (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
      value = flush_denorm_f64(value);
    }

    // Gather low words and high words into separate 128-bit halves.
    auto words = _mm256_permutevar8x32_epi32(_mm256_castpd_si256(value),
                                             _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(result[0] + lane), _mm256_castsi256_si128(words));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(result[1] + lane),
                     _mm256_extracti128_si256(words, 1));
  }
  return _mm256_movemask_pd(_mm256_cmp_pd(sum, sum, _CMP_UNORD_Q)) != 0;
}

// Execute with already-validated controls, preserving inactive destination lanes.
template <Fp64 Op, bool NativeMath = false>
void run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
         const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
         bool quiet_snan, bool cdna, bool skip_tiny_products) {
  uint32_t result[2][32];
  // A NaN source or an invalid operation always yields a NaN. Loose keeps the native first pass.
  if (evaluate<Op, false, NativeMath>(flags, mode, a, b, c, result, quiet_snan, cdna,
                                      skip_tiny_products)) {
    if constexpr (is_arithmetic(Op)) {
      if ((flags & RJ_ARITH_SEMANTICS_MASK) != RJ_ARITH_SEMANTICS_LOOSE) {
        evaluate<Op, true, NativeMath>(flags, mode, a, b, c, result, quiet_snan, cdna,
                                       skip_tiny_products);
      }
    }
  }
  // Source halves can alias either output half, so delay all masked writes.
  for (int reg = 0; reg < 2; ++reg) {
    for (int lane = 0; lane < 32; lane += 8) {
      auto lane_exec_mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                              _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
      _mm256_maskstore_epi32(
          reinterpret_cast<int *>(d[reg] + lane), lane_exec_mask,
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(result[reg] + lane)));
    }
  }
}
} // namespace

// Evaluate FP64 arithmetic or selection. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void fp64_x86_64_v3(Fp64 op, uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
                    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
                    bool quiet_snan, bool native_math, bool cdna, bool skip_tiny_products) {
  switch (op) {
  case Fp64::FrexpMant:
    return run<Fp64::FrexpMant>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                                skip_tiny_products);
  case Fp64::Trunc:
    return run<Fp64::Trunc>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                            skip_tiny_products);
  case Fp64::Ceil:
    return run<Fp64::Ceil>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                           skip_tiny_products);
  case Fp64::Rndne:
    return run<Fp64::Rndne>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                            skip_tiny_products);
  case Fp64::Floor:
    return run<Fp64::Floor>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                            skip_tiny_products);
  case Fp64::Fract:
    return run<Fp64::Fract>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                            skip_tiny_products);
  case Fp64::Sqrt:
    if (native_math) {
      return run<Fp64::Sqrt, true>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                                   skip_tiny_products);
    }
    return run<Fp64::Sqrt>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                           skip_tiny_products);
  case Fp64::Rcp:
    if (native_math) {
      return run<Fp64::Rcp, true>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                                  skip_tiny_products);
    }
    return run<Fp64::Rcp>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna, skip_tiny_products);
  case Fp64::Rsq:
    if (native_math) {
      return run<Fp64::Rsq, true>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                                  skip_tiny_products);
    }
    return run<Fp64::Rsq>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna, skip_tiny_products);
  case Fp64::MinLegacyCdna:
    return run<Fp64::MinLegacyCdna>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                                    skip_tiny_products);
  case Fp64::MaxLegacyCdna:
    return run<Fp64::MaxLegacyCdna>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                                    skip_tiny_products);
  case Fp64::MinLegacy:
    return run<Fp64::MinLegacy>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                                skip_tiny_products);
  case Fp64::MaxLegacy:
    return run<Fp64::MaxLegacy>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                                skip_tiny_products);
  case Fp64::MinNum:
    return run<Fp64::MinNum>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                             skip_tiny_products);
  case Fp64::MaxNum:
    return run<Fp64::MaxNum>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                             skip_tiny_products);
  case Fp64::Minimum:
    return run<Fp64::Minimum>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                              skip_tiny_products);
  case Fp64::Maximum:
    return run<Fp64::Maximum>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna,
                              skip_tiny_products);
  case Fp64::Add:
    return run<Fp64::Add>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna, skip_tiny_products);
  case Fp64::Mul:
    return run<Fp64::Mul>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna, skip_tiny_products);
  case Fp64::Fma:
    return run<Fp64::Fma>(flags, exec_mask, mode, d, a, b, c, quiet_snan, cdna, skip_tiny_products);
  }
}
} // namespace rocjitsu::arith
