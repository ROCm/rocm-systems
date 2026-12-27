// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 division FMA with conditional scaling and guest rounding/status handling.
// Normal lanes use instruction-local native FMA with exact exponent post-scaling; exceptional,
// tiny, or boundary lanes are repaired by the scalar model. FP status reporting keeps the
// shared integer model, which owns the exception classifier.

#include "fp/div_fmas.h"
#include "fp/div_fmas_impl.h"
#include "fp/x86_64/div_fmas_simd.h"

#include <immintrin.h>
#include <stdint.h>

namespace {

// Source modifiers this backend applies before the fused multiply-add.
constexpr uint32_t kSourceModifiers = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                                      RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_A |
                                      RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C;

class Ops {
public:
  using V = __m512i;
  using Mask = __mmask8;
  static constexpr int lanes = 8;

  // Return whether any lane satisfies the supplied predicate.
  static bool any(Mask m) { return m != 0; }

  // Broadcast the supplied bit pattern to each vector lane.
  static V set(uint64_t a) { return _mm512_set1_epi64(int64_t(a)); }

  // Add corresponding integer lanes with unsigned wraparound.
  static V add(V a, V b) { return _mm512_add_epi64(a, b); }

  // Subtract corresponding integer lanes with unsigned wraparound.
  static V sub(V a, V b) { return _mm512_sub_epi64(a, b); }

  // Return the bitwise intersection of the vector operands.
  static V band(V a, V b) { return _mm512_and_si512(a, b); }

  // Return the bitwise union of the vector operands.
  static V bor(V a, V b) { return _mm512_or_si512(a, b); }

  // Return the bitwise exclusive-or of the vector operands.
  static V bxor(V a, V b) { return _mm512_xor_si512(a, b); }

  // Shift each lane left by the supplied count.
  static V shl(V a, V b) { return _mm512_sllv_epi64(a, b); }

  // Shift each unsigned lane right by the supplied count.
  static V shr(V a, V b) { return _mm512_srlv_epi64(a, b); }

  // Multiply the low unsigned 32-bit factors of each 64-bit lane, returning full 64-bit
  // products.
  static V mul32(V a, V b) { return _mm512_mul_epu32(a, b); }

  // Return the lane mask for equal operands.
  static Mask eq(V a, V b) { return _mm512_cmpeq_epi64_mask(a, b); }

  // Return the lane mask for signed a > b.
  static Mask gt(V a, V b) { return _mm512_cmp_epi64_mask(a, b, _MM_CMPINT_GT); }

  // Return the lane mask for unsigned a > b.
  static Mask ugt(V a, V b) { return _mm512_cmp_epu64_mask(a, b, _MM_CMPINT_GT); }

  // Intersect lane predicates.
  static Mask both(Mask a, Mask b) { return a & b; }

  // Unite lane predicates.
  static Mask either(Mask a, Mask b) { return a | b; }

  // Complement a lane predicate.
  static Mask inverse(Mask a) { return Mask(~a); }

  // Select values lane by lane according to the supplied predicate.
  static V select(Mask m, V yes, V no) { return _mm512_mask_blend_epi64(m, no, yes); }

  // Expand EXEC bits into the vector lane-predicate representation.
  static Mask lane_mask(uint32_t exec_mask) { return __mmask8(exec_mask); }

  // Load consecutive unsigned 32-bit words and widen them into 64-bit lanes.
  static V load_words(const uint32_t *p) {
    return _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
  }

  // Store each 64-bit lane's low word to consecutive 32-bit destinations.
  static void store_words(uint32_t *p, V value) {
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), _mm512_cvtepi64_epi32(value));
  }

  // Copy staged words to destination lanes selected by exec_mask.
  static void masked_words(uint32_t *d, const uint32_t *p, uint32_t exec_mask) {
    _mm256_mask_storeu_epi32(d, __mmask8(exec_mask),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
  }
};

// Recompute the active lanes that fell outside the normal native-FMA domain. The native route
// never reports FP status, so the scalar model accumulates no exceptions here.
template <int Width>
[[gnu::noinline]] void
repair_lanes(uint32_t bad_active, int base, uint32_t mode, uint32_t condition, uint64_t flags,
             bool quiet_nan, bool gradual_before_omod, const uint32_t *const *a,
             const uint32_t *const *b, const uint32_t *const *c, uint32_t *out0, uint32_t *out1) {
  using F = rocjitsu::arith::IeeeFormat<Width>;
  using T = typename F::Bits;
  const bool flush_output = flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  const bool dx10_clamp_off = flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  for (; bad_active; bad_active &= bad_active - 1) {
    const int i = __builtin_ctz(bad_active);
    const int lane = base + i;
    T av = a[0][lane], bv = b[0][lane], cv = c[0][lane];
    if constexpr (Width == 64) {
      av |= T(a[1][lane]) << 32;
      bv |= T(b[1][lane]) << 32;
      cv |= T(c[1][lane]) << 32;
    }
    T val = rocjitsu::arith::division_fmas<Width>(av, bv, cv, (condition >> lane) & 1, mode,
                                                  /*exceptions=*/nullptr, rounding, dx10_clamp_off,
                                                  quiet_nan, flush_output, gradual_before_omod);
    if (flush_output && !(val & F::infinity)) {
      val &= F::sign;
    }
    out0[i] = uint32_t(val);
    if constexpr (Width == 64) {
      out1[i] = uint32_t(val >> 32);
    }
  }
}

// Fuse with the guest rounding direction embedded in the instruction, leaving the host
// floating-point environment untouched.
__m512 fma_ps(__m512 a, __m512 b, __m512 c, unsigned rounding) {
  switch (rounding) {
  case 1:
    return _mm512_fmadd_round_ps(a, b, c, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
  case 2:
    return _mm512_fmadd_round_ps(a, b, c, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
  case 3:
    return _mm512_fmadd_round_ps(a, b, c, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
  default:
    return _mm512_fmadd_round_ps(a, b, c, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  }
}

// Fuse with the guest rounding direction embedded in the instruction, leaving the host
// floating-point environment untouched.
__m512d fma_pd(__m512d a, __m512d b, __m512d c, unsigned rounding) {
  switch (rounding) {
  case 1:
    return _mm512_fmadd_round_pd(a, b, c, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
  case 2:
    return _mm512_fmadd_round_pd(a, b, c, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
  case 3:
    return _mm512_fmadd_round_pd(a, b, c, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
  default:
    return _mm512_fmadd_round_pd(a, b, c, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  }
}

// Combine an FP64 operand's register pair into one 64-bit lane each.
__m512i load_f64(const uint32_t *const *src, int lane) {
  auto lo =
      _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src[0] + lane)));
  auto hi =
      _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src[1] + lane)));
  return _mm512_or_si512(lo, _mm512_slli_epi64(hi, 32));
}

// Evaluate FP32 DIV_FMAS without FP status reporting.
void run_f32(uint32_t exec_mask, uint32_t mode, uint32_t *const *d, const uint32_t *const *a,
             const uint32_t *const *b, const uint32_t *const *c, uint32_t condition, uint64_t flags,
             bool quiet_nan, bool gradual_before_omod) {
  using F = rocjitsu::arith::IeeeFormat<32>;
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  const unsigned omod =
      (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) >> RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT;
  const bool clamp = (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) != 0;
  const auto abs_mask = _mm512_set1_epi32(int(F::sign - 1));
  const auto sign_mask = _mm512_set1_epi32(int(F::sign));
  __m512i out[2];

  for (int chunk = 0; chunk < 2; ++chunk) {
    const int lane = 16 * chunk;
    auto ai = _mm512_loadu_si512(a[0] + lane);
    auto bi = _mm512_loadu_si512(b[0] + lane);
    auto ci = _mm512_loadu_si512(c[0] + lane);
    if (mode & kSourceModifiers) {
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
        ai = _mm512_and_si512(ai, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_B) {
        bi = _mm512_and_si512(bi, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_C) {
        ci = _mm512_and_si512(ci, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
        ai = _mm512_xor_si512(ai, sign_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_B) {
        bi = _mm512_xor_si512(bi, sign_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_C) {
        ci = _mm512_xor_si512(ci, sign_mask);
      }
    }
    // Subnormal, infinite, and NaN operands leave the domain where one native FMA reproduces
    // the guest result.
    auto outside_normal_domain = [&](__m512i v) -> __mmask16 {
      constexpr int largest_subnormal = int((uint32_t(1) << F::fraction) - 1);
      auto mag = _mm512_and_si512(v, abs_mask);
      auto subnormal = _mm512_cmplt_epu32_mask(_mm512_sub_epi32(mag, _mm512_set1_epi32(1)),
                                               _mm512_set1_epi32(largest_subnormal));
      auto non_finite = _mm512_cmpge_epu32_mask(mag, _mm512_set1_epi32(int(F::infinity)));
      return subnormal | non_finite;
    };
    __mmask16 bad =
        outside_normal_domain(ai) | outside_normal_domain(bi) | outside_normal_domain(ci);
    auto af = _mm512_castsi512_ps(ai), bf = _mm512_castsi512_ps(bi), cf = _mm512_castsi512_ps(ci);
    auto rf = fma_ps(af, bf, cf, rounding);
    auto ri = _mm512_castps_si512(rf);
    auto er = _mm512_srli_epi32(_mm512_and_si512(ri, abs_mask), 23);
    // Require 2 <= er <= 253 so native FMA rounded at full normal precision without overflow.
    bad |=
        _mm512_cmpgt_epu32_mask(_mm512_sub_epi32(er, _mm512_set1_epi32(2)), _mm512_set1_epi32(251));
    auto res = ri;
    auto eout = er;
    if (condition) {
      // Post-scaling is an exact biased-exponent add, so the scaled result only has to stay
      // normal: 1 <= eout <= 254.
      __mmask16 post = __mmask16(condition >> lane);
      auto ec = _mm512_srli_epi32(_mm512_and_si512(ci, abs_mask), 23);
      auto up = _mm512_cmpgt_epu32_mask(ec, _mm512_set1_epi32(F::bias));
      auto adj = _mm512_maskz_mov_epi32(
          post, _mm512_mask_blend_epi32(up, _mm512_set1_epi32(-64), _mm512_set1_epi32(64)));
      eout = _mm512_add_epi32(er, adj);
      res = _mm512_add_epi32(ri, _mm512_slli_epi32(adj, 23));
      bad |= _mm512_cmpgt_epu32_mask(_mm512_sub_epi32(eout, _mm512_set1_epi32(1)),
                                     _mm512_set1_epi32(253));
    }
    if (omod) {
      // Output scaling shifts the biased exponent by at most +2 or -1, so 2 <= eout <= 252
      // keeps the scaled result normal.
      bad |= _mm512_cmpgt_epu32_mask(_mm512_sub_epi32(eout, _mm512_set1_epi32(2)),
                                     _mm512_set1_epi32(250));
      res = _mm512_add_epi32(res, _mm512_set1_epi32(omod == 3 ? -0x00800000 : int(omod << 23)));
    }
    if (clamp) {
      res = _mm512_mask_mov_epi32(res, _mm512_movepi32_mask(res), _mm512_setzero_si512());
      res = _mm512_min_epu32(res, _mm512_set1_epi32(int(uint32_t(F::bias) << F::fraction)));
    }
    __mmask16 bad_active = bad & __mmask16(exec_mask >> lane);
    if (bad_active) {
      alignas(64) uint32_t tmp[16];
      _mm512_store_si512(tmp, res);
      repair_lanes<32>(bad_active, lane, mode, condition, flags, quiet_nan, gradual_before_omod, a,
                       b, c, tmp, nullptr);
      res = _mm512_load_si512(tmp);
    }
    out[chunk] = res;
  }
  _mm512_mask_storeu_epi32(d[0], __mmask16(exec_mask), out[0]);
  _mm512_mask_storeu_epi32(d[0] + 16, __mmask16(exec_mask >> 16), out[1]);
}

// Evaluate FP64 DIV_FMAS without FP status reporting.
void run_f64(uint32_t exec_mask, uint32_t mode, uint32_t *const *d, const uint32_t *const *a,
             const uint32_t *const *b, const uint32_t *const *c, uint32_t condition, uint64_t flags,
             bool quiet_nan, bool gradual_before_omod) {
  using F = rocjitsu::arith::IeeeFormat<64>;
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  const unsigned omod =
      (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) >> RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT;
  const bool clamp = (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) != 0;
  const auto abs_mask = _mm512_set1_epi64(int64_t(F::sign - 1));
  const auto sign_mask = _mm512_set1_epi64(int64_t(F::sign));
  __m256i out0[4], out1[4];

  for (int chunk = 0; chunk < 4; ++chunk) {
    const int lane = 8 * chunk;
    auto ai = load_f64(a, lane);
    auto bi = load_f64(b, lane);
    auto ci = load_f64(c, lane);
    if (mode & kSourceModifiers) {
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
        ai = _mm512_and_si512(ai, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_B) {
        bi = _mm512_and_si512(bi, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_C) {
        ci = _mm512_and_si512(ci, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
        ai = _mm512_xor_si512(ai, sign_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_B) {
        bi = _mm512_xor_si512(bi, sign_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_C) {
        ci = _mm512_xor_si512(ci, sign_mask);
      }
    }
    auto amag = _mm512_and_si512(ai, abs_mask);
    auto bmag = _mm512_and_si512(bi, abs_mask);
    auto cmag = _mm512_and_si512(ci, abs_mask);
    auto a_nz = _mm512_cmpneq_epi64_mask(amag, _mm512_setzero_si512());
    auto b_nz = _mm512_cmpneq_epi64_mask(bmag, _mm512_setzero_si512());
    auto c_nz = _mm512_cmpneq_epi64_mask(cmag, _mm512_setzero_si512());
    auto ae = _mm512_srli_epi64(amag, 52);
    auto be = _mm512_srli_epi64(bmag, 52);
    auto ce = _mm512_srli_epi64(cmag, 52);
    // Flag the nonzero lanes whose encoded exponent falls outside the inclusive [lo, hi] range.
    auto bad_range = [&](__mmask8 nz, __m512i e, int64_t lo, int64_t hi) -> __mmask8 {
      return nz & _mm512_cmpgt_epu64_mask(_mm512_sub_epi64(e, _mm512_set1_epi64(lo)),
                                          _mm512_set1_epi64(hi - lo));
    };
    // Subnormal, infinite, and NaN operands leave the domain where one native FMA reproduces
    // the guest result.
    __mmask8 bad =
        bad_range(a_nz, ae, 1, 2046) | bad_range(b_nz, be, 1, 2046) | bad_range(c_nz, ce, 1, 2046);
    auto af = _mm512_castsi512_pd(ai), bf = _mm512_castsi512_pd(bi), cf = _mm512_castsi512_pd(ci);
    auto rf = fma_pd(af, bf, cf, rounding);
    auto ri = _mm512_castpd_si512(rf);
    auto er = _mm512_srli_epi64(_mm512_and_si512(ri, abs_mask), 52);
    // Require 2 <= er <= 2045 so native FMA rounded at full normal precision without overflow.
    bad |= _mm512_cmpgt_epu64_mask(_mm512_sub_epi64(er, _mm512_set1_epi64(2)),
                                   _mm512_set1_epi64(2043));
    auto res = ri;
    auto eout = er;
    if (condition) {
      // Post-scaling is an exact biased-exponent add, so the scaled result only has to stay
      // normal: 1 <= eout <= 2046.
      __mmask8 post = __mmask8(condition >> lane);
      auto up = _mm512_cmpgt_epu64_mask(ce, _mm512_set1_epi64(F::bias));
      auto adj = _mm512_maskz_mov_epi64(
          post, _mm512_mask_blend_epi64(up, _mm512_set1_epi64(-128), _mm512_set1_epi64(128)));
      eout = _mm512_add_epi64(er, adj);
      res = _mm512_add_epi64(ri, _mm512_slli_epi64(adj, 52));
      bad |= _mm512_cmpgt_epu64_mask(_mm512_sub_epi64(eout, _mm512_set1_epi64(1)),
                                     _mm512_set1_epi64(2045));
    }
    if (omod) {
      // Output scaling shifts the biased exponent by at most +2 or -1, so 2 <= eout <= 2044
      // keeps the scaled result normal.
      bad |= _mm512_cmpgt_epu64_mask(_mm512_sub_epi64(eout, _mm512_set1_epi64(2)),
                                     _mm512_set1_epi64(2042));
      res =
          _mm512_add_epi64(res, _mm512_set1_epi64(omod == 3 ? -(1LL << 52) : int64_t(omod) << 52));
    }
    if (clamp) {
      res = _mm512_mask_mov_epi64(res, _mm512_movepi64_mask(res), _mm512_setzero_si512());
      res = _mm512_min_epu64(res, _mm512_set1_epi64(int64_t(uint64_t(F::bias) << F::fraction)));
    }
    auto lo = _mm512_cvtepi64_epi32(res);
    auto hi = _mm512_cvtepi64_epi32(_mm512_srli_epi64(res, 32));
    __mmask8 bad_active = bad & __mmask8(exec_mask >> lane);
    if (bad_active) {
      alignas(32) uint32_t t0[8], t1[8];
      _mm256_store_si256(reinterpret_cast<__m256i *>(t0), lo);
      _mm256_store_si256(reinterpret_cast<__m256i *>(t1), hi);
      repair_lanes<64>(bad_active, lane, mode, condition, flags, quiet_nan, gradual_before_omod, a,
                       b, c, t0, t1);
      lo = _mm256_load_si256(reinterpret_cast<const __m256i *>(t0));
      hi = _mm256_load_si256(reinterpret_cast<const __m256i *>(t1));
    }
    out0[chunk] = lo;
    out1[chunk] = hi;
  }
  for (int chunk = 0; chunk < 4; ++chunk) {
    __mmask8 em = __mmask8(exec_mask >> (8 * chunk));
    _mm256_mask_storeu_epi32(d[0] + 8 * chunk, em, out0[chunk]);
    _mm256_mask_storeu_epi32(d[1] + 8 * chunk, em, out1[chunk]);
  }
}

} // namespace

namespace rocjitsu::arith {

// Evaluate division FMA with conditional scaling. Preserve destination lanes outside
// exec_mask.
// Requires the named CPU features and validated instruction controls.
template <int Width>
void div_fmas_x86_64_v4(uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
                        const uint32_t *const *a, const uint32_t *const *b,
                        const uint32_t *const *c, uint32_t condition, uint64_t flags,
                        uint32_t *state, bool quiet_nan, bool gradual_before_omod) {
  // Status reporting stays on the integer model, which owns the exception classifier.
  if (state) {
    division_vector_run<Width, Ops>(exec_mask, mode, d, a, b, c, condition, flags, state, quiet_nan,
                                    gradual_before_omod);
    return;
  }
  if constexpr (Width == 32) {
    run_f32(exec_mask, mode, d, a, b, c, condition, flags, quiet_nan, gradual_before_omod);
  } else {
    run_f64(exec_mask, mode, d, a, b, c, condition, flags, quiet_nan, gradual_before_omod);
  }
}

template void div_fmas_x86_64_v4<32>(uint32_t, uint32_t, uint32_t *const *, const uint32_t *const *,
                                     const uint32_t *const *, const uint32_t *const *, uint32_t,
                                     uint64_t, uint32_t *, bool, bool);
template void div_fmas_x86_64_v4<64>(uint32_t, uint32_t, uint32_t *const *, const uint32_t *const *,
                                     const uint32_t *const *, const uint32_t *const *, uint32_t,
                                     uint64_t, uint32_t *, bool, bool);

} // namespace rocjitsu::arith
