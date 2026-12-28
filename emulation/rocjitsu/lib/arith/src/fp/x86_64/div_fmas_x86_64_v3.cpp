// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 division FMA with conditional scaling and guest rounding/status handling.
// Round-to-nearest-even lanes in the normal range use native FMA with exact exponent
// post-scaling; exceptional, tiny, or boundary lanes are repaired by the scalar model.
// Directed guest rounding and FP status reporting keep the shared integer model, which owns
// the exception classifier.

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
  using V = __m256i;
  using Mask = __m256i;
  static constexpr int lanes = 4;

  // Return whether any lane satisfies the supplied predicate.
  static bool any(Mask m) { return !_mm256_testz_si256(m, m); }

  // Broadcast the supplied bit pattern to each vector lane.
  static V set(uint64_t a) { return _mm256_set1_epi64x(int64_t(a)); }

  // Add corresponding integer lanes with unsigned wraparound.
  static V add(V a, V b) { return _mm256_add_epi64(a, b); }

  // Subtract corresponding integer lanes with unsigned wraparound.
  static V sub(V a, V b) { return _mm256_sub_epi64(a, b); }

  // Return the bitwise intersection of the vector operands.
  static V band(V a, V b) { return _mm256_and_si256(a, b); }

  // Return the bitwise union of the vector operands.
  static V bor(V a, V b) { return _mm256_or_si256(a, b); }

  // Return the bitwise exclusive-or of the vector operands.
  static V bxor(V a, V b) { return _mm256_xor_si256(a, b); }

  // Shift each lane left by the supplied count.
  static V shl(V a, V b) { return _mm256_sllv_epi64(a, b); }

  // Shift each unsigned lane right by the supplied count.
  static V shr(V a, V b) { return _mm256_srlv_epi64(a, b); }

  // Multiply the low unsigned 32-bit factors of each 64-bit lane, returning full 64-bit
  // products.
  static V mul32(V a, V b) { return _mm256_mul_epu32(a, b); }

  // Return the lane mask for equal operands.
  static Mask eq(V a, V b) { return _mm256_cmpeq_epi64(a, b); }

  // Return the lane mask for signed a > b.
  static Mask gt(V a, V b) { return _mm256_cmpgt_epi64(a, b); }

  // Return the lane mask for unsigned a > b.
  static Mask ugt(V a, V b) { return gt(bxor(a, set(1ULL << 63)), bxor(b, set(1ULL << 63))); }

  // Intersect lane predicates.
  static Mask both(Mask a, Mask b) { return band(a, b); }

  // Unite lane predicates.
  static Mask either(Mask a, Mask b) { return bor(a, b); }

  // Complement a lane predicate.
  static Mask inverse(Mask a) { return bxor(a, set(UINT64_MAX)); }

  // Select values lane by lane according to the supplied predicate.
  static V select(Mask m, V yes, V no) { return _mm256_blendv_epi8(no, yes, m); }

  // Expand EXEC bits into the vector lane-predicate representation.
  static Mask lane_mask(uint32_t exec_mask) {
    return _mm256_setr_epi64x(-int64_t(exec_mask & 1), -int64_t((exec_mask >> 1) & 1),
                              -int64_t((exec_mask >> 2) & 1), -int64_t((exec_mask >> 3) & 1));
  }

  // Load consecutive unsigned 32-bit words and widen them into 64-bit lanes.
  static V load_words(const uint32_t *p) {
    return _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
  }

  // Store each 64-bit lane's low word to consecutive 32-bit destinations.
  static void store_words(uint32_t *p, V value) {
    auto words = _mm256_permutevar8x32_epi32(value, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(p), _mm256_castsi256_si128(words));
  }

  // Copy staged words to destination lanes selected by exec_mask.
  static void masked_words(uint32_t *d, const uint32_t *p, uint32_t exec_mask) {
    auto lane_exec_mask = _mm_setr_epi32(-int(exec_mask & 1), -int((exec_mask >> 1) & 1),
                                         -int((exec_mask >> 2) & 1), -int((exec_mask >> 3) & 1));
    _mm_maskstore_epi32(reinterpret_cast<int *>(d), lane_exec_mask,
                        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
  }
};

// Recompute the active lanes that fell outside the normal native-FMA domain. This route runs
// only under round-to-nearest-even and never reports FP status, so the scalar model takes the
// default rounding and accumulates no exceptions.
template <int Width>
[[gnu::noinline]] void
repair_lanes(uint32_t bad_active, int base, uint32_t mode, uint32_t condition, uint64_t flags,
             bool quiet_nan, bool gradual_before_omod, const uint32_t *const *a,
             const uint32_t *const *b, const uint32_t *const *c, uint32_t *out0, uint32_t *out1) {
  using F = rocjitsu::arith::IeeeFormat<Width>;
  using T = typename F::Bits;
  const bool flush_output = flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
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
    T val = rocjitsu::arith::division_fmas<Width>(
        av, bv, cv, (condition >> lane) & 1, mode, /*exceptions=*/nullptr, /*rounding=*/0,
        dx10_clamp_off, quiet_nan, flush_output, gradual_before_omod);
    if (flush_output && !(val & F::infinity)) {
      val &= F::sign;
    }
    out0[i] = uint32_t(val);
    if constexpr (Width == 64) {
      out1[i] = uint32_t(val >> 32);
    }
  }
}

// Combine an FP64 operand's register pair into one 64-bit lane each.
__m256i load_f64(const uint32_t *const *src, int lane) {
  auto lo =
      _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src[0] + lane)));
  auto hi =
      _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src[1] + lane)));
  return _mm256_or_si256(lo, _mm256_slli_epi64(hi, 32));
}

// Evaluate FP32 DIV_FMAS under round-to-nearest-even without FP status reporting.
void run_f32_rne(uint32_t exec_mask, uint32_t mode, uint32_t *const *d, const uint32_t *const *a,
                 const uint32_t *const *b, const uint32_t *const *c, uint32_t condition,
                 uint64_t flags, bool quiet_nan, bool gradual_before_omod) {
  using F = rocjitsu::arith::IeeeFormat<32>;
  const unsigned omod =
      (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) >> RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT;
  const bool clamp = (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) != 0;
  const auto abs_mask = _mm256_set1_epi32(int(F::sign - 1));
  const auto sign_mask = _mm256_set1_epi32(int(F::sign));
  __m256i out[4];

  for (int chunk = 0; chunk < 4; ++chunk) {
    const int lane = 8 * chunk;
    auto ai = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a[0] + lane));
    auto bi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b[0] + lane));
    auto ci = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c[0] + lane));
    if (mode & kSourceModifiers) {
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
        ai = _mm256_and_si256(ai, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_B) {
        bi = _mm256_and_si256(bi, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_C) {
        ci = _mm256_and_si256(ci, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
        ai = _mm256_xor_si256(ai, sign_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_B) {
        bi = _mm256_xor_si256(bi, sign_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_C) {
        ci = _mm256_xor_si256(ci, sign_mask);
      }
    }
    // Subnormal, infinite, and NaN operands leave the domain where one native FMA reproduces
    // the guest result.
    auto outside_normal_domain = [&](__m256i v) -> __m256i {
      constexpr int smallest_normal = int(uint32_t(1) << F::fraction);
      auto mag = _mm256_and_si256(v, abs_mask);
      auto subnormal =
          _mm256_and_si256(_mm256_cmpgt_epi32(mag, _mm256_setzero_si256()),
                           _mm256_cmpgt_epi32(_mm256_set1_epi32(smallest_normal), mag));
      auto non_finite = _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(int(F::infinity - 1)));
      return _mm256_or_si256(subnormal, non_finite);
    };
    auto bad_v =
        _mm256_or_si256(outside_normal_domain(ai),
                        _mm256_or_si256(outside_normal_domain(bi), outside_normal_domain(ci)));
    auto af = _mm256_castsi256_ps(ai), bf = _mm256_castsi256_ps(bi), cf = _mm256_castsi256_ps(ci);
    auto rf = _mm256_fmadd_ps(af, bf, cf);
    auto ri = _mm256_castps_si256(rf);
    auto er = _mm256_srli_epi32(_mm256_and_si256(ri, abs_mask), 23);
    // Require 2 <= er <= 253 so native FMA rounded at full normal precision without overflow.
    bad_v = _mm256_or_si256(bad_v, _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(2), er),
                                                   _mm256_cmpgt_epi32(er, _mm256_set1_epi32(253))));
    auto res = ri;
    auto eout = er;
    if (condition) {
      // Post-scaling is an exact biased-exponent add, so the scaled result only has to stay
      // normal: 1 <= eout <= 254.
      auto post =
          _mm256_srai_epi32(_mm256_sllv_epi32(_mm256_set1_epi32(int(condition >> lane)),
                                              _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24)),
                            31);
      auto ec = _mm256_srli_epi32(_mm256_and_si256(ci, abs_mask), 23);
      auto up = _mm256_cmpgt_epi32(ec, _mm256_set1_epi32(F::bias));
      auto adj = _mm256_and_si256(
          post, _mm256_blendv_epi8(_mm256_set1_epi32(-64), _mm256_set1_epi32(64), up));
      eout = _mm256_add_epi32(er, adj);
      res = _mm256_add_epi32(ri, _mm256_slli_epi32(adj, 23));
      bad_v =
          _mm256_or_si256(bad_v, _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(1), eout),
                                                 _mm256_cmpgt_epi32(eout, _mm256_set1_epi32(254))));
    }
    if (omod) {
      // Output scaling shifts the biased exponent by at most +2 or -1, so 2 <= eout <= 252
      // keeps the scaled result normal.
      bad_v =
          _mm256_or_si256(bad_v, _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(2), eout),
                                                 _mm256_cmpgt_epi32(eout, _mm256_set1_epi32(252))));
      res = _mm256_add_epi32(res, _mm256_set1_epi32(omod == 3 ? -0x00800000 : int(omod << 23)));
    }
    unsigned bad = unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(bad_v)));
    unsigned active = (exec_mask >> lane) & 0xffu;
    if (clamp) {
      res = _mm256_andnot_si256(_mm256_srai_epi32(res, 31), res);
      res = _mm256_min_epi32(res, _mm256_set1_epi32(int(uint32_t(F::bias) << F::fraction)));
    }
    unsigned bad_active = bad & active;
    if (bad_active) {
      alignas(32) uint32_t tmp[8];
      _mm256_store_si256(reinterpret_cast<__m256i *>(tmp), res);
      repair_lanes<32>(bad_active, lane, mode, condition, flags, quiet_nan, gradual_before_omod, a,
                       b, c, tmp, nullptr);
      res = _mm256_load_si256(reinterpret_cast<const __m256i *>(tmp));
    }
    out[chunk] = res;
  }
  for (int chunk = 0; chunk < 4; ++chunk) {
    auto mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> (8 * chunk))),
                                  _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d[0] + 8 * chunk), mask, out[chunk]);
  }
}

// Evaluate FP64 DIV_FMAS under round-to-nearest-even without FP status reporting.
void run_f64_rne(uint32_t exec_mask, uint32_t mode, uint32_t *const *d, const uint32_t *const *a,
                 const uint32_t *const *b, const uint32_t *const *c, uint32_t condition,
                 uint64_t flags, bool quiet_nan, bool gradual_before_omod) {
  using F = rocjitsu::arith::IeeeFormat<64>;
  const unsigned omod =
      (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) >> RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT;
  const bool clamp = (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) != 0;
  const auto abs_mask = _mm256_set1_epi64x(int64_t(F::sign - 1));
  const auto sign_mask = _mm256_set1_epi64x(int64_t(F::sign));
  const auto perm = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
  __m128i out0[8], out1[8];

  for (int chunk = 0; chunk < 8; ++chunk) {
    const int lane = 4 * chunk;
    auto ai = load_f64(a, lane);
    auto bi = load_f64(b, lane);
    auto ci = load_f64(c, lane);
    if (mode & kSourceModifiers) {
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
        ai = _mm256_and_si256(ai, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_B) {
        bi = _mm256_and_si256(bi, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_C) {
        ci = _mm256_and_si256(ci, abs_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
        ai = _mm256_xor_si256(ai, sign_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_B) {
        bi = _mm256_xor_si256(bi, sign_mask);
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_C) {
        ci = _mm256_xor_si256(ci, sign_mask);
      }
    }
    auto amag = _mm256_and_si256(ai, abs_mask);
    auto bmag = _mm256_and_si256(bi, abs_mask);
    auto cmag = _mm256_and_si256(ci, abs_mask);
    auto a_nz = _mm256_cmpgt_epi64(amag, _mm256_setzero_si256());
    auto b_nz = _mm256_cmpgt_epi64(bmag, _mm256_setzero_si256());
    auto c_nz = _mm256_cmpgt_epi64(cmag, _mm256_setzero_si256());
    auto ae = _mm256_srli_epi64(amag, 52);
    auto be = _mm256_srli_epi64(bmag, 52);
    auto ce = _mm256_srli_epi64(cmag, 52);
    // Flag the nonzero lanes whose encoded exponent falls outside the inclusive [lo, hi] range.
    auto bad_range = [](__m256i nz, __m256i e, int64_t lo, int64_t hi) -> __m256i {
      auto out_of = _mm256_or_si256(_mm256_cmpgt_epi64(_mm256_set1_epi64x(lo), e),
                                    _mm256_cmpgt_epi64(e, _mm256_set1_epi64x(hi)));
      return _mm256_and_si256(nz, out_of);
    };
    // Subnormal, infinite, and NaN operands leave the domain where one native FMA reproduces
    // the guest result.
    auto bad_v = _mm256_or_si256(
        bad_range(a_nz, ae, 1, 2046),
        _mm256_or_si256(bad_range(b_nz, be, 1, 2046), bad_range(c_nz, ce, 1, 2046)));
    auto af = _mm256_castsi256_pd(ai), bf = _mm256_castsi256_pd(bi), cf = _mm256_castsi256_pd(ci);
    auto rf = _mm256_fmadd_pd(af, bf, cf);
    auto ri = _mm256_castpd_si256(rf);
    auto er = _mm256_srli_epi64(_mm256_and_si256(ri, abs_mask), 52);
    // Require 2 <= er <= 2045 so native FMA rounded at full normal precision without overflow.
    bad_v =
        _mm256_or_si256(bad_v, _mm256_or_si256(_mm256_cmpgt_epi64(_mm256_set1_epi64x(2), er),
                                               _mm256_cmpgt_epi64(er, _mm256_set1_epi64x(2045))));
    auto res = ri;
    auto eout = er;
    if (condition) {
      // Post-scaling is an exact biased-exponent add, so the scaled result only has to stay
      // normal: 1 <= eout <= 2046.
      uint32_t c4 = condition >> lane;
      auto post = _mm256_setr_epi64x(-int64_t(c4 & 1), -int64_t((c4 >> 1) & 1),
                                     -int64_t((c4 >> 2) & 1), -int64_t((c4 >> 3) & 1));
      auto up = _mm256_cmpgt_epi64(ce, _mm256_set1_epi64x(F::bias));
      auto adj = _mm256_and_si256(
          post, _mm256_blendv_epi8(_mm256_set1_epi64x(-128), _mm256_set1_epi64x(128), up));
      eout = _mm256_add_epi64(er, adj);
      res = _mm256_add_epi64(ri, _mm256_slli_epi64(adj, 52));
      bad_v = _mm256_or_si256(bad_v,
                              _mm256_or_si256(_mm256_cmpgt_epi64(_mm256_set1_epi64x(1), eout),
                                              _mm256_cmpgt_epi64(eout, _mm256_set1_epi64x(2046))));
    }
    if (omod) {
      // Output scaling shifts the biased exponent by at most +2 or -1, so 2 <= eout <= 2044
      // keeps the scaled result normal.
      bad_v = _mm256_or_si256(bad_v,
                              _mm256_or_si256(_mm256_cmpgt_epi64(_mm256_set1_epi64x(2), eout),
                                              _mm256_cmpgt_epi64(eout, _mm256_set1_epi64x(2044))));
      res =
          _mm256_add_epi64(res, _mm256_set1_epi64x(omod == 3 ? -(1LL << 52) : int64_t(omod) << 52));
    }
    if (clamp) {
      auto neg = _mm256_cmpgt_epi64(_mm256_setzero_si256(), res);
      res = _mm256_andnot_si256(neg, res);
      auto one = _mm256_set1_epi64x(int64_t(uint64_t(F::bias) << F::fraction));
      res = _mm256_blendv_epi8(res, one, _mm256_cmpgt_epi64(res, one));
    }
    auto split = _mm256_permutevar8x32_epi32(res, perm);
    auto lo = _mm256_castsi256_si128(split);
    auto hi = _mm256_extracti128_si256(split, 1);
    unsigned bad = unsigned(_mm256_movemask_pd(_mm256_castsi256_pd(bad_v)));
    unsigned bad_active = bad & ((exec_mask >> lane) & 0xfu);
    if (bad_active) {
      alignas(16) uint32_t t0[4], t1[4];
      _mm_store_si128(reinterpret_cast<__m128i *>(t0), lo);
      _mm_store_si128(reinterpret_cast<__m128i *>(t1), hi);
      repair_lanes<64>(bad_active, lane, mode, condition, flags, quiet_nan, gradual_before_omod, a,
                       b, c, t0, t1);
      lo = _mm_load_si128(reinterpret_cast<const __m128i *>(t0));
      hi = _mm_load_si128(reinterpret_cast<const __m128i *>(t1));
    }
    out0[chunk] = lo;
    out1[chunk] = hi;
  }
  for (int chunk = 0; chunk < 4; ++chunk) {
    auto mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> (8 * chunk))),
                                  _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    auto v0 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(out0[2 * chunk]), out0[2 * chunk + 1], 1);
    auto v1 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(out1[2 * chunk]), out1[2 * chunk + 1], 1);
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d[0] + 8 * chunk), mask, v0);
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d[1] + 8 * chunk), mask, v1);
  }
}

} // namespace

namespace rocjitsu::arith {

// Evaluate division FMA with conditional scaling. Preserve destination lanes outside
// exec_mask.
// Requires the named CPU features and validated instruction controls.
template <int Width>
void div_fmas_x86_64_v3(uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
                        const uint32_t *const *a, const uint32_t *const *b,
                        const uint32_t *const *c, uint32_t condition, uint64_t flags,
                        uint32_t *state, bool quiet_nan, bool gradual_before_omod) {
  // Directed guest rounding needs the integer model's own rounding; status reporting stays on
  // it as well, because it owns the exception classifier.
  if (state || (flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK)) {
    division_vector_run<Width, Ops>(exec_mask, mode, d, a, b, c, condition, flags, state, quiet_nan,
                                    gradual_before_omod);
    return;
  }
  if constexpr (Width == 32) {
    run_f32_rne(exec_mask, mode, d, a, b, c, condition, flags, quiet_nan, gradual_before_omod);
  } else {
    run_f64_rne(exec_mask, mode, d, a, b, c, condition, flags, quiet_nan, gradual_before_omod);
  }
}

template void div_fmas_x86_64_v3<32>(uint32_t, uint32_t, uint32_t *const *, const uint32_t *const *,
                                     const uint32_t *const *, const uint32_t *const *, uint32_t,
                                     uint64_t, uint32_t *, bool, bool);
template void div_fmas_x86_64_v3<64>(uint32_t, uint32_t, uint32_t *const *, const uint32_t *const *,
                                     const uint32_t *const *, const uint32_t *const *, uint32_t,
                                     uint64_t, uint32_t *, bool, bool);

} // namespace rocjitsu::arith
