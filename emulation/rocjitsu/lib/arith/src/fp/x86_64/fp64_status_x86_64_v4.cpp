// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 screen for FP64 ADD/MUL/FMA exception causes.
//
// The scalar classifier reconstructs A*B+C exactly in a 128-bit significand and rounds it a
// second time purely to learn whether anything was discarded. That is most of the reporting
// cost, and on dense FP64 work it is spent on lanes whose answer is the single bit INEXACT.
//
// This screen settles those lanes with two hardware FMAs per eight lanes. A lane is admitted
// only when its answer cannot depend on anything but INEXACT:
//
//   * every source is zero or a finite normal, so no INVALID and no INPUT_DENORM;
//   * the round-down and round-up results are both finite, so the exact value is at most the
//     largest finite double and no rounding mode can overflow;
//   * both are strictly larger in magnitude than the smallest normal, so the result is not
//     tiny under any rounding mode and the underflow rule is not reached.
//
// For such a lane the guest's result is whichever of the two brackets its rounding mode
// selects, so the exact value is representable exactly when the two brackets agree, and
// INEXACT is their disagreement. Everything else is left to the scalar classifier.
//
// Embedded rounding carries _MM_FROUND_NO_EXC, so these FMAs neither fault nor write MXCSR,
// and no host FP control is read or changed.
//
// There is no AVX2 companion: EVEX static rounding is defined only for 512-bit and scalar
// operands, and 256-bit embedded rounding is AVX10.2-256, which Zen 5 does not implement.

#include "fp/fp64.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {

constexpr int64_t kMagnitude = INT64_MAX;
constexpr int64_t kMinNormal = 0x0010000000000000LL;
constexpr int64_t kInfinity = 0x7ff0000000000000LL;

// Load eight split-word FP64 lanes, applying ABS and NEG from the low two modifier bits.
// Subnormals stay unflushed, so the scalar classifier alone applies the guest flush rule.
[[gnu::always_inline]] inline __m512d load(const uint32_t *const *source, int lane,
                                           uint32_t modifiers) {
  auto low = _mm512_cvtepu32_epi64(
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(source[0] + lane)));
  auto high = _mm512_cvtepu32_epi64(
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(source[1] + lane)));
  auto bits = _mm512_or_si512(low, _mm512_slli_epi64(high, 32));
  if (modifiers & RJ_ARITH_ALU_ABS_A) {
    bits = _mm512_and_si512(bits, _mm512_set1_epi64(kMagnitude));
  }
  if (modifiers & RJ_ARITH_ALU_NEG_A) {
    bits = _mm512_xor_si512(bits, _mm512_set1_epi64(INT64_MIN));
  }
  return _mm512_castsi512_pd(bits);
}

// Zero, or a finite normal: the inputs that raise neither INVALID nor INPUT_DENORM.
[[gnu::always_inline]] inline __mmask8 ordinary_source(__m512d value) {
  auto magnitude = _mm512_and_si512(_mm512_castpd_si512(value), _mm512_set1_epi64(kMagnitude));
  auto zero = _mm512_cmpeq_epi64_mask(magnitude, _mm512_setzero_si512());
  auto normal = _mm512_cmpge_epi64_mask(magnitude, _mm512_set1_epi64(kMinNormal)) &
                _mm512_cmplt_epi64_mask(magnitude, _mm512_set1_epi64(kInfinity));
  return zero | normal;
}

// Finite and strictly above the smallest normal: no overflow and no tininess decision.
[[gnu::always_inline]] inline __mmask8 interior_result(__m512d value) {
  auto magnitude = _mm512_and_si512(_mm512_castpd_si512(value), _mm512_set1_epi64(kMagnitude));
  return _mm512_cmpgt_epi64_mask(magnitude, _mm512_set1_epi64(kMinNormal)) &
         _mm512_cmplt_epi64_mask(magnitude, _mm512_set1_epi64(kInfinity));
}

} // namespace

uint32_t fp64_arithmetic_causes_x86_64_v4(Fp64 op, uint32_t mode, uint32_t &remaining,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c) {
  // OMOD replaces the whole cause set with its own scaled-overflow rule and suppresses INEXACT.
  // Leave those waves to the scalar classifier rather than modelling the rule a second time.
  if (mode & RJ_ARITH_ALU_OMOD_MASK) {
    return 0;
  }
  uint32_t causes = 0;
  for (int lane = 0; lane < 32; lane += 8) {
    // Keep lane masks in general registers across the loads and the store to remaining:
    // instrumented builds call out there, and GCC 13 can spill a mask register with kmovb
    // and reload four bytes.
    const uint32_t pending = (remaining >> lane) & 0xff;
    if (!pending) {
      continue;
    }
    const __m512d x = load(a, lane, mode);
    // ADD is classified as A*1+B and MUL as A*B+0, so B keeps its own modifiers either way.
    const __m512d y = op == Fp64::Add ? _mm512_set1_pd(1.0) : load(b, lane, mode >> 1);
    const __m512d z = op == Fp64::Fma   ? load(c, lane, mode >> 2)
                      : op == Fp64::Add ? load(b, lane, mode >> 1)
                                        : _mm512_setzero_pd();
    uint32_t admitted =
        pending & _cvtmask8_u32(ordinary_source(x) & ordinary_source(y) & ordinary_source(z));
    if (!admitted) {
      continue;
    }
    const __m512d down = _mm512_fmadd_round_pd(x, y, z, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __m512d up = _mm512_fmadd_round_pd(x, y, z, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    admitted &= _cvtmask8_u32(interior_result(down) & interior_result(up));
    if (!admitted) {
      continue;
    }
    if (_mm512_mask_cmp_pd_mask(__mmask8(admitted), down, up, _CMP_NEQ_OQ)) {
      causes |= RJ_ARITH_EXCEPTION_INEXACT;
    }
    remaining &= ~(admitted << lane);
  }
  return causes;
}

} // namespace rocjitsu::arith
