// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 FP32 interpolation stages with source-lane selection.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/validation.h"
#include "graphics/interp.h"
#include "rj_arith/detail/rj_arith_graphics.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {

// Evaluate an FP32 interpolation stage. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
template <bool P2>
uint32_t interp32_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                            const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  const bool exact = is_exact(flags);
  auto flip_a = _mm512_set1_epi32(mode & RJ_ARITH_ALU_NEG_A ? INT32_MIN : 0);
  auto flip_b = _mm512_set1_epi32(mode & RJ_ARITH_ALU_NEG_B ? INT32_MIN : 0);
  auto flip_c = _mm512_set1_epi32(mode & RJ_ARITH_ALU_NEG_C ? INT32_MIN : 0);
  for (int lane = 0; lane < 32; lane += 16) {
    auto x = _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i *>(a + lane)), flip_a));
    auto y = _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i *>(b + lane)), flip_b));
    auto z = _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i *>(c + lane)), flip_c));

    // Each shuffle reads all four source lanes, regardless of EXEC.
    x = _mm512_permute_ps(x, P2 ? _MM_SHUFFLE(2, 2, 2, 2) : _MM_SHUFFLE(1, 1, 1, 1));
    if constexpr (!P2) {
      z = _mm512_permute_ps(z, _MM_SHUFFLE(0, 0, 0, 0));
    }
    auto value = _mm512_fmadd_ps(x, y, z);
    if (exact && ((exec_mask >> lane) & _mm512_fpclass_ps_mask(value, 0x81))) {
      return exec_mask & (~uint32_t{0} << lane);
    }
    if (mode & RJ_ARITH_ALU_CLAMP) {
      auto original = value;
      value = _mm512_min_ps(_mm512_max_ps(value, _mm512_setzero_ps()), _mm512_set1_ps(1));
      if (flags & RJ_ARITH_FP_DX10_CLAMP_OFF) {
        value = _mm512_mask_mov_ps(value, _mm512_cmp_ps_mask(original, original, _CMP_UNORD_Q),
                                   original);
      }
    }
    _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), _mm512_castps_si512(value));
  }
  return 0;
}

template uint32_t interp32_x86_64_v4<true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                           const uint32_t *, const uint32_t *, const uint32_t *);
template uint32_t interp32_x86_64_v4<false>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                            const uint32_t *, const uint32_t *, const uint32_t *);

// For normal or zero inputs, the guest FMA agrees with one nearest-even host FMA
// unless flushing changes the output. The boundary includes the smallest normal:
// rounding a tiny intermediate can produce it even when the guest flushes to zero.
template <bool P2>
bool try_interp32_flush_x86_64_v4(uint32_t exec_mask, uint32_t *d, const uint32_t *a,
                                  const uint32_t *b, const uint32_t *c) {
  __m512i result[2];
  for (int lane = 0; lane < 32; lane += 16) {
    const auto x = _mm512_permute_ps(_mm512_castsi512_ps(_mm512_loadu_si512(a + lane)),
                                     P2 ? _MM_SHUFFLE(2, 2, 2, 2) : _MM_SHUFFLE(1, 1, 1, 1));
    const auto y = _mm512_castsi512_ps(_mm512_loadu_si512(b + lane));
    auto z = _mm512_castsi512_ps(_mm512_loadu_si512(c + lane));
    if constexpr (!P2) {
      z = _mm512_permute_ps(z, _MM_SHUFFLE(0, 0, 0, 0));
    }
    // Inspect inactive lanes too: the mixed-FMA backend evaluates whole vectors.
    constexpr int exceptional = 0xb9; // NaNs, infinities and denormals.
    const auto bad = _mm512_fpclass_ps_mask(x, exceptional) |
                     _mm512_fpclass_ps_mask(y, exceptional) |
                     _mm512_fpclass_ps_mask(z, exceptional);
    const auto value =
        _mm512_fmadd_round_ps(x, y, z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    result[lane / 16] = _mm512_castps_si512(value);
    const auto magnitude = _mm512_and_si512(result[lane / 16], _mm512_set1_epi32(INT32_MAX));
    const auto tiny = _mm512_cmplt_epu32_mask(_mm512_sub_epi32(magnitude, _mm512_set1_epi32(1)),
                                              _mm512_set1_epi32(0x00800000));
    if (bad | tiny) {
      return false;
    }
  }
  // Delay publication so the fallback sees the original operands even if D aliases A or C.
  for (int lane = 0; lane < 32; lane += 16) {
    _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), result[lane / 16]);
  }
  return true;
}

template bool try_interp32_flush_x86_64_v4<true>(uint32_t, uint32_t *, const uint32_t *,
                                                 const uint32_t *, const uint32_t *);
template bool try_interp32_flush_x86_64_v4<false>(uint32_t, uint32_t *, const uint32_t *,
                                                  const uint32_t *, const uint32_t *);

} // namespace rocjitsu::arith
