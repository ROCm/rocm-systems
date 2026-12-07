// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 saturating INT16-to-U8 packing and selection of two FP16 source halfwords.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "conversion/pack.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {

template <bool Saturate, bool ReportStatus>
void pack_impl(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d, const uint32_t *a,
               const uint32_t *b, bool quiet_nan, bool preserve_half, uint32_t *fp_status) {
  [[maybe_unused]] uint32_t inv_any = 0;
  [[maybe_unused]] uint32_t den_any = 0;
  for (int lane = 0; lane < 32; lane += 16) {
    auto x = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(a + lane));
    __m512i result;
    if constexpr (Saturate) {
      auto lo = _mm512_srai_epi32(_mm512_slli_epi32(x, 16), 16);
      auto hi = _mm512_srai_epi32(x, 16);
      lo = _mm512_min_epi32(_mm512_max_epi32(lo, _mm512_setzero_si512()), _mm512_set1_epi32(255));
      hi = _mm512_min_epi32(_mm512_max_epi32(hi, _mm512_setzero_si512()), _mm512_set1_epi32(255));
      auto packed = _mm512_or_si512(lo, _mm512_slli_epi32(hi, 8));
      result = packed;
      if (preserve_half || (mode & RJ_ARITH_ALU_HIGH_D)) {
        auto old = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(d + lane));
        unsigned shift = mode & RJ_ARITH_ALU_HIGH_D ? 16 : 0;
        auto selected = _mm512_sll_epi32(packed, _mm_cvtsi32_si128(shift));
        result = _mm512_or_si512(_mm512_andnot_si512(_mm512_set1_epi32(int(65535u << shift)), old),
                                 selected);
      }
    } else {
      auto y = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(b + lane));
      x = _mm512_srl_epi32(x, _mm_cvtsi32_si128(mode & RJ_ARITH_ALU_HIGH_A ? 16 : 0));
      y = _mm512_srl_epi32(y, _mm_cvtsi32_si128(mode & RJ_ARITH_ALU_HIGH_B ? 16 : 0));
      x = _mm512_and_si512(x, _mm512_set1_epi32(mode & RJ_ARITH_ALU_ABS_A ? 32767 : 65535));
      y = _mm512_and_si512(y, _mm512_set1_epi32(mode & RJ_ARITH_ALU_ABS_B ? 32767 : 65535));
      if constexpr (ReportStatus) {
        const __mmask16 active = __mmask16(exec_mask >> lane);
        const auto mx = _mm512_and_si512(x, _mm512_set1_epi32(0x7fff));
        const auto my = _mm512_and_si512(y, _mm512_set1_epi32(0x7fff));
        const __mmask16 nan_x = _mm512_cmpgt_epi32_mask(mx, _mm512_set1_epi32(0x7c00));
        const __mmask16 nan_y = _mm512_cmpgt_epi32_mask(my, _mm512_set1_epi32(0x7c00));
        const __mmask16 snan_x = nan_x & _mm512_testn_epi32_mask(mx, _mm512_set1_epi32(0x200));
        const __mmask16 snan_y = nan_y & _mm512_testn_epi32_mask(my, _mm512_set1_epi32(0x200));
        inv_any |= uint32_t(active & (snan_x | snan_y));
        if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
          const __mmask16 tiny_x = _mm512_cmplt_epi32_mask(mx, _mm512_set1_epi32(0x400));
          const __mmask16 tiny_y = _mm512_cmplt_epi32_mask(my, _mm512_set1_epi32(0x400));
          x = _mm512_mask_and_epi32(x, tiny_x, x, _mm512_set1_epi32(0x8000));
          y = _mm512_mask_and_epi32(y, tiny_y, y, _mm512_set1_epi32(0x8000));
        } else {
          const __mmask16 den_x = _mm512_cmplt_epu32_mask(
              _mm512_sub_epi32(mx, _mm512_set1_epi32(1)), _mm512_set1_epi32(0x3ff));
          const __mmask16 den_y = _mm512_cmplt_epu32_mask(
              _mm512_sub_epi32(my, _mm512_set1_epi32(1)), _mm512_set1_epi32(0x3ff));
          const __mmask16 nf = _mm512_cmpge_epi32_mask(mx, _mm512_set1_epi32(0x7c00)) |
                               _mm512_cmpge_epi32_mask(my, _mm512_set1_epi32(0x7c00));
          den_any |= uint32_t(active & (den_x | den_y) & __mmask16(~nf));
        }
        if (quiet_nan) {
          x = _mm512_mask_or_epi32(x, nan_x, x, _mm512_set1_epi32(0x200));
          y = _mm512_mask_or_epi32(y, nan_y, y, _mm512_set1_epi32(0x200));
        }
      } else {
        if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
          auto flush = [](__m512i bits) {
            auto tiny = _mm512_cmplt_epi32_mask(_mm512_and_si512(bits, _mm512_set1_epi32(0x7fff)),
                                                _mm512_set1_epi32(0x400));
            return _mm512_mask_and_epi32(bits, tiny, bits, _mm512_set1_epi32(0x8000));
          };
          x = flush(x);
          y = flush(y);
        }
        if (quiet_nan) {
          x = _mm512_mask_mov_epi32(
              x,
              _mm512_cmp_epi32_mask(_mm512_and_si512(x, _mm512_set1_epi32(32767)),
                                    _mm512_set1_epi32(0x7c00), _MM_CMPINT_GT),
              _mm512_or_si512(x, _mm512_set1_epi32(0x200)));
          y = _mm512_mask_mov_epi32(
              y,
              _mm512_cmp_epi32_mask(_mm512_and_si512(y, _mm512_set1_epi32(32767)),
                                    _mm512_set1_epi32(0x7c00), _MM_CMPINT_GT),
              _mm512_or_si512(y, _mm512_set1_epi32(0x200)));
        }
      }
      x = _mm512_xor_si512(x, _mm512_set1_epi32(mode & RJ_ARITH_ALU_NEG_A ? 32768 : 0));
      y = _mm512_xor_si512(y, _mm512_set1_epi32(mode & RJ_ARITH_ALU_NEG_B ? 32768 : 0));
      result = _mm512_or_si512(x, _mm512_slli_epi32(y, 16));
    }
    _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), result);
  }
  if constexpr (ReportStatus) {
    const uint32_t causes = (inv_any ? RJ_ARITH_EXCEPTION_INVALID : 0U) |
                            (den_any ? RJ_ARITH_EXCEPTION_INPUT_DENORM : 0U);
    if (causes) {
      *fp_status |= causes;
    }
  }
}

} // namespace

// Pack saturated bytes or selected FP16 halves. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
template <bool Saturate>
void pack_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                    const uint32_t *a, const uint32_t *b, bool quiet_nan, bool preserve_half,
                    uint32_t *fp_status) {
  if constexpr (!Saturate) {
    if (fp_status) {
      pack_impl<false, true>(flags, exec_mask, mode, d, a, b, quiet_nan, preserve_half, fp_status);
      return;
    }
  }
  pack_impl<Saturate, false>(flags, exec_mask, mode, d, a, b, quiet_nan, preserve_half, nullptr);
}

template void pack_x86_64_v4<true>(uint64_t, uint32_t, uint32_t, uint32_t *, const uint32_t *,
                                   const uint32_t *, bool, bool, uint32_t *);
template void pack_x86_64_v4<false>(uint64_t, uint32_t, uint32_t, uint32_t *, const uint32_t *,
                                    const uint32_t *, bool, bool, uint32_t *);

} // namespace rocjitsu::arith
