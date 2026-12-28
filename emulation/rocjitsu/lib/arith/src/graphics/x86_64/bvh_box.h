// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Four-child slab intersections, including parallel rays and ordered bounds.
#pragma once
#include "graphics/x86_64/bvh_rounding.h"
#include "rj_arith/detail/rj_arith_graphics.h"
#include <immintrin.h>
namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::bvh {
// Match scalar first-on-ties min/max, including unordered operands.
inline __m128 box_min(__m128 a, __m128 b) {
  return _mm_blendv_ps(a, b, _mm_cmp_ps(b, a, _CMP_LT_OQ));
}
inline __m128 box_max(__m128 a, __m128 b) {
  return _mm_blendv_ps(a, b, _mm_cmp_ps(a, b, _CMP_LT_OQ));
}
// Return valid-bound bits and near/far distances for each of a node's four children.
template <bool Exact>
inline unsigned box_distances(const uint32_t *node, bool half, const rj_internal_arith_bvh_ray &ray,
                              float *near_values, float *far_values, bool allow_unordered_entry) {
  auto near = _mm_set1_ps(-__builtin_inff()), far = _mm_set1_ps(__builtin_inff());
  auto valid = _mm_castsi128_ps(_mm_set1_epi32(-1));
  auto have_near = _mm_setzero_ps(), have_far = _mm_setzero_ps();
  const auto bound = [&](int axis) {
    if (half) {
      auto bits = _mm_setr_epi32(int(node[4 + axis / 2]), int(node[7 + axis / 2]),
                                 int(node[10 + axis / 2]), int(node[13 + axis / 2]));
      bits = _mm_and_si128(_mm_srli_epi32(bits, (axis & 1) * 16), _mm_set1_epi32(0xffff));
      return _mm_cvtph_ps(_mm_packus_epi32(bits, bits));
    }
    const auto value = _mm_castsi128_ps(_mm_setr_epi32(int(node[4 + axis]), int(node[10 + axis]),
                                                       int(node[16 + axis]), int(node[22 + axis])));
    return bvh_rounding::unpack(bvh_rounding::flush<Exact>(bvh_rounding::pack(value)));
  };
  for (int axis = 0; axis < 3; ++axis) {
    const auto lo = bound(axis), hi = bound(axis + 3), origin = _mm_set1_ps(ray.origin[axis]);
    if constexpr (!Exact) {
      valid = _mm_and_ps(valid, _mm_cmp_ps(lo, hi, _CMP_LE_OQ));
    }
    if constexpr (Exact) {
      using namespace bvh_rounding;
      const bool reverse = ray.inverse[axis] < 0;
      const auto distance = [&](__m128 face) {
        const auto delta = bvh_rounding::subtract<true>(pack(face), pack(origin));
        return unpack(bvh_rounding::multiply<true>(delta, broadcast(ray.inverse[axis])));
      };
      const auto enter = distance(reverse ? hi : lo), leave = distance(reverse ? lo : hi);
      have_near = _mm_or_ps(have_near, _mm_cmp_ps(enter, enter, _CMP_ORD_Q));
      have_far = _mm_or_ps(have_far, _mm_cmp_ps(leave, leave, _CMP_ORD_Q));
      near = box_max(near, enter);
      far = box_min(far, leave);
    } else if (__builtin_isinf(ray.inverse[axis])) {
      valid = _mm_and_ps(valid, _mm_and_ps(_mm_cmp_ps(lo, origin, _CMP_LE_OQ),
                                           _mm_cmp_ps(origin, hi, _CMP_LE_OQ)));
    } else {
      const auto inverse = _mm_set1_ps(ray.inverse[axis]);
      const auto lower = _mm_mul_ps(_mm_sub_ps(lo, origin), inverse),
                 upper = _mm_mul_ps(_mm_sub_ps(hi, origin), inverse);
      near = box_max(near, box_min(lower, upper));
      far = box_min(far, box_max(lower, upper));
    }
  }
  if constexpr (Exact) {
    if (allow_unordered_entry) {
      near = _mm_blendv_ps(_mm_set1_ps(__builtin_inff()), near, have_near);
    }
    valid = _mm_and_ps(valid, allow_unordered_entry ? have_far : _mm_and_ps(have_near, have_far));
  }
  _mm_storeu_ps(near_values, near);
  _mm_storeu_ps(far_values, far);
  return unsigned(_mm_movemask_ps(valid));
}
} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::bvh
