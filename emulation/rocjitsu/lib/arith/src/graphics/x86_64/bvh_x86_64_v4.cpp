// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 instruction-local RTZ intersection arithmetic.
#define RJ_ARITH_BVH_SIMD 1
#define RJ_ARITH_BVH_AVX512 1
#include "graphics/bvh.h"
#include "graphics/bvh_pair_kernel.h"
namespace rocjitsu::arith {
// Evaluate validated prefetched rays with the named CPU features.
void bvh_x86_64_v4(int lanes, uint64_t exec_mask, uint64_t fetch_mask, const void *nodes,
                   uint32_t node_stride, const rj_internal_arith_bvh_ray *rays,
                   const rj_internal_arith_bvh_controls &controls, uint32_t *result,
                   BvhModel model) {
  bvh::execute(lanes, exec_mask, fetch_mask, nodes, node_stride, rays, controls, result, model);
}
void bvh_pair_x86_64_v4(int lanes, uint64_t exec_mask, const void *nodes,
                        const rj_internal_arith_bvh_ray *rays,
                        const rj_internal_arith_bvh_controls &controls,
                        const rj_internal_arith_bvh_pair &pair,
                        rj_internal_arith_bvh_pair_result *result) {
  bvh::execute_pair(lanes, exec_mask, nodes, rays, controls, pair, result);
}
} // namespace rocjitsu::arith
