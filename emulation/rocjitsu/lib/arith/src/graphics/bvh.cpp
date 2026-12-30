// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Public BVH intersection validation, CPU dispatch and overlap-safe publication.
#include "graphics/bvh.h"
#include "common/validation.h"
#include "graphics/bvh_pair_kernel.h"
#include "rj_arith/detail/rj_arith_graphics.h"
#include "rj_cpu/rj_cpu.h"
namespace {
using namespace rocjitsu::arith;
bool valid_bvh_controls(const rj_internal_arith_bvh_controls &c) {
  return c.grow <= 255 && c.sort <= 3 && c.sort_enabled <= 1 && c.barycentrics <= 1 &&
         c.pointer_flags <= 1 && c.gfx12 <= 1 && c.sort_triangles_first <= c.gfx12 &&
         c.box_node_64b <= c.gfx12;
}

// Validate before accessing operands and compute every result before committing D.
template <int Lanes, BvhModel Model = BvhModel::Gfx1100>
int execute(uint64_t flags, ExecMask<Lanes> exec_mask, uint64_t mode, uint32_t *const *d,
            const void *nodes, uint32_t node_stride, ExecMask<Lanes> fetch_mask,
            const rj_internal_arith_bvh_ray *rays, const rj_internal_arith_bvh_controls *controls) {
  if (int error = validate(flags, mode)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if (!valid_bvh_controls(*controls) ||
      (Model == BvhModel::Gfx1030 &&
       (controls->pointer_flags || controls->sort || controls->gfx12))) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if constexpr (Model == BvhModel::Gfx1030) {
    // Failed fetches only supply a tag. RDNA2 has no per-ray pointer controls.
    for (auto mask = exec_mask & fetch_mask; mask; mask &= mask - 1) {
      if (rays[__builtin_ctzll(mask)].flags) {
        return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
      }
    }
  }
  uint32_t result[4 * Lanes];
  auto kernel = bvh::execute;
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    kernel = bvh_x86_64_v4;
  } else
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
      if (cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    kernel = bvh_x86_64_v3;
  }
#endif
  const BvhModel selected = controls->gfx12 ? BvhModel::Gfx1150Plus : Model;
  kernel(Lanes, exec_mask, fetch_mask, nodes, node_stride, rays, *controls, result,
         is_exact(flags) ? selected : BvhModel::Loose);
  if (exec_mask == ~ExecMask<Lanes>(0)) {
    for (int i = 0; i < 4; ++i) {
      __builtin_memcpy(d[i], result + i * Lanes, Lanes * sizeof(uint32_t));
    }
  } else {
    for (int lane = 0; lane < Lanes; ++lane) {
      if ((exec_mask >> lane) & 1) {
        for (int i = 0; i < 4; ++i) {
          d[i][lane] = result[i * Lanes + lane];
        }
      }
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace
// Compute gfx11 IMAGE_BVH_INTERSECT_RAY from prefetched memory operands.
int rj_internal_arith_image_bvh_intersect_ray_w32(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const void *nodes, uint32_t node_stride,
                                                  uint32_t fetch_mask,
                                                  const rj_internal_arith_bvh_ray *rays,
                                                  const rj_internal_arith_bvh_controls *controls) {
  return execute<32>(flags, exec_mask, instruction_flags, d, nodes, node_stride, fetch_mask, rays,
                     controls);
}
// Compute gfx11 IMAGE_BVH_INTERSECT_RAY from prefetched memory operands.
int rj_internal_arith_image_bvh_intersect_ray_w64(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const void *nodes, uint32_t node_stride,
                                                  uint64_t fetch_mask,
                                                  const rj_internal_arith_bvh_ray *rays,
                                                  const rj_internal_arith_bvh_controls *controls) {
  return execute<64>(flags, exec_mask, instruction_flags, d, nodes, node_stride, fetch_mask, rays,
                     controls);
}

// Use the gfx1030 intersection rules for bit-exact RDNA 2 requests.
int rj_internal_arith_image_bvh_intersect_ray_w32_gfx1030(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const void *nodes, uint32_t node_stride, uint32_t fetch_mask,
    const rj_internal_arith_bvh_ray *rays, const rj_internal_arith_bvh_controls *controls) {
  return execute<32, BvhModel::Gfx1030>(flags, exec_mask, instruction_flags, d, nodes, node_stride,
                                        fetch_mask, rays, controls);
}
int rj_internal_arith_image_bvh_intersect_ray_w64_gfx1030(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const void *nodes, uint32_t node_stride, uint64_t fetch_mask,
    const rj_internal_arith_bvh_ray *rays, const rj_internal_arith_bvh_controls *controls) {
  return execute<64, BvhModel::Gfx1030>(flags, exec_mask, instruction_flags, d, nodes, node_stride,
                                        fetch_mask, rays, controls);
}

// Use the gfx1151 intersection rules for bit-exact RDNA 3.5 requests.
int rj_internal_arith_image_bvh_intersect_ray_w32_gfx1150(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const void *nodes, uint32_t node_stride, uint32_t fetch_mask,
    const rj_internal_arith_bvh_ray *rays, const rj_internal_arith_bvh_controls *controls) {
  return execute<32, BvhModel::Gfx1150Plus>(flags, exec_mask, instruction_flags, d, nodes,
                                            node_stride, fetch_mask, rays, controls);
}
int rj_internal_arith_image_bvh_intersect_ray_w64_gfx1150(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const void *nodes, uint32_t node_stride, uint64_t fetch_mask,
    const rj_internal_arith_bvh_ray *rays, const rj_internal_arith_bvh_controls *controls) {
  return execute<64, BvhModel::Gfx1150Plus>(flags, exec_mask, instruction_flags, d, nodes,
                                            node_stride, fetch_mask, rays, controls);
}

namespace {
template <int Lanes>
int execute_pair(uint64_t flags, ExecMask<Lanes> exec_mask, uint64_t mode,
                 rj_internal_arith_bvh_pair_result *dst, const void *nodes,
                 const rj_internal_arith_bvh_ray *rays,
                 const rj_internal_arith_bvh_controls *controls,
                 const rj_internal_arith_bvh_pair *pair) {
  if (int error = validate(flags, mode)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if (!valid_bvh_controls(*controls) || !controls->gfx12 || pair->wide_sort > 1 || pair->bvh8 > 1) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  for (auto mask = exec_mask; mask; mask &= mask - 1) {
    const unsigned lane = __builtin_ctzll(mask);
    if ((((pair->fetch[0] >> lane) & 1) && rays[lane].node_type > bvh::Instance) ||
        (((pair->fetch[1] >> lane) & 1) && pair->second_type[lane] > bvh::Box32)) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
  }
  auto kernel = bvh::execute_pair;
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    kernel = bvh_pair_x86_64_v4;
  } else
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
      if (cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    kernel = bvh_pair_x86_64_v3;
  }
#endif
  rj_internal_arith_bvh_pair_result result[Lanes]{};
  kernel(Lanes, exec_mask, nodes, rays, *controls, *pair, result);
  for (auto mask = exec_mask; mask; mask &= mask - 1) {
    const unsigned lane = __builtin_ctzll(mask);
    dst[lane] = result[lane];
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

uint64_t rj_internal_arith_gfx12_bvh_instance_lanes(uint64_t fetch,
                                                    const rj_internal_arith_bvh_ray *rays) {
  uint64_t instances = 0;
  for (auto mask = fetch; mask; mask &= mask - 1) {
    const unsigned lane = __builtin_ctzll(mask);
    if (rays[lane].node_type == bvh::Instance) {
      auto ray = rays[lane];
      ray.inverse[0] = ray.inverse[1] = ray.inverse[2] = 0.0f;
      if (!bvh::discards_all_opacities(ray.flags) && bvh::prepare_ray(ray)) {
        instances |= uint64_t{1} << lane;
      }
    }
  }
  return instances;
}

int rj_internal_arith_image_bvh_pair_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags,
                                               rj_internal_arith_bvh_pair_result *result,
                                               const void *nodes,
                                               const rj_internal_arith_bvh_ray *rays,
                                               const rj_internal_arith_bvh_controls *controls,
                                               const rj_internal_arith_bvh_pair *pair) {
  return execute_pair<32>(flags, exec_mask, instruction_flags, result, nodes, rays, controls, pair);
}
int rj_internal_arith_image_bvh_pair_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags,
                                               rj_internal_arith_bvh_pair_result *result,
                                               const void *nodes,
                                               const rj_internal_arith_bvh_ray *rays,
                                               const rj_internal_arith_bvh_controls *controls,
                                               const rj_internal_arith_bvh_pair *pair) {
  return execute_pair<64>(flags, exec_mask, instruction_flags, result, nodes, rays, controls, pair);
}
