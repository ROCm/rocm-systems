// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "graphics/bvh_kernel.h"
#include "math/rcp_model.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::bvh {

// Inherit opacity overrides and culling, but take double-sidedness from
// the instance. A double-sided parent contributes neither face cull.
inline uint32_t instance_flags(uint32_t parent, uint32_t child) {
  const uint32_t force = parent & (ForceOpaque | ForceNonOpaque);
  if (force == ForceOpaque || force == ForceNonOpaque) {
    child = (child & ~(ForceOpaque | ForceNonOpaque)) | force;
  }
  const uint32_t cull = (parent & DoubleSided) ? 0u : (CullBack | CullFront);
  return (child ^ (parent & Flip)) |
         (parent & (CullOpaque | CullNonOpaque | SkipTriangles | SkipProcedural | cull));
}

// The GFX12 instance unit uses a balanced sum of truncated products,
// independent of guest FP mode. The translation applies only to the origin.
inline uint32_t transform_component(Node row, const float *xyz, bool translate) {
  const auto term = [&](unsigned i) { return multiply(flush(bit_cast<float>(row[i])), xyz[i]); };
  const float xy = add(term(0), term(1));
  const float w = multiply(flush(bit_cast<float>(row[3])), translate ? 1.0f : 0.0f);
  const float zw = add(term(2), w);
  const float v = add(xy, zw);
  return __builtin_isnan(v) ? 0xffc00000u : v == 0.0f ? 0u : bit_cast<uint32_t>(v);
}

inline void transform_instance(Node node, const Ray &ray, unsigned mask,
                               rj_internal_arith_bvh_pair_result &result) {
  result.transformed = 1;
  for (unsigned i = 0; i < 3; ++i) {
    result.origin[i] = transform_component(node + 4 * i, ray.origin, true);
    result.direction[i] = transform_component(node + 4 * i, ray.direction, false);
  }
  result.words[2] = node[12];
  result.words[3] = (node[13] & 0x3fffffu) | (instance_flags(ray.flags, node[13] >> 22) << 22);
  result.words[6] = node[15] & 0xffffffu;
  result.words[7] = (mask & (node[15] >> 24)) ? node[14] : kInvalidNode;
}

inline void sort_box_pair(uint32_t *children, float *keys, unsigned boxes,
                          const rj_internal_arith_bvh_controls &controls,
                          const rj_internal_arith_bvh_pair &pair) {
  const auto priority = [&](unsigned slot) {
    const uint32_t child = children[slot];
    return child == kInvalidNode            ? 3
           : !controls.sort_triangles_first ? 0
                                            : child_priority(child, pair.bvh8);
  };
  const auto order = [&](unsigned i, unsigned j) {
    const auto a = priority(i), b = priority(j);
    if (a > b || (a == b && keys[i] > keys[j])) {
      swap(children[i], children[j]);
      swap(keys[i], keys[j]);
    }
  };
  if (boxes & 1) {
    sort_four(order, 0);
  }
  if (boxes & 2) {
    sort_four(order, 4);
  }
  // Each four-child network runs first. Wide sorting then merges the
  // two sorted halves without interleaving a box with triangle results.
  if (pair.wide_sort && boxes == 3) {
    for (unsigned i = 0; i < 4; ++i) {
      order(i, i + 4);
    }
    order(2, 4);
    order(3, 5);
    order(1, 2);
    order(3, 4);
    order(5, 6);
  }
}

inline void intersect_pair(int lanes, unsigned lane, const void *nodes, Ray ray,
                           const rj_internal_arith_bvh_controls &controls,
                           const rj_internal_arith_bvh_pair &pair,
                           rj_internal_arith_bvh_pair_result &out) {
  for (uint32_t &word : out.words) {
    word = kInvalidNode;
  }
  const unsigned tags[] = {ray.node_type, pair.second_type[lane]};
  const auto valid = [&](unsigned i) {
    return ((pair.fetch[i] >> lane) & 1) && !(tags[i] <= Triangle3 && culls_both_faces(ray.flags));
  };
  if ((!valid(0) && !valid(1)) || discards_all_opacities(ray.flags)) {
    return;
  }
  // The paired ray unit takes the reciprocal before flushing the
  // direction. Zero maps to infinity. A nonzero subnormal saturates
  // to the largest finite value of the same sign.
  for (unsigned i = 0; i < 3; ++i) {
    const uint32_t direction = bit_cast<uint32_t>(ray.direction[i]);
    const uint32_t mag = direction & 0x7fffffffu;
    const uint32_t inverse = mag && mag < 0x800000u ? (direction & 0x80000000u) | 0x7f7fffffu
                                                    : rcp_f32_bits(direction, true);
    ray.inverse[i] = bit_cast<float>(inverse);
  }
  if (!prepare_ray(ray)) {
    return;
  }
  unsigned boxes = 0;
  float keys[8]{};
  for (unsigned i = 0; i < 2; ++i) {
    ray.node_type = tags[i];
    uint32_t *dst = out.words + 4 * i;
    if (!valid(i)) {
      // If just one triangle cannot be fetched, its sibling still
      // runs, and the missing triangle returns an ordinary miss.
      if (tags[i] <= Triangle3) {
        dst[0] = bit_cast<uint32_t>(kInfinity);
        dst[1] = bit_cast<uint32_t>(1.0f);
        dst[2] = controls.barycentrics ? 0u : kInvalidNode;
        dst[3] = 0;
      } else if (tags[i] == Box16 || tags[i] == Box32) {
        // Wide sorting still merges across the empty slot. Children
        // from the second box can move to the first result quartet.
        boxes |= 1u << i;
      }
      continue;
    }
    uint32_t node[32];
    const auto offset = (i * lanes + lane) * 128;
    __builtin_memcpy(node, static_cast<const unsigned char *>(nodes) + offset,
                     tags[i] == Box32 ? 128 : 64);
    if (tags[i] == Instance) {
      transform_instance(node, ray, pair.instance_mask[lane], out);
      return;
    }
    if (tags[i] <= Triangle3) {
      const auto t = triangle<true>(node, controls, ray, false);
      __builtin_memcpy(dst, t.data(), 4 * sizeof(uint32_t));
      out.words[8 + i] = node[14];
    } else {
      BoxMasks masks{};
      if (tags[i] == Box16 && controls.box_node_64b) {
        masks = expand_high_precision_box(node, pair.bvh8);
        ray.node_type = Box32;
      }
      const auto hit = box_hits<true>(node, controls, ray, BvhModel::Gfx1150Plus, masks);
      __builtin_memcpy(dst, hit.children.data(), 4 * sizeof(uint32_t));
      __builtin_memcpy(keys + 4 * i, hit.keys.data(), 4 * sizeof(float));
      boxes |= 1u << i;
    }
  }
  if (boxes && controls.sort_enabled) {
    sort_box_pair(out.words, keys, boxes, controls, pair);
  }
}

inline void execute_pair(int lanes, uint64_t exec_mask, const void *nodes,
                         const rj_internal_arith_bvh_ray *rays,
                         const rj_internal_arith_bvh_controls &controls,
                         const rj_internal_arith_bvh_pair &pair,
                         rj_internal_arith_bvh_pair_result *result) {
  for (auto mask = exec_mask; mask; mask &= mask - 1) {
    const unsigned lane = __builtin_ctzll(mask);
    intersect_pair(lanes, lane, nodes, rays[lane], controls, pair, result[lane]);
  }
}
} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::bvh
