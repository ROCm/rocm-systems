// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Four-child box and triangle arithmetic, instantiated in isolated ISA domains.
// Fetching, address validation and register publication belong to rocjitsu.
#pragma once
#include "common/bits.h"
#include "common/compiler.h"
#include "common/float_encoding.h"
#include "graphics/bvh.h"
#include "graphics/rounding.h"
#include "rj_arith/detail/rj_arith_graphics.h"
#if defined(RJ_ARITH_BVH_SIMD)
#include "graphics/x86_64/bvh_box.h"
#include "graphics/x86_64/bvh_rounding.h"
#endif
namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::bvh {
enum BvhNodeType { Triangle0, Triangle1, Triangle2, Triangle3, Box16, Box32, Instance, Procedural };
// Exchange values without standard-library symbols shared by different ISA objects.
template <typename T> inline void swap(T &a, T &b) {
  T copy = a;
  a = b;
  b = copy;
}
// Fixed-size geometry storage whose methods are local to this CPU compilation domain.
template <typename T, int Count> struct Array {
  T values[Count];
  // Access a component; i is within the fixed extent.
  constexpr T &operator[](int i) { return values[i]; }
  // Access a read-only component within the extent.
  constexpr const T &operator[](int i) const { return values[i]; }
  // Return the compile-time extent.
  constexpr int size() const { return Count; }
  // Expose contiguous component storage.
  constexpr T *data() { return values; }
  // Expose read-only contiguous storage.
  constexpr const T *data() const { return values; }
};
using Vector3 = Array<float, 3>;
using BvhResultWords = Array<uint32_t, 4>;
using Node = const uint32_t *;
using Ray = rj_internal_arith_bvh_ray;
constexpr auto kInvalidNode = UINT32_MAX;
constexpr auto kInfinity = __builtin_inff();

// RTIP2 pointer flags occupy bits 54..63 of a tagged 64-bit node pointer.
enum RayFlag {
  ForceOpaque = 1,
  ForceNonOpaque = 2,
  DoubleSided = 4,
  Flip = 8,
  CullBack = 16,
  CullFront = 32,
  CullOpaque = 64,
  CullNonOpaque = 128,
  SkipTriangles = 256,
  SkipProcedural = 512
};

// The GFX10.3 through GFX12 four-child intersection path uses RTZ and flushes FP32 subnormals on
// input and after each arithmetic step, independently of guest MODE.
template <bool Exact = true> inline float flush(float value) {
  const uint32_t bits = bit_cast<uint32_t>(value);
  return Exact && !(bits & 0x7f800000) ? bit_cast<float>(bits & 0x80000000u) : value;
}

template <bool Exact = true> inline float add(float a, float b) {
  return flush<Exact>(graphics_rounding::add_f32(a, b, 3));
}

template <bool Exact = true> inline float subtract(float a, float b) {
  return flush<Exact>(graphics_rounding::subtract_f32(a, b, 3));
}

template <bool Exact = true> inline float multiply(float a, float b) {
  return flush<Exact>(graphics_rounding::multiply_f32(a, b, 3));
}

inline bool culls_both_faces(uint32_t flags) {
  return (flags & (CullBack | CullFront | DoubleSided)) == (CullBack | CullFront);
}

// Invalid rays discard the entire node, including triangle ID and barycentrics.
inline bool prepare_ray(Ray &ray) {
  if (__builtin_isnan(ray.extent)) {
    return false;
  }
  ray.extent = flush(ray.extent);
  for (int axis = 0; axis < 3; ++axis) {
    if (!__builtin_isfinite(ray.origin[axis]) || __builtin_isnan(ray.direction[axis]) ||
        __builtin_isnan(ray.inverse[axis])) {
      return false;
    }
    ray.origin[axis] = flush(ray.origin[axis]);
    ray.direction[axis] = flush(ray.direction[axis]);
    ray.inverse[axis] = flush(ray.inverse[axis]);
  }
  if (culls_both_faces(ray.flags)) {
    ray.flags |= SkipTriangles;
  }
  return true;
}

// On W7900, forcing and culling the same opacity discards every node type before intersection.
// Setting both force flags leaves opacity unchanged; both cull flags discard either opacity.
inline bool discards_all_opacities(uint32_t flags) {
  const unsigned force = flags & (ForceOpaque | ForceNonOpaque);
  const unsigned cull = flags & (CullOpaque | CullNonOpaque);
  return cull == (CullOpaque | CullNonOpaque) || (force == ForceOpaque && (cull & CullOpaque)) ||
         (force == ForceNonOpaque && (cull & CullNonOpaque));
}

// Test opacity and primitive-type culling before evaluating a child box.
inline bool culled_child(uint32_t flags, uint32_t pointer, uint32_t metadata, bool gfx12) {
  const unsigned force = flags & (ForceOpaque | ForceNonOpaque);
  // gfx12 uses only the child metadata for primitive culling. A triangle tag
  // can describe a procedural primitive in a triangle slot.
  const auto type = BvhNodeType(pointer & 7);
  return ((metadata & 1) && force != ForceNonOpaque && (flags & CullOpaque)) ||
         ((metadata & 2) && force != ForceOpaque && (flags & CullNonOpaque)) ||
         (((metadata & 4) || (!gfx12 && type <= BvhNodeType::Triangle3)) &&
          (flags & SkipTriangles)) ||
         (((metadata & 8) || (!gfx12 && type == BvhNodeType::Procedural)) &&
          (flags & SkipProcedural));
}

// The intersection unit adds GROW units of the last distance's least significant bit.
// Crossing a power of two doubles the spacing. Discard a partial step.
inline float grow_box_distance(float last, unsigned grow) {
  if (!(last > 0) || last == kInfinity) {
    return last;
  }
  const uint32_t bits = bit_cast<uint32_t>(last);
  const uint32_t to_next_exponent = 0x800000u - (bits & 0x7fffffu);
  const uint32_t steps =
      grow <= to_next_exponent ? grow : to_next_exponent + (grow - to_next_exponent) / 2;
  return bit_cast<float>(minimum(bits + steps, 0x7f7fffffu));
}

// A gfx12 high-precision 64-byte box stores a common exponent per axis
// and a sign plus 17 mantissa bits per plane. Reconstruct the outer
// endpoint of each quantization interval.
inline uint32_t high_precision_bound(uint32_t plane, unsigned exponent, bool upper) {
  const uint32_t sign = (plane & 0x20000u) << 14;
  const uint32_t mantissa = plane & 0x1ffffu;
  const bool outward = bool(sign) != upper;
  if (!mantissa) {
    const uint32_t last = exponent > 17 ? ((exponent - 16) << 23) - 1 : 0x7fffffu;
    return sign | (outward ? last : 0);
  }
  const unsigned shift = minimum(exponent, unsigned(__builtin_clz(mantissa) - 15));
  exponent -= shift;
  const unsigned discarded = 7 + shift;
  const uint32_t tail = outward && exponent != 255 ? (1u << discarded) - 1 : 0;
  return sign | (exponent << 23) | ((mantissa << discarded) & 0x7fffffu) | tail;
}

struct BoxMasks {
  unsigned shared = 0; // Bit i means child i shares its predecessor's pointer.
  unsigned disabled = 0;
};

// Expand the 80-bit header and 24 consecutive 18-bit planes to the
// Box32 layout shared by the scalar and SIMD intersection kernels.
inline BoxMasks expand_high_precision_box(uint32_t (&node)[32], bool eight = false) {
  uint32_t packed[16];
  __builtin_memcpy(packed, node, sizeof(packed));
  uint32_t base = packed[0] << 3;
  const unsigned tags = (packed[0] >> 29) | (packed[1] << 3);
  const unsigned flags = (packed[1] >> 9) & 0x7fffu;
  const unsigned exponents = (packed[1] >> 24) | (packed[2] << 8);
  auto unpack = [&](unsigned i) {
    const unsigned start = 80 + i * 18;
    const unsigned shift = start % 32;
    uint32_t plane = packed[start / 32] >> shift;
    if (shift > 14) {
      plane |= packed[start / 32 + 1] << (32 - shift);
    }
    return plane & 0x3ffffu;
  };
  // Reversed Y planes in child zero enable shared pointers. Compare the
  // signed 17-bit magnitudes before expanding the quantization intervals.
  const auto magnitude = [](unsigned plane) {
    return (plane & 0x20000u) ? -int(plane & 0x1ffffu) : int(plane);
  };
  const bool compact = magnitude(unpack(1)) > magnitude(unpack(4));
  BoxMasks masks{};
  node[28] = 0;
  for (unsigned i = 0; i < 4; ++i) {
    const unsigned tag = (tags >> (3 * i)) & 7;
    unsigned metadata = (flags >> (4 * i)) & 15u;
    if (compact && i && tag == 7) {
      masks.shared |= 1u << i;
      node[i] = node[i - 1];
      metadata = (node[28] >> (8 * (i - 1))) & 15u;
    } else {
      node[i] = base | tag;
      // Pointers count eight-byte units. BVH8 tags 2 and 3 are pairs of boxes.
      base += eight && tag == 2                                        ? 32
              : (eight && tag == 3) || tag == Box32 || tag == Instance ? 16
                                                                       : 8;
    }
    node[28] |= metadata << (8 * i);
    if (!(unpack(6 * i) & 0x20000u) && (unpack(6 * i + 3) & 0x20000u)) {
      masks.disabled |= 1u << i;
    }
  }
  for (unsigned i = 0; i < 24; ++i) {
    const unsigned plane = unpack(compact && (i == 1 || i == 4) ? 5 - i : i);
    const unsigned exponent = (exponents >> (8 * (i % 3))) & 255;
    node[4 + i] = high_precision_bound(plane, exponent, i % 6 >= 3);
  }
  return masks;
}

// GFX1100 keeps the low eight exponent bits and a truncated significand
// for the final slab, even when an exceptional operand makes its IEEE
// classification infinite. Inf or NaN contributes exponent -128.
inline int64_t gfx1100_endpoint(float face, float origin, float inverse) {
  const auto significand = [](float x) -> double {
    if (__builtin_isfinite(x)) {
      return x;
    }
    const auto bits = bit_cast<uint32_t>(x);
    const double y = (0x800000u | (bits & 0x7fffffu)) * 0x1p-151;
    return bits >> 31 ? -y : y;
  };
  const double a = significand(face), b = origin;
  double distance = __builtin_fabs(a - b);
  // The slab difference rounds toward zero to FP32 before multiplication.
  // Opposite finite extremes can exceed the largest finite magnitude.
  if (distance > 0x1.fffffep127) {
    distance = 0x1.fffffep127;
  }
  if (!distance) {
    return -1;
  }
  // Even the smallest subtracted term lowers a truncated significand.
  uint64_t bits = bit_cast<uint64_t>(distance);
  if (a * b > 0 && (distance >= __builtin_fabs(a) && distance >= __builtin_fabs(b))) {
    --bits;
  }
  distance = bit_cast<double>(bits & (~uint64_t{0} << 29));
  const auto encoded = bit_cast<uint32_t>(inverse);
  // A subnormal inverse flushes for the hit test but contributes its
  // raw fraction with an implicit leading one to the exceptional key.
  const double factor = !(encoded & 0x7f800000u) ? (0x800000u | (encoded & 0x7fffffu)) * 0x1p-150
                                                 : __builtin_fabs(significand(inverse));
  const double product = distance * factor;
  if (product >= 0x1.fffffep127) {
    return 0x7fffffff;
  }
  return ((bit_cast<uint64_t>(product) >> 29) - (uint64_t{1023 - 128} << 23)) & 0x7fffffff;
}

// Non-finite GFX1100 length and midpoint keys have two orderings.
// When both distances are infinite, the last slab determines whether
// the unordered key precedes zero and -Inf or follows them.
inline bool gfx1100_early_key(Node node, unsigned child, const Ray &ray, unsigned sort,
                              float raw_inverse_z) {
  const float inverse = ray.inverse[2];
  const auto endpoint = [&](bool exit) {
    const unsigned i = 6 * child + (exit != (inverse < 0) ? 5 : 2);
    const float face = ray.node_type == Box16
                           ? f16_to_float(uint16_t(node[4 + i / 2] >> ((i & 1) * 16)))
                           : flush(bit_cast<float>(node[4 + i]));
    return gfx1100_endpoint(face, ray.origin[2], raw_inverse_z);
  };
  return sort == 1 ? endpoint(true) >= (1 << 23) : endpoint(false) > endpoint(true);
}

inline bool gfx1100_less(float a, float b, bool early_key, bool earlier_child) {
  const bool unordered_a = __builtin_isnan(a), unordered_b = __builtin_isnan(b);
  if (unordered_a || unordered_b) {
    if (unordered_a && unordered_b) {
      return false;
    }
    const float other = unordered_a ? b : a;
    if (other == kInfinity) {
      return unordered_a;
    }
    if (!early_key && (other == 0 || other == -kInfinity)) {
      return unordered_b;
    }
    return earlier_child;
  }
  if (a < 0 && b < 0 && (a == -kInfinity) != (b == -kInfinity)) {
    return earlier_child;
  }
  return a < b;
}

// Pairwise comparisons can form a cycle on GFX1100. Earlier slots
// take precedence, with equal keys ordered by the four-input network.
// Partition each remaining group around its earliest child. Two bits
// per pivot keep later comparisons from changing an earlier decision.
template <typename Less>
inline void resolve_gfx1100_order(BvhResultWords &slots, Less less, unsigned count) {
  int rank[4]{};
  for (unsigned pivot = 0; pivot < 3; ++pivot) {
    unsigned a = 0;
    while (a < count && slots[a] != pivot) {
      ++a;
    }
    if (a == count) {
      continue;
    }
    for (unsigned b = 0; b < count; ++b) {
      if (a != b && rank[b] == rank[a]) {
        const bool before = less(slots[b], pivot) || (b < a && !less(pivot, slots[b]));
        rank[b] += (before ? -1 : 1) * (16 >> (2 * pivot));
      }
    }
  }
  for (unsigned j = 1; j < count; ++j) {
    for (unsigned i = j; i && rank[i] < rank[i - 1]; --i) {
      swap(rank[i], rank[i - 1]);
      swap(slots[i], slots[i - 1]);
    }
  }
}

struct BoxHits {
  BvhResultWords children;
  Array<float, 4> keys;
};

inline unsigned child_priority(uint32_t child, bool eight) {
  const unsigned tag = child & 7;
  return tag == Triangle1 ? 0 : tag <= (eight ? Triangle1 : Triangle3) ? 1 : 2;
}

template <typename Order> inline void sort_four(Order order, unsigned i) {
  order(i, i + 2);
  order(i + 1, i + 3);
  order(i, i + 1);
  order(i + 2, i + 3);
  order(i + 1, i + 2);
}

// Compute four hits and their keys before sorting one or two nodes.
template <bool Exact>
inline BoxHits box_hits(const Node &node, const rj_internal_arith_bvh_controls &resource,
                        const Ray &ray, BvhModel model, BoxMasks masks) {
  const bool gfx1100 = Exact && model == BvhModel::Gfx1100;
  const bool allow_unordered_entry = gfx1100 || model == BvhModel::Gfx1030;
  const bool half = ray.node_type == BvhNodeType::Box16;
  BvhResultWords children{};
  Array<float, 4> keys{};
#if defined(RJ_ARITH_BVH_SIMD)
  float near_values[4], far_values[4];
  const unsigned valid =
      box_distances<Exact>(node, half, ray, near_values, far_values, allow_unordered_entry);
#endif
  for (int child_index = 0; child_index < children.size(); ++child_index) {
    children[child_index] = kInvalidNode;
    keys[child_index] = kInfinity;
    if ((masks.disabled & (1u << child_index)) || node[child_index] == kInvalidNode ||
        culled_child(ray.flags, node[child_index], half ? 0 : node[28] >> (8 * child_index),
                     resource.gfx12)) {
      continue;
    }
#if defined(RJ_ARITH_BVH_SIMD)
    if (!((valid >> child_index) & 1)) {
      continue;
    }
    const float near = near_values[child_index], far = far_values[child_index];
#else
    // Bounding boxes store min.xyz, max.xyz starting at byte 16.
    const auto bound = [&](int bound_component) {
      const int bound_index = 6 * child_index + bound_component;
      if (half) {
        return f16_to_float(uint16_t(node[4 + bound_index / 2] >> ((bound_index & 1) * 16)));
      }
      return flush<Exact>(bit_cast<float>(node[4 + bound_index]));
    };
    float near = -kInfinity, far = kInfinity;
    bool have_near = false, have_far = false;
    for (int axis = 0; axis < 3; ++axis) {
      const float lo = bound(axis), hi = bound(axis + 3);
      // RDNA clips the rounded distances even for a reversed slab.
      if (!Exact && !(lo <= hi)) {
        near = kInfinity;
        far = -kInfinity;
        break;
      }
      if (!Exact && __builtin_isinf(ray.inverse[axis])) {
        if (!(lo <= ray.origin[axis] && ray.origin[axis] <= hi)) {
          near = kInfinity;
          far = -kInfinity;
          break;
        }
        continue;
      }
      if constexpr (Exact) {
        // Order the faces before intersecting. For a parallel ray on a
        // face, the resulting 0 * Inf leaves that endpoint unconstrained.
        const float inverse = ray.inverse[axis];
        const bool reverse = inverse < 0;
        const auto distance = [&](float face) {
          return multiply(subtract(face, ray.origin[axis]), inverse);
        };
        const float enter = distance(reverse ? hi : lo), leave = distance(reverse ? lo : hi);
        have_near |= !__builtin_isnan(enter);
        have_far |= !__builtin_isnan(leave);
        near = maximum(near, enter);
        far = minimum(far, leave);
      } else {
        const float lower_bound_distance = (lo - ray.origin[axis]) * ray.inverse[axis];
        const float upper_bound_distance = (hi - ray.origin[axis]) * ray.inverse[axis];
        near = maximum(near, minimum(lower_bound_distance, upper_bound_distance));
        far = minimum(far, maximum(lower_bound_distance, upper_bound_distance));
      }
    }
    // GFX10.3 and GFX11.0 use +Inf for three unordered entry distances.
    // An infinite extent and exit can still admit that child.
    if (Exact && allow_unordered_entry && !have_near) {
      near = kInfinity;
    }
    if (Exact && ((!allow_unordered_entry && !have_near) || !have_far)) {
      continue;
    }
#endif
    const float first = maximum(0.0f, near), last = minimum(ray.extent, far);
    const float limit =
        Exact ? grow_box_distance(last, resource.grow) : last * (1.0f + resource.grow * 0x1p-24f);
    if (first <= limit) {
      children[child_index] = node[child_index];
    }
    if (children[child_index] != kInvalidNode || (masks.shared & (2u << child_index))) {
      // The intersection unit truncates and flushes the sort keys like the slab distances.
      float key = first;
      if (resource.sort == 1) {
        key = Exact ? subtract(first, last) : first - last;
      } else if (resource.sort == 2) {
        key = Exact ? add(near, far) : near + far;
      }
      // GFX11.5 and GFX12 tie an unordered key with positive infinity.
      keys[child_index] = Exact && !gfx1100 && __builtin_isnan(key) ? kInfinity : key;
    }
  }
  // Any hit in the group returns its first pointer. Keep the first
  // slab's sort key even if only a later slab intersected the ray.
  for (unsigned i = 3; i && masks.shared; --i) {
    if ((masks.shared & (1u << i)) && children[i] != kInvalidNode) {
      children[i - 1] = children[i];
      children[i] = kInvalidNode;
    }
  }
  return {children, keys};
}

template <bool Exact>
inline BvhResultWords box(const Node &node, const rj_internal_arith_bvh_controls &resource,
                          const Ray &ray, BvhModel model, BoxMasks masks, float raw_inverse_z) {
  const auto [children, keys] = box_hits<Exact>(node, resource, ray, model, masks);
  const bool gfx1100 = Exact && model == BvhModel::Gfx1100;
  if (resource.sort_enabled) {
    unsigned early_keys = 0;
    bool exceptional = false;
    if (gfx1100 && (resource.sort == 1 || resource.sort == 2)) {
      for (unsigned i = 0; i < 4; ++i) {
        if (__builtin_isnan(keys[i])) {
          exceptional = true;
          if (gfx1100_early_key(node, i, ray, resource.sort, raw_inverse_z)) {
            early_keys |= 1u << i;
          }
        }
        exceptional |= keys[i] == -kInfinity;
      }
    }
    BvhResultWords slots{0, 1, 2, 3};
    // GPURT's four-input sorting network defines tie order, including missed children.
    const auto less = [&](int a, int b) {
      if (resource.sort_triangles_first) {
        // gfx1201 gives tag 1 priority over the other triangle tags.
        const unsigned pa = child_priority(children[a], false);
        const unsigned pb = child_priority(children[b], false);
        if (pa != pb) {
          return pa < pb;
        }
      }
      if (exceptional) {
        const bool early = early_keys & ((1u << a) | (1u << b));
        return gfx1100_less(keys[a], keys[b], early, a < b);
      }
      return keys[a] < keys[b];
    };
    const auto order = [&](unsigned i, unsigned j) {
      const unsigned a = slots[i], b = slots[j];
      if (children[a] == kInvalidNode || (children[b] != kInvalidNode && less(b, a))) {
        swap(slots[i], slots[j]);
      }
    };
    sort_four(order, 0);
    if (exceptional) {
      unsigned count = 0;
      while (count < 4 && children[slots[count]] != kInvalidNode) {
        ++count;
      }
      resolve_gfx1100_order(slots, less, count);
    }
    return {children[slots[0]], children[slots[1]], children[slots[2]], children[slots[3]]};
  }
  return children;
}

// Intersect a tagged triangle with inherited stepwise RTZ and edge coverage.
template <bool Exact>
inline BvhResultWords triangle(const Node &node, const rj_internal_arith_bvh_controls &resource,
                               const Ray &ray, bool gfx1030) {
  const int triangle_index = static_cast<int>(ray.node_type);
  const unsigned control = (node[15] >> (8 * triangle_index)) & 255;
  const unsigned force = ray.flags & (ForceOpaque | ForceNonOpaque);
  const bool opaque = force == ForceOpaque || ((control & 128) && force != ForceNonOpaque);
  const bool cull_opacity = ray.flags & (opaque ? CullOpaque : CullNonOpaque);
  const bool gfx12_flags = resource.gfx12 && resource.pointer_flags;
  if (gfx12_flags && (control & 64)) {
    // A procedural primitive returns a candidate at zero distance without
    // testing the vertices. The signs of I and J encode type and opacity.
    const bool hit = !cull_opacity && !(ray.flags & SkipProcedural);
    return {bit_cast<uint32_t>(hit ? 0.f : kInfinity), bit_cast<uint32_t>(1.f),
            resource.barycentrics ? bit_cast<uint32_t>(-1.f) : control,
            resource.barycentrics ? bit_cast<uint32_t>(opaque ? 1.f : -1.f) : uint32_t(hit)};
  }
  // RRA TriangleNode::GetTriangle maps each tag onto three of the five vertices.
  static constexpr int vertices[][3] = {{0, 1, 2}, {1, 3, 2}, {2, 3, 4}, {2, 4, 0}};
  const auto vertex = [&](int vertex_index) {
    const auto offset = 3 * vertices[static_cast<int>(ray.node_type)][vertex_index];
    return Vector3{flush<Exact>(bit_cast<float>(node[offset])),
                   flush<Exact>(bit_cast<float>(node[offset + 1])),
                   flush<Exact>(bit_cast<float>(node[offset + 2]))};
  };
  const Vector3 vertex0 = vertex(0), vertex1 = vertex(1), vertex2 = vertex(2);
  // W7900 breaks equal-magnitude ties in X, Y, Z order.
  int dominant_axis = 0;
  for (int axis = 1; axis < 3; ++axis) {
    if (__builtin_fabsf(ray.direction[axis]) > __builtin_fabsf(ray.direction[dominant_axis])) {
      dominant_axis = axis;
    }
  }
  // W7900 returns the three projected edge functions in unnormalized ray space.
  // Each subtraction, product and ordered sum rounds toward zero at FP32 precision.
  Array<float, 4> bary{}, edges;
  float numerator, denominator;
  Array<Vector3, 3> projected;
#if defined(RJ_ARITH_BVH_SIMD)
  {
    using namespace bvh_rounding;
    constexpr auto add = bvh_rounding::add<Exact>;
    constexpr auto subtract = bvh_rounding::subtract<Exact>;
    constexpr auto multiply = bvh_rounding::multiply<Exact>;
    // Process the three vertices together, retaining each FP32 rounding point.
    const int first = (dominant_axis + 1) % 3, second = (dominant_axis + 2) % 3;
    const auto coordinate = [&](int axis) {
      return subtract(pack(vertex0[axis], vertex1[axis], vertex2[axis]),
                      broadcast(ray.origin[axis]));
    };
    const auto depth = coordinate(dominant_axis);
    const auto direction = broadcast(ray.direction[dominant_axis]);
    const auto x = subtract(multiply(coordinate(first), direction),
                            multiply(depth, broadcast(ray.direction[first])));
    const auto y = subtract(multiply(coordinate(second), direction),
                            multiply(depth, broadcast(ray.direction[second])));
    const auto edge = subtract(
        multiply(permute<_MM_SHUFFLE(3, 1, 0, 2)>(x), permute<_MM_SHUFFLE(3, 0, 2, 1)>(y)),
        multiply(permute<_MM_SHUFFLE(3, 1, 0, 2)>(y), permute<_MM_SHUFFLE(3, 0, 2, 1)>(x)));
    const auto weights = multiply(edge, direction);
    const auto distances = multiply(edge, depth);
    const auto pairs = interleave_low(distances, weights);
    const auto totals = add(add(pairs, permute<_MM_SHUFFLE(3, 2, 3, 2)>(pairs)),
                            interleave_high(distances, weights));
    float result[4], px[4], py[4], pz[4];
    store(result, totals);
    numerator = result[0];
    denominator = result[1];
    store(bary.data(), weights);
    if constexpr (Exact) {
      store(edges.data(), edge);
    }
    store(px, x);
    store(py, y);
    store(pz, depth);
    for (int i = 0; i < 3; ++i) {
      projected[i] = {px[i], py[i], pz[i]};
    }
  }
#else
  {
    constexpr auto add = bvh::add<Exact>;
    constexpr auto sub = bvh::subtract<Exact>;
    constexpr auto mul = bvh::multiply<Exact>;
    const int first_axis = (dominant_axis + 1) % 3, second_axis = (dominant_axis + 2) % 3;
    const auto project = [&](const Vector3 &point) -> Vector3 {
      const float depth = sub(point[dominant_axis], ray.origin[dominant_axis]);
      return {
          sub(mul(sub(point[first_axis], ray.origin[first_axis]), ray.direction[dominant_axis]),
              mul(depth, ray.direction[first_axis])),
          sub(mul(sub(point[second_axis], ray.origin[second_axis]), ray.direction[dominant_axis]),
              mul(depth, ray.direction[second_axis])),
          depth};
    };
    projected = {project(vertex0), project(vertex1), project(vertex2)};
    Array<float, 3> distances;
    for (int vertex_index = 0; vertex_index < 3; ++vertex_index) {
      const auto &first = projected[(vertex_index + 2) % 3];
      const auto &second = projected[(vertex_index + 1) % 3];
      const float edge = sub(mul(first[0], second[1]), mul(first[1], second[0]));
      edges[vertex_index] = edge;
      bary[vertex_index] = mul(edge, ray.direction[dominant_axis]);
      distances[vertex_index] = mul(edge, projected[vertex_index][2]);
    }
    numerator = add(add(distances[0], distances[1]), distances[2]);
    denominator = add(add(bary[0], bary[1]), bary[2]);
  }
#endif
  // W7900 uses FP32 edge signs for coverage. When an edge rounds to zero,
  // the top-left rule uses the same projected endpoints. For a horizontal
  // edge the dominant ray direction determines the orientation of X.
  const auto covers_edge = [&](int edge_index) {
    // The intersection unit tests the edge before multiplying by the dominant
    // direction. A nonzero edge can have a flushed barycentric weight.
    const bool reverse = ray.direction[dominant_axis] < 0;
    const float edge =
        Exact ? (reverse ? -edges[edge_index] : edges[edge_index]) : bary[edge_index];
    if (edge != 0) {
      return denominator < 0 ? edge < 0 : edge > 0;
    }
    const auto &first = projected[(edge_index + 1) % 3];
    const auto &second = projected[(edge_index + 2) % 3];
    if constexpr (Exact) {
      // Test the first nonzero endpoint, even if both lie on the same
      // side of the ray after the edge products saturate or flush.
      if (first[1] != 0 || second[1] != 0) {
        return (denominator > 0) == (first[1] != 0 ? first[1] < 0 : second[1] > 0);
      }
    } else if (first[1] != second[1]) {
      return denominator < 0 ? second[1] < first[1] : second[1] > first[1];
    }
    const bool decreasing_x = (denominator < 0) != reverse;
    return decreasing_x ? second[0] < first[0] : second[0] > first[0];
  };
  // A negative distance can underflow to -0 if tested by FP32 division.
  const bool forward =
      Exact ? ((denominator > 0 && numerator >= 0) || (denominator < 0 && numerator <= 0))
            : (denominator != 0 && numerator / denominator >= 0);
  const bool intersect = forward && covers_edge(0) && covers_edge(1) && covers_edge(2);
  // In pointer-flag mode ID bits 4 and 5 disable face culling and reverse winding, respectively.
  const bool double_sided =
      (ray.flags & DoubleSided) || (resource.pointer_flags && (control & (1u << 4)));
  const bool triangle_flip = resource.pointer_flags && (control & (1u << 5));
  const bool flip = bool(ray.flags & Flip) != triangle_flip;
  const auto orient = [&](float value) {
    // The intersection unit returns positive geometric zeros before applying FLIP.
    value = value == 0 ? 0.f : value;
    return flip ? -value : value;
  };
  for (int vertex_index = 0; vertex_index < 3; ++vertex_index) {
    bary[vertex_index] = orient(bary[vertex_index]);
  }
  numerator = orient(numerator);
  denominator = orient(denominator);
  const bool cull_face = !double_sided && (ray.flags & (denominator >= 0 ? CullFront : CullBack));
  const bool hit = intersect && !cull_face && !cull_opacity && !(ray.flags & SkipTriangles);
  if (resource.barycentrics) {
    if (!hit) {
      numerator = __builtin_isnan(denominator) ? (gfx1030 ? -kInfinity : kInfinity)
                                               : __builtin_copysignf(kInfinity, denominator);
    }
    // W7900 aliases selector 3 to the oriented weight of vertex 0.
    bary[3] = bary[0];
    // The intersection unit canonicalizes NaNs independently of host propagation order.
    const auto encode = [](float value) {
      return __builtin_isnan(value) ? 0xffc00000u : bit_cast<uint32_t>(value);
    };
    uint32_t i = encode(bary[control & 3]);
    uint32_t j = encode(bary[(control >> 2) & 3]);
    if (gfx12_flags) {
      i &= 0x7fffffffu;
      j = (j & 0x7fffffffu) | (uint32_t(!opaque) << 31);
    }
    return {bit_cast<uint32_t>(numerator), encode(denominator), i, j};
  }
  // With pointer flags disabled the node holds a base primitive ID shared by its triangles.
  const uint32_t id = resource.pointer_flags ? control : node[15] + triangle_index;
  if (!hit) {
    return {bit_cast<uint32_t>(kInfinity), bit_cast<uint32_t>(1.0f), id, 0};
  }
  return {bit_cast<uint32_t>(numerator), bit_cast<uint32_t>(denominator), id, 1};
}

// Evaluate only live lanes, including null-fetch and primitive-culling results.
inline void execute(int lanes, uint64_t exec_mask, uint64_t fetch_mask, const void *nodes,
                    uint32_t node_stride, const rj_internal_arith_bvh_ray *rays,
                    const rj_internal_arith_bvh_controls &controls, uint32_t *result,
                    BvhModel model) {
  const bool exact = model != BvhModel::Loose;
  const bool gfx1030 = model == BvhModel::Gfx1030;
  fetch_mask &= exec_mask;
  for (int lane = 0; lane < lanes; ++lane) {
    BvhResultWords value{kInvalidNode, kInvalidNode, kInvalidNode, kInvalidNode};
    // RDNA2 returns a triangle miss even for an invalid ray or a failed fetch.
    // In that case the only ray operand needed is the pointer's tag.
    if (gfx1030 && ((exec_mask >> lane) & 1) && rays[lane].node_type <= Triangle3) {
      value = {bit_cast<uint32_t>(kInfinity), bit_cast<uint32_t>(1.f),
               controls.barycentrics ? 0u : kInvalidNode, 0u};
    }
    if ((fetch_mask >> lane) & 1) {
      auto ray = rays[lane];
      const bool is_triangle = ray.node_type <= Triangle3;
      // SKIP_TRIANGLES returns a miss on gfx12. Culling both faces still
      // discards the entire triangle node, including its return metadata.
      const bool discard_triangle = (exact && culls_both_faces(ray.flags)) ||
                                    (!controls.gfx12 && (ray.flags & SkipTriangles));
      if (ray.node_type <= Box32 && (!exact || prepare_ray(ray)) &&
          !discards_all_opacities(ray.flags) && !(is_triangle && discard_triangle)) {
        // Each node kind reads only the words supplied by its complete fetch.
        uint32_t node[32];
        __builtin_memcpy(node,
                         static_cast<const unsigned char *>(nodes) + uint64_t(lane) * node_stride,
                         ray.node_type == Box32 ? 128 : 64);
        if (is_triangle) {
          value = exact ? triangle<true>(node, controls, ray, gfx1030)
                        : triangle<false>(node, controls, ray, false);
        } else {
          BoxMasks masks{};
          if (ray.node_type == Box16 && controls.box_node_64b) {
            masks = expand_high_precision_box(node);
            ray.node_type = Box32;
          }
          value = exact ? box<true>(node, controls, ray, model, masks, rays[lane].inverse[2])
                        : box<false>(node, controls, ray, model, masks, rays[lane].inverse[2]);
        }
      }
    }
    for (int i = 0; i < 4; ++i) {
      result[i * lanes + lane] = value[i];
    }
  }
}
} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::bvh
