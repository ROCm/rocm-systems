// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <utility>

namespace rocjitsu::amdgpu::raster {

struct PixelInterval {
  int first = 0;
  int end = 0;

  int first_quad() const { return first / 2; }
  int quad_end() const { return (end + 1) / 2; }

  unsigned mask(int x) const {
    return unsigned(first <= x && x < end) | (unsigned(first <= x + 1 && x + 1 < end) << 1);
  }
};

struct QuadRow {
  PixelInterval upper, lower;

  // Count the union. A narrow sliver can occupy disjoint column ranges on
  // adjacent scanlines, so the bounding interval alone does not suffice.
  int size() const {
    const int overlap = std::min(upper.quad_end(), lower.quad_end()) -
                        std::max(upper.first_quad(), lower.first_quad());
    return upper.quad_end() - upper.first_quad() + lower.quad_end() - lower.first_quad() -
           std::max(0, overlap);
  }

  // Quad origins are even. Empty intervals have both bounds zero.
  std::pair<int, int> bounds() const {
    const int first = upper.end == 0   ? lower.first
                      : lower.end == 0 ? upper.first
                                       : std::min(upper.first, lower.first);
    return {first & ~1, std::max(upper.end, lower.end)};
  }

  uint8_t mask(int x) const { return upper.mask(x) | (lower.mask(x) << 2); }
};

// Input vertices are snapped to 1/256 pixel and oriented to positive area.
// For |vertex| and |sample| <= 2^17 pixels, differences need at most 2^26
// subpixels. Products and their difference fit within 2^53 and agree exactly
// with the binary64 edge test, including on the top-left boundary.
class TriangleCoverage {
public:
  static constexpr int kLimit = 1 << 17;
  struct Vertex {
    double x, y;
  };

  static bool bounded(double first, double last) { return first >= -kLimit && last <= kLimit; }

  TriangleCoverage(std::array<Vertex, 3> vertices, bool reverse) {
    assert(std::ranges::all_of(vertices,
                               [](Vertex v) { return bounded(v.x, v.x) && bounded(v.y, v.y); }));
    if (reverse)
      std::swap(vertices[0], vertices[1]);
    for (unsigned k = 0; k < 3; ++k) {
      const auto a = vertices[k], b = vertices[(k + 1) % 3];
      const int64_t dx = int64_t((b.x - a.x) * 256), dy = int64_t((b.y - a.y) * 256);
      const bool top_left = dy < 0 || (dy == 0 && dx > 0);
      edges_[k] = {-256 * dy, 256 * dx,
                   dx * (128 - int64_t(a.y * 256)) - dy * (128 - int64_t(a.x * 256)) - !top_left};
    }
  }

  // Intersect the viewport and three half-planes at sample height y + 0.5.
  // Each edge accepts pixels where step * x + start >= 0. Bounds are
  // nonnegative, so every nontrivial division uses positive operands.
  PixelInterval scanline(int y, int left, int right, unsigned enabled) const {
    if (!(enabled & 3))
      return {};
    int64_t first = left, end = right;
    for (const auto &edge : edges_) {
      const int64_t start = edge.origin + edge.step_y * y;
      if (start < 0) {
        if (edge.step_x <= 0)
          return {};
        first = std::max(first, 1 + (-start - 1) / edge.step_x);
      } else if (edge.step_x < 0) {
        end = std::min(end, 1 + start / -edge.step_x);
      }
    }
    // Trim disabled endpoints. Every interior pair still has a live pixel,
    // so the projected quad interval contains no holes.
    first += !(enabled & (1u << (first & 1)));
    end -= !(enabled & (1u << ((end - 1) & 1)));
    if (first >= end)
      return {};
    return {int(first), int(end)};
  }

private:
  struct Edge {
    int64_t step_x, step_y, origin;
  };
  std::array<Edge, 3> edges_;
};

} // namespace rocjitsu::amdgpu::raster
