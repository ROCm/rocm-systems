// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/consan/contract.h"

namespace rocjitsu::consan {

// The guest simulator bounds each materialized DMA at 2^20 elements.
inline constexpr unsigned kTensorElementBits = 20;
inline constexpr unsigned kTensorElementLimit = 1u << kTensorElementBits;

// The callable passes only the words that determine LDS geometry and store bounds.
// Global pointers and strides stay with the guest instruction.
struct TensorFields {
  unsigned descriptor, base, control, bounds_low, bounds_middle, bounds_tile, tile;
  unsigned d2[4], d3[4];
  bool store, alias;
};

struct TensorLayout {
  unsigned tiles[5], bounds[5];
  unsigned width, elements, iterations, increment, interval_shift, pad_amount;
  unsigned status;
  bool gather, wide_indices;
};

#if defined(__HIP_DEVICE_COMPILE__)
#define RJ_TENSOR_INLINE __device__ __attribute__((always_inline)) inline
#else
#define RJ_TENSOR_INLINE inline
#endif

RJ_TENSOR_INLINE unsigned tensor_index(const TensorFields &fields, unsigned row, bool wide) {
  const unsigned slot = wide ? row : row >> 1;
  unsigned word = 0;
#ifdef __clang__
#pragma unroll
#endif
  for (unsigned i = 0; i < 4; ++i) {
    word |= slot == i ? fields.d2[i] : 0;
    word |= slot == i + 4 ? fields.d3[i] : 0;
  }
  return wide ? word : ((word >> ((row & 1) * 16)) & 0xffffu);
}

RJ_TENSOR_INLINE unsigned long long tensor_byte(const TensorLayout &layout, unsigned element,
                                                unsigned iteration) {
  const unsigned long long tile_byte = static_cast<unsigned long long>(element) * layout.width;
  return static_cast<unsigned long long>(iteration) * layout.increment * layout.width + tile_byte +
         (tile_byte >> layout.interval_shift) * layout.pad_amount;
}

RJ_TENSOR_INLINE TensorLayout tensor_layout(const TensorFields &fields, unsigned extent) {
  const bool gather = (fields.descriptor >> 31) != 0;
  const bool iterate = !gather && (fields.control & (1u << 19));
  const bool padding = !fields.store && (fields.control & (1u << 20));
  const unsigned last_bound = fields.alias ? 0 : (fields.d3[1] >> 16) | (fields.d3[2] << 16);
  const unsigned last_tile = fields.alias ? 0 : fields.d3[2] >> 16;
  TensorLayout layout = {
      .tiles = {fields.bounds_tile >> 16, fields.tile & 0xffffu, gather ? 0u : fields.tile >> 16,
                iterate || gather ? 0u : fields.d2[3] >> 16, gather ? 0u : last_tile},
      .bounds = {(fields.bounds_low >> 16) | (fields.bounds_middle << 16),
                 (fields.bounds_middle >> 16) | (fields.bounds_tile << 16), fields.d2[0],
                 fields.d2[1], last_bound},
      .width = 1u << ((fields.control >> 16) & 3),
      .elements = 1,
      .iterations = iterate ? (fields.d2[3] >> 16) + 1 : 1,
      .increment = iterate ? fields.d2[1] : 0,
      .interval_shift = 3 + ((fields.control >> 22) & 7),
      .pad_amount = padding ? 4 * ((fields.control >> 25) + 1) : 0,
      .status = 0,
      .gather = gather,
      .wide_indices = gather && (fields.descriptor & (1u << 30))};
  const unsigned rank = layout.tiles[4]             ? 5
                        : layout.tiles[3]           ? 4
                        : layout.tiles[2]           ? 3
                        : layout.tiles[1] || gather ? 2
                                                    : 1;
  const bool invalid = (fields.descriptor & 3) > 1 || (fields.control & (1u << 18)) ||
                       (gather && layout.tiles[1] > (layout.wide_indices ? 8u : 16u)) ||
                       (iterate && layout.tiles[0] && (rank < 2 || rank > 3));
  // An interior omitted tile axis with a positive bound is skipped. A zero
  // extent on both sides makes the whole tile empty, even for zero-fill loads.
  bool empty = !layout.tiles[0] || (gather && !layout.tiles[1]);
#ifdef __clang__
#pragma unroll
#endif
  for (unsigned i = 1; i < 5; ++i) {
    if (!layout.tiles[i]) {
      empty |= i < rank && !layout.bounds[i];
      layout.tiles[i] = 1;
      if (i >= rank || layout.bounds[i]) {
        layout.bounds[i] = 1;
      }
    }
  }
  bool masked = false;
  unsigned last = 0;
#ifdef __clang__
#pragma unroll
#endif
  for (unsigned j = 0; j < 5; ++j) {
    const unsigned i = 4 - j;
    const unsigned tile = layout.tiles[i];
    const unsigned bound = layout.bounds[i];
    // The simulator bounds materialization to 2^20 elements. Both the
    // sampling product and the mixed-radix maximum must remain representable.
    const unsigned long long product = static_cast<unsigned long long>(layout.elements) * tile;
    layout.elements =
        product > kTensorElementLimit ? kTensorElementLimit + 1 : static_cast<unsigned>(product);
    unsigned valid = fields.store && bound < tile ? bound : tile;
    if (fields.store && gather && i == 1) {
      valid = 0;
#ifdef __clang__
#pragma unroll
#endif
      for (unsigned row = 0; row < 16; ++row) {
        if (row < tile && tensor_index(fields, row, layout.wide_indices) < bound) {
          valid = row + 1;
        }
      }
    }
    masked |= !valid;
    last = last * tile + valid - (valid != 0);
  }
  const bool over_budget =
      static_cast<unsigned long long>(layout.elements) * layout.iterations > kTensorElementLimit;
  const unsigned long long end =
      fields.base + tensor_byte(layout, last, layout.iterations - 1) + layout.width;
  layout.status = !(fields.descriptor & 3) ? 0u
                  : invalid                ? wire::kTensorUnsupportedLayout
                  : empty                  ? 0u
                  : over_budget            ? wire::kTensorUnsupportedLayout
                  : masked                 ? 0u
                  : end <= extent          ? wire::kTensorSampled
                                           : wire::kTensorOutOfBounds;
  return layout;
}

RJ_TENSOR_INLINE bool tensor_store_sample(const TensorFields &fields, const TensorLayout &layout,
                                          unsigned element) {
  unsigned remaining = element;
  bool valid = true;
#ifdef __clang__
#pragma unroll
#endif
  for (unsigned i = 0; i < 5; ++i) {
    // Lower variable divisors with integer instructions. Native unsigned
    // division on this target can modify floating-point exception state.
    const unsigned divisor = layout.tiles[i];
    unsigned quotient = 0;
    unsigned coordinate = 0;
#ifdef __clang__
#pragma clang loop unroll(disable)
#endif
    for (unsigned bit = kTensorElementBits; bit > 0; --bit) {
      coordinate = (coordinate << 1) | ((remaining >> (bit - 1)) & 1);
      const bool subtract = coordinate >= divisor;
      coordinate -= subtract ? divisor : 0;
      quotient = (quotient << 1) | static_cast<unsigned>(subtract);
    }
    remaining = quotient;
    if (i == 1 && layout.gather) {
      coordinate = tensor_index(fields, coordinate, layout.wide_indices);
    }
    valid &= coordinate < layout.bounds[i];
  }
  return valid;
}

#undef RJ_TENSOR_INLINE

} // namespace rocjitsu::consan
