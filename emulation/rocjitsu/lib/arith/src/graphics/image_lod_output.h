// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Common GET_LOD sampler-control ordering, compiled in each arithmetic ISA domain.
#pragma once
#include "common/validation.h"
#include "graphics/image_lod.h"
#include "graphics/image_lod_scalar.h"
#include "rj_arith/detail/rj_arith_graphics.h"
namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::image_lod_output {
// Quantize a sampler LOD to fixed8 with nearest-even ties.
inline double round_even8(double value) {
  const double scaled = value * 256, lower = __builtin_floor(scaled), fraction = scaled - lower;
  return (lower + (fraction > 0.5 || (fraction == 0.5 && __builtin_fmod(lower, 2.0) != 0))) / 256;
}
// Resolve the inherited footprint, bias, residency and mip-filter selection order.
template <ImageLodModel Model, typename Footprint>
inline void lod_values(const Footprint &footprint, const rj_internal_arith_image_gradients &input,
                       const rj_internal_arith_image_lod_controls &control, float &selected,
                       float &raw) {
  constexpr bool Gfx10 = Model == ImageLodModel::Gfx10;
  constexpr bool LevelZero = Model == ImageLodModel::LevelZero;
  const bool zero = footprint.norms[0] == 0 && footprint.norms[1] == 0;
  int32_t fixed = footprint.lods[0];
  if constexpr (LevelZero) {
    // The nested volume norm saturates at 12 bits. Its fixed8 logarithm
    // then rounds to the whole-mip boundary.
    if (control.dimensions == 3 && maximum(footprint.norms[0], footprint.norms[1]) >= 4096) {
      fixed &= ~255;
    }
  }
  const bool anisotropic = control.max_anisotropy && (!LevelZero || control.dimensions == 2);
  if (anisotropic && control.dimensions < 3) {
    const int reduction = __builtin_ctz(control.max_anisotropy) * 256;
    int32_t minor = footprint.lods[1];
    if constexpr (LevelZero) {
      // Each axis saturates to a signed 7.8 value before the ratio limit.
      fixed = minimum(fixed, 16383);
      // The signed norm difference can round above the major axis.
      minor = minimum(minor, fixed);
    }
    fixed = zero ? -16384 : maximum(-16384, maximum(minor, fixed - reduction));
  }
  double value = fixed / 256.0 + control.bias;
  if constexpr (LevelZero) {
    value = zero && !anisotropic ? control.min_lod : value - control.first_level;
  }
  if (input.unbounded) {
    value = control.max_lod;
  }
  raw = float(!Gfx10 && zero && !anisotropic ? 0 : value);
  if constexpr (LevelZero) {
    // The raw result is signed 8.8. Mip selection uses the unwrapped LOD.
    raw = int16_t(int32_t(raw * 256)) / 256.0f;
    // An empty resident mip range suppresses only the selected level.
    if (control.resident_min_lod > control.last_level) {
      selected = 0;
      return;
    }
  }
  double lod = clamp(value, control.min_lod, control.max_lod);
  if constexpr (Gfx10) {
    lod =
        control.mip_filter ? clamp(lod, 0.0, double(control.last_level - control.first_level)) : 0;
  } else {
    lod = round_even8(maximum(lod, control.resident_min_lod - control.first_level));
    if (!control.mip_filter) {
      lod = __builtin_floor(control.resident_min_lod) - control.first_level;
    }
    lod = clamp(lod, 0.0, double(control.last_level - control.first_level));
  }
  double level = __builtin_floor(lod + (control.mip_filter == 1 ? 0.5 : 0));
  if (control.mip_filter == 2) {
    level +=
        image_lod::mip_fraction(uint32_t((lod - level) * 256), control.perf_mip, control.perf_mod) /
        256.0;
  }
  selected = float(level);
}
} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::image_lod_output
