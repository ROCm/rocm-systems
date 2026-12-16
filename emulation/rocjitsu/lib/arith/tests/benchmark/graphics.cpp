// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Interpolation workloads use the same deterministic FP32 batch across CPU backends.
#include "benchmark/workloads.h"
#include "rj_arith/detail/rj_arith_graphics.h"

namespace rocjitsu::arith::test {
void add_graphics(std::vector<Benchmark> &cases) {
  add(
      cases, "graphics", "v_interp_p1_f32_w32_gfx1010",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_interp_p1_f32_w32_gfx1010(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                             r.c);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "graphics", "v_interp_p1_f32_w64_gfx1010",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_interp_p1_f32_w64_gfx1010(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                             r.c);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "graphics", "v_interp_p2_f32_w32_gfx1010",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_interp_p2_f32_w32_gfx1010(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                             r.c);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "graphics", "v_interp_p2_f32_w64_gfx1010",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_interp_p2_f32_w64_gfx1010(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                             r.c);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "graphics", "v_interp_p1_f32_w32_gfx1030",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_interp_p1_f32_w32_gfx1030(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                             r.c, &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "graphics", "v_interp_p1_f32_w64_gfx1030",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_interp_p1_f32_w64_gfx1030(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                             r.c, &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "graphics", "v_interp_p2_f32_w32_gfx1030",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_interp_p2_f32_w32_gfx1030(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                             r.c, &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "graphics", "v_interp_p2_f32_w64_gfx1030",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_interp_p2_f32_w64_gfx1030(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                             r.c, &r.status);
      },
      OperandLayout::Float32Inputs);
}
} // namespace rocjitsu::arith::test
