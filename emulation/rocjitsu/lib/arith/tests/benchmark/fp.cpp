// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Elementwise floating-point workload registration across CPU and semantics modes.

#include "benchmark/workloads.h"
#include "rj_arith/detail/rj_arith_fp.h"

namespace rocjitsu::arith::test {

// Append FP workloads and their supported CPU/semantics variants.
void add_fp(std::vector<Benchmark> &cases) {
  add(cases, "fp", "v_trunc_f64_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w32_gfx908(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_ceil_f64_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w32_gfx908(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w32_gfx908(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w32_gfx908(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_trunc_f64_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w64_gfx908(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_ceil_f64_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w64_gfx908(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w64_gfx908(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w64_gfx908(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });

  add(cases, "fp", "v_min_num_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });

  add(cases, "fp", "v_min_num_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });

  add(cases, "fp", "v_max_num_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_num_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });

  add(cases, "fp", "v_max_num_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_num_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });

  add(cases, "fp", "v_minimum_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });

  add(cases, "fp", "v_minimum_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });

  add(cases, "fp", "v_maximum_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });

  add(cases, "fp", "v_maximum_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });

  add(cases, "fp", "v_pk_add_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_pk_mul_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_pk_fma_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c, &r.status);
  });
  add(cases, "fp", "v_pk_min_num_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_num_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_pk_max_num_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_num_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });

  add(cases, "fp", "v_add_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_add_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_mul_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_mul_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_mad_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                           &r.status);
  });
  add(cases, "fp", "v_mad_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                           &r.status);
  });
  add(cases, "fp", "v_mad_legacy_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_legacy_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_legacy_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_legacy_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_f32_w32_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_f32_w32_gfx1010(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_f32_w64_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_f32_w64_gfx1010(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_legacy_f32_w32_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_legacy_f32_w32_gfx1010(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_legacy_f32_w64_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_legacy_f32_w64_gfx1010(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0], &r.status);
  });
  add(
      cases, "fp", "v_fma_mix_f32_bf16_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mix_f32_bf16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixlo_bf16_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixlo_bf16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixhi_bf16_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixhi_bf16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mix_f32_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mix_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mix_f32_w64",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mix_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixlo_f16_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixlo_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixlo_f16_w64",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixlo_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixhi_f16_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixhi_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixhi_f16_w64",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixhi_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mix_f32_w32_gfx908",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mix_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mix_f32_w64_gfx908",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mix_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixlo_f16_w32_gfx908",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixlo_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixlo_f16_w64_gfx908",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixlo_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixhi_f16_w32_gfx908",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixhi_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixhi_f16_w64_gfx908",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixhi_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(cases, "fp", "v_pk_fma_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_fma_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_fma_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_add_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_add_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_add_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_mul_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_mul_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_mul_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_fma_bf16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_bf16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                               &r.status);
  });
  add(cases, "fp", "v_pk_add_bf16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_bf16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_pk_mul_bf16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_bf16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_pk_min_num_bf16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_num_bf16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_pk_max_num_bf16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_num_bf16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_div_fixup_legacy_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_legacy_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_legacy_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_legacy_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                        &r.status);
  });
  add(cases, "fp", "v_div_fixup_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                        &r.status);
  });
  add(cases, "fp", "v_div_fixup_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                         &r.status);
  });
  add(cases, "fp", "v_div_scale_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0],
                                                        &r.condition32, r.a[0], r.b[0], r.c[0]);
  });
  add(cases, "fp", "v_div_scale_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0],
                                                        &r.condition64, r.a[0], r.b[0], r.c[0]);
  });
  add(cases, "fp", "v_div_scale_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, &r.condition32,
                                                        r.a, r.b, r.c);
  });
  add(cases, "fp", "v_div_scale_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, &r.condition64,
                                                        r.a, r.b, r.c);
  });
  add(cases, "fp", "v_div_fmas_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], 0, &r.status);
  });
  add(cases, "fp", "v_div_fmas_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], 0, &r.status);
  });
  add(cases, "fp", "v_div_fmas_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], 0, &r.status);
  });
  add(cases, "fp", "v_div_fmas_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c, 0,
                                                       &r.status);
  });
  add(cases, "fp", "v_div_fmas_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c, 0,
                                                       &r.status);
  });
  add(cases, "fp", "v_div_fmas_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c, 0,
                                                        &r.status);
  });
  add(cases, "fp", "v_rcp_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rcp_f64_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f64_w32_gfx908(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rcp_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rcp_f64_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f64_w64_gfx908(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rcp_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rsq_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rsq_f64_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f64_w32_gfx908(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rsq_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rsq_f64_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f64_w64_gfx908(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rsq_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_sqrt_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_sqrt_f64_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f64_w32_gfx908(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_sqrt_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_sqrt_f64_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f64_w64_gfx908(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_sqrt_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_mul_legacy_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_legacy_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_mul_legacy_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_legacy_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_mul_dx9_zero_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], &r.status);
  });
  add(cases, "fp", "v_mul_dx9_zero_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmac_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_fmac_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_fmac_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_fmac_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_add_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_add_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_fma_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                  &r.status);
  });
  add(cases, "fp", "v_fma_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                  &r.status);
  });
  add(cases, "fp", "v_trunc_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_trunc_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_ceil_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_ceil_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fmac_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_fmamk_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a,
                                                     0x3fe8000020000000ULL, r.b, &r.status);
  });
  add(cases, "fp", "v_fmaak_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                     0x3fe8000020000000ULL, &r.status);
  });
  add(cases, "fp", "v_pk_minimum_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_minimum_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], &r.status);
  });
  add(cases, "fp", "v_pk_minimum_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_minimum_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], &r.status);
  });
  add(cases, "fp", "v_pk_maximum_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_maximum_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], &r.status);
  });
  add(cases, "fp", "v_pk_maximum_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_maximum_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], &r.status);
  });

  add(cases, "fp", "v_min_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_min_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_max_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_max_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_min_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_min_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_max_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_max_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_min3_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimum3_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum3_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimum3_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum3_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximum3_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum3_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximum3_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum3_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_min_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_min_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_max_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_max_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_pk_min_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_min_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_max_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_max_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_min_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_min_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_max_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_max_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_pk_min_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_min_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_max_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_max_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_minimum3_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_minimum3_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_minimum3_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_minimum3_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_maximum3_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_maximum3_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_maximum3_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_maximum3_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_minimum3_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_minimum3_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_minimum3_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_minimum3_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_maximum3_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_maximum3_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_maximum3_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_maximum3_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_min3_num_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min3_num_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_min3_num_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min3_num_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_max3_num_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max3_num_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_max3_num_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max3_num_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });

  add(cases, "fp", "v_add_f16_w32_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w32_gfx1010(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_add_f16_w64_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w64_gfx1010(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_sub_f16_w32_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w32_gfx1010(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_sub_f16_w64_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w64_gfx1010(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w32_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w32_gfx1010(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w64_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w64_gfx1010(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_mul_f16_w32_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w32_gfx1010(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_mul_f16_w64_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w64_gfx1010(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_add_f16_w32_gfx1030", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w32_gfx1030(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_add_f16_w64_gfx1030", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w64_gfx1030(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_sub_f16_w32_gfx1030", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w32_gfx1030(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_sub_f16_w64_gfx1030", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w64_gfx1030(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w32_gfx1030", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w32_gfx1030(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w64_gfx1030", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w64_gfx1030(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_mul_f16_w32_gfx1030", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w32_gfx1030(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_mul_f16_w64_gfx1030", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w64_gfx1030(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });

  add(cases, "fp", "v_add_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_add_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_add_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_add_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_sub_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_sub_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_sub_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_sub_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_mul_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_mul_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_add_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_add_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_sub_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_sub_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_add_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_add_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_sub_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_sub_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_mul_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_mul_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_mul_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_mul_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_mul_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_mul_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });

  add(cases, "fp", "v_div_fmas_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], 0, &r.status);
  });
  add(
      cases, "fp", "v_div_fmas_f32_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_fmas_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], UINT32_MAX, &r.status);
      },
      OperandLayout::Default, "VCC scaling");
  add(cases, "fp", "v_div_fmas_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c, 0,
                                                &r.status);
  });
  add(
      cases, "fp", "v_div_fmas_f64_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_fmas_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                    UINT32_MAX, &r.status);
      },
      OperandLayout::Default, "VCC scaling");
  add(cases, "fp", "v_div_fmas_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], 0, &r.status);
  });
  add(
      cases, "fp", "v_div_fmas_f32_w64",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_fmas_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], UINT64_MAX, &r.status);
      },
      OperandLayout::Default, "VCC scaling");
  add(cases, "fp", "v_div_fmas_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c, 0,
                                                &r.status);
  });
  add(
      cases, "fp", "v_div_fmas_f64_w64",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_fmas_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                    UINT64_MAX, &r.status);
      },
      OperandLayout::Default, "VCC scaling");
  add(cases, "fp", "v_div_fmas_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], 0, &r.status);
  });
  add(
      cases, "fp", "v_div_fmas_f32_w32_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_fmas_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0], UINT32_MAX, &r.status);
      },
      OperandLayout::Default, "VCC scaling");
  add(cases, "fp", "v_div_fmas_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c, 0,
                                                      &r.status);
  });
  add(
      cases, "fp", "v_div_fmas_f64_w32_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_fmas_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                          UINT32_MAX, &r.status);
      },
      OperandLayout::Default, "VCC scaling");
  add(cases, "fp", "v_div_fmas_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], 0, &r.status);
  });
  add(
      cases, "fp", "v_div_fmas_f32_w64_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_fmas_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0], UINT64_MAX, &r.status);
      },
      OperandLayout::Default, "VCC scaling");
  add(cases, "fp", "v_div_fmas_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c, 0,
                                                      &r.status);
  });
  add(
      cases, "fp", "v_div_fmas_f64_w64_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_fmas_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                          UINT64_MAX, &r.status);
      },
      OperandLayout::Default, "VCC scaling");
  add(cases, "fp", "v_div_scale_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f32_w32(flags, UINT32_MAX, 0, r.d[0], &r.condition32,
                                                 r.a[0], r.a[0], r.c[0]);
  });
  add(
      cases, "fp", "v_div_scale_f32_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_scale_f32_w32(flags, UINT32_MAX, 0, r.d[0], &r.condition32,
                                                     r.a[0], r.a[0], r.c[0]);
      },
      OperandLayout::DivisionScaling, "exponent-gap scaling");
  add(cases, "fp", "v_div_scale_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], &r.condition32,
                                                       r.a[0], r.a[0], r.c[0]);
  });
  add(
      cases, "fp", "v_div_scale_f32_w32_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_scale_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0],
                                                           &r.condition32, r.a[0], r.a[0], r.c[0]);
      },
      OperandLayout::DivisionScaling, "exponent-gap scaling");
  add(cases, "fp", "v_div_scale_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f64_w32(flags, UINT32_MAX, 0, r.d, &r.condition32, r.a,
                                                 r.a, r.c);
  });
  add(
      cases, "fp", "v_div_scale_f64_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_scale_f64_w32(flags, UINT32_MAX, 0, r.d, &r.condition32, r.a,
                                                     r.a, r.c);
      },
      OperandLayout::DivisionScaling, "exponent-gap scaling");
  add(cases, "fp", "v_div_scale_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, &r.condition32,
                                                       r.a, r.a, r.c);
  });
  add(
      cases, "fp", "v_div_scale_f64_w32_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_scale_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d,
                                                           &r.condition32, r.a, r.a, r.c);
      },
      OperandLayout::DivisionScaling, "exponent-gap scaling");
  add(cases, "fp", "v_div_scale_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f32_w64(flags, UINT64_MAX, 0, r.d[0], &r.condition64,
                                                 r.a[0], r.a[0], r.c[0]);
  });
  add(
      cases, "fp", "v_div_scale_f32_w64",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_scale_f32_w64(flags, UINT64_MAX, 0, r.d[0], &r.condition64,
                                                     r.a[0], r.a[0], r.c[0]);
      },
      OperandLayout::DivisionScaling, "exponent-gap scaling");
  add(cases, "fp", "v_div_scale_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], &r.condition64,
                                                       r.a[0], r.a[0], r.c[0]);
  });
  add(
      cases, "fp", "v_div_scale_f32_w64_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_scale_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0],
                                                           &r.condition64, r.a[0], r.a[0], r.c[0]);
      },
      OperandLayout::DivisionScaling, "exponent-gap scaling");
  add(cases, "fp", "v_div_scale_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f64_w64(flags, UINT64_MAX, 0, r.d, &r.condition64, r.a,
                                                 r.a, r.c);
  });
  add(
      cases, "fp", "v_div_scale_f64_w64",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_scale_f64_w64(flags, UINT64_MAX, 0, r.d, &r.condition64, r.a,
                                                     r.a, r.c);
      },
      OperandLayout::DivisionScaling, "exponent-gap scaling");
  add(cases, "fp", "v_div_scale_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, &r.condition64,
                                                       r.a, r.a, r.c);
  });
  add(
      cases, "fp", "v_div_scale_f64_w64_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_div_scale_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d,
                                                           &r.condition64, r.a, r.a, r.c);
      },
      OperandLayout::DivisionScaling, "exponent-gap scaling");
  add(cases, "fp", "v_div_fixup_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                 &r.status);
  });
  add(cases, "fp", "v_div_fixup_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                 &r.status);
  });
  add(cases, "fp", "v_div_fixup_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                       &r.status);
  });
  add(cases, "fp", "v_div_fixup_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                       &r.status);
  });
  add(cases, "fp", "v_mad_f16_w32_gfx90a", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_f16_w32_gfx90a(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_f16_w64_gfx90a", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_f16_w64_gfx90a(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_legacy_f16_w32_gfx90a", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_legacy_f16_w32_gfx90a(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_legacy_f16_w64_gfx90a", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_legacy_f16_w64_gfx90a(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                           &r.status);
  });
  add(cases, "fp", "v_mad_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                           &r.status);
  });
  add(cases, "fp", "v_mad_legacy_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_legacy_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_legacy_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_legacy_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_fma_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                           &r.status);
  });
  add(cases, "fp", "v_fma_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 r.c[0], &r.status);
  });
  add(cases, "fp", "v_fma_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                           &r.status);
  });
  add_flag_variant(
      cases, "fp", "v_fma_f32_w32_gfx12",
      [](Operands &r, uint64_t flags, uint64_t modifiers) {
        return rj_internal_arith_v_fma_f32_w32_gfx12(flags, UINT32_MAX, modifiers, r.d[0], r.a[0],
                                                     r.b[0], r.c[0], &r.status);
      },
      RJ_INTERNAL_ARITH_ALU_OMOD_2, "OMOD x2");
  add(cases, "fp", "v_fma_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                           &r.status);
  });
  add(cases, "fp", "v_fma_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 r.c[0], &r.status);
  });
  add(cases, "fp", "v_fma_dx9_zero_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_dx9_zero_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0]);
  });
  add(cases, "fp", "v_fma_dx9_zero_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_dx9_zero_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0]);
  });
  add(cases, "fp", "v_fmac_dx9_zero_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_dx9_zero_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0]);
  });
  add(cases, "fp", "v_fmac_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                            &r.status);
  });
  add(cases, "fp", "v_fmac_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_fmamk_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.literal,
                                             r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmamk_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.literal,
                                                   r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmaak_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                             r.literal, &r.status);
  });
  add(cases, "fp", "v_fmaak_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.literal, &r.status);
  });
  add(cases, "fp", "v_fmac_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                            &r.status);
  });
  add(cases, "fp", "v_fmac_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_fmac_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                            &r.status);
  });
  add(cases, "fp", "v_fmac_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_fmamk_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                             uint16_t(r.literal), r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmamk_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                   uint16_t(r.literal), r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmaak_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                             uint16_t(r.literal), &r.status);
  });
  add(cases, "fp", "v_fmaak_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   uint16_t(r.literal), &r.status);
  });
  add(cases, "fp", "v_fma_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                           &r.status);
  });
  add(cases, "fp", "v_fma_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 r.c[0], &r.status);
  });
  add(cases, "fp", "v_fmac_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                            &r.status);
  });
  add(cases, "fp", "v_fmac_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_fmamk_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                             uint16_t(r.literal), r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmamk_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                   uint16_t(r.literal), r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmaak_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                             uint16_t(r.literal), &r.status);
  });
  add(cases, "fp", "v_fmaak_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   uint16_t(r.literal), &r.status);
  });
  add(cases, "fp", "v_fmamk_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.literal,
                                             r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmamk_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.literal,
                                                   r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmaak_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                             r.literal, &r.status);
  });
  add(cases, "fp", "v_fmaak_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.literal, &r.status);
  });
  add(cases, "fp", "v_fma_dx9_zero_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_dx9_zero_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0]);
  });
  add(cases, "fp", "v_fma_dx9_zero_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_dx9_zero_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], r.c[0]);
  });
  add(cases, "fp", "v_fmac_dx9_zero_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_dx9_zero_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0]);
  });
  add(cases, "fp", "v_pk_fma_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_fma_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_fma_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                              &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_pk_fma_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                              &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_min_num_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_num_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_pk_max_num_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_num_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_pk_minimum_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_minimum_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_pk_maximum_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_maximum_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_add_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add_flag_variant(
      cases, "fp", "v_add_f32_w32_gfx12",
      [](Operands &r, uint64_t flags, uint64_t modifiers) {
        return rj_internal_arith_v_add_f32_w32_gfx12(flags, UINT32_MAX, modifiers, r.d[0], r.a[0],
                                                     r.b[0], &r.status);
      },
      RJ_INTERNAL_ARITH_ALU_OMOD_2, "OMOD x2");
  add(cases, "fp", "v_sub_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_sub_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_subrev_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_subrev_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_mul_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_mul_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_min_num_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add_flag_variant(
      cases, "fp", "v_max_num_f32_w32",
      [](Operands &r, uint64_t flags, uint64_t modifiers) {
        return rj_internal_arith_v_max_num_f32_w32(flags, UINT32_MAX, modifiers, r.d[0], r.a[0],
                                                   r.b[0], &r.status);
      },
      RJ_INTERNAL_ARITH_ALU_OMOD_2, "OMOD x2");
  add(cases, "fp", "v_minimum_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_maximum_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_min_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_max_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_min_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_max_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_add_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_add_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_sub_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_sub_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_subrev_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_subrev_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_mul_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_mul_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_min_num_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_max_num_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_num_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_minimum_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_maximum_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_mul_dx9_zero_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_dx9_zero_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_mul_dx9_zero_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], &r.status);
  });
  add(cases, "fp", "v_min_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_max_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_min_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_max_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_add_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_add_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_add_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_add_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_fma_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c, &r.status);
  });
  add(cases, "fp", "v_fma_f64_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w64_gfx10(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                 &r.status);
  });
  add(cases, "fp", "v_fma_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                  &r.status);
  });
  add(cases, "fp", "v_fma_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                   &r.status);
  });
  add(cases, "fp", "v_fma_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                 &r.status);
  });
  add(cases, "fp", "v_trunc_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_trunc_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_trunc_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_ceil_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_ceil_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_ceil_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w64_gfx908(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_sqrt_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_sqrt_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rcp_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rcp_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rsq_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rsq_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_min_num_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_max_num_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_num_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_minimum_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_maximum_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w64_gfx908(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_min_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_max_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_min3_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_max3_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_minmax_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                              &r.status);
  });
  add(cases, "fp", "v_maxmin_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                              &r.status);
  });
  add(cases, "fp", "v_med3_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_min3_num_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_num_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_num_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_num_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_num_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_num_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_num_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_num_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimum3_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum3_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximum3_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum3_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimummaximum_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimummaximum_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximumminimum_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximumminimum_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_num_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_num_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_max3_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_minmax_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                              &r.status);
  });
  add(cases, "fp", "v_maxmin_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                              &r.status);
  });
  add(cases, "fp", "v_med3_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_min3_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_max3_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_minmax_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                              &r.status);
  });
  add(cases, "fp", "v_maxmin_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                              &r.status);
  });
  add(cases, "fp", "v_med3_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_min3_num_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_num_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_num_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_num_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_num_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_num_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_num_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_num_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimum3_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum3_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximum3_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum3_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimummaximum_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimummaximum_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximumminimum_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximumminimum_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_num_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_num_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_max3_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_minmax_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                              &r.status);
  });
  add(cases, "fp", "v_maxmin_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                              &r.status);
  });
  add(cases, "fp", "v_med3_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], r.c[0],
                                            &r.status);
  });
  add(cases, "fp", "v_pk_min_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_pk_max_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_add_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_add_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_sub_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_sub_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_mul_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_mul_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_min_num_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_max_num_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_num_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_minimum_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_maximum_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_min_num_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_num_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_pk_max_num_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_num_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_pk_minimum_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_minimum_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_pk_maximum_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_maximum_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_min_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_max_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_pk_min_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_pk_max_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_min3_num_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_num_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_num_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_num_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_num_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_num_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_num_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_num_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimum3_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum3_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximum3_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum3_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimummaximum_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimummaximum_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximumminimum_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximumminimum_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_mul_dx9_zero_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_dx9_zero_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_mul_dx9_zero_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], &r.status);
  });
  add(cases, "fp", "v_med3_num_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_num_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_add_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_add_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_add_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_add_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_fma_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c, &r.status);
  });
  add(cases, "fp", "v_fma_f64_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w32_gfx10(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                 &r.status);
  });
  add(cases, "fp", "v_fma_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                  &r.status);
  });
  add(cases, "fp", "v_fma_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                   &r.status);
  });
  add(cases, "fp", "v_fma_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                 &r.status);
  });
  add(cases, "fp", "v_min_num_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_max_num_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_num_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_minimum_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_maximum_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_trunc_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_trunc_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_trunc_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_ceil_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_ceil_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_ceil_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w32_gfx908(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_sqrt_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_sqrt_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rcp_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rcp_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rsq_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rsq_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w32_gfx908(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                           &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f64_w32(flags, UINT32_MAX, 0, r.d[0], r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a,
                                                           &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                           &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f64_w64(flags, UINT64_MAX, 0, r.d[0], r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a,
                                                           &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                             &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                             &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b[0], &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b[0], &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, r.b[0],
                                                   &r.status);
  });
  add(
      cases, "fp", "v_fma_mix_f32_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mix_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mix_f32_w32_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mix_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mix_f32_w32_gfx1250",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mix_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                           r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixlo_f16_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixlo_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixlo_f16_w32_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixlo_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                           r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixlo_f16_w32_gfx1250",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixlo_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                             r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixhi_f16_w32",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixhi_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixhi_f16_w32_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixhi_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                           r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixhi_f16_w32_gfx1250",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixhi_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                             r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mix_f32_w64",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mix_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mix_f32_w64_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mix_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mix_f32_w64_gfx1250",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mix_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                           r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixlo_f16_w64",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixlo_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixlo_f16_w64_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixlo_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                           r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixlo_f16_w64_gfx1250",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixlo_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                             r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixhi_f16_w64",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixhi_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixhi_f16_w64_gfx12",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixhi_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                           r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_fma_mixhi_f16_w64_gfx1250",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_fma_mixhi_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                             r.b[0], r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(cases, "fp", "v_add_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_add_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_sub_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_sub_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                              &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_mul_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0], &r.status);
  });
  add(cases, "fp", "v_mul_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_min_num_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_max_num_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_num_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_minimum_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_maximum_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                               &r.status);
  });
  add(cases, "fp", "v_min3_num_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_num_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_num_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_num_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_num_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_num_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_num_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_num_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimum3_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum3_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximum3_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum3_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimummaximum_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimummaximum_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximumminimum_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximumminimum_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_num_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_num_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                r.c[0], &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                             &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i16_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i16_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i16_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i16_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                           &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                             &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i16_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i16_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i16_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i16_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                           &r.status);
  });

  add(cases, "fp", "v_add_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_add_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_sub_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_sub_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_subrev_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_subrev_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_mul_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_mul_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_div_fixup_legacy_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_legacy_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                               r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_legacy_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_legacy_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                               r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                        &r.status);
  });
  add(cases, "fp", "v_div_fixup_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                        &r.status);
  });
  add(cases, "fp", "v_div_scale_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0],
                                                        &r.condition32, r.a[0], r.b[0], r.c[0]);
  });
  add(cases, "fp", "v_div_scale_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0],
                                                        &r.condition64, r.a[0], r.b[0], r.c[0]);
  });
  add(cases, "fp", "v_div_scale_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, &r.condition32,
                                                        r.a, r.b, r.c);
  });
  add(cases, "fp", "v_div_scale_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_scale_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, &r.condition64,
                                                        r.a, r.b, r.c);
  });
  add(cases, "fp", "v_div_fmas_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], 0, &r.status);
  });
  add(cases, "fp", "v_div_fmas_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], 0, &r.status);
  });
  add(cases, "fp", "v_div_fmas_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c, 0,
                                                       &r.status);
  });
  add(cases, "fp", "v_div_fmas_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c, 0,
                                                       &r.status);
  });
  add(cases, "fp", "v_rcp_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rcp_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rsq_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rsq_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_sqrt_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_sqrt_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(
      cases, "fp", "v_mad_mix_f32_w32_gfx942",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mix_f32_w32_gfx942(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                          UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                          r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mix_f32_w64_gfx942",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mix_f32_w64_gfx942(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                          UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                          r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixlo_f16_w32_gfx942",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixlo_f16_w32_gfx942(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                            UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                            r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixlo_f16_w64_gfx942",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixlo_f16_w64_gfx942(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                            UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                            r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixhi_f16_w32_gfx942",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixhi_f16_w32_gfx942(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                            UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                            r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixhi_f16_w64_gfx942",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixhi_f16_w64_gfx942(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                            UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                            r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mix_f32_w32_gfx950",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mix_f32_w32_gfx950(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                          UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                          r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mix_f32_w64_gfx950",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mix_f32_w64_gfx950(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                          UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                          r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixlo_f16_w32_gfx950",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixlo_f16_w32_gfx950(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                            UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                            r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixlo_f16_w64_gfx950",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixlo_f16_w64_gfx950(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                            UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                            r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixhi_f16_w32_gfx950",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixhi_f16_w32_gfx950(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                            UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                            r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(
      cases, "fp", "v_mad_mixhi_f16_w64_gfx950",
      [](Operands &r, uint64_t flags) {
        return rj_internal_arith_v_mad_mixhi_f16_w64_gfx950(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                            UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                            r.c[0], &r.status);
      },
      OperandLayout::Float32Inputs);
  add(cases, "fp", "v_mul_legacy_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_legacy_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         r.b[0], &r.status);
  });
  add(cases, "fp", "v_mul_legacy_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_legacy_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         r.b[0], &r.status);
  });
  add(cases, "fp", "v_mad_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_legacy_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_legacy_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_mad_legacy_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mad_legacy_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fma_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fma_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_fma_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_fma_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_add_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_add_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_mul_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_mul_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                     &r.status);
  });
  add(cases, "fp", "v_add_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_add_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_sub_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_sub_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_mul_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_mul_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, r.b[0],
                                                    &r.status);
  });
  // Wave 2 qualifies selection, rounding and FREXP on the older and CDNA5 exports.
  // The coverage gate compares the CSV against the declared symbols, so each new
  // entry point needs its own row even where it wraps an existing model.
  add(cases, "fp", "v_ceil_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_ceil_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_floor_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i16_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i16_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                           &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i16_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i16_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                             &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i16_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i16_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                           &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i16_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i16_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                             &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                           &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                             &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                           &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                             &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f64_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f64_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a,
                                                           &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a,
                                                             &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f64_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f64_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a,
                                                           &r.status);
  });
  add(cases, "fp", "v_frexp_exp_i32_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_exp_i32_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a,
                                                             &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w32_gfx10(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a,
                                                          &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w64_gfx10(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_frexp_mant_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a,
                                                          &r.status);
  });
  add(cases, "fp", "v_max3_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_num_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_num_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_num_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_num_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_num_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_num_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_max3_num_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max3_num_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_max_num_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_num_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_max_num_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_num_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_max_num_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_num_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                       &r.status);
  });
  add(cases, "fp", "v_max_num_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_max_num_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                       &r.status);
  });
  add(cases, "fp", "v_maximum3_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum3_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximum3_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum3_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximum3_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum3_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximum3_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum3_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximum_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_maximum_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_maximum_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                       &r.status);
  });
  add(cases, "fp", "v_maximum_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximum_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                       &r.status);
  });
  add(cases, "fp", "v_maximumminimum_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximumminimum_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximumminimum_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximumminimum_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximumminimum_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximumminimum_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_maximumminimum_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maximumminimum_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_num_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_num_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_num_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_num_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_num_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_num_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_maxmin_num_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_maxmin_num_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_num_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_num_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_num_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_num_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_num_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_num_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_med3_num_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_med3_num_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_num_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_num_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_num_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_num_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_num_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_num_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_min3_num_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min3_num_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_min_num_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_min_num_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_min_num_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                       &r.status);
  });
  add(cases, "fp", "v_min_num_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_min_num_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                       &r.status);
  });
  add(cases, "fp", "v_minimum3_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum3_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimum3_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum3_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimum3_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum3_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimum3_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum3_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimum_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_minimum_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_minimum_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b,
                                                       &r.status);
  });
  add(cases, "fp", "v_minimum_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimum_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, r.b,
                                                       &r.status);
  });
  add(cases, "fp", "v_minimummaximum_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimummaximum_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimummaximum_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimummaximum_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimummaximum_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimummaximum_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_minimummaximum_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minimummaximum_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_num_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_num_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_num_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_num_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_num_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_num_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_minmax_num_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_minmax_num_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_max_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_max_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_max_num_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_num_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], &r.status);
  });
  add(cases, "fp", "v_pk_max_num_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_max_num_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], &r.status);
  });
  add(cases, "fp", "v_pk_maximum_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_maximum_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], &r.status);
  });
  add(cases, "fp", "v_pk_maximum_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_maximum_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], &r.status);
  });
  add(cases, "fp", "v_pk_min_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_min_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_min_num_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_num_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], &r.status);
  });
  add(cases, "fp", "v_pk_min_num_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_min_num_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], &r.status);
  });
  add(cases, "fp", "v_pk_minimum_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_minimum_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], &r.status);
  });
  add(cases, "fp", "v_pk_minimum_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_minimum_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        r.b[0], &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_rndne_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_trunc_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_trunc_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });

  // Wave 3 reporting entry points: the ordinary gfx10/gfx11/gfx12xx ADD, SUB,
  // SUBREV, MUL, MUL_DX9_ZERO, FMA, FMAC, FMAAK, FMAMK and packed FP16 forms.
  // Registered here so the exact-coverage check sees every public symbol.
  add(cases, "fp", "v_add_f16_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_add_f16_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_add_f16_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_add_f16_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f16_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_add_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_add_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_fma_f16_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f16_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 r.c[0], &r.status);
  });
  add(cases, "fp", "v_fma_f16_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f16_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_fma_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_fma_f16_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f16_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 r.c[0], &r.status);
  });
  add(cases, "fp", "v_fma_f16_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f16_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_fma_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_fma_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 r.c[0], &r.status);
  });
  add(cases, "fp", "v_fma_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_fma_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 r.c[0], &r.status);
  });
  add(cases, "fp", "v_fma_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.c[0], &r.status);
  });
  add(cases, "fp", "v_fmaak_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.literal, &r.status);
  });
  add(cases, "fp", "v_fmaak_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.literal, &r.status);
  });
  add(cases, "fp", "v_fmaak_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   r.literal, &r.status);
  });
  add(cases, "fp", "v_fmaak_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmaak_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     r.literal, &r.status);
  });
  add(cases, "fp", "v_fmac_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_fmac_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_fmac_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                  &r.status);
  });
  add(cases, "fp", "v_fmac_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmac_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_fmamk_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.literal,
                                                   r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmamk_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     r.literal, r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmamk_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.literal,
                                                   r.b[0], &r.status);
  });
  add(cases, "fp", "v_fmamk_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fmamk_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     r.literal, r.b[0], &r.status);
  });
  add(cases, "fp", "v_mul_dx9_zero_f32_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], &r.status);
  });
  add(cases, "fp", "v_mul_dx9_zero_f32_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], &r.status);
  });
  add(cases, "fp", "v_mul_dx9_zero_f32_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          r.b[0], &r.status);
  });
  add(cases, "fp", "v_mul_dx9_zero_f32_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                            r.b[0], &r.status);
  });
  add(cases, "fp", "v_mul_f16_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_mul_f16_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_mul_f16_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_mul_f16_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f16_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_mul_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_mul_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_add_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_add_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_fma_f16_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fma_f16_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fma_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fma_f16_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fma_f16_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fma_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fma_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_pk_fmac_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_fmac_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_pk_mul_f16_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_pk_mul_f16_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_sub_f16_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_sub_f16_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_sub_f16_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_sub_f16_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f16_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_sub_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_sub_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sub_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                 &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_subrev_f16_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f16_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      &r.status);
  });
  add(cases, "fp", "v_subrev_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  add(cases, "fp", "v_subrev_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_subrev_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                    &r.status);
  });
  // GFX10 and GFX1250 routes for the exponent and division families this change adds.
  add(cases, "fp", "v_fract_f64_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w32_gfx10(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w64_gfx10(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_fract_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, &r.status);
  });
  add(cases, "fp", "v_add_f64_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w32_gfx10(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_add_f64_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_add_f64_w64_gfx10(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w32_gfx10(flags, UINT32_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_mul_f64_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_mul_f64_w64_gfx10(flags, UINT64_MAX, 0, r.d, r.a, r.b, &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_ldexp_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_ldexp_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w32_gfx10(flags, UINT32_MAX, 0, r.d, r.a, r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w64_gfx10(flags, UINT64_MAX, 0, r.d, r.a, r.b[0],
                                                   &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_ldexp_f64_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ldexp_f64_w64_gfx1250(flags, UINT64_MAX, 0, r.d, r.a, r.b[0],
                                                     &r.status);
  });
  add(cases, "fp", "v_fma_f64_w32_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w32_gfx1010(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                   &r.status);
  });
  add(cases, "fp", "v_fma_f64_w64_gfx1010", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fma_f64_w64_gfx1010(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                   &r.status);
  });
  add(cases, "fp", "v_div_fixup_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                       r.c[0], &r.status);
  });
  add(cases, "fp", "v_div_fixup_f64_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f64_w32_gfx10(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c,
                                                       &r.status);
  });
  add(cases, "fp", "v_div_fixup_f64_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fixup_f64_w64_gfx10(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c,
                                                       &r.status);
  });
  add(cases, "fp", "v_div_fmas_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], 0, &r.status);
  });
  add(cases, "fp", "v_div_fmas_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], r.b[0],
                                                      r.c[0], 0, &r.status);
  });
  add(cases, "fp", "v_div_fmas_f64_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f64_w32_gfx10(flags, UINT32_MAX, 0, r.d, r.a, r.b, r.c, 0,
                                                      &r.status);
  });
  add(cases, "fp", "v_div_fmas_f64_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_div_fmas_f64_w64_gfx10(flags, UINT64_MAX, 0, r.d, r.a, r.b, r.c, 0,
                                                      &r.status);
  });
}

} // namespace rocjitsu::arith::test
