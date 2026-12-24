// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Unary math workload registration across CPU and semantics modes.

#include "benchmark/workloads.h"
#include "rj_arith/detail/rj_arith_math.h"

namespace rocjitsu::arith::test {

// Append MATH workloads and their supported CPU/semantics variants.
void add_math(std::vector<Benchmark> &cases) {
  add(cases, "math", "v_exp_legacy_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_legacy_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_exp_legacy_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_legacy_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_log_legacy_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_legacy_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_log_legacy_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_legacy_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_exp_legacy_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_legacy_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_exp_legacy_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_legacy_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_log_legacy_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_legacy_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_log_legacy_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_legacy_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_exp_legacy_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_legacy_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_exp_legacy_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_legacy_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_log_legacy_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_legacy_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_log_legacy_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_legacy_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_trig_preop_f64_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trig_preop_f64_w32_gfx908(flags, UINT32_MAX, 0, r.d, r.a, r.b[0],
                                                         &r.status);
  });
  add(cases, "math", "v_trig_preop_f64_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trig_preop_f64_w64_gfx908(flags, UINT64_MAX, 0, r.d, r.a, r.b[0],
                                                         &r.status);
  });
  add(cases, "math", "v_trig_preop_f64_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trig_preop_f64_w32_gfx942(flags, UINT32_MAX, 0, r.d, r.a, r.b[0],
                                                         &r.status);
  });
  add(cases, "math", "v_trig_preop_f64_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trig_preop_f64_w64_gfx942(flags, UINT64_MAX, 0, r.d, r.a, r.b[0],
                                                         &r.status);
  });
  add(cases, "math", "v_trig_preop_f64_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trig_preop_f64_w32_gfx1250(flags, UINT32_MAX, 0, r.d, r.a, r.b[0],
                                                          &r.status);
  });
  add(cases, "math", "v_rcp_bf16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_bf16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_rsq_bf16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_bf16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_sqrt_bf16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_bf16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_exp_bf16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_bf16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_log_bf16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_bf16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_sin_bf16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_bf16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_cos_bf16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_bf16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_tanh_bf16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_tanh_bf16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_tanh_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_tanh_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_tanh_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_tanh_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_rcp_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_rsq_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_rsq_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_exp_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_exp_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_trunc_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_trunc_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_ceil_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_floor_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_rndne_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_rndne_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_trunc_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_trunc_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_ceil_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_floor_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_rndne_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_rndne_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_fract_f16_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_fract_f16_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_fract_f32_w32_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w32_gfx942(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_fract_f32_w64_gfx942", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w64_gfx942(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_trunc_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_ceil_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_floor_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_trunc_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_ceil_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_floor_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });

  add(cases, "math", "v_rcp_iflag_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                       &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                       &r.status);
  });
  add(cases, "math", "v_trig_preop_f64_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trig_preop_f64_w32(flags, UINT32_MAX, 0, r.d, r.a, r.b[0],
                                                  &r.status);
  });
  add(cases, "math", "v_trig_preop_f64_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trig_preop_f64_w32_gfx12(flags, UINT32_MAX, 0, r.d, r.a, r.b[0],
                                                        &r.status);
  });
  add(cases, "math", "v_trig_preop_f64_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trig_preop_f64_w64(flags, UINT64_MAX, 0, r.d, r.a, r.b[0],
                                                  &r.status);
  });
  add(cases, "math", "v_trig_preop_f64_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trig_preop_f64_w64_gfx12(flags, UINT64_MAX, 0, r.d, r.a, r.b[0],
                                                        &r.status);
  });
  add(cases, "math", "v_sin_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_trunc_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_trunc_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_trunc_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_ceil_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_floor_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_trunc_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_ceil_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_floor_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_trunc_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_trunc_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_trunc_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_trunc_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w64", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w64(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w64_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w64_gfx12(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_trunc_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_trunc_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rndne_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add_flag_variant(
      cases, "math", "v_rcp_f32_w32_gfx12",
      [](Operands &r, uint64_t flags, uint64_t modifiers) {
        return rj_internal_arith_v_rcp_f32_w32_gfx12(flags, UINT32_MAX, modifiers, r.d[0], r.a[0],
                                                     &r.status);
      },
      RJ_INTERNAL_ARITH_ALU_OMOD_2, "OMOD x2");
  add(cases, "math", "v_rsq_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w32", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w32(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w32_gfx12", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w32_gfx12(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f16_w32_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w32_gfx908(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_fract_f16_w64_gfx908", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w64_gfx908(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_rcp_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_rsq_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_trig_preop_f64_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trig_preop_f64_w32_gfx950(flags, UINT32_MAX, 0, r.d, r.a, r.b[0],
                                                         &r.status);
  });
  add(cases, "math", "v_trig_preop_f64_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trig_preop_f64_w64_gfx950(flags, UINT64_MAX, 0, r.d, r.a, r.b[0],
                                                         &r.status);
  });
  add(cases, "math", "v_trunc_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_trunc_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_ceil_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_floor_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_rndne_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_rndne_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_fract_f16_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_fract_f16_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_trunc_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_trunc_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_ceil_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_ceil_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_floor_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_floor_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_rndne_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_rndne_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                         &r.status);
  });
  add(cases, "math", "v_fract_f32_w32_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w32_gfx950(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_fract_f32_w64_gfx950", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w64_gfx950(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  // Wave 2 qualifies selection, rounding and FREXP on the older and CDNA5 exports.
  // The coverage gate compares the CSV against the declared symbols, so each new
  // entry point needs its own row even where it wraps an existing model.
  add(cases, "math", "v_ceil_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_ceil_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_ceil_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_ceil_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_ceil_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                    &r.status);
  });
  add(cases, "math", "v_floor_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_floor_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_floor_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_floor_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_floor_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_frexp_mant_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                          &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                        &r.status);
  });
  add(cases, "math", "v_frexp_mant_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_frexp_mant_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                          &r.status);
  });
  add(cases, "math", "v_rndne_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_rndne_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_rndne_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_rndne_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rndne_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_trunc_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_trunc_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_trunc_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_trunc_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_trunc_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });

  // GFX10 routes for the SFU and trigonometric families qualified in this change.
  add(cases, "math", "v_cos_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_cos_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_cos_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_exp_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_exp_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_log_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_log_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                       &r.status);
  });
  add(cases, "math", "v_rcp_iflag_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rcp_iflag_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                       &r.status);
  });
  add(cases, "math", "v_rsq_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_rsq_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_rsq_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sin_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sin_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_sqrt_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_sqrt_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });

  // Wave 3 reporting entry points: the ordinary gfx10/gfx11/gfx1201 FRACT forms.
  add(cases, "math", "v_fract_f16_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f16_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f16_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_fract_f16_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_fract_f16_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f16_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f16_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_fract_f16_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f16_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_fract_f32_w32_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w32_gfx10(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f32_w32_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w32_gfx11(flags, UINT32_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f32_w32_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w32_gfx1201(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_fract_f32_w32_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w32_gfx1250(flags, UINT32_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_fract_f32_w64_gfx10", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w64_gfx10(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f32_w64_gfx11", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w64_gfx11(flags, UINT64_MAX, 0, r.d[0], r.a[0], &r.status);
  });
  add(cases, "math", "v_fract_f32_w64_gfx1201", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w64_gfx1201(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
  add(cases, "math", "v_fract_f32_w64_gfx1250", [](Operands &r, uint64_t flags) {
    return rj_internal_arith_v_fract_f32_w64_gfx1250(flags, UINT64_MAX, 0, r.d[0], r.a[0],
                                                     &r.status);
  });
}

} // namespace rocjitsu::arith::test
