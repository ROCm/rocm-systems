// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

.include "common.inc"

// X-only dispatch with sixteen argument dwords after the kernarg pointer.
kernel preload, preload=16, prefetch=225
    s_abs_i32 s6, ttmp9
    s_sub_co_i32 s6, ttmp9, s6
    s_xor_b32 s6, ttmp9, s6
    s_mul_i32 s7, s6, s2
    v_add_nc_u32_e32 v1, s7, v0
    s_cmp_lt_u32 s6, s3
    s_cbranch_scc0 .Ldone
    v_add3_u32 v2, v1, ttmp9, v0
    workgroup_barriers 1
.Ldone:
    finish preload
