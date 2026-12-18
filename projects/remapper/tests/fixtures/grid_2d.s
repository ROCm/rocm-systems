// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

.include "common.inc"

// Independent X and Y/Z reads, including a second X read on a branch.
kernel grid_2d, args=96
    s_ashr_i32 s2, ttmp9, 31
    s_add_co_i32 s2, ttmp9, s2
    s_lshr_b32 s4, ttmp7, 16
    s_and_b32 s5, ttmp7, 0xffff
    s_cmp_eq_u32 s5, 0
    s_cbranch_scc1 .Lrow
    s_add_co_i32 s2, s5, ttmp9
.Lrow:
    v_add_nc_u32_e32 v1, s2, v0
    finish grid_2d
