// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

.include "common.inc"

// Reads for data offsets must be patched. Shift counts that construct
// multicast masks must keep using the hardware rank.
kernel cluster_preload, preload=20, prefetch=197, args=80
    s_ashr_i32 s10, ttmp9, 31
    s_add_co_i32 s9, ttmp9, s10
    s_sub_co_i32 s10, ttmp9, s10
    s_lshl_b32 s11, ttmp6, 6
    s_and_b32 s12, ttmp6, 15
    s_add_co_u32 s13, s11, s12
    v_add_nc_u32_e32 v1, s13, v0
    s_and_b32 s14, ttmp6, 3
    s_lshl_b32 s15, 1, s14
    s_and_b32 s16, ttmp6, 12
    s_lshl_b32 s17, 1, s16
    cluster_barriers 8
    finish cluster_preload
