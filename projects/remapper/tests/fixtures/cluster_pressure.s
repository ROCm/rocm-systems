// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

.include "common.inc"

// Leave exactly s32 and s105 free for logical rank and X. A live M0
// would need a third spare register for the marker stubs.
kernel cluster_pressure, args=88
    .irp base, 4, 8, 12, 16, 20, 24, 28, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 96, 100
        s_load_b128 s[\base:\base+3], s[0:1], 0
    .endr
    s_wait_kmcnt 0
    s_mov_b32 s33, 0
    s_mov_b64 s[34:35], 0
    s_mov_b32 s104, 0
    s_ashr_i32 s2, ttmp9, 31
    s_add_co_i32 s2, ttmp9, s2
    s_sub_co_i32 s2, ttmp9, s2
    s_and_b32 s3, ttmp6, 15
    s_add_co_u32 s4, s2, s3
    v_add_nc_u32_e32 v1, s4, v0
    s_and_b32 s5, ttmp6, 13
    s_lshl_b32 s6, 1, s5
    s_and_b32 s7, ttmp6, 14
    s_lshl_b32 s8, 1, s7
    cluster_barriers 11
    workgroup_barriers 72
    finish cluster_pressure
