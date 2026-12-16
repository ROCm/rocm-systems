// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

.include "common.inc"

// A zero-size FUNC symbol forces analysis to infer the end from .text.
kernel cluster_2d, prefetch=0, args=336
    s_and_b32 s3, ttmp7, 0xffff
    s_add_co_u32 s2, s3, ttmp9
    s_bfe_u32 s9, ttmp6, 0x40004
    v_add_nc_u32_e32 v2, s9, v0
    s_mov_b32 s7, ttmp6
    s_bfe_u32 s13, s7, 0x40004
    s_mul_i32 s13, s13, 4
    s_lshl_b32 s7, 15, s13
    s_and_b32 s8, ttmp6, 15
    s_add_co_u32 s8, s8, s2
    v_add_nc_u32_e32 v1, s8, v0
    cluster_barriers 12
    s_barrier_signal -3
    // tensor_store_from_lds s[56:59], s[60:67], null, null. This form
    // requires the ISA table when LLVM emits .long for the first word.
    .long 0xd0314000, 0x7c000000, 0x7c7c3c38
    s_endpgm
