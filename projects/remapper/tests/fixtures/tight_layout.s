// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

.include "common.inc"

kernel tight_layout, prefetch=77
    s_abs_i32 s2, ttmp9
    s_sub_co_i32 s3, ttmp9, s2
    s_xor_b32 s2, ttmp9, s3
    s_load_b64 s[4:5], s[0:1], 0
    s_wait_kmcnt 0
    v_add_nc_u32_e32 v1, s2, v0
    workgroup_barriers 11
    s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    finish tight_layout

// An allocated section immediately after .text forces insertion below the kernel.
.section .guard,"ax",@progbits
    s_nop 0
