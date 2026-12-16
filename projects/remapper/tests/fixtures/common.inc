// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx1250 wave32 test kernels. Keep .text page-aligned with room for downward growth.
.macro kernel name, preload=0, prefetch=255, args=64
    .text
    .p2align 13
    .globl \name
    .protected \name
    .type \name,@function
\name:
    .pushsection .rodata,"a",@progbits
    .p2align 6
    .amdhsa_kernel \name
        .amdhsa_kernarg_size \args
        .amdhsa_user_sgpr_kernarg_segment_ptr 1
        .amdhsa_user_sgpr_kernarg_preload_length \preload
        .amdhsa_next_free_vgpr 32
        .amdhsa_next_free_sgpr 105
        .amdhsa_wavefront_size32 1
        .amdhsa_inst_pref_size \prefetch
    .end_amdhsa_kernel
    .popsection
    s_mov_b64 s[64:65], 0
    v_nop
    global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE th:TH_LOAD_RT
.endm

.macro finish name
    s_endpgm
    .size \name, .-\name
.endm

.macro cluster_barriers count
    .rept \count
        s_barrier_signal -3
        s_barrier_wait 0xfffd
    .endr
.endm

.macro workgroup_barriers count
    .rept \count
        s_barrier_signal -1
        s_barrier_wait 0xffff
    .endr
.endm
