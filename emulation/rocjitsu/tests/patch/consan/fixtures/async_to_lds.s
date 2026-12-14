// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "lds_fixture_macros.s"

.macro lds_offset shift, base
  v_lshlrev_b32 v2, \shift, v1
  .if \base
    VECTOR_ADD v2, \base, v2
  .endif
.endm

.macro async_copy bits, shift, base
  lds_offset \shift, \base
  // The global source uses the next lane's slot, including wraparound.
  v_lshlrev_b32 v3, \shift, v11
  .if \base
    VECTOR_ADD v3, \base, v3
  .endif
#ifdef CONSAN_ASYNC_BOUNDS
  .if \bits == 128
    // Retain bit 16 so aliasing the valid B128 slot would create a false finding.
    VECTOR_ADD v2, 0x10000, v2
  .endif
#endif
  .if \bits == 32
    // Build a full global address for the vector-only form, including carry.
    VECTOR_ADD v8, s4, v3
    v_mov_b32 v9, s5
    v_cmp_gt_u32 MASK_VCC, s4, v8
    MASK_AND_SAVE MASK_PEER_SAVE, MASK_VCC
    VECTOR_ADD v9, 1, v9
    MASK_MOVE MASK_EXEC, MASK_PEER_SAVE
    global_load_async_to_lds_b32 v2, v[8:9], off
  .else
    global_load_async_to_lds_b\bits v2, v3, s[4:5]
  .endif
  s_wait_asynccnt 0
.endm

.macro peer_read bits, shift, base
  lds_offset \shift, \base
#ifdef CONSAN_SPARSE
#ifdef CONSAN_ADJACENT
  DS_LOAD_U8 v4, v2 offset:(\bits/8)
#else
  DS_LOAD_U8 v4, v2 offset:(\bits/8-1)
#endif
#else
  .if \bits == 8
    DS_LOAD_U8 v4, v2
  .elseif \bits == 32
    DS_LOAD_B32 v4, v2
  .elseif \bits == 64
    DS_LOAD_B64 v[4:5], v2
  .else
    DS_LOAD_B128 v[4:7], v2
  .endif
#endif
  s_wait_dscnt 0
  VECTOR_ADD v2, 1024, v2
  GLOBAL_STORE v2, v4, s[4:5]
#ifndef CONSAN_SPARSE
  .if \bits >= 64
    GLOBAL_STORE v2, v5, s[4:5] offset:4
  .endif
  .if \bits == 128
    GLOBAL_STORE v2, v6, s[4:5] offset:8
    GLOBAL_STORE v2, v7, s[4:5] offset:12
  .endif
#endif
.endm

.amdgcn_target CONSAN_TARGET
.text
.globl CONSAN_KERNEL
.type CONSAN_KERNEL,@function
.p2align 8
CONSAN_KERNEL:
  LOAD64 s[4:5], s[0:1], 8
  s_wait_kmcnt 0
  v_and_b32 v1, 31, v0
  VECTOR_ADD v11, 1, v1
  v_and_b32 v11, 31, v11
#ifdef CONSAN_SPARSE
  v_cmp_eq_u32 MASK_VCC, 29, v0
#else
  v_cmp_gt_u32 MASK_VCC, 32, v0
#endif
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  async_copy 8, 2, 0
  async_copy 32, 2, 128
  async_copy 64, 3, 256
  async_copy 128, 4, 512
  MASK_MOVE MASK_EXEC, MASK_SAVE
#ifdef CONSAN_ORDERED
  s_wait_dscnt 0
  s_barrier_signal -1
  s_barrier_wait -1
#endif
#ifdef CONSAN_SPARSE
  v_cmp_eq_u32 MASK_VCC, 61, v0
#else
  v_and_b32 v12, 32, v0
  v_cmp_eq_u32 MASK_VCC, 32, v12
#endif
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  peer_read 8, 2, 0
  peer_read 32, 2, 128
  peer_read 64, 3, 256
  peer_read 128, 4, 512
  MASK_MOVE MASK_EXEC, MASK_SAVE
  v_lshlrev_b32 v2, 2, v0
  VECTOR_ADD v2, 2048, v2
  VECTOR_ADD v4, 0x1250a000, v0
  GLOBAL_STORE v2, v4, s[4:5]
  s_wait_storecnt 0
  s_endpgm
.Lkernel_end:
.size CONSAN_KERNEL, .Lkernel_end-CONSAN_KERNEL

consan_kernel_descriptor
