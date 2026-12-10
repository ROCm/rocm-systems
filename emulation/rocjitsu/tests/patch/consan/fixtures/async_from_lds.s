// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "lds_fixture_macros.s"

.macro slot dst, lane, shift, base
  v_lshlrev_b32 \dst, \shift, \lane
  .if \base
    VECTOR_ADD \dst, \base, \dst
  .endif
.endm

.macro peer_access bits, shift, base
  slot v2, v1, \shift, \base
#ifdef CONSAN_SPARSE
  .set peer_offset, (\bits/8-1)
#ifdef CONSAN_ADJACENT
  .set peer_offset, (\bits/8)
#endif
#ifdef CONSAN_READ_PEER
  DS_LOAD_U8 v4, v2 offset:peer_offset
#else
  DS_STORE_B8 v2, v1 offset:peer_offset
#endif
#else
  // A unique dword per LDS offset, including each component of B128.
  VECTOR_ADD v4, 0x1250b001, v2
  .if \bits >= 64
    VECTOR_ADD v5, 4, v4
  .endif
  .if \bits == 128
    VECTOR_ADD v6, 8, v4
    VECTOR_ADD v7, 12, v4
  .endif
  .if \bits == 8
    DS_STORE_B8 v2, v4
  .elseif \bits == 32
    DS_STORE_B32 v2, v4
  .elseif \bits == 64
    DS_STORE_B64 v2, v[4:5]
  .else
    DS_STORE_B128 v2, v[4:7]
  .endif
#endif
.endm

.macro async_copy bits, shift, base
  slot v2, v1, \shift, \base
  // Send each lane's LDS slot to the previous lane's global output slot.
  slot v3, v11, \shift, (1024+\base)
  global_store_async_from_lds_b\bits v3, v2, s[4:5]
  s_wait_asynccnt 0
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
  VECTOR_ADD v11, 31, v1
  v_and_b32 v11, 31, v11
#ifdef CONSAN_SPARSE
  v_cmp_eq_u32 MASK_VCC, 29, v0
#else
  v_cmp_gt_u32 MASK_VCC, 32, v0
#endif
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  peer_access 8, 2, 0
  peer_access 32, 2, 128
  peer_access 64, 3, 256
  peer_access 128, 4, 512
  MASK_MOVE MASK_EXEC, MASK_SAVE
  s_wait_dscnt 0
#ifdef CONSAN_ORDERED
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
  async_copy 8, 2, 0
  async_copy 32, 2, 128
  async_copy 64, 3, 256
  async_copy 128, 4, 512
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
