// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifdef CONSAN_TENSOR_MIXED
// The full tile [136, 264) exceeds LDS, but the store reads only [136, 140).
#define GROUP_BYTES 256
#endif

#include "lds_fixture_macros.s"

.amdgcn_target CONSAN_TARGET
.text
.globl CONSAN_KERNEL
.type CONSAN_KERNEL,@function
.p2align 8
CONSAN_KERNEL:
  LOAD64 s[4:5], s[0:1], 8
  s_wait_kmcnt 0
  LOAD32 s6, s[4:5], 8
  s_wait_kmcnt 0
#ifdef CONSAN_TENSOR_STORE
#define TENSOR_LDS_BASE 136
#else
#define TENSOR_LDS_BASE 128
#endif
  v_mov_b32 v1, TENSOR_LDS_BASE
  VECTOR_ADD v7, 0x1250c000, v0
#ifdef CONSAN_TENSOR_STORE
  // The DMA reads the high eight bytes of this aligned LDS initialization.
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_mov_b32 exec_lo, vcc_lo
  v_mov_b32 v2, 128
  v_mov_b32 v8, 0
  v_mov_b32 v9, 0
  v_mov_b32 v10, 0xf4c38167
  v_mov_b32 v11, 0xb598273d
  DS_STORE_B128 v2, v[8:11]
  s_wait_dscnt 0
  s_mov_b32 exec_lo, -1
#elif defined(CONSAN_TENSOR_MULTI)
  // Prefill the last element so the host can distinguish zero-fill from a skipped copy.
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_mov_b32 exec_lo, vcc_lo
  v_mov_b32 v2, -1
  DS_STORE_B32 v1, v2 offset:28
  s_wait_dscnt 0
  s_mov_b32 exec_lo, -1
#endif
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_cmp_eq_u32 vcc_lo, 1
#ifdef CONSAN_TENSOR_TWO_WRITERS
  // Both waves use the same instruction. Their 128-dword tiles are offset by one dword.
  s_mov_b32 s1, 128
  s_cselect_b32 s1, s1, 132
  s_mov_b32 s0, 1
#else
  s_cselect_b32 s0, 1, 0
  s_mov_b32 s1, TENSOR_LDS_BASE
#endif
  s_mov_b32 s2, s4
  s_and_b32 s3, s5, 0x01ffffff
  s_or_b32 s3, s3, 0x80000000
#ifdef CONSAN_TENSOR_STORE
  s_and_b32 s8, s6, 0x30001
#else
  s_and_b32 s8, s6, 0x30000
#endif
#if defined(CONSAN_TENSOR_TWO_WRITERS)
  s_mov_b32 s9, 0x800000
  s_mov_b32 s11, 0x800000
#elif defined(CONSAN_TENSOR_MULTI)
  s_mov_b32 s9, 0x70000
  s_mov_b32 s11, 0x80000
#elif defined(CONSAN_TENSOR_MIXED)
  // The first four sampled addresses are distinct and globally masked.
  s_mov_b32 s9, 0x10000
  s_mov_b32 s11, 0x200000
#elif defined(CONSAN_TENSOR_MASKED) || defined(CONSAN_TENSOR_HIGH_BOUND)
  s_mov_b32 s9, 0
  s_mov_b32 s11, 0x10000
#else
  s_mov_b32 s9, 0x10000
  s_mov_b32 s11, 0x10000
#endif
#ifdef CONSAN_TENSOR_UNSUPPORTED
  // A valid 1x1 rank-two tile transfers its element with ordinary completion.
  s_mov_b32 s10, 0x10000
  s_mov_b64 s[12:13], 1
#else
#ifdef CONSAN_TENSOR_HIGH_BOUND
  // D1 bits 79:48 encode 65536 elements even though the low half is zero.
  s_mov_b32 s10, 1
#else
  s_mov_b32 s10, 0
#endif
  s_mov_b64 s[12:13], 0
#endif
  s_mov_b64 s[14:15], 0
  s_mov_b32 vcc_lo, 0x81000009
#ifdef CONSAN_TENSOR_TWO_WRITERS
  s_cmp_eq_u32 s0, 1
#else
  s_cmp_eq_u32 s1, TENSOR_LDS_BASE
#endif
  s_mov_b32 exec_lo, CONSAN_TENSOR_EXEC
#ifdef CONSAN_TENSOR_STORE
  tensor_store_from_lds s[0:3], s[8:15]
#else
  tensor_load_to_lds s[0:3], s[8:15]
#endif
  s_cselect_b32 s7, vcc_lo, 0
  s_wait_tensorcnt 0
  VECTOR_ADD v7, 1, v7
  s_mov_b32 exec_lo, -1
  VECTOR_ADD v7, s7, v7
  v_lshlrev_b32 v2, 2, v0
#ifdef CONSAN_TENSOR_TWO_WRITERS
  // Keep the state output beyond the 128-dword source. The replay checks the
  // write/write conflict without an LDS read of the unordered payload.
  GLOBAL_STORE v2, v7, s[4:5] offset:512
#else
  GLOBAL_STORE v2, v7, s[4:5] offset:32

#ifndef CONSAN_TENSOR_STORE
  // Only the issuing wave checks payload. The peer value can be unordered.
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_mov_b32 exec_lo, vcc_lo
  DS_LOAD_B64 v[4:5], v1
  s_wait_dscnt 0
  v_mov_b32 v2, 0
  GLOBAL_STORE v2, v4, s[4:5] offset:12
  GLOBAL_STORE v2, v5, s[4:5] offset:16
#ifdef CONSAN_TENSOR_MULTI
  DS_LOAD_B32 v6, v1 offset:28
  s_wait_dscnt 0
  GLOBAL_STORE v2, v6, s[4:5] offset:20
#endif
  s_mov_b32 exec_lo, -1
#endif
  v_cmp_eq_u32 vcc_lo, 61, v0
  s_mov_b32 exec_lo, vcc_lo
#if defined(CONSAN_TENSOR_STORE) && !defined(CONSAN_TENSOR_READ_PEER)
  DS_STORE_B8 v1, v0 offset:CONSAN_TENSOR_PEER
#else
  DS_LOAD_U8 v6, v1 offset:CONSAN_TENSOR_PEER
#endif
  s_wait_dscnt 0
  s_mov_b32 exec_lo, -1
#endif
  s_wait_storecnt 0
  s_endpgm
.Lkernel_end:
.size CONSAN_KERNEL, .Lkernel_end-CONSAN_KERNEL

consan_kernel_descriptor
