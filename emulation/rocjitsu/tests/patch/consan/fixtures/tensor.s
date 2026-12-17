// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifdef CONSAN_TENSOR_MIXED
// The full tile [136, 264) exceeds LDS, but the store reads only [136, 140).
#define GROUP_BYTES 256
#endif

#ifdef CONSAN_DESCRIPTOR_LAYOUT
#define CONSAN_SGPRS 24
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
#ifndef CONSAN_DESCRIPTOR_LAYOUT
  LOAD32 s6, s[4:5], 8
  s_wait_kmcnt 0
#endif
#if defined(CONSAN_TENSOR_EXTENT)
#define TENSOR_LDS_BASE 1022
#elif defined(CONSAN_TENSOR_STORE) && !defined(CONSAN_DESCRIPTOR_LAYOUT)
#define TENSOR_LDS_BASE 136
#else
#define TENSOR_LDS_BASE 128
#endif
  v_mov_b32 v1, TENSOR_LDS_BASE
  VECTOR_ADD v7, 0x1250c000, v0
#ifdef CONSAN_DESCRIPTOR_LAYOUT
  // Two lanes seed eight distinct LDS words, including any holes or masked sources.
  v_cmp_gt_u32 vcc_lo, 2, v0
  s_mov_b32 exec_lo, vcc_lo
  v_lshlrev_b32 v3, 2, v0
  VECTOR_ADD v8, 100, v3
#ifdef CONSAN_TENSOR_SCATTER
  // Duplicate destinations receive the same value in either write order.
  v_mov_b32 v9, v8
#else
  VECTOR_ADD v9, 101, v3
#endif
  VECTOR_ADD v10, 102, v3
  VECTOR_ADD v11, 103, v3
  v_lshlrev_b32 v2, 4, v0
  VECTOR_ADD v2, TENSOR_LDS_BASE, v2
  DS_STORE_B128 v2, v[8:11]
  s_wait_dscnt 0
  s_mov_b32 exec_lo, -1
#elif defined(CONSAN_TENSOR_STORE)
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
#ifdef CONSAN_DESCRIPTOR_LAYOUT
  s_mov_b64 s[20:21], 0
  s_mov_b64 s[22:23], 0
  // Global rows in the first eight payload words are three dwords apart.
  s_mov_b32 s8, 0x20000
  s_mov_b32 s9, 0x20000
  s_mov_b32 s10, 0x20000
  s_mov_b32 s11, 0x20000
  s_mov_b32 s12, 2
  s_mov_b32 s13, 3
  s_mov_b64 s[14:15], 0
#if defined(CONSAN_TENSOR_STORE) && defined(CONSAN_TENSOR_RANK2)
  // Skip column one in each global row. Stores ignore the padding field.
  s_mov_b32 s8, 0x120000
  s_mov_b32 s9, 0x10000
#elif defined(CONSAN_TENSOR_PADDING)
  s_mov_b32 s8, 0x120000  // one dword after every two dwords
#elif defined(CONSAN_TENSOR_GATHER) || defined(CONSAN_TENSOR_SCATTER)
  // One column from row 1 twice, then rows outside the two-row bound.
  s_or_b32 s0, s0, 0x80000000
  s_mov_b32 s11, 0x10000
#ifdef CONSAN_TENSOR_GATHER
  s_mov_b32 s12, 3
  s_mov_b32 s16, 0x10001
  s_mov_b32 s17, 3
  s_mov_b64 s[18:19], 0
#else
  // The last 32-bit index is out of bounds, but its low half names row 1.
  s_or_b32 s0, s0, 0x40000000
  s_mov_b32 s12, 8
  s_mov_b32 s16, 1
  s_mov_b32 s17, 1
  s_mov_b32 s18, 3
  s_mov_b32 s19, 3
  s_mov_b32 s20, 3
  s_mov_b32 s21, 3
  s_mov_b32 s22, 3
  s_mov_b32 s23, 0x10001
#endif
#elif defined(CONSAN_TENSOR_ITERATE) || defined(CONSAN_TENSOR_ITERATE_ALIAS)
  // 1x1x2, Z stride one, two iterations.
  s_mov_b32 s8, 0xa0000
  s_mov_b32 s11, 0x10000
  s_mov_b32 s12, 0x20001
  s_mov_b32 s14, 0x10000
#ifdef CONSAN_TENSOR_STORE
  s_mov_b32 s16, 1  // mask the second Z coordinate in both iterations
#else
  s_mov_b32 s16, 2
#endif
#ifdef CONSAN_TENSOR_ITERATE_ALIAS
  s_mov_b32 s17, 0
  // Without the D3 alias flag, the high half looks like a fifth tile dimension.
  s_mov_b32 s18, 0x10000
#else
  s_mov_b32 s17, 4
  s_mov_b32 s18, 3
#endif
  s_mov_b32 s19, 0x10000
#endif
#else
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
#ifdef CONSAN_TENSOR_HIGH_BOUND
  // D1 bits 79:48 encode 65536 elements even though the low half is zero.
  s_mov_b32 s10, 1
#else
  s_mov_b32 s10, 0
#endif
  s_mov_b64 s[12:13], 0
  s_mov_b64 s[14:15], 0
#endif
  s_mov_b32 vcc_lo, 0x81000009
#ifdef CONSAN_TENSOR_TWO_WRITERS
  s_cmp_eq_u32 s0, 1
#else
  s_cmp_eq_u32 s1, TENSOR_LDS_BASE
#endif
  s_mov_b32 exec_lo, CONSAN_TENSOR_EXEC
#ifdef CONSAN_TENSOR_STORE
#define TENSOR_ISSUE tensor_store_from_lds
#else
#define TENSOR_ISSUE tensor_load_to_lds
#endif
#if defined(CONSAN_TENSOR_GATHER) || defined(CONSAN_TENSOR_SCATTER) || defined(CONSAN_TENSOR_ITERATE)
  TENSOR_ISSUE s[0:3], s[8:15], s[16:19], s[20:23]
#elif defined(CONSAN_TENSOR_ITERATE_ALIAS)
  TENSOR_ISSUE s[0:3], s[8:15], s[16:19], s[16:19]
#else
  TENSOR_ISSUE s[0:3], s[8:15]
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

#ifdef CONSAN_DESCRIPTOR_LAYOUT
  v_cmp_gt_u32 vcc_lo, 2, v0
  s_mov_b32 exec_lo, vcc_lo
  v_lshlrev_b32 v2, 4, v0
  VECTOR_ADD v3, TENSOR_LDS_BASE, v2
  DS_LOAD_B128 v[8:11], v3
  s_wait_dscnt 0
  GLOBAL_STORE v2, v8, s[4:5] offset:288
  GLOBAL_STORE v2, v9, s[4:5] offset:292
  GLOBAL_STORE v2, v10, s[4:5] offset:296
  GLOBAL_STORE v2, v11, s[4:5] offset:300
  s_mov_b32 exec_lo, -1
#elif !defined(CONSAN_TENSOR_STORE)
  // Only the issuing wave checks payload. The peer value can be unordered.
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_mov_b32 exec_lo, vcc_lo
#ifdef CONSAN_TENSOR_EXTENT
  v_mov_b32 v1, 1020
  DS_LOAD_B32 v4, v1
  v_mov_b32 v5, 0
#else
  DS_LOAD_B64 v[4:5], v1
#endif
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
#ifdef CONSAN_TENSOR_EXTENT
  v_mov_b32 v1, 128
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
