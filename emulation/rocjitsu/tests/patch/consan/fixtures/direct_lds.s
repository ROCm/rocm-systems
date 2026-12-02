// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "lds_fixture_macros.s"

.amdgcn_target CONSAN_TARGET
.text
.globl CONSAN_KERNEL
.type CONSAN_KERNEL,@function
.p2align 8
CONSAN_KERNEL:
  LOAD64 s[4:5], s[0:1], 8
  consan_wait_all
  s_mov_b64 s[10:11], s[4:5]
  s_and_b32 s5, s5, 0xffff
  s_mov_b32 s6, GROUP_BYTES
  s_mov_b32 s7, 0x27004
  v_and_b32 v1, 63, v0
  v_lshlrev_b32 v2, 2, v1
#ifdef CONSAN_DIRECT_B128
  v_lshlrev_b32 v3, 4, v1
  v_add_u32 v3, 256, v3
#define B32_SOURCE v2
#else
  // Rotate the global source by one lane. The LDS destination stays at lane * 4.
  v_add_u32 v3, 4, v2
  v_and_b32 v3, 255, v3
#define B32_SOURCE v3
#endif
#ifdef CONSAN_SPARSE
  v_cmp_eq_u32 vcc, 37, v0
#else
  v_cmp_gt_u32 vcc, 64, v0
#endif
  s_and_saveexec_b64 s[8:9], vcc
#ifdef CONSAN_DIRECT_B128
  s_mov_b32 m0, 0x40000
#else
  s_mov_b32 m0, 0x10000 // CDNA3 uses the low 16 bits for the LDS destination.
#endif
  s_nop 0 // M0-to-LDS-DMA wait state.
  buffer_load_dword B32_SOURCE, s[4:7], 0 offen lds
  s_mov_b32 s12, m0
#ifdef CONSAN_DIRECT_B128
  s_mov_b32 m0, 256
  s_nop 0 // M0-to-LDS-DMA wait state.
  buffer_load_dwordx4 v3, s[4:7], 0 offen lds
#endif
  s_waitcnt vmcnt(0)
#ifdef CONSAN_DIRECT_B128
  s_mov_b32 s13, m0
#endif
  s_mov_b64 exec, s[8:9]
#ifdef CONSAN_ORDERED
  s_waitcnt lgkmcnt(0)
  s_barrier
#endif

#ifdef CONSAN_SPARSE
  v_cmp_eq_u32 vcc, 101, v0
#else
  v_and_b32 v12, 64, v0
  v_cmp_eq_u32 vcc, 64, v12
#endif
  s_and_saveexec_b64 s[8:9], vcc
#ifdef CONSAN_ADJACENT
  ds_read_b32 v4, v2 offset:4
#else
  ds_read_b32 v4, v2
#endif
#ifdef CONSAN_DIRECT_B128
#ifdef CONSAN_ADJACENT
  ds_read_b32 v8, v3 offset:16
#elif defined(CONSAN_SPARSE)
  ds_read_b32 v8, v3 offset:12
#else
  ds_read_b128 v[8:11], v3
#endif
#endif
  s_waitcnt lgkmcnt(0)
  // Write peer observations immediately after the global source array.
  v_add_u32 v2, GROUP_BYTES, v2
#ifdef CONSAN_DIRECT_B128
  v_add_u32 v3, GROUP_BYTES, v3
#endif
  GLOBAL_STORE v2, v4, s[10:11]
#ifdef CONSAN_DIRECT_B128
  GLOBAL_STORE v3, v8, s[10:11]
#ifndef CONSAN_SPARSE
  GLOBAL_STORE v3, v9, s[10:11] offset:4
  GLOBAL_STORE v3, v10, s[10:11] offset:8
  GLOBAL_STORE v3, v11, s[10:11] offset:12
#endif
#endif
  s_mov_b64 exec, s[8:9]
  // Every workitem publishes an independent control after the EXEC restore.
  v_lshlrev_b32 v2, 2, v0
  v_add_u32 v2, (2 * GROUP_BYTES), v2
  v_add_u32 v4, 0xd7100000, v0
  v_add_u32 v4, s12, v4
#ifdef CONSAN_DIRECT_B128
  v_add_u32 v4, s13, v4
#endif
  GLOBAL_STORE v2, v4, s[10:11]
  s_waitcnt vmcnt(0)
  s_endpgm
.Lkernel_end:
.size CONSAN_KERNEL, .Lkernel_end-CONSAN_KERNEL

consan_kernel_descriptor
