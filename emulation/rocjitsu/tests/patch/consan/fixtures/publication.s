// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#if CONSAN_LEGACY || defined(__gfx1100__)
#define CONSAN_SGPRS 32
#endif
#define CONSAN_PUBLICATION 1

#if CONSAN_CASE == 7 || CONSAN_CASE == 8
#define CONSAN_VGPRS 24
#define PUBLICATION_ADDEND v16
#else
#define PUBLICATION_ADDEND v4
#endif

#if CONSAN_CASE == 10
// Keep v7 available for a fresh lane-zero store offset after the atomic.
#define PUBLICATION_LDS_OFFSET v14
#else
#define PUBLICATION_LDS_OFFSET v7
#endif

#include "lds_fixture_macros.s"

.amdgcn_target CONSAN_TARGET
.text
.globl CONSAN_KERNEL
.type CONSAN_KERNEL,@function
.p2align 8
CONSAN_KERNEL:
  LOAD64 s[4:5], s[0:1], 0
  LOAD64 s[6:7], s[0:1], 8
#if CONSAN_CASE == 4
  LOAD64 vcc, s[0:1], 8
#endif
#if CONSAN_LEGACY || defined(__gfx1100__)
  s_waitcnt lgkmcnt(0)
#else
  s_wait_kmcnt 0
#endif
  s_mov_b32 vcc_lo, 0x12500001
  MASK_MOVE MASK_EXEC, 1
  s_cmp_eq_u32 s0, s0
#if CONSAN_LEGACY || defined(__gfx1100__)
  s_mov_b64 s[30:31], s[4:5]
#else
  v_mov_b32 v2, s4
  v_mov_b32 v3, s5
#endif
  v_lshrrev_b32 PUBLICATION_LDS_OFFSET, WAVE_SHIFT-2, v0
#if CONSAN_CASE == 3
  // Lane zero in waves 0 and 1 selects the first and second aligned U32.
#if CONSAN_LEGACY || defined(__gfx1100__)
  v_cmp_eq_u32 MASK_VCC, CONSAN_WAVE_SIZE, v0
#if CONSAN_WAVE_SIZE == 64
  s_and_b64 s[8:9], vcc, 1
#else
  s_and_b32 s8, vcc_lo, 1
#endif
  s_cselect_b32 s8, 4, 0
  s_add_u32 s30, s30, s8
  s_cselect_b32 s8, 1, 0
  s_add_u32 s31, s31, s8
  s_mov_b32 vcc_lo, 0x12500001
  s_cmp_eq_u32 s0, s0
#else
  VECTOR_ADD v2, v7, v2
#endif
#endif
  VECTOR_ADD v8, 10, v0
  DS_STORE_B32 PUBLICATION_LDS_OFFSET, v8
#if CONSAN_CASE == 5 || CONSAN_CASE == 9
#if CONSAN_LEGACY
  s_waitcnt lgkmcnt(0)
#else
  s_wait_dscnt 0
#endif
#endif
#if CONSAN_CASE == 4
  // The previous kernarg load into VCC does not describe this token store.
  s_mov_b64 vcc, s[4:5]
  v_mov_b32 v14, 0
  GLOBAL_STORE v14, v14, vcc
#endif
#if CONSAN_LEGACY || defined(__gfx1100__)
  v_mov_b32 v0, 0
#if defined(__gfx1100__)
  v_mov_b32 v1, 1
  s_waitcnt_vscnt null, 0
#if CONSAN_CASE == 2
  s_nop 0
#else
  s_waitcnt lgkmcnt(0)
#endif
  global_atomic_add_u32 v0, v0, v1, s[30:31] glc
  s_waitcnt vmcnt(0)
  buffer_gl1_inv
  buffer_gl0_inv
#else
  s_waitcnt vmcnt(0)
  v_mov_b32 v1, 1
#if CONSAN_CASE == 2 || CONSAN_CASE == 5
  .rept 3
    s_nop 0
  .endr
#else
  buffer_wbl2 sc1
  s_waitcnt vmcnt(0) lgkmcnt(0)
#endif
  global_atomic_add v0, v0, v1, s[30:31] sc0
  s_waitcnt vmcnt(0)
  buffer_inv sc1
#endif
  v_mov_b32 v5, v0
#else
#if CONSAN_CASE == 6
  DS_LOAD_B32 v4, v7
#if defined(__gfx1201__)
  s_wait_loadcnt_dscnt 0
#else
  s_wait_dscnt 0
#endif
#endif
#if CONSAN_CASE == 7 || CONSAN_CASE == 8
  v_wmma_f32_16x16x32_f16 v[16:23], v[0:7], v[0:7], v[16:23]
#if CONSAN_CASE == 8
  .rept 4
    v_nop
  .endr
#endif
#endif
#if CONSAN_CASE == 9
  ds_load_b32 v2, v7
  s_nop 0
#endif
#if CONSAN_CASE == 10
  // Give lane 32 its own aligned counter word, leaving lane 0's address intact.
  s_mov_b32 exec_lo, 0
  s_mov_b32 exec_hi, 1
  s_or_b32 s8, s4, 4
  v_mov_b32 v2, s8
  v_mov_b32 v3, s5
  s_cmp_eq_u32 s0, s0
  s_mov_b32 exec_lo, 1
#endif
  v_mov_b32 PUBLICATION_ADDEND, 1
#if defined(__gfx1201__)
  s_wait_storecnt 0
#if CONSAN_CASE == 2 || CONSAN_CASE == 5 || CONSAN_CASE == 9
  s_nop 0
#else
  s_wait_loadcnt_dscnt 0
#endif
#else
  s_wait_loadcnt 0
  s_wait_storecnt 0
#if CONSAN_CASE == 2 || CONSAN_CASE == 5 || CONSAN_CASE == 9
  .rept 3
    s_nop 0
  .endr
#else
  global_wb scope:SCOPE_DEV
#endif
  s_wait_storecnt 0
  s_wait_loadcnt 0
#if CONSAN_CASE == 2 || CONSAN_CASE == 5 || CONSAN_CASE == 9
  s_nop 0
#else
  s_wait_dscnt 0
#endif
  s_wait_xcnt 0
#endif
  global_atomic_add_u32 v5, v[2:3], PUBLICATION_ADDEND, off th:TH_ATOMIC_RETURN scope:SCOPE_DEV
  s_wait_loadcnt 0
  global_inv scope:SCOPE_DEV
#if !defined(__gfx1201__)
  s_wait_loadcnt 0
  s_wait_dscnt 0
#endif
#if CONSAN_CASE == 10
  MASK_MOVE MASK_EXEC, 1
  v_lshrrev_b32 v7, WAVE_SHIFT-2, v0
#endif
#endif
  s_cselect_b32 s8, vcc_lo, 0
  v_mov_b32 v13, s8
  GLOBAL_STORE v7, v13, s[6:7] offset:12
  v_mov_b32 v13, exec_lo
  GLOBAL_STORE v7, v13, s[6:7] offset:20
  GLOBAL_STORE v7, v5, s[6:7]
  v_cmp_eq_u32 MASK_VCC, 1, v5
  s_cbranch_vccz .Ldone
  v_mov_b32 v9, 0
  DS_LOAD_B32 v10, v9
  DS_LOAD_B32 v11, v9 offset:4
#if CONSAN_LEGACY || defined(__gfx1100__)
  s_waitcnt lgkmcnt(0)
#else
  s_wait_dscnt 0
#endif
  VECTOR_ADD v12, v10, v11
  GLOBAL_STORE v9, v12, s[6:7] offset:8
.Ldone:
  consan_wait_stores
  s_endpgm
.Lkernel_end:
.size CONSAN_KERNEL, .Lkernel_end-CONSAN_KERNEL
consan_kernel_descriptor
