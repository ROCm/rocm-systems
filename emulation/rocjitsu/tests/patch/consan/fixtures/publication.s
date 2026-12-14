// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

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
  s_load_b64 s[4:5], s[0:1], 0
  s_load_b64 s[6:7], s[0:1], 8
#if CONSAN_CASE == 4
  s_load_b64 vcc, s[0:1], 8
#endif
  s_wait_kmcnt 0
  s_mov_b32 vcc_lo, 0x12500001
  MASK_MOVE MASK_EXEC, 1
  s_cmp_eq_u32 s0, s0
  v_mov_b32 v2, s4
  v_mov_b32 v3, s5
  v_lshrrev_b32 PUBLICATION_LDS_OFFSET, WAVE_SHIFT-2, v0
#if CONSAN_CASE == 3
  // Lane zero in waves 0 and 1 selects the first and second aligned U32.
  VECTOR_ADD v2, v7, v2
#endif
  VECTOR_ADD v8, 10, v0
  ds_store_b32 PUBLICATION_LDS_OFFSET, v8
#if CONSAN_CASE == 5 || CONSAN_CASE == 9
  s_wait_dscnt 0
#endif
#if CONSAN_CASE == 4
  // The previous kernarg load into VCC does not describe this token store.
  s_mov_b64 vcc, s[4:5]
  v_mov_b32 v14, 0
  global_store_b32 v14, v14, vcc
#endif
#if CONSAN_CASE == 6
  ds_load_b32 v4, v7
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
  s_cselect_b32 s8, vcc_lo, 0
  v_mov_b32 v13, s8
  global_store_b32 v7, v13, s[6:7] offset:12
  v_mov_b32 v13, exec_lo
  global_store_b32 v7, v13, s[6:7] offset:20
  global_store_b32 v7, v5, s[6:7]
  v_cmp_eq_u32 MASK_VCC, 1, v5
  s_cbranch_vccz .Ldone
  v_mov_b32 v9, 0
  ds_load_b32 v10, v9
  ds_load_b32 v11, v9 offset:4
  s_wait_dscnt 0
  VECTOR_ADD v12, v10, v11
  global_store_b32 v9, v12, s[6:7] offset:8
.Ldone:
  s_wait_storecnt 0
  s_endpgm
.Lkernel_end:
.size CONSAN_KERNEL, .Lkernel_end-CONSAN_KERNEL
consan_kernel_descriptor
