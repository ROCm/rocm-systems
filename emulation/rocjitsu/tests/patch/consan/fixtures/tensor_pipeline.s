// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "lds_fixture_macros.s"

// Each selected wave increments only its original EXEC lanes. Accumulate the
// scalar condition and VCC after each probe as a separate all-lane sentinel.
.macro checkpoint
  s_cselect_b32 s7, vcc_lo, 0
  VECTOR_ADD v7, 1, v7
  s_mov_b32 exec_lo, -1
  VECTOR_ADD v7, s7, v7
.endm

.macro guest_state
  s_mov_b32 vcc_lo, 0x81000009
  s_cmp_eq_u32 s0, s0
  s_mov_b32 exec_lo, CONSAN_TENSOR_EXEC
.endm

.macro barrier
  guest_state
  s_wait_dscnt 0
  s_barrier_signal -1
  s_barrier_wait -1
  checkpoint
.endm

.macro peer_store
  v_mov_b32 v2, 64
  DS_STORE_B32 v2, v4
  // The ordinary pipeline drains this store at the start of barrier B.
#if defined(CONSAN_PIPELINE_LOOP) || defined(CONSAN_PIPELINE_NO_B)
  s_wait_dscnt 0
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
  VECTOR_ADD v7, 0x1250c000, v0
  s_mov_b32 s0, 1
  s_mov_b32 s1, 32
  s_mov_b32 s2, s4
  s_and_b32 s3, s5, 0x01ffffff
  s_or_b32 s3, s3, 0x80000000
  s_mov_b32 s9, 0x10000
  s_mov_b32 s10, 0
  s_mov_b32 s11, 0x10000
  s_mov_b64 s[12:13], 0
  s_mov_b64 s[14:15], 0
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_cmp_eq_u32 vcc_lo, 1
  s_cbranch_scc0 .Lafter_load
  guest_state
  s_mov_b32 s8, 0x20000
  tensor_load_to_lds s[0:3], s[8:15]
  s_wait_tensorcnt 0
  checkpoint
.Lafter_load:
#ifdef CONSAN_PIPELINE_LOOP
  // Place both producers before the loop and both consumers after it.
  v_cmp_eq_u32 vcc_lo, 32, v0
  s_mov_b32 exec_lo, vcc_lo
  v_mov_b32 v4, 0x1250cafe
  peer_store
  s_mov_b32 exec_lo, -1
  s_mov_b32 s10, 2
.Lepoch:
  barrier
  s_sub_u32 s10, s10, 1
  s_cmp_eq_u32 s10, 0
  s_cbranch_scc0 .Lepoch
#elif !defined(CONSAN_PIPELINE_NO_A)
  barrier
#endif
  v_cmp_eq_u32 vcc_lo, 32, v0
  s_mov_b32 exec_lo, vcc_lo
  v_mov_b32 v2, 32
  DS_LOAD_B32 v4, v2
  s_wait_dscnt 0
  VECTOR_ADD v4, 7, v4
  v_mov_b32 v2, 0
  GLOBAL_STORE v2, v4, s[4:5] offset:8
#ifndef CONSAN_PIPELINE_LOOP
  peer_store
#endif
  s_mov_b32 exec_lo, -1
#if !defined(CONSAN_PIPELINE_NO_B) && !defined(CONSAN_PIPELINE_LOOP)
  barrier
#endif
  v_cmp_eq_u32 vcc_lo, 64, v0
  s_cmp_eq_u32 vcc_lo, 1
  s_cbranch_scc0 .Lafter_store
  s_mov_b32 s1, 64
  s_add_u32 s2, s4, 4
  s_cselect_b32 s3, 1, 0
  s_add_u32 s3, s5, s3
  s_and_b32 s3, s3, 0x01ffffff
  s_or_b32 s3, s3, 0x80000000
  guest_state
  s_mov_b32 s8, 0x20000
  tensor_store_from_lds s[0:3], s[8:15]
  s_wait_tensorcnt 0
  checkpoint
.Lafter_store:
  v_lshlrev_b32 v2, 2, v0
  GLOBAL_STORE v2, v7, s[4:5] offset:32
  s_wait_storecnt 0
  s_endpgm
.Lkernel_end:
.size CONSAN_KERNEL, .Lkernel_end-CONSAN_KERNEL
consan_kernel_descriptor
