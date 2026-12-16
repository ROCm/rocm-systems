// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef CONSAN_TARGET
#define CONSAN_TARGET "amdgcn-amd-amdhsa--gfx1250"
#endif
#define CONSAN_METADATA_TARGET CONSAN_TARGET
#define CONSAN_KERNEL lds_producer_consumer
#ifndef CONSAN_WAVE_SIZE
#define CONSAN_WAVE_SIZE 32
#endif
#ifndef CONSAN_LEGACY
#define CONSAN_LEGACY 0
#endif
#ifndef CONSAN_GFX12
#define CONSAN_GFX12 1
#endif
#if CONSAN_LEGACY
#define LOAD32 s_load_dword
#define LOAD64 s_load_dwordx2
#define DS_STORE ds_write_b32
#define DS_LOAD ds_read_b32
#define GLOBAL_STORE global_store_dword
#define VECTOR_ADD v_add_u32
#else
#define LOAD32 s_load_b32
#define LOAD64 s_load_b64
#define DS_STORE ds_store_b32
#define DS_LOAD ds_load_b32
#define GLOBAL_STORE global_store_b32
#define VECTOR_ADD v_add_nc_u32
#endif
#if CONSAN_WAVE_SIZE == 64
#define MASK_EXEC exec
#define MASK_VCC vcc
#define MASK_SAVE s[8:9]
#define MASK_MOVE s_mov_b64
#define MASK_AND_SAVE s_and_saveexec_b64
#define WAVE_SHIFT 6
#else
#define MASK_EXEC exec_lo
#define MASK_VCC vcc_lo
#define MASK_SAVE s8
#define MASK_MOVE s_mov_b32
#define MASK_AND_SAVE s_and_saveexec_b32
#define WAVE_SHIFT 5
#endif
#ifndef CONSAN_USER_SGPRS
#if defined(CONSAN_XYZ_WORKITEM_MODE) && CONSAN_GFX12
#define CONSAN_USER_SGPRS 2
#else
#define CONSAN_USER_SGPRS 15
#endif
#endif
#if defined(CONSAN_XYZ_WORKITEM_MODE) && !CONSAN_GFX12 && CONSAN_USER_SGPRS == 15
// Workgroup XYZ follow the 15 user SGPRs in s15:s17.
#define CONSAN_SGPRS 18
#else
#define CONSAN_SGPRS 16
#endif
#define GROUP_BYTES 128
#define CONSAN_MAX_WORKGROUP 1024

.amdgcn_target CONSAN_TARGET
.macro consan_wait_all
#if CONSAN_GFX12
  s_wait_kmcnt 0
  s_wait_dscnt 0
  s_wait_loadcnt 0
#else
  s_waitcnt lgkmcnt(0)
#endif
.endm
.macro consan_wait_stores
#if CONSAN_GFX12
  s_wait_storecnt 0
#elif CONSAN_LEGACY
  s_waitcnt vmcnt(0)
#else
  s_waitcnt_vscnt null, 0
#endif
.endm
.text
.globl CONSAN_KERNEL
.type CONSAN_KERNEL,@function
.p2align 8
CONSAN_KERNEL:
  // Keep an independent guest identity oracle. Earlier targets receive X
  // in the first system SGPR. Overwrite that input so callbacks must use
  // their entry snapshot.
#if CONSAN_GFX12
  s_mov_b32 s14, ttmp9
  s_mov_b32 s15, 99
#else
#if CONSAN_USER_SGPRS == 13
  // Save workgroup Y before reusing s14 for the workgroup X oracle.
  s_mov_b32 s11, s14
#endif
  s_mov_b32 s14, s[CONSAN_USER_SGPRS]
  s_mov_b32 s[CONSAN_USER_SGPRS], 99
#endif
  LOAD32 s4, s[0:1], 0
  LOAD32 s5, s[0:1], 4
  LOAD64 s[6:7], s[0:1], 8
  consan_wait_all
  s_mul_i32 s10, s14, s5
  v_lshrrev_b32 v4, WAVE_SHIFT, v0
  VECTOR_ADD v5, s10, v4
  v_lshlrev_b32 v5, 2, v5
  v_mov_b32 v6, s14
  v_lshlrev_b32 v6, 4, v6
  VECTOR_ADD v2, s4, v4
  VECTOR_ADD v2, v6, v2
  v_mov_b32 v1, 0
  v_and_b32 v7, (CONSAN_WAVE_SIZE-1), v0
#if CONSAN_GROUP_CASE == 1 || CONSAN_GROUP_CASE == 2 || CONSAN_GROUP_CASE == 5
  v_lshlrev_b32 v1, 2, v4
  v_cmp_eq_u32 MASK_VCC, 0, v7
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_STORE v1, v2
#if CONSAN_GROUP_CASE == 2 || CONSAN_GROUP_CASE == 5
  MASK_MOVE MASK_EXEC, MASK_SAVE
#if CONSAN_GROUP_CASE == 5
  MASK_MOVE MASK_EXEC, 0
#endif
#if CONSAN_GFX12
  s_wait_dscnt 0
  s_barrier_signal -1
  s_barrier_wait -1
#else
  s_waitcnt lgkmcnt(0)
  s_barrier
#endif
  MASK_MOVE MASK_EXEC, MASK_SAVE
  v_cmp_eq_u32 MASK_VCC, 0, v7
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  v_mov_b32 v1, 0
#else
  consan_wait_all
#endif
  DS_LOAD v3, v1
#elif CONSAN_GROUP_CASE == 6
  // Different waves in different workgroups share numeric offsets, not LDS.
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .Lreader
  v_cmp_eq_u32 MASK_VCC, 0, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_STORE v1, v2
  MASK_MOVE MASK_EXEC, MASK_SAVE
  s_branch .Ldone
.Lreader:
  v_cmp_eq_u32 MASK_VCC, CONSAN_WAVE_SIZE, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_LOAD v3, v1
#else
  v_cmp_eq_u32 MASK_VCC, 0, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
#if CONSAN_GROUP_CASE == 4
  DS_LOAD v2, v1
#else
  DS_STORE v1, v2
#endif
  MASK_MOVE MASK_EXEC, MASK_SAVE
  v_cmp_eq_u32 MASK_VCC, CONSAN_WAVE_SIZE, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_LOAD v3, v1
#endif
  consan_wait_all
#ifdef CONSAN_XYZ_WORKITEM_MODE
  // Consume the original workgroup Y/Z inputs after both LDS probes.
#if CONSAN_GFX12
  s_mov_b32 s11, ttmp7
#elif CONSAN_USER_SGPRS == 13
  s_or_b32 s11, s11, s15
#else
  s_or_b32 s11, s16, s17
#endif
  VECTOR_ADD v3, s11, v3
#if CONSAN_XYZ_WORKITEM_MODE == 2
  v_lshrrev_b32 v6, 10, v0
  VECTOR_ADD v3, v6, v3
#endif
#endif
  GLOBAL_STORE v5, v3, s[6:7]
  MASK_MOVE MASK_EXEC, MASK_SAVE
.Ldone:
  consan_wait_all
  consan_wait_stores
  s_endpgm
.Lkernel_end:
.size CONSAN_KERNEL, .Lkernel_end-CONSAN_KERNEL

.rodata
.p2align 6
.amdhsa_kernel CONSAN_KERNEL
  .amdhsa_group_segment_fixed_size GROUP_BYTES
  .amdhsa_private_segment_fixed_size 0
  .amdhsa_kernarg_size 16
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  // The kernarg pointer stays at s[0:1] with either entry layout.
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_user_sgpr_count CONSAN_USER_SGPRS
#ifdef CONSAN_XYZ_WORKITEM_MODE
  .amdhsa_system_sgpr_workgroup_id_y 1
  .amdhsa_system_sgpr_workgroup_id_z 1
  .amdhsa_system_vgpr_workitem_id CONSAN_XYZ_WORKITEM_MODE
#else
  .amdhsa_system_vgpr_workitem_id 0
#endif
  .amdhsa_next_free_vgpr 8
  .amdhsa_next_free_sgpr CONSAN_SGPRS
#if CONSAN_LEGACY
  .amdhsa_accum_offset 8
#endif
#if !CONSAN_LEGACY
#if CONSAN_WAVE_SIZE == 32
  .amdhsa_wavefront_size32 1
#else
  .amdhsa_wavefront_size32 0
#endif
#endif
  .amdhsa_reserve_vcc 1
.end_amdhsa_kernel

.amdgpu_metadata
---
#if CONSAN_CODE_OBJECT_VERSION == 3
amdhsa.version: [1, 0]
#elif CONSAN_CODE_OBJECT_VERSION == 4
amdhsa.version: [1, 1]
#else
amdhsa.version: [1, 2]
#endif
#if CONSAN_CODE_OBJECT_VERSION != 3
amdhsa.target: CONSAN_METADATA_TARGET
#endif
amdhsa.kernels:
  - .name: CONSAN_KERNEL
    .symbol: CONSAN_KERNEL.kd
    .kernarg_segment_size: 16
    .kernarg_segment_align: 8
    .group_segment_fixed_size: GROUP_BYTES
    .private_segment_fixed_size: 0
    .sgpr_count: CONSAN_SGPRS
    .vgpr_count: 8
    .wavefront_size: CONSAN_WAVE_SIZE
    .max_flat_workgroup_size: CONSAN_MAX_WORKGROUP
    .args:
      - .name: input
        .size: 4
        .offset: 0
        .value_kind: by_value
      - .name: waves_per_workgroup
        .size: 4
        .offset: 4
        .value_kind: by_value
      - .name: output
        .size: 8
        .offset: 8
        .value_kind: global_buffer
        .address_space: global
...
.end_amdgpu_metadata
