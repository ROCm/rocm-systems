// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef CONSAN_CASE
#define CONSAN_CASE 1
#endif
#ifndef CONSAN_KERNEL
#define CONSAN_KERNEL lds_producer_consumer
#endif

#ifndef CONSAN_TARGET
#define CONSAN_TARGET "amdgcn-amd-amdhsa--gfx1100"
#endif
#ifndef CONSAN_METADATA_TARGET
#define CONSAN_METADATA_TARGET CONSAN_TARGET
#endif
#ifndef CONSAN_WAVE_SIZE
#define CONSAN_WAVE_SIZE 32
#endif
#ifndef CONSAN_LEGACY
#define CONSAN_LEGACY 0
#endif
#ifndef CONSAN_LDS_ACCESS_PAIRS
#define CONSAN_LDS_ACCESS_PAIRS 1
#endif
#ifndef CONSAN_GFX12
#define CONSAN_GFX12 0
#endif
#ifndef CONSAN_MAX_WORKGROUP
#define CONSAN_MAX_WORKGROUP 1024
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
#ifdef CONSAN_GROUP_BYTES
#define GROUP_BYTES CONSAN_GROUP_BYTES
#elif CONSAN_CASE >= 10
#define GROUP_BYTES 128
#else
#define GROUP_BYTES 8
#endif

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
.macro consan_wait_lds
#if CONSAN_GFX12
  s_wait_dscnt 0
#else
  s_waitcnt lgkmcnt(0)
#endif
.endm
.macro consan_barrier
  consan_wait_lds
#if CONSAN_GFX12
  s_barrier_signal -1
  s_barrier_wait -1
#else
  s_barrier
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
#ifdef CONSAN_PREFIX_NOPS
  .rept CONSAN_PREFIX_NOPS
  s_nop 0
  .endr
#endif
  LOAD32 s4, s[0:1], 0
  LOAD64 s[6:7], s[0:1], 8
  consan_wait_all
  v_mov_b32 v1, 0
  v_mov_b32 v2, s4
  v_mov_b32 v5, 0

#if CONSAN_CASE == 49 || CONSAN_CASE == 50
  .irp reg,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
  v_mov_b32 v\reg, 0
  .endr
#if CONSAN_CASE == 49
  v_wmma_f32_16x16x32_f16 v[8:15], v[16:23], v[24:31], v[8:15]
#else
  v_wmma_f32_16x16x32_bf16 v[8:15], v[16:23], v[24:31], v[8:15]
#endif
  .rept 4
  v_nop
  .endr
#endif

#if CONSAN_CASE == 47 || CONSAN_CASE == 48
  // Both the access path and the zero-work path converge on the same bundle.
  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lterminal_bundle
#endif

#if defined(CONSAN_RECORD_REPEATED) || defined(CONSAN_RECORD_GROUPS)
  // Give each wave a deterministic output independent of the unordered LDS load.
  v_lshrrev_b32 v4, WAVE_SHIFT, v0
  v_lshlrev_b32 v5, 2, v4
  VECTOR_ADD v2, s4, v4
  v_and_b32 v3, (CONSAN_WAVE_SIZE-1), v0
  v_cmp_eq_u32 MASK_VCC, 0, v3
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  GLOBAL_STORE v5, v2, s[6:7]
  MASK_MOVE MASK_EXEC, MASK_SAVE
#ifdef CONSAN_RECORD_REPEATED
  s_mov_b32 s10, 2
  v_mov_b32 v7, 0
  // On the first trip no work-item matches the reader selector.
  v_mov_b32 v6, (2*CONSAN_WAVE_SIZE)
.Lrecord_trip:
  v_cmp_eq_u32 MASK_VCC, v7, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_STORE v1, v2
  MASK_MOVE MASK_EXEC, MASK_SAVE
  v_cmp_eq_u32 MASK_VCC, v6, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
#ifdef CONSAN_RECORD_DISJOINT
  DS_LOAD v3, v1 offset:32
#else
  DS_LOAD v3, v1
#endif
  MASK_MOVE MASK_EXEC, MASK_SAVE
  consan_barrier
#ifndef CONSAN_RECORD_DISJOINT
  VECTOR_ADD v1, 16, v1
#if defined(CONSAN_RECORD_LANE_FOUR)
  // Lanes zero and four share a bank at quota four but not at quota eight.
  VECTOR_ADD v7, 4, v7
#elif !defined(CONSAN_RECORD_SAME_LANE)
  VECTOR_ADD v7, 1, v7
#endif
#endif
  VECTOR_ADD v6, -CONSAN_WAVE_SIZE, v6
  s_sub_u32 s10, s10, 1
  s_cmp_eq_u32 s10, 0
  s_cbranch_scc0 .Lrecord_trip
#else
  v_lshlrev_b32 v1, 2, v0
#ifdef CONSAN_RECORD_FULL_WAVE
  v_cmp_gt_u32 MASK_VCC, CONSAN_WAVE_SIZE, v0
#else
  v_cmp_gt_u32 MASK_VCC, 5, v0
#endif
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_STORE v1, v2
  MASK_MOVE MASK_EXEC, MASK_SAVE
  v_cmp_eq_u32 MASK_VCC, CONSAN_WAVE_SIZE, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
#ifdef CONSAN_RECORD_FULL_WAVE
  v_mov_b32 v1, ((CONSAN_WAVE_SIZE-1)*4)
#elif defined(CONSAN_RECORD_DISJOINT)
  v_mov_b32 v1, 20
#elif defined(CONSAN_RECORD_FIFTH)
  v_mov_b32 v1, 16
#else
  v_mov_b32 v1, 12
#endif
  DS_LOAD v3, v1
#endif
#elif CONSAN_CASE >= 43 && CONSAN_CASE <= 46
  v_cmp_eq_u32 MASK_VCC, 0, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
#if CONSAN_CASE == 45 || CONSAN_CASE == 46
.Lpending_loop:
  // First entry is empty; a backedge can still carry pending LDS here.
#if CONSAN_GFX12
  s_barrier_signal -1
  s_barrier_wait -1
#else
  s_barrier
#endif
  DS_STORE v1, v2
#if CONSAN_CASE == 45
  consan_wait_lds
#endif
  s_sub_u32 s4, s4, 1
  s_cmp_eq_u32 s4, 0
  s_cbranch_scc0 .Lpending_loop
#else
  DS_STORE v1, v2
  s_cmp_eq_u32 s4, 7
  s_cbranch_scc1 .Lright_drain
  consan_wait_lds
  s_branch .Ldrain_join
.Lright_drain:
#if CONSAN_CASE == 43
  consan_wait_lds
#else
  s_nop 0
#endif
.Ldrain_join:
#if CONSAN_GFX12
  s_barrier_signal -1
  s_barrier_wait -1
#else
  s_barrier
#endif
#endif
  DS_LOAD v3, v1
  consan_wait_all
  GLOBAL_STORE v5, v3, s[6:7]
#elif (CONSAN_CASE >= 25 && CONSAN_CASE <= 35) || CONSAN_CASE == 38 || (CONSAN_CASE >= 40 && CONSAN_CASE <= 42)
#if CONSAN_CASE == 25
  s_mov_b32 s10, 0
#elif CONSAN_CASE == 26
  s_mov_b32 s10, 1
#elif CONSAN_CASE == 28
  s_mov_b32 s10, 6
#elif CONSAN_CASE == 29 || CONSAN_CASE == 35
  s_mov_b32 s10, 20
#elif CONSAN_CASE == 34
  s_mov_b32 s10, 16
#elif CONSAN_CASE == 32
  s_mov_b32 s10, 10
#else
  s_mov_b32 s10, 3
#endif
#if CONSAN_CASE == 40 || CONSAN_CASE == 41
  // Whole waves choose different trip counts before entering the same loop.
  v_cmp_eq_u32 MASK_VCC, 0, v0
  s_cbranch_vccz .Lshort_trip
  s_mov_b32 s10, 3
  s_branch .Ltrip_ready
.Lshort_trip:
#if CONSAN_CASE == 40
  s_mov_b32 s10, 2
#else
  s_mov_b32 s10, 0
#endif
.Ltrip_ready:
#endif
#if CONSAN_CASE == 32
  // Delay the only cross-wave pair until cycle 10.
  // Nine decrements select W0 lane 0 / W1 lane 0 only after the sixteen retained
  // barrier completions, isolating missing sync evidence from access-bank loss.
  v_mov_b32 v6, (2*CONSAN_WAVE_SIZE*9)
#elif CONSAN_CASE == 42
  // Rotate through three high lanes while selecting independent banks 0..2.
  v_mov_b32 v6, (CONSAN_WAVE_SIZE-4)
#else
  v_mov_b32 v6, 0
#endif
  // RDNA4 requires a wait when SALU rewrites selectors previously read by VALU.
  // Keep both rotating selectors in VGPRs within the existing allocation.
  v_cmp_eq_u32 MASK_VCC, 0, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  GLOBAL_STORE v5, v2, s[6:7]
  MASK_MOVE MASK_EXEC, MASK_SAVE
  s_cmp_eq_u32 s10, 0
  s_cbranch_scc1 .Lloop_done
#if CONSAN_CASE == 33
  v_and_b32 v4, (CONSAN_WAVE_SIZE-1), v0
  v_lshlrev_b32 v1, 2, v4
#endif
.Lloop:
#if CONSAN_CASE == 33
  v_cmp_gt_u32 MASK_VCC, 5, v0
#else
  v_cmp_eq_u32 MASK_VCC, v6, v0
#endif
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_STORE v1, v2
  MASK_MOVE MASK_EXEC, MASK_SAVE
#if CONSAN_CASE != 30 && CONSAN_CASE != 34 && CONSAN_CASE != 35
  consan_barrier
#endif
  VECTOR_ADD v7, CONSAN_WAVE_SIZE, v6
#if CONSAN_CASE == 33
  // All waves read their own first five lanes after the full-workgroup barrier.
  v_cmp_gt_u32 MASK_VCC, 5, v4
#else
  v_cmp_eq_u32 MASK_VCC, v7, v0
#endif
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_LOAD v3, v1
  consan_wait_all
  GLOBAL_STORE v5, v3, s[6:7]
  MASK_MOVE MASK_EXEC, MASK_SAVE
#if CONSAN_CASE != 31
  consan_barrier
#endif
#if CONSAN_CASE == 38
  // A non-power-of-two group count exercises integer-only occurrence division.
  consan_barrier
#endif
#if CONSAN_CASE == 32
  VECTOR_ADD v6, -(2*CONSAN_WAVE_SIZE), v6
#else
  VECTOR_ADD v6, 1, v6
#endif
  s_sub_u32 s10, s10, 1
  s_cmp_eq_u32 s10, 0
  s_cbranch_scc0 .Lloop
.Lloop_done:
  v_cmp_eq_u32 MASK_VCC, 0, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_STORE v1, v2 offset:4
#else
#if CONSAN_CASE == 10 || CONSAN_CASE == 11 || CONSAN_CASE == 12
  // Distinct addresses exercise grouping, bounded reservation and empty EXEC.
  v_lshlrev_b32 v1, 2, v0
#if CONSAN_CASE == 10
  v_cmp_gt_u32 MASK_VCC, 4, v0
#elif CONSAN_CASE == 11
  v_cmp_gt_u32 MASK_VCC, 5, v0
#else
  v_cmp_eq_u32 MASK_VCC, 1024, v0
#endif
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_STORE v1, v2
#elif CONSAN_CASE == 13
  v_cmp_eq_u32 MASK_VCC, 0, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  s_cmp_eq_u32 s4, 7
  s_cbranch_scc1 .Lskip_store
  DS_STORE v1, v2 offset:4
.Lskip_store:
  DS_STORE v1, v2
#elif CONSAN_CASE == 2 || CONSAN_CASE == 6
  // Each wave writes and reads its own word. The independent numeric oracle
  // is output[0] = input, output[1] = input + 1, with no cross-wave dependency.
  v_lshrrev_b32 v4, WAVE_SHIFT, v0
  v_lshlrev_b32 v1, 2, v4
  v_mov_b32 v5, v1
  VECTOR_ADD v2, s4, v4
  v_and_b32 v4, (CONSAN_WAVE_SIZE-1), v0
  v_cmp_eq_u32 MASK_VCC, 0, v4
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
#ifdef CONSAN_SITE_STORES
  // Each wave reads back the word written by its own distinct original store.
  MASK_MOVE MASK_EXEC, MASK_SAVE
  v_cmp_eq_u32 MASK_VCC, 0, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_STORE v1, v2
  MASK_MOVE MASK_EXEC, MASK_SAVE
  v_cmp_eq_u32 MASK_VCC, CONSAN_WAVE_SIZE, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_STORE v1, v2
  MASK_MOVE MASK_EXEC, MASK_SAVE
  v_cmp_eq_u32 MASK_VCC, 0, v4
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  consan_wait_all
  DS_LOAD v3, v1
  consan_wait_all
  GLOBAL_STORE v5, v3, s[6:7]
#else
  // Unroll accesses to exercise branch reach with dense instrumentation.
  // Each pair contributes two distinct static LDS sites.
  .rept CONSAN_LDS_ACCESS_PAIRS
  DS_STORE v1, v2
  consan_wait_all
#if CONSAN_CASE == 6
  DS_LOAD v1, v1
  consan_wait_all
  GLOBAL_STORE v5, v1, s[6:7]
#else
  DS_LOAD v3, v1
  consan_wait_all
  GLOBAL_STORE v5, v3, s[6:7]
#endif
  .endr
#endif
#elif CONSAN_CASE == 36 || CONSAN_CASE == 37
  // Initialize the shared word before racing a delayed producer against the
  // consumer. The first barrier makes the old value deterministic in both
  // variants; case 37 omits only the publication barrier.
  v_cmp_eq_u32 MASK_VCC, 0, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  v_mov_b32 v2, 0
  DS_STORE v1, v2
  MASK_MOVE MASK_EXEC, MASK_SAVE
  consan_barrier
  v_mov_b32 v2, s4
  v_cmp_eq_u32 MASK_VCC, 0, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  s_cbranch_execz .Lpublication
  // Outlast the completion callback even when the relocated publication wait
  // is removed. Forward-only delay keeps this inside the acyclic T02 profile.
  .rept 512
  s_nop 0
  .endr
  DS_STORE v1, v2
.Lpublication:
  MASK_MOVE MASK_EXEC, MASK_SAVE
#if CONSAN_CASE == 36
  consan_barrier
#endif
  v_cmp_eq_u32 MASK_VCC, CONSAN_WAVE_SIZE, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_LOAD v3, v1
  consan_wait_all
  GLOBAL_STORE v5, v3, s[6:7]
#elif defined(CONSAN_UNIFORM_STORE)
#if CONSAN_WAVE_SIZE == 64
  // Only work-items 62 and 63 map to indices zero and one.
  VECTOR_ADD v4, -62, v0
#define WRITER_INDEX v4
#define PEER_WORKITEM 127
#else
#define WRITER_INDEX v0
#define PEER_WORKITEM CONSAN_WAVE_SIZE
#endif
  v_cmp_gt_u32 MASK_VCC, 2, WRITER_INDEX
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  v_mov_b32 v1, 0
#if defined(CONSAN_VARYING_VALUE)
  VECTOR_ADD v2, 7, WRITER_INDEX
#else
  v_mov_b32 v2, 7
#endif
  DS_STORE v1, v2
  // The two writer lanes publish their own data without reading the racy LDS word.
  v_lshlrev_b32 v5, 2, WRITER_INDEX
#if defined(CONSAN_VARYING_VALUE)
  v_mov_b32 v6, v2
#else
  VECTOR_ADD v6, v2, WRITER_INDEX
#endif
  GLOBAL_STORE v5, v6, s[6:7]
  MASK_MOVE MASK_EXEC, MASK_SAVE
  v_cmp_eq_u32 MASK_VCC, PEER_WORKITEM, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
#if defined(CONSAN_PEER_WRITE)
  DS_STORE v1, v2
#else
  DS_LOAD v3, v1
  consan_wait_lds
  // The peer may read before or after the write. Keep final guest state defined.
  v_mov_b32 v3, 0
#endif
#elif CONSAN_CASE == 4 || CONSAN_CASE == 5
#if CONSAN_CASE == 4
  v_cmp_gt_u32 MASK_VCC, 2, v0
#else
  v_cmp_eq_u32 MASK_VCC, 0, v0
#endif
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_STORE v1, v2
  GLOBAL_STORE v5, v2, s[6:7]
#else
#if CONSAN_CASE == 14 || CONSAN_CASE == 20
  v_cmp_eq_u32 MASK_VCC, (CONSAN_WAVE_SIZE-1), v0
#else
  v_cmp_eq_u32 MASK_VCC, 0, v0
#endif
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
#if CONSAN_CASE == 3
  DS_LOAD v2, v1
#elif CONSAN_CASE == 8
  DS_STORE v1, v2 offset:4
#elif CONSAN_CASE == 9
  ds_store_b64 v1, v[2:3]
#else
  DS_STORE v1, v2
#endif
  MASK_MOVE MASK_EXEC, MASK_SAVE
#if (CONSAN_CASE >= 15 && CONSAN_CASE <= 24) || CONSAN_CASE == 39
#if CONSAN_CASE == 19
  s_cmp_eq_u32 s4, 7
  s_cbranch_scc1 .Lskip_barrier
#endif
#if CONSAN_CASE == 16
  // Scalar barriers still execute when the guest EXEC is empty.
  MASK_MOVE MASK_EXEC, 0
#endif
#if CONSAN_CASE == 21 && !CONSAN_GFX12
  // Legacy barriers combine signal and wait; arithmetic precedes their drain.
  VECTOR_ADD v2, 0, v2
  s_cmp_eq_u32 s4, 7
#endif
#if CONSAN_CASE != 18
  consan_wait_lds
#endif
#if CONSAN_GFX12
#if CONSAN_CASE == 23
  s_barrier_signal m0
#else
  s_barrier_signal -1
#endif
#if CONSAN_CASE == 21
  VECTOR_ADD v2, 0, v2
  s_cmp_eq_u32 s4, 7
#elif CONSAN_CASE == 22
  DS_LOAD v3, v1
#endif
#if CONSAN_CASE == 17
  s_barrier_wait 0
#else
  s_barrier_wait -1
#endif
#else
#if CONSAN_CASE == 22
  DS_LOAD v3, v1
#endif
#if CONSAN_CASE == 17 || CONSAN_CASE == 23
  // The assembler only accepts the operand-free spelling. Preserve a
  // noncanonical immediate in raw code so qualification must reject it.
#if CONSAN_LEGACY
  .long 0xbf8a0001
#else
  .long 0xbfbd0001
#endif
#else
  s_barrier
#endif
#endif
#if CONSAN_CASE == 24 || CONSAN_CASE == 39
  // B0 publishes the first store. B1 protects the consumer's load before
  // wave 0 reuses the word; case 39 omits only that second barrier group.
  v_cmp_eq_u32 MASK_VCC, CONSAN_WAVE_SIZE, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_LOAD v3, v1
  MASK_MOVE MASK_EXEC, MASK_SAVE
#if CONSAN_CASE == 24
  consan_barrier
#endif
#endif
.Lskip_barrier:
  MASK_MOVE MASK_EXEC, MASK_SAVE
#elif CONSAN_CASE == 7
  s_barrier
#endif
#if CONSAN_CASE == 24 || CONSAN_CASE == 39
  v_cmp_eq_u32 MASK_VCC, 0, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_STORE v1, v2
  MASK_MOVE MASK_EXEC, MASK_SAVE
  // Publish the earlier consumer load without adding another LDS access.
  v_cmp_eq_u32 MASK_VCC, CONSAN_WAVE_SIZE, v0
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
#else
#if CONSAN_CASE == 14 || CONSAN_CASE == 20
  v_cmp_eq_u32 MASK_VCC, (2*CONSAN_WAVE_SIZE-1), v0
#else
  v_cmp_eq_u32 MASK_VCC, CONSAN_WAVE_SIZE, v0
#endif
  MASK_AND_SAVE MASK_SAVE, MASK_VCC
  DS_LOAD v3, v1
#endif
  consan_wait_all
  GLOBAL_STORE v5, v3, s[6:7]
#endif
#endif
  MASK_MOVE MASK_EXEC, MASK_SAVE
  consan_wait_all
  consan_wait_stores
#if CONSAN_CASE == 47 || CONSAN_CASE == 48
.Lterminal_bundle:
  s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
#if CONSAN_CASE == 48
  s_nop 0
#endif
#endif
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
  // gfx1100 wave32 requires at least 16 user+system SGPR inputs. Without
  // workgroup X, user padding alone must retain that 16-register input range.
#if defined(CONSAN_NO_WORKGROUP_ID) && CONSAN_NO_WORKGROUP_ID
  .amdhsa_user_sgpr_count 16
  .amdhsa_system_sgpr_workgroup_id_x 0
#else
  // The kernarg pointer stays at s[0:1]; padding moves workgroup X to s15.
  .amdhsa_user_sgpr_count 15
  .amdhsa_system_sgpr_workgroup_id_x 1
#endif
  .amdhsa_system_vgpr_workitem_id 0
#if CONSAN_CASE == 49 || CONSAN_CASE == 50
  .amdhsa_next_free_vgpr 32
#else
  .amdhsa_next_free_vgpr 8
#endif
  .amdhsa_next_free_sgpr 16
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
amdhsa.version: [1, 2]
amdhsa.target: CONSAN_METADATA_TARGET
amdhsa.kernels:
  - .name: CONSAN_KERNEL
    .symbol: CONSAN_KERNEL.kd
    .kernarg_segment_size: 16
    .kernarg_segment_align: 8
    .group_segment_fixed_size: GROUP_BYTES
    .private_segment_fixed_size: 0
    .sgpr_count: 16
#if CONSAN_CASE == 49 || CONSAN_CASE == 50
    .vgpr_count: 32
#else
    .vgpr_count: 8
#endif
    .wavefront_size: CONSAN_WAVE_SIZE
    .max_flat_workgroup_size: CONSAN_MAX_WORKGROUP
    .args:
      - .name: input
        .size: 4
        .offset: 0
        .value_kind: by_value
      - .name: output
        .size: 8
        .offset: 8
        .value_kind: global_buffer
        .address_space: global
...
.end_amdgpu_metadata
