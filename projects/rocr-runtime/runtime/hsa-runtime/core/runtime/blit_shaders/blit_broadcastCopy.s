////////////////////////////////////////////////////////////////////////////////
//
// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT
//
////////////////////////////////////////////////////////////////////////////////

// BroadcastCopy shader: copies one source buffer to N destinations, one
// workgroup per destination.
// Kernel args (24 bytes): src_addr (64-bit), dst_list_addr (64-bit),
// num_destinations (32-bit), copy_size (32-bit).

.text

.macro V_ADD_CO_U32 vdst, src0, vsrc1
  .if (.amdgcn.gfx_generation_number >= 10)
     v_add_co_u32        \vdst, vcc_lo, \src0, \vsrc1
  .elseif (.amdgcn.gfx_generation_number >= 9)
    v_add_co_u32        \vdst, vcc, \src0, \vsrc1
  .else
    v_add_u32           \vdst, vcc, \src0, \vsrc1
  .endif
.endm

.macro V_ADD_CO_CI_U32 vdst, src0, vsrc1
  .if (.amdgcn.gfx_generation_number >= 10)
    v_add_co_ci_u32     \vdst, vcc_lo, \src0, \vsrc1, vcc_lo
  .elseif (.amdgcn.gfx_generation_number >= 9)
    v_addc_co_u32       \vdst, vcc, \src0, \vsrc1, vcc
  .else
    v_addc_u32          \vdst, vcc, \src0, \vsrc1, vcc
  .endif
.endm

.macro V_CMP_LT_U64 src0, vsrc1
  .if (.amdgcn.gfx_generation_number >= 10)
    v_cmp_lt_u64        vcc_lo, \src0, \vsrc1
  .else
    v_cmp_lt_u64        vcc, \src0, \vsrc1
  .endif
.endm

.macro S_AND_B64 sdst, src0, ssrc1
  .if (.amdgcn.gfx_generation_number >= 10)
    s_and_b32           \sdst, \src0, \ssrc1
  .else
    s_and_b64           \sdst, \src0, \ssrc1
  .endif
.endm

// GFX12+ replaces the packed s_waitcnt encoding with one instruction per counter.
.macro S_WAITCNT_KMCNT
  .if (.amdgcn.gfx_generation_number >= 12)
    s_wait_kmcnt        0
  .else
    s_waitcnt           lgkmcnt(0)
  .endif
.endm

.macro S_WAITCNT_LOADCNT
  .if (.amdgcn.gfx_generation_number >= 12)
    s_wait_loadcnt      0
  .else
    s_waitcnt           vmcnt(0)
  .endif
.endm

// GFX12.5 adds a counter tracking in-flight memory operand claims; software
// must wait on it before redefining a source register of an issued memory op.
// GFX13 inherits the GFX12.5 ISA but not this counter.
.macro S_WAIT_XCNT
  .if (.amdgcn.gfx_generation_number == 12 && .amdgcn.gfx_generation_minor >= 5)
    s_wait_xcnt         0x0
  .endif
.endm

// GFX10.1 VMEM-to-scalar-write hazard: an EXEC write after VMEM can land
// before the VMEM reads its EXEC-gated operands; the compiler inserts this
// wait automatically only for compiled code, so it is explicit here.
.macro S_WAIT_VM_VSRC
  .if (.amdgcn.gfx_generation_number == 10 && .amdgcn.gfx_generation_minor == 1)
    s_waitcnt_depctr    depctr_vm_vsrc(0)
  .endif
.endm

// No store-completion wait follows a store here: this shader never reads back
// what it wrote, and GFX12.5's S_WAIT_XCNT above already releases the source
// registers a store needs for reuse.

.set kBroadcastCopyVecWidth, 4
.set kBroadcastCopyUnroll, 4

// 20 SGPRs (14 used, +6 for GFX9's aliased FLAT_SCRATCH/XNACK_MASK/VCC) and 17
// VGPRs. The runtime builds its own kernel descriptor from these counts; keep
// them in sync with usage above.
.set kBroadcastCopyNumSGPRs, 20

// local_id (v16) sits above the v[12:15] range the copy loop reloads every
// iteration, so it survives the loop for the byte-tail address.
.set kBroadcastCopyNumVGPRs, 17
.set LOCAL_ID_VREG, 16

.set BroadcastCopyRsrc1SGPRs, (kBroadcastCopyNumSGPRs - 1) / 8
  .if BroadcastCopyRsrc1SGPRs < 0
    .set BroadcastCopyRsrc1SGPRs, 0
  .endif

.set BroadcastCopyRsrc1VGPRs, (kBroadcastCopyNumVGPRs - 1) / 4
  .if BroadcastCopyRsrc1VGPRs < 0
    .set BroadcastCopyRsrc1VGPRs, 0
  .endif

.p2align 8

BroadcastCopy:

    compute_pgm_rsrc1_sgprs = BroadcastCopyRsrc1SGPRs
    compute_pgm_rsrc1_vgprs = BroadcastCopyRsrc1VGPRs
    compute_pgm_rsrc2_user_sgpr = 2
    compute_pgm_rsrc2_tgid_x_en = 1
    enable_sgpr_kernarg_segment_ptr = 1

    // GFX12.5 wants the first VMEM at a kernel entry unclaused. The sibling
    // blit shaders carry the same entry nop for this target.
    .if (.amdgcn.gfx_generation_number == 12 && .amdgcn.gfx_generation_minor == 5)
      v_nop
    .endif

    // Load kernel arguments
    // s[4:5] = src_addr, s[6:7] = dst_list_addr, s[8:9] = {num_destinations, copy_size}
    s_load_dwordx4      s[4:7], s[0:1], 0x0
    s_load_dwordx2      s[8:9], s[0:1], 0x10
    S_WAITCNT_KMCNT

    // Save local work-item ID (v0 at kernel entry contains local_id).
    v_mov_b32           v16, v0

    // Get workgroup ID (destination index).
    // GFX12+ sources workgroup_id from ttmp9; others from s2 (tgid_x).
    .if (.amdgcn.gfx_generation_number >= 12)
      v_mov_b32         v0, ttmp9
    .else
      v_mov_b32         v0, s2
    .endif

    // Load destination address from dst_list[workgroup_id]
    // v1 = workgroup_id * 8 (each address is 8 bytes)
    v_lshlrev_b32       v1, 3, v0
    v_mov_b32           v3, s7
    V_ADD_CO_U32        v2, v1, s6
    V_ADD_CO_CI_U32     v3, v3, 0x0

    flat_load_dwordx2   v[4:5], v[2:3]
    S_WAITCNT_LOADCNT

    // For broadcast: each workgroup copies FULL data to its destination
    // Use local_id (v16 on all archs) for src/dst addressing
    // This ensures all workgroups read the same source data

    // Main Loop: 16-byte vectorized copy
    // s12 = 64 * 16 = 1024 (stride for workgroup, not total workitems)
    // s13 = 3 * s12 = 3072 (for unroll bounds adjustment)
    s_mov_b32           s12, 64 * 16
    s_mov_b32           s13, 64 * 16 * 3

    // v[6:7] = src_addr + local_id * 16
    v_lshlrev_b32       v1, 4, v16
    v_mov_b32           v7, s5
    V_ADD_CO_U32        v6, v1, s4
    V_ADD_CO_CI_U32     v7, v7, 0x0

    // v[8:9] = dst_addr + local_id * 16
    V_ADD_CO_U32        v8, v1, v4
    V_ADD_CO_CI_U32     v9, v5, 0x0

    // v[10:11] = src_addr + (copy_size & ~0xF) (end of vectorized region)
    v_and_b32           v10, 0xFFFFFFF0, s9
    v_mov_b32           v11, s5
    V_ADD_CO_U32        v10, v10, s4
    V_ADD_CO_CI_U32     v11, v11, 0x0

    // Phase 1: unrolled loop (4 iterations per check). Compare against
    // end - 3*stride so a pass admits all 4 iterations' addresses as in bounds.

    // Compute adjusted_end = end - 3*stride in v[0:1].
    v_mov_b32           v0, s13             // v0 = 3*stride
    v_mov_b32           v1, 0
    // v[0:1] = v[10:11] - v[0:1] (end - 3*stride)
    .if (.amdgcn.gfx_generation_number >= 10)
      v_sub_co_u32      v0, vcc_lo, v10, v0
      v_sub_co_ci_u32   v1, vcc_lo, v11, v1, vcc_lo
    .elseif (.amdgcn.gfx_generation_number >= 9)
      v_sub_co_u32      v0, vcc, v10, v0
      v_subb_co_u32     v1, vcc, v11, v1, vcc
    .else
      v_sub_u32         v0, vcc, v10, v0
      v_subb_u32        v1, vcc, v11, v1, vcc
    .endif

    // Save EXEC before the vectorized phase; the single-step cleanup loop
    // narrows it per iteration and restores it once at L_BROADCAST_VEC_DONE.
    .if (.amdgcn.gfx_generation_number >= 10)
      s_mov_b32         s3, exec_lo
    .else
      s_mov_b64         s[2:3], exec
    .endif

L_BROADCAST_VEC_UNROLL:
    // Enter the unrolled body only when every active lane can complete all
    // four iterations in bounds; otherwise fall through to single-step cleanup.
    V_CMP_LT_U64        v[6:7], v[0:1]
    .if (.amdgcn.gfx_generation_number >= 10)
      s_and_b32         s11, vcc_lo, exec_lo
      s_cmp_lg_u32      s11, exec_lo
    .else
      s_and_b64         s[10:11], vcc, exec
      s_cmp_lg_u64      s[10:11], exec
    .endif
    s_cbranch_scc1      L_BROADCAST_VEC_SINGLE

    // Unrolled vectorized copy (4 iterations, bounds guaranteed safe)
    flat_load_dwordx4   v[12:15], v[6:7]
    S_WAITCNT_LOADCNT
    flat_store_dwordx4  v[8:9], v[12:15]
    S_WAIT_XCNT

    V_ADD_CO_U32        v6, v6, s12
    V_ADD_CO_CI_U32     v7, v7, 0x0
    V_ADD_CO_U32        v8, v8, s12
    V_ADD_CO_CI_U32     v9, v9, 0x0

    flat_load_dwordx4   v[12:15], v[6:7]
    S_WAITCNT_LOADCNT
    flat_store_dwordx4  v[8:9], v[12:15]
    S_WAIT_XCNT

    V_ADD_CO_U32        v6, v6, s12
    V_ADD_CO_CI_U32     v7, v7, 0x0
    V_ADD_CO_U32        v8, v8, s12
    V_ADD_CO_CI_U32     v9, v9, 0x0

    flat_load_dwordx4   v[12:15], v[6:7]
    S_WAITCNT_LOADCNT
    flat_store_dwordx4  v[8:9], v[12:15]
    S_WAIT_XCNT

    V_ADD_CO_U32        v6, v6, s12
    V_ADD_CO_CI_U32     v7, v7, 0x0
    V_ADD_CO_U32        v8, v8, s12
    V_ADD_CO_CI_U32     v9, v9, 0x0

    flat_load_dwordx4   v[12:15], v[6:7]
    S_WAITCNT_LOADCNT
    flat_store_dwordx4  v[8:9], v[12:15]
    S_WAIT_XCNT

    V_ADD_CO_U32        v6, v6, s12
    V_ADD_CO_CI_U32     v7, v7, 0x0
    V_ADD_CO_U32        v8, v8, s12
    V_ADD_CO_CI_U32     v9, v9, 0x0

    s_branch            L_BROADCAST_VEC_UNROLL

    // Phase 2: single-iteration cleanup for the remaining 0-3 iterations, EXEC
    // narrowed to lanes still in bounds and restored at L_BROADCAST_VEC_DONE.
L_BROADCAST_VEC_SINGLE:
    V_CMP_LT_U64        v[6:7], v[10:11]
    s_cbranch_vccz      L_BROADCAST_VEC_DONE
    S_WAIT_VM_VSRC
    .if (.amdgcn.gfx_generation_number >= 10)
      s_and_b32         exec_lo, exec_lo, vcc_lo
    .else
      s_and_b64         exec, exec, vcc
    .endif

    flat_load_dwordx4   v[12:15], v[6:7]
    S_WAITCNT_LOADCNT
    flat_store_dwordx4  v[8:9], v[12:15]
    S_WAIT_XCNT

    V_ADD_CO_U32        v6, v6, s12
    V_ADD_CO_CI_U32     v7, v7, 0x0
    V_ADD_CO_U32        v8, v8, s12
    V_ADD_CO_CI_U32     v9, v9, 0x0

    s_branch            L_BROADCAST_VEC_SINGLE

L_BROADCAST_VEC_DONE:
    // Restore the full EXEC mask saved before the vectorized phase; the byte
    // tail re-derives its own participation from all workitems.
    S_WAIT_VM_VSRC
    .if (.amdgcn.gfx_generation_number >= 10)
      s_mov_b32         exec_lo, s3
    .else
      s_mov_b64         exec, s[2:3]
    .endif

    // Tail loop: byte-by-byte copy starting at (copy_size & ~0xF) + local_id,
    // as a 64-bit value since a 32-bit sum can overflow near copy_size's max.
    // v[2:3] = (copy_size & ~0xF) + local_id, zero-extended to 64 bits
    v_and_b32           v2, 0xFFFFFFF0, s9
    v_mov_b32           v3, 0
    V_ADD_CO_U32        v2, v2, v16
    V_ADD_CO_CI_U32     v3, v3, 0x0

    // v[6:7] = src_addr + v[2:3]
    v_mov_b32           v7, s5
    V_ADD_CO_U32        v6, v2, s4
    V_ADD_CO_CI_U32     v7, v7, v3

    // v[8:9] = dst_addr + v[2:3]
    V_ADD_CO_U32        v8, v2, v4
    V_ADD_CO_CI_U32     v9, v5, v3

    // v[10:11] = src_addr + copy_size (end address)
    v_mov_b32           v10, s9
    v_mov_b32           v11, s5
    V_ADD_CO_U32        v10, v10, s4
    V_ADD_CO_CI_U32     v11, v11, 0x0

L_BROADCAST_BYTE_LOOP:
    V_CMP_LT_U64        v[6:7], v[10:11]
    s_cbranch_vccz      L_BROADCAST_BYTE_DONE
    // EXEC mask progressively narrowed - not restored since s_endpgm follows
    S_WAIT_VM_VSRC
    .if (.amdgcn.gfx_generation_number >= 10)
      s_and_b32         exec_lo, exec_lo, vcc_lo
    .else
      s_and_b64         exec, exec, vcc
    .endif

    flat_load_ubyte     v1, v[6:7]
    S_WAITCNT_LOADCNT
    flat_store_byte     v[8:9], v1
    S_WAIT_XCNT

    // Stride by 64 (workgroup size), not total workitems
    V_ADD_CO_U32        v6, v6, 64
    V_ADD_CO_CI_U32     v7, v7, 0x0
    V_ADD_CO_U32        v8, v8, 64
    V_ADD_CO_CI_U32     v9, v9, 0x0

    s_branch            L_BROADCAST_BYTE_LOOP

L_BROADCAST_BYTE_DONE:
    s_endpgm
