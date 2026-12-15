////////////////////////////////////////////////////////////////////////////////
//
// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT
//
////////////////////////////////////////////////////////////////////////////////

// SwapCopy shader: exchanges contents of buffer A and buffer B, a vectorized
// 16-byte phase followed by a byte-granular tail phase for the remainder.
// Kernel args (20 bytes): addr_a (64-bit), addr_b (64-bit), swap_size (32-bit).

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

.macro V_CMP_LT_U32 src0, vsrc1
  .if (.amdgcn.gfx_generation_number >= 10)
    v_cmp_lt_u32        vcc_lo, \src0, \vsrc1
  .else
    v_cmp_lt_u32        vcc, \src0, \vsrc1
  .endif
.endm

.macro S_AND_B64 sdst, src0, ssrc1
  .if (.amdgcn.gfx_generation_number >= 10)
    s_and_b32           \sdst, \src0, \ssrc1
  .else
    s_and_b64           \sdst, \src0, \ssrc1
  .endif
.endm

// Non-carry add - used when we don't need carry propagation
.macro V_ADD_NC_U32 vdst, src0, vsrc1
  .if (.amdgcn.gfx_generation_number >= 10)
    v_add_nc_u32        \vdst, \src0, \vsrc1
  .else
    v_add_u32           \vdst, \src0, \vsrc1
  .endif
.endm

// Non-carry subtract (reverse): vdst = vsrc1 - src0
.macro V_SUBREV_NC_U32 vdst, src0, vsrc1
  .if (.amdgcn.gfx_generation_number >= 10)
    v_sub_nc_u32        \vdst, \vsrc1, \src0
  .else
    v_subrev_u32        \vdst, \src0, \vsrc1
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

// No store-completion wait follows a store here: neither phase reads back
// what it wrote, and GFX12.5's S_WAIT_XCNT above already releases the
// source registers a store needs for reuse.

// 19 SGPRs (13 used, s9-s10 unused, +6 for GFX9's aliased FLAT_SCRATCH/
// XNACK_MASK/VCC) and 16 VGPRs. The runtime builds its own kernel descriptor
// from these counts; keep them in sync with usage above.
.set kSwapCopyNumSGPRs, 19
.set kSwapCopyNumVGPRs, 16

.set SwapCopyRsrc1SGPRs, (kSwapCopyNumSGPRs - 1) / 8
  .if SwapCopyRsrc1SGPRs < 0
    .set SwapCopyRsrc1SGPRs, 0
  .endif

.set SwapCopyRsrc1VGPRs, (kSwapCopyNumVGPRs - 1) / 4
  .if SwapCopyRsrc1VGPRs < 0
    .set SwapCopyRsrc1VGPRs, 0
  .endif

.p2align 8

SwapCopy:

    compute_pgm_rsrc1_sgprs = SwapCopyRsrc1SGPRs
    compute_pgm_rsrc1_vgprs = SwapCopyRsrc1VGPRs
    compute_pgm_rsrc2_user_sgpr = 2
    compute_pgm_rsrc2_tgid_x_en = 1
    enable_sgpr_kernarg_segment_ptr = 1

    // GFX12.5 wants the first VMEM at a kernel entry unclaused. The sibling
    // blit shaders carry the same entry nop for this target.
    .if (.amdgcn.gfx_generation_number == 12 && .amdgcn.gfx_generation_minor == 5)
      v_nop
    .endif

    // Load kernel arguments
    // s[4:5] = addr_a, s[6:7] = addr_b, s8 = swap_size
    s_load_dwordx4      s[4:7], s[0:1], 0x0
    s_load_dword        s8, s[0:1], 0x10
    S_WAITCNT_KMCNT

    // Compute global thread ID = workgroup_id * 64 + local_id.
    // GFX12+ sources workgroup_id from ttmp9; others from s2 (tgid_x).
    .if (.amdgcn.gfx_generation_number >= 12)
      s_lshl_b32        s2, ttmp9, 0x6      // s2 = workgroup_id * 64
    .else
      s_lshl_b32        s2, s2, 0x6         // s2 = workgroup_id * 64
    .endif
    V_ADD_CO_U32        v0, s2, v0          // v0 = global_id

    // Save global_id for later use
    v_mov_b32           v1, v0

    // v[2:3] = addr_a + global_id*16
    v_lshlrev_b32       v2, 4, v0
    v_mov_b32           v3, s5
    V_ADD_CO_U32        v2, v2, s4
    V_ADD_CO_CI_U32     v3, v3, 0x0

    // v[4:5] = addr_b + global_id*16
    v_lshlrev_b32       v4, 4, v0
    v_mov_b32           v5, s7
    V_ADD_CO_U32        v4, v4, s6
    V_ADD_CO_CI_U32     v5, v5, 0x0

    // Compute end address for bounds checking: v[6:7] = addr_a + (swap_size & ~0xF)
    // Align swap_size down to 16 bytes since we operate on 16-byte chunks
    v_and_b32           v6, 0xFFFFFFF0, s8
    v_mov_b32           v7, s5
    V_ADD_CO_U32        v6, v6, s4
    V_ADD_CO_CI_U32     v7, v7, 0x0

    // Bounds check: skip vectorized swap if v[2:3] >= v[6:7]
    // This handles dispatch grid rounding (grid rounded up to multiple of 64)
    V_CMP_LT_U64        v[2:3], v[6:7]
    s_cbranch_vccz      L_SWAP_VEC_DONE

    // Mask off threads that are out of bounds for vectorized phase
    .if (.amdgcn.gfx_generation_number >= 10)
      s_and_saveexec_b32 s3, vcc_lo
    .else
      s_and_saveexec_b64 s[2:3], vcc
    .endif

    // Each thread swaps its 16-byte chunk
    flat_load_dwordx4   v[8:11], v[2:3]
    flat_load_dwordx4   v[12:15], v[4:5]
    S_WAITCNT_LOADCNT
    flat_store_dwordx4  v[2:3], v[12:15]
    flat_store_dwordx4  v[4:5], v[8:11]

    // Release the source registers these stores claim before they, and EXEC,
    // are rewritten below.
    S_WAIT_XCNT

    // GFX10.1 VMEM-to-scalar-write hazard: an EXEC write after VMEM can land
    // before the VMEM reads its EXEC-gated operands; the compiler inserts this
    // wait automatically only for compiled code, so it is explicit here.
    .if (.amdgcn.gfx_generation_number == 10 && .amdgcn.gfx_generation_minor == 1)
      s_waitcnt_depctr  depctr_vm_vsrc(0)
    .endif

    // Restore EXEC for tail phase
    .if (.amdgcn.gfx_generation_number >= 10)
      s_mov_b32         exec_lo, s3
    .else
      s_mov_b64         exec, s[2:3]
    .endif

L_SWAP_VEC_DONE:
    // Tail loop: byte-by-byte swap for bytes [aligned_size, swap_size),
    // disjoint from the vectorized phase's thread range.

    // v1 = saved global_id from earlier
    // s11 = aligned_size / 16 (number of full 16-byte chunks)
    s_lshr_b32          s11, s8, 4               // s11 = swap_size / 16
    s_and_b32           s12, s8, 0xF             // s12 = remainder = swap_size & 0xF

    // Skip tail if no remainder
    s_cmp_eq_u32        s12, 0
    s_cbranch_scc1      L_SWAP_DONE

    // v4 = tail_thread_index = global_id - (aligned_size / 16)
    //    = global_id - s11
    V_SUBREV_NC_U32     v4, s11, v1

    // Only threads with 0 <= tail_thread_index < remainder participate; the
    // unsigned subtract above wraps a negative index to a large value, so the
    // < remainder check below rejects it too.

    // v2 = remainder (broadcast to VGPR for comparison)
    v_mov_b32           v2, s12

    // Compare: tail_thread_index < remainder
    V_CMP_LT_U32        v4, v2
    s_cbranch_vccz      L_SWAP_DONE

    // Mask off threads that don't participate in tail
    .if (.amdgcn.gfx_generation_number >= 10)
      s_and_b32         exec_lo, exec_lo, vcc_lo
    .else
      s_and_b64         exec, exec, vcc
    .endif

    // byte_offset = aligned_size + tail_thread_index; cannot overflow since
    // EXEC was narrowed above to lanes under the remainder.

    // v[6:7] = addr_a + aligned_size + tail_thread_index
    v_and_b32           v6, 0xFFFFFFF0, s8       // aligned_size = swap_size & ~0xF
    V_ADD_NC_U32        v6, v6, v4               // + tail_thread_index
    v_mov_b32           v7, s5
    V_ADD_CO_U32        v6, v6, s4               // + addr_a base
    V_ADD_CO_CI_U32     v7, v7, 0x0

    // v[8:9] = addr_b + aligned_size + tail_thread_index
    v_and_b32           v8, 0xFFFFFFF0, s8       // aligned_size
    V_ADD_NC_U32        v8, v8, v4               // + tail_thread_index
    v_mov_b32           v9, s7
    V_ADD_CO_U32        v8, v8, s6               // + addr_b base
    V_ADD_CO_CI_U32     v9, v9, 0x0

    // Byte swap: load from both, store swapped
    // v2 = byte from A, v3 = byte from B (reusing registers)
    flat_load_ubyte     v2, v[6:7]
    flat_load_ubyte     v3, v[8:9]
    S_WAITCNT_LOADCNT
    flat_store_byte     v[6:7], v3
    flat_store_byte     v[8:9], v2

L_SWAP_DONE:
    s_endpgm
