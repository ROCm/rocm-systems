////////////////////////////////////////////////////////////////////////////////
//
// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT
//
////////////////////////////////////////////////////////////////////////////////

// SwapCopy Shader
// Exchanges contents of two buffers A and B using compute shader.
// After execution: A contains original B, B contains original A.
// All threads in workgroup participate in parallel swap.
//
// Algorithm:
//   1. Vectorized phase: Each thread swaps 16 bytes at global_id*16
//      - Bounds checked against swap_size & ~0xF
//   2. Tail phase: threads [swap_size/16, swap_size/16 + swap_size%16) each
//      swap one trailing byte. Disjoint from the vectorized thread range.
//      - Handles non-16-byte-aligned sizes
//
// Kernel Arguments (20 bytes):
//   [DW 0-1]  Address A (64-bit)
//   [DW 2-3]  Address B (64-bit)
//   [DW 4  ]  Swap size in bytes (32-bit)
//
// Register allocation:
//   s[0:1]  = kernarg_segment_ptr
//   s2      = workgroup_id in (tgid_x SGPR; GFX12+ sources it from ttmp9),
//             then workgroup_id * 64
//   s3      = saved EXEC (GFX10+) / s[2:3] saved EXEC (GFX9)
//   s[4:5]  = addr_a
//   s[6:7]  = addr_b
//   s8      = swap_size
//   s11     = tail: aligned_size / 16 (number of full chunks)
//   s12     = tail: remainder = swap_size & 0xF
//
//   v0      = global thread offset (global_id)
//   v1      = saved global_id
//   v2      = vectorized: addr_a + global_id*16 / tail: byte from A
//   v3      = vectorized: carry / tail: byte from B
//   v4      = vectorized: addr_b + global_id*16 / tail: tail_thread_index
//   v5      = vectorized: carry
//   v[6:7]  = vectorized: end address / tail: addr_a tail pointer
//   v[8:9]  = tail: addr_b tail pointer
//   v[8:11] = vectorized: data from buffer A (16 bytes)
//   v[12:15]= vectorized: data from buffer B (16 bytes)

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

// GFX12 replaces the packed s_waitcnt encoding with one instruction per
// counter. The two S_WAITCNT_ macros below gate on the generation alone: the
// per-counter forms exist from GFX12.0, so there is no reason to keep GFX12.0
// on an encoding that the compiler itself no longer emits for that generation.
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

// GFX12.5 adds a counter that is incremented when a memory instruction issues
// and decremented when the address translation for that instruction completes.
// Until that point the instruction still holds a claim on its own source
// registers - its address, and for a store its data - and nothing interlocks a
// write to them, so the wait belongs to software. The compiler models it the
// same way: it scores every source operand of a memory instruction against this
// counter and makes any later definition of one consult it.
//
// A wait on another memory counter is documented to imply this one, but the
// compiler does not treat the load counter as covering it while a store is
// outstanding, which is the case at the site below. The stricter rule is the
// one followed here.
//
// The predicate names generation 12 rather than accepting later ones. GFX13
// inherits the GFX12.5 instruction set but not this counter, and the wait would
// not assemble there. Earlier generations have no such counter and need none.
// A GFX12 minor above 5 would also match; no such target is built in this tree.
.macro S_WAIT_XCNT
  .if (.amdgcn.gfx_generation_number == 12 && .amdgcn.gfx_generation_minor >= 5)
    s_wait_xcnt         0x0
  .endif
.endm

// No store wait follows a store in this shader, deliberately.
//
// The only thing such a wait could protect here is the reuse of a store's own
// address and data VGPRs, which the next iteration and the tail phase
// overwrite. From GFX7 through GFX12.0 that needs no wait: the store captures
// its operands at issue. The counter that once tracked operand release was
// expcnt, and GCNSubtarget::vmemWriteNeedsExpWaitcnt() returns
// getGeneration() < SEA_ISLANDS, so it has not applied since GFX6.
//
// GFX12.5 is the exception and reintroduces exactly that exposure through a
// separate counter, which is why S_WAIT_XCNT above exists and is placed after
// the stores. That wait is not a store-completion wait and does not order the
// write against memory; it only releases the source registers.
//
// Neither swap phase reads back what it wrote - the tail covers
// [aligned_size, swap_size), disjoint from the vectorized region - and no store
// wait is required before s_endpgm. A store-completion wait would therefore
// order nothing that needs ordering, while serialising every chunk against
// memory.

// The shader reads and writes s0-s8 and s11-s12, so s12 is the highest in use
// and 13 SGPRs are allocated; s9 and s10 fall inside that range and are unused.
// It also occupies v0-v15 (16 VGPRs).
//
// Only the .text section of this file is extracted, so the compute_pgm_rsrc1
// assignments below never reach the GPU: the runtime builds the kernel
// descriptor itself from its own copy of these counts. Keep the two in sync.
//
// The SGPR count must leave room above the highest one used for the registers
// the hardware aliases into the top of the wave's allocation: on GFX9 that is
// FLAT_SCRATCH, XNACK_MASK and VCC, six in total, hence 13 + 6. Declaring only
// the 13 used would alias XNACK_MASK onto s[12:13] and corrupt the tail
// remainder held in s12 - on exactly the XNACK-enabled configuration this
// shader is the fallback for.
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

    // Compute global thread ID = workgroup_id * 64 + local_id
    // Workgroup-ID source per architecture (must match the other blit shaders):
    //   GFX12+: ttmp9 holds workgroup_id_x
    //   others: s2, the architected tgid_x SGPR enabled by
    //           compute_pgm_rsrc2_tgid_x_en above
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

    // Both stores above source registers that are rewritten later: their
    // address pairs and their data registers v8-v9 in the tail phase, and EXEC,
    // which every flat instruction reads implicitly and which the two scalar
    // writes below redefine. One wait here covers all of them, because no
    // further memory traffic is issued before the tail loads.
    S_WAIT_XCNT

    // GFX10.1 carries the VMEM-to-scalar-write hazard: a scalar write to EXEC
    // issued after a VMEM instruction can land before that VMEM has read its
    // address and data operands, which are EXEC-gated. The compiler inserts
    // this wait on its own, but it does so in a MachineFunction pass that never
    // sees hand-written assembly, so the wait is placed explicitly here.
    // The symbolic field name is used rather than a literal so that the
    // assembler supplies the per-target default for every other field. No later
    // generation needs the wait, and the stores above are the only VMEM traffic
    // that precedes an EXEC write in this shader.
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
    // Tail Loop: Byte-by-byte swap for remaining bytes (swap_size % 16)
    // The tail region is bytes [aligned_size, swap_size).
    //
    // The vectorized phase handles threads 0 to (aligned_size/16 - 1).
    // The tail phase needs threads starting at global_id = aligned_size/16.
    //
    // For a tail thread:
    //   tail_thread_index = global_id - (aligned_size / 16)
    //   byte_offset = aligned_size + tail_thread_index
    //
    // Only threads with tail_thread_index < remainder participate.
    // Where remainder = swap_size - aligned_size = swap_size & 0xF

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

    // Only threads with 0 <= tail_thread_index < remainder participate
    // First check tail_thread_index >= 0 (i.e., global_id >= aligned_size/16)
    // Since v_subrev_u32 does unsigned subtraction, if global_id < s11,
    // the result wraps to a large value > remainder, so the comparison handles it.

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

    // Compute byte address:
    //   byte_offset = aligned_size + tail_thread_index
    //               = (s8 & ~0xF) + v4
    //
    // The 32-bit add below cannot overflow: EXEC was narrowed above to lanes
    // whose tail_thread_index is below the remainder, so the sum stays under
    // swap_size.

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
