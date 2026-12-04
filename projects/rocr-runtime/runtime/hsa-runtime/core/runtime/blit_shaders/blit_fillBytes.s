////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
////////////////////////////////////////////////////////////////////////////////////


// Byte granularity linear fill.  A single dispatch covers an arbitrarily
// aligned, arbitrarily sized range by splitting it into four phases:
//
//   phase 1 : [phase1_dst_start, phase2_dst_start)  head bytes, fewer than 4
//   phase 2 : [phase2_dst_start, phase3_dst_start)  unrolled dwordx4 stores
//   phase 3 : [phase3_dst_start, phase4_dst_start)  dword stores
//   phase 4 : [phase4_dst_start, phase4_dst_end)    tail bytes, fewer than 4
//
// Phase 2 covers only whole blocks of num_workitems * 16 bytes so every lane
// is always in range and no exec narrowing is needed.  Phases 1, 3 and 4 mask
// exec against the range.  Phases 1 and 4 are at most 3 bytes wide, which is
// always less than num_workitems, so a single masked pass is sufficient.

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

.macro S_WAITCNT_KMCNT
  .if (.amdgcn.gfx_generation_number == 12 && .amdgcn.gfx_generation_minor >= 5) || (.amdgcn.gfx_generation_number > 12)
    s_wait_kmcnt             0
  .else
    s_waitcnt                lgkmcnt(0)
  .endif
.endm

.set kFillBytesVecWidth, 4
.set kFillBytesUnroll, 1

.set kFillBytesNumSGPRs, 17
.set kFillBytesNumVGPRs, 4 + kFillBytesVecWidth

.set FillBytesRsrc1SGPRs , (kFillBytesNumSGPRs - 1) / 8
  .if FillBytesRsrc1SGPRs  < 0
    .set FillBytesRsrc1SGPRs , 0
  .endif

.set FillBytesRsrc1VGPRs , (kFillBytesNumVGPRs - 1) / 4
  .if FillBytesRsrc1VGPRs  < 0
    .set FillBytesRsrc1VGPRs , 0
  .endif

.p2align 8

FillBytes:

    compute_pgm_rsrc1_sgprs = FillBytesRsrc1SGPRs
    compute_pgm_rsrc1_vgprs = FillBytesRsrc1VGPRs
    compute_pgm_rsrc2_user_sgpr = 2
    compute_pgm_rsrc2_tgid_x_en = 1
    enable_sgpr_kernarg_segment_ptr = 1

    .if (.amdgcn.gfx_generation_number == 12 && .amdgcn.gfx_generation_minor == 5)
      v_nop
    .endif

    // The four phases are contiguous, so five boundaries describe them all.
    // s[4:5]   phase1_dst_start    s[6:7]   phase2_dst_start
    // s[8:9]   phase3_dst_start    s[10:11] phase4_dst_start
    // s[12:13] phase4_dst_end      s14      fill_value
    // s15      num_workitems       s16      scratch
    s_load_dwordx4  s[4:7], s[0:1], 0x0
    s_load_dwordx4  s[8:11], s[0:1], 0x10
    s_load_dwordx4  s[12:15], s[0:1], 0x20
    S_WAITCNT_KMCNT

   .if (.amdgcn.gfx_generation_number == 12)
     s_lshl_b32      s2, ttmp9, 0x6
   .else
     s_lshl_b32      s2, s2, 0x6
   .endif

    V_ADD_CO_U32     v0, s2, v0

.macro mFillBytesPattern iter iter_end
    v_mov_b32              v[4 + \iter], s14

    .if (\iter_end - \iter)
      mFillBytesPattern (\iter + 1), \iter_end
    .endif
  .endm

  mFillBytesPattern 0, (kFillBytesVecWidth - 1)

  // Phase 1: unaligned head bytes, single masked pass.

   v_mov_b32               v3, s5
   V_ADD_CO_U32            v2, v0, s4
   V_ADD_CO_CI_U32         v3, v3, 0x0

   V_CMP_LT_U64            v[2:3], s[6:7]
   s_cbranch_vccz          L_FILL_BYTES_PHASE_1_DONE

   s_and_b64               exec, exec, vcc
   flat_store_byte         v[2:3], v4

  L_FILL_BYTES_PHASE_1_DONE:

   s_mov_b64               exec, 0xFFFFFFFFFFFFFFFF

  // Phase 2: unrolled dwordx4 fill over whole blocks only.

  .if kFillBytesVecWidth == 4
      s_lshl_b32            s16, s15, 0x4
  .else
      s_lshl_b32            s16, s15, 0x2
  .endif

  .if kFillBytesVecWidth == 4
    v_lshlrev_b32          v1, 0x4, v0
  .else
    v_lshlrev_b32          v1, 0x2, v0
  .endif

   v_mov_b32               v3, s7
   V_ADD_CO_U32            v2, v1, s6
   V_ADD_CO_CI_U32         v3, v3, 0x0

  L_FILL_BYTES_PHASE_2_LOOP:

    V_CMP_LT_U64            v[2:3], s[8:9]
    s_cbranch_vccz          L_FILL_BYTES_PHASE_2_DONE

.macro mFillBytesPhase2 iter iter_end
    .if kFillBytesVecWidth == 4
      flat_store_dwordx4   v[2:3], v[4:7]
    .else
      flat_store_dword     v[2:3], v4
    .endif

     V_ADD_CO_U32          v2, v2, s16
     V_ADD_CO_CI_U32       v3, v3, 0x0

    .if \iter < \iter_end
      mFillBytesPhase2 (\iter + 1), \iter_end
    .endif
.endm

mFillBytesPhase2 0, kFillBytesUnroll - 1

  s_branch                L_FILL_BYTES_PHASE_2_LOOP

  L_FILL_BYTES_PHASE_2_DONE:

  // Phase 3: dword fill up to the last whole dword.

    s_lshl_b32              s16, s15, 0x2

    v_lshlrev_b32           v1, 0x2, v0
    v_mov_b32               v3, s9
    V_ADD_CO_U32            v2, v1, s8
    V_ADD_CO_CI_U32         v3, v3, 0x0

  L_FILL_BYTES_PHASE_3_LOOP:

    V_CMP_LT_U64            v[2:3], s[10:11]
    s_cbranch_vccz          L_FILL_BYTES_PHASE_3_DONE
    s_and_b64               exec, exec, vcc

    flat_store_dword        v[2:3], v4
    V_ADD_CO_U32            v2, v2, s16
    V_ADD_CO_CI_U32         v3, v3, 0x0

    s_branch                L_FILL_BYTES_PHASE_3_LOOP

  L_FILL_BYTES_PHASE_3_DONE:

   s_mov_b64               exec, 0xFFFFFFFFFFFFFFFF

  // Phase 4: unaligned tail bytes, single masked pass.

   v_mov_b32               v3, s11
   V_ADD_CO_U32            v2, v0, s10
   V_ADD_CO_CI_U32         v3, v3, 0x0

   V_CMP_LT_U64            v[2:3], s[12:13]
   s_cbranch_vccz          L_FILL_BYTES_PHASE_4_DONE

   s_and_b64               exec, exec, vcc
   flat_store_byte         v[2:3], v4

  L_FILL_BYTES_PHASE_4_DONE:

    s_endpgm
