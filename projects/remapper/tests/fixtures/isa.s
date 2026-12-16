// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Independent encoding samples for the LLVM vs. ISA table test. This stream
// exercises instruction lengths and operands, and is never dispatched.
.text

// Scalar ALU, literals, special registers and control flow.
s_add_co_ci_u32 s4, s5, 0
s_add_nc_u64 s[4:5], s[6:7], s[8:9]
s_addk_co_i32 s4, 0x840
s_and_saveexec_b32 s4, s5
s_bfe_i32 s4, s5, 0x10017
s_bitcmp1_b32 s4, 0
s_bitset1_b32 s4, 31
s_brev_b32 s4, s5
s_cbranch_execz .Lskip
s_cbranch_scc0 .Lskip
s_cmov_b32 s4, 0
s_cmp_ge_i32 s4, s5
s_cmp_ge_u32 s4, s5
s_cmp_gt_i32 s4, -1
s_cmp_gt_u32 s4, 1
s_cmp_lg_u32 s4, 0
s_cmp_lt_i32 s4, 0
s_branch .Lskip
.Lskip:
s_cselect_b32 s4, s5, s6
s_ctz_i32_b32 s4, s5
s_cvt_f32_u32 s4, s5
s_cvt_u32_f32 s4, s5
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_lshl3_add_u32 s4, s5, s6
s_lshl4_add_u32 s4, s5, s6
s_lshl_b64 s[4:5], s[6:7], 16
s_lshr_b64 s[4:5], s[6:7], 16
s_max_i32 s4, s5, 0
s_min_i32 s4, s5, 0
s_min_u32 s4, s5, 0x7f0
s_movk_i32 s4, 0x80
s_mul_f32 s4, s5, 0x4f7ffffe
s_mul_hi_u32 s4, s5, s6
s_mul_u64 s[4:5], s[6:7], s[8:9]
s_mulk_i32 s4, 0x2200
s_not_b32 s4, s5
s_or_b32 s4, s5, s6
s_or_b64 s[4:5], s[6:7], 0xfc00000000000000
s_prefetch_inst_pc_rel 0x400, null, 31
s_sendmsg_rtn_b32 s4, sendmsg(MSG_RTN_GET_SE_AID_ID)
s_set_vgpr_msb 64
s_setprio 0
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
s_sub_co_u32 s4, s5, 1

// Scalar, buffer, LDS and tensor memory operations.
s_clause 0x1
s_load_b32 s4, s[0:1], 0x10
s_load_b256 s[8:15], s[0:1], 0x20 nv
buffer_load_b128 v[4:7], v0, s[4:7], null offen
buffer_load_b32 v8, v0, s[4:7], null offen
buffer_store_b128 v[4:7], v0, s[4:7], null offen
ds_load_2addr_b64 v[4:7], v0 offset1:132
ds_load_b128 v[4:7], v0
ds_load_b64 v[4:5], v0
ds_load_tr8_b64 v[4:5], v0 offset:4096
ds_store_b128 v0, v[4:7]
tensor_load_to_lds s[0:3], s[4:11]
tensor_store_from_lds s[0:3], s[4:11], s[12:15], s[16:19]
s_wait_alu depctr_va_vdst(0)
s_wait_dscnt 0
s_wait_loadcnt 1
s_wait_tensorcnt 0
s_wait_xcnt 0

// Vector operations, including 32- and 64-bit encodings of the same opcode.
v_add_lshl_u32 v0, v1, v2, 2
v_and_b32_e32 v0, 40, v1
v_and_or_b32 v0, s1, 8, v1
v_bitop3_b32 v0, s1, s2, v3 bitop3:0x36
v_cmp_ge_u16_e32 vcc_lo, s2, v0.l
v_cmp_gt_i32_e32 vcc_lo, s2, v0
v_cmp_gt_i32_e64 s4, s2, v0
v_cmp_gt_u32_e32 vcc_lo, 0x80, v0
v_cmp_gt_u32_e64 s4, 0x80, v0
v_cmp_lt_i32_e64 s4, v0, s2
v_cmp_lt_u32_e64 s4, 0x7f, v0
v_cndmask_b32_e64 v0, 0x80000000, v1, s3
v_cvt_pk_bf16_f32 v0, v1, v2
v_cvt_pk_fp8_f32 v0.l, v1, v2
v_cvt_scalef32_pk8_fp8_f32 v[0:1], v[8:15], 1.0
v_div_fixup_f32 v0, v1, v2, 1.0
v_div_fmas_f32 v0, v1, v2, v3
v_div_scale_f32 v0, null, v1, v1, 1.0
v_exp_f32_e32 v0, v1
v_fma_f32 v0, -v1, v2, 1.0
v_fmac_f32_e32 v0, v1, v2
v_lshl_add_u32 v0, v1, 1, 0
v_lshl_or_b32 v0, s1, 8, v2
v_lshlrev_b32_e32 v0, 8, v1
v_lshrrev_b32_e32 v0, 4, v1
v_maximum3_f32 v0, v1, v2, v3
v_maximum_f32 v0, v1, v2
v_mbcnt_lo_u32_b32 v0, -1, 0
v_med3_i32 v0, s1, 0, 0x100
v_min_u32_e32 v0, v1, v2
v_mov_b32_e32 v0, 0
v_mov_b64_e32 v[0:1], 0
v_mul_f32_e32 v0, v1, v2
v_mul_lo_u32 v0, 0x110, v1
v_or3_b32 v0, v1, v2, v3
v_or_b32_e32 v0, s1, v2
v_permlane16_swap_b32_e32 v0, v2
v_permlanex16_b32 v0, v2, s4, 0xfedcba98 op_sel:[1,0]
v_pk_add_f32 v[0:1], v[2:3], v[4:5]
v_pk_fma_f32 v[0:1], s[2:3], v[4:5], v[6:7] op_sel_hi:[0,1,0] neg_lo:[0,0,1]
v_pk_mul_f32 v[0:1], s[2:3], v[4:5] op_sel_hi:[0,1]
v_rcp_f32_e32 v0, v1
v_readfirstlane_b32 s4, v0
v_readlane_b32 s4, v0, 17
v_s_rcp_f32 s4, s5
v_subrev_nc_u32_e32 v0, s1, v2
v_writelane_b32 v0, s4, 0

// Dual issue and matrix operations.
v_dual_add_nc_u32 v0, v0, v1 :: v_dual_bitop2_b32 v3, v2, v6 bitop3:0x54
v_dual_cndmask_b32 v1, 0x80000000, v1 :: v_dual_cndmask_b32 v2, 0x80000000, v2
v_dual_fma_f32 v10, -v16, v6, v17 :: v_dual_fmac_f32 v8, v7, v8
v_dual_fmac_f32 v4, v6, v4 :: v_dual_mul_f32 v6, v17, v18
v_dual_lshlrev_b32 v0, 4, v2 :: v_dual_bitop2_b32 v2, 8, v1 bitop3:0x40
v_dual_lshrrev_b32 v1, 1, v0 :: v_dual_bitop2_b32 v2, 31, v0 bitop3:0x40
v_dual_mov_b32 v3, 0 :: v_dual_bitop2_b32 v6, 16, v0 bitop3:0x40
v_dual_mul_f32 v9, v20, v0 :: v_dual_fmac_f32 v6, v10, v18
v_wmma_f32_16x16x128_f8f6f4 v[0:7], v[8:23], v[8:23], 0
v_wmma_f32_16x16x128_fp8_fp8 v[0:7], v[8:23], v[24:39], v[0:7] matrix_a_reuse
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[16:23], v[0:7]
v_wmma_f32_16x16x32_f16 v[0:7], v[8:15], v[16:23], v[0:7]
v_wmma_f32_32x16x128_f4 v[24:39], v[8:23], v[8:15], v[8:23]
v_wmma_scale_f32_16x16x128_f8f6f4 v[0:7], v[8:23], v[24:39], v[0:7], v40, v44
s_endpgm
s_code_end
