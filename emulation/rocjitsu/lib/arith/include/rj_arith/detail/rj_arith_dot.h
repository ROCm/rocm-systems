// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// IWYU pragma: private, include "rj_arith/rj_arith.h"

#ifndef RJ_ARITH_DOT_H_
#define RJ_ARITH_DOT_H_

#include "rj_arith_common.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// On the observed gfx1201, FP8/BF8 DOT4 and FP32-output DOT2 leave EXCP_FLAG_USER
// unchanged, including invalid and inexact cases. The RDNA3/RDNA4 FP32- and true16-output DOT2,
// RDNA3 DOT2ACC and gfx1030 DOT2 entries below accept bit_exact_strict_with_fp_status and leave
// the status register unchanged; this is an instruction policy, not missing reporting.

// DPP8/DPP16 permute the complete A word before modifiers; B/C stay in their original lanes. True16
// DOT2: A/B each hold two packed factors; C supplies one selected half. D replaces only its
// selected half, preserving the other half. Supports all six RJ_INTERNAL_ARITH_ALU ABS/NEG flags
// and HIGH_C/HIGH_D, without OMOD or CLAMP. Loose semantics use FP32 products and sums followed by
// nearest-even narrowing. In loose mode both architectures share the same implementation. F16
// preserves denormals and honors RJ_INTERNAL_ARITH_FP16_OVFL; BF16 flushes input/output denormals
// and ignores that flag. Guest input/output-denormal and IEEE flags are accepted without changing
// this fixed policy. BF16 requires host nearest-even with denormals preserved. Host controls are
// never changed, but ordinary arithmetic may raise sticky flags. NaN payloads are unspecified.
// RDNA3 APIs take trapsts; _gfx12 APIs take excp_flag_user. Loose calls leave FP status unchanged.
// Exact semantics follow the architecture-specific DOT2 model, including its fixed denormal policy
// and packed result narrowing.
int rj_internal_arith_v_dot2_f16_f16_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2_f16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_dot2_bf16_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2_bf16_bf16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user);

// Wave64 retains the same packed inputs, modifiers and numerical contract.
int rj_internal_arith_v_dot2_f16_f16_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2_f16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_dot2_bf16_bf16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2_bf16_bf16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user);

// Floating DOT2 sign modifiers act after selecting each packed half.
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_NEG_LO_A = 1U << 0;
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_NEG_LO_B = 1U << 1;
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_NEG_C = 1U << 2;
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_NEG_HI_A = 1U << 3;
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_NEG_HI_B = 1U << 4;
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_ABS_C = 1U << 5;

// DOT2/DOT4/DOT8 source-half selection: defaults are low for term 0 and high for term 1.
// These flags override those defaults; unlike raw op_sel_hi, zero means default.
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_LO_A_HIGH = 1U << 7;
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_LO_B_HIGH = 1U << 8;
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_HI_A_LOW = 1U << 9;
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_HI_B_LOW = 1U << 10;

// DPP8/DPP16 permute the complete A word before sign and half selection;
// B/C remain in their original lanes. Supported in loose and exact semantics.
// RDNA4 DOT2: A/B each hold two packed 16-bit factors in one VGPR;
// C/D each hold one FP32 value per lane. Loose and exact modes are supported.
// Supports all floating DOT2 sign/half-selection flags. RJ_INTERNAL_ARITH_DOT_CLAMP is
// accepted but has no effect: review probes on gfx1100/gfx1201 returned +5.0
// (0x40a00000) and -5.0 (0xc0a00000) with CLAMP for both FP16 and BF16 inputs.
int rj_internal_arith_v_dot2_f32_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_dot2_f32_bf16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);

// RDNA2 (gfx1030) FP16 DOT2 / DOT2C: A/B hold two packed FP16 factors and C/D hold one FP32
// value per lane. Exact modes 1-3 use the RX 6800 XT empirical model:
// infinite-precision single-rounded IEEE-754 RNE (with full sticky bit), FP16 subnormals
// preserved, subnormal FP32 C flushed to signed zero, IEEE zero-sum sign, NaN priority
// a0 > b0 > a1 > b1 > c (widening/quieting payloads) ahead of 0*Inf and Inf-Inf (0xffc00000),
// independent of guest MODE and CLAMP. Mode 3 leaves trapsts unchanged. Loose retains
// the pair-sum-then-C host model. Supports DPP8/DPP16 on A and all DOT2 sign/half modifiers.
// The decoded gfx1030 DOT2C caller narrows an inline FP32 SRC0 into the low FP16 half
// (high half zero); integer constants, literals and SGPR values reach this API as packed bits.
int rj_internal_arith_v_dot2_f32_f16_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2_f32_f16_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

// RDNA3 DOT2 has the same register layout, sign/half selection and ignored
// CLAMP as qualified above, with gfx11-specific accumulation. Exact reporting preserves TRAPSTS.
// Loose semantics share the RDNA4 SIMD path and leave optional state unchanged.
int rj_internal_arith_v_dot2_f32_f16_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2_f32_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

// RDNA3 DOT2ACC adds the packed FP16 dot product to old D (one FP32 VGPR).
// DPP8/DPP16 route A. DPP16 additionally supports NEG_LO_A/B and NEG_HI_A/B.
// Exact arithmetic and reporting restrictions match RDNA3 DOT2 above. Whole
// VGPR aliasing is allowed; all results use the original accumulator/source bits.
int rj_internal_arith_v_dot2acc_f32_f16_w32(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);

// Wave64 DOT2/DOT2ACC: same layouts, modifiers and architectural semantics
// as above, with 64 lanes and four independent DPP16 row enables.
int rj_internal_arith_v_dot2_f32_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_dot2_f32_bf16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_dot2_f32_f16_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2_f32_bf16_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2acc_f32_f16_w64(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);

// FP8/BF8 DOT4 accepts NEG_C and ABS_C; ABS precedes NEG. A/B modifiers,
// output scaling and CLAMP are not supported. Source-half selection is supported.

// Wave32 DOT4: one VGPR each for A/B/C/D, four packed bytes per A/B lane;
// C/D are FP32. FP8 is OCP E4M3FN, BF8 is OCP E5M2. Exact semantics use the gfx1201 four-product
// model. Both wave widths support DPP8/DPP16 on A; B and C remain in their own lanes.
int rj_internal_arith_v_dot4_f32_fp8_fp8_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c);

int rj_internal_arith_v_dot4_f32_fp8_bf8_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c);

int rj_internal_arith_v_dot4_f32_bf8_fp8_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c);

int rj_internal_arith_v_dot4_f32_bf8_bf8_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c);

// Wave64 retains the same packed inputs, modifiers and numerical contract.
int rj_internal_arith_v_dot4_f32_fp8_fp8_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c);
int rj_internal_arith_v_dot4_f32_fp8_bf8_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c);
int rj_internal_arith_v_dot4_f32_bf8_fp8_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c);
int rj_internal_arith_v_dot4_f32_bf8_bf8_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c);

// Integer DOT modifiers: SIGNED selects signed factors for I32_IU forms.
// Ordinary integer DOT entry points accept CLAMP and source-half selection. CLAMP
// saturates the final accumulator to its signed/unsigned 32-bit range; otherwise
// arithmetic wraps modulo 2^32. The gfx1250 U32_U8 DOT4 variant below treats CLAMP differently.
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_SIGNED_A = 1U << 0;
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_SIGNED_B = 1U << 1;
constexpr uint32_t RJ_INTERNAL_ARITH_DOT_CLAMP = 1U << 6;

// Integer DOT wave32: one VGPR each for A/B/C/D. A/B contain four packed
// bytes or eight packed nibbles. C/D are signed for I32_IU, unsigned for U32_U.
// Loose and exact semantics return the same integer result.
int rj_internal_arith_v_dot4_i32_iu8_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c);

int rj_internal_arith_v_dot4_u32_u8_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c);

int rj_internal_arith_v_dot8_i32_iu4_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c);

int rj_internal_arith_v_dot8_u32_u4_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c);

// Wave64 integer DOT uses the same packed operands, modifiers and exact
// arithmetic, with 64 lanes per VGPR. DPP is unsupported at both widths.
int rj_internal_arith_v_dot4_i32_iu8_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c);

int rj_internal_arith_v_dot4_u32_u8_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c);

int rj_internal_arith_v_dot8_i32_iu4_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c);

int rj_internal_arith_v_dot8_u32_u4_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c);

// CDNA fixed-signed DOT2/4/8 and unsigned DOT2: one VGPR per A/B/C/D, with
// packed 16/8/4-bit factors. Source-half selectors and CLAMP are accepted;
// SIGNED_A/B are rejected. Saturation occurs only after all products and C.
// DOT*C reads D as the accumulator, wraps, and requires instruction_flags == 0.
// gfx1250 DOT4 keeps IU signedness and half selection. I32_IU8 saturates with CLAMP like
// the unsuffixed entry. No MI455X capture overflows U32_U8, so with CLAMP both strict modes
// return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS without writing D; the others ignore CLAMP
// and wrap. Wave32/64 use 32/64 lanes per VGPR. Accepted calls return the same integer result in
// every semantics mode.

int rj_internal_arith_v_dot2_i32_i16_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c);

int rj_internal_arith_v_dot2_i32_i16_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c);

int rj_internal_arith_v_dot2_u32_u16_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c);

int rj_internal_arith_v_dot2_u32_u16_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c);

int rj_internal_arith_v_dot4_i32_i8_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c);

int rj_internal_arith_v_dot4_i32_i8_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c);

int rj_internal_arith_v_dot8_i32_i4_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c);

int rj_internal_arith_v_dot8_i32_i4_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c);

int rj_internal_arith_v_dot2c_i32_i16_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b);

int rj_internal_arith_v_dot2c_i32_i16_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b);

int rj_internal_arith_v_dot4c_i32_i8_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b);

int rj_internal_arith_v_dot4c_i32_i8_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b);

int rj_internal_arith_v_dot8c_i32_i4_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b);

int rj_internal_arith_v_dot8c_i32_i4_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b);

int rj_internal_arith_v_dot4_i32_iu8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c);

int rj_internal_arith_v_dot4_i32_iu8_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c);

int rj_internal_arith_v_dot4_u32_u8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c);

int rj_internal_arith_v_dot4_u32_u8_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c);
// CDNA FP16/BF16 DOT2 uses one packed A/B VGPR and one FP32 C/D VGPR. Loose may differ from GPU
// rounding. Strict exact modes are unsupported. Guest FP modes and CLAMP are ignored. DOT2C
// accumulates into old D and requires instruction_flags == 0. FP status is unchanged. Wave32/64
// preserve inactive lanes and allow D/input aliasing.
int rj_internal_arith_v_dot2_f32_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2_f32_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2c_f32_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *trapsts);

int rj_internal_arith_v_dot2c_f32_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *trapsts);

// MI350X (gfx950) FP16 DOT2 retains fast pair-sum SIMD arithmetic in Loose, and uses the 2-product
// 24-bit aligned fixed-point dot with nearest-even normalization and canonical -qNaN (0xffc00000)
// in bit_exact_best_effort, bit_exact_strict, and bit_exact_strict_with_fp_status; FP status
// (trapsts) is unchanged (measured on MI350X across 20 MODE presets for VOP3P v_dot2_f32_f16 and
// plain VOP2 v_dot2c_f32_f16, separately in the 6-preset W3B probe for v_dot2c_f32_f16_dpp, and
// across all 20 MODE presets for VOP3P, VOP2, VOP3, and DPP in W4B dot_enc).
int rj_internal_arith_v_dot2_f32_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2_f32_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2c_f32_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *trapsts);

int rj_internal_arith_v_dot2c_f32_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *trapsts);

int rj_internal_arith_v_dot2_f32_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2_f32_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_dot2c_f32_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_dot2c_f32_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b, uint32_t *trapsts);

#ifdef __cplusplus
} // extern "C"
#endif

#endif
