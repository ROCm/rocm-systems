// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// RDNA3.5 LDEXP callers use the unsuffixed RDNA3 API under gfx1100 equivalence.

// IWYU pragma: private, include "rj_arith/rj_arith.h"

#ifndef RJ_ARITH_FP_H_
#define RJ_ARITH_FP_H_

#include "rj_arith_common.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// gfx1251 packed FP64: two independent FP64 elements per lane; four VGPRs per operand. Supports
// packed NEG_LO/HI_A/B (also C for FMA) and CLAMP. All sources are staged before ascending
// destination stores; operands may alias and inactive lanes are preserved. Guest rounding and
// input/output denormal controls are honored. IEEE is accepted but has no arithmetic effect; CLAMP
// maps NaNs and negative zero to +0. FP16_OVFL is ignored. MIN/MAX_NUM prefer a number over a NaN,
// canonicalize two NaNs, and choose -0/+0 for zero ties. Mode 1 may fall back to Loose;
// bit_exact_strict is unsupported and bit_exact_strict_with_fp_status returns
// UNSUPPORTED_FP_STATUS. FP status is unused in supported modes. Host FP controls must have their
// default values and are never changed.
int rj_internal_arith_v_pk_add_f64_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_mul_f64_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_fma_f64_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_min_num_f64_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_max_num_f64_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

// gfx908/gfx90a MAD: round A*B to FP32, then add C and round again. Inputs and both
// intermediate/output results flush subnormals regardless of the denormal flags. ABS/NEG, guest
// rounding and CLAMP are supported. OMOD is disabled under IEEE mode or when guest output denormals
// are preserved. LEGACY makes a product +0 if either flushed multiplier is zero. All operands
// occupy one VGPR. Inactive lanes and aliased sources are preserved correctly. FP status is
// unsupported. RDNA1 callers must use the _gfx1010 entries below.
int rj_internal_arith_v_mad_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *excp_flag_user);
int rj_internal_arith_v_mad_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *excp_flag_user);
int rj_internal_arith_v_mad_legacy_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_mad_legacy_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);

// gfx1010 (RDNA1) FP32 MAD/MAC/MADAK/MADMK: round A*B to FP32, then add C and round again. Inputs,
// intermediate product, and output unconditionally flush denormals with unbounded-exponent tininess
// (before subnormal packing). Under IEEE=0, signaling NaNs pass through unquieted and OMOD is
// active regardless of guest denormal mode; under IEEE=1, signaling NaNs quiet and OMOD is ignored.
// LEGACY forces a +0 product when either flushed multiplier is zero (including 0*Inf and 0*NaN).
// Supports ABS/NEG, guest rounding, OMOD, CLAMP, and DX10_CLAMP_OFF. Mode 3 preserves
// TRAPSTS. Loose retains the fast approximate path.
int rj_internal_arith_v_mad_f32_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_mad_f32_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_mad_legacy_f32_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c,
                                                   uint32_t *excp_flag_user);
int rj_internal_arith_v_mad_legacy_f32_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c,
                                                   uint32_t *excp_flag_user);

// gfx1250 mixed BF16/FP32 FMA: one VGPR per operand, Wave32. MIX_BF16_A/B/C select BF16 in the half
// selected by ALU_HIGH_A/B/C; other sources are FP32. Supports source ABS/NEG and CLAMP.
// MIXLO/MIXHI preserve the other D half. Loose and bit_exact_best_effort may instead round through
// FP32 before nearest-even BF16 narrowing, ignoring guest ROUND. Strict exact modes are
// unsupported; FP status is unchanged. Denormal, IEEE and FP16_OVFL controls are accepted and
// ignored. FP32 output ignores guest rounding. CLAMP maps NaNs to zero.
int rj_internal_arith_v_fma_mix_f32_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_fma_mixlo_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_fma_mixhi_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);
// Inherited CDNA legacy multiply: source ABS/NEG and MODE input flushing, positive zero if either
// input is zero, guest-rounded FP32 multiplication, then post-round output flushing, OMOD and
// CLAMP. One VGPR per operand. gfx942/gfx950 gate OMOD under IEEE or preserved output denormals,
// and honor DX10_CLAMP_OFF. gfx1250 always applies OMOD and clamps NaNs to zero. Loose,
// bit_exact_best_effort support this model; bit_exact_strict and bit_exact_strict_with_fp_status
// are unsupported. FP status is unchanged. The separate gfx1250 API preserves this inherited policy
// without changing the gfx12 exact tininess/NaN model.
int rj_internal_arith_v_mul_legacy_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_mul_legacy_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_mul_legacy_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_mul_legacy_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     uint32_t *excp_flag_user);

int rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     uint32_t *excp_flag_user);

// Loose may round the FMA before scaling, including intermediate overflow or underflow. A set bit
// in condition (the implicit wave32 VCC input) selects +64/+128 when C's modified encoded exponent
// exceeds its bias, and -64/-128 otherwise, for FP32/FP64 respectively. Supports all source
// ABS/NEG, OMOD and CLAMP, loose and bit-exact semantics. Inputs preserve denormals even with
// RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS. RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS flushes
// rounded subnormals to signed zero. APIs without _gfx12 use RDNA3 TRAPSTS; _gfx12 APIs use
// EXCP_FLAG_USER. RDNA3 ignores OMOD when output denormals are preserved or IEEE mode is set; RDNA4
// applies OMOD independently. Both accept strict exact with active OMOD (W7900 captures). RDNA3 and
// RDNA4 bit_exact_strict_with_fp_status OR the causes of the scaled fused result into the status in
// every guest rounding and denormal mode; active lanes require storage. CLAMP suppresses the causes
// on both; RDNA3 also suppresses them under any encoded OMOD or a set DX10_CLAMP, while RDNA4 still
// reports under OMOD. The _gfx10 entries use these RDNA3 entries except in Loose.
// The CDNA variants below never report: _gfx942 and _gfx1250 reject both
// strict modes and _gfx950 rejects mode 3. Loose semantics leave FP status unchanged. Active OMOD
// rounds at normal precision before flushing tiny results to +0, then applies the output scale and
// clamp. RDNA3 accepts DX10_CLAMP_OFF to preserve NaNs under CLAMP. Exact modes propagate selected
// signaling NaNs with IEEE clear and quiet them with IEEE set. The _gfx12 variants retain their
// existing quieting behavior. FP64 operands use low/high VGPR pairs, with D1 winning when D0/D1
// alias. Supports every EXEC mask and whole-register alias; zero effective EXEC permits null VGPR
// pointers. Requires the default host FP environment; host controls are never explicitly changed.
// Ordinary arithmetic may raise sticky host flags. RJ_INTERNAL_ARITH_FP16_OVFL has no effect.
// Wave64 uses one condition bit per lane and retains the same numerical, modifier and FP-status
// accumulation contracts.
int rj_internal_arith_v_div_fmas_f32_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t condition,
                                         uint32_t *trapsts);

int rj_internal_arith_v_div_fmas_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t condition,
                                               uint32_t *excp_flag_user);

int rj_internal_arith_v_div_fmas_f32_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint64_t condition,
                                         uint32_t *trapsts);

int rj_internal_arith_v_div_fmas_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint64_t condition,
                                               uint32_t *excp_flag_user);

int rj_internal_arith_v_div_fmas_f64_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t condition,
                                         uint32_t *trapsts);

int rj_internal_arith_v_div_fmas_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t condition,
                                               uint32_t *excp_flag_user);

int rj_internal_arith_v_div_fmas_f64_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint64_t condition,
                                         uint32_t *trapsts);

int rj_internal_arith_v_div_fmas_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint64_t condition,
                                               uint32_t *excp_flag_user);

// Division pre-scaling. A must equal B (denominator) or C (numerator) after
// source NEG modifiers. Writes the pre-scaled value to D and the per-lane
// post-scaling condition to condition (the wave32 SDST operand).
// Any other A matches gfx1201/gfx1100 too: scaling it down has no gradual underflow.
// Below the denormal window (normalized exponent < 0 for FP32, < -11 for FP64) D is the
// overflow value; inside it, FP32 truncates, FP64 keeps guest rounding, flushed outputs are
// signed zero, and an active OMOD turns the denormal into +0.
// Supports source NEG, OMOD and CLAMP; ABS is not encoded by these instructions.
// Condition bits for inactive lanes are cleared. Even zero EXEC writes zero to
// condition, so that pointer must always be writable; VGPR pointers may then be
// null. The condition is written after VGPR outputs. Errors leave both unchanged.
// FP32 uses one VGPR per operand; FP64 uses low/high pairs, with D1 winning if
// D0/D1 alias. Supports all whole-register aliases, loose and bit-exact
// semantics, RJ_INTERNAL_ARITH_FP_ROUND_MASK rounding and guest input/output denormal controls.
// Nearest-even retains SIMD paths; directed rounding uses the integer scalar path.
// Assumes default host FP controls, which are never explicitly changed.
// RJ_INTERNAL_ARITH_FP16_OVFL has no effect. SCALE has no architectural FP-status output;
// bit_exact_strict_with_fp_status therefore needs no status pointer. The condition output is always
// required. RDNA3 accepts DX10_CLAMP_OFF to preserve NaNs under CLAMP. FP32/FP64 preserve source
// signaling NaNs on RDNA3 regardless of IEEE mode; the _gfx12 variants quiet them. RDNA3 ignores
// OMOD unless output denormals are flushed and IEEE mode is clear. RDNA4 applies OMOD independently
// of these guest settings. Active RDNA3 OMOD follows the same round-then-scale model in every
// semantics (W7900 captures). Wave64 retains the same contract with a 64-bit condition result.
// Inactive condition bits are zero; empty EXEC writes zero. Condition is committed after all VGPR
// writes and may share their storage, including unaligned storage.
int rj_internal_arith_v_div_scale_f32_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          uint32_t *condition, const uint32_t *const *a,
                                          const uint32_t *const *b, const uint32_t *const *c);

int rj_internal_arith_v_div_scale_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                uint32_t *condition, const uint32_t *const *a,
                                                const uint32_t *const *b, const uint32_t *const *c);

int rj_internal_arith_v_div_scale_f32_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          uint64_t *condition, const uint32_t *const *a,
                                          const uint32_t *const *b, const uint32_t *const *c);

int rj_internal_arith_v_div_scale_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                uint64_t *condition, const uint32_t *const *a,
                                                const uint32_t *const *b, const uint32_t *const *c);

int rj_internal_arith_v_div_scale_f64_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          uint32_t *condition, const uint32_t *const *a,
                                          const uint32_t *const *b, const uint32_t *const *c);

int rj_internal_arith_v_div_scale_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                uint32_t *condition, const uint32_t *const *a,
                                                const uint32_t *const *b, const uint32_t *const *c);

int rj_internal_arith_v_div_scale_f64_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          uint64_t *condition, const uint32_t *const *a,
                                          const uint32_t *const *b, const uint32_t *const *c);

int rj_internal_arith_v_div_scale_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                uint64_t *condition, const uint32_t *const *a,
                                                const uint32_t *const *b, const uint32_t *const *c);

// Division fixup: A is a provisional quotient, B the original denominator, C the original
// numerator. Repairs sign, propagates C/B NaNs in that order, and handles zero/infinity cases and
// extreme FP32/FP64 exponent underflow. FP16/FP32 operands hold one VGPR each; FP64 operands use
// low/high VGPR pairs. FP16 supports HIGH_A/B/C/D and preserves the unselected D half. FP16 also
// supports DPP8/DPP16 on A before half selection and source modifiers; B/C retain their lanes.
// FP32/FP64 reject DPP. FP64 writes D[0] before D[1], so D[1] wins if both destination pointers
// alias. Supports all source ABS/NEG, OMOD and CLAMP. Nonzero OMOD flushes subnormals before
// scaling, maps existing zeros to +0 and preserves signed underflow zero. FP16_OVFL saturates
// provisional-quotient overflow before OMOD and finite scaling overflow; exceptional B/C cases
// retain their infinity/NaN behavior. All formats accept RJ_INTERNAL_ARITH_FP_ROUND_MASK for
// overflow recovery; FP16 output narrowing remains nearest-even. Nearest-even retains SIMD;
// directed rounding uses integer scalar recovery and scaling. Denormals are preserved by default.
// All formats accept guest input/output-denormal flags and IEEE mode. Input flushing applies to
// B/C, never A; output flushing does not flush the provisional quotient. RDNA3 ignores OMOD with
// preserved output denormals or IEEE mode, while RDNA4 applies it independently. APIs without
// _gfx12 publish causes through TRAPSTS; _gfx12 publishes EXCP_FLAG_USER.
// bit_exact_strict_with_fp_status uses captured input-class and modifier gates; Loose leaves FP
// status unchanged. RDNA3 keeps selected signaling NaNs when IEEE is clear. W32/W64 FP16 on gfx11
// and gfx12 accept DPP8/DPP16, retain inactive destinations, and classify routed lanes.
int rj_internal_arith_v_div_fixup_f16_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_div_fixup_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_div_fixup_f16_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_div_fixup_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_div_fixup_f32_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_div_fixup_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_div_fixup_f32_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_div_fixup_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_div_fixup_f64_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_div_fixup_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_div_fixup_f64_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_div_fixup_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);

// CDNA DIV_FIXUP for gfx942 and older CDNA, plus Wave32-only gfx1250; gfx950 uses dedicated _gfx950
// entry points below. F16 and Loose leave status unused. bit_exact_strict and
// bit_exact_strict_with_fp_status are unsupported. Source/half selection and OMOD/CLAMP controls
// are supported; older CDNA gates OMOD by guest output-denormal/IEEE mode. Legacy CDNA half FIXUP
// retains the same promoted output model and controls.
int rj_internal_arith_v_div_fixup_legacy_f16_w32(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_div_fixup_legacy_f16_w64(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

// _gfx10 FP16/FP32/FP64 DIV_FIXUP (gfx1010/gfx1030) use the _gfx942 model for Loose, and the
// unsuffixed RDNA3 entries, including their FP status rules, in every bit-exact mode.
int rj_internal_arith_v_div_fixup_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *fp_status);

int rj_internal_arith_v_div_fixup_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *fp_status);

// MI350X (gfx950) DIV_FIXUP: bit_exact_strict and bit_exact_strict_with_fp_status match MI350X
// Wave 3A and FP_DENORM=0..3 micro-probe captures, preserving selected sNaNs when IEEE is clear,
// keeping a subnormal quotient under FLUSH_OUTPUT_DENORMALS unless C flushes to zero, and
// saturating provisional FP16 overflow under FP16_OVFL. When DX10_CLAMP is clear
// (RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) and CLAMP/OMOD are clear, bit_exact_strict_with_fp_status
// accumulates MI350X TRAPSTS causes across all four input/output denormal combinations (DIV0/qNaN
// suppress INPUT_DENORM; pre-flushed B/C when FLUSH_INPUT_DENORMALS is set), while DX10_CLAMP set
// or encoded CLAMP/OMOD suppresses all TRAPSTS bits. bit_exact_strict_with_fp_status accepts RNE
// and RTZ without CLAMP/OMOD/DPP; ROUND_UP/ROUND_DOWN, CLAMP, inactive OMOD, and DPP return
// UNSUPPORTED_FP_STATUS, and effective OMOD scaling returns UNSUPPORTED_SEMANTICS in
// bit_exact_strict and bit_exact_strict_with_fp_status.
int rj_internal_arith_v_div_fixup_legacy_f16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
    uint32_t *trapsts);
int rj_internal_arith_v_div_fixup_legacy_f16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
    uint32_t *trapsts);
int rj_internal_arith_v_div_fixup_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_div_fixup_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_div_fixup_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_div_fixup_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_div_fixup_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_div_fixup_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

// Shared ordinary FP16/FP32 FMA controls (all wave sizes). ABS/NEG, OMOD, CLAMP and DPP8/DPP16 are
// supported; FP16 also supports half selection. The common input/output denormal controls are
// accepted; mixed-format FP16 input-denormal overrides are rejected. Guest rounding, input/output
// flushing and IEEE controls are accepted. These are translated API flags: FP16 uses MODE
// FP_ROUND[3:2]/FP_DENORM[3:2]; FP32 uses their [1:0] fields. gfx11 additionally accepts
// DX10_CLAMP_OFF. FP16 accepts FP16_OVFL: finite overflow saturates to the signed maximum finite
// value before and after OMOD; true infinities are preserved. FP16_OVFL has no effect on FP32.
// gfx12 accepts IEEE_MODE without changing NaN quieting or OMOD gating. gfx11 disables OMOD when
// IEEE_MODE is set or output denormals are preserved.

// Wave64 forms retain their Wave32 contracts with 64 lanes and a 64-bit EXEC mask.
// Required FP status accumulates across active lanes; loose semantics leaves it untouched.

// FP16 fused multiply-add: selected halves of A/B/C/D, all ALU source/output modifiers and
// RJ_INTERNAL_ARITH_FP16_OVFL. Preserves the other D half and inactive lanes. Arithmetic rounds to
// FP16 before OMOD; active OMOD flushes tiny arithmetic results to +0 and newly tiny scaled results
// to signed zero. CLAMP is last. Loose may use host nearest rounding regardless of guest ROUND.
// FMA/FMAC/FMAMK/FMAAK without _gfx12 model RDNA3; _gfx12 variants model RDNA4. Both accept guest
// rounding, input/output-denormal flushing and IEEE mode. RDNA3 gates OMOD on flushed outputs and
// IEEE being clear, and its exact path preserves selected signaling NaNs when IEEE is clear. RDNA4
// always quiets them and applies OMOD independently of these guest settings. Literal forms have no
// OMOD. RDNA3 also accepts RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF; loose NaN preservation retains
// SIMD. The unsuffixed RDNA3 ABI returns UNSUPPORTED_FP_STATUS for bit_exact_strict_with_fp_status.
// Radeon _gfx11 and _gfx12 aliases report guest exceptions for all supported rounding and denormal
// modes. Loose calls skip reporting. All semantics require the default host FP environment. Host
// controls are never explicitly changed; ordinary arithmetic may raise sticky host flags. OPSEL
// maps to RJ_INTERNAL_ARITH_ALU_HIGH_A/B/C/D; zero selects the low half. FP flags are translated
// from MODE: FP16 uses FP_ROUND[3:2]/FP_DENORM[3:2]. bit_exact_strict_with_fp_status ORs
// active-lane FP exception causes into excp_flag_user, preserving existing bits. OMOD suppresses
// UNDERFLOW/INEXACT, retains INVALID/INPUT_DENORM and reports overflow of the scaled result. CLAMP
// suppresses all new causes.
int rj_internal_arith_v_fma_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts);
int rj_internal_arith_v_fma_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts);
int rj_internal_arith_v_fma_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user);

// FP32 FMA/FMAC support RJ_INTERNAL_ARITH_ALU source/output modifiers and guest input/output
// denormal flushing. APIs without _gfx12 model RDNA3: OMOD is ignored if output denormals are
// preserved or RJ_INTERNAL_ARITH_FP_IEEE_MODE is set. The _gfx12 variants apply OMOD independently
// of these guest settings. FMAC_DX9_ZERO is RDNA3-only. DX9-zero forms always flush input and
// output denormals, while retaining the architecture's OMOD gating rule. FMA/FMAC and DX9 forms
// support exact RJ_INTERNAL_ARITH_FP_ROUND_MASK semantics, including NaN payload priority, DPP and
// all source/output modifiers. RDNA3 accepts RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF to preserve
// arithmetic NaNs through CLAMP in exact and loose paths. RDNA4 rejects that flag. Ordinary gfx12
// FP32 FMA, FMAC and literal forms report active-lane causes in bit_exact_strict_with_fp_status.
// Unsuffixed ordinary forms reject strict-with-status. Loose calls skip FP status output. All
// semantics require the default host FP environment. DX9 forms have no FP status output. Guest
// settings never explicitly change host FP controls; ordinary arithmetic may raise sticky host
// flags. gfx11 preserves signaling NaNs with IEEE_MODE clear and quiets them when set; gfx12 always
// quiets them. Loose FP16/FP32 may use native NaN handling, differing in quieting, payload
// selection, and invalid-product precedence across CPU paths. Loose paths may ignore guest rounding
// as permitted by the common semantics contract. FP32 flags use MODE FP_ROUND[1:0]/FP_DENORM[1:0].
// _gfx10 covers measured ordinary pre-gfx12 FMA, FMAC and both literal forms. Strict-with-status
// reports sticky causes on active lanes; DX10, encoded OMOD, and CLAMP suppress every cause.
// The register FMA and FMAC forms accept native DPP8/DPP16 with original EXEC and A.
// Literal forms exclude DPP. Active mode 3 requires a valid state pointer.
int rj_internal_arith_v_fma_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts);
int rj_internal_arith_v_fma_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_fma_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts);
int rj_internal_arith_v_fma_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

// Same gfx12 FP32 contract as Wave32, with 64-lane operands and EXEC.
int rj_internal_arith_v_fma_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user);

// Ordinary RDNA legacy/DX9-zero FP32 operations. DX9 MUL reports invalid for
// selected signaling NaNs but zero (including a flushed input) times infinity
// is a valid zero product. DX9 FMA/FMAC preserves all incoming FP exception bits.
int rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t mode, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     uint32_t *excp_flag_user);
int rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t mode, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     uint32_t *excp_flag_user);
// DX9 FMA: one VGPR per operand, all ALU source/output modifiers; exact guest rounding.
// Flush source/result subnormals. If either modified factor is signed zero,
// add a positive-zero product to modified C before output scaling/CLAMP;
// otherwise compute a fused multiply-add. DPP8/DPP16 permute A before source
// modifiers; B and C retain their lanes.
int rj_internal_arith_v_fma_dx9_zero_f32_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c);
// gfx1250 shares this DX9 FMA policy: mandatory input/output flushing, guest rounding,
// positive-zero products and gfx12 NaN/OMOD rules. No separate gfx1250 capture is claimed.
int rj_internal_arith_v_fma_dx9_zero_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c);
int rj_internal_arith_v_fma_dx9_zero_f32_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c);
int rj_internal_arith_v_fma_dx9_zero_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c);

// RDNA3 DX9 fused multiply-accumulate into D, with the same flushing and
// zero-product rules as DX9 FMA. Supports A/B ABS/NEG, OMOD and CLAMP.
// DPP, C modifiers and half selectors are invalid. Supports loose and exact guest rounding.
int rj_internal_arith_v_fmac_dx9_zero_f32_w32(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b);
int rj_internal_arith_v_fmac_dx9_zero_f32_w64(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b);

// FP32 fused multiply-accumulate into D. Supports A/B ABS/NEG, OMOD and CLAMP.
// C modifiers and half selectors are invalid. Exact guest rounding and DPP on A
// follow the FP32 FMA contract above, including gfx12 exception reporting.
int rj_internal_arith_v_fmac_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_fmac_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_fmac_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);
int rj_internal_arith_v_fmac_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_fmac_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_fmac_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

// Literal FP32 FMA: FMAMK computes A * literal + B; FMAAK computes A * B +
// literal. The literal is a raw FP32 encoding. No instruction flags are valid.
// gfx11 accepts and ignores DX10_CLAMP_OFF; gfx12 rejects it.
// Forms without _gfx12 are RDNA3; _gfx12 forms are RDNA4. Guest input/output
// denormal flushing, rounding and IEEE mode are accepted. Loose semantics permit approximate
// NaN payload/quieting and require host nearest-even rounding and denormals enabled.
// Exact semantics honor guest rounding. Status follows the ordinary FP32 FMA contract above.
int rj_internal_arith_v_fmamk_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t literal,
                                      const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_fmamk_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t literal,
                                            const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_fmamk_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t literal,
                                            const uint32_t *const *b, uint32_t *excp_flag_user);
int rj_internal_arith_v_fmamk_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t literal,
                                      const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_fmamk_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t literal,
                                            const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_fmamk_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t literal,
                                            const uint32_t *const *b, uint32_t *excp_flag_user);

int rj_internal_arith_v_fmaak_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t literal, uint32_t *trapsts);
int rj_internal_arith_v_fmaak_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t literal, uint32_t *trapsts);
int rj_internal_arith_v_fmaak_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t literal, uint32_t *excp_flag_user);
int rj_internal_arith_v_fmaak_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t literal, uint32_t *trapsts);
int rj_internal_arith_v_fmaak_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t literal, uint32_t *trapsts);
int rj_internal_arith_v_fmaak_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t literal, uint32_t *excp_flag_user);

// FP16 fused multiply-accumulate into D. Supports A/B ABS/NEG, OMOD, CLAMP,
// HIGH_A/B/D and RJ_INTERNAL_ARITH_FP16_OVFL, with the same rounding and exact-semantics
// contract as FP16 FMA. HIGH_D selects both the accumulator and result half;
// preserves the other half. C modifiers (including HIGH_C) are invalid.
int rj_internal_arith_v_fmac_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_fmac_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);
int rj_internal_arith_v_fmac_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_fmac_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

// Literal FP16 FMA: FMAMK computes A * literal + B; FMAAK computes A * B +
// literal. The literal is a raw FP16 encoding. HIGH_A/B/D select the two VGPR
// inputs and destination half; the other D half is preserved. Other instruction
// flags are invalid. Supports RJ_INTERNAL_ARITH_FP16_OVFL and bit-exact semantics with
// the FP16 FMA rounding and host-environment contract.
int rj_internal_arith_v_fmamk_f16_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint16_t literal,
                                      const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_fmamk_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint16_t literal,
                                            const uint32_t *const *b, uint32_t *excp_flag_user);
int rj_internal_arith_v_fmamk_f16_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint16_t literal,
                                      const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_fmamk_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint16_t literal,
                                            const uint32_t *const *b, uint32_t *excp_flag_user);

int rj_internal_arith_v_fmaak_f16_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint16_t literal, uint32_t *trapsts);
int rj_internal_arith_v_fmaak_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint16_t literal, uint32_t *excp_flag_user);
int rj_internal_arith_v_fmaak_f16_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint16_t literal, uint32_t *trapsts);
int rj_internal_arith_v_fmaak_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint16_t literal, uint32_t *excp_flag_user);

// Packed FP16 FMA (RDNA3 without _gfx12; RDNA4 with _gfx12): two independent fused results per
// lane. All RJ_INTERNAL_ARITH_PK_* flags below are supported. With no flags, corresponding input
// halves are multiplied and added. Each result rounds to FP16; CLAMP applies last. Supports
// RJ_INTERNAL_ARITH_FP16_OVFL and bit-exact semantics with guest rounding, input/output flushing
// and IEEE mode. Loose may ignore guest ROUND; exact directed rounding uses the
// integer-intermediate path. RDNA3 supports RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF; that mode also
// uses the scalar path to preserve NaNs under CLAMP. RDNA3 preserves selected signaling NaNs with
// IEEE mode off; RDNA4 quiets them. Both halves use the original inputs, including when D aliases
// A/B/C. RDNA3 FP status reporting is unsupported on the unsuffixed API. The Radeon _gfx11 and
// _gfx12 APIs report both halves for every supported guest rounding and denormal mode.
int rj_internal_arith_v_pk_fma_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_fma_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_fma_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_fma_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *excp_flag_user);

// Half MAD retains the inherited FP32 intermediate, then nearest FP16 narrowing. Supports ALU
// ABS/NEG, half selectors, OMOD and CLAMP. Guest rounding applies to OMOD overflow; input/output
// flushing only gates OMOD. FP status is unused. Loose is available; strict bit-exact semantics
// are unsupported.
int rj_internal_arith_v_mad_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts);
int rj_internal_arith_v_mad_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts);
int rj_internal_arith_v_mad_legacy_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_legacy_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);

// Gfx90a MAD/MAC: one VGPR per operand, selected halves, ABS/NEG, OMOD and CLAMP. Guest rounding,
// IEEE-dependent NaN quieting and FP16_OVFL apply to each step; OMOD eligibility follows the
// original guest denormal controls. Loose uses the FP32-intermediate MAD model above. Neither path
// is empirically qualified: strict semantics are rejected, and FP status is left unchanged.
int rj_internal_arith_v_mad_f16_w32_gfx90a(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_mad_f16_w64_gfx90a(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_mad_legacy_f16_w32_gfx90a(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_mad_legacy_f16_w64_gfx90a(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *trapsts);

// Packed FP16 FMAC: component-wise A * B + D. Promoted encodings support
// RJ_INTERNAL_ARITH_ALU_ABS_A/B, NEG_A/B and CLAMP, applied to both halves.
// Half selectors and modifiers on the implicit D input are unsupported.
// Supports RJ_INTERNAL_ARITH_FP16_OVFL and the same loose/exact semantics as packed FMA.
int rj_internal_arith_v_pk_fmac_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *trapsts);
int rj_internal_arith_v_pk_fmac_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_fmac_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *trapsts);
int rj_internal_arith_v_pk_fmac_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user);

// Bit_exact_strict and bit_exact_strict_with_fp_status are unsupported. It additionally supports
// RJ_INTERNAL_ARITH_ALU_OMOD_*; scaling is disabled by IEEE mode or output-denormal preservation.
// ALU_SDWA additionally canonicalizes tiny/zero rounded halves before output CLAMP.
int rj_internal_arith_v_pk_fmac_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);
int rj_internal_arith_v_pk_fmac_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);

// MI350X (gfx950) half MAD/MAC and packed FP16 FMA/FMAC, calibrated against MI350X captures.
// MAD/MAC evaluate two separately rounded FP16 steps with mandatory input/output subnormal
// flushing at both steps, IEEE-gated sNaN preservation, guest rounding, FP16_OVFL, and
// MODE-gated OMOD/CLAMP on the final step, without raising TRAPSTS.
// rj_internal_arith_v_mad{,_legacy}_f16 support Loose, bit_exact_best_effort, bit_exact_strict, and
// bit_exact_strict_with_fp_status (leaving trapsts unchanged). Packed FP16 FMA/FMAC support
// Loose, bit_exact_best_effort, and bit_exact_strict (SDWA on PK_FMAC accepts
// Loose, and bit_exact_best_effort) and return UNSUPPORTED_FP_STATUS in
// bit_exact_strict_with_fp_status.
int rj_internal_arith_v_mad_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_legacy_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_legacy_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_fma_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_fma_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_fmac_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);
int rj_internal_arith_v_pk_fmac_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);

// Packed FP16 binary arithmetic: supports RJ_INTERNAL_ARITH_PK_* negation and half selectors for
// A/B, plus RJ_INTERNAL_ARITH_PK_CLAMP and RJ_INTERNAL_ARITH_FP16_OVFL. Flags for C are invalid.
// Each result rounds to FP16; the two results use original inputs even with aliases. Packed ADD/MUL
// do not support DPP. ADD/MUL accept guest IEEE and input/output denormal flags. Flushing applies
// to each selected input half and each output half that is tiny after rounding, including a product
// rounded to minimum normal on the subnormal grid. Exact calls honor guest rounding. IEEE mode
// quiets signaling NaNs, and RDNA3 DX10_CLAMP_OFF preserves NaNs under CLAMP. Loose permits
// approximate NaN results. Use RJ_INTERNAL_CPU_BASELINE for a scalar reference when comparing CPU
// implementations. ADD/MUL without _gfx12 take RDNA3 trapsts; RDNA4 variants take excp_flag_user.
// The unsuffixed calls reject bit_exact_strict_with_fp_status. The _gfx11 and _gfx12/_gfx1201 calls
// report FP status for both halves in that mode. All variants leave status untouched in numeric
// modes.
int rj_internal_arith_v_pk_add_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

int rj_internal_arith_v_pk_add_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user);
// Retain the CDNA5 arithmetic and status contract.
int rj_internal_arith_v_pk_add_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_add_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

int rj_internal_arith_v_pk_add_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user);
// Retain the CDNA5 arithmetic and status contract.
int rj_internal_arith_v_pk_add_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_mul_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

int rj_internal_arith_v_pk_mul_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_mul_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

int rj_internal_arith_v_pk_mul_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user);

// Binary FP32 arithmetic: one VGPR per operand. APIs without _gfx12 model RDNA3:
// OMOD is ignored unless output flushing is enabled and RJ_INTERNAL_ARITH_FP_IEEE_MODE is clear.
// The _gfx12 APIs apply OMOD regardless of these flags. Both architectures support
// RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS and RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS.
// Active OMOD flushes tiny results to +0; halving a normal result below twice minimum normal gives
// signed zero. Supports ABS/NEG for A/B, OMOD, CLAMP, and DPP8/DPP16. Flags for C and half
// selection are invalid. ADD/MUL support exact results through rocjitsu's FMA model with
// RJ_INTERNAL_ARITH_FP_ROUND_MASK guest rounding. SUB/SUBREV negate the corresponding source while
// preserving original operand order for NaN priority, using the same architecture-specific FMA
// model. MUL_DX9_ZERO also supports exact multiplication with its zero override. Loose binary paths
// accept but ignore guest arithmetic rounding flags, retaining SIMD dispatch. OMOD scaling honors
// guest rounding for overflow in both exact and loose paths.
// MUL has one FP status classifier, fitted to gfx1201 captures in every MODE with and
// without ABS/NEG, OMOD and CLAMP: INVALID for signaling NaNs and infinity times zero,
// INPUT_DENORM for a preserved denormal operand without NaN operands, and OVERFLOW,
// UNDERFLOW and INEXACT judged after rounding the significand with the guest rounding
// mode and an unbounded exponent, so a product stored as the minimum normal still
// underflows when that rounding stays below it. A subnormal product that is exact with
// denormals preserved reports neither UNDERFLOW nor INEXACT; flushing it to zero reports
// both. An output modifier suppresses only UNDERFLOW and INEXACT, leaving OVERFLOW raised
// before or after scaling and leaving the operand causes INVALID and INPUT_DENORM in place;
// CLAMP suppresses every cause. Explicit gfx12 bit_exact_strict_with_fp_status MUL reports
// this classifier across guest rounding, flush and output controls. DPP8/DPP16 report only
// qualifying destination lanes. Unsuffixed RDNA3 MUL reporting returns UNSUPPORTED_FP_STATUS.
// gfx12 ADD/SUB/SUBREV report their full ADD-family causes in strict-with-status for all
// supported rounding, flush, CLAMP and OMOD settings. Modes 0–2 leave status unused. Other
// binary operations reject explicit strict-with-status.
// RDNA3 MUL additionally supports RJ_INTERNAL_ARITH_ALU_SDWA for its
// arithmetic and its status classification. SDWA uses guest output rounding, canonicalizes tiny
// scaled outputs, and excludes DPP; byte placement is separate.
int rj_internal_arith_v_add_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_add_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_sub_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_sub_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_subrev_f32_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

int rj_internal_arith_v_subrev_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user);

int rj_internal_arith_v_mul_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_mul_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

// Binary FP16 ADD/SUB/SUBREV/MUL: one VGPR per operand, with independently selected source and
// destination halves. Preserves the other destination half and inactive lanes; D may alias a whole
// source VGPR. Supports source ABS/NEG, OMOD, CLAMP, RJ_INTERNAL_ARITH_FP16_OVFL, and guest
// input/output flushing. APIs without _gfx12 are RDNA3; _gfx12 variants are RDNA4. RDNA3 ignores
// OMOD when output denormals are preserved or IEEE is set; RDNA4 applies it regardless. Loose may
// combine arithmetic and OMOD rounding and leave NaN selection to the host, so Loose results can
// differ from hardware on those inputs. Output flushing and OMOD test tininess after rounding: a
// product that reaches the minimum normal only through subnormal rounding is still flushed. Loose
// semantics require host nearest-even arithmetic with denormals enabled. ADD/SUB/SUBREV/MUL accept
// RJ_INTERNAL_ARITH_FP_ROUND_MASK. Directed guest rounding uses exact FP64 intermediates and
// integer narrowing on a scalar path; nearest-even retains SIMD dispatch. RDNA3 also accepts
// RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF.
int rj_internal_arith_v_add_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_add_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_sub_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_sub_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_subrev_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

int rj_internal_arith_v_subrev_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user);

int rj_internal_arith_v_mul_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_mul_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

// DX9 multiplication: one VGPR per operand, with A/B ABS/NEG, OMOD and CLAMP.
// Either signed-zero input forces a positive-zero product, including with NaN
// or infinity as the other input. Exact results use FMA(A, B, signed zero)
// after the zero override and honor RJ_INTERNAL_ARITH_FP_ROUND_MASK.
// DX9 multiply without _gfx12 uses RDNA3's conditional OMOD rule; _gfx12 applies OMOD
// regardless of guest IEEE/output-denormal mode. Both accept guest input/output
// flushing. Loose execution retains SIMD. All modes assume the default host FP
// environment. Exact reporting accumulates causes on writing lanes. Active explicit reporting
// requires storage.
int rj_internal_arith_v_mul_dx9_zero_f32_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);

int rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user);

// Wave64 FP32 binary forms follow the corresponding Wave32 contracts, including
// source/output modifiers, DPP routing, exact results and gfx12 MUL status support.
int rj_internal_arith_v_add_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_add_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_sub_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_sub_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_subrev_f32_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

int rj_internal_arith_v_subrev_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user);

int rj_internal_arith_v_mul_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_mul_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_mul_dx9_zero_f32_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);

int rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user);

// Wave64 ordinary FP16 binary forms retain the corresponding Wave32 layout,
// modifier, numerical-semantics and FP-status contracts.
int rj_internal_arith_v_add_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_add_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_sub_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_sub_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_subrev_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

int rj_internal_arith_v_subrev_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user);

int rj_internal_arith_v_mul_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_mul_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

// RDNA ADD/MUL/FMA preserve the existing SIMD numerical implementations. Strict
// status accumulates INVALID, INPUT_DENORM, OVERFLOW, UNDERFLOW and INEXACT.
// Encoded CLAMP suppresses causes. Pre-GFX12 DX10_CLAMP or encoded OMOD also
// suppress causes; GFX12 OMOD retains operand causes and overflow.
// FP64 arithmetic: two VGPRs per operand, holding each lane's low/high words.
// Supports ALU ABS/NEG on present sources, OMOD and CLAMP. Exact modes honor guest
// RJ_INTERNAL_ARITH_FP_ROUND_* for finite arithmetic and output scaling without changing host
// controls. Loose may use host nearest rounding. Host nearest-even rounding and enabled denormals
// are required. Whole VGPR aliases may cross operand halves; sources are read before destination
// writes. ADD/MUL/FMA use APIs without _gfx12 for RDNA3 and _gfx12 variants for RDNA4. RDNA3
// ignores OMOD when output denormals are preserved or RJ_INTERNAL_ARITH_FP_IEEE_MODE is set; RDNA4
// applies it regardless. These three families accept guest input/output denormal flushing, also in
// Wave64. Exact modes take NaNs in source order, quieted; RDNA3 keeps signaling NaNs with IEEE
// clear. Loose may use native NaN selection/quieting and invalid-product precedence, differing
// across CPU paths. Output flushing and OMOD test tininess after rounding: a MUL or FMA result that
// reaches minimum normal only through subnormal rounding is still flushed.
// CLAMP maps NaNs to +0; RDNA3 preserves NaNs with RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF.
int rj_internal_arith_v_add_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_add_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_add_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_add_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_mul_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_mul_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_mul_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_mul_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user);

int rj_internal_arith_v_fma_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts);
int rj_internal_arith_v_fma_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts);

// RDNA1/2 ADD/MUL and RDNA1 FMA preserve their inherited Loose and best-effort models.
// The strict modes use the captured RDNA arithmetic and FP status rules.
int rj_internal_arith_v_add_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);

int rj_internal_arith_v_add_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);

int rj_internal_arith_v_mul_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);

int rj_internal_arith_v_mul_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);

int rj_internal_arith_v_fma_f64_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_fma_f64_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *trapsts);

// GFX10.3 FMA uses the captured pre-GFX12 RDNA arithmetic model.
int rj_internal_arith_v_fma_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_fma_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_fma_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user);

// Unary FP64 TRUNC/CEIL/RNDNE/FLOOR/FRACT/FREXP_MANT use the same low/high VGPR layout and
// host-environment contract as FP64 FMA above. SQRT/RCP/RSQ share the layout and modifiers; see
// their declarations below. Guest rounding controls FRACT subtraction and output scaling; the
// integral operation itself has the direction named by its mnemonic. Guest denormal flags control
// flushing. RDNA3 disables OMOD when IEEE is set or output denormals are preserved; RDNA4 applies
// OMOD independently. Supports A ABS/NEG, OMOD and CLAMP, with loose semantics. RNDNE rounds ties
// to even; FRACT computes x - floor(x), capped at 0x3fefffffffffffff before output modifiers. These
// RDNA3 unary forms accept DX10_CLAMP_OFF to preserve NaNs under CLAMP. RDNA FRACT reports INVALID,
// INPUT_DENORM, UNDERFLOW and INEXACT in bit_exact_strict_with_fp_status. _gfx1250 FRACT is numeric
// only and rejects mode 3. The unsuffixed (RDNA3) and _gfx12 TRUNC/CEIL/RNDNE/FLOOR, and
// FREXP_MANT (also _gfx10), follow the FP32 rounding and FREXP_MANT reporting contracts in
// rj_arith_math.h. The CDNA and _gfx1250 rounding entries are numeric-only.
int rj_internal_arith_v_trunc_f64_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_trunc_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_trunc_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_trunc_f64_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_trunc_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_trunc_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_ceil_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);
int rj_internal_arith_v_ceil_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_ceil_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_ceil_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);
int rj_internal_arith_v_ceil_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_ceil_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rndne_f64_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rndne_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rndne_f64_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rndne_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_floor_f64_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_floor_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_floor_f64_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_floor_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_fract_f64_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_fract_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_fract_f64_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_fract_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);

// FP64 SQRT/RCP/RSQ: exact semantics evaluate the empirical TRANS-unit model matching gfx1201 and
// gfx1100 bit for bit. It reads the top 29 (RCP, RSQ) or 28 (SQRT) significand bits and returns 34
// (RCP) or 35 fraction bits, within the ISA's 2^29-ULP bound. A negative RSQ/SQRT source gives
// 0xfff8000000000000; gfx12 entry points always quiet signaling NaNs, the others only with
// IEEE_MODE. Loose semantics retain the native nearest-rounded results under the default host
// environment. Guest ROUND controls SQRT/RSQ OMOD, not the core results. RCP overflow produces
// signed infinity regardless of ROUND. In bit_exact_strict_with_fp_status, which requires status
// storage, SQRT reports INPUT_DENORM, INVALID and INEXACT. Both reciprocal forms also report
// FLOAT_DIV0. RCP detects OVERFLOW and UNDERFLOW of its approximation. CLAMP suppresses all
// causes. DX10 or encoded OMOD do so on GFX10/11. On GFX12 OMOD suppresses UNDERFLOW and INEXACT.
int rj_internal_arith_v_sqrt_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_sqrt_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rcp_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
int rj_internal_arith_v_rcp_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rcp_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
int rj_internal_arith_v_rcp_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rsq_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
int rj_internal_arith_v_rsq_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rsq_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
int rj_internal_arith_v_rsq_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f64_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_mant_f64_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_mant_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user);

// FP16 FREXP exponent: read the selected A half and write a signed int16_t
// exponent into the selected D half. Zero, infinity and NaN return zero.
// Preserves the other D half, inactive lanes and the host FP environment;
// whole-register A/D aliasing is allowed. ABS_A/NEG_A, OMOD and CLAMP are
// accepted but do not change the result. Input flushing makes subnormal inputs return zero;
// IEEE and output flushing do not affect the exponent. Supports DPP8/DPP16 on A
// and both loose and exact semantics.
// RDNA3 also accepts and ignores RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF.
// FP status follows the FP32/FP64 exponent contract below: _gfx10 and _gfx12 report,
// while the unsuffixed and _gfx1250 entries are numeric-only.
int rj_internal_arith_v_frexp_exp_i16_f16_w32(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_exp_i16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a,
                                                    uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_exp_i16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t mode, uint32_t *const *d,
                                                    const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_frexp_exp_i16_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t mode, uint32_t *const *d,
                                                      const uint32_t *const *a, uint32_t *status);

// Wave64 follows the corresponding Wave32 exponent contract, with 64-lane operands and EXEC.
int rj_internal_arith_v_frexp_exp_i16_f16_w64(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_exp_i16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a,
                                                    uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_exp_i16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t mode, uint32_t *const *d,
                                                    const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_frexp_exp_i16_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t mode, uint32_t *const *d,
                                                      const uint32_t *const *a, uint32_t *status);

// Binary exponent extraction into one signed 32-bit VGPR. A uses one FP32
// VGPR or an FP64 low/high pair. Returns zero for zeros, infinities and NaNs;
// preserved finite nonzero inputs satisfy A = FREXP_MANT(A) * 2^D.
// A ABS/NEG, OMOD and CLAMP are accepted but do not change the integer result.
// D may alias either whole source VGPR. Both widths support exact semantics
// and guest input flushing. Output flushing and IEEE mode do not
// change the integer result. Flushed subnormals return zero. Both RDNA3 widths accept
// DX10_CLAMP_OFF without changing the integer result. RDNA F16/F32 support DPP8/DPP16 on A.
// The reporting RDNA entries, _gfx10 (GFX10/11) and _gfx12, preserve the host FP
// environment and raise INVALID for infinity and signaling NaNs and INPUT_DENORM for a
// preserved subnormal. Mode 3 requires status storage when EXEC is nonzero. Encoded CLAMP
// suppresses causes; GFX10/11 also suppress causes under DX10_CLAMP or an encoded OMOD,
// including GFX10 SDWA. The unsuffixed (inherited CDNA) and _gfx1250 entries are
// numeric-only: they reject mode 3.
int rj_internal_arith_v_frexp_exp_i32_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t mode, uint32_t *const *d,
                                                    const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t mode, uint32_t *const *d,
                                                    const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_frexp_exp_i32_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t mode, uint32_t *const *d,
                                                      const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t mode, uint32_t *const *d,
                                                      const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_frexp_exp_i32_f32_w32(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_exp_i32_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a,
                                                    uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_exp_i32_f32_w64(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a,
                                                    uint32_t *excp_flag_user);

// Ordinary qualified RDNA FREXP entries of all widths accumulate INV/DEN in mode 3.
// Active mode 3 requires status storage even when DX10_CLAMP, CLAMP, or OMOD
// suppresses every cause.
int rj_internal_arith_v_frexp_exp_i32_f64_w32(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_exp_i32_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a,
                                                    uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_exp_i32_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t mode, uint32_t *const *d,
                                                    const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_frexp_exp_i32_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t mode, uint32_t *const *d,
                                                      const uint32_t *const *a, uint32_t *status);

int rj_internal_arith_v_frexp_exp_i32_f64_w64(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_exp_i32_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a,
                                                    uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_exp_i32_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t mode, uint32_t *const *d,
                                                    const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_frexp_exp_i32_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t mode, uint32_t *const *d,
                                                      const uint32_t *const *a, uint32_t *status);

// FP16 LDEXP: scale the selected half of A by 2 raised to the signed int16_t
// exponent in the selected half of B. Supports A ABS/NEG, HIGH_A/B/D, OMOD,
// CLAMP, RJ_INTERNAL_ARITH_FP16_OVFL, and DPP8/DPP16 on A. Other source modifiers are invalid.
// Preserves the other D half and inactive lanes; D may alias a whole source VGPR.
// Accepts guest IEEE/input/output-denormal flags. RDNA3 disables OMOD when IEEE
// is set or output denormals are preserved; RDNA4 does not. Supports guest
// rounding; RDNA3 also accepts RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF to retain NaNs under CLAMP.
// The instruction rounds to FP16 before OMOD. Output flushing and active OMOD
// test tininess before that rounding; OMOD flushes tiny results to +0.
// RDNA bit_exact_strict_with_fp_status classifies original input and exponent in every
// guest rounding and denormal mode; active lanes require storage.
// CLAMP suppresses the causes; RDNA3 (and _gfx10) also suppress them under any encoded OMOD
// or a set DX10_CLAMP, while RDNA4 still reports under OMOD.
// F16 DPP8/DPP16 classify the routed A and the lane-local B before destination writeback.
// The _gfx1250 LDEXP forms (all widths) share the RDNA4 numerics without FP status:
// mode 3 returns UNSUPPORTED_FP_STATUS.
int rj_internal_arith_v_ldexp_f16_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_ldexp_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user);

// Wave64 follows the corresponding Wave32 exponent contract, with 64-lane operands and EXEC.
int rj_internal_arith_v_ldexp_f16_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_ldexp_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user);

// Scale A by 2^B, with a signed 32-bit integer exponent in one B VGPR.
// FP32 A/D each use one VGPR; FP64 A/D use low/high pairs. Supports A ABS/NEG,
// OMOD and CLAMP. Guest IEEE and input/output denormal
// controls are accepted. RDNA3 disables OMOD when IEEE is set or output
// denormals are preserved; RDNA4 applies OMOD independently. Integer B has no
// sign modifiers. D may alias any whole source VGPR; FP64 writes low then high.
// Both widths support exact numerical semantics and all guest rounding
// modes using borrowed integer rounding. Loose nearest-even keeps SIMD dispatch;
// directed rounding and exact calls use scalar integer arithmetic. RDNA
// bit_exact_strict_with_fp_status classifies the original input and exponent with the FP16
// rules above (all rounding and denormal modes; CLAMP, and on RDNA3 OMOD or a set
// DX10_CLAMP, suppress the causes).
// Output flushing and active OMOD test tininess before rounding.
// Both RDNA3 widths accept DX10_CLAMP_OFF to preserve NaNs under CLAMP.
// The FP32 form supports DPP8/DPP16 on A, classifying the routed A; B is not permuted.
int rj_internal_arith_v_ldexp_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_ldexp_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user);

int rj_internal_arith_v_ldexp_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_ldexp_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user);

// FP64 forms follow the same LDEXP contract, with two A/D VGPRs per lane.
int rj_internal_arith_v_ldexp_f64_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_ldexp_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user);

int rj_internal_arith_v_ldexp_f64_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_ldexp_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user);

// Wave32 mixed FMA: one VGPR per operand; supports source ABS/NEG, source
// format/half selectors, and CLAMP. DPP8/DPP16 permute A before format/half
// selection and modifiers. B and C retain their lanes. Radeon inline FP16 constants
// occupy the low 16 bits of the supplied word. OMOD and HIGH_D are invalid.
// MIX_F32 produces FP32. MIXLO/MIXHI round directly to FP16 and preserve the other
// destination half. RJ_INTERNAL_ARITH_FP16_OVFL saturates finite FP16 overflow only.
// Loose semantics require host nearest-even arithmetic with denormals enabled.
// All result types support bit-exact scalar guest rounding via
// RJ_INTERNAL_ARITH_FP_ROUND_MASK without changing host FP controls. Loose SIMD uses host
// nearest-even arithmetic even when a guest rounding flag is supplied. RDNA3 accepts
// RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF to preserve NaNs under CLAMP; RDNA4 rejects that flag. EXEC
// masks and whole-register aliases are supported. Forms without _gfx12 select RDNA3; _gfx12 forms
// select RDNA4; _gfx1250 forms select gfx1250, which shares RDNA4's values but has no status
// evidence, so they reject RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS with
// RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS.
// MIX_F32 applies guest flushing using each source's selected FP16/FP32 type and its FP32
// result. MIXLO/MIXHI also flush by source type, then round directly to FP16 with guest output
// flushing. RJ_INTERNAL_ARITH_FP_INPUT_DENORMALS_F16_MASK optionally overrides input flushing for
// FP16 sources, independently of the common FP32 input policy. IEEE-dependent NaN handling in loose
// MIX_F32 remains approximate. In strict status mode the RDNA3 and RDNA4 MIX_F32 and half-output
// forms preserve all seven guest exception bits.
// MIX_F32 maps rounding/output preservation from MODE FP_ROUND[1:0]/FP_DENORM[1];
// MIXLO/MIXHI use FP_ROUND[3:2]/FP_DENORM[3]. FP32 input preservation comes from
// FP_DENORM[0]; FP16 input preservation comes from FP_DENORM[2]. Translate differing
// input policies using RJ_INTERNAL_ARITH_FP_INPUT_DENORMALS_F16_MASK; without an override,
// FP16 inputs inherit the common FP32 input policy.
int rj_internal_arith_v_fma_mix_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_fma_mix_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_mix_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_fma_mix_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_mix_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_mix_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_fma_mixlo_f16_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_fma_mixlo_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_mixlo_f16_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_fma_mixlo_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_mixlo_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_mixlo_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  uint32_t *excp_flag_user);

int rj_internal_arith_v_fma_mixhi_f16_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_fma_mixhi_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_mixhi_f16_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_fma_mixhi_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_mixhi_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_mixhi_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  uint32_t *excp_flag_user);

// Floating-point selection. Family contracts apply to all wave variants below.
// Every supported mode requires the default host FP environment.
// Directed Wave32 probes qualify the model on gfx1100 and gfx1201 at baseline
// and AVX2; other chips, Wave64 and DPP are API scope, not measured coverage.

// RDNA3 FP16/FP32/FP64 MIN/MAX return NaN for a signaling NaN with guest IEEE set;
// otherwise a lone NaN is ignored. Two NaNs produce NaN. OMOD is ignored
// when IEEE is set or output denormals are preserved. Input flushing precedes
// selection; output flushing otherwise has no effect. All widths use SIMD.
//
// Selection honors guest rounding for OMOD overflow, including in SIMD paths.
// RDNA3 binary FP16 also accepts RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF to preserve NaNs under CLAMP.
//
// Packed FP16 MIN/MAX apply the same NaN and input-denormal selection rules to
// both halves, with their independent selectors/negations. Packed forms have no
// OMOD; selection preserves denormal results regardless of output flushing.
//
// RDNA3 FP16/FP32 MIN3/MAX3/MINMAX/MAXMIN compose the binary rules above. MED3
// uses MIN3 for any NaN, otherwise selects the median numeric value. Input flushing
// and conditional OMOD apply in both widths, including the eight-lane SIMD path.
// Ternary selection honors guest rounding for OMOD overflow.
// RDNA3 accepts RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF
// to preserve NaNs under CLAMP, including in SIMD paths.
//
// These selection APIs support bit-exact numeric results (bit_exact_strict). Loose does not
// promise NaN payload, quieting, operand priority or zero-sign ties. The exact selection model
// preserves guest-rounded output scaling.
// Propagating forms quiet the first NaN in source order; number forms prefer numbers and otherwise
// quiet the first NaN. Legacy IEEE mode gives signaling NaNs priority; with IEEE
// clear, two NaNs preserve A. Median composes those binary choices and orders -0
// below +0. FP16 conversions retain the selected payload.
// Packed MINIMUM/MAXIMUM deliberately preserve first-NaN payloads and denormal
// results, matching gfx1201 observations rather than the old interpreter's
// canonicalization/output flushing. This evidence is specific to gfx1201.
// FP status. Reporting RDNA entries: GFX10/11 MIN/MAX F16/F32/F64 (unsuffixed) with the
// _gfx10 MIN3/MAX3/MED3/MINMAX/MAXMIN and PK_MIN/PK_MAX, and gfx12 MIN_NUM/MAX_NUM/
// MINIMUM/MAXIMUM F16/F32/F64 (unsuffixed) with the _gfx12 ternary and packed forms.
// They raise INVALID for a signaling NaN source. Binary forms raise INPUT_DENORM only
// when both sources are finite and input denormals are not flushed, so a subnormal beside
// an infinity or NaN raises none; ternary forms apply that rule per selection stage. gfx12
// binary forms also raise OVERFLOW when OMOD scales the selection past the largest finite
// value. Mode 3 requires status storage when EXEC is nonzero. CLAMP suppresses causes;
// GFX10/11 also suppress them under OMOD or with DX10_CLAMP set.
// Numeric-only entries: unsuffixed ternary and packed forms, CDNA (_gfx942/_gfx950) and
// _gfx1250. Mode 3 returns UNSUPPORTED_FP_STATUS. Modes 0–2 leave FP status unchanged.
// Binary F64 and packed forms reject DPP; the other forms route A with DPP8/DPP16.
// Unpacked legacy v_min/v_max F16/F32, unsuffixed or gfx942, accept ALU_SDWA:
// scale the rounded selection with inherited guest controls, then clamp. Byte
// placement is separate, and SDWA cannot be combined with DPP.
int rj_internal_arith_v_min_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_max_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_min_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_min_num_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_max_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_max_num_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_minimum_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_minimum_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_maximum_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_maximum_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_min_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_max_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

// Binary FP16 selection honors guest rounding for OMOD overflow.
// Input flushing precedes selection; output-denormal mode alone has no effect.
// Modifiers, rounding flags and masks retain SIMD dispatch in loose semantics.
int rj_internal_arith_v_min_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_min_num_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_max_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_max_num_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_minimum_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_minimum_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_maximum_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_maximum_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_min3_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);
int rj_internal_arith_v_min3_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_max3_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);
int rj_internal_arith_v_max3_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_minmax_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_minmax_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_maxmin_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_maxmin_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_med3_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);
int rj_internal_arith_v_med3_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);

// Wave64 three-input F16 min/max forms retain Wave32 operand ordering,
// modifiers, DPP routing, semantics and FP status contracts above.
int rj_internal_arith_v_min3_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_min3_num_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_max3_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_max3_num_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_minmax_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_minmax_num_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_maxmin_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maxmin_num_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_minimum3_f16_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_minimum3_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_maximum3_f16_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maximum3_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_minimummaximum_f16_w64(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_minimummaximum_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user);

int rj_internal_arith_v_maximumminimum_f16_w64(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maximumminimum_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user);

int rj_internal_arith_v_med3_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_med3_num_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_min3_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);
int rj_internal_arith_v_min3_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_max3_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);
int rj_internal_arith_v_max3_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_minmax_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_minmax_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_maxmin_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_maxmin_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_med3_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);
int rj_internal_arith_v_med3_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *trapsts);

// Three-input FP16 min/max and median: independently selected halves of A/B/C/D,
// with all source ABS/NEG, OMOD, CLAMP and RJ_INTERNAL_ARITH_FP16_OVFL. Output modifiers apply
// after the final selection. Preserves the other D half and inactive lanes;
// any whole-VGPR aliases are allowed. MINMAX/MAXMIN select A/B first, then C.
// Number variants ignore lone NaNs; MINIMUM/MAXIMUM propagate NaNs. MED3 uses
// minimumNumber(A,B,C) if any input is NaN. All supported semantics require the default host FP
// environment.
int rj_internal_arith_v_min3_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_min3_num_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_max3_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_max3_num_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_minmax_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_minmax_num_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_maxmin_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maxmin_num_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_minimum3_f16_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_minimum3_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_maximum3_f16_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maximum3_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_minimummaximum_f16_w32(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_minimummaximum_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user);

int rj_internal_arith_v_maximumminimum_f16_w32(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maximumminimum_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user);

int rj_internal_arith_v_med3_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_med3_num_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

// RDNA packed binary FP16 selection. Each packed result has independent A/B
// halfword and sign selectors. Reduce active halves like the corresponding
// ordinary FP16 selection: signaling NaN raises INVALID; a finite pair with a
// preserved input subnormal raises INPUT_DENORM. CLAMP suppresses causes;
// on GFX10/GFX11 DX10_CLAMP does too. DPP and SDWA are unavailable.
// Active explicit reporting requires status storage.
int rj_internal_arith_v_pk_min_f16_w32_gfx10(uint64_t flags, uint32_t exec, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             const uint32_t *const *b, uint32_t *status);
int rj_internal_arith_v_pk_min_f16_w64_gfx10(uint64_t flags, uint64_t exec, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             const uint32_t *const *b, uint32_t *status);
int rj_internal_arith_v_pk_max_f16_w32_gfx10(uint64_t flags, uint32_t exec, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             const uint32_t *const *b, uint32_t *status);
int rj_internal_arith_v_pk_max_f16_w64_gfx10(uint64_t flags, uint64_t exec, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             const uint32_t *const *b, uint32_t *status);
int rj_internal_arith_v_pk_min_num_f16_w32_gfx12(uint64_t flags, uint32_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status);
int rj_internal_arith_v_pk_min_num_f16_w64_gfx12(uint64_t flags, uint64_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status);
int rj_internal_arith_v_pk_max_num_f16_w32_gfx12(uint64_t flags, uint32_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status);
int rj_internal_arith_v_pk_max_num_f16_w64_gfx12(uint64_t flags, uint64_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status);
int rj_internal_arith_v_pk_minimum_f16_w32_gfx12(uint64_t flags, uint32_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status);
int rj_internal_arith_v_pk_minimum_f16_w64_gfx12(uint64_t flags, uint64_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status);
int rj_internal_arith_v_pk_maximum_f16_w32_gfx12(uint64_t flags, uint32_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status);
int rj_internal_arith_v_pk_maximum_f16_w64_gfx12(uint64_t flags, uint64_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status);

int rj_internal_arith_v_pk_min_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_max_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_minimum_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_maximum_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_min_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

int rj_internal_arith_v_pk_max_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

int rj_internal_arith_v_pk_min_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_max_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_minimum_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_maximum_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_min_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

int rj_internal_arith_v_pk_max_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       uint32_t *trapsts);

// FP32 min/max: one VGPR per operand; supports A/B ABS/NEG, OMOD and CLAMP.
// The family semantics contract above applies. Number variants prefer numeric operands over NaNs;
// minimum/maximum propagate NaNs. Loose semantics do not guarantee NaN operand
// priority, payload/quieting, or the sign of zero.
// Guest input flushing applies before selection;
// output flushing is ignored except as required by OMOD. RJ_INTERNAL_ARITH_FP_IEEE_MODE is
// accepted without changing RDNA4's selection or OMOD rules. These unsuffixed entries report
// as gfx12: with nonzero EXEC, mode 3 requires status storage. A preserved subnormal raises
// INPUT_DENORM only beside a finite source; paired with an infinity or NaN it raises none. The
// _gfx1250 variants keep the same numeric selection, return UNSUPPORTED_FP_STATUS for mode 3 and
// never report causes.
int rj_internal_arith_v_min_num_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);

int rj_internal_arith_v_max_num_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);

int rj_internal_arith_v_minimum_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);

int rj_internal_arith_v_maximum_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);

// RDNA F16/F32 selection classifies the routed A and lane-local B under DPP8/16.
// GFX10 SDWA accepts selected operands and uses the ordinary RDNA value and
// exception rules for its encoded OMOD and CLAMP before destination byte placement.
int rj_internal_arith_v_min_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_max_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_min_num_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);

int rj_internal_arith_v_max_num_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);

int rj_internal_arith_v_minimum_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);

int rj_internal_arith_v_maximum_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);

int rj_internal_arith_v_min_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_max_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

// RDNA floating selection with reported stage-wise INVALID/INPUT_DENORM.
// GFX10/11 require DX10_CLAMP_OFF for causes. Each min/max stage classifies its two inputs.
// MED3 instead suppresses DEN when any of the three operands is nonfinite.
// DPP8/DPP16 permute A before selection. DPP16 row/bank and source-write
// masks constrain accumulation as well as destination updates.
int rj_internal_arith_v_min3_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status);
int rj_internal_arith_v_min3_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status);
int rj_internal_arith_v_max3_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status);
int rj_internal_arith_v_max3_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status);
int rj_internal_arith_v_med3_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status);
int rj_internal_arith_v_med3_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status);
int rj_internal_arith_v_min3_num_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status);
int rj_internal_arith_v_min3_num_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status);
int rj_internal_arith_v_med3_num_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status);
int rj_internal_arith_v_med3_num_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status);
int rj_internal_arith_v_minimum3_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status);
int rj_internal_arith_v_minimum3_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status);

int rj_internal_arith_v_min3_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);

int rj_internal_arith_v_max3_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);

int rj_internal_arith_v_minmax_f32_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_minmax_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_maxmin_f32_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_maxmin_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_med3_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);

// Wave64 three-input F32 min/max forms retain Wave32 operand ordering,
// modifiers, DPP routing, semantics and FP status contracts above.
int rj_internal_arith_v_min3_num_f32_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_max3_num_f32_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_max3_num_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_minmax_num_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_minmax_num_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_maxmin_num_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maxmin_num_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_minimum3_f32_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_maximum3_f32_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maximum3_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_minimummaximum_f32_w64(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_minimummaximum_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user);

int rj_internal_arith_v_maximumminimum_f32_w64(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maximumminimum_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user);

int rj_internal_arith_v_med3_num_f32_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_min3_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);

int rj_internal_arith_v_max3_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);

int rj_internal_arith_v_minmax_f32_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_minmax_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_maxmin_f32_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_maxmin_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_med3_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *trapsts);

// Three-input FP32 min/max: one VGPR per operand; supports all A/B/C ABS/NEG,
// OMOD and CLAMP, with the family semantics contract above. First select between A/B, then between
// that result and C; output modifiers apply only after both selections.
// MIN3/MAX3 repeat the same selection; MINMAX/MAXMIN apply opposite selections.
// Number/propagating variants follow the binary NaN classification rules above.
// Guest input flushing precedes selection; output denormals survive selection.
// RDNA4 OMOD applies independently of guest IEEE/output-denormal mode.
int rj_internal_arith_v_min3_num_f32_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_max3_num_f32_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_max3_num_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_minmax_num_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_minmax_num_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_maxmin_num_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maxmin_num_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_minimum3_f32_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_maximum3_f32_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maximum3_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_minimummaximum_f32_w32(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_minimummaximum_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user);

int rj_internal_arith_v_maximumminimum_f32_w32(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_maximumminimum_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user);

// FP32 median: one VGPR per operand; all A/B/C ABS/NEG, OMOD and CLAMP, with the family semantics
// contract above. Any NaN selects minimumNumber across all three inputs; otherwise select the
// median numeric value. Zero-sign ties are unspecified in loose semantics.
int rj_internal_arith_v_med3_num_f32_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user);

// RDNA3 FP64 MIN/MAX accept DX10_CLAMP_OFF, preserving a NaN result under CLAMP.
int rj_internal_arith_v_min_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_max_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_min_num_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_min_num_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_max_num_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_max_num_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_minimum_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_minimum_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_maximum_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_maximum_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_min_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_max_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts);

// FP64 min/max uses two VGPRs per operand, with A/B ABS/NEG, OMOD and CLAMP.
// Number variants prefer numeric operands over NaNs; minimum/maximum propagate
// NaNs. NaN payload/priority and the sign of zero are not guaranteed in loose semantics.
// The family semantics and the same FP64 alias/host-FP-state contract apply.
// FP64 min/max accept guest rounding for OMOD and guest input flushing;
// output flushing is ignored except
// through OMOD. RDNA4 number/propagating variants accept IEEE mode without effect.
// RDNA3 MIN/MAX return NaN for a signaling NaN in IEEE mode, otherwise prefer
// a lone number over NaN; OMOD is conditional, as in FP32.
int rj_internal_arith_v_min_num_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_min_num_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_max_num_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_max_num_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_minimum_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_minimum_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

int rj_internal_arith_v_maximum_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);
int rj_internal_arith_v_maximum_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

// gfx908 MAD MIX uses guest-controlled FP32 FMA before optional FP16 narrowing. Each operand is one
// VGPR. MIX_F16_A/B/C selects FP16, HIGH_A/B/C its half; otherwise the source is FP32. Half inputs
// are preserved; FP32 inputs and the FP32 intermediate follow common denormal/IEEE/rounding flags.
// Half outputs use FP_ROUND_INTERMEDIATE_F32_MASK for that intermediate and FP_ROUND_MASK plus
// FP16_OVFL for final narrowing, without half-output flushing. CLAMP acts between the two stages
// and accepts DX10_CLAMP_OFF. Half NaNs are quieted. ABS/NEG, selected-half preservation, overlap
// and EXEC are supported. Strict bit-exact semantics are unavailable. Loose may simplify roundings.
int rj_internal_arith_v_mad_mix_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_mad_mix_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_mad_mixlo_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_mad_mixlo_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_mad_mixhi_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_mad_mixhi_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

// Legacy FP32-intermediate mixed MAD fallback (gfx942 and gfx950 callers should use *_gfx942 and
// *_gfx950 below). Each operand occupies one VGPR, selected per source as FP32 or FP16. Retains an
// FP32 fused intermediate before optional guest-rounded half narrowing; CLAMP precedes narrowing.
// Denormal controls and FP32 guest rounding are unused. Low/high outputs preserve the other half.
// Strict semantics are unsupported. FP status is unused and left unchanged.
int rj_internal_arith_v_mad_mix_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mix_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixlo_f16_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixlo_f16_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixhi_f16_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixhi_f16_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

// MI300X (gfx942) and MI350X (gfx950) V_MAD_MIX_* / V_FMA_MIX_* match single-rounded fused mixed
// FMA across guest rounding, independent input/output and split F16/F32 input denormal flushing,
// IEEE=0/1 (preserving sNaN on FP32 output when IEEE=0 while quieting sNaN on FP16 output),
// DX10_CLAMP_OFF, and FP16_OVFL, without raising TRAPSTS. Loose retains the fast
// FP32-intermediate SIMD approximation; exact modes (including bit_exact_strict_with_fp_status,
// leaving trapsts unchanged) use the single-rounded exact model, while DPP flags are rejected.
int rj_internal_arith_v_mad_mix_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mix_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixlo_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixlo_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixhi_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixhi_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mix_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mix_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixlo_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixlo_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixhi_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_mad_mixhi_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

// Packed FP32 FMA uses two VGPRs per operand and independent whole-word selectors.
// RJ_INTERNAL_ARITH_PK_* flags select/negate each FP32 result's inputs and optionally clamp. Loose
// permits native arithmetic. bit_exact_strict and bit_exact_strict_with_fp_status are unsupported;
// FP status is unused.
int rj_internal_arith_v_pk_fma_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_fma_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_fma_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

// Packed FP32 ADD/MUL have the same paired layout and selectors as packed FMA, excluding C
// modifiers.
int rj_internal_arith_v_pk_add_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_add_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_add_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_mul_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_mul_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_mul_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_fma_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_fma_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_add_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_add_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_mul_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_mul_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);

// gfx1250 packed BF16: two halfword results per VGPR, packed source selectors, NEG and CLAMP.
// Nearest-even arithmetic preserves denormals; FP16_OVFL saturates finite-input overflow. Guest
// rounding/denormal controls are ignored. Strict modes are unsupported. Whole-register aliases and
// EXEC masking are supported; FP status is unused.
int rj_internal_arith_v_pk_fma_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_add_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);

int rj_internal_arith_v_pk_mul_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user);

// Packed BF16 numeric selection shares the packed arithmetic controls, ignoring
// FP16_OVFL. A numeric operand wins over a lone quiet or signaling NaN.
int rj_internal_arith_v_pk_min_num_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_max_num_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
// DIV_SCALE for gfx942, older CDNA/RDNA and gfx1250 Wave32. A equals B or C after NEG. OMOD/CLAMP
// are ignored; selected NaNs are quieted. Condition contains active bits only. Strict CDNA modes
// are unsupported.
int rj_internal_arith_v_div_scale_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint32_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c);

int rj_internal_arith_v_div_scale_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint64_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c);

int rj_internal_arith_v_div_scale_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint32_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c);

int rj_internal_arith_v_div_scale_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint64_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c);

// MI350X (gfx950) DIV_SCALE matches the non-gradual scale-down window, preserves source
// signaling NaNs regardless of MODE.IEEE, gates OMOD on !MODE.IEEE && FLUSH_OUTPUT_DENORMALS,
// clamps numeric results to [0, 1] under CLAMP (with MODE.DX10_CLAMP selecting whether NaN
// becomes +0.0 or is preserved), and raises no architectural TRAPSTS across all guest MODE
// presets, accepting both bit_exact_strict and bit_exact_strict_with_fp_status.
int rj_internal_arith_v_div_scale_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint32_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c);
int rj_internal_arith_v_div_scale_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint64_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c);
int rj_internal_arith_v_div_scale_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint32_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c);
int rj_internal_arith_v_div_scale_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint64_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c);

// Inherited CDNA fused multiply-add with conditional division scaling.
// gfx942 and gfx1250 (Wave32) retain inherited gradual core rounding before OMOD and NaN
// quieting; gfx950 uses dedicated MI350X-calibrated entry points below. The _gfx10 entries
// (gfx1010/gfx1030) use the _gfx942 model for Loose, and the unsuffixed RDNA3 entries, including
// their FP status rules, in every bit-exact mode.
int rj_internal_arith_v_div_fmas_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t condition,
                                               uint32_t *fp_status);

int rj_internal_arith_v_div_fmas_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t condition,
                                                uint32_t *fp_status);

int rj_internal_arith_v_div_fmas_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint64_t condition,
                                               uint32_t *fp_status);

int rj_internal_arith_v_div_fmas_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint64_t condition,
                                                uint32_t *fp_status);

int rj_internal_arith_v_div_fmas_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t condition,
                                                 uint32_t *fp_status);

int rj_internal_arith_v_div_fmas_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t condition,
                                               uint32_t *fp_status);

int rj_internal_arith_v_div_fmas_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t condition,
                                                uint32_t *fp_status);

int rj_internal_arith_v_div_fmas_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint64_t condition,
                                               uint32_t *fp_status);

int rj_internal_arith_v_div_fmas_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint64_t condition,
                                                uint32_t *fp_status);

int rj_internal_arith_v_div_fmas_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t condition,
                                                 uint32_t *fp_status);

// MI350X (gfx950) DIV_FMAS: bit_exact_strict and bit_exact_strict_with_fp_status match MI350X
// Wave 3A and RTZ boundary captures across VCC=0/1, preserving subnormal inputs and IEEE-gated
// signaling NaNs, and testing tininess after guest rounding at normal precision.
// bit_exact_strict_with_fp_status accepts RNE and RTZ with preserved input and output denormals and
// CLAMP/OMOD clear (accumulating TRAPSTS when RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF is set and
// leaving trapsts unchanged when DX10_CLAMP is set); FLUSH_INPUT_DENORMALS, FLUSH_OUTPUT_DENORMALS,
// ROUND_UP/ROUND_DOWN, CLAMP, and inactive OMOD return UNSUPPORTED_FP_STATUS in
// bit_exact_strict_with_fp_status, and effective OMOD scaling returns UNSUPPORTED_SEMANTICS in
// bit_exact_strict and bit_exact_strict_with_fp_status.
int rj_internal_arith_v_div_fmas_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t condition,
                                                uint32_t *trapsts);
int rj_internal_arith_v_div_fmas_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint64_t condition,
                                                uint32_t *trapsts);
int rj_internal_arith_v_div_fmas_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t condition,
                                                uint32_t *trapsts);
int rj_internal_arith_v_div_fmas_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint64_t condition,
                                                uint32_t *trapsts);

// CDNA FP64 FMA variants: every vector operand occupies two VGPRs (low/high). FMAC reads D as the
// accumulator and accepts A/B ABS/NEG, OMOD and CLAMP. FMAMK computes A*literal+B; FMAAK computes
// A*B+literal. Literals are raw FP64 encodings and accept no instruction modifiers. Aliasing and
// guest rounding follow FMA_F64. Gfx1250 remains Loose-only pending hardware captures.
int rj_internal_arith_v_fmac_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *state);
int rj_internal_arith_v_fmac_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *state);
int rj_internal_arith_v_fmac_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *state);
int rj_internal_arith_v_fmac_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *state);
int rj_internal_arith_v_fmac_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *state);
int rj_internal_arith_v_fmamk_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint64_t literal,
                                              const uint32_t *const *b, uint32_t *state);
int rj_internal_arith_v_fmaak_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint64_t literal, uint32_t *state);

// Loose may use native NaNs. MUL and the gfx942/gfx950 FMA/FMAC use exponent-step OMOD: a normal
// result that DIV:2 makes tiny before rounding becomes a zero of its own sign, and a zero or
// subnormal result becomes +0. gfx1250 FMA/FMAC flush the rounded core, round OMOD, then
// canonicalize tiny scaled results. gfx942 and gfx950 support bit-exact without FP status; gfx1250
// remains Loose-only.
int rj_internal_arith_v_mul_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_mul_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_mul_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user);
int rj_internal_arith_v_mul_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_mul_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_mul_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_fma_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_fma_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c,
                                            [[maybe_unused]] uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_fma_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_fma_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c,
                                            [[maybe_unused]] uint32_t *excp_flag_user);
// CDNA reciprocal/root arithmetic for gfx942 and Wave32-only gfx1250 inherits
// Rocjitsu's host-double model; bit_exact_strict and bit_exact_strict_with_fp_status are
// unsupported (gfx950 uses dedicated _gfx950 entry points below). All honor guest input flushing;
// RCP also honors output flushing. Root cores preserve output denormals. NaNs retain sign/payload:
// gfx942 preserves signaling inputs with IEEE clear; IEEE set and gfx1250 quiet them. Output
// modifiers apply afterward. MODE still controls OMOD gating. Active OMOD scales in the default
// host rounding mode, then flushes subnormal/zero results to +0. All variants consume and produce
// two VGPRs. FP status is unchanged.
int rj_internal_arith_v_rcp_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rsq_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_sqrt_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);

// Effective OMOD scaling rejects bit_exact_strict; bit_exact_strict_with_fp_status returns
// UNSUPPORTED_FP_STATUS.
int rj_internal_arith_v_rcp_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);

// CDNA FP64 ADD retains MUL's exponent-step OMOD. In bit-exact modes the _gfx942 and _gfx950
// entries keep signaling NaNs with IEEE clear and quiet them with IEEE set; Loose may use native
// NaNs. _gfx1250 always quiets them.
// gfx942 and gfx950 support bit-exact without FP status; gfx1250 remains Loose-only.
int rj_internal_arith_v_add_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_add_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_add_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user);
int rj_internal_arith_v_add_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_add_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_add_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user);
// Inherited CDNA legacy MIN/MAX (gfx908 and gfx90a callers) select B when both
// sources are NaN, except that IEEE mode prioritizes and quiets signaling NaNs in
// source order. gfx942 and gfx950 callers use the unsuffixed entries instead: MI300A
// and MI350X select A for two NaNs under the same IEEE signaling-NaN rule. Other controls
// match the unsuffixed legacy selection APIs. FP status reporting is unsupported; the
// unsuffixed entries report RDNA status, so CDNA callers reject that mode themselves.
int rj_internal_arith_v_min_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_min_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_max_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_max_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_min_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_min_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_max_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_max_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

// Inherited CDNA ternary selection (_gfx942; gfx908 and gfx90a) uses second-NaN priority and
// equates signed zeros when MED3 matches the largest source. CDNA3 and CDNA4 call _gfx950,
// which uses first-NaN priority and orders -0.0 < +0.0 in MED3, calibrated against MI300A and
// MI350X. Other controls follow the binary selections.
int rj_internal_arith_v_min3_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_min3_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_max3_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_max3_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_med3_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_med3_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_min3_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_min3_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_max3_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_max3_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_med3_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_med3_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
// CDNA4 propagating ternary selection ignores OMOD in every MODE and applies CLAMP with the DX10
// clamp policy, as MI350X does. FP status reporting is currently unsupported.
int rj_internal_arith_v_minimum3_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_minimum3_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_maximum3_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_maximum3_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_min3_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_min3_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_max3_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_max3_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_med3_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_med3_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);

int rj_internal_arith_v_min3_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_min3_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_max3_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_max3_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_med3_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);
int rj_internal_arith_v_med3_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts);

// Inherited CDNA legacy FP16 selection (_gfx942) prefers B when both operands are NaNs;
// _gfx950 prefers A (MI300X and MI350X captures). gfx950, and gfx942 unpacked MIN/MAX, call
// _gfx950; gfx942 packed MIN/MAX keep _gfx942. Ordinary forms select source/destination
// halves; packed forms select both halves.
int rj_internal_arith_v_min_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_min_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_max_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_max_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_pk_min_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_min_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_max_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_max_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);

int rj_internal_arith_v_min_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_min_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_max_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_max_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_pk_min_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_min_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_max_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_max_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);

// Packed ternary selection: independent halfword selectors and sign modifiers. Numeric forms
// preserve selected denormals. CLAMP uses DX10_CLAMP_OFF. FP status is unsupported.
int rj_internal_arith_v_pk_minimum3_f16_w32(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *fp_status);
int rj_internal_arith_v_pk_minimum3_f16_w64(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *fp_status);
int rj_internal_arith_v_pk_maximum3_f16_w32(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *fp_status);
int rj_internal_arith_v_pk_maximum3_f16_w64(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *fp_status);
int rj_internal_arith_v_pk_minimum3_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_minimum3_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_maximum3_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_maximum3_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_min3_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *fp_status);
int rj_internal_arith_v_pk_min3_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *fp_status);
int rj_internal_arith_v_pk_max3_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *fp_status);
int rj_internal_arith_v_pk_max3_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *fp_status);

// bit_exact_strict rejects selected NaN inputs without changing the destination pending
// qualification.
int rj_internal_arith_v_pk_minimum_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_minimum_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_maximum_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_maximum_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user);

// GFX10 supports guest rounding/denormal controls, FP16 overflow, ABS/NEG, OMOD/CLAMP,
// original DPP inputs, and aliased destination registers. The operands
// occupy low halves of one VGPR each; the upper destination half is preserved.
// Loose and bit_exact_best_effort retain the chip's numeric behavior without reporting.
// Both exact modes use the measured RDNA half arithmetic. Encoded high-half selectors
// are invalid on GFX10. Active strict-with-status calls require storage.
int rj_internal_arith_v_add_f16_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_add_f16_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_add_f16_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_add_f16_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);

// gfx908/gfx942 ordinary forms also accept RJ_INTERNAL_ARITH_ALU_SDWA to scale before rounding,
// retaining the inherited SDWA order. Other forms retain ordinary OMOD ordering. Loose uses the
// shared approximation; bit_exact_strict and bit_exact_strict_with_fp_status are unsupported.
// Operands are one VGPR each; EXEC and selected destination halves are preserved. gfx908 and
// gfx1250 status pointers are unused.
int rj_internal_arith_v_add_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_add_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
// Supply valid trapsts storage in that mode; Loose/bit_exact_best_effort do not access it.
int rj_internal_arith_v_add_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_add_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
// Packed forms retain the same numerical policy without FP status reporting.
int rj_internal_arith_v_pk_mul_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_mul_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_mul_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);
int rj_internal_arith_v_pk_mul_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);

// gfx942 packed FP16 ADD shares arithmetic, but not gfx1100 exact qualification. Bit_exact_strict
// and bit_exact_strict_with_fp_status are unsupported.
int rj_internal_arith_v_pk_add_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_add_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);

int rj_internal_arith_v_add_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_add_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_pk_add_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_add_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_mul_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);
int rj_internal_arith_v_pk_mul_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts);

// gfx1250 F16 ADD/SUB/SUBREV share the gfx12 numeric model; strict exact is unsupported pending
// gfx1250 captures.
int rj_internal_arith_v_add_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_add_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_sub_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_sub_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_subrev_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);
int rj_internal_arith_v_subrev_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);

// RDNA2 exact modes share the qualified GFX10 low-half arithmetic.
// The generic gfx10 aliases retain their existing Loose and BestEffort controls.
int rj_internal_arith_v_add_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_add_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);

// gfx1250 ordinary MUL rounds to FP16 before output tininess checks.
int rj_internal_arith_v_mul_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);

// GFX10 LDEXP_F16 accepts DPP8/DPP16 on the original source and EXEC. RJ_INTERNAL_ARITH_ALU_SDWA
// selects the GFX10 format after operand extraction, before destination byte placement.
// Semantics and FP status selection follow the _gfx10 FP32 LDEXP entries below.
int rj_internal_arith_v_ldexp_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);

// CDNA LDEXP retains inherited NaN quieting with IEEE clear. Bit_exact_strict and
// bit_exact_strict_with_fp_status are unsupported.
int rj_internal_arith_v_ldexp_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
int rj_internal_arith_v_ldexp_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
// CDNA unary FP64 rounding (TRUNC, CEIL, RNDNE, FLOOR, FRACT, FREXP_MANT). The _gfx942 and _gfx950
// entries keep signaling NaNs with IEEE clear and quiet them with IEEE set, like gfx11; the _gfx908
// entries below always quiet them. gfx942 and gfx950 support bit-exact without FP status.
int rj_internal_arith_v_trunc_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_trunc_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_trunc_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_trunc_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ceil_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ceil_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ceil_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ceil_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_rndne_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_rndne_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_rndne_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_rndne_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_floor_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_floor_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_floor_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_floor_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_fract_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_fract_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_fract_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_fract_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts);

// _gfx942 LDEXP retains unconditional NaN quieting, guest rounding and older OMOD/DX10 policy; it
// serves gfx908/gfx90a/gfx942. Explicit exact modes remain unqualified.
// _gfx10 FP16/FP32/FP64 LDEXP (gfx1010/gfx1030) use the _gfx942 model for Loose, and the
// unsuffixed RDNA3 entries, including their FP status rules, in every bit-exact mode.
// One VGPR holds the signed integer exponent, with no source modifiers on it.
int rj_internal_arith_v_ldexp_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ldexp_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ldexp_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ldexp_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts);

int rj_internal_arith_v_ldexp_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ldexp_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ldexp_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ldexp_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ldexp_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts);
int rj_internal_arith_v_ldexp_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts);

// Gfx1250 FP32 ADD, SUB, SUBREV and MUL do not produce FP status. Strict numeric and FP-status
// modes remain unqualified. Other arithmetic/modifier and overlap contracts match the
// corresponding gfx12 forms.
int rj_internal_arith_v_add_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_add_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_sub_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_sub_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_subrev_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);
int rj_internal_arith_v_subrev_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);

int rj_internal_arith_v_mul_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_mul_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);

// Gfx1250 FP32 selection shares numeric rules with the unsuffixed instructions. Explicit
// bit_exact_strict_with_fp_status is unsupported.
int rj_internal_arith_v_min_num_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);
int rj_internal_arith_v_min_num_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);
int rj_internal_arith_v_max_num_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);
int rj_internal_arith_v_max_num_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);
int rj_internal_arith_v_minimum_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);
int rj_internal_arith_v_minimum_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);
int rj_internal_arith_v_maximum_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);
int rj_internal_arith_v_maximum_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

// Legacy-target FP64 integral rounding always quiets NaNs and preserves guest OMOD/CLAMP policy.
// Bit_exact_strict and bit_exact_strict_with_fp_status are unqualified. FP status is not produced.
int rj_internal_arith_v_trunc_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_ceil_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_rndne_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_floor_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_trunc_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_ceil_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_rndne_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_floor_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

// Loose _gfx10 FRACT uses the _gfx908 model. Every bit-exact mode uses the RDNA3 entry: with an
// active lane, mode 3 requires trapsts (null returns RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS) and
// reports INVALID for +infinity with RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF.
int rj_internal_arith_v_fract_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_fract_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);

// Legacy FRACT preserves inherited NaN quieting and guest rounding/denormal/output controls. Both
// strict modes return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS. No FP status is produced.
int rj_internal_arith_v_fract_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_fract_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

// Legacy mantissa extraction preserves zeros/infinities and always quiets NaNs.
// Guest output controls apply; newly inherited targets remain unqualified for strict semantics.
// FP status is not produced.
int rj_internal_arith_v_frexp_mant_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_mant_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);

// RDNA1-3.5 ordinary FP32 binary arithmetic. Explicit strict-with-status reports sticky
// causes. Encoded CLAMP, encoded OMOD and active DX10_CLAMP suppress causes on these targets.
// ADD/SUB/SUBREV/MUL DPP8 and DPP16 use the original EXEC for source routing and report only
// qualifying destinations. SDWA and routed SUB/SUBREV retain the inherited policy.
int rj_internal_arith_v_add_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_add_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_sub_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_sub_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_subrev_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
int rj_internal_arith_v_subrev_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
int rj_internal_arith_v_mul_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_mul_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);

// gfx908 ADD/MUL: one VGPR per source and destination; inputs may alias D. FP status is
// unsupported. Wave-sized batches share the same model; the gfx908 VM uses its native Wave64 form.
// Inactive lanes are preserved.
int rj_internal_arith_v_add_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_add_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_mul_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);
int rj_internal_arith_v_mul_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

// Older native FP64 math inherits host-double evaluation with raw subnormal inputs/results. Source
// NaNs retain their payload; IEEE mode quiets signaling NaNs, otherwise they pass through
// unchanged. MODE gates OMOD/CLAMP. Loose share the model; strict numeric/reporting modes are
// unsupported.
int rj_internal_arith_v_rcp_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_rsq_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_sqrt_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_rcp_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_rsq_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_sqrt_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);

// gfx1250 reuses GFX12 FMA numerics without FP status: the status pointer is never accessed,
// bit_exact_strict returns UNSUPPORTED_SEMANTICS and bit_exact_strict_with_fp_status returns
// UNSUPPORTED_FP_STATUS, both before any destination write.
int rj_internal_arith_v_fma_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fmac_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user);
int rj_internal_arith_v_fmac_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user);
int rj_internal_arith_v_fmamk_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t literal,
                                              const uint32_t *const *b, uint32_t *excp_flag_user);
int rj_internal_arith_v_fmamk_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t literal,
                                              const uint32_t *const *b, uint32_t *excp_flag_user);
int rj_internal_arith_v_fmaak_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t literal, uint32_t *excp_flag_user);
int rj_internal_arith_v_fmaak_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t literal, uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_fma_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_fma_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_fmac_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_fmac_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *excp_flag_user);

// Ordinary RDNA FP16 arithmetic and packed selection of arithmetic operands.
// _gfx11 is the gfx1010/gfx1036/gfx1100 pre-gfx12 model; gfx115x uses gfx1100
// as its VALU proxy. _gfx1201 uses independent RDNA4 MODE. Unpacked arithmetic accepts
// native DPP8/DPP16; GFX10 binary SDWA accepts selected operands, including raw OMOD and CLAMP.
// Packed VOP3P arithmetic excludes DPP.
int rj_internal_arith_v_add_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_add_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_add_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_add_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_sub_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_sub_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_sub_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_subrev_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
int rj_internal_arith_v_subrev_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);
int rj_internal_arith_v_subrev_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);
int rj_internal_arith_v_mul_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts);
int rj_internal_arith_v_mul_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_mul_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_fma_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_fma_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_fma_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_add_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
int rj_internal_arith_v_pk_add_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
int rj_internal_arith_v_pk_add_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_add_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_mul_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
int rj_internal_arith_v_pk_mul_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts);
int rj_internal_arith_v_pk_mul_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_mul_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);
// Ordinary VOP2 FMAC reads both packed halves of old D. This encoding has no modifiers.
// GFX10 compact packed FMAC routes both A halves through DPP. The encoded NEG bits
// negate the low components, and the ABS bits negate the high components.
int rj_internal_arith_v_pk_fmac_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_pk_fmac_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, uint32_t *trapsts);

// Compact GFX11/GFX12 packed FMAC routes the high half of A through DPP8/DPP16. The low half
// comes from each participating destination lane. Extension NEG_A/B and ABS_A/B negate the
// respective low and high components; the other source and accumulator are unpermuted.
int rj_internal_arith_v_pk_fmac_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_pk_fmac_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b, uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_fmac_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_pk_fmac_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b, uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_fma_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_fma_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_pk_fma_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_pk_fma_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user);

#ifdef __cplusplus
} // extern "C"
#endif

#endif
