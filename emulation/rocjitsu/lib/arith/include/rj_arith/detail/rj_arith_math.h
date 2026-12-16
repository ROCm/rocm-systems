// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// IWYU pragma: private, include "rj_arith/rj_arith.h"

#ifndef RJ_ARITH_MATH_H_
#define RJ_ARITH_MATH_H_

#include "rj_arith_common.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Older CDNA1/CDNA2 (gfx908/gfx90a) legacy EXP/LOG encodings retain the inherited loose-only
// ordinary CDNA EXP/LOG model pending dedicated captures.
int rj_internal_arith_v_exp_legacy_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_legacy_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_legacy_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_legacy_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);

// CDNA3 (gfx942) and CDNA4 (gfx950) retired the graphics legacy EXP/LOG SFU polynomial (verified
// across MI300X and MI350X captures): finite and +-Inf inputs return signed zero; NaNs quiet when
// RJ_INTERNAL_ARITH_FP_IEEE_MODE is set (or clamp to +0.0 under CLAMP with DX10_CLAMP enabled);
// active OMOD
// (!RJ_INTERNAL_ARITH_FP_IEEE_MODE) or CLAMP clears -0.0 to +0.0; and
// bit_exact_strict_with_fp_status accumulates INVALID (0x01) on sNaN when
// RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF is set and neither CLAMP nor active OMOD applies (synthetic
// DPP returns UNSUPPORTED_FP_STATUS in mode 3, and _gfx950 rejects uncaptured DPP16 row_newbcast
// controls 0x150..0x15f with UNSUPPORTED_SEMANTICS in mode 2).
int rj_internal_arith_v_exp_legacy_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_legacy_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_legacy_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_legacy_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_legacy_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_legacy_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_legacy_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_legacy_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);

// CDNA TRIG_PREOP: A/D each span two VGPRs; B is one selector VGPR (low five bits). gfx942/gfx950
// gate OMOD on output flushing and !IEEE; gfx1250 always applies it. With no OMOD, tiny pieces
// remain even under guest output flushing. ABS_A/NEG_A are accepted but cannot change A's exponent.
// CLAMP caps results at one. Loose shares this integer model; bit_exact_strict and
// bit_exact_strict_with_fp_status are unsupported, FP status unused. Inputs may alias destinations.
// Errors/inactive lanes preserve outputs; zero EXEC permits nulls.
int rj_internal_arith_v_trig_preop_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b, uint32_t *state);
int rj_internal_arith_v_trig_preop_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b, uint32_t *state);
// MI350X (gfx950) TRIG_PREOP: uses the 1184-bit hardware table and output-flush/OMOD rules,
// calibrated against MI350X captures in bit_exact_strict, and
// bit_exact_strict_with_fp_status (leaving state unchanged, as MI350X V_TRIG_PREOP_F64 never
// raises TRAPSTS).
int rj_internal_arith_v_trig_preop_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b, uint32_t *state);
int rj_internal_arith_v_trig_preop_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b, uint32_t *state);
int rj_internal_arith_v_trig_preop_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b, uint32_t *state);

// gfx1250 Wave32 BF16 math: one VGPR per operand, selected by HIGH_A/HIGH_D. Supports ABS_A,
// NEG_A, OMOD and CLAMP; other destination bits are preserved. Guest rounding/flush/IEEE and
// FP16_OVFL controls are accepted but do not change these inherited policies. Loose may use native
// FP32 arithmetic and polynomials before the same BF16 packing. bit_exact_strict and
// bit_exact_strict_with_fp_status are unsupported. FP status is unused; errors and inactive lanes
// leave all output storage unchanged. Operands may overlap; zero EXEC permits null operand
// pointers.
int rj_internal_arith_v_rcp_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rsq_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_sqrt_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_exp_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_log_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_sin_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_cos_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_tanh_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 Wave32 TANH, one VGPR per operand. Supports ABS_A, NEG_A, OMOD and CLAMP; F16
// additionally supports HIGH_A/HIGH_D and preserves the other half. The bounded result cannot
// overflow under OMOD; guest rounding/denormal/IEEE settings do not change this inherited policy.
// Loose can use a vector approximation. bit_exact_strict and bit_exact_strict_with_fp_status are
// unsupported; FP status is unused. Operands may alias. Errors/inactive lanes preserve storage;
// zero EXEC permits null operands.
int rj_internal_arith_v_tanh_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_tanh_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);

// Reciprocal with sticky integer divide-by-zero status. Supports ABS_A, NEG_A,
// OMOD and CLAMP. Input/output subnormals always flush, independently of guest
// flush flags. RDNA3 OMOD applies only when RJ_INTERNAL_ARITH_FP_IEEE_MODE is clear,
// whatever the guest flush flags; RDNA4 OMOD applies independently.
// Each evaluated zero or subnormal input raises INT_DIV0. CLAMP suppresses the cause.
// GFX10/11 additionally suppress it with DX10_CLAMP enabled or nonzero encoded OMOD,
// even if IEEE disables numeric scaling. With a DPP16 identity permutation, a row/bank-
// masked lane leaves its destination unchanged and contributes no INT_DIV0.
// Unreadable DPP16 sources suppress evaluation unless BOUND_CTRL supplies zero.
// Modes 0..2 leave status untouched. Mode 3 ORs causes into the original
// status word, including when it aliases an operand. Validation precedes all writes.
// GFX10 also accepts SDWA output modifiers with a fixed-rounding reciprocal core.
int rj_internal_arith_v_rcp_iflag_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_iflag_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_iflag_f32_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_iflag_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

// Wave64 retains the same numerical and FP-status accumulation behavior,
// with four independent DPP rows. Status is committed after all VGPR writes.
int rj_internal_arith_v_rcp_iflag_f32_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_iflag_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

// Trigonometric range-reduction table lookup. A is an FP64 VGPR pair, B is
// one integer VGPR (only its low five bits select the segment), and D is an
// FP64 VGPR pair. Only A's encoded exponent affects the lookup, including
// for infinities and NaNs. ABS_A/NEG_A are accepted and have no effect.
// Supports OMOD and CLAMP. Both architectures use the captured 1184-bit table, and OMOD flushes
// tiny results before and after scaling. RDNA3 disables OMOD when output denormals are preserved
// or IEEE mode is set. All three guest FP flags are accepted; output flushing applies even without
// OMOD. Input flushing does not affect the exponent lookup. APIs without _gfx12 use TRAPSTS; _gfx12
// uses EXCP_FLAG_USER. The RDNA lookup preserves all exception bits in every semantics mode.
// The optional status word is never accessed. Supports loose and bit-exact semantics. If
// destination VGPRs alias, the high word is written last.
int rj_internal_arith_v_trig_preop_f64_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_trig_preop_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *excp_flag_user);

// Wave64 retains the same operand layout, modifiers and numerical contract.
int rj_internal_arith_v_trig_preop_f64_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_trig_preop_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *excp_flag_user);

// FP32 sine/cosine of inputs measured in turns: sin(2*pi*A), cos(2*pi*A).
// Supports ABS_A, NEG_A, OMOD, CLAMP and DPP8/DPP16. bit-exact semantics
// use rocjitsu's RDNA3/4 integer model. Guest input/output denormal flushing
// applies before output scaling. RDNA3 quiets NaNs only with IEEE mode enabled;
// IEEE disables RDNA3 OMOD; SIN additionally disables it when output denormals are preserved.
// RDNA3 OMOD flushes tiny inputs before scaling, and halving a normal result
// into the subnormal range produces signed zero. RDNA4 flushes tiny results
// before and after RNE output scaling; SIN div:2 retains the sign of a newly
// underflowing result, while other flushed results become +0. CLAMP models
// DX10_CLAMP=1 by default; RDNA3 accepts RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF to preserve
// NaNs through CLAMP. All three guest FP flags are accepted.
// Exact arithmetic never changes host FP controls. Loose SIMD arithmetic requires
// host nearest-even with denormals preserved; it never changes host controls.
// APIs without _gfx12 take RDNA3 trapsts; _gfx12 takes excp_flag_user.
// bit_exact_strict_with_fp_status reports active-lane causes and requires status storage. CLAMP
// suppresses all causes. On GFX10/11 so do DX10 and encoded OMOD. On GFX12 OMOD suppresses the
// result causes, preserving INVALID and INPUT_DENORM.
int rj_internal_arith_v_sin_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);

int rj_internal_arith_v_sin_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_cos_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);

int rj_internal_arith_v_cos_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

// Wave64 retains the same contract, with four independent DPP rows.
int rj_internal_arith_v_sin_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);

int rj_internal_arith_v_sin_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_cos_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);

int rj_internal_arith_v_cos_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

// FP16 sine/cosine of inputs measured in turns. Supports ABS_A, NEG_A, OMOD,
// CLAMP, HIGH_A/D and DPP8/DPP16; preserves the unselected D half. Both
// architectures share rocjitsu's integer trig model and RNE half rounding.
// Guest input flushing precedes evaluation; rounded-output flushing precedes
// OMOD. RDNA3 disables OMOD when output denormals are preserved or IEEE is set,
// and quiets NaNs only in IEEE mode. RDNA4 quiets NaNs and honors OMOD regardless
// of those settings. Active OMOD flushes already-tiny results to +0; halving
// a normal result into the subnormal range retains its sign when flushing. CLAMP models
// DX10_CLAMP=1 by default; RDNA3 accepts RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF to preserve NaNs
// through CLAMP. All three guest FP flags are accepted; FP16_OVFL has no effect on these bounded
// results. Exact semantics preserve host FP state. Loose SIMD requires host nearest-even with
// denormals enabled. APIs without _gfx12 take RDNA3 trapsts; _gfx12 takes excp_flag_user.
// bit_exact_strict_with_fp_status reports active-lane causes and requires status storage. CLAMP
// suppresses all causes. On GFX10/11 so do DX10 and encoded OMOD. On GFX12 OMOD suppresses the
// result causes, preserving INVALID and INPUT_DENORM.
// Storage is required for nonempty EXEC, even when DPP suppresses all writes.
int rj_internal_arith_v_sin_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);

int rj_internal_arith_v_sin_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cos_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);

int rj_internal_arith_v_cos_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

// Wave64 retains the same contract, with four independent DPP rows.
int rj_internal_arith_v_sin_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);

int rj_internal_arith_v_sin_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cos_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);

int rj_internal_arith_v_cos_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

// RDNA FRACT accepts ordinary encodings and DPP8/DPP16. Routed sources and the
// filtered destination mask govern both results and causes. Pre-gfx12 DX10_CLAMP
// and encoded OMOD mute causes.
// Gfx1201 OMOD suppresses result UNDERFLOW and INEXACT; both profiles mute on CLAMP.
// gfx10 also accepts SDWA on a preselected source. The VM handles destination
// placement. Its operands have no true16 high-source or high-destination fields.
int rj_internal_arith_v_fract_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            uint32_t *trapsts);
int rj_internal_arith_v_fract_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            uint32_t *trapsts);
int rj_internal_arith_v_fract_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            uint32_t *trapsts);
int rj_internal_arith_v_fract_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            uint32_t *trapsts);

int rj_internal_arith_v_fract_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            uint32_t *trapsts);
int rj_internal_arith_v_fract_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              uint32_t *excp_flag_user);
int rj_internal_arith_v_fract_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            uint32_t *trapsts);
int rj_internal_arith_v_fract_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              uint32_t *excp_flag_user);
int rj_internal_arith_v_fract_f32_w32_gfx11(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            uint32_t *trapsts);
int rj_internal_arith_v_fract_f32_w32_gfx1201(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              uint32_t *excp_flag_user);
int rj_internal_arith_v_fract_f32_w64_gfx11(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            uint32_t *trapsts);
int rj_internal_arith_v_fract_f32_w64_gfx1201(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              uint32_t *excp_flag_user);

// FP32 fractional part: x - floor(x), capped below one before OMOD/CLAMP. Supports A ABS/NEG, OMOD,
// CLAMP and guest input/output flushing. One numeric model serves Loose and bit-exact semantics.
// One VGPR per operand; infinite inputs produce NaN. RDNA3 ignores OMOD with IEEE mode or preserved
// output denormals; RDNA4 does not. FRACT never reports FP status: bit_exact_strict_with_fp_status
// returns RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS.
int rj_internal_arith_v_fract_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
// Retain the CDNA5 arithmetic and status contract.
int rj_internal_arith_v_fract_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// Binary-significand extraction: finite nonzero inputs produce magnitude in
// [0.5,1); zeros and infinities pass through before output modifiers. FP32
// quiets signaling NaNs in exact semantics on gfx12; gfx11 quiets only with IEEE set.
// Guest input flushing is supported.
// Supports A ABS/NEG, OMOD and CLAMP. FP32 uses one VGPR per operand; FP64 uses
// low/high VGPR pairs and the FP64 alias contract. Both widths support Loose and
// bit-exact numeric semantics. The gfx1201 and gfx1100
// captures match the FP64 model. RDNA3 FP32 suppresses OMOD when IEEE mode is enabled or
// output denormals are preserved. RDNA4 scales independently.
// Reporting RDNA entries: FP32 _gfx10/_gfx11/_gfx12 and FP64 unsuffixed (gfx11),
// _gfx10 and _gfx12. They raise INVALID for infinity and signaling NaNs and
// INPUT_DENORM for a subnormal unless input denormals are flushed. Mode 3 requires
// status storage when EXEC is nonzero. CLAMP suppresses them; GFX10/11 also suppress
// them under OMOD or with DX10_CLAMP set (RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF clear).
// Numeric-only entries: unsuffixed FP32, CDNA (_gfx908/_gfx942/_gfx950) and _gfx1250.
// They reject mode 3. FP16/FP32/FP64 _gfx10 use the inherited gfx908 model only in Loose.
int rj_internal_arith_v_frexp_mant_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 uint32_t *status);
int rj_internal_arith_v_frexp_mant_f32_w32_gfx11(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 uint32_t *status);
int rj_internal_arith_v_frexp_mant_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 uint32_t *status);
int rj_internal_arith_v_frexp_mant_f32_w64_gfx11(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 uint32_t *status);
int rj_internal_arith_v_frexp_mant_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_frexp_mant_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_frexp_mant_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user);

// Wave64 F32 unary forms retain Wave32 modifiers, DPP routing,
// numerical behavior, destination preservation and FP status contracts.
int rj_internal_arith_v_trunc_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_trunc_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_trunc_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_ceil_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);
int rj_internal_arith_v_ceil_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_ceil_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rndne_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rndne_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_floor_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_floor_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_sqrt_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rcp_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_rcp_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rsq_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_rsq_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_exp_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_exp_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_log_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_log_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_fract_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
// Retain the CDNA5 arithmetic and status contract.
int rj_internal_arith_v_fract_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user);

// Unary FP16: one independently selected half per A/D VGPR; supports ABS_A, NEG_A, HIGH_A/D, OMOD,
// CLAMP and RJ_INTERNAL_ARITH_FP16_OVFL. Preserves the unselected D half and inactive lanes;
// whole-register A/D aliasing is allowed. EXP/LOG use base two, RNDNE rounds ties to even, and
// FRACT is capped below one. TRANS overflow ignores ROUND (FP16_OVFL still saturates). Loose may
// ignore ROUND and keep FP32 intermediates until final half conversion; CPU paths may therefore
// differ in intermediate overflow and saturation before OMOD. Fixed-rounding integral instructions
// retain their named rounding rule for the core operation. Supports DPP8/DPP16 on A. Loose
// semantics require host nearest-even arithmetic with denormals enabled. All forms support exact
// results, including the Radeon FRACT entry points. EXP/LOG use rocjitsu's FP64 libm model with
// integer narrowing and explicit NaN policy; no host controls are changed. All forms accept guest
// input/output-denormal flags and IEEE. EXP/LOG flush rounded half results before OMOD when output
// flushing is requested. APIs without _gfx12 select RDNA3: OMOD is disabled when IEEE is set or
// output denormals are preserved. RDNA4 OMOD is independent of these modes. Exact RDNA3 unary
// operations retain signaling NaNs unless IEEE is set; RDNA4 quiets them. FP16_OVFL saturates
// zero-input RCP/RSQ infinities.
// FP status: RCP, RSQ, SQRT, EXP and LOG (and SIN/COS above), in their RDNA3, _gfx10 and _gfx12
// forms, report causes in bit_exact_strict_with_fp_status, which requires status storage. See the
// SQRT_F16 note below. The _gfx12 FRACT API reports active-lane causes; the RDNA3 FRACT API never
// reports. TRUNC/CEIL/RNDNE/FLOOR (unsuffixed for RDNA3, _gfx12) and FREXP_MANT (unsuffixed,
// _gfx10, _gfx12) also report: rounding raises INVALID for a signaling NaN and INPUT_DENORM for a
// subnormal unless input denormals are flushed; FREXP_MANT also raises INVALID for infinity. Mode
// 3 requires status storage when EXEC is nonzero. CLAMP suppresses these causes; RDNA3 also
// suppresses them under OMOD or with DX10_CLAMP set. The _gfx1250 entries are numeric-only: mode 3
// returns RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS. Loose paths leave FP status unchanged.
// RDNA3 accepts RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF to preserve arithmetic NaNs through CLAMP,
// after the operation's quieting policy. By default CLAMP maps them to +0. RDNA4 rejects this flag
// and always clamps NaNs to +0.
int rj_internal_arith_v_trunc_f16_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_trunc_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_trunc_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_ceil_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);

int rj_internal_arith_v_ceil_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_ceil_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rndne_f16_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_rndne_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rndne_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_floor_f16_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_floor_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_floor_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// RDNA SQRT_F16 reports in bit_exact_strict_with_fp_status, which requires
// status storage. Encoded CLAMP suppresses all causes.
// GFX10/11 also suppress all causes under DX10 or encoded OMOD; GFX12 OMOD
// suppresses INEXACT. Numerical OMOD follows the architecture's own MODE rules.
int rj_internal_arith_v_sqrt_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);

int rj_internal_arith_v_sqrt_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rcp_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_rcp_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_rcp_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rsq_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_rsq_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_rsq_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_exp_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_exp_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_exp_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_log_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_log_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_log_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_fract_f16_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_fract_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
// Retain the CDNA5 arithmetic and status contract.
int rj_internal_arith_v_fract_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// FREXP flushes half subnormal inputs when guest input flushing is enabled.
// RDNA qualified FREXP mantissas use the selected DPP8/DPP16 source for INVALID
// (infinity or sNaN) and INPUT_DENORM. Their encoded CLAMP, OMOD and MODE gates
// match exponent extraction; gfx10 SDWA applies them after byte/word selection.
// Exact NaNs retain their sign/payload; gfx11 preserves signaling NaNs with
// IEEE clear, while gfx12 quiets them. Output modifiers apply afterward.
int rj_internal_arith_v_frexp_mant_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_mant_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user);

// Wave64 F16 unary forms retain Wave32 modifiers, DPP routing,
// numerical behavior, destination preservation and FP status contracts.
int rj_internal_arith_v_trunc_f16_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_trunc_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_trunc_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_ceil_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);

int rj_internal_arith_v_ceil_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_ceil_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rndne_f16_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_rndne_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rndne_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_floor_f16_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_floor_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_floor_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_sqrt_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);

int rj_internal_arith_v_sqrt_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rcp_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_rcp_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_rcp_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rsq_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_rsq_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_rsq_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_exp_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_exp_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_exp_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_log_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_log_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_log_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_fract_f16_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_fract_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
// Retain the CDNA5 arithmetic and status contract.
int rj_internal_arith_v_fract_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_mant_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   uint32_t *excp_flag_user);

int rj_internal_arith_v_frexp_mant_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user);

// Unary FP32: one VGPR each for A/D. Supports NEG_A, ABS_A, OMOD and CLAMP;
// modifiers for absent operands are invalid. CLAMP maps NaNs to +0 by default
// and clamps to [0, 1]. RDNA3 unary FP32 operations accept
// RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF to preserve arithmetic NaNs through CLAMP; RDNA4
// rejects that flag. The operation's NaN quieting policy still applies.
// EXP and LOG use base 2; RSQ computes reciprocal square root.
// RNDNE rounds ties to even. SQRT/RCP/RSQ/EXP/LOG also implement exact results.
// Guest ROUND controls FRACT subtraction and integral OMOD overflow; TRANS
// output scaling overflows to infinity independently of ROUND.
// TRUNC/CEIL/RNDNE/FLOOR accept guest IEEE and denormal flags. Their RDNA3
// forms suppress OMOD when IEEE mode is enabled or output denormals are
// preserved; _gfx12 forms scale independently. Guest input flushing applies
// before rounding. Both architectures implement exact numerical results with
// signaling NaNs preserved on RDNA3 with IEEE clear, and quieted otherwise.
// Loose calls leave FP status alone. Reporting RDNA entries: unsuffixed (RDNA3) and _gfx12
// TRUNC/CEIL/RNDNE/FLOOR classify A after DPP selects it: INVALID for a signaling NaN,
// INPUT_DENORM for a subnormal unless input denormals are flushed, and on _gfx12 OVERFLOW
// when OMOD scales past the largest finite value. Mode 3 requires status storage when EXEC
// is nonzero. CLAMP suppresses causes; RDNA3 also suppresses them under OMOD or with
// DX10_CLAMP set. The _gfx1250 entries are numeric-only: mode 3 returns UNSUPPORTED_FP_STATUS.
// The reporting FP32 SQRT/RCP/RSQ/EXP/LOG operations are listed below.
// The legacy RDNA SDWA route takes already-selected source words, applies its
// encoded arithmetic controls, and leaves destination byte placement to the caller.
int rj_internal_arith_v_trunc_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_trunc_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_trunc_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_ceil_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);
int rj_internal_arith_v_ceil_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_ceil_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rndne_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rndne_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_floor_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_floor_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// SQRT/RCP/RSQ/EXP/LOG force input/output flushing regardless of guest flush
// flags. RDNA3 forms disable OMOD when RJ_INTERNAL_ARITH_FP_IEEE_MODE is set;
// _gfx12 forms apply OMOD independently.
// FP status: RCP, RSQ, EXP and LOG (and SIN/COS above), in their RDNA3, _gfx10 and _gfx12 forms,
// report RDNA causes in bit_exact_strict_with_fp_status, which requires status storage. CLAMP
// suppresses all causes; GFX10/11 DX10 or encoded OMOD do too. RCP_IFLAG is described above.
// RDNA SQRT reports INVALID on signaling NaNs and negative normal/infinite inputs after ABS/NEG.
// Subnormals of both signs flush to zero. Positive normals other than powers of four raise INEXACT,
// including 9. CLAMP suppresses all causes. Encoded OMOD suppresses all causes on pre-GFX12 RDNA,
// even with IEEE set; GFX12 OMOD suppresses INEXACT. Pre-GFX12 RDNA requires DX10_CLAMP_OFF to
// report. The _gfx10 entries accept native SDWA. SQRT DPP8/DPP16 source eligibility uses the
// incoming EXEC, including lanes outside enabled destination banks. Only lanes that write a result
// contribute FP causes. ABS then NEG apply after routing, including to an injected +0. Pass the
// encoding's arithmetic source modifiers (VOP3 fields for VOP3-DPP) and the raw OMOD/CLAMP bits.
// For every RDNA SQRT entry, mode 3 with a null status pointer and nonzero EXEC returns
// INVALID_FLAGS without writes. Loose calls leave state untouched.
// All five retain exact numerical results borrowed from rocjitsu.
// Exact SQRT/RCP/RSQ/EXP/LOG use captured gfx1100/gfx1201 mappings. RDNA3 preserves
// signaling NaNs with IEEE mode off; RDNA4 always quiets them.
int rj_internal_arith_v_sqrt_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rcp_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_rcp_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rsq_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_rsq_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_exp_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_exp_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_log_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts);
// GFX10 accepts SDWA and retains encoded output controls for status.
int rj_internal_arith_v_log_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user);

// These gfx942/gfx950 integral/mantissa APIs and FRACT accept ALU_SDWA to scale the rounded result,
// then clamp; byte placement stays separate. SDWA excludes DPP. gfx942/gfx950 integral rounding and
// mantissa extraction share the existing integer models, but always quiet NaNs independently of
// MODE.IEEE. OMOD remains enabled only with IEEE clear and output denormals flushed. The _gfx942
// entries below use the inherited model in bit_exact_best_effort; bit_exact_strict is unqualified
// (RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS) and bit_exact_strict_with_fp_status returns
// RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS. They never write status storage. D may alias A;
// inactive lanes and the unselected FP16 half survive.
int rj_internal_arith_v_trunc_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_trunc_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_ceil_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_ceil_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_trunc_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_trunc_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_ceil_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_ceil_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);

// gfx942/gfx950 fractional part retains guest rounding and always quiets NaNs. One VGPR per
// operand; FP16 HIGH_A/HIGH_D select halves. D may alias A. Strict numeric and FP-status modes are
// unsupported.
int rj_internal_arith_v_fract_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_trunc_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_trunc_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_ceil_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_ceil_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_trunc_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_trunc_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_ceil_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_ceil_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_floor_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rndne_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

// Inherited CDNA FP32 math models for gfx942, gfx1250, gfx908/gfx90a and gfx1010/gfx1030 SQRT,
// plus MI350X-calibrated gfx950 entry points. gfx1250 RCP, RSQ, EXP, LOG, SIN and COS reuse the
// RDNA4 values with no status storage, so they never raise the RDNA4 causes. Gfx950 qualifies
// bit_exact_strict (rejecting uncaptured effective OMOD or SDWA in strict mode). Uncalibrated
// architectures reject strict modes. Each operand occupies one VGPR. Controls and DPP follow the
// corresponding gfx11 (gfx942/gfx950) or gfx12 (gfx1250) math entry point. On gfx942/gfx1250 and
// older targets, RCP_IFLAG retains the CDNA legacy rule and always quiets NaNs; on gfx950,
// signaling NaNs stay signaling when MODE.IEEE is clear and quiet when MODE.IEEE is set.
// Subnormal inputs do not raise it. gfx942 forms accept ALU_SDWA: arithmetic uses nearest rounding,
// then output scaling/clamp follows the inherited SDWA policy before separate byte placement.
// SIN/IFLAG output follows guest MODE rounding/denormal gating; other math output uses nearest
// rounding and the IEEE gate. SDWA excludes DPP; gfx1250 does not accept it.
int rj_internal_arith_v_rcp_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_rcp_iflag_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_iflag_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_iflag_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_iflag_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_iflag_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  uint32_t *excp_flag_user);
int rj_internal_arith_v_rsq_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_sqrt_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_exp_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_log_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_sin_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sin_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sin_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sin_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sin_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_cos_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cos_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cos_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cos_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cos_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);

// Inherited CDNA FP16 math for gfx942 and gfx1250, plus MI350X-calibrated gfx950 entry points.
// Gfx950 qualifies bit_exact_strict (rejecting uncaptured effective OMOD in strict mode and falling
// back to Loose when allowed). Gfx942 and gfx1250 reject bit_exact_strict and
// bit_exact_strict_with_fp_status. One VGPR per operand; HIGH_A/HIGH_D select halves, preserving
// the other destination half. Controls and DPP follow the corresponding gfx11 (gfx942/gfx950) or
// gfx12 (gfx1250) APIs, including Loose freedom to ignore ROUND and intermediate half rounding.
// gfx942/gfx950 also accept ALU_SDWA to finalize the already-scaled selected half; byte placement
// is separate, and SDWA cannot be combined with DPP.
int rj_internal_arith_v_rcp_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_rsq_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_sqrt_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_exp_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_log_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_sin_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sin_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sin_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sin_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sin_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cos_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cos_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cos_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cos_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cos_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user);
// Older-profile integral rounding always quiets NaNs, preserves selected halves, and accepts
// DX10_CLAMP_OFF. OMOD requires IEEE=0 and output-denormal flushing. Loose may use nearest rounding
// for that overflow. Bit_exact_strict and bit_exact_strict_with_fp_status are unqualified. FP
// status is not produced. Source and destination may overlap.
int rj_internal_arith_v_trunc_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_ceil_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_rndne_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_floor_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_trunc_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_ceil_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_rndne_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_floor_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

// Older-profile FREXP mantissas use the same NaN/OMOD/CLAMP policy as the
// _gfx908 integral operations above. Input-denormal flushing precedes normalization;
// signed zeros and infinities are preserved. Strict exact modes are unqualified.
int rj_internal_arith_v_frexp_mant_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_frexp_mant_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);

// Loose uses CPU arithmetic. Guest ROUND is ignored; denormals, FP16_OVFL, half selectors and
// eligible OMOD/CLAMP are supported. Strict modes are unqualified. ALU_SDWA applies inherited SDWA
// finalization after scaling, also for EXP/LOG below.
int rj_internal_arith_v_rcp_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rcp_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_rsq_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
// GFX10 sine/cosine accept the encoded SDWA output controls.
int rj_internal_arith_v_sin_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status);
int rj_internal_arith_v_sin_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status);
int rj_internal_arith_v_sin_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status);
int rj_internal_arith_v_sin_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status);
int rj_internal_arith_v_cos_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status);
int rj_internal_arith_v_cos_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status);
int rj_internal_arith_v_cos_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status);
int rj_internal_arith_v_cos_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status);

// GFX10 SQRT accepts GFX10 SDWA and the RDNA reporting policy.
int rj_internal_arith_v_sqrt_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_sqrt_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_sqrt_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts);

// Loose uses SIMD polynomials. Other controls match the older RCP/RSQ/SQRT group.
int rj_internal_arith_v_exp_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_exp_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_log_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts);

// Older half SIN/COS inherit the existing FP32 model before half narrowing and MODE modifiers.
// Inputs are turns; guest ROUND is ignored. Strict target modes remain unqualified. ALU_SDWA
// applies the inherited final encoding rules after output modifiers.
int rj_internal_arith_v_sin_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           uint32_t *trapsts);
int rj_internal_arith_v_sin_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           uint32_t *trapsts);
int rj_internal_arith_v_cos_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           uint32_t *trapsts);
int rj_internal_arith_v_cos_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           uint32_t *trapsts);

// Older-profile fractional parts round under guest MODE before OMOD/CLAMP. NaNs are quieted,
// infinities produce negative quiet NaN, integer inputs +0.
int rj_internal_arith_v_fract_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_fract_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

// Legacy FRACT preserves inherited NaN quieting and guest rounding/denormal/output controls. Loose
// reuse the existing model; newly inherited strict modes are unqualified. No FP status is produced.
// ALU_SDWA selects inherited SDWA output rounding.
int rj_internal_arith_v_fract_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_fract_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

// Legacy mantissa extraction preserves zeros/infinities and always quiets NaNs.
// Guest output controls apply; newly inherited targets remain unqualified for strict semantics.
// FP status is not produced. ALU_SDWA shares the ordinary mantissa scaling policy.
int rj_internal_arith_v_frexp_mant_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_frexp_mant_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts);

// Older-target FP32 integral rounding reuses the inherited model: NaNs are quieted regardless of
// IEEE; OMOD still follows guest IEEE/denormal controls. bit_exact_strict and
// bit_exact_strict_with_fp_status are rejected; FP status is not produced.
int rj_internal_arith_v_trunc_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_ceil_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_rndne_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_floor_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_trunc_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_ceil_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_rndne_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

int rj_internal_arith_v_floor_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state);

#ifdef __cplusplus
} // extern "C"
#endif

#endif
