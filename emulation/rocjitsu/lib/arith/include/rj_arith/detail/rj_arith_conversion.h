// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// RDNA3.5 conversion and packing callers use the unsuffixed RDNA3 entry points.
// The gfx1100 numeric model is assumed for gfx1150/gfx1151; native captures are absent.

// IWYU pragma: private, include "rj_arith/rj_arith.h"

#ifndef RJ_ARITH_CONVERSION_H_
#define RJ_ARITH_CONVERSION_H_

#include "rj_arith_common.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Saturate both signed I16 halves of A to U8, pack them low byte first, and
// write the selected half of D, preserving the other half. HIGH_D selects the
// upper destination half. CLAMP is accepted and ignored. DPP8/DPP16 permutes A
// before saturation; no other instruction modifiers apply. A/D use one VGPR each. Exact result
// semantics; host FP controls are never changed.
int rj_internal_arith_v_sat_pk_u8_i16_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a);

// Pack selected FP16 bits from A into D's low half and B into its high half.
// HIGH_A/B select source halves; ABS_A/B clear their sign bits before NEG_A/B
// toggles them. Signaling NaNs are quieted on RDNA4, or on RDNA3 with IEEE set.
// Other payload bits are preserved; input-denormal flushing applies before packing.
// DPP8/DPP16 permutes A before half selection; B stays in its original lane.
// CLAMP then clamps each half to [0,1] (negative values become +0) and suppresses FP status;
// NaNs become +0 unless pre-GFX12 DX10_CLAMP is clear. The gfx942/gfx950 entries reject CLAMP.
// No other instruction modifiers apply. Each operand uses one VGPR. Exact
// result semantics are supported on both architectures; the gfx1100 captures match the RDNA3 model
// at both IEEE settings. Host FP controls are never changed; arithmetic may raise sticky host
// flags. Output-denormal flags have no effect. RDNA3 APIs take trapsts; RDNA4 APIs take
// excp_flag_user. On RDNA4, and pre-GFX12 with DX10_CLAMP clear, an sNaN reports INVALID.
// A finite pair with a preserved subnormal reports INPUT_DENORM. Either input being infinite
// or NaN suppresses that lane's INPUT_DENORM. Explicit strict status requires storage for
// nonempty EXEC.
int rj_internal_arith_v_pack_b32_f16_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         uint32_t *trapsts);

int rj_internal_arith_v_pack_b32_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);

// Wave64 packing uses the same operand layouts and modifiers, with 64 lanes
// per VGPR. SAT supports exact bits; PACK has the same architecture-specific
// numerical and FP status contracts as Wave32.
int rj_internal_arith_v_sat_pk_u8_i16_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a);
int rj_internal_arith_v_pack_b32_f16_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         uint32_t *trapsts);

int rj_internal_arith_v_pack_b32_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user);

// gfx942 and gfx950 share the RDNA3 numeric packing model and support MI300X/MI350X-calibrated
// bit_exact_strict_with_fp_status on non-DPP calls (synthetic DPP returns UNSUPPORTED_FP_STATUS):
// when RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF is set (MODE.DX10_CLAMP == 0), trapsts accumulates
// INVALID (0x01) if either selected half is sNaN and INPUT_DENORM (0x02) if input denormals are
// preserved, neither selected half has exponent 0x1f (NaN or +-Inf), and either selected half is
// subnormal; when RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF is clear (MODE.DX10_CLAMP == 1), trapsts is
// left unchanged.
int rj_internal_arith_v_pack_b32_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts);

int rj_internal_arith_v_pack_b32_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts);

int rj_internal_arith_v_pack_b32_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts);

int rj_internal_arith_v_pack_b32_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts);

// gfx1250 inherits the gfx12 packing model; strict exact stays unsupported until the gfx1250
// captures are reviewed per entry point.
int rj_internal_arith_v_pack_b32_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *excp_flag_user);

int rj_internal_arith_v_pack_b32_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *excp_flag_user);

// RDNA1/2 packing accepts numeric mode 2 and shares the RDNA3 status model in mode 3.
// CDNA1/2 use isolated _gfx9 entry points.
int rj_internal_arith_v_pack_b32_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);

int rj_internal_arith_v_pack_b32_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);

// DPP8/DPP16 permute A before modifiers. B remains in the destination lane,
// including when B is a stochastic seed. Only writing lanes contribute FP causes.
// Narrow FP32 to OCP E4M3FN (FP8) / E5M2 (BF8). Each operand is one VGPR.
// PK rounds A/B to nearest-even into the low/high bytes of the destination half
// selected by HIGH_D, preserving the other half. Supports A/B ABS/NEG.
// SR converts A using B as the stochastic seed, replaces D's RJ_INTERNAL_ARITH_CVT_BYTE_*
// byte and preserves the others. Supports A ABS/NEG. Subnormal SR alignment
// discards low significand bits before adding the seed's high 20/21 bits.
// RJ_INTERNAL_ARITH_FP16_OVFL saturates finite overflow to signed max finite; infinities
// remain signed FP8 NaNs / BF8 infinities. Input NaNs become 0xff / 0xfe.
// In bit_exact_strict_with_fp_status, the unsuffixed RDNA4 forms report INVALID for signaling NaNs
// and INPUT_DENORM for preserved FP32 subnormals. PK classifies both inputs; INVALID takes
// precedence for its lane. Quiet NaNs and infinities in the other input allow INPUT_DENORM. SR
// classifies only A.
// Supports both semantics, full EXEC masking and every whole-register alias.
// Results do not depend on host rounding and preserve all host FP state.
int rj_internal_arith_v_cvt_pk_fp8_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_pk_bf8_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_sr_fp8_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_sr_bf8_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

// Wave64 narrowing uses the same exact rounding, seed alignment, selectors
// and preserved destination bytes, with 64 lanes per VGPR.
int rj_internal_arith_v_cvt_pk_fp8_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_pk_bf8_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_sr_fp8_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_sr_bf8_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user);

// DPP8/DPP16 permute A before nibble selection.
// Convert A's signed low nibble to FP32 divided by 16, then apply OMOD/CLAMP.
// Each operand holds one VGPR; higher source bits are ignored. Supports both
// semantics, full EXEC masking and whole-register aliasing. Results are exact
// under all host rounding modes, preserving host FP state. The form without _gfx12 selects
// RDNA3: OMOD is ignored when IEEE is set or output denormals are preserved.
// _gfx12 applies OMOD independently. Guest IEEE/input/output-denormal flags are
// accepted; there are no subnormal inputs/results, so flushing has no other effect.
int rj_internal_arith_v_cvt_off_f32_i4_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_off_f32_i4_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);

// DPP8/DPP16 permute A; byte selection B and preserved bytes C stay in their
// original lanes. Convert FP32 A to an unsigned byte with guest FP32 rounding, saturation
// to [0,255] and NaN-to-zero. Insert it into byte (B & 3) of C and write D;
// each operand holds one VGPR. Supports A ABS/NEG; CLAMP is accepted without
// numeric effect. RDNA supports strict numeric and strict-with-status semantics,
// full EXEC masking and all whole-register
// aliases are supported. Host rounding does not affect results; exceptions may
// change. Input-denormal flushing applies before rounding. RJ_INTERNAL_ARITH_FP16_OVFL,
// guest IEEE and output-denormal flags have no numerical effect.
// RDNA3 APIs take trapsts; RDNA4 APIs take excp_flag_user.
// RDNA reporting preserves every status bit and accepts a null status pointer. On CDNA,
// non-DPP _gfx942 (without CLAMP) and _gfx950 leave TRAPSTS unchanged in the measured modes.
int rj_internal_arith_v_cvt_pk_u8_f32_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_pk_u8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_u8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_u8_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_u8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  uint32_t *excp_flag_user);

// RDNA1/2 byte packing accepts numeric modes 2 and 3 and shares the RDNA3 status model.
// CDNA1/2 use isolated _gfx9 entry points.
int rj_internal_arith_v_cvt_pk_u8_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts);

// DPP8/DPP16 permute A before half selection or saturation; B stays in its
// original lane. Integer widening and saturating packing use one VGPR per
// operand. Widening selects the low/high A half with HIGH_A, then sign- or zero-extends to D.
// Packing saturates each 32-bit source to the signed/unsigned 16-bit range,
// placing A in D's low half and B in its high half; no numeric modifiers
// are accepted.
// Both semantics are exact, with full EXEC masking and whole-register aliases.
// Never changes host FP controls. RJ_INTERNAL_ARITH_FP16_OVFL has no effect.

int rj_internal_arith_v_cvt_i32_i16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

int rj_internal_arith_v_cvt_u32_u16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

int rj_internal_arith_v_cvt_pk_i16_i32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_u16_u32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b);

// Wave64 integer conversions use the same layouts and modifiers, with 64
// lanes per VGPR and DPP row enables spanning the whole wave.
int rj_internal_arith_v_cvt_i32_i16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

int rj_internal_arith_v_cvt_u32_u16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

int rj_internal_arith_v_cvt_pk_i16_i32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_u16_u32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b);

// DPP8/DPP16 permute A before modifiers and half selection; B stays in its original lane.
// Normalized conversions scale by 32767 (signed) or 65535 (unsigned), round once to nearest-even,
// and saturate to [-32767,32767] or [0,65535]. NaNs map to zero. All operands hold one VGPR. Packed
// forms put A/B in D's low/high halves; unary forms preserve the unselected D half. Floating
// sources support ABS/NEG; FP16 sources support HIGH_A/B, unary destinations support HIGH_D. CLAMP
// is accepted without numeric effect; unary forms also accept and ignore OMOD.
// RJ_INTERNAL_ARITH_FP16_OVFL has no effect. Host FP exception flags may change.

// RDNA packed normalized conversions leave FP status unchanged. Unary normalized
// conversion reports INVALID for a selected signaling NaN and INPUT_DENORM for an
// unflushed subnormal. An encoded CLAMP suppresses both. Before gfx12, a nonzero
// OMOD or DX10_CLAMP also suppresses both. Strict-with-status requires writable storage
// for an active unary operation.
// CDNA packed forms support status reporting on non-DPP _gfx942 (without CLAMP) and
// _gfx950. Both leave TRAPSTS unchanged in the measured modes.

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);

// Packed FP16 normalization honors RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_norm_i16_f16_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *status);

int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a);

int rj_internal_arith_v_cvt_norm_u16_f16_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *status);

int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a);

// Wave64 normalized conversions use the same VGPR layouts, modifiers and
// semantics. On RDNA, packed normalization is silent. Unary F16 normalization can report
// INVALID for a signaling NaN and INPUT_DENORM for a retained subnormal. Pre-gfx12 needs
// DX10_CLAMP_OFF. Encoded CLAMP suppresses both causes; nonzero OMOD does so only pre-gfx12. Active
// mode 3 requires writable storage.
int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx1250(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx1250(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_norm_i16_f16_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *status);

int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a);
int rj_internal_arith_v_cvt_norm_u16_f16_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *status);

int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a);

// RDNA1/2 packed normalized conversions accept numeric mode 2 and are status-silent in mode 3.
// CDNA1/2 use isolated _gfx9 entry points.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *trapsts);
int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b);

// DPP8/DPP16 permute A before conversion and modifiers; B stays in its
// original lane. Pack two FP32 source VGPRs into one 16-bit-pair destination: A goes to the
// low half, B to the high half. Supports ABS/NEG on A/B, full EXEC masking and
// whole-register aliases. Loose and bit-exact numeric semantics. CLAMP is accepted without
// numeric effect. The FP16 RTZ form also accepts and ignores OMOD, truncates
// toward zero, saturates finite overflow and quiets NaNs while retaining payload
// bits. Integer forms truncate and saturate to the destination range, with NaNs
// mapping to zero. RJ_INTERNAL_ARITH_FP16_OVFL has no effect. Results do not depend on host
// rounding mode; host FP exception flags may change.

// Packed APIs without _gfx12 use RDNA3 TRAPSTS; _gfx12 APIs use EXCP_FLAG_USER.
// The FP16 RTZ form honors input and output-denormal flushing; integer forms
// accept those controls without numerical effect. Guest IEEE has no effect.
// The unsuffixed and gfx12 FP16 RTZ entries preserve the sticky causes in strict status mode
// for non-SDWA encodings. Non-DPP _gfx942 (with OMOD clear or mul:2) and _gfx950 RTZ FP16 packing
// also accept it and leave TRAPSTS unchanged across MI300X Wave 3A/3C + final_micro_closure and
// MI350X trap32 captures. Other packed forms reject FP status reporting.

// RDNA1/2 SDWA callers use the _gfx10 RTZ entry points below, which accept
// numeric mode 2 and ignore OMOD/CLAMP (gfx1010/gfx1030 Probe 1B, 2026-12-03).
// The unsuffixed CVT_SDWA path retains its older compatibility finalization
// controls and rejects strict exact requests for that encoding.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X);
// non-DPP forms also accept bit_exact_strict_with_fp_status and leave trapsts unchanged (on
// _gfx942, unmeasured mul:4/div:2 OMOD encodings return UNSUPPORTED_FP_STATUS).
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       uint32_t *excp_flag_user);

// RDNA1/2 numeric mode 2 is qualified, including CVT_SDWA; OMOD/CLAMP are accepted without
// effect. The RTZ conversion raises no causes, so mode 3 preserves status.
// CDNA1/2 callers use the separately isolated _gfx9 API.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_i16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_i16_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_i16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_pk_u16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_u16_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_u16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user);

// Wave64 packed conversions use the same rounding, modifiers and one VGPR
// per operand. Semantics and optional-state restrictions are unchanged.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X);
// non-DPP forms also accept bit_exact_strict_with_fp_status and leave trapsts unchanged (on
// _gfx942, unmeasured mul:4/div:2 OMOD encodings return UNSUPPORTED_FP_STATUS).
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       uint32_t *excp_flag_user);

// RDNA1/2 numeric mode 2 is qualified, including CVT_SDWA; OMOD/CLAMP are accepted without
// effect. The RTZ conversion raises no causes, so mode 3 preserves status.
// CDNA1/2 callers use the separately isolated _gfx9 API.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_i16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_i16_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_i16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_pk_u16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_u16_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_u16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user);

// FP8/BF8 single-result conversion byte selector, an enumeration encoded in
// instruction_flags bits 16-17. Byte 0 is the least significant byte of A for
// widening, or of D for stochastic narrowing.
constexpr uint32_t RJ_INTERNAL_ARITH_CVT_BYTE_0 = 0U << 16;
constexpr uint32_t RJ_INTERNAL_ARITH_CVT_BYTE_1 = 1U << 16;
constexpr uint32_t RJ_INTERNAL_ARITH_CVT_BYTE_2 = 2U << 16;
constexpr uint32_t RJ_INTERNAL_ARITH_CVT_BYTE_3 = 3U << 16;

// Single-result forms support DPP8/DPP16, permuting A before byte selection.
// On RDNA4 all 256 byte encodings widen without contributing a guest FP cause.
// Packed two-result forms have no RDNA4 DPP encoding and reject DPP flags.
// FP8 (OCP E4M3FN) / BF8 (OCP E5M2) to FP32, exact in both semantics. A holds one
// VGPR. Single-result forms select one byte with RJ_INTERNAL_ARITH_CVT_BYTE_* and write D[0].
// Packed forms select the low/high A half with RJ_INTERNAL_ARITH_ALU_HIGH_A and write its
// two bytes to D[0]/D[1], respectively. If D halves alias, D[1] wins. Supports
// whole-register source/destination aliases and EXEC masking. No ABS/NEG,
// OMOD or CLAMP. Finite results are exact; NaNs become 0xffc00000. All host
// rounding modes give the same bits and preserve FP state.

int rj_internal_arith_v_cvt_f32_fp8_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_bf8_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

int rj_internal_arith_v_cvt_pk_f32_fp8_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_pk_f32_bf8_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

// Wave64 FP8/BF8 widening has the same VGPR layout, selectors and NaN rules.
// DPP row enables cover all 64 lanes in the single-result forms.
int rj_internal_arith_v_cvt_f32_fp8_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_bf8_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

int rj_internal_arith_v_cvt_pk_f32_fp8_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_pk_f32_bf8_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

// DPP8/DPP16 permute A before byte selection.
// Unsigned byte-to-FP32 conversions: one VGPR per operand. The mnemonic's
// byte index selects bits [8*index, 8*index+7] of A. Supports OMOD and CLAMP;
// source ABS/NEG and half selectors are invalid. All results are exactly
// representable, independent of host rounding, and preserve host FP state.
// Supports both semantics, full EXEC masking and whole-register A/D aliasing.
// The form without _gfx12 selects RDNA3: OMOD is ignored when IEEE is set or output denormals
// are preserved. _gfx12 applies it independently. Guest IEEE/input/output-denormal
// flags are accepted; flushing has no other effect on these finite normal results.

int rj_internal_arith_v_cvt_f32_ubyte0_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte0_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte1_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte1_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte2_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte2_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte3_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte3_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);

// Wave64 byte/nibble conversions use the same operand layouts and modifiers.
// Integer-to-float results support exact semantics at both widths. Byte packing
// follows the Wave32 status contract.
int rj_internal_arith_v_cvt_f32_ubyte0_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte0_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte1_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte1_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte2_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte2_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte3_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_ubyte3_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);

int rj_internal_arith_v_cvt_off_f32_i4_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);

int rj_internal_arith_v_cvt_off_f32_i4_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);

int rj_internal_arith_v_cvt_pk_u8_f32_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_pk_u8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_u8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_u8_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_u8_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  uint32_t *excp_flag_user);

// RDNA1/2 byte packing accepts numeric modes 2 and 3 and shares the RDNA3 status model.
// CDNA1/2 use isolated _gfx9 entry points.
int rj_internal_arith_v_cvt_pk_u8_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts);

// FP16 conversions, one VGPR per operand; loose and bit-exact numeric semantics.
// HIGH_A selects a 16-bit source half, HIGH_D selects a 16-bit destination half, preserving the
// other half. The corresponding selector is invalid for a full FP32 operand.
// Floating inputs support ABS/NEG; integer inputs reject them. Floating outputs
// support OMOD/CLAMP. FP16 results round before OMOD, using RJ_INTERNAL_ARITH_FP_ROUND_MASK and
// FP16_OVFL at both rounding stages. Nonzero OMOD flushes initially tiny
// results and either initial zero to +0; newly tiny scaled results become
// signed zero. APIs without _gfx12 use RDNA3 TRAPSTS; _gfx12 APIs use EXCP_FLAG_USER.
// The integer-to-FP16 forms report INEXACT/OVERFLOW on RDNA1–3.5 with DX10_CLAMP_OFF
// and no raw OMOD or CLAMP. On RDNA4, CLAMP suppresses both, while OMOD can retain
// OVERFLOW. Status is reported in bit_exact_strict_with_fp_status.
// F16/F32 conversions report INVALID for a signaling NaN and INPUT_DENORM for an unflushed
// subnormal. Narrowing adds OVERFLOW, UNDERFLOW and INEXACT; OMOD keeps only OVERFLOW of these.
// CLAMP suppresses these causes. FP16-to-integer truncation reports INVALID for NaN or
// out-of-range inputs and INPUT_DENORM; CLAMP without OMOD adds INEXACT for discarded fractions.
// Before gfx12, floating and truncation causes also require DX10_CLAMP_OFF and no raw OMOD.
// RDNA3 ignores numerical OMOD when IEEE is set or output denormals are preserved. RDNA4 applies
// OMOD independently. Guest IEEE/input/output-denormal flags are accepted. Input flushing precedes
// conversion and output flushing uses tininess before subnormal rounding. Widening F16 to F32
// flushes half subnormals when input flush is set; it quiets NaNs on RDNA4, or on RDNA3 with IEEE
// set. RDNA3 IEEE=0 widening preserves signaling NaNs through OMOD. RDNA3 widening accepts
// DX10_CLAMP_OFF to preserve NaNs through CLAMP; otherwise CLAMP maps them
// to zero. Other conversions retain
// their existing denormal behavior; integer results ignore these guest flags.
// Other floating results quiet NaNs. Integer outputs
// truncate, saturate, map NaNs to zero, and ignore CLAMP/OMOD numerically.
// All six forms support DPP8/DPP16 on A before source-half selection.

int rj_internal_arith_v_cvt_f16_i16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_i16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f16_i16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_f16_u16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_u16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f16_u16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_i16_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_i16_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_u16_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_u16_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_f16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

// Unsuffixed F16-to-F32 entry points accept CVT_SDWA for inherited NaN quieting
// during active SDWA output scaling; guest output controls still gate OMOD.
int rj_internal_arith_v_cvt_f32_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f32_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f32_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

// Wave64 FP16 conversions use the same half selectors, destination preservation,
// overflow behavior and semantics. Optional-state restrictions are unchanged.
int rj_internal_arith_v_cvt_f16_i16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_i16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f16_i16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_f16_u16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_u16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f16_u16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_i16_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_i16_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_u16_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_u16_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_f16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_f32_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f32_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f32_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

// FP64 conversions: FP64 operands use two VGPRs, low word first; FP32 and
// integer operands use one. Loose and bit-exact numeric semantics. Integer inputs reject ABS/NEG;
// floating inputs support ABS/NEG. Floating outputs round to the destination
// format before OMOD and CLAMP. Host nearest-even rounding and enabled denormals
// are required. Integer outputs truncate, saturate overflow, map NaNs to zero,
// and accept CLAMP/OMOD without numeric effect.
// APIs without _gfx12 select RDNA3 and use TRAPSTS where applicable; _gfx12 APIs
// use EXCP_FLAG_USER. In strict status mode the signed and unsigned integer-to-FP64 entries
// preserve all sticky causes. F32/F64 conversions and FP64-to-integer truncation follow
// the FP16 family's floating and truncation status rules. RDNA3
// ignores OMOD when IEEE is set or output denormals are preserved. RDNA4 applies it independently.
// Guest IEEE and input/output-denormal and destination rounding flags are accepted. Narrowing
// quiets NaNs and retains leading payload bits; widening quiets on RDNA4 and
// on RDNA3 with IEEE set. Source denormals flush before conversion; destination
// tininess is evaluated before subnormal rounding.
// RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF preserves NaNs through CLAMP on RDNA3; RDNA4
// always clamps NaNs to zero. Destination halves may alias each other; the high word wins.

int rj_internal_arith_v_cvt_f64_i32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f64_i32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_i32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_i32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_i32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_u32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f64_u32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_u32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_u32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_u32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);

int rj_internal_arith_v_cvt_i32_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_i32_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i32_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i32_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_i32_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_u32_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_u32_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_u32_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_f64_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f64_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f64_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f64_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_f32_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f32_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f32_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

// Wave64 FP64 conversions use the same one/two-VGPR layouts, semantics
// and optional-state restrictions. DPP is unsupported at both widths.
int rj_internal_arith_v_cvt_f64_i32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f64_i32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_i32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_i32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_i32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_u32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f64_u32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_u32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_u32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_u32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);

int rj_internal_arith_v_cvt_i32_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_i32_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i32_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i32_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_i32_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_u32_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_u32_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_u32_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_f64_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f64_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f64_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f64_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_f32_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f32_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f32_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

// RDNA1/2 FP64 conversions accept numeric mode 2 and share the RDNA3 FP64 conversion status
// model in mode 3. CDNA1/2 use isolated _gfx9 entries.
int rj_internal_arith_v_cvt_f64_i32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a);
int rj_internal_arith_v_cvt_f64_i32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a);
int rj_internal_arith_v_cvt_f64_u32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a);
int rj_internal_arith_v_cvt_f64_u32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a);
int rj_internal_arith_v_cvt_i32_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_i32_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_u32_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_u32_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f64_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f64_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f32_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f32_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);

// FP32/integer conversions, one VGPR per operand. Loose and bit-exact numeric
// semantics. Integer-to-FP32 conversion uses RJ_INTERNAL_ARITH_FP_ROUND_MASK, followed by OMOD
// and CLAMP; source ABS/NEG are invalid. Float-to-integer conversion saturates
// to the destination range and supports ABS/NEG. Truncating forms map NaNs to
// zero; nearest/floor forms map them to the signed limit selected by the NaN sign
// after source modifiers. CLAMP is accepted but does not affect integer results.
// Truncating forms also accept OMOD without numeric scaling. On RDNA, integer-to-FP32
// raises INEXACT for discarded bits unless CLAMP or raw OMOD is set. RDNA1–3.5 also
// require DX10_CLAMP_OFF. bit_exact_strict_with_fp_status accumulates into the supplied
// status storage. FP32-to-integer truncation follows the FP16 family's truncation status rules.
// Truncating forms without _gfx12 use
// RDNA3 TRAPSTS, while _gfx12 forms use EXCP_FLAG_USER.
// Integer-to-FP32 forms without _gfx12 select RDNA3: OMOD is ignored with IEEE mode
// or preserved output denormals. _gfx12 forms apply it independently. Guest IEEE
// and input/output-denormal flags are accepted. Floating inputs are flushed
// before conversion when requested. Host nearest-even rounding
// and enabled denormals remain required for loose floating arithmetic.
// All six forms support DPP8/DPP16 on A.

int rj_internal_arith_v_cvt_f32_i32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f32_i32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_i32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_i32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f32_i32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_u32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f32_u32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_u32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_u32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f32_u32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);

// Convert toward zero.
int rj_internal_arith_v_cvt_i32_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_i32_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i32_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i32_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_i32_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

int rj_internal_arith_v_cvt_u32_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_u32_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_u32_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);

// Round to nearest integer, breaking ties toward positive infinity.
// Unsuffixed FLOOR and NEAREST FP32-to-I32 entries preserve all guest causes in strict status mode.
int rj_internal_arith_v_cvt_nearest_i32_f32_w32(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_nearest_i32_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d,
                                                       const uint32_t *const *a);

int rj_internal_arith_v_cvt_nearest_i32_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d,
                                                       const uint32_t *const *a);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_nearest_i32_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a);

// Round toward negative infinity.
int rj_internal_arith_v_cvt_floor_i32_f32_w32(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_floor_i32_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a);

int rj_internal_arith_v_cvt_floor_i32_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_floor_i32_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a);

// Wave64 FP32/integer conversions use the same layouts, rounding, modifiers
// and semantics. Optional-state restrictions remain unchanged.
int rj_internal_arith_v_cvt_f32_i32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f32_i32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_i32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_i32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f32_i32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_u32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_f32_u32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_u32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_u32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f32_u32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);
int rj_internal_arith_v_cvt_i32_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_i32_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i32_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i32_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_i32_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_cvt_u32_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_u32_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user);

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_u32_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, uint32_t *excp_flag_user);
int rj_internal_arith_v_cvt_nearest_i32_f32_w64(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_nearest_i32_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d,
                                                       const uint32_t *const *a);

int rj_internal_arith_v_cvt_nearest_i32_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d,
                                                       const uint32_t *const *a);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_nearest_i32_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a);
int rj_internal_arith_v_cvt_floor_i32_f32_w64(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a);

// gfx942 and gfx950 share the RDNA3 numeric model (empirically exact on MI300X and MI350X).
int rj_internal_arith_v_cvt_floor_i32_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a);

int rj_internal_arith_v_cvt_floor_i32_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a);

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_floor_i32_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a);

// RDNA1/2 FP32/integer conversions accept numeric mode 2 and report the measured pre-gfx12
// status in mode 3. CDNA1/2 use isolated _gfx9 entry points.
int rj_internal_arith_v_cvt_f32_i32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f32_i32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f32_u32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f32_u32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_i32_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_i32_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_u32_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_u32_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
// Fixed-rounding FLR/RPI conversions support strict-with-status and leave all sticky bits intact.
int rj_internal_arith_v_cvt_floor_i32_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a);
int rj_internal_arith_v_cvt_floor_i32_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a);
int rj_internal_arith_v_cvt_nearest_i32_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_cvt_nearest_i32_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a);

// CDNA FP32-to-FP8/BF8 narrowing, inheriting the existing rocjitsu models.
// gfx942 uses FNUZ; gfx950 uses sign-preserving OCP. gfx1250 FP8 also supports
// unsigned E5M3 via CLAMP. ABS/NEG apply to floating sources, except in the raw
// E5M3 path; OMOD is ignored. PK writes the selected half, SR the selected byte
// using B as the stochastic seed. All other destination bits and inactive lanes
// are preserved. FP16_OVFL saturates finite overflow. gfx950 converts +infinity
// to FP8 0x7f (NaN) or BF8 0x7c (infinity), even with FP16_OVFL; CLAMP-clear
// gfx1250 saturates infinities too (0x7e / 0x7b). Both encode input NaNs as
// 0xff / 0xfe. gfx942 and gfx950 honor RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS.
// No MI455X capture sets CLAMP on gfx1250 FP8/BF8 narrowing: both strict modes return
// RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS for CLAMP; looser modes keep E5M3 for FP8 and
// ignore CLAMP for BF8.
int rj_internal_arith_v_cvt_pk_fp8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_fp8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_fp8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_bf8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_bf8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_bf8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_fp8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_fp8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_fp8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_bf8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_bf8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_bf8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_fp8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_fp8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_fp8_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_bf8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_bf8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_bf8_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);

// gfx1250 FP16-to-FP8/BF8 conversions; each operand occupies one VGPR.
// Packed RNE converts both A halves to two bytes in low/HIGH_D destination half.
// SR converts low/HIGH_A using seed B to CVT_BYTE_0..3 of D. Other D bits survive.
// ABS_A/NEG_A apply to both packed A halves; SR ignores source modifiers.
// CLAMP selects raw unsigned E5M3 for FP8; OMOD is ignored. Inactive lanes remain unchanged.
// These forward to the _gfx1250 entries below, whose comment gives the numeric rules.
int rj_internal_arith_v_cvt_pk_fp8_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_fp8_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_cvt_sr_fp8_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_fp8_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_bf8_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_bf8_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_cvt_sr_bf8_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_bf8_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b);

// MI455X (gfx1250) FP16-to-FP8/BF8 narrowing with the operand layout above. FP16_OVFL saturates
// finite overflow and infinities to the largest finite value (FP8 0x7e, BF8 0x7b); NaNs become
// 0xff (FP8) / 0xfe (BF8). RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS zeroes FP16 subnormal
// sources, keeping their sign. SR adds only the top 7 (FP8) or 8 (BF8) seed bits, rounding at FP16
// width. CLAMP follows the FP32 entries: strict modes return
// RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS; looser modes keep the unsigned E5M3 model for FP8,
// ignoring FP16_OVFL and the input flush, and ignore CLAMP for BF8.
int rj_internal_arith_v_cvt_pk_fp8_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_fp8_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a);
int rj_internal_arith_v_cvt_sr_fp8_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_fp8_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_bf8_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_bf8_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a);
int rj_internal_arith_v_cvt_sr_bf8_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_bf8_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);

// gfx942 widens FNUZ and gfx950 widens OCP, both canonicalizing NaNs to 0xffc00000.
// gfx1250 widens OCP canonicalizing every NaN to 0xffc00000, with single FP8 CLAMP selecting
// unsigned E5M3, whose only NaN 0xff widens to 0x7fc00000.
// Single conversions select CVT_BYTE; packed conversions select a half with HIGH_A and write two
// VGPRs.
int rj_internal_arith_v_cvt_f32_fp8_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_fp8_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_bf8_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_bf8_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_fp8_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_fp8_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_bf8_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_bf8_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);

// gfx1250 single FP8 widening uses CLAMP as an unsigned E5M3 format selector.
// OCP NaNs of either sign widen to 0xffc00000. Single BF8 and packed FP8/BF8
// _gfx1250 wrappers reject strict modes 2 and 3.
int rj_internal_arith_v_cvt_f32_fp8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_fp8_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_bf8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_bf8_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_fp8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_fp8_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_bf8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f32_bf8_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a);

// gfx1250 FP8/BF8 to FP16 conversions: each operand occupies one VGPR.
// Single forms select a source byte with CVT_BYTE_0..3 and write low/HIGH_D half.
// Packed forms select low/HIGH_A source half and replace both destination halves.
// CLAMP selects unsigned E5M3 only for single FP8; FP16_OVFL saturates finite overflow.
// OCP NaNs of either sign widen to 0xfe00; the E5M3 NaN 0xff widens to 0x7e00.
// RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS flushes subnormal FP16 results to signed zero; of the
// OCP formats only BF8 produces them. Loose and best-effort modes keep E5M3 subnormal results under
// the flush; both strict modes refuse single FP8 CLAMP regardless of the output flush setting.
// Other arithmetic modifiers are ignored. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_f16_fp8_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);
int rj_internal_arith_v_cvt_f16_fp8_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f16_fp8_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f16_fp8_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);
int rj_internal_arith_v_cvt_f16_bf8_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);
int rj_internal_arith_v_cvt_f16_bf8_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f16_bf8_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_f16_bf8_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a);
// PKACCUM truncates/saturates A to U8, inserts it at byte (B & 3), and retains other bytes of C.
// ABS_A, NEG_A, CLAMP, OMOD and guest rounding/input flushing are accepted but ignored. Strict
// bit-exact and FP status are unsupported.
int rj_internal_arith_v_cvt_pkaccum_u8_f32_w32(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_cvt_pkaccum_u8_f32_w64(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *trapsts);

// MI300X (gfx942) and MI350X (gfx950) PKACCUM honor guest FP32 rounding and input-denormal
// flushing like PK_U8_F32. Unmodified forms support bit_exact_strict and
// bit_exact_strict_with_fp_status and preserve trapsts (zero TRAPSTS across all 8 MI300X Wave 3A
// and MI350X Wave 4A MODE presets); VOP3 modifiers remain Loose-only.
int rj_internal_arith_v_cvt_pkaccum_u8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_cvt_pkaccum_u8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pkaccum_u8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      const uint32_t *const *c, uint32_t *trapsts);
int rj_internal_arith_v_cvt_pkaccum_u8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      const uint32_t *const *c, uint32_t *trapsts);

// BF16 conversions inherited from gfx950/gfx1250 rocjitsu models. Each operand occupies one VGPR.
// Widening selects HIGH_A. Packed forms replace the whole word. Packed SR uses C's low/high half as
// independent addends. FP16_OVFL saturates finite overflow. Packed RNE supports ABS/NEG on A/B.
// Packed SR consumes the low/high 16-bit addends of C independently and ignores source sign
// modifiers. Other arithmetic modifiers are ignored; inactive lanes remain unchanged. Widening with
// CVT_SDWA enables inherited floating output controls and their guest FP32 policies. These entries
// keep inherited NaN and denormal rules that MI350X and MI455X contradict, so they return
// RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS for bit_exact_strict and
// bit_exact_strict_with_fp_status; use the _gfx950/_gfx1250 entries below. Single-result SR BF16
// exists only on gfx950 and has one model, v_cvt_sr_bf16_f32 below.
int rj_internal_arith_v_cvt_f32_bf16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_bf16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_bf16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_bf16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_pk_bf16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_sr_pk_bf16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c);

// FP16 narrowing uses the same operand, overflow and preservation contracts as the BF16 forms
// above. Single-result SR writes HIGH_D or the low half, preserves the other half, uses B as seed
// and supports ABS/NEG on A. Packed SR uses the high 13 bits of each half-seed at the discarded
// precision. Packed RNE honors FLUSH_OUTPUT_DENORMALS on each rounded half and preserves truncated
// NaN payloads; stochastic rounding produces a signed all-ones NaN.
int rj_internal_arith_v_cvt_pk_f16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_f16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_f16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_f16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_pk_f16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_sr_pk_f16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, const uint32_t *const *c);

// MI350X (gfx950) BF16/FP16 conversion entry points:
// - v_cvt_f32_bf16_gfx950 honors HIGH_A, ABS_A, NEG_A, VOP3 CDNA-gated OMOD (while CVT_SDWA
//   ignores OMOD across all guest MODE presets), CLAMP to [0, 1] (with MODE.DX10_CLAMP NaN
//   handling), output (not input) denormal flushing, and unconditional sNaN quieting, raising no
//   architectural TRAPSTS and accepting bit_exact_strict and bit_exact_strict_with_fp_status.
// - v_cvt_pk_bf16_f32_gfx950 and v_cvt_sr_bf16_f32 honor FLUSH_INPUT_DENORMALS and quiet sNaNs
//   while preserving upper payload bits; SR saturates +-infinity to +-max finite under FP16_OVFL.
//   v_cvt_sr_bf16_f32 is unsuffixed because gfx950 is the only target with the instruction; it
//   writes HIGH_D or the low half, preserves the other half, uses B as seed and supports ABS/NEG
//   on A.
// - v_cvt_pk_f16_f32_gfx950 honors guest FP16 rounding, FLUSH_OUTPUT_DENORMALS, FP16_OVFL finite
//   saturation, and quieted NaN payloads; v_cvt_sr_f16_f32_gfx950 quiets NaN payloads and
//   saturates +-infinity under FP16_OVFL.
// - All four narrowing families raise architectural TRAPSTS on MI350X without a status output
//   parameter and therefore accept bit_exact_strict while rejecting
//   bit_exact_strict_with_fp_status with RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS.
int rj_internal_arith_v_cvt_f32_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_cvt_f32_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_cvt_pk_bf16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_bf16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_bf16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_bf16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b);

// Alternate spelling of the same measured gfx950 operation.
int rj_internal_arith_v_cvt_sr_bf16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_bf16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_f16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_pk_f16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_f16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);
int rj_internal_arith_v_cvt_sr_f16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b);

// MI455X (gfx1250) packed stochastic BF16 narrowing: the low/high 16-bit addends of C round A and B
// as in v_cvt_sr_bf16_f32 (FLUSH_INPUT_DENORMALS, quieted NaNs keeping the upper payload
// bits, FP16_OVFL finite saturation), except that +-infinity stays infinite under FP16_OVFL. Source
// sign modifiers are not modeled (no MI455X capture sets them): ABS/NEG on A or B returns
// RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS in both strict modes without writing D and is
// ignored in loose and best-effort modes; ABS/NEG on the seed C is ignored. Accepts
// bit_exact_strict; rejects bit_exact_strict_with_fp_status with
// RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS (MI455X raises TRAPSTS that this entry does not
// model). gfx1250 v_cvt_f32_bf16 and v_cvt_pk_bf16_f32 match the gfx950 entries above.
int rj_internal_arith_v_cvt_sr_pk_bf16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t mode, uint32_t *const *d,
                                                       const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       const uint32_t *const *c);
int rj_internal_arith_v_cvt_sr_pk_bf16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t mode, uint32_t *const *d,
                                                       const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       const uint32_t *const *c);

// gfx942/gfx950 conversions: a low-half destination zero-extends into its VGPR;
// HIGH_D preserves the low half. Conversions to FP16 additionally accept CVT_SDWA
// for inherited scale-before-rounding arithmetic. Both support bit-exact
// without FP status (excluding CVT_SDWA prescaling).
int rj_internal_arith_v_cvt_f16_i16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_i16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_u16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_u16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_i16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_i16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_u16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_u16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_i16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_i16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_u16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_u16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_i16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_i16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_u16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_u16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts);

// RDNA1/2 FP16 conversions accept numeric modes 2 and 3, including SDWA. FP16 narrowing
// precedes OMOD, including FP16_OVFL saturation. Mode 3 follows the measured pre-gfx12 status
// model: encoded OMOD or MODE.DX10_CLAMP suppresses causes. Low-half destinations are
// zero-extended here; decoded RDNA1/2 instructions preserve the unselected destination bytes.
// RJ_INTERNAL_ARITH_CVT_SDWA is accepted only for floating destinations. F16-to-I16/U16
// reject it; decoded callers perform SDWA selection/placement outside those APIs.
int rj_internal_arith_v_cvt_f16_i16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_i16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_u16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_u16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_i16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_i16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_u16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_u16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f16_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f32_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);
int rj_internal_arith_v_cvt_f32_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts);

// gfx942/gfx950 normalized FP16 conversions zero-extend low-half destinations;
// HIGH_D preserves the low half. Guest input flushing applies; rounding is nearest-even.
// Both support bit-exact without FP status.
int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a);
int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a);
int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a);
int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a);
int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a);
int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a);
int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a);
int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a);

// RDNA1/2 unary normalized conversions accept numeric modes 2 and 3. Low-half results are
// zero-extended here; decoded RDNA instructions mask destination bytes. CDNA1/2
// retain their separate policy through isolated _gfx9 entry points.
int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status);
int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status);

// gfx942/gfx950: saturate two signed INT16 values to U8, then zero-extend the packed
// result for low-half destinations. HIGH_D instead replaces the high half and preserves
// the low half. CLAMP is accepted and ignored.
int rj_internal_arith_v_sat_pk_u8_i16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);
int rj_internal_arith_v_sat_pk_u8_i16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a);

// Saturate four signed/unsigned bytes to four packed nibbles. HIGH_D selects
// the destination halfword; preserve its other half and inactive lanes. CLAMP
// is ignored. DPP8/DPP16 source routing is supported. One VGPR per operand;
// whole-register aliases are supported.
int rj_internal_arith_v_sat_pk4_i4_i8_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_sat_pk4_u4_u8_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_sat_pk4_i4_i8_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a);
int rj_internal_arith_v_sat_pk4_u4_u8_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a);

// gfx950 scaled widening. A and B each use one VGPR; B's exponent selects 2^(exponent-127),
// including exponent zero. Exponent 255 and input NaNs emit negative canonical quiet NaNs (-qNaN).
// B's sign and fraction do not affect the scale. FP8 is OCP E4M3FN, BF8 is E5M2, and FP4 is E2M1.
// Single forms select A's byte with CVT_BYTE_*; packed FP4 selects a byte of two nibbles, while
// packed FP8/BF8 selects a half with HIGH_A. Packed FP32 writes two VGPRs; packed F16/BF16 writes
// one. Single F16 writes the HIGH_D half of one VGPR, preserving the other half. Single FP32
// writes one VGPR. Output subnormals honor FP_FLUSH_OUTPUT_DENORMALS, and
// RJ_INTERNAL_ARITH_FP16_OVFL is accepted and ignored; other guest FP controls in flags (such as
// rounding modes) or unsupported instruction_flags (such as RJ_INTERNAL_ARITH_ALU_CLAMP) return
// RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS and leave D unchanged. Loose, bit_exact_best_effort, and
// bit_exact_strict succeed on all forms. bit_exact_strict_with_fp_status succeeds on BF16
// destinations (zero TRAPSTS across all 8 Wave 4A MODE presets on MI350X) and returns
// RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS on F32/F16 destinations (which latch
// OVERFLOW/UNDERFLOW/INEXACT in TRAPSTS without a status output parameter). Inactive lanes are
// preserved and operands may overlap.
int rj_internal_arith_v_cvt_scalef32_pk_f32_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_f32_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_f32_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_f32_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_f32_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_f32_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_f32_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_f32_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_f32_fp4_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_f32_fp4_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_f16_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_f16_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_f16_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_f16_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_f16_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_f16_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_f16_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_f16_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_f16_fp4_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_f16_fp4_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_bf16_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_bf16_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_bf16_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_bf16_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_bf16_fp4_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_bf16_fp4_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);

// gfx950 wide scaled FP6/BF6 widening. A holds 32 little-endian six-bit values across six VGPRs; B
// is one FP32 scale VGPR (only exponent bits are used). D holds 32 FP32 VGPRs or 16 packed
// FP16/BF16 VGPRs. Inactive lanes retain D; scale exponent 255 writes canonical -qNaN to all 32
// elements. Other scales multiply by 2^(exponent-127), round to nearest-even in the destination
// format, and honor FP_FLUSH_OUTPUT_DENORMALS. RJ_INTERNAL_ARITH_FP16_OVFL is accepted and ignored;
// other guest FP controls in flags or non-zero instruction_flags return
// RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS and leave D unchanged. Source/destination register ranges
// may overlap. Loose, bit_exact_best_effort, and bit_exact_strict succeed on all forms;
// bit_exact_strict_with_fp_status succeeds on PK32 BF16 destinations (zero TRAPSTS across all 8
// Wave 4A MODE presets on MI350X) and returns RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS on
// F32/F16 destinations.
int rj_internal_arith_v_cvt_scalef32_pk32_f32_fp6_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_f32_fp6_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_f16_fp6_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_f16_fp6_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_bf16_fp6_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_bf16_fp6_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_f32_bf6_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_f32_bf6_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_f16_bf6_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_f16_bf6_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_bf16_bf6_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_bf16_bf6_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);

// gfx1250: A holds three VGPRs with sixteen six-bit elements; B holds packed
// E8M0 scale bytes selected by CVT_BYTE. D has sixteen F32 or eight packed
// F16/BF16 VGPRs. Scale255 produces NaNs; inactive lanes preserve D.
int rj_internal_arith_v_cvt_scale_pk16_f32_fp6_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk16_f16_fp6_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk16_bf16_fp6_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk16_f32_bf6_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk16_f16_bf6_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk16_bf16_bf6_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);

// gfx1250 PK8: A holds one FP4 or two FP8/BF8 VGPRs; D holds eight F32
// or four packed F16/BF16 VGPRs. B and CVT_BYTE select an E8M0 scale;
// scale 255 produces a canonical positive NaN, including for NaN inputs.
int rj_internal_arith_v_cvt_scale_pk8_f32_fp4_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                          uint64_t instruction_flags,
                                                          uint32_t *const *d,
                                                          const uint32_t *const *a,
                                                          const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk8_f16_fp4_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                          uint64_t instruction_flags,
                                                          uint32_t *const *d,
                                                          const uint32_t *const *a,
                                                          const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk8_bf16_fp4_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk8_f32_fp8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                          uint64_t instruction_flags,
                                                          uint32_t *const *d,
                                                          const uint32_t *const *a,
                                                          const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk8_f16_fp8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                          uint64_t instruction_flags,
                                                          uint32_t *const *d,
                                                          const uint32_t *const *a,
                                                          const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk8_bf16_fp8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk8_f32_bf8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                          uint64_t instruction_flags,
                                                          uint32_t *const *d,
                                                          const uint32_t *const *a,
                                                          const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk8_f16_bf8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                          uint64_t instruction_flags,
                                                          uint32_t *const *d,
                                                          const uint32_t *const *a,
                                                          const uint32_t *const *b);
int rj_internal_arith_v_cvt_scale_pk8_bf16_bf8_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);

// gfx950 SCALEF32 narrowing to OCP FP8 (E4M3FN) / BF8 (E5M2). The scale's exponent selects division
// by 2^(exponent-127); exponent zero means 2^-127, and exponent 255 or NaN data emits unsigned
// canonical NaN (0xff FP8 / 0xfe BF8). Scale sign/fraction are ignored. PK rounds two inputs to
// nearest-even and writes the HIGH_D half, preserving the other half. PK F32 uses A/B data and C
// scale; PK F16/BF16 uses both halves of A and B scale. SR uses A data (low half for F16/BF16), B
// seed and C scale in source-significand precision, writing the CVT_BYTE_* destination byte while
// preserving the others. Each operand uses one VGPR. Source denormals honor
// FP_FLUSH_INPUT_DENORMALS before scaling, and FP16_OVFL saturates finite overflow and +/-Inf to
// max finite; other guest FP controls in flags or unsupported instruction_flags return
// RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS and leave D unchanged. bit_exact_strict_with_fp_status
// succeeds on BF16-source PK/SR forms (zero TRAPSTS across all 8 Wave 4A MODE presets on MI350X)
// and returns RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS on F32/F16-source forms (which latch
// raw TRAPSTS INVALID 0x01 and INPUT_DENORM 0x02 when DX10_CLAMP is clear).
int rj_internal_arith_v_cvt_scalef32_pk_fp8_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk_fp8_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_fp8_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_fp8_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk_bf8_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk_bf8_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_bf8_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_bf8_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk_fp8_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_fp8_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_fp8_f16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_fp8_f16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk_bf8_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_bf8_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_bf8_f16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_bf8_f16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk_fp8_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_fp8_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_fp8_bf16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_fp8_bf16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk_bf8_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_bf8_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_bf8_bf16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_bf8_bf16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);

// gfx950 scaled packed FP4 (E2M1): each call packs two values into the CVT_BYTE_* byte of D,
// retaining other bytes. Scale rules match scaled FP8: exponent 255, NaN, and infinity saturate to
// signed max finite (+/-6.0), and all other exponents divide by 2^(exponent-127). PK uses
// nearest-even rounding. PK F32 takes A/B data and C scale; PK F16/BF16 takes the two halves of A
// and B scale. SR takes A data, B seed, and C scale in source significand precision; SR F32
// consumes two VGPRs in A, while SR F16/BF16 consumes both halves of one VGPR. Other operands each
// consume one VGPR. The second SR element uses seed (B<<1)^((B>>31)?197:0). Source denormals honor
// FP_FLUSH_INPUT_DENORMALS before scaling, and RJ_INTERNAL_ARITH_FP16_OVFL is accepted and ignored;
// other guest FP controls in flags or unsupported instruction_flags (including
// RJ_INTERNAL_ARITH_ALU_CLAMP; only CVT_BYTE_* is accepted) return
// RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS and leave D unchanged. bit_exact_strict_with_fp_status
// succeeds only on PK_FP4_BF16 (zero TRAPSTS across all 8 Wave 4A MODE presets on MI350X) and
// returns RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS on F32/F16-source forms and SR_PK_FP4_BF16
// (which latch raw TRAPSTS INVALID 0x01 and INPUT_DENORM 0x02 across all 8 MODE presets, including
// when DX10_CLAMP is set).
int rj_internal_arith_v_cvt_scalef32_pk_fp4_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk_fp4_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk_fp4_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_fp4_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_f16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_f16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk_fp4_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk_fp4_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_bf16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_bf16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);

// gfx950 wide scaled FP6/BF6 narrowing writes 32 six-bit codes into six little-endian VGPRs. RNE
// FP32 takes 16 A and 16 B VGPRs, interleaved A0,B0,..., plus scale C. SR FP32 takes 32 A VGPRs,
// seed B and scale C. FP16/BF16 take 16 packed A VGPRs and scale B (RNE), or seed B and scale C
// (SR). Source denormals honor FP_FLUSH_INPUT_DENORMALS before scaling. Only scale exponent bits
// are used: 255, NaN, and infinity saturate to signed max finite, while other exponents divide by
// 2^(exponent-127). SR uses fixed-width source significand precision and advances the supplied seed
// per element locally. Inactive lanes are preserved; source/destination ranges may overlap.
// RJ_INTERNAL_ARITH_FP16_OVFL is accepted and ignored; other guest FP controls in flags or non-zero
// instruction_flags return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS and leave D unchanged.
// bit_exact_strict_with_fp_status succeeds on BF16-source PK32/SR_PK32 forms (zero TRAPSTS across
// all 8 Wave 4A MODE presets on MI350X) and returns RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
// on F32/F16-source forms (which latch raw TRAPSTS INVALID 0x01 and INPUT_DENORM 0x02 across all 8
// MODE presets).
int rj_internal_arith_v_cvt_scalef32_2xpk16_fp6_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_2xpk16_fp6_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk32_fp6_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_fp6_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_f16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_f16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk32_fp6_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_fp6_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_bf16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_bf16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_2xpk16_bf6_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_2xpk16_bf6_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk32_bf6_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_bf6_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_f16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_f16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk32_bf6_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_pk32_bf6_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_bf16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_bf16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);

// gfx1250 Wave32 wide narrowing writes 16 six-bit codes into three VGPRs. A has 16 FP32 or eight
// packed FP16/BF16 VGPRs. RNE reads the scale from B[0]. SR reads the scale from C[0] and advances
// the B[0] seed per element. Bits [30:23] of the scale operand hold the E8M0 divisor. A scale byte
// of 0 is 2^-127; 255 supplies a NaN to the narrowing conversion, which maps NaNs to +0 and tiny
// values below half the minimum subnormal to signed zero. FP16_OVFL is ignored. Every active lane
// writes its result. Sources may overlap D. Loose only; bit_exact_strict and
// bit_exact_strict_with_fp_status are unsupported.
int rj_internal_arith_v_cvt_scalef32_pk16_fp6_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk16_fp6_f32_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk16_fp6_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk16_fp6_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk16_fp6_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                               uint64_t instruction_flags,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk16_fp6_bf16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk16_bf6_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk16_bf6_f32_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk16_bf6_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk16_bf6_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk16_bf6_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                               uint64_t instruction_flags,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk16_bf6_bf16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);

// gfx1250 PK8 narrowing uses the E8M0 scale described above. A has
// eight FP32 or four packed FP16/BF16 VGPRs; D has one FP4 or two FP8/BF8 VGPRs.
// RNE uses B[0] as scale; SR uses B[0] seed/C[0] scale, advancing per element.
// FP8/BF8 use OCP encodings and honor FP16_OVFL saturation; FP4 ignores it.
// EXEC, overlap and semantics support follow the PK16 forms above.
int rj_internal_arith_v_cvt_scalef32_pk8_fp4_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp4_f32_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk8_fp4_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp4_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk8_fp4_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp4_bf16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk8_fp8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp8_f32_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk8_fp8_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp8_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk8_fp8_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp8_bf16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk8_bf8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk8_bf8_f32_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk8_bf8_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk8_bf8_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);
int rj_internal_arith_v_cvt_scalef32_pk8_bf8_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *const *b);
int rj_internal_arith_v_cvt_scalef32_sr_pk8_bf8_bf16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c);

// CDNA1/2 (gfx908/gfx90a) callers use these _gfx9 conversion and packing entry points. Exact
// requests remain unsupported. Numeric targets and validation preserve the pre-qualification gfx10
// behavior.
int rj_internal_arith_v_cvt_pk_u8_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_u8_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_i16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_i16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_u16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_u16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f16_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_i32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_i32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_u32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_u32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a);

int rj_internal_arith_v_cvt_i32_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i32_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_floor_i32_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a);

int rj_internal_arith_v_cvt_floor_i32_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a);

int rj_internal_arith_v_cvt_nearest_i32_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a);

int rj_internal_arith_v_cvt_nearest_i32_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a);

int rj_internal_arith_v_cvt_f32_f64_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f32_f64_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f64_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f64_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_f64_i32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_i32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_u32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a);

int rj_internal_arith_v_cvt_f64_u32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a);

int rj_internal_arith_v_cvt_i32_f64_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_i32_f64_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f64_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_u32_f64_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts);

int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);

int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);

int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);

int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a);

int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b);

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b);

int rj_internal_arith_v_pack_b32_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts);

int rj_internal_arith_v_pack_b32_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a,
                                                    const uint32_t *const *b, uint32_t *trapsts);

int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a,
                                                    const uint32_t *const *b, uint32_t *trapsts);

#ifdef __cplusplus
} // extern "C"
#endif

#endif
