// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// IWYU pragma: private, include "rj_arith/rj_arith.h"

#ifndef RJ_ARITH_COMMON_H_
#define RJ_ARITH_COMMON_H_

#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Bits 0..15 of flags belong to rj_cpu/rj_cpu.h (CPU level and reserved feature bits).
// Arithmetic controls start at bit 16.

// Ordered guarantees for floating-point results. BIT_EXACT permits variation in the
// sign and payload of a NaN; its quiet/signaling kind must match the target GPU.
constexpr uint64_t RJ_INTERNAL_ARITH_SEMANTICS_MASK = 3ULL << 16;
constexpr uint64_t RJ_INTERNAL_ARITH_SEMANTICS_LOOSE = 0ULL;
constexpr uint64_t RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT = 1ULL << 16;
constexpr uint64_t RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN = 2ULL << 16;
constexpr uint64_t RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN_FP_STATUS = 3ULL << 16;

// Require the requested guarantee. With this bit clear, use the strongest supported
// level up to the request. Unsupported-level errors in instruction contracts assume STRICT.
// Only a reporting path accesses the guest FP status output.
constexpr uint64_t RJ_INTERNAL_ARITH_STRICT = 1ULL << 18;

// Guest MODE.FP16_OVFL. Availability and effects, including saturation of
// conversion destinations, are specified by each instruction contract.
constexpr uint64_t RJ_INTERNAL_ARITH_FP16_OVFL = 1ULL << 19;

// Flush guest input subnormals to signed zero, independently of host FP settings.
// Availability and mandatory-flush behavior are specified by each instruction's
// contract. Zero preserves inputs where the policy is configurable.
constexpr uint64_t RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS = 1ULL << 20;

// Flush guest output subnormals to signed zero, independently of host FTZ.
// Availability and effects are specified by each instruction's contract. Zero
// preserves outputs where configurable; nonzero OMOD may flush independently.
constexpr uint64_t RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS = 1ULL << 21;

// Guest MODE.IEEE. Availability and effects on OMOD and NaN handling are
// instruction- and architecture-specific; see each entry-point contract.
// This flag never changes the host FP environment.
constexpr uint64_t RJ_INTERNAL_ARITH_FP_IEEE_MODE = 1ULL << 22;

// Disable RDNA3 MODE.DX10_CLAMP for supporting instructions: CLAMP preserves
// NaNs instead of replacing them with +0. Zero retains the default enabled
// policy. Availability is instruction-specific; RDNA4 does not expose this mode.
constexpr uint64_t RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF = 1ULL << 23;

// Guest rounding for supporting arithmetic APIs. This is an
// enumeration: nearest-even (zero), toward +infinity, toward -infinity, toward
// zero. Loose paths may ignore it and retain SIMD dispatch. No host FP changes.
constexpr uint64_t RJ_INTERNAL_ARITH_FP_ROUND_MASK = 3ULL << 24;
constexpr uint64_t RJ_INTERNAL_ARITH_FP_ROUND_UP = 1ULL << 24;
constexpr uint64_t RJ_INTERNAL_ARITH_FP_ROUND_DOWN = 2ULL << 24;
constexpr uint64_t RJ_INTERNAL_ARITH_FP_ROUND_ZERO = 3ULL << 24;

// FP16 input-denormal override for supporting mixed-format instructions. This
// is an enumeration: zero inherits RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS; one flushes;
// two preserves. Three is invalid. FP32 inputs retain the common policy.
constexpr uint64_t RJ_INTERNAL_ARITH_FP_INPUT_DENORMALS_F16_MASK = 3ULL << 26;
constexpr uint64_t RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16 = 1ULL << 26;
constexpr uint64_t RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16 = 2ULL << 26;

// FP32 intermediate rounding for mixed instructions that round again to FP16.
// Uses the same enumeration as FP_ROUND_MASK, which controls the final result.
// Availability is instruction-specific; no host FP controls are changed.
constexpr uint64_t RJ_INTERNAL_ARITH_FP_ROUND_INTERMEDIATE_F32_MASK = 3ULL << 28;
constexpr uint64_t RJ_INTERNAL_ARITH_FP_ROUND_INTERMEDIATE_F32_UP = 1ULL << 28;
constexpr uint64_t RJ_INTERNAL_ARITH_FP_ROUND_INTERMEDIATE_F32_DOWN = 2ULL << 28;
constexpr uint64_t RJ_INTERNAL_ARITH_FP_ROUND_INTERMEDIATE_F32_ZERO = 3ULL << 28;

// Status codes returned by instruction emulation functions.
constexpr int RJ_INTERNAL_ARITH_SUCCESS = 0;
constexpr int RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS = 1;
constexpr int RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS = 2;

// Required faithful FP status reporting is unavailable.
constexpr int RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS = 3;

// Names retain ISA mnemonics. Wave and architecture suffixes follow corresponding
// Clang AMDGPU builtins where available, with wave width before architecture.
// Vector APIs always identify wave width; scalar APIs omit it. Shared instruction
// contracts use the same API across architectures.

// EXEC-dependent Wave32 entry points use a 32-bit exec_mask (Wave64 uses 64 bits).
// Scalar, pseudo-scalar, WMMA and SWMMAC instructions ignore EXEC and omit exec_mask.
// Matrix instructions read and write all lanes. Each _w32 VGPR pointer names 32
// contiguous uint32_t lane words; each _w64 pointer names 64. Pointer arrays and
// backing storage must be valid.
// Whole VGPRs may alias; distinct VGPR addresses must not overlap. Sources are
// conceptually read before writes. Inactive destination lanes and all destinations
// on error are unchanged. Arithmetic assumes the default host FP environment:
// nearest-even rounding, denormals enabled, and exceptions masked. Implementations
// never explicitly modify host FP state; ordinary arithmetic may raise sticky flags.

// FP status outputs are appended to the operand list. Modes 0 through 2 do not access these
// pointers: null is allowed and supplied storage remains unchanged. An execution that reports FP
// status requires valid storage. A permissive fallback leaves that storage untouched. Entry points
// assume required storage is valid; they do not check nullness. trapsts (RDNA3) or excp_flag_user
// (RDNA4) accumulates participating-lane FP exception causes with bitwise OR, preserving all
// existing bits. Status storage must not overlap operands unless an instruction explicitly permits
// it. Errors leave status and all other outputs unchanged, including for empty EXEC. Required
// numeric semantics that are unavailable return UNSUPPORTED_SEMANTICS; required FP status reporting
// that is unavailable returns UNSUPPORTED_FP_STATUS. All four levels are valid with either
// strictness setting. Ordinary results, including comparison masks and SCC, are required in every
// mode. Explicit register writes and non-FP side effects have separate contracts.

// DPP8 permutes source A within each group of eight lanes before arithmetic
// modifiers. Pack eight 3-bit lane indices into bits 40..63, index 0 first, and
// set RJ_INTERNAL_ARITH_DPP8. Without FI, an inactive source supplies positive zero; FI reads
// its stored value. Inactive destinations remain unchanged. Instruction-family headers
// specify which entry points and modifiers support DPP.
constexpr uint64_t RJ_INTERNAL_ARITH_DPP8 = 1ULL << 32;
constexpr uint64_t RJ_INTERNAL_ARITH_DPP_FI = 1ULL << 33;
constexpr uint32_t RJ_INTERNAL_ARITH_DPP8_SELECT_SHIFT = 40;
constexpr uint64_t RJ_INTERNAL_ARITH_DPP8_SELECT_MASK = 0xffffffULL << 40;

// DPP16 permutes the same source as DPP8 within 16-lane rows before arithmetic
// modifiers. Select
// exactly one of RJ_INTERNAL_ARITH_DPP8/RJ_INTERNAL_ARITH_DPP16. DPP16 control is the architectural
// 9-bit encoding: quad_perm 0x000..0x0ff; row_shl 0x101..0x10f; row_shr 0x111..0x11f; row_ror
// 0x121..0x12f; row_mirror 0x140; row_half_mirror 0x141; row_share 0x150..0x15f; row_xmask
// 0x160..0x16f. Other controls are invalid. Row/bank fields enable destination rows of 16 lanes and
// banks of four lanes. Use both full MASK constants to enable all destinations; zero fields disable
// writes. FI permits inactive in-range sources. Without a readable source,
// BOUND_CTRL supplies positive zero; otherwise the destination is preserved.
// FI does not permit out-of-range sources. See instruction-family headers for DPP16 support.
constexpr uint64_t RJ_INTERNAL_ARITH_DPP16 = 1ULL << 34;
constexpr uint64_t RJ_INTERNAL_ARITH_DPP_BOUND_CTRL = 1ULL << 35;
constexpr uint32_t RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT = 40;
constexpr uint64_t RJ_INTERNAL_ARITH_DPP_CTRL_MASK = 0x1ffULL << 40;
constexpr uint32_t RJ_INTERNAL_ARITH_DPP_ROW_SHIFT = 49;
constexpr uint64_t RJ_INTERNAL_ARITH_DPP_ROW_MASK = 0xfULL << 49;
constexpr uint32_t RJ_INTERNAL_ARITH_DPP_BANK_SHIFT = 53;
constexpr uint64_t RJ_INTERNAL_ARITH_DPP_BANK_MASK = 0xfULL << 53;

// Arithmetic exception bits shared by RDNA3 TRAPSTS.EXCP[6:0] and RDNA4
// WAVE_EXCP_FLAG_USER[6:0]. Other fields of these registers are not interchangeable.
constexpr uint32_t RJ_INTERNAL_ARITH_EXCEPTION_INVALID = 1U << 0;
constexpr uint32_t RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM = 1U << 1;
constexpr uint32_t RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0 = 1U << 2;
constexpr uint32_t RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW = 1U << 3;
constexpr uint32_t RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW = 1U << 4;
constexpr uint32_t RJ_INTERNAL_ARITH_EXCEPTION_INEXACT = 1U << 5;
constexpr uint32_t RJ_INTERNAL_ARITH_EXCEPTION_INT_DIV0 = 1U << 6;

// Packed source negation: independent for the low and high result calculations.
constexpr uint32_t RJ_INTERNAL_ARITH_PK_NEG_LO_A = 1U << 0;
constexpr uint32_t RJ_INTERNAL_ARITH_PK_NEG_LO_B = 1U << 1;
constexpr uint32_t RJ_INTERNAL_ARITH_PK_NEG_LO_C = 1U << 2;
constexpr uint32_t RJ_INTERNAL_ARITH_PK_NEG_HI_A = 1U << 3;
constexpr uint32_t RJ_INTERNAL_ARITH_PK_NEG_HI_B = 1U << 4;
constexpr uint32_t RJ_INTERNAL_ARITH_PK_NEG_HI_C = 1U << 5;

// Packed output clamp: floats to [0, 1], with NaNs and -0 to +0;
// integer ADD/SUB/MAD saturate to their result range.
constexpr uint32_t RJ_INTERNAL_ARITH_PK_CLAMP = 1U << 6;

// Packed half selectors flip the default choice for each result calculation.
// Zero flags use low inputs for the low result and high inputs for the high one.
// These flags can swap or replicate halves independently for each source.
constexpr uint32_t RJ_INTERNAL_ARITH_PK_LO_A_HIGH = 1U << 7;
constexpr uint32_t RJ_INTERNAL_ARITH_PK_LO_B_HIGH = 1U << 8;
constexpr uint32_t RJ_INTERNAL_ARITH_PK_LO_C_HIGH = 1U << 9;
constexpr uint32_t RJ_INTERNAL_ARITH_PK_HI_A_LOW = 1U << 10;
constexpr uint32_t RJ_INTERNAL_ARITH_PK_HI_B_LOW = 1U << 11;
constexpr uint32_t RJ_INTERNAL_ARITH_PK_HI_C_LOW = 1U << 12;

// Floating ALU source modifiers: ABS precedes NEG.
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_NEG_A = 1U << 0;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_NEG_B = 1U << 1;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_NEG_C = 1U << 2;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_ABS_A = 1U << 3;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_ABS_B = 1U << 4;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_ABS_C = 1U << 5;

// Floating ALU output scaling precedes CLAMP. OMOD is a two-bit enumeration:
// none, multiply by 2, multiply by 4, divide by 2.
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT = 6;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_OMOD_MASK = 3U << RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_OMOD_2 = 1U << 6;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_OMOD_4 = 2U << 6;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_OMOD_HALF = 3U << 6;

// Result clamping where supported: floating results to [0,1] (NaNs become zero),
// integer results to the representable signed/unsigned destination range.
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_CLAMP = 1U << 8;

// True16 source/destination half selectors. Zero selects the low half.
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_HIGH_A = 1U << 9;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_HIGH_B = 1U << 10;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_HIGH_C = 1U << 11;
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_HIGH_D = 1U << 12;

// gfx942/gfx950 FP16 destinations accept inherited SDWA prescaling before rounding.
// Unsuffixed F16-to-F32 accepts it for NaN quieting under active OMOD.
// Source selection and destination byte placement remain separate.
// Unsuffixed BF16 widening accepts inherited output scaling and clamp; _gfx950 BF16
// widening ignores SDWA OMOD while honoring CLAMP in all semantics modes.
// Packed RTZ finalizes already-rounded halves without a second multiplier.
constexpr uint32_t RJ_INTERNAL_ARITH_CVT_SDWA = 1U << 16;
// Select inherited SDWA output processing where the entry point documents support.
// Depending on the instruction, this scales a rounded result or finalizes an already-scaled
// result before CLAMP. Source and destination byte placement remain separate; excludes DPP.
constexpr uint32_t RJ_INTERNAL_ARITH_ALU_SDWA = 1U << 16;

// Mixed FMA source formats: unset means FP32; set means FP16 in the half
// selected by RJ_INTERNAL_ARITH_ALU_HIGH_A/B/C. Half selectors are ignored for FP32 sources.
constexpr uint32_t RJ_INTERNAL_ARITH_MIX_F16_A = 1U << 13;
constexpr uint32_t RJ_INTERNAL_ARITH_MIX_F16_B = 1U << 14;
constexpr uint32_t RJ_INTERNAL_ARITH_MIX_F16_C = 1U << 15;

// Mixed BF16/FP32 FMA uses the same format-selector positions as mixed FP16.
// These names apply to BF16 entry points; they select BF16 rather than FP32.
constexpr uint32_t RJ_INTERNAL_ARITH_MIX_BF16_A = 1U << 13;
constexpr uint32_t RJ_INTERNAL_ARITH_MIX_BF16_B = 1U << 14;
constexpr uint32_t RJ_INTERNAL_ARITH_MIX_BF16_C = 1U << 15;

// Limit detected CPU flags to the highest compiled level at or below max_level.
uint64_t rj_internal_arith_limit_cpu_flags(uint64_t detected_flags, uint64_t max_level);

#ifdef __cplusplus
} // extern "C"
#endif

#endif
