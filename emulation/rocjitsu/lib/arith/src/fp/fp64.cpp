// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP64 arithmetic and selection with split-word VGPR operands and guest FP policies.
// Also implements legacy, number-preferring and NaN-propagating min/max selection.
// Owns public entry points and their validation/dispatch policy.

#include "common/alu.h"
#include "common/validation.h"
#include "fp/float_output.h"
#include "fp/fp64_arithmetic_status.h"
#include "fp/fp64_impl.h"
#include "fp/fp64_round.h"
#include "fp/fract_status.h"
#include "fp/frexp_status.h"
#include "fp/minmax_impl.h"
#include "fp/selection_status.h"
#include "math/integral_status.h"
#include "math/sqrt_status.h"
#include "math/unary_f64_exact.h"
#include "math/x86_64/trans_f64_exact.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
using rocjitsu::arith::FpArch;

enum class NativeMathPolicy { None, Inherited, Gfx942Trans, Gfx908Legacy };

// Exact RCP/RSQ/SQRT with the TRANS-unit model; scalar evaluation is the fallback.
template <rocjitsu::arith::Fp64 Op>
[[gnu::noinline]] int fp64_exact(uint64_t flags, uint32_t exec_mask, uint32_t mode,
                                 uint32_t *const *d, const uint32_t *const *a, bool rdna3,
                                 uint32_t *status) {
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                         RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~known,
          RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
              RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
              (rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0))) {
    return error;
  }
  const bool report = rocjitsu::arith::reports_fp_status(flags);
  if (report && !status) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if constexpr (Op == rocjitsu::arith::Fp64::Sqrt) {
    if (report && rocjitsu::arith::sqrt_causes_enabled(rdna3 ? rocjitsu::arith::FpArch::PreGfx12
                                                             : rocjitsu::arith::FpArch::Gfx12,
                                                       flags, mode)) {
      unsigned causes = 0;
      for (uint32_t active = exec_mask; active; active &= active - 1) {
        const unsigned lane = unsigned(__builtin_ctz(active));
        const uint64_t input = (uint64_t(a[1][lane]) << 32) | a[0][lane];
        causes |= rocjitsu::arith::sqrt_input_causes<64>(input, flags, mode);
      }
      *status |= causes;
    }
  } else if (report && rocjitsu::arith::sqrt_causes_enabled(
                           rdna3 ? FpArch::PreGfx12 : FpArch::Gfx12, flags, mode)) {
    // The reciprocal needs its rounded result to distinguish underflow
    // and overflow. Stage both words so crossed source/destination VGPRs alias safely.
    alignas(64) uint32_t lo[32]{}, hi[32]{};
    uint32_t *result[] = {lo, hi};
    if (int error = fp64_exact<Op>(rocjitsu::arith::without_fp_status(flags), exec_mask, mode,
                                   result, a, rdna3, nullptr)) {
      return error;
    }
    uint32_t causes = 0;
    for (uint32_t active = exec_mask; active; active &= active - 1) {
      const unsigned lane = unsigned(__builtin_ctz(active));
      const uint64_t raw = (uint64_t(a[1][lane]) << 32) | a[0][lane];
      const uint64_t value = (uint64_t(hi[lane]) << 32) | lo[lane];
      causes |= rocjitsu::arith::reciprocal_f64_causes<Op == rocjitsu::arith::Fp64::Rsq>(
          raw, value, flags, mode);
    }
    for (uint32_t active = exec_mask; active; active &= active - 1) {
      const unsigned lane = unsigned(__builtin_ctz(active));
      d[0][lane] = lo[lane];
      d[1][lane] = hi[lane];
    }
    *status |= causes;
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if (rdna3) {
    mode = uint32_t(rocjitsu::arith::rdna3_output_modifiers(flags, mode));
  }
  // gfx11 preserves signaling NaNs when IEEE mode is clear.
  const bool quiet_snan = !rdna3 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);

#if defined(RJ_INTERNAL_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::trans_f64_exact_x86_64_v4(Op, flags, exec_mask, mode, d, a, quiet_snan);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_INTERNAL_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::trans_f64_exact_x86_64_v3(Op, flags, exec_mask, mode, d, a, quiet_snan);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  uint64_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    result[lane] = rocjitsu::arith::trans_f64_exact_value<Op>(
        flags, mode, a[0][lane] | (uint64_t(a[1][lane]) << 32), quiet_snan);
  }
  // Stage both halves before any destination write, including cross-half aliases.
  for (int reg = 0; reg < 2; ++reg) {
    for (int lane = 0; lane < 32; ++lane) {
      if ((exec_mask >> lane) & 1) {
        d[reg][lane] = uint32_t(result[lane] >> (32 * reg));
      }
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate FP64 arithmetic or selection for the selected lanes. Reject invalid controls before
// changing outputs. AcceptExact marks entry points whose results were checked against their
// architecture's captures (gfx12 and RDNA3 arithmetic and rounding); the RDNA2 FMA entry stays
// loose-only. gfx1250 uses mode 1 to retain NaN priority; explicit Loose may use native NaNs.
template <rocjitsu::arith::Fp64 Op, bool Rdna3 = false, bool Cdna = false, bool AcceptExact = false,
          NativeMathPolicy Policy = NativeMathPolicy::None, bool LegacyRound = false>
int fp64(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags, uint32_t *const *d,
         const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
         uint32_t *status = nullptr) {
  // The RDNA empirical model does not describe CDNA's inherited host-double core.
  constexpr bool NativeMath = Policy != NativeMathPolicy::None;
  if constexpr (!NativeMath &&
                (Op == rocjitsu::arith::Fp64::Rcp || Op == rocjitsu::arith::Fp64::Rsq ||
                 Op == rocjitsu::arith::Fp64::Sqrt)) {
    if (rocjitsu::arith::is_exact(flags)) {
      return fp64_exact<Op>(flags, exec_mask, instruction_flags, d, a, Rdna3, status);
    }
  }
  uint32_t known = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                   RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
  if constexpr (rocjitsu::arith::fp64_sources(Op) >= 2) {
    known |= RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_B;
  }
  if constexpr (rocjitsu::arith::fp64_sources(Op) == 3) {
    known |= RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_C;
  }

  constexpr uint64_t fp_flags = RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_MASK |
                                (Rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
  if (int error = rocjitsu::arith::validate(flags, instruction_flags & ~known, fp_flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    using rocjitsu::arith::Fp64;
    using rocjitsu::arith::FpArch;
    if constexpr (!Cdna && AcceptExact && (Op == Fp64::Add || Op == Fp64::Mul || Op == Fp64::Fma)) {
      if (!exec_mask) {
        return RJ_INTERNAL_ARITH_SUCCESS;
      }
      if (!status) {
        return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
      }
      constexpr FpArch arch = Rdna3 ? FpArch::PreGfx12 : FpArch::Gfx12;
      const uint32_t causes = rocjitsu::arith::fp64_arithmetic_causes<Op, arch>(
          flags, exec_mask, instruction_flags, a, b, c);
      const int error = fp64<Op, Rdna3, Cdna, AcceptExact>(
          rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b, c);
      if (!error) {
        *status |= causes;
      }
      return error;
    }
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if constexpr (!AcceptExact && !rocjitsu::arith::is_selection(Op)) {
    if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
    }
  }
  if constexpr (Rdna3) {
    instruction_flags = uint32_t(rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags));
  }
  if constexpr (Policy == NativeMathPolicy::Gfx942Trans) {
    if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT &&
        !(instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)) {
      // TRANS is qualified for effective positive normal inputs. Use the inherited
      // path when clamp changes the mathematical result, and clamp the TRANS result
      // as well because the approximation can cross the upper bound.
      constexpr uint64_t one = 0x3ff0000000000000ULL;
      constexpr uint32_t sign = 0x80000000U;
      uint32_t trans_mask = 0;
      for (uint32_t active = exec_mask; active; active &= active - 1) {
        const unsigned lane = unsigned(__builtin_ctz(active));
        uint32_t high = a[1][lane];
        if (instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A) {
          high &= ~sign;
        }
        if (instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A) {
          high ^= sign;
        }
        const uint64_t input = (uint64_t(high) << 32) | a[0][lane];
        const bool clamp_noop = Op == rocjitsu::arith::Fp64::Sqrt ? input <= one : input >= one;
        if (high >= 0x00100000U && high < 0x7ff00000U &&
            (!(instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) || clamp_noop)) {
          trans_mask |= uint32_t{1} << lane;
        }
      }
      if (trans_mask) {
        if (int error = fp64_exact<Op>(flags, trans_mask, instruction_flags, d, a, true, status)) {
          return error;
        }
        exec_mask &= ~trans_mask;
      }
    }
  }
  // Signaling NaNs pass through with IEEE mode clear and are quieted with it set, as on gfx11,
  // in the _gfx942 and _gfx950 ADD, MUL, FMA, FMAC and rounding entries (MI300X, MI350X) and in
  // the _gfx942 (MI300A) and _gfx908 RCP/RSQ/SQRT entries. The _gfx908 rounding entries
  // (LegacyRound) and the gfx12/gfx1250 entries (!Rdna3) always quiet, so CDNA2 quiets in CEIL
  // (_gfx908) but not in ADD (_gfx950).
  const bool quiet_snan = LegacyRound || !Rdna3 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
  // gfx1250 FMA rounds OMOD as a fused step. The gfx942/gfx950 FMA cores scale by exponent step,
  // as ADD and MUL do: DIV:2 of a nonzero result below 2^-1021 becomes a zero of its own sign,
  // while a zero or subnormal result becomes +0 (MI300X, MI210, RX 5700 XT).
  constexpr bool fused_omod = Cdna && !Rdna3 && Op == rocjitsu::arith::Fp64::Fma;
  if constexpr (Policy == NativeMathPolicy::Gfx908Legacy) {
    // Older host-double math did not flush inputs or unscaled results. Keep the
    // guest OMOD decision above, then evaluate that inherited raw-input model.
    flags &=
        ~(RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS);
  }
  // CDNA native math obeys guest input flushing. Reciprocal also obeys output
  // flushing; the root cores retain their inherited output policy.
  if constexpr (NativeMath) {
    if constexpr (Op != rocjitsu::arith::Fp64::Rcp) {
      flags &= ~RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
    }
  }
  // RCP overflow is independent of guest ROUND, including output scaling.
  if constexpr (Op == rocjitsu::arith::Fp64::Rcp) {
    flags &= ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  }
  if (exec_mask == 0) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_INTERNAL_ARITH_HAVE_X86_64_V4)
  if constexpr (NativeMath || Op == rocjitsu::arith::Fp64::Rcp ||
                Op == rocjitsu::arith::Fp64::Rsq || Op == rocjitsu::arith::Fp64::Sqrt ||
                Op == rocjitsu::arith::Fp64::Trunc || Op == rocjitsu::arith::Fp64::Ceil ||
                Op == rocjitsu::arith::Fp64::Rndne || Op == rocjitsu::arith::Fp64::Floor ||
                Op == rocjitsu::arith::Fp64::Fract || Op == rocjitsu::arith::Fp64::FrexpMant ||
                Op == rocjitsu::arith::Fp64::Fma || Op == rocjitsu::arith::Fp64::Add ||
                Op == rocjitsu::arith::Fp64::Mul) {
    if (!status && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::fp64_x86_64_v4(Op, flags, exec_mask, instruction_flags, d, a, b, c,
                                      quiet_snan, NativeMath, fused_omod, Cdna && !Rdna3);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_INTERNAL_ARITH_HAVE_X86_64_V4)
  if constexpr (rocjitsu::arith::is_selection(Op)) {
    if (!status && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::selection_f64_x86_64_v4(Op, flags, exec_mask, instruction_flags, d, a, b);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_INTERNAL_ARITH_HAVE_X86_64_V3)
  // AVX2 has no per-instruction directed FP64 ADD/MUL/FMA. Use the inherited integer model for
  // exact arithmetic with directed rounding; Loose may use host nearest rounding.
  constexpr bool directed_arithmetic = Op == rocjitsu::arith::Fp64::Fma ||
                                       Op == rocjitsu::arith::Fp64::Add ||
                                       Op == rocjitsu::arith::Fp64::Mul;
  if ((!directed_arithmetic || !rocjitsu::arith::is_exact(flags) ||
       !(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK)) &&
      !status && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::fp64_x86_64_v3(Op, flags, exec_mask, instruction_flags, d, a, b, c, quiet_snan,
                                    NativeMath, fused_omod, Cdna && !Rdna3);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  uint32_t result[2][32];
  for (int lane = 0; lane < 32; ++lane) {
    double x = rocjitsu::arith::fp64_input(a, lane, instruction_flags), y = 0, z = 0;
    if constexpr (rocjitsu::arith::fp64_sources(Op) >= 2) {
      y = rocjitsu::arith::fp64_input(b, lane, instruction_flags >> 1);
    }
    if constexpr (rocjitsu::arith::fp64_sources(Op) == 3) {
      z = rocjitsu::arith::fp64_input(c, lane, instruction_flags >> 2);
    }
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      x = rocjitsu::arith::fp64_flush_denorm(x);
      y = rocjitsu::arith::fp64_flush_denorm(y);
      z = rocjitsu::arith::fp64_flush_denorm(z);
    }
    const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
    double value;
    if constexpr (Op == rocjitsu::arith::Fp64::Add || Op == rocjitsu::arith::Fp64::Mul) {
      const uint64_t xb = rocjitsu::arith::double_bits(x), yb = rocjitsu::arith::double_bits(y);
      constexpr uint64_t exponent = 0x7ff0000000000000ULL;
      if (rounding && (xb & exponent) != exponent && (yb & exponent) != exponent) {
        // Express ADD as A*1+B and MUL as A*B+signed-zero; the latter preserves
        // the product sign when both terms are zero.
        const uint64_t multiplier = Op == rocjitsu::arith::Fp64::Add ? 0x3ff0000000000000ULL : yb;
        const uint64_t addend =
            Op == rocjitsu::arith::Fp64::Add ? yb : (xb ^ yb) & 0x8000000000000000ULL;
        value = rocjitsu::arith::as_double(
            rocjitsu::arith::fma_finite_f64(xb, multiplier, addend, rounding));
      } else {
        value = Op == rocjitsu::arith::Fp64::Add ? x + y : x * y;
      }
      value = rocjitsu::arith::fp64_nan_priority<false>(value, x, y, 0, quiet_snan);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Fma) {
      const uint64_t xb = rocjitsu::arith::double_bits(x), yb = rocjitsu::arith::double_bits(y),
                     zb = rocjitsu::arith::double_bits(z);
      constexpr uint64_t exponent = 0x7ff0000000000000ULL;
      value =
          rounding && (xb & exponent) != exponent && (yb & exponent) != exponent &&
                  (zb & exponent) != exponent
              ? rocjitsu::arith::as_double(rocjitsu::arith::fma_finite_f64(xb, yb, zb, rounding))
              : __builtin_fma(x, y, z);
      value = rocjitsu::arith::fp64_nan_priority<true>(value, x, y, z, quiet_snan);
    }
    if constexpr (!(Cdna && !Rdna3) &&
                  (Op == rocjitsu::arith::Fp64::Mul || Op == rocjitsu::arith::Fp64::Fma)) {
      // Products judge tininess after rounding, so a result that reaches the smallest normal
      // only on the subnormal grid still flushes, and OMOD zeroes it even when MODE keeps
      // denormals. ADD results are exact on the subnormal grid and never need this. The
      // gfx942/gfx950 cores follow the same rule on MI350X; gfx1250 keeps its own policy.
      if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ||
          (instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)) {
        value = rocjitsu::arith::as_double(rocjitsu::arith::fma_flush_tiny_f64(
            rocjitsu::arith::double_bits(value), rocjitsu::arith::double_bits(x),
            rocjitsu::arith::double_bits(y), rocjitsu::arith::double_bits(z), rounding));
      }
    }
    if constexpr (Op == rocjitsu::arith::Fp64::MinLegacyCdna ||
                  Op == rocjitsu::arith::Fp64::MaxLegacyCdna ||
                  Op == rocjitsu::arith::Fp64::MinLegacy ||
                  Op == rocjitsu::arith::Fp64::MaxLegacy) {
      value = rocjitsu::arith::minmax_legacy < Op == rocjitsu::arith::Fp64::MaxLegacy ||
              Op == rocjitsu::arith::Fp64::MaxLegacyCdna,
      Op != rocjitsu::arith::Fp64::MinLegacyCdna &&
          Op !=
              rocjitsu::arith::Fp64::MaxLegacyCdna > (x, y, flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::MinNum) {
      value = rocjitsu::arith::minmax<false, false>(x, y);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::MaxNum) {
      value = rocjitsu::arith::minmax<true, false>(x, y);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Minimum) {
      value = rocjitsu::arith::minmax<false, true>(x, y);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Maximum) {
      value = rocjitsu::arith::minmax<true, true>(x, y);
    }
    if constexpr (rocjitsu::arith::integral_fp64(Op)) {
      if (status) {
        *status |= rocjitsu::arith::integral_causes<64>(
            rocjitsu::arith::double_bits(x), (exec_mask >> lane) & 1, flags, instruction_flags);
      }
    }
    if constexpr (Op == rocjitsu::arith::Fp64::FrexpMant) {
      if (status) {
        *status |= rocjitsu::arith::frexp_causes(
            rocjitsu::arith::classify_input<64>(rocjitsu::arith::double_bits(x)),
            (exec_mask >> lane) & 1, flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
      }
      uint64_t magnitude = rocjitsu::arith::double_bits(x) & 0x7fffffffffffffffULL;
      // Retain NaN quieting and payload.
      if (magnitude > 0x7ff0000000000000ULL && quiet_snan) {
        x = rocjitsu::arith::as_double(rocjitsu::arith::double_bits(x) | 0x0008000000000000ULL);
      }
      int exponent;
      value =
          magnitude == 0 || magnitude >= 0x7ff0000000000000ULL ? x : __builtin_frexp(x, &exponent);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Trunc) {
      value = __builtin_trunc(x);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Ceil) {
      value = __builtin_ceil(x);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Rndne) {
      value = rocjitsu::arith::fp64_rndne(x);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Floor) {
      value = __builtin_floor(x);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Sqrt) {
      value = __builtin_sqrt(x);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Rcp) {
      value = 1.0 / x;
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Rsq) {
      value = 1.0 / __builtin_sqrt(x);
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Fract) {
      const uint64_t bits = rocjitsu::arith::double_bits(x);
      // FRACT rounds the subtraction in the guest mode, then caps its range.
      value = rounding && (bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL
                  ? rocjitsu::arith::as_double(rocjitsu::arith::fma_finite_f64(
                        bits, 0x3ff0000000000000ULL,
                        rocjitsu::arith::double_bits(-__builtin_floor(x)), rounding))
                  : x - __builtin_floor(x);
      if ((bits & 0x7fffffffffffffffULL) == 0x7ff0000000000000ULL) {
        value = rocjitsu::arith::as_double(0xfff8000000000000ULL);
      }
      double limit = rocjitsu::arith::as_double(0x3fefffffffffffffULL);
      // GPU FRACT canonicalizes a zero fractional part, including round-down.
      if (value == 0) {
        value = 0;
      }
      if (value > limit) {
        value = limit;
      }
    }
    if constexpr (Op == rocjitsu::arith::Fp64::Trunc || Op == rocjitsu::arith::Fp64::Ceil ||
                  Op == rocjitsu::arith::Fp64::Floor || Op == rocjitsu::arith::Fp64::Rndne ||
                  Op == rocjitsu::arith::Fp64::Fract) {
      // Integral rounding and FRACT return a NaN source, quieted unless quiet_snan is clear,
      // before output scaling.
      uint64_t bits = rocjitsu::arith::double_bits(x);
      if ((bits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL) {
        value = rocjitsu::arith::as_double(bits | (quiet_snan ? 0x0008000000000000ULL : 0));
      }
    }
    if constexpr (NativeMath) {
      // The inherited SQRT/RSQ model returns a positive default NaN for negative inputs.
      if constexpr (Op == rocjitsu::arith::Fp64::Sqrt || Op == rocjitsu::arith::Fp64::Rsq) {
        if (x < 0) {
          value = rocjitsu::arith::as_double(0x7ff8000000000000ULL);
        }
      }
      // Preserve the source payload with the generation's IEEE quieting policy.
      const uint64_t bits = rocjitsu::arith::double_bits(x);
      if ((bits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL) {
        value = rocjitsu::arith::as_double(bits | (quiet_snan ? 0x0008000000000000ULL : 0));
      }
    }
    const bool preserve_nan =
        (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
        (rocjitsu::arith::double_bits(value) & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL;
    if constexpr (rocjitsu::arith::is_selection(Op)) {
      value = rocjitsu::arith::as_double(rocjitsu::arith::selection_output<64>(
          rocjitsu::arith::double_bits(value), instruction_flags, flags));
    } else {
      const uint32_t output_mode =
          preserve_nan ? instruction_flags & ~RJ_INTERNAL_ARITH_ALU_CLAMP : instruction_flags;
      if constexpr (NativeMath) {
        value = rocjitsu::arith::fp64_native_math_output(value, output_mode);
      } else {
        if constexpr (fused_omod) {
          // The fused result is guest-flushed before its separate OMOD rounding.
          if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) {
            value = rocjitsu::arith::fp64_flush_denorm(value);
          }
        }
        value = rocjitsu::arith::fp64_output(
            value, output_mode, unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24),
            fused_omod);
      }
    }
    // Selection preserves a selected subnormal; arithmetic/unary outputs flush.
    constexpr bool selection = rocjitsu::arith::is_selection(Op);
    if (!selection && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
      value = rocjitsu::arith::fp64_flush_denorm(value);
    }
    uint64_t bits = rocjitsu::arith::double_bits(value);
    result[0][lane] = uint32_t(bits);
    result[1][lane] = uint32_t(bits >> 32);
  }
  // Stage both halves before any destination write, including cross-half aliases.
  for (int reg = 0; reg < 2; ++reg) {
    for (int lane = 0; lane < 32; ++lane) {
      if ((exec_mask >> lane) & 1) {
        d[reg][lane] = result[reg][lane];
      }
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate FP64 arithmetic or selection for Wave64. Reject invalid controls before changing
// outputs.
template <rocjitsu::arith::Fp64 Op, bool Rdna3 = false, bool Cdna = false, bool AcceptExact = false,
          NativeMathPolicy Policy = NativeMathPolicy::None, bool LegacyRound = false>
int fp64_wave64(uint64_t flags, uint64_t exec_mask, uint32_t instruction_flags, uint32_t *const *d,
                const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
                uint32_t *status = nullptr) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = fp64<Op, Rdna3, Cdna, AcceptExact, Policy, LegacyRound>(
          flags, 0, instruction_flags, nullptr, nullptr, nullptr, nullptr, status)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  for (int half = 0; half < 2; ++half) {
    uint32_t *dest[] = {d[0] + half * 32, d[1] + half * 32};
    const uint32_t *x[] = {a[0] + half * 32, a[1] + half * 32};
    const uint32_t *y[2] = {}, *z[2] = {};
    if constexpr (rocjitsu::arith::fp64_sources(Op) >= 2) {
      for (int word = 0; word < 2; ++word) {
        y[word] = b[word] + half * 32;
      }
    }
    if constexpr (rocjitsu::arith::fp64_sources(Op) == 3) {
      for (int word = 0; word < 2; ++word) {
        z[word] = c[word] + half * 32;
      }
    }
    if (int error = fp64<Op, Rdna3, Cdna, AcceptExact, Policy, LegacyRound>(
            flags, uint32_t(exec_mask >> (half * 32)), instruction_flags, dest, x, y, z, status)) {
      return error;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

template <rocjitsu::arith::Fp64 Op, FpArch Arch, bool Report, typename Mask>
int trans_f64(uint64_t flags, Mask exec, uint64_t encoded, uint32_t *const *d,
              const uint32_t *const *a, uint32_t *status) {
  constexpr bool pre_gfx12 = Arch == FpArch::PreGfx12;
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (encoded >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if constexpr (Report) {
    if (rocjitsu::arith::reports_fp_status(flags) && !status) {
      if (exec) {
        return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
      }
      flags = rocjitsu::arith::without_fp_status(flags);
    }
  }
  if constexpr (sizeof(Mask) == 4) {
    return fp64<Op, pre_gfx12>(flags, exec, uint32_t(encoded), d, a, nullptr, nullptr,
                               Report ? status : nullptr);
  } else {
    return fp64_wave64<Op, pre_gfx12>(flags, exec, uint32_t(encoded), d, a, nullptr, nullptr,
                                      Report ? status : nullptr);
  }
}

// CDNA unary rounding with gfx11 NaN quieting (IEEE mode) and output controls.
template <rocjitsu::arith::Fp64 Op, bool AcceptExact = false, typename Mask>
int cdna_unary(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d,
               const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (mode >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if constexpr (sizeof(Mask) == 4) {
    return fp64<Op, true, true, AcceptExact>(flags, exec_mask, mode, d, a, nullptr, nullptr);
  } else {
    return fp64_wave64<Op, true, true, AcceptExact>(flags, exec_mask, mode, d, a, nullptr, nullptr);
  }
}
} // namespace

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_add_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Add, true, false, true>(flags, exec_mask, instruction_flags, d,
                                                             a, b, nullptr, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_add_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Add, false, false, true>(flags, exec_mask, instruction_flags,
                                                              d, a, b, nullptr, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_mul_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Mul, true, false, true>(flags, exec_mask, instruction_flags, d,
                                                             a, b, nullptr, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_mul_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Mul, false, false, true>(flags, exec_mask, instruction_flags,
                                                              d, a, b, nullptr, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fma_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Fma, true, false, true>(flags, exec_mask, instruction_flags, d,
                                                             a, b, c, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fma_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Fma, false, false, true>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64<rocjitsu::arith::Fp64::Trunc, false, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_trunc_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a,
                                              [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Trunc, false, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64<rocjitsu::arith::Fp64::Ceil, false, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_ceil_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Ceil, false, false, true>(flags, exec_mask, instruction_flags,
                                                               d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64<rocjitsu::arith::Fp64::Rndne, false, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_rndne_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a,
                                              [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Rndne, false, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64<rocjitsu::arith::Fp64::Floor, false, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_floor_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a,
                                              [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Floor, false, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fract_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a,
                                              [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Fract, false, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, nullptr, nullptr);
}

int rj_internal_arith_v_fract_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_fract64<false>(flags, exec_mask, instruction_flags, d, a,
                                              excp_flag_user,
                                              rj_internal_arith_v_fract_f64_w32_gfx1250);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  return trans_f64<rocjitsu::arith::Fp64::Sqrt, FpArch::Gfx12, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  return trans_f64<rocjitsu::arith::Fp64::Rcp, FpArch::Gfx12, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  return trans_f64<rocjitsu::arith::Fp64::Rsq, FpArch::Gfx12, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_min_num_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::MinNum>(flags, exec_mask, instruction_flags, d, a, b, nullptr);
}

int rj_internal_arith_v_min_num_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<64, false, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_min_num_f64_w32_gfx1250);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_max_num_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::MaxNum>(flags, exec_mask, instruction_flags, d, a, b, nullptr);
}

int rj_internal_arith_v_max_num_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<64, false, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_max_num_f64_w32_gfx1250);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_minimum_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Minimum>(flags, exec_mask, instruction_flags, d, a, b,
                                              nullptr);
}

int rj_internal_arith_v_minimum_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<64, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_minimum_f64_w32_gfx1250);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_maximum_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Maximum>(flags, exec_mask, instruction_flags, d, a, b,
                                              nullptr);
}

int rj_internal_arith_v_maximum_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<64, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_maximum_f64_w32_gfx1250);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::resolve_frexp_flags<false>(flags, exec_mask, instruction_flags,
                                                              excp_flag_user)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::FrexpMant, false, false, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, nullptr,
      nullptr, rocjitsu::arith::reports_fp_status(flags) ? excp_flag_user : nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
static int rj_internal_arith_v_min_f64_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::MinLegacy, true>(flags, exec_mask, instruction_flags, d, a, b,
                                                      nullptr);
}

int rj_internal_arith_v_min_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<64, true, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts,
      rj_internal_arith_v_min_f64_w32_numeric);
}

// Evaluate the instruction under its inherited architecture policy.
static int rj_internal_arith_v_max_f64_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::MaxLegacy, true>(flags, exec_mask, instruction_flags, d, a, b,
                                                      nullptr);
}

int rj_internal_arith_v_max_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<64, true, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts,
      rj_internal_arith_v_max_f64_w32_numeric);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_add_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Add, true, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_add_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Add, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_mul_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Mul, true, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_mul_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Mul, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fma_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Fma, true, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fma_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Fma, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64_wave64<rocjitsu::arith::Fp64::Trunc, false, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_trunc_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a,
                                              [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Trunc, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64_wave64<rocjitsu::arith::Fp64::Ceil, false, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_ceil_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Ceil, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64_wave64<rocjitsu::arith::Fp64::Rndne, false, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_rndne_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a,
                                              [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Rndne, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64_wave64<rocjitsu::arith::Fp64::Floor, false, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_floor_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a,
                                              [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Floor, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fract_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a,
                                              [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Fract, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, nullptr);
}

int rj_internal_arith_v_fract_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_fract64<false>(flags, exec_mask, instruction_flags, d, a,
                                              excp_flag_user,
                                              rj_internal_arith_v_fract_f64_w64_gfx1250);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  return trans_f64<rocjitsu::arith::Fp64::Sqrt, FpArch::Gfx12, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  return trans_f64<rocjitsu::arith::Fp64::Rcp, FpArch::Gfx12, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  return trans_f64<rocjitsu::arith::Fp64::Rsq, FpArch::Gfx12, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_min_num_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::MinNum>(flags, exec_mask, instruction_flags, d, a, b,
                                                    nullptr);
}

int rj_internal_arith_v_min_num_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<64, false, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_min_num_f64_w64_gfx1250);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_max_num_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::MaxNum>(flags, exec_mask, instruction_flags, d, a, b,
                                                    nullptr);
}

int rj_internal_arith_v_max_num_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<64, false, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_max_num_f64_w64_gfx1250);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_minimum_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Minimum>(flags, exec_mask, instruction_flags, d, a, b,
                                                     nullptr);
}

int rj_internal_arith_v_minimum_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<64, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_minimum_f64_w64_gfx1250);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_maximum_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Maximum>(flags, exec_mask, instruction_flags, d, a, b,
                                                     nullptr);
}

int rj_internal_arith_v_maximum_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<64, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_maximum_f64_w64_gfx1250);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::resolve_frexp_flags<false>(flags, exec_mask, instruction_flags,
                                                              excp_flag_user)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::FrexpMant, false, false, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, nullptr,
      nullptr, rocjitsu::arith::reports_fp_status(flags) ? excp_flag_user : nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
static int rj_internal_arith_v_min_f64_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::MinLegacy, true>(flags, exec_mask, instruction_flags, d,
                                                             a, b, nullptr);
}

int rj_internal_arith_v_min_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<64, true, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts,
      rj_internal_arith_v_min_f64_w64_numeric);
}

// Evaluate the instruction under its inherited architecture policy.
static int rj_internal_arith_v_max_f64_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::MaxLegacy, true>(flags, exec_mask, instruction_flags, d,
                                                             a, b, nullptr);
}

int rj_internal_arith_v_max_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<64, true, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts,
      rj_internal_arith_v_max_f64_w64_numeric);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f64_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64<rocjitsu::arith::Fp64::Trunc, true, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f64_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64_wave64<rocjitsu::arith::Fp64::Trunc, true, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64<rocjitsu::arith::Fp64::Ceil, true, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64_wave64<rocjitsu::arith::Fp64::Ceil, true, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f64_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64<rocjitsu::arith::Fp64::Rndne, true, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f64_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64_wave64<rocjitsu::arith::Fp64::Rndne, true, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f64_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64<rocjitsu::arith::Fp64::Floor, true, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f64_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        if (mode >> 32) {
          return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
        }
        return fp64_wave64<rocjitsu::arith::Fp64::Floor, true, false, true>(
            rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, nullptr, nullptr,
            status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
static int rj_internal_arith_v_fract_f64_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Fract, true, false, true>(flags, exec_mask, instruction_flags,
                                                               d, a, nullptr, nullptr);
}

int rj_internal_arith_v_fract_f64_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_fract64<true>(flags, exec_mask, instruction_flags, d, a, trapsts,
                                             rj_internal_arith_v_fract_f64_w32_numeric);
}

// Evaluate the instruction under its inherited architecture policy.
static int rj_internal_arith_v_fract_f64_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Fract, true, false, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, nullptr);
}

int rj_internal_arith_v_fract_f64_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_fract64<true>(flags, exec_mask, instruction_flags, d, a, trapsts,
                                             rj_internal_arith_v_fract_f64_w64_numeric);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     [[maybe_unused]] uint32_t *trapsts) {
  return trans_f64<rocjitsu::arith::Fp64::Sqrt, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     [[maybe_unused]] uint32_t *trapsts) {
  return trans_f64<rocjitsu::arith::Fp64::Sqrt, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  return trans_f64<rocjitsu::arith::Fp64::Rcp, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  return trans_f64<rocjitsu::arith::Fp64::Rcp, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  return trans_f64<rocjitsu::arith::Fp64::Rsq, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  return trans_f64<rocjitsu::arith::Fp64::Rsq, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f64_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::resolve_frexp_flags<true>(flags, exec_mask, instruction_flags,
                                                             trapsts)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::FrexpMant, true, false, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, nullptr,
      nullptr, rocjitsu::arith::reports_fp_status(flags) ? trapsts : nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f64_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::resolve_frexp_flags<true>(flags, exec_mask, instruction_flags,
                                                             trapsts)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::FrexpMant, true, false, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, nullptr,
      nullptr, rocjitsu::arith::reports_fp_status(flags) ? trapsts : nullptr);
}

// Fused A*B+D, retaining the gfx942 FMA rounding and output policy.
int rj_internal_arith_v_fmac_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *state) {
  if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_C)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  // Validation precedes reading the accumulator pointers, including empty EXEC.
  if (int error = rj_internal_arith_v_fma_f64_w32_gfx942(flags, 0, instruction_flags, nullptr,
                                                         nullptr, nullptr, nullptr, state)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const uint32_t *accumulator[] = {d[0], d[1]};
  return fp64<rocjitsu::arith::Fp64::Fma, true, true, true>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, b, accumulator);
}

// Fused A*B+D, retaining the gfx942 FMA rounding and output policy.
int rj_internal_arith_v_fmac_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *state) {
  if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_C)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  // Validation precedes reading the accumulator pointers, including empty EXEC.
  if (int error = rj_internal_arith_v_fma_f64_w64_gfx942(flags, 0, instruction_flags, nullptr,
                                                         nullptr, nullptr, nullptr, state)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const uint32_t *accumulator[] = {d[0], d[1]};
  return fp64_wave64<rocjitsu::arith::Fp64::Fma, true, true, true>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, b, accumulator);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_internal_arith_v_fmac_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *state) {
  return rj_internal_arith_v_fmac_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a, b,
                                                 state);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_internal_arith_v_fmac_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *state) {
  return rj_internal_arith_v_fmac_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a, b,
                                                 state);
}

// Fused A*B+D, retaining the inherited FMA rounding and output policy.
int rj_internal_arith_v_fmac_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *state) {
  if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_C)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  // Validation precedes reading the accumulator pointers, including empty EXEC.
  if (int error = rj_internal_arith_v_fma_f64_w32_gfx12(flags, 0, instruction_flags, nullptr,
                                                        nullptr, nullptr, nullptr, state)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const uint32_t *accumulator[] = {d[0], d[1]};

  return fp64<rocjitsu::arith::Fp64::Fma, false, true>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, b, accumulator);
}

namespace {
// Expand the uniform literal into the existing split-VGPR FMA representation.
template <bool Multiply>
int literal_fma64(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                  uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
                  uint64_t literal, uint32_t *state) {
  if (instruction_flags) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = rj_internal_arith_v_fma_f64_w32_gfx1250(flags, 0, 0, nullptr, nullptr, nullptr,
                                                          nullptr, state)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  uint32_t words[2][32];
  for (int lane = 0; lane < 32; ++lane) {
    words[0][lane] = uint32_t(literal);
    words[1][lane] = uint32_t(literal >> 32);
  }
  const uint32_t *uniform[] = {words[0], words[1]};
  return rj_internal_arith_v_fma_f64_w32_gfx1250(flags, exec_mask, 0, d, a, Multiply ? uniform : b,
                                                 Multiply ? b : uniform, state);
}
} // namespace

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fmamk_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint64_t literal,
                                              const uint32_t *const *b, uint32_t *state) {
  return literal_fma64<true>(flags, exec_mask, instruction_flags, d, a, b, literal, state);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fmaak_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint64_t literal, uint32_t *state) {
  return literal_fma64<false>(flags, exec_mask, instruction_flags, d, a, b, literal, state);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Rcp, true, false, false, NativeMathPolicy::Gfx942Trans>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Rcp, true, false, false, NativeMathPolicy::Gfx942Trans>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Rcp, false, false, false, NativeMathPolicy::Inherited>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Rsq, true, false, false, NativeMathPolicy::Gfx942Trans>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Rsq, true, false, false, NativeMathPolicy::Gfx942Trans>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Rsq, false, false, false, NativeMathPolicy::Inherited>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Sqrt, true, false, false, NativeMathPolicy::Gfx942Trans>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Sqrt, true, false, false,
                     NativeMathPolicy::Gfx942Trans>(flags, exec_mask, uint32_t(instruction_flags),
                                                    d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Sqrt, false, false, false, NativeMathPolicy::Inherited>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

namespace {
template <typename Call, typename Mask>
int gfx950_trans_f64(Call call, uint64_t flags, Mask exec_mask, uint64_t instruction_flags,
                     uint32_t *const *d, const uint32_t *const *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  const uint64_t semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (rocjitsu::arith::reports_fp_status(flags) && exec_mask && !trapsts) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint64_t omod = instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_MASK;
  const uint64_t round = flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  const bool active_omod = omod && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) &&
                           !(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
  const bool captured_omod = omod != RJ_INTERNAL_ARITH_ALU_OMOD_4;
  const bool captured_active_omod =
      captured_omod && (!round || (round == RJ_INTERNAL_ARITH_FP_ROUND_ZERO &&
                                   (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)));
  const bool uncaptured_active = active_omod && !captured_active_omod;
  const bool uncaptured_status =
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS && !captured_omod;
  if (uncaptured_active || uncaptured_status) {
    const uint64_t check_flags =
        (flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
    if (int error = call(check_flags, 0, instruction_flags, nullptr, nullptr, nullptr)) {
      return error;
    }
    if (uncaptured_active) {
      if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
          semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
        return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
      }
      if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
        flags = (flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE;
      }
    } else {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
  }
  return call(flags, exec_mask, instruction_flags, d, a,
              rocjitsu::arith::reports_fp_status(flags) ? trapsts : nullptr);
}
} // namespace

// MI350X (gfx950) calibrated FP64 TRANS-unit entry points.
int rj_internal_arith_v_rcp_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_trans_f64(trans_f64<rocjitsu::arith::Fp64::Rcp, FpArch::PreGfx12, true, uint32_t>,
                          flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rcp_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_trans_f64(trans_f64<rocjitsu::arith::Fp64::Rcp, FpArch::PreGfx12, true, uint64_t>,
                          flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rsq_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_trans_f64(trans_f64<rocjitsu::arith::Fp64::Rsq, FpArch::PreGfx12, true, uint32_t>,
                          flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rsq_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_trans_f64(trans_f64<rocjitsu::arith::Fp64::Rsq, FpArch::PreGfx12, true, uint64_t>,
                          flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sqrt_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_trans_f64(trans_f64<rocjitsu::arith::Fp64::Sqrt, FpArch::PreGfx12, true, uint32_t>,
                          flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sqrt_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_trans_f64(trans_f64<rocjitsu::arith::Fp64::Sqrt, FpArch::PreGfx12, true, uint64_t>,
                          flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_mul_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Mul, true, true, true>(flags, exec_mask, instruction_flags, d,
                                                            a, b, nullptr);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_internal_arith_v_mul_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_mul_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a, b,
                                                trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_mul_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Mul, false, true>(flags, exec_mask, instruction_flags, d, a, b,
                                                       nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_mul_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Mul, true, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_internal_arith_v_mul_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_mul_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a, b,
                                                trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_mul_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Mul, false, true>(flags, exec_mask, instruction_flags,
                                                              d, a, b, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fma_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Fma, true, true, true>(flags, exec_mask, instruction_flags, d,
                                                            a, b, c);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_internal_arith_v_fma_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_fma_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a, b, c,
                                                trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fma_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Fma, false, true>(flags, exec_mask, instruction_flags, d, a, b,
                                                       c);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fma_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Fma, true, true, true>(flags, exec_mask,
                                                                   instruction_flags, d, a, b, c);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_internal_arith_v_fma_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_fma_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a, b, c,
                                                trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fma_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Fma, false, true>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_add_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Add, true, true, true>(flags, exec_mask, instruction_flags, d,
                                                            a, b, nullptr);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_internal_arith_v_add_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_add_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a, b,
                                                trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_add_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Add, false, true>(flags, exec_mask, instruction_flags, d, a, b,
                                                       nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_add_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Add, true, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_internal_arith_v_add_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_add_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a, b,
                                                trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_add_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Add, false, true>(flags, exec_mask, instruction_flags,
                                                              d, a, b, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_min_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::MinLegacyCdna, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_min_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::MinLegacyCdna, true>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_max_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::MaxLegacyCdna, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_max_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::MaxLegacyCdna, true>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr);
}

// CDNA3 rounding keeps signaling NaNs with IEEE clear, matching MI300X.
int rj_internal_arith_v_trunc_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::Trunc, true>(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_trunc_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::Trunc, true>(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_trunc_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_trunc_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                  trapsts);
}

int rj_internal_arith_v_trunc_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_trunc_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                  trapsts);
}

int rj_internal_arith_v_ceil_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::Ceil, true>(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_ceil_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::Ceil, true>(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_ceil_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_ceil_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                 trapsts);
}

int rj_internal_arith_v_ceil_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_ceil_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                 trapsts);
}

int rj_internal_arith_v_rndne_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::Rndne, true>(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_rndne_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::Rndne, true>(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_rndne_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_rndne_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                  trapsts);
}

int rj_internal_arith_v_rndne_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_rndne_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                  trapsts);
}

int rj_internal_arith_v_floor_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::Floor, true>(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_floor_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::Floor, true>(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_floor_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_floor_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                  trapsts);
}

int rj_internal_arith_v_floor_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_floor_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                  trapsts);
}

int rj_internal_arith_v_fract_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::Fract, true>(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_fract_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::Fract, true>(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_fract_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_fract_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                  trapsts);
}

int rj_internal_arith_v_fract_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_fract_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                  trapsts);
}

int rj_internal_arith_v_frexp_mant_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::FrexpMant, true>(flags, exec_mask, instruction_flags, d,
                                                            a);
}

int rj_internal_arith_v_frexp_mant_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  return cdna_unary<rocjitsu::arith::Fp64::FrexpMant, true>(flags, exec_mask, instruction_flags, d,
                                                            a);
}

int rj_internal_arith_v_frexp_mant_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_frexp_mant_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                       trapsts);
}

int rj_internal_arith_v_frexp_mant_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  return rj_internal_arith_v_frexp_mant_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                       trapsts);
}

// GFX10.3 FMA uses the captured pre-GFX12 RDNA arithmetic model.
int rj_internal_arith_v_fma_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts) {
  return rj_internal_arith_v_fma_f64_w32(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

// GFX10.3 FMA uses the captured pre-GFX12 RDNA arithmetic model.
int rj_internal_arith_v_fma_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts) {
  return rj_internal_arith_v_fma_f64_w64(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Trunc, true, false, false, NativeMathPolicy::None, true>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Ceil, true, false, false, NativeMathPolicy::None, true>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Rndne, true, false, false, NativeMathPolicy::None, true>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Floor, true, false, false, NativeMathPolicy::None, true>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Trunc, true, false, false, NativeMathPolicy::None,
                     true>(flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Ceil, true, false, false, NativeMathPolicy::None, true>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Rndne, true, false, false, NativeMathPolicy::None,
                     true>(flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Floor, true, false, false, NativeMathPolicy::None,
                     true>(flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (mode >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return fp64<rocjitsu::arith::Fp64::FrexpMant, true, false, false, NativeMathPolicy::None, true>(
      flags, exec_mask, uint32_t(mode), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (mode >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::FrexpMant, true, false, false, NativeMathPolicy::None,
                     true>(flags, exec_mask, uint32_t(mode), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fract_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (mode >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return fp64<rocjitsu::arith::Fp64::Fract, true, false, false, NativeMathPolicy::None, true>(
      flags, exec_mask, uint32_t(mode), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fract_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (mode >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Fract, true, false, false, NativeMathPolicy::None,
                     true>(flags, exec_mask, uint32_t(mode), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Rcp, true, false, false, NativeMathPolicy::Gfx908Legacy>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Rsq, true, false, false, NativeMathPolicy::Gfx908Legacy>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f64_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::Sqrt, true, false, false, NativeMathPolicy::Gfx908Legacy>(
      flags, exec_mask, uint32_t(instruction_flags), d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Rcp, true, false, false,
                     NativeMathPolicy::Gfx908Legacy>(flags, exec_mask, uint32_t(instruction_flags),
                                                     d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Rsq, true, false, false,
                     NativeMathPolicy::Gfx908Legacy>(flags, exec_mask, uint32_t(instruction_flags),
                                                     d, a, nullptr, nullptr);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f64_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a,
                                            [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::Sqrt, true, false, false,
                     NativeMathPolicy::Gfx908Legacy>(flags, exec_mask, uint32_t(instruction_flags),
                                                     d, a, nullptr, nullptr);
}

// Retain the inherited CDNA5 arithmetic and status contract.
int rj_internal_arith_v_frexp_mant_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64<rocjitsu::arith::Fp64::FrexpMant, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, nullptr);
}

int rj_internal_arith_v_frexp_mant_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user) {
  // Bit-exact modes use the RDNA model; the inherited gfx908 one quiets sNaNs with IEEE clear.
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
    return rj_internal_arith_v_frexp_mant_f64_w32_gfx908(flags, exec_mask, instruction_flags, d, a,
                                                         excp_flag_user);
  }
  return rj_internal_arith_v_frexp_mant_f64_w32(flags, exec_mask, instruction_flags, d, a,
                                                excp_flag_user);
}

// Retain the inherited CDNA5 arithmetic and status contract.
int rj_internal_arith_v_frexp_mant_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fp64_wave64<rocjitsu::arith::Fp64::FrexpMant, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, nullptr);
}

int rj_internal_arith_v_frexp_mant_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user) {
  // Bit-exact modes use the RDNA model; the inherited gfx908 one quiets sNaNs with IEEE clear.
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
    return rj_internal_arith_v_frexp_mant_f64_w64_gfx908(flags, exec_mask, instruction_flags, d, a,
                                                         excp_flag_user);
  }
  return rj_internal_arith_v_frexp_mant_f64_w64(flags, exec_mask, instruction_flags, d, a,
                                                excp_flag_user);
}

int rj_internal_arith_v_fract_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts) {
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_fract_f64_w32_gfx908
                           : rj_internal_arith_v_fract_f64_w32;
  return execute(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_fract_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts) {
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_fract_f64_w64_gfx908
                           : rj_internal_arith_v_fract_f64_w64;
  return execute(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// GFX10 initially used the CDNA numeric implementation for these entry points.
int rj_internal_arith_v_add_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  const auto semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ||
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return rj_internal_arith_v_add_f64_w32_gfx950(flags, exec_mask, instruction_flags, d, a, b,
                                                  trapsts);
  }
  return rj_internal_arith_v_add_f64_w32(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_add_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  const auto semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ||
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return rj_internal_arith_v_add_f64_w64_gfx950(flags, exec_mask, instruction_flags, d, a, b,
                                                  trapsts);
  }
  return rj_internal_arith_v_add_f64_w64(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_mul_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  const auto semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ||
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return rj_internal_arith_v_mul_f64_w32_gfx950(flags, exec_mask, instruction_flags, d, a, b,
                                                  trapsts);
  }
  return rj_internal_arith_v_mul_f64_w32(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_mul_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  const auto semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ||
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return rj_internal_arith_v_mul_f64_w64_gfx950(flags, exec_mask, instruction_flags, d, a, b,
                                                  trapsts);
  }
  return rj_internal_arith_v_mul_f64_w64(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_fma_f64_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *trapsts) {
  const auto semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ||
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return rj_internal_arith_v_fma_f64_w32_gfx950(flags, exec_mask, instruction_flags, d, a, b, c,
                                                  trapsts);
  }
  return rj_internal_arith_v_fma_f64_w32(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_internal_arith_v_fma_f64_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *trapsts) {
  const auto semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ||
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return rj_internal_arith_v_fma_f64_w64_gfx950(flags, exec_mask, instruction_flags, d, a, b, c,
                                                  trapsts);
  }
  return rj_internal_arith_v_fma_f64_w64(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}
