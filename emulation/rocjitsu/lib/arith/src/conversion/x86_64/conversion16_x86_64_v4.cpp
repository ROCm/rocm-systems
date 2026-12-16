// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// SIMD conversion with guest rounding and denormal policies shared with scalar execution.
#include "conversion/float_conversion.h"
#include "conversion/x86_64/half_widen.h"
#include "conversion/x86_64/lanes.h"
#include "conversion/x86_64/native.h"

namespace rocjitsu::arith {
// Convert a wave and preserve inactive lanes and unselected destination halves.
template <Conversion16 Op>
void conversion16_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                            const uint32_t *a, bool quiet_nan, bool preserve_half) {
  using V = conversion_simd::Lanes<32>;
  for (int lane = 0; lane < 32; lane += V::size()) {
    V raw(a + lane);
    V result;
    if constexpr (Op == Conversion16::HalfToFloat) {
      result = conversion_simd::half_to_float(raw, flags, mode, quiet_nan);
    } else if constexpr (Op == Conversion16::FloatToHalf || Op == Conversion16::SignedToHalf ||
                         Op == Conversion16::UnsignedToHalf) {
      if ((mode & RJ_INTERNAL_ARITH_CVT_SDWA) && (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)) {
        result = conversion_detail::convert16<Op>(raw, flags, mode, quiet_nan);
      } else if constexpr (Op == Conversion16::FloatToHalf) {
        result = conversion_simd::float_to_half(raw, flags, mode);
      } else {
        result =
            conversion_simd::integer_to_half<Op == Conversion16::UnsignedToHalf>(raw, flags, mode);
      }
    } else {
      result = conversion_detail::convert16<Op>(raw, flags, mode, quiet_nan);
    }
    if constexpr (Op != Conversion16::HalfToFloat) {
      const int shift = (mode & RJ_INTERNAL_ARITH_ALU_HIGH_D) ? 16 : 0;
      if (preserve_half || (mode & RJ_INTERNAL_ARITH_ALU_HIGH_D)) {
        result = (V(d + lane) & V(~(0xffffU << shift))) | (result << shift);
      }
    }
    result.store(d + lane, exec_mask >> lane);
  }
}

template void conversion16_x86_64_v4<Conversion16::SignedToHalf>(uint64_t, uint32_t, uint32_t,
                                                                 uint32_t *, const uint32_t *, bool,
                                                                 bool);
template void conversion16_x86_64_v4<Conversion16::UnsignedToHalf>(uint64_t, uint32_t, uint32_t,
                                                                   uint32_t *, const uint32_t *,
                                                                   bool, bool);
template void conversion16_x86_64_v4<Conversion16::HalfToSigned>(uint64_t, uint32_t, uint32_t,
                                                                 uint32_t *, const uint32_t *, bool,
                                                                 bool);
template void conversion16_x86_64_v4<Conversion16::HalfToUnsigned>(uint64_t, uint32_t, uint32_t,
                                                                   uint32_t *, const uint32_t *,
                                                                   bool, bool);
template void conversion16_x86_64_v4<Conversion16::FloatToHalf>(uint64_t, uint32_t, uint32_t,
                                                                uint32_t *, const uint32_t *, bool,
                                                                bool);
template void conversion16_x86_64_v4<Conversion16::HalfToFloat>(uint64_t, uint32_t, uint32_t,
                                                                uint32_t *, const uint32_t *, bool,
                                                                bool);

} // namespace rocjitsu::arith
