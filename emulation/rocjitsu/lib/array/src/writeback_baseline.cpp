// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Portable, bounded reference for lane-major VGPR writeback across all formats.
#include "backends.h"
#include "compiler.h"
#include "rj_array/rj_array.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace rocjitsu::array::baseline {
#include "trailing.h"
#include "writeback_scalar.h"

template <uint32_t Format, bool ZeroOtherHalf>
inline void store_dense(uint32_t *const *dst, const uint8_t *src, int first, int n) {
  if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B32) {
    memcpy(dst[0] + first, src + static_cast<size_t>(first) * 4, static_cast<size_t>(n) * 4);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B64 || Format == RJ_INTERNAL_ARRAY_WB_B128) {
    constexpr size_t kStride = Format == RJ_INTERNAL_ARRAY_WB_B64 ? 8 : 16;
    constexpr int kRegs = Format == RJ_INTERNAL_ARRAY_WB_B64 ? 2 : 4;
    int i = 0;
    for (; i <= n - 2; i += 2) {
      const uint8_t *s0 = src + static_cast<size_t>(first + i) * kStride;
      const uint8_t *s1 = s0 + kStride;
      for (int r = 0; r < kRegs; r += 2) {
        const uint64_t a = load_u64(s0 + static_cast<size_t>(r) * 4);
        const uint64_t b = load_u64(s1 + static_cast<size_t>(r) * 4);
        store_u64(dst[r] + first + i, (a & 0xFFFFFFFFULL) | (b << 32));
        store_u64(dst[r + 1] + first + i, (a >> 32) | (b & 0xFFFFFFFF00000000ULL));
      }
    }
    if (i < n) {
      store_lane<Format, ZeroOtherHalf>(dst, src, first + i);
    }
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_U8 || Format == RJ_INTERNAL_ARRAY_WB_I8 ||
                       Format == RJ_INTERNAL_ARRAY_WB_U16 || Format == RJ_INTERNAL_ARRAY_WB_I16) {
    int i = 0;
    for (; i <= n - 2; i += 2) {
      uint64_t a = 0;
      uint64_t b = 0;
      if constexpr (Format == RJ_INTERNAL_ARRAY_WB_U8) {
        a = src[first + i];
        b = src[first + i + 1];
      } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_I8) {
        a = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(src[first + i])));
        b = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(src[first + i + 1])));
      } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_U16) {
        a = load_u16(src + static_cast<size_t>(first + i) * 2);
        b = load_u16(src + static_cast<size_t>(first + i + 1) * 2);
      } else {
        a = static_cast<uint32_t>(static_cast<int32_t>(
            static_cast<int16_t>(load_u16(src + static_cast<size_t>(first + i) * 2))));
        b = static_cast<uint32_t>(static_cast<int32_t>(
            static_cast<int16_t>(load_u16(src + static_cast<size_t>(first + i + 1) * 2))));
      }
      store_u64(dst[0] + first + i, a | (b << 32));
    }
    if (i < n) {
      store_lane<Format, ZeroOtherHalf>(dst, src, first + i);
    }
  } else {
    for (int i = 0; i < n; ++i) {
      store_lane<Format, ZeroOtherHalf>(dst, src, first + i);
    }
  }
}

template <uint32_t Format, bool ZeroOtherHalf>
inline void run_format(uint32_t *const *dst, const uint8_t *src, int count, uint64_t mask) {
  const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
  if (mask == full) {
    store_dense<Format, ZeroOtherHalf>(dst, src, 0, count);
    return;
  }
  store_active_lanes<Format, ZeroOtherHalf>(dst, src, mask);
}

} // namespace rocjitsu::array::baseline

void rj_array_writeback_lanes_baseline(uint32_t format, uint32_t *const *destinations,
                                       const uint8_t *source, int count, uint64_t element_mask,
                                       uint32_t flags) {
  using namespace rocjitsu::array::baseline;
  const bool zero_other = (flags & RJ_INTERNAL_ARRAY_WB_FLAG_ZERO_OTHER_HALF) != 0;
  switch (format) {
  case RJ_INTERNAL_ARRAY_WB_B32:
    return run_format<RJ_INTERNAL_ARRAY_WB_B32, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_B64:
    return run_format<RJ_INTERNAL_ARRAY_WB_B64, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_B96:
    return run_format<RJ_INTERNAL_ARRAY_WB_B96, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_B128:
    return run_format<RJ_INTERNAL_ARRAY_WB_B128, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_U8:
    return run_format<RJ_INTERNAL_ARRAY_WB_U8, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_I8:
    return run_format<RJ_INTERNAL_ARRAY_WB_I8, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_U16:
    return run_format<RJ_INTERNAL_ARRAY_WB_U16, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_I16:
    return run_format<RJ_INTERNAL_ARRAY_WB_I16, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_LO_U8:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_U8, false>(destinations, source, count,
                                                                   element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_LO_U8, false>(destinations, source,
                                                                          count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_LO_I8:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_D16_LO_I8, true>(destinations, source,
                                                                         count, element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_LO_I8, false>(destinations, source,
                                                                          count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_LO_B16:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_U16, false>(destinations, source, count,
                                                                    element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_LO_B16, false>(destinations, source,
                                                                           count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_HI_U8:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_U8, true>(destinations, source,
                                                                         count, element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_U8, false>(destinations, source,
                                                                          count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_HI_I8:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_I8, true>(destinations, source,
                                                                         count, element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_I8, false>(destinations, source,
                                                                          count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_HI_B16:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_B16, true>(destinations, source,
                                                                          count, element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_B16, false>(destinations, source,
                                                                           count, element_mask);
  default:
    return;
  }
}

void rj_array_gather_b128_baseline(uint32_t *const *destinations, const uint8_t *source,
                                   const uint64_t *offsets, int count) {
  for (int lane = 0; lane < count; ++lane) {
    const uint8_t *row = source + offsets[lane];
    for (unsigned r = 0; r < 4; ++r) {
      destinations[r][lane] = rocjitsu::array::baseline::load_u32(row + r * sizeof(uint32_t));
    }
  }
}
