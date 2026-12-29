// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Scalar single-lane writeback helpers; include inside the ISA tier namespace.
#pragma once

static inline uint16_t load_u16(const uint8_t *p) {
  uint16_t v;
  memcpy(&v, p, sizeof(v));
  return v;
}

static inline uint32_t load_u32(const uint8_t *p) {
  uint32_t v;
  memcpy(&v, p, sizeof(v));
  return v;
}

static inline uint64_t load_u64(const uint8_t *p) {
  uint64_t v;
  memcpy(&v, p, sizeof(v));
  return v;
}

static inline void store_u64(uint32_t *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }

template <uint32_t Format, bool ZeroOtherHalf>
inline void store_lane(uint32_t *const *dst, const uint8_t *src, int l) {
  if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B32) {
    dst[0][l] = load_u32(src + static_cast<size_t>(l) * 4);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B64) {
    const uint64_t q = load_u64(src + static_cast<size_t>(l) * 8);
    dst[0][l] = static_cast<uint32_t>(q);
    dst[1][l] = static_cast<uint32_t>(q >> 32);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B96) {
    const uint8_t *s = src + static_cast<size_t>(l) * 12;
    dst[0][l] = load_u32(s);
    dst[1][l] = load_u32(s + 4);
    dst[2][l] = load_u32(s + 8);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B128) {
    const uint8_t *s = src + static_cast<size_t>(l) * 16;
    const uint64_t q0 = load_u64(s);
    const uint64_t q1 = load_u64(s + 8);
    dst[0][l] = static_cast<uint32_t>(q0);
    dst[1][l] = static_cast<uint32_t>(q0 >> 32);
    dst[2][l] = static_cast<uint32_t>(q1);
    dst[3][l] = static_cast<uint32_t>(q1 >> 32);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_U8) {
    dst[0][l] = static_cast<uint32_t>(src[l]);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_I8) {
    dst[0][l] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(src[l])));
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_U16) {
    dst[0][l] = static_cast<uint32_t>(load_u16(src + static_cast<size_t>(l) * 2));
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_I16) {
    dst[0][l] = static_cast<uint32_t>(
        static_cast<int32_t>(static_cast<int16_t>(load_u16(src + static_cast<size_t>(l) * 2))));
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_D16_LO_U8) {
    const uint32_t h = static_cast<uint32_t>(src[l]);
    dst[0][l] = ZeroOtherHalf ? h : ((dst[0][l] & 0xFFFF0000U) | h);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_D16_LO_I8) {
    const uint32_t h =
        static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(src[l]))) & 0xFFFFU;
    dst[0][l] = ZeroOtherHalf ? h : ((dst[0][l] & 0xFFFF0000U) | h);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_D16_LO_B16) {
    const uint32_t h = static_cast<uint32_t>(load_u16(src + static_cast<size_t>(l) * 2));
    dst[0][l] = ZeroOtherHalf ? h : ((dst[0][l] & 0xFFFF0000U) | h);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_D16_HI_U8) {
    const uint32_t h = static_cast<uint32_t>(src[l]) << 16;
    dst[0][l] = ZeroOtherHalf ? h : ((dst[0][l] & 0x0000FFFFU) | h);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_D16_HI_I8) {
    const uint32_t h = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(src[l])))
                       << 16;
    dst[0][l] = ZeroOtherHalf ? h : ((dst[0][l] & 0x0000FFFFU) | h);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_D16_HI_B16) {
    const uint32_t h = static_cast<uint32_t>(load_u16(src + static_cast<size_t>(l) * 2)) << 16;
    dst[0][l] = ZeroOtherHalf ? h : ((dst[0][l] & 0x0000FFFFU) | h);
  }
}

template <uint32_t Format, bool ZeroOtherHalf>
inline void store_active_lanes(uint32_t *const *dst, const uint8_t *src, uint64_t mask) {
  while (mask) {
    const uint64_t next = mask & (mask - 1);
    store_lane<Format, ZeroOtherHalf>(dst, src, trailing(mask));
    if (!next) {
      break;
    }
    store_lane<Format, ZeroOtherHalf>(dst, src, trailing(next));
    mask = next & (next - 1);
  }
}
