// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/coalesced_lane_runs.h"

#include "util/host_target.h"

#include <algorithm>
#include <bit>
#include <cstring>

#if RJ_HOST_HAS_AVX2
#include <immintrin.h>
#endif

namespace rocjitsu::amdgpu::detail {

namespace {
#if RJ_HOST_HAS_AVX2
// Compare partners at distance Step within a vector. The high mask selects
// which lanes receive the larger key in each compare/exchange pair.
template <int Step, int High> inline __m256i exchange(__m256i keys) {
  const __m256i partners = _mm256_setr_epi32(0 ^ Step, 1 ^ Step, 2 ^ Step, 3 ^ Step, 4 ^ Step,
                                             5 ^ Step, 6 ^ Step, 7 ^ Step);
  const __m256i other = _mm256_permutevar8x32_epi32(keys, partners);
  return _mm256_blend_epi32(_mm256_min_epu32(keys, other), _mm256_max_epu32(keys, other), High);
}

template <int Blocks, bool Descending> inline void bitonic_merge(__m256i *keys) {
  if constexpr (Blocks == 1) {
    constexpr int direction = Descending ? 0xff : 0;
    keys[0] = exchange<4, 0xf0 ^ direction>(keys[0]);
    keys[0] = exchange<2, 0xcc ^ direction>(keys[0]);
    keys[0] = exchange<1, 0xaa ^ direction>(keys[0]);
  } else {
    for (int i = 0; i < Blocks / 2; ++i) {
      const auto a = keys[i], b = keys[i + Blocks / 2];
      keys[Descending ? i + Blocks / 2 : i] = _mm256_min_epu32(a, b);
      keys[Descending ? i : i + Blocks / 2] = _mm256_max_epu32(a, b);
    }
    bitonic_merge<Blocks / 2, Descending>(keys);
    bitonic_merge<Blocks / 2, Descending>(keys + Blocks / 2);
  }
}

template <int Blocks, bool Descending> inline void bitonic_sort(__m256i *keys) {
  if constexpr (Blocks == 1) {
    // Form alternating ascending and descending pairs, then groups of four.
    keys[0] = exchange<1, 0x66>(keys[0]);
    keys[0] = exchange<2, 0x3c>(keys[0]);
    keys[0] = exchange<1, 0x5a>(keys[0]);
  } else {
    bitonic_sort<Blocks / 2, false>(keys);
    bitonic_sort<Blocks / 2, true>(keys + Blocks / 2);
  }
  bitonic_merge<Blocks, Descending>(keys);
}

template <int Blocks> void sort_packed(uint32_t *keys) {
  __m256i vectors[Blocks];
  std::memcpy(vectors, keys, sizeof(vectors));
  bitonic_sort<Blocks, false>(vectors);
  std::memcpy(keys, vectors, sizeof(vectors));
}

// Six bits identify a physical lane. When all addresses share their high
// bits, the remaining 26 bits and lane index fit in a single unsigned key.
// Equal addresses imply overlap and will fall back to lane-ordered runs.
bool try_sort_packed(CoalescedLaneAddress *lanes, uint32_t count) {
  if (count < 16 || count > 64)
    return false;
  const uint64_t first = lanes[0].address;
  uint64_t changed = 0;
  uint32_t lane_indices = 0;
  uint32_t keys[64];
  for (uint32_t i = 0; i < count; ++i) {
    changed |= first ^ lanes[i].address;
    lane_indices |= lanes[i].index;
    keys[i] = (uint32_t(lanes[i].address) << 6) | lanes[i].index;
  }
  if ((changed >> 26) || lane_indices >= 64)
    return false;
  const auto size = std::bit_ceil(count);
  std::fill(keys + count, keys + size, UINT32_MAX);
  if (size <= 16)
    sort_packed<2>(keys);
  else if (size <= 32)
    sort_packed<4>(keys);
  else
    sort_packed<8>(keys);
  const uint64_t base = first & (UINT64_MAX << 26);
  for (uint32_t i = 0; i < count; ++i)
    lanes[i] = {base | (keys[i] >> 6), keys[i] & 63};
  return true;
}
#endif
} // namespace

RJ_NOINLINE void sort_lane_addresses(CoalescedLaneAddress *lanes, uint32_t count) {
#if RJ_HOST_HAS_AVX2
  if (try_sort_packed(lanes, count))
    return;
#endif
  std::ranges::sort(lanes, lanes + count,
                    [](const CoalescedLaneAddress &a, const CoalescedLaneAddress &b) {
                      return a.address < b.address;
                    });
}

uint64_t interleaved_row_mask(const uint64_t *addrs, uint32_t rows, uint32_t wf_size,
                              uint32_t stride, MemoryTransactionPolicy transactions) {
  assert(1 < rows && rows < wf_size && wf_size <= 64);
  if (wf_size % rows != 0) {
    return 0;
  }
  const uint64_t width = uint64_t{wf_size / rows} * stride;
  const uint64_t mask = transactions.bytes() - 1;
  for (uint32_t row = 0; row < rows; ++row) {
    // An entire row must fit without wrapping or overlapping another row.
    // Distinct transactions also prevent two adjacent rows from coalescing.
    if ((addrs[row] & mask) + width > transactions.bytes() ||
        (row && (addrs[row - 1] & ~mask) >= (addrs[row] & ~mask))) {
      return 0;
    }
  }
  uint64_t lanes = 1;
  for (uint32_t col = rows; col < wf_size; col += rows) {
    for (uint32_t row = 0; row < rows; ++row) {
      if (addrs[col + row] != addrs[col - rows + row] + stride) {
        return 0;
      }
    }
    lanes |= uint64_t{1} << col;
  }
  return lanes;
}

} // namespace rocjitsu::amdgpu::detail
