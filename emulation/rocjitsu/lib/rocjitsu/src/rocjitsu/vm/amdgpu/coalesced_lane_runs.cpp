// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/coalesced_lane_runs.h"

#include <algorithm>

namespace rocjitsu::amdgpu::detail {

RJ_NOINLINE void sort_lane_addresses(CoalescedLaneAddress *lanes, uint32_t count) {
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
