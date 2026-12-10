// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rj_array/rj_array.h"
#include "rocjitsu/base/host_cpu.h"
#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/vm/amdgpu/memory_transaction.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace rocjitsu::amdgpu {

/// @brief Contiguous bytes supplied by active lanes of one memory instruction.
struct CoalescedLaneRun {
  uint64_t address = 0;
  uint64_t lane_mask = 0;
  uint32_t first_lane = 0;
  uint32_t size = 0;
  bool lane_ordered = true;
};

/// @brief Gather a transaction, clipping lanes split by its boundaries.
inline void gather_lane_run(uint64_t address, uint64_t lane_mask, uint32_t size,
                            const uint64_t *addrs, const uint8_t *lanes, uint32_t stride,
                            uint8_t *bytes) {
  const bool whole_lanes = std::popcount(lane_mask) * stride == size;
  for (uint64_t remaining = lane_mask; remaining; remaining &= remaining - 1) {
    const uint32_t lane = std::countr_zero(remaining);
    if (whole_lanes) {
      std::memcpy(bytes + (addrs[lane] - address), lanes + lane * stride, stride);
      continue;
    }
    const uint32_t lane_offset = address > addrs[lane] ? address - addrs[lane] : 0;
    const uint32_t run_offset = addrs[lane] > address ? addrs[lane] - address : 0;
    const uint32_t count = std::min(stride - lane_offset, size - run_offset);
    std::memcpy(bytes + run_offset, lanes + lane * stride + lane_offset, count);
  }
}

/// @brief Scatter a transaction without overwriting another fragment of a lane.
inline void scatter_lane_run(uint64_t address, uint64_t lane_mask, uint32_t size,
                             const uint64_t *addrs, const uint8_t *bytes, uint32_t stride,
                             uint8_t *lanes) {
  if (std::popcount(lane_mask) * stride == size) {
    const auto scatter = [&](uint32_t width) {
      for (uint64_t remaining = lane_mask; remaining; remaining &= remaining - 1) {
        const uint32_t lane = std::countr_zero(remaining);
        std::memcpy(lanes + lane * width, bytes + (addrs[lane] - address), width);
      }
    };
    // Keep a fixed-size copy for whole 128-bit operands.
    if (stride == 16) {
      scatter(16);
    } else {
      scatter(stride);
    }
    return;
  }
  for (uint64_t remaining = lane_mask; remaining; remaining &= remaining - 1) {
    const uint32_t lane = std::countr_zero(remaining);
    const uint32_t lane_offset = address > addrs[lane] ? address - addrs[lane] : 0;
    const uint32_t run_offset = addrs[lane] > address ? addrs[lane] - address : 0;
    const uint32_t count = std::min(stride - lane_offset, size - run_offset);
    std::memcpy(lanes + lane * stride + lane_offset, bytes + run_offset, count);
  }
}

namespace detail {

/// Address and originating physical lane used by the shared standard sort.
struct CoalescedLaneAddress {
  uint64_t address;
  uint32_t index;
};

/// Share the standard address sort across callback instantiations and keep it out of line.
RJ_NOINLINE void sort_lane_addresses(CoalescedLaneAddress *lanes, uint32_t count);

/// Return the lane mask of the first row of a dense, column-major tile.
/// Rows must occupy distinct transactions. Return zero for other layouts.
uint64_t interleaved_row_mask(const uint64_t *addrs, uint32_t rows, uint32_t wf_size,
                              uint32_t stride, MemoryTransactionPolicy transactions);

/// Visit maximal runs of adjacent active lanes whose addresses are contiguous.
template <typename F>
bool for_each_lane_ordered_run(const uint64_t *addrs, uint64_t lane_mask, uint32_t wf_size,
                               uint32_t stride, F &fn) {
  for (uint64_t remaining = lane_mask; remaining;) {
    const uint32_t first = std::countr_zero(remaining);
    uint32_t last = first;
    uint64_t mask = uint64_t{1} << first;
    remaining &= ~mask;
    while (last + 1 < wf_size && (remaining & (uint64_t{1} << (last + 1))) &&
           addrs[last] <= std::numeric_limits<uint64_t>::max() - stride &&
           addrs[last + 1] == addrs[last] + stride) {
      ++last;
      mask |= uint64_t{1} << last;
      remaining &= ~(uint64_t{1} << last);
    }
    if (!fn(CoalescedLaneRun{.address = addrs[first],
                             .lane_mask = mask,
                             .first_lane = first,
                             .size = (last - first + 1) * stride,
                             .lane_ordered = true})) {
      return false;
    }
  }
  return true;
}

/// Whether `lane`, the first active lane to break ascending disjoint order,
/// proves that the operands overlap or wrap. Active lanes through `previous`
/// are ascending and disjoint, so any overlap among them involves `lane`.
/// A false result means unproven and must fall through to the sorted inspection.
inline bool proves_lane_overlap(const uint64_t *addrs, uint64_t lane_mask, uint32_t previous,
                                uint32_t lane, uint32_t stride) {
  const uint64_t last_start = std::numeric_limits<uint64_t>::max() - (stride - 1);
  const uint64_t address = addrs[lane];
  if (address > last_start || addrs[previous] > last_start) {
    return true;
  }
  for (uint64_t prior = lane_mask & (~uint64_t{0} >> (63 - previous)); prior; prior &= prior - 1) {
    const uint64_t other = addrs[std::countr_zero(prior)];
    if ((address > other ? address - other : other - address) < stride) {
      return true;
    }
  }
  return false;
}

/// Keep sorting and gather/scatter storage off the ordinary contiguous path.
template <typename F>
RJ_NOINLINE bool for_each_reordered_lane_run(const uint64_t *addrs, uint64_t lane_mask,
                                             uint32_t wf_size, uint32_t stride,
                                             MemoryTransactionPolicy transactions, F &fn) {
  using Lane = CoalescedLaneAddress;
  std::array<Lane, 64> lanes;
  uint32_t count = 0;
  bool address_ordered = true;
  for (uint64_t remaining = lane_mask; remaining; remaining &= remaining - 1) {
    const uint32_t lane = std::countr_zero(remaining);
    address_ordered &= count == 0 || lanes[count - 1].address <= addrs[lane];
    lanes[count++] = {addrs[lane], lane};
  }
  if (!address_ordered) {
    sort_lane_addresses(lanes.data(), count);
  }

  // Preserve the existing lane order for overlapping operands. In particular,
  // sorting must not change which lane supplies the final byte of a store.
  bool overlap = false;
  bool split_operands = false;
  const uint64_t transaction_mask = ~uint64_t{transactions.bytes() - 1};
  for (uint32_t i = 0; i < count; ++i) {
    if (lanes[i].address > std::numeric_limits<uint64_t>::max() - (stride - 1) ||
        (i && lanes[i].address - lanes[i - 1].address < stride)) {
      overlap = true;
      break;
    }
    split_operands |= (lanes[i].address & transaction_mask) !=
                      ((lanes[i].address + stride - 1) & transaction_mask);
  }
  if (overlap) {
    return detail::for_each_lane_ordered_run(addrs, lane_mask, wf_size, stride, fn);
  }

  if (split_operands) {
    // A lane may contribute to two transactions. Partition contiguous bytes
    // first, then gather/scatter the intersecting lane fragments. Keep this
    // uncommon path separate from naturally aligned operands and fast runs.
    std::vector<CoalescedLaneRun> runs;
    runs.reserve(count * 2);
    for (uint32_t first = 0; first < count;) {
      uint32_t last = first;
      while (last + 1 < count && lanes[last + 1].address - lanes[last].address == stride) {
        ++last;
      }
      uint64_t address = lanes[first].address;
      uint64_t remaining = uint64_t{last - first + 1} * stride;
      uint32_t begin = first;
      while (remaining) {
        const uint32_t chunk = transactions.chunk_size(address, remaining);
        while (address - lanes[begin].address >= stride) {
          ++begin;
        }
        uint32_t end = begin;
        while (end < last && lanes[end + 1].address - address < chunk) {
          ++end;
        }
        uint64_t mask = 0;
        bool ordered = address == lanes[begin].address && chunk == (end - begin + 1) * stride;
        for (uint32_t i = begin; i <= end; ++i) {
          mask |= uint64_t{1} << lanes[i].index;
          ordered &= lanes[i].index == lanes[begin].index + i - begin;
        }
        runs.push_back({.address = address,
                        .lane_mask = mask,
                        .first_lane = lanes[begin].index,
                        .size = chunk,
                        .lane_ordered = ordered});
        address += chunk;
        remaining -= chunk;
      }
      first = last + 1;
    }
    std::ranges::sort(runs, [](const CoalescedLaneRun &a, const CoalescedLaneRun &b) {
      const auto first_a = std::countr_zero(a.lane_mask);
      const auto first_b = std::countr_zero(b.lane_mask);
      return first_a != first_b ? first_a < first_b : a.address < b.address;
    });
    for (const auto &run : runs) {
      if (!fn(run)) {
        return false;
      }
    }
    return true;
  }

  // Combine only bytes actually requested, and never join reordered accesses
  // across a transaction boundary. Gaps and clipped elements stay gaps.
  auto visit_runs = [&](auto &&emit) {
    for (uint32_t first = 0; first < count;) {
      uint32_t last = first;
      uint64_t mask = uint64_t{1} << lanes[first].index;
      bool ordered = true;
      while (last + 1 < count &&
             lanes[last].address <= std::numeric_limits<uint64_t>::max() - stride &&
             lanes[last + 1].address == lanes[last].address + stride &&
             (lanes[first].address & transaction_mask) ==
                 ((lanes[last + 1].address + stride - 1) & transaction_mask)) {
        ordered &= lanes[last + 1].index == lanes[last].index + 1;
        mask |= uint64_t{1} << lanes[++last].index;
      }
      const CoalescedLaneRun run{.address = lanes[first].address,
                                 .lane_mask = mask,
                                 .first_lane = lanes[first].index,
                                 .size = (last - first + 1) * stride,
                                 .lane_ordered = ordered};
      if (!emit(run)) {
        return false;
      }
      first = last + 1;
    }
    return true;
  };
  if (address_ordered) {
    return visit_runs(fn);
  }
  // With no split operands, a physical lane belongs to just one run.
  // Index by the first participating lane to visit transactions in lane
  // order without sorting the run records a second time.
  std::array<CoalescedLaneRun, 64> runs;
  uint64_t first_lanes = 0;
  visit_runs([&](const CoalescedLaneRun &run) {
    const auto first = std::countr_zero(run.lane_mask);
    runs[first] = run;
    first_lanes |= uint64_t{1} << first;
    return true;
  });
  for (; first_lanes; first_lanes &= first_lanes - 1) {
    if (!fn(runs[std::countr_zero(first_lanes)])) {
      return false;
    }
  }
  return true;
}

} // namespace detail

/// @brief How a lane-run scan ended.
enum class ScanEnd {
  Completed, ///< Every run was visited.
  Stopped,   ///< The callback returned false.
};

namespace detail {
inline ScanEnd scan_end(bool completed) {
  return completed ? ScanEnd::Completed : ScanEnd::Stopped;
}
} // namespace detail

/// @brief Visit maximal runs of adjacent active lanes whose addresses are contiguous.
/// @details Runs follow lane order and never sort, so lanes contiguous only out of lane
/// order remain separate runs. Use this where a per-lane access costs less than sorting
/// the operands. The callback returns false to stop.
/// @returns ScanEnd::Stopped when the callback stopped the scan.
template <typename F>
ScanEnd for_each_lane_ordered_run(const uint64_t *addrs, uint64_t lane_mask, uint32_t wf_size,
                                  uint32_t stride, F &&fn) {
  // Only a request without lanes, such as GWS sends to LDS, may have no stride.
  assert(wf_size <= 64 && (stride != 0 || lane_mask == 0));
  return detail::scan_end(detail::for_each_lane_ordered_run(addrs, lane_mask, wf_size, stride, fn));
}

/// @brief Visit contiguous lane runs independently of the lanes' address order.
/// @details Lane-ordered runs may span transaction boundaries; their caller must
/// split them using the policy. Reordered multi-lane runs fit one transaction.
/// Overlapping or wrapping operands retain the original lane sequence;
/// they do not receive the contiguous, non-overlapping snapshot guarantee.
/// The callback returns false to stop after an unavailable or failed transfer.
/// @returns ScanEnd::Stopped when the callback stopped the scan.
template <typename F>
ScanEnd for_each_coalesced_lane_run(const uint64_t *addrs, uint64_t lane_mask, uint32_t wf_size,
                                    uint32_t stride, MemoryTransactionPolicy transactions, F &&fn) {
  assert(wf_size <= 64 && stride != 0);
  if (!lane_mask) {
    return ScanEnd::Completed;
  }
  const bool full_wave =
      (wf_size == 32 && lane_mask == UINT32_MAX) || (wf_size == 64 && lane_mask == UINT64_MAX);
  const uint32_t first = std::countr_zero(lane_mask);
  const int count = std::popcount(lane_mask);
  // A single lane-ordered run is possible only when every lane in the span is active.
  const uint32_t past_last = std::bit_width(lane_mask);
  int prefix = 1;
  uint64_t leading_mask = uint64_t{1} << first;
  if (first + count == past_last) {
    if (count > 1) {
      prefix = rj_array_strided_prefix_u64(host_cpu_flags(), addrs + first, count, stride);
    }
    if (prefix == count) {
      return detail::scan_end(fn(CoalescedLaneRun{.address = addrs[first],
                                                  .lane_mask = lane_mask,
                                                  .first_lane = first,
                                                  .size = uint32_t(count) * stride,
                                                  .lane_ordered = true}));
    }
    leading_mask = ((uint64_t{1} << prefix) - 1) << first;
  }
  // Ordinary strided instructions also stay inline: validating monotonic,
  // non-overlapping operands needs no lane/run arrays or gather buffers. A
  // contiguous address across an inactive lane still needs the reordered path.
  // Overlap proven before sorting selects the same lane-ordered runs.
  // The stride check already established ascending, disjoint addresses through this lane.
  uint32_t previous = first + prefix - 1;
  for (uint64_t check = lane_mask & ~leading_mask; check; check &= check - 1) {
    const uint32_t lane = std::countr_zero(check);
    if (addrs[previous] > std::numeric_limits<uint64_t>::max() - stride ||
        addrs[lane] < addrs[previous] + stride ||
        (lane != previous + 1 && addrs[lane] == addrs[previous] + stride)) {
      // When a wave reads a tile by columns, the first break in ascending
      // order starts the next column. Validate the entire tile before
      // emitting any row. Its leftmost lane is its first participating lane.
      if (full_wave && lane > 1 && addrs[lane] == addrs[0] + stride) {
        const uint64_t mask =
            detail::interleaved_row_mask(addrs, lane, wf_size, stride, transactions);
        if (mask) {
          const uint32_t size = std::popcount(mask) * stride;
          for (uint32_t row = 0; row < lane; ++row) {
            if (!fn(CoalescedLaneRun{.address = addrs[row],
                                     .lane_mask = mask << row,
                                     .first_lane = row,
                                     .size = size,
                                     .lane_ordered = false})) {
              return ScanEnd::Stopped;
            }
          }
          return ScanEnd::Completed;
        }
      }
      if (!detail::proves_lane_overlap(addrs, lane_mask, previous, lane, stride)) {
        return detail::scan_end(detail::for_each_reordered_lane_run(addrs, lane_mask, wf_size,
                                                                    stride, transactions, fn));
      }
      break;
    }
    previous = lane;
  }
  // A mismatch ends the proven contiguous prefix. Emit it once, in lane order.
  if (prefix > 1) {
    if (!fn(CoalescedLaneRun{.address = addrs[first],
                             .lane_mask = leading_mask,
                             .first_lane = first,
                             .size = uint32_t(prefix) * stride,
                             .lane_ordered = true})) {
      return ScanEnd::Stopped;
    }
    lane_mask &= ~leading_mask;
  }
  return detail::scan_end(detail::for_each_lane_ordered_run(addrs, lane_mask, wf_size, stride, fn));
}

} // namespace rocjitsu::amdgpu
