/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#ifndef LIBRARY_SRC_LDS_STAGE_POLICY_HPP_
#define LIBRARY_SRC_LDS_STAGE_POLICY_HPP_

#include <hip/hip_runtime.h>

#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "constmem.hpp"
#include "util.hpp"
#include "lds_stage.hpp"

namespace rocshmem {

#if defined(ROCSHMEM_LDS_STAGE_BACKEND_TDM) || defined(ROCSHMEM_LDS_STAGE_BACKEND_ASYNC)
// Caps constmem.lds_stage_tile_bytes at half the available scratch capacity
// (for double buffering) and rounds down to a whole element so tiles don't
// leave gaps. Returns 0 if the capacity doesn't allow a nonzero tile.
__device__ __forceinline__ uint32_t resolve_tile_bytes(size_t cap_bytes) {
  constexpr uint32_t element_bytes = 1u << lds_stage::FlatCopyElementLog2;
  uint32_t tile_bytes =
      static_cast<uint32_t>(min(static_cast<size_t>(constmem.lds_stage_tile_bytes), cap_bytes / 2));
  tile_bytes -= tile_bytes % element_bytes;
  return tile_bytes;
}
#endif

#if defined(ROCSHMEM_LDS_STAGE_BACKEND_TDM)

// LDS per WG driver wave, used as one tile: a wave's TDM ops run back to
// back, so double buffering would only halve the tile.
constexpr size_t WgSlotBytes  = 16384;
constexpr size_t MaxTileBytes = size_t{65535} << lds_stage::FlatCopyElementLog2;
// Wave/lane slots below this copy gets as one tile and puts shallowly
// double-buffered; larger slots double-buffer deep (measured).
constexpr size_t SmallSlotBytes = 65536;

template <MemcpyKind Kind>
constexpr int TdmLoadPolicy =
    is_put(Kind) ? lds_stage::tdm::make_cache_policy(lds_stage::tdm::LoadTemporalHint::Default,
                                                     lds_stage::tdm::Scope::Wgp)
                 : lds_stage::tdm::make_cache_policy(lds_stage::tdm::LoadTemporalHint::NonTemporal,
                                                     lds_stage::tdm::Scope::System);
template <MemcpyKind Kind>
constexpr int TdmStorePolicy =
    is_put(Kind) ? lds_stage::tdm::make_cache_policy(lds_stage::tdm::StoreTemporalHint::NonTemporal,
                                                     lds_stage::tdm::Scope::System)
                 : lds_stage::tdm::make_cache_policy(lds_stage::tdm::StoreTemporalHint::Default,
                                                     lds_stage::tdm::Scope::Wgp);

__device__ __forceinline__ int num_waves_in_block() {
  // Round up: a partial trailing wavefront is still a wave.
  return max((get_flat_block_size() + WF_SIZE - 1) / WF_SIZE, 1);
}

// This wave's slot when the registered buffer is split into num_slots fixed
// slots, so slots stay disjoint without runtime coordination. Returns the
// slot size, or 0 if the slot can't hold a double-buffered tile.
__device__ __forceinline__ size_t wave_lds_slot(size_t num_slots, void** slot) {
  const lds_stage::LdsRegistration reg = lds_stage::get_lds();
  constexpr uint32_t element_bytes     = 1u << lds_stage::FlatCopyElementLog2;
  // Round down to a whole element -- reg.ptr is only 8-byte aligned.
  size_t slot_bytes = lds_stage::div_fast(reg.bytes, num_slots);
  slot_bytes -= slot_bytes % element_bytes;
  if (reg.ptr == nullptr || slot_bytes < 16)
    return 0;
  *slot = static_cast<uint8_t*>(reg.ptr) +
          static_cast<size_t>(get_flat_block_id() / WF_SIZE) * slot_bytes;
  return slot_bytes;
}

// The whole slot as one tile, within the configured two-tile LDS budget.
__device__ __forceinline__ uint32_t single_tile_bytes(size_t slot_bytes) {
  return min<size_t>(2 * resolve_tile_bytes(slot_bytes), MaxTileBytes);
}

template <MemcpyKind Kind>
__device__ __forceinline__ uint32_t wave_tile_bytes(size_t slot_bytes) {
  return (!is_put(Kind) && slot_bytes < SmallSlotBytes) ? single_tile_bytes(slot_bytes)
                                                        : resolve_tile_bytes(slot_bytes);
}

// One wave's TDM copy through its slot (see SmallSlotBytes). Wave-level:
// call it with uniform arguments, or from a single lane.
template <MemcpyKind Kind>
__device__ __forceinline__ void copy_wave_tdm(void* dst, void* src, size_t size, void* slot,
                                              size_t slot_bytes, uint32_t tile_bytes) {
  constexpr int LP = TdmLoadPolicy<Kind>;
  constexpr int SP = TdmStorePolicy<Kind>;
  if (slot_bytes >= SmallSlotBytes) {
    lds_stage::tdm::copy_pipelined_deep<LP, SP>(dst, src, size, slot, tile_bytes);
  } else {
    lds_stage::tdm::copy_pipelined_shallow<LP, SP>(dst, src, size, slot, tile_bytes,
                                                   /*double_buffered=*/is_put(Kind));
  }
}

// Up to one TDM driver (lane 0) per wave, each on its share of the tiles
// through its own slot; the remaining lanes cover what TDM doesn't.
template <MemcpyKind Kind = MemcpyKind::Put>
[[maybe_unused]] __device__ __forceinline__ void memcpy_wg_lds_stage(void* dst, void* src,
                                                                     size_t size) {
  constexpr int LoadPolicy  = TdmLoadPolicy<Kind>;
  constexpr int StorePolicy = TdmStorePolicy<Kind>;

  if (size < (is_put(Kind) ? constmem.lds_stage_put_threshold : constmem.lds_stage_get_threshold)) {
    memcpy_wg<Kind, 4>(dst, src, size);
    return;
  }
  // Depends only on the buffer and block, so each wave's slot is fixed.
  const size_t drivers =
      max<size_t>(1, min<size_t>(num_waves_in_block(), lds_stage::get_lds().bytes / WgSlotBytes));
  void* wave_lds            = nullptr;
  const uint32_t tile_bytes = single_tile_bytes(wave_lds_slot(drivers, &wave_lds));
  if (tile_bytes > 0) {
    // Whole tiles, split evenly across drivers (a sub-tile copy is one tile).
    const size_t covered = lds_stage::covered_bytes(size, tile_bytes);
    const size_t tiles   = lds_stage::div_fast(covered + tile_bytes - 1, tile_bytes);
    const size_t wave_id = get_flat_block_id() / WF_SIZE;
    // Round up so leftover tiles land on the lowest waves (wave 0 first).
    const size_t begin =
        min(covered, lds_stage::div_fast(tiles * wave_id + drivers - 1, drivers) * tile_bytes);
    const size_t end = min(
        covered, lds_stage::div_fast(tiles * (wave_id + 1) + drivers - 1, drivers) * tile_bytes);
    if (begin < end && is_thread_zero_in_wave()) {
      lds_stage::tdm::copy_pipelined_shallow<LoadPolicy, StorePolicy>(
          static_cast<char*>(dst) + begin, static_cast<char*>(src) + begin, end - begin, wave_lds,
          tile_bytes, /*double_buffered=*/false);
    }
    if (covered < size) {
      // Concurrent with the waves' TDM copies; Unroll=4 trims reg pressure.
      memcpy_wg<Kind, 4>(static_cast<char*>(dst) + covered, static_cast<char*>(src) + covered,
                         size - covered);
    }
    return;
  }
  memcpy_wg<Kind>(dst, src, size);
}

// Wave counterpart: lane 0 drives TDM through the wave's slot.
template <MemcpyKind Kind = MemcpyKind::Put>
[[maybe_unused]] __device__ __forceinline__ void memcpy_wave_lds_stage(void* dst, void* src,
                                                                       size_t size) {
  if (size < (is_put(Kind) ? constmem.lds_stage_put_threshold : constmem.lds_stage_get_threshold)) {
    memcpy_wave<Kind>(dst, src, size);
    return;
  }
  void* wave_lds            = nullptr;
  const size_t slot_bytes   = wave_lds_slot(num_waves_in_block(), &wave_lds);
  const uint32_t tile_bytes = wave_tile_bytes<Kind>(slot_bytes);
  if (tile_bytes > 0) {
    if (is_thread_zero_in_wave())
      copy_wave_tdm<Kind>(dst, src, size, wave_lds, slot_bytes, tile_bytes);
    const size_t covered = lds_stage::covered_bytes(size, tile_bytes);
    if (covered < size) {
      memcpy_wave<Kind>(static_cast<char*>(dst) + covered, static_cast<char*>(src) + covered,
                        size - covered);
    }
    return;
  }
  memcpy_wave<Kind>(dst, src, size);
}

// Lane counterpart: each active lane may hold its own copy, but a TDM op is
// issued per wave, so lanes take turns driving it through the wave's slot.
template <MemcpyKind Kind = MemcpyKind::Put>
[[maybe_unused]] __device__ __forceinline__ void memcpy_lane_lds_stage(void* dst, void* src,
                                                                       size_t size) {
  void* wave_lds            = nullptr;
  const size_t slot_bytes   = wave_lds_slot(num_waves_in_block(), &wave_lds);
  const uint32_t tile_bytes = wave_tile_bytes<Kind>(slot_bytes);
  // Thresholds are per wave/WG op and a lane copies WF_SIZE x slower, but
  // below ~128 B the lanes' serialized TDM turns cost more than they save.
  const size_t threshold = max<size_t>(
      128, (is_put(Kind) ? constmem.lds_stage_put_threshold : constmem.lds_stage_get_threshold) /
               WF_SIZE);
  if (tile_bytes == 0 || size < threshold) {
    memcpy_lane<Kind>(dst, src, size);
    return;
  }
  for (uint64_t active = __ballot(1); active != 0; active &= active - 1) {
    const int lane = __builtin_ctzll(active);
    auto pick      = [lane](auto v) { return wave_uniform(__shfl(v, lane)); };
    copy_wave_tdm<Kind>(reinterpret_cast<void*>(pick(reinterpret_cast<uintptr_t>(dst))),
                        reinterpret_cast<void*>(pick(reinterpret_cast<uintptr_t>(src))), pick(size),
                        wave_lds, slot_bytes, tile_bytes);
  }
  const size_t covered = lds_stage::covered_bytes(size, tile_bytes);
  memcpy_lane<Kind>(static_cast<char*>(dst) + covered, static_cast<char*>(src) + covered,
                    size - covered);
}

#elif defined(ROCSHMEM_LDS_STAGE_BACKEND_ASYNC)

// Every thread tiles together (striped across lanes), no single-lane
// driver; remainder runs right after, not overlapped.
template <MemcpyKind Kind = MemcpyKind::Put>
[[maybe_unused]] __device__ __forceinline__ void memcpy_wg_lds_stage(void* dst, void* src,
                                                                     size_t size) {
  if (size < (is_put(Kind) ? constmem.lds_stage_put_threshold : constmem.lds_stage_get_threshold)) {
    memcpy_wg<Kind, 4>(dst, src, size);
    return;
  }
  const lds_stage::LdsRegistration reg = lds_stage::get_lds();
  // Below 16 bytes there's no room for a double-buffered tile.
  if (reg.ptr != nullptr && reg.bytes >= 16) {
    const uint32_t tile_bytes = resolve_tile_bytes(reg.bytes);
    if (tile_bytes > 0) {
      // Swap to copy_pipelined_deep_asynccnt to benchmark the s_wait_asynccnt path.
      constexpr int LoadPolicy = static_cast<int>(
          cache_policy_aux(is_put(Kind) ? CachePolicy::Standard : CachePolicy::SystemScope));
      constexpr int StorePolicy = static_cast<int>(
          cache_policy_aux(is_put(Kind) ? CachePolicy::SystemScope : CachePolicy::Standard));
      lds_stage::async_lds::copy_pipelined_deep_mark<LoadPolicy, StorePolicy>(
          dst, src, size, reg.ptr, tile_bytes, static_cast<uint32_t>(get_flat_block_id()),
          static_cast<uint32_t>(get_flat_block_size()));
      const size_t covered = lds_stage::covered_bytes(size, tile_bytes);
      if (covered < size) {
        memcpy_wg<Kind, 4>(static_cast<char*>(dst) + covered, static_cast<char*>(src) + covered,
                           size - covered);
      }
      return;
    }
  }
  memcpy_wg<Kind>(dst, src, size);
}

// Wave counterpart: every lane tiles together, no single-lane driver.
// Buffer splits one fixed slot per possible wave.
template <MemcpyKind Kind = MemcpyKind::Put>
[[maybe_unused]] __device__ __forceinline__ void memcpy_wave_lds_stage(void* dst, void* src,
                                                                       size_t size) {
  if (size < (is_put(Kind) ? constmem.lds_stage_put_threshold : constmem.lds_stage_get_threshold)) {
    memcpy_wave<Kind>(dst, src, size);
    return;
  }
  const lds_stage::LdsRegistration reg = lds_stage::get_lds();
  // Round up: a partial trailing wavefront still needs its own slot.
  const int num_waves              = max((get_flat_block_size() + WF_SIZE - 1) / WF_SIZE, 1);
  constexpr uint32_t element_bytes = 1u << lds_stage::FlatCopyElementLog2;
  size_t slot_bytes                = reg.bytes / static_cast<size_t>(num_waves);
  slot_bytes -= slot_bytes % element_bytes;
  // Below 16 bytes there's no room for a double-buffered tile in this slot.
  if (reg.ptr != nullptr && slot_bytes >= 16) {
    const uint32_t tile_bytes = resolve_tile_bytes(slot_bytes);
    if (tile_bytes > 0) {
      const int wave_id = get_flat_block_id() / WF_SIZE;
      void* wave_lds = static_cast<uint8_t*>(reg.ptr) + static_cast<size_t>(wave_id) * slot_bytes;
      const uint32_t wave_tid  = static_cast<uint32_t>(get_flat_block_id() % WF_SIZE);
      const uint32_t wave_size = static_cast<uint32_t>(wave_SZ());
      // Swap to copy_pipelined_deep_asynccnt to benchmark the s_wait_asynccnt path.
      constexpr int LoadPolicy = static_cast<int>(
          cache_policy_aux(is_put(Kind) ? CachePolicy::Standard : CachePolicy::SystemScope));
      constexpr int StorePolicy = static_cast<int>(
          cache_policy_aux(is_put(Kind) ? CachePolicy::SystemScope : CachePolicy::Standard));
      lds_stage::async_lds::copy_pipelined_deep_mark<LoadPolicy, StorePolicy>(
          dst, src, size, wave_lds, tile_bytes, wave_tid, wave_size);
      const size_t covered = lds_stage::covered_bytes(size, tile_bytes);
      if (covered < size) {
        memcpy_wave<Kind>(static_cast<char*>(dst) + covered, static_cast<char*>(src) + covered,
                          size - covered);
      }
      return;
    }
  }
  memcpy_wave<Kind>(dst, src, size);
}

#else

// Neither backend is built/usable here: plain copy.
template <MemcpyKind Kind = MemcpyKind::Put>
[[maybe_unused]] __device__ __forceinline__ void memcpy_wg_lds_stage(void* dst, void* src,
                                                                     size_t size) {
  memcpy_wg<Kind>(dst, src, size);
}

template <MemcpyKind Kind = MemcpyKind::Put>
[[maybe_unused]] __device__ __forceinline__ void memcpy_wave_lds_stage(void* dst, void* src,
                                                                       size_t size) {
  memcpy_wave<Kind>(dst, src, size);
}

#endif

#if !defined(ROCSHMEM_LDS_STAGE_BACKEND_TDM)
template <MemcpyKind Kind = MemcpyKind::Put>
[[maybe_unused]] __device__ __forceinline__ void memcpy_lane_lds_stage(void* dst, void* src,
                                                                       size_t size) {
  memcpy_lane<Kind>(dst, src, size);
}
#endif

}  // namespace rocshmem

#endif  // LIBRARY_SRC_LDS_STAGE_POLICY_HPP_
