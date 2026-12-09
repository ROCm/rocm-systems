/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef _NCCL_DEVICE_GIN_ANVIL_IPC_COPY_H_
#define _NCCL_DEVICE_GIN_ANVIL_IPC_COPY_H_

#include "../../hip_compat.h"
#include "../gin_tile.h"

namespace nccl {
namespace gin {
namespace anvil {
namespace detail {

// LSA memory is VMM-mapped fine-grain (cache-coherent via Infinity Fabric).
// Plain stores are visible to all peers through the HW coherence domain.
// Ordering between data stores and signal atomics is provided by explicit
// fences in fenceBeforeSignal() / signalPeer(), not per-store ordering.

// Relaxed: ordering is provided by the caller's fence (signalPeer).
NCCL_DEVICE_INLINE void ipcFlatAtomicAddSys64(uint64_t* dst, uint64_t val) {
  __scoped_atomic_fetch_add(reinterpret_cast<unsigned long long*>(dst), static_cast<unsigned long long>(val),
                            __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

}  // namespace detail

NCCL_DEVICE_INLINE void ipcPutScalar(void* dst, const void* src, size_t bytes) {
  __builtin_memcpy(dst, src, bytes);
}

// IPC load/store path for transfers below the SDMA threshold.
NCCL_DEVICE_INLINE void ipcPut(void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return;
  __builtin_memcpy(dst, src, bytes);
}

// Copy n bytes with the widest access both pointers and n allow.
NCCL_DEVICE_INLINE void ipcCopyBytes(char* dst, const char* src, size_t n) {
  const uintptr_t align = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | n;
  if ((align & 15) == 0) {
    for (size_t i = 0; i < n; i += 16) {
      *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
    }
  } else if ((align & 7) == 0) {
    for (size_t i = 0; i < n; i += 8) {
      *reinterpret_cast<uint64_t*>(dst + i) = *reinterpret_cast<const uint64_t*>(src + i);
    }
  } else if ((align & 3) == 0) {
    for (size_t i = 0; i < n; i += 4) {
      *reinterpret_cast<uint32_t*>(dst + i) = *reinterpret_cast<const uint32_t*>(src + i);
    }
  } else {
    for (size_t i = 0; i < n; i++) dst[i] = src[i];
  }
}

// IPC load/store copy of a tile, spread over all threads of the Coop. Work is
// split into (run, chunk) items, so both many-small-runs and few-large-runs
// tiles use every thread. tile.dstStride applies to dst, tile.srcStride to src.
// Each thread issues a system-scope release after its stores so that a
// subsequent coop.sync() + signal from one thread orders all of them.
template <typename Coop>
NCCL_DEVICE_INLINE void ipcCopyTile(Coop coop, void* dst, const void* src, const ncclGinTileDesc& tile) {
  constexpr size_t kChunk = 256;
  const size_t nRuns = ncclGinTileNumRuns(tile);
  if (nRuns == 0) return;
  const size_t chunksPerRun = (tile.unitBytes + kChunk - 1) / kChunk;
  const size_t nItems = nRuns * chunksPerRun;
  bool wrote = false;
  for (size_t it = coop.thread_rank(); it < nItems; it += coop.size()) {
    const size_t r = it / chunksPerRun;
    const size_t c = it % chunksPerRun;
    size_t dOff, sOff;
    ncclGinTileRunAt(tile, r, &dOff, &sOff);
    const size_t begin = c * kChunk;
    const size_t n = (tile.unitBytes - begin) < kChunk ? (tile.unitBytes - begin) : kChunk;
    ipcCopyBytes(static_cast<char*>(dst) + dOff + begin, static_cast<const char*>(src) + sOff + begin, n);
    wrote = true;
  }
  if (wrote) __threadfence_system();
}

}  // namespace anvil
}  // namespace gin
}  // namespace nccl

#endif  // _NCCL_DEVICE_GIN_ANVIL_IPC_COPY_H_
