/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef _NCCL_DEVICE_GIN_ANVIL_IPC_COPY_H_
#define _NCCL_DEVICE_GIN_ANVIL_IPC_COPY_H_

#include "../../hip_compat.h"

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

// IPC load/store path for transfers below the SDMA threshold (and Get without
// a queue). Not __builtin_memcpy: with a runtime size that becomes a 16-byte
// loop plus a byte loop for the remainder. Each store to a peer costs about the
// same whatever its width, so an 8-byte remainder cost as much as 128 bytes.
// This stores 16 bytes at a time and the remainder in at most four stores.
NCCL_DEVICE_INLINE void ipcPut(void* dst, const void* src, size_t bytes) {
  struct Chunk16 {
    uint64_t lo, hi;
  };
  char* d = static_cast<char*>(dst);
  const char* s = static_cast<const char*>(src);
  for (; bytes >= 16; d += 16, s += 16, bytes -= 16) {
    Chunk16 v;
    __builtin_memcpy(&v, s, 16);
    __builtin_memcpy(d, &v, 16);
  }
  if (bytes & 8) {
    uint64_t v;
    __builtin_memcpy(&v, s, 8);
    __builtin_memcpy(d, &v, 8);
    d += 8;
    s += 8;
  }
  if (bytes & 4) {
    uint32_t v;
    __builtin_memcpy(&v, s, 4);
    __builtin_memcpy(d, &v, 4);
    d += 4;
    s += 4;
  }
  if (bytes & 2) {
    uint16_t v;
    __builtin_memcpy(&v, s, 2);
    __builtin_memcpy(d, &v, 2);
    d += 2;
    s += 2;
  }
  if (bytes & 1) *d = *s;
}

}  // namespace anvil
}  // namespace gin
}  // namespace nccl

#endif  // _NCCL_DEVICE_GIN_ANVIL_IPC_COPY_H_
