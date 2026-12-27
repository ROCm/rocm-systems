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

namespace detail {

// A vector value, not a struct filled by memcpy: the compiler keeps such a struct in
// scratch or LDS, and reading it back before a store waits like any other load.
typedef uint32_t IpcChunk16 __attribute__((ext_vector_type(4)));
typedef uint32_t IpcChunk16Unaligned __attribute__((ext_vector_type(4), aligned(1), may_alias));

NCCL_DEVICE_INLINE void ipcLoad16(IpcChunk16& v, const char* s) {
  v = *reinterpret_cast<const IpcChunk16Unaligned*>(s);
}
NCCL_DEVICE_INLINE void ipcStore16(char* d, const IpcChunk16& v) {
  *reinterpret_cast<IpcChunk16Unaligned*>(d) = v;
}

// gfx9 counts loads and stores on one counter. After the tail's branches the compiler cannot
// tell how many loads are left, so before a store it waits for all, and with them for the
// stores just issued. One wait before the first store leaves none between them. lgkmcnt too:
// Put and Get pass flat pointers, flat accesses count on both, and without it the compiler adds
// an lgkmcnt(0) before each store group.
NCCL_DEVICE_INLINE void ipcWaitLoads() {
#if defined(__GFX9__)
  __builtin_amdgcn_s_waitcnt(0x0070);  // vmcnt(0) lgkmcnt(0), expcnt not waited on
#endif
}

}  // namespace detail

// Loads up to 128 B before any store: a load after a peer store waits for its ack. Scalars, not an array (scratch).
NCCL_DEVICE_INLINE void ipcPut(void* dst, const void* src, size_t bytes) {
  using detail::IpcChunk16;
  using detail::ipcLoad16;
  using detail::ipcStore16;
  char* d = static_cast<char*>(dst);
  const char* s = static_cast<const char*>(src);
  const size_t rem = bytes & 15;
  const char* rs = s + (bytes - rem);
  uint64_t r8 = 0;
  uint32_t r4 = 0;
  uint16_t r2 = 0;
  char r1 = 0;
  if (rem != 0) {
    if (rem & 8) __builtin_memcpy(&r8, rs, 8);
    if (rem & 4) __builtin_memcpy(&r4, rs + (rem & 8), 4);
    if (rem & 2) __builtin_memcpy(&r2, rs + (rem & 12), 2);
    if (rem & 1) r1 = rs[rem & 14];
  }
  size_t chunks = bytes >> 4;
  for (; chunks >= 8; chunks -= 8, d += 128, s += 128) {
    IpcChunk16 v0, v1, v2, v3, v4, v5, v6, v7;
    ipcLoad16(v0, s);
    ipcLoad16(v1, s + 16);
    ipcLoad16(v2, s + 32);
    ipcLoad16(v3, s + 48);
    ipcLoad16(v4, s + 64);
    ipcLoad16(v5, s + 80);
    ipcLoad16(v6, s + 96);
    ipcLoad16(v7, s + 112);
    ipcStore16(d, v0);
    ipcStore16(d + 16, v1);
    ipcStore16(d + 32, v2);
    ipcStore16(d + 48, v3);
    ipcStore16(d + 64, v4);
    ipcStore16(d + 80, v5);
    ipcStore16(d + 96, v6);
    ipcStore16(d + 112, v7);
  }
  // Up to 7 chunks as 4 + 2 + 1, all loaded before any is stored.
  const size_t o2 = (chunks & 4) * 16;
  const size_t o1 = (chunks & 6) * 16;
  IpcChunk16 a0, a1, a2, a3, b0, b1, c0;
  if (chunks & 4) {
    ipcLoad16(a0, s);
    ipcLoad16(a1, s + 16);
    ipcLoad16(a2, s + 32);
    ipcLoad16(a3, s + 48);
  }
  if (chunks & 2) {
    ipcLoad16(b0, s + o2);
    ipcLoad16(b1, s + o2 + 16);
  }
  if (chunks & 1) ipcLoad16(c0, s + o1);
  // A multiple of 128 B: nothing left to store, and a wait would only delay the caller's fence.
  if ((chunks | rem) == 0) return;
  // Every path to the stores below must pass this wait: one that skips it, even one never
  // taken (an `if (chunks != 0)` around the chunks made one when inlined in a loop), makes the
  // compiler wait before each store again.
  detail::ipcWaitLoads();
  if (chunks & 4) {
    ipcStore16(d, a0);
    ipcStore16(d + 16, a1);
    ipcStore16(d + 32, a2);
    ipcStore16(d + 48, a3);
  }
  if (chunks & 2) {
    ipcStore16(d + o2, b0);
    ipcStore16(d + o2 + 16, b1);
  }
  if (chunks & 1) ipcStore16(d + o1, c0);
  if (rem != 0) {
    // From d and chunks, which are already in registers: a pointer kept live
    // across the stores above can be spilled, and reloading it waits for them.
    char* rd = d + chunks * 16;
    if (rem & 8) __builtin_memcpy(rd, &r8, 8);
    if (rem & 4) __builtin_memcpy(rd + (rem & 8), &r4, 4);
    if (rem & 2) __builtin_memcpy(rd + (rem & 12), &r2, 2);
    if (rem & 1) rd[rem & 14] = r1;
  }
}

}  // namespace anvil
}  // namespace gin
}  // namespace nccl

#endif  // _NCCL_DEVICE_GIN_ANVIL_IPC_COPY_H_
