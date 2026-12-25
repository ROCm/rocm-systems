/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#ifndef SPAN_BARRIER_BENCH_H_
#define SPAN_BARRIER_BENCH_H_

// Barrier implementations compared by span_barrier_bench.cc.

#include <hip/hip_runtime.h>
#include <cstdint>

constexpr int WARP = 32;
constexpr int kMaxSpans = 4;  // matches ncclSymkNamedBarrierCount
constexpr int kStoreWindow = 8;

enum Mode { SW = 0, HW = 1 };

// Barrier flavors.
//   SYM        symmetric kernels: SW = ncclCoopWarpSpan::sync(), HW = ncclSymkWarpSpan::sync()
//   PRIMS_*    classic Primitives (src/device/sub_barrier.h): SW = barrier_generic_ordered (per-group counter,
//              one lane per wave, abort check, s_sleep/s_wakeup), HW = rcclSubBarrier::sync. When the group
//              owns the whole block both sides emit a plain s_barrier. The suffix is the fence the caller passes:
//     FULL     __threadfence_block()                                  (Simple/LL/LL128 barrier())
//     LDS      LDS-scope release/acquire, relaxed arrive/wait         (ldsOrderedBarrier: LL/LL128 step barrier)
//     WAIT     s_wait_loadcnt/storecnt/dscnt 0                        (Simple, skip_fence path)
enum Flavor { F_SYM = 0, F_PRIMS_FULL = 1, F_PRIMS_LDS = 2, F_PRIMS_WAIT = 3 };
static const char* kFlavorName[] = {"sym", "prims-full", "prims-lds", "prims-wait"};

struct SwSlot { uint32_t arrive, sense; };

struct Pattern {
  int nSpans;
  int warps[kMaxSpans];
  int syncs[kMaxSpans];
};

__device__ __forceinline__ __amdgpu_named_workgroup_barrier_t* namedBar(int id) {
  __shared__ __amdgpu_named_workgroup_barrier_t bars[kMaxSpans];
  if (((uintptr_t)&bars[0] >> 4) & 0x3f) return &bars[id];
  return (__amdgpu_named_workgroup_barrier_t*)((char*)bars + id);
}

__device__ __forceinline__ void swSync(SwSlot* slots, int id, int nWarps) {
  SwSlot* slot = &slots[id];
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  if ((threadIdx.x % WARP) == 0) {
    uint32_t s = __scoped_atomic_load_n(&slot->sense, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
    if (__scoped_atomic_fetch_add(&slot->arrive, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP) + 1u ==
        (uint32_t)nWarps) {
      __scoped_atomic_store_n(&slot->arrive, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
      __scoped_atomic_store_n(&slot->sense, s ^ 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_WRKGRP);
    } else {
      while (__scoped_atomic_load_n(&slot->sense, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_WRKGRP) == s)
        __builtin_amdgcn_s_sleep(1);
    }
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

__device__ __forceinline__ void hwSync(int id, int nWarps) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier_join(namedBar(id));
  __builtin_amdgcn_s_barrier_signal_var(namedBar(id), nWarps);
  __builtin_amdgcn_s_barrier_wait(1);
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

template <int F>
__device__ __forceinline__ void primsFence() {
  if constexpr (F == F_PRIMS_FULL) __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup");
  else if constexpr (F == F_PRIMS_WAIT) asm volatile("s_wait_loadcnt 0x0\n\ts_wait_storecnt 0x0\n\ts_wait_dscnt 0x0");
  else __atomic_signal_fence(__ATOMIC_SEQ_CST);
}

// barrier_generic_ordered (sub_barrier.h), software path. `next` is the calling wave's running target.
template <int F>
__device__ __forceinline__ void primsSwSync(uint64_t* ctr, uint64_t& next, int nWarps, const uint32_t* abortFlag) {
  constexpr bool kStep = (F == F_PRIMS_LDS);
  constexpr int kArrive = kStep ? __ATOMIC_RELAXED : __ATOMIC_RELEASE;
  constexpr int kWait = kStep ? __ATOMIC_RELAXED : __ATOMIC_ACQUIRE;
  if constexpr (kStep) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  if (nWarps * WARP == (int)blockDim.x) {
    primsFence<F>();
    __builtin_amdgcn_s_barrier();
  } else if ((threadIdx.x % WARP) == 0) {
    next += nWarps;
    primsFence<F>();
    __scoped_atomic_fetch_add(ctr, (uint64_t)1, kArrive, __MEMORY_SCOPE_WRKGRP);
    int spins = 0;
    while (__scoped_atomic_load_n(ctr, kWait, __MEMORY_SCOPE_WRKGRP) < next) {
      if (++spins == 10000) {
        if (__atomic_load_n(abortFlag, __ATOMIC_SEQ_CST)) break;
        spins = 0;
      }
      __builtin_amdgcn_s_sleep(1);
    }
    __asm__ __volatile__("s_wakeup");
  }
  if constexpr (kStep) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// rcclSubBarrier::sync (sub_barrier.h), gfx1250 named-barrier path.
template <int F>
__device__ __forceinline__ void primsHwSync(int id, int nWarps) {
  constexpr bool kStep = (F == F_PRIMS_LDS);
  if constexpr (kStep) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  primsFence<F>();
  if (nWarps * WARP == (int)blockDim.x) {
    __builtin_amdgcn_s_barrier();
  } else {
    __builtin_amdgcn_s_barrier_join(namedBar(id));
    __builtin_amdgcn_s_barrier_signal_var(namedBar(id), nWarps);
    __builtin_amdgcn_s_barrier_wait(1);
    if constexpr (!kStep) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }
  if constexpr (kStep) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

#endif  // SPAN_BARRIER_BENCH_H_
