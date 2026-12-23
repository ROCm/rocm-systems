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

#ifndef LIBRARY_SRC_ASSEMBLY_HPP_
#define LIBRARY_SRC_ASSEMBLY_HPP_

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include "atomic.hpp"

namespace rocshmem {

#define DO_PRAGMA(x) _Pragma(#x)
#define NOWARN(warnoption, ...)                 \
  DO_PRAGMA(GCC diagnostic push)                \
  DO_PRAGMA(GCC diagnostic ignored #warnoption) \
  __VA_ARGS__                                   \
  DO_PRAGMA(GCC diagnostic pop)

// read_value is a genuine global address (symmetric heap / IPC-mapped
// remote); assigned_value is local, so only the read needs the atomic.
__device__ __forceinline__ void refresh_volatile_sbyte(volatile int* assigned_value,
                                                       volatile char* read_value) {
  int8_t val = atomic::load_global<atomic::memory_scope::system, atomic::memory_order::relaxed>(
      reinterpret_cast<const int8_t*>(const_cast<char*>(read_value)));
  *assigned_value = static_cast<int>(val);
}

__device__ __forceinline__ void refresh_volatile_dwordx2(volatile uint64_t* assigned_value,
                                                         volatile uint64_t* read_value) {
  *assigned_value =
      atomic::load_global<atomic::memory_scope::system, atomic::memory_order::relaxed>(
          const_cast<const uint64_t*>(read_value));
}

__device__ __forceinline__ void __roc_flush() {
  // No-op: HDP flush is handled elsewhere (see hdp_policy.hpp); there is no
  // cache-flush instruction sequence for any currently-supported arch here.
}

// ==============================================================================
// BUFFER RESOURCE INTRINSICS
// ==============================================================================

using i32x4_t = int32_t __attribute__((ext_vector_type(4)));

__device__ __uint128_t
llvm_amdgcn_raw_buffer_load_b128(i32x4_t srsrc, uint32_t voffset, uint32_t soffset,
                                 uint32_t aux) __asm("llvm.amdgcn.raw.buffer.load.i128");

__device__ void llvm_amdgcn_raw_buffer_store_b128(
    __uint128_t vdata, i32x4_t srsrc, uint32_t voffset, uint32_t soffset,
    uint32_t aux) __asm("llvm.amdgcn.raw.buffer.store.i128");

__device__ uint64_t
llvm_amdgcn_raw_buffer_load_b64(i32x4_t srsrc, uint32_t voffset, uint32_t soffset,
                                uint32_t aux) __asm("llvm.amdgcn.raw.buffer.load.i64");

__device__ void llvm_amdgcn_raw_buffer_store_b64(
    uint64_t vdata, i32x4_t srsrc, uint32_t voffset, uint32_t soffset,
    uint32_t aux) __asm("llvm.amdgcn.raw.buffer.store.i64");

__device__ uint32_t
llvm_amdgcn_raw_buffer_load_b32(i32x4_t srsrc, uint32_t voffset, uint32_t soffset,
                                uint32_t aux) __asm("llvm.amdgcn.raw.buffer.load.i32");

__device__ void llvm_amdgcn_raw_buffer_store_b32(
    uint32_t vdata, i32x4_t srsrc, uint32_t voffset, uint32_t soffset,
    uint32_t aux) __asm("llvm.amdgcn.raw.buffer.store.i32");

__device__ uint16_t
llvm_amdgcn_raw_buffer_load_b16(i32x4_t srsrc, uint32_t voffset, uint32_t soffset,
                                uint32_t aux) __asm("llvm.amdgcn.raw.buffer.load.i16");

__device__ void llvm_amdgcn_raw_buffer_store_b16(
    uint16_t vdata, i32x4_t srsrc, uint32_t voffset, uint32_t soffset,
    uint32_t aux) __asm("llvm.amdgcn.raw.buffer.store.i16");

__device__ uint8_t
llvm_amdgcn_raw_buffer_load_b8(i32x4_t srsrc, uint32_t voffset, uint32_t soffset,
                               uint32_t aux) __asm("llvm.amdgcn.raw.buffer.load.i8");

__device__ void llvm_amdgcn_raw_buffer_store_b8(
    uint8_t vdata, i32x4_t srsrc, uint32_t voffset, uint32_t soffset,
    uint32_t aux) __asm("llvm.amdgcn.raw.buffer.store.i8");

// ==============================================================================
// CACHE POLICIES
// ==============================================================================
enum class CachePolicy {
  Standard,    // Normal C++ load/store (L1 and L2 cached)
  Global,      // Like Standard, but through the global address space (no flat)
  Streaming,   // Like Global, but non-temporal (nt)
  SystemScope  // Bypass L1 and L2 (sc0 sc1 / glc slc / scope:SYS)
};

// Store policy for put payloads written to peer memory.
//
// gfx942/gfx950: a store without sc1 is acknowledged by the local L2 (about
// 130 ns to an xGMI peer) instead of the remote memory (about 630 ns). On
// gfx9 one wave's vector loads and stores share vmcnt, so a put's source load
// otherwise waits for the previous put's remote acknowledgement. The data
// becomes visible at the next system-scope release (buffer_wbl2 sc0 sc1),
// which fence/quiet/barrier and wait_until/test perform. Other architectures
// keep write-through stores.
#if defined(__gfx942__) || defined(__gfx950__)
inline constexpr CachePolicy kPutStorePolicy = CachePolicy::Global;
#else
inline constexpr CachePolicy kPutStorePolicy = CachePolicy::SystemScope;
#endif

// Starts writing dirty L2 lines (e.g. kPutStorePolicy put payloads) back to
// memory without waiting for completion, so puts reach their target even if
// the caller issues no further fence, e.g. a put followed by a wait on a reply.
// Costs nothing measurable when L2 holds no dirty lines.
__device__ __forceinline__ void put_writeback_async() {
#if defined(__gfx942__) || defined(__gfx950__)
  asm volatile("buffer_wbl2 sc0 sc1" ::: "memory");
#endif
}

// Maps a CachePolicy to the AMDGCN buffer instruction aux bits (sc0/sc1).
__host__ __device__ constexpr uint32_t cache_policy_aux(CachePolicy p) {
#if defined(__gfx942__) || defined(__gfx950__)
  return p == CachePolicy::SystemScope ? 0b10001   // sc1|sc0
         : p == CachePolicy::Streaming ? 0b00010   // nt
                                       : 0b00000;  // wave scope
#elif defined(__GFX12__)
  return p == CachePolicy::SystemScope ? 0b11000 : 0b00000;  // scope:SYS|temporal:RT : CU_RT
#else
  return p == CachePolicy::SystemScope ? 0b11 : 0b00;  // glc slc : none
#endif
}

__device__ __forceinline__ i32x4_t make_buffer_resource(const void* base, uint32_t num_bytes) {
  uint64_t addr = reinterpret_cast<uint64_t>(base);
  i32x4_t rsrc;
  rsrc[0] = static_cast<int32_t>(addr & 0xFFFFFFFFu);
  rsrc[1] = static_cast<int32_t>(addr >> 32);
  rsrc[2] = static_cast<int32_t>(num_bytes);
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  rsrc[3] = 0;  // raw buffer descriptor: gfx1250 requires a zeroed 3rd dword
                // (see CK_BUFFER_RESOURCE_3RD_DWORD in ck/ck.hpp)
#elif defined(__gfx1201__) || defined(__GFX11__)
  rsrc[3] = 0x31014000;  // raw buffer descriptor: no stride/swizzle
#else
  rsrc[3] = 0x00020000;  // raw buffer descriptor: no stride/swizzle
#endif
  return rsrc;
}

// Single 128-bit system-scope global access; __scoped_atomic_* has no 16-byte
// form. av_* is also in upstream LLVM, global_* is AMD-only. These are plain
// (non-atomic) intrinsics to LLVM, so a compiler-only fence (singlethread
// scope, emits no instructions) keeps them from being hoisted, merged or
// dropped (e.g. in a polling loop).
#if defined(__HIP_DEVICE_COMPILE__) && ((__has_builtin(__builtin_amdgcn_av_load_b128) &&     \
                                         __has_builtin(__builtin_amdgcn_av_store_b128)) ||   \
                                        (__has_builtin(__builtin_amdgcn_global_load_b128) && \
                                         __has_builtin(__builtin_amdgcn_global_store_b128)))
#define ROCSHMEM_HAS_B128_SYS 1

using u32x4_t        = uint32_t __attribute__((ext_vector_type(4)));
using global_u32x4_t = __attribute__((address_space(1))) u32x4_t;

__device__ __forceinline__ u32x4_t load_b128_sys(const void* src) {
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
#if __has_builtin(__builtin_amdgcn_av_load_b128)
  return __builtin_amdgcn_av_load_b128((global_u32x4_t*)src, __MEMORY_SCOPE_SYSTEM);
#else
  return __builtin_amdgcn_global_load_b128((global_u32x4_t*)src, "");
#endif
}

__device__ __forceinline__ void store_b128_sys(void* dst, u32x4_t val) {
#if __has_builtin(__builtin_amdgcn_av_store_b128)
  __builtin_amdgcn_av_store_b128((global_u32x4_t*)dst, val, __MEMORY_SCOPE_SYSTEM);
#else
  __builtin_amdgcn_global_store_b128((global_u32x4_t*)dst, val, "");
#endif
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
}
#else
#define ROCSHMEM_HAS_B128_SYS 0
#endif

// Byte-layout helper for decomposing/composing a 16-byte value into two
// 64-bit halves (see AsmAccess below).
struct Uint128Halves {
  uint64_t lo;
  uint64_t hi;
};

// Any policy but Standard requires a genuine global address (symmetric heap,
// or an IPC/RDMA-mapped remote of it); Standard instead falls back to a
// plain load/store. T selects both the access width and the value type;
// only 1/2/4/8/16-byte T are supported. The SystemScope path goes through
// atomic::load_global/store_global (atomic.hpp) at relaxed/system scope;
// cross-agent visibility comes from system-scope fences (e.g. buffer_wbl2/invl2).
template <typename T, CachePolicy LoadPolicy = CachePolicy::Standard,
          CachePolicy StorePolicy = LoadPolicy>
struct AsmAccess {
  static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8 ||
                    sizeof(T) == 16,
                "AsmAccess only supports 1/2/4/8/16-byte types");
  using type = T;

  // Without ROCSHMEM_HAS_B128_SYS, a 16-byte T is split into two 64-bit atomics.
  static __device__ __forceinline__ type load(void* src) {
    if constexpr (LoadPolicy == CachePolicy::Standard) {
      return *reinterpret_cast<type*>(src);
    } else if constexpr (LoadPolicy == CachePolicy::Global) {
      using GT = const type __attribute__((address_space(1)));
      return *(GT*)src;
    } else if constexpr (LoadPolicy == CachePolicy::Streaming) {
      using GT = const type __attribute__((address_space(1)));
      return __builtin_nontemporal_load((GT*)src);
#if ROCSHMEM_HAS_B128_SYS
    } else if constexpr (sizeof(T) == 16) {
      return __builtin_bit_cast(type, load_b128_sys(src));
#else
    } else if constexpr (sizeof(T) == 16) {
      auto* halves = reinterpret_cast<uint64_t*>(src);
      Uint128Halves h{
          atomic::load_global<atomic::memory_scope::system, atomic::memory_order::relaxed>(halves),
          atomic::load_global<atomic::memory_scope::system, atomic::memory_order::relaxed>(halves +
                                                                                           1)};
      return __builtin_bit_cast(type, h);
#endif
    } else {
      return atomic::load_global<atomic::memory_scope::system, atomic::memory_order::relaxed>(
          reinterpret_cast<const type*>(src));
    }
  }

  static __device__ __forceinline__ void store(void* dst, type val) {
    if constexpr (StorePolicy == CachePolicy::Standard) {
      *reinterpret_cast<type*>(dst) = val;
    } else if constexpr (StorePolicy == CachePolicy::Global) {
      using GT  = type __attribute__((address_space(1)));
      *(GT*)dst = val;
    } else if constexpr (StorePolicy == CachePolicy::Streaming) {
      using GT = type __attribute__((address_space(1)));
      __builtin_nontemporal_store(val, (GT*)dst);
#if ROCSHMEM_HAS_B128_SYS
    } else if constexpr (sizeof(T) == 16) {
      store_b128_sys(dst, __builtin_bit_cast(u32x4_t, val));
#else
    } else if constexpr (sizeof(T) == 16) {
      Uint128Halves h = __builtin_bit_cast(Uint128Halves, val);
      auto* halves    = reinterpret_cast<uint64_t*>(dst);
      atomic::store_global<atomic::memory_scope::system, atomic::memory_order::relaxed>(halves,
                                                                                        h.lo);
      atomic::store_global<atomic::memory_scope::system, atomic::memory_order::relaxed>(halves + 1,
                                                                                        h.hi);
#endif
    } else {
      atomic::store_global<atomic::memory_scope::system, atomic::memory_order::relaxed>(
          reinterpret_cast<type*>(dst), val);
    }
  }

  static __device__ __forceinline__ type load_buffer(const void* ptr, uint32_t buf_size,
                                                     uint32_t offset) {
    return load_buffer(make_buffer_resource(ptr, buf_size), offset);
  }

  static __device__ __forceinline__ void store_buffer(void* ptr, uint32_t buf_size, uint32_t offset,
                                                      type val) {
    store_buffer(make_buffer_resource(ptr, buf_size), offset, val);
  }

  // rsrc-taking overloads: let callers hoist make_buffer_resource() out of a
  // loop so the compiler doesn't have to prove src/dst are wave-uniform on
  // every iteration (it can't, across a __noinline__ boundary, and falls
  // back to an expensive v_readfirstlane waterfall per call otherwise).
  static __device__ __forceinline__ type load_buffer(i32x4_t rsrc, uint32_t offset) {
    constexpr uint32_t aux = cache_policy_aux(LoadPolicy);
    if constexpr (sizeof(T) == 1) {
      return __builtin_bit_cast(type, llvm_amdgcn_raw_buffer_load_b8(rsrc, offset, 0, aux));
    } else if constexpr (sizeof(T) == 2) {
      return __builtin_bit_cast(type, llvm_amdgcn_raw_buffer_load_b16(rsrc, offset, 0, aux));
    } else if constexpr (sizeof(T) == 4) {
      return __builtin_bit_cast(type, llvm_amdgcn_raw_buffer_load_b32(rsrc, offset, 0, aux));
    } else if constexpr (sizeof(T) == 8) {
      return __builtin_bit_cast(type, llvm_amdgcn_raw_buffer_load_b64(rsrc, offset, 0, aux));
    } else {
      return __builtin_bit_cast(type, llvm_amdgcn_raw_buffer_load_b128(rsrc, offset, 0, aux));
    }
  }

  static __device__ __forceinline__ void store_buffer(i32x4_t rsrc, uint32_t offset, type val) {
    constexpr uint32_t aux = cache_policy_aux(StorePolicy);
    if constexpr (sizeof(T) == 1) {
      llvm_amdgcn_raw_buffer_store_b8(__builtin_bit_cast(uint8_t, val), rsrc, offset, 0, aux);
    } else if constexpr (sizeof(T) == 2) {
      llvm_amdgcn_raw_buffer_store_b16(__builtin_bit_cast(uint16_t, val), rsrc, offset, 0, aux);
    } else if constexpr (sizeof(T) == 4) {
      llvm_amdgcn_raw_buffer_store_b32(__builtin_bit_cast(uint32_t, val), rsrc, offset, 0, aux);
    } else if constexpr (sizeof(T) == 8) {
      llvm_amdgcn_raw_buffer_store_b64(__builtin_bit_cast(uint64_t, val), rsrc, offset, 0, aux);
    } else {
      llvm_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(__uint128_t, val), rsrc, offset, 0, aux);
    }
  }
};

template <typename T>
__device__ __forceinline__ T uncached_load(T* src) {
  static_assert(
      sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16,
      "uncached_load only supports 1/2/4/8/16-byte types");
  T val = AsmAccess<T, CachePolicy::SystemScope>::load(src);
  // Compiler-only acquire (emits no instructions): accesses after a poll on
  // this value can't be hoisted above it or forwarded across the wait loop.
  __atomic_signal_fence(__ATOMIC_ACQUIRE);
  return val;
}

}  // namespace rocshmem

#endif  // LIBRARY_SRC_ASSEMBLY_HPP_
