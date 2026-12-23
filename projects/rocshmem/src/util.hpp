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

#ifndef LIBRARY_SRC_UTIL_HPP_
#define LIBRARY_SRC_UTIL_HPP_

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdio>
#include <cassert>
#include <type_traits>
#include <vector>

#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "assembly.hpp"
#include "atomic.hpp"
#include "bit.hpp"
#include "constants.hpp"
#include "log.hpp"

namespace rocshmem {

#define LIKELY(X)   __builtin_expect(X, 1)
#define UNLIKELY(X) __builtin_expect(X, 0)

/**
 * @name CHECK_NNULL
 * @brief Checks if value is NOT null. If it is null print errno and exit the program.
 *
 * @param[in] value    Value to check
 * @param[in] fn_str   String describing checked function
 *
 */
#define CHECK_NNULL(value, fn_str)                                    \
  do {                                                                \
    if (UNLIKELY(nullptr == (value))) {                               \
      LOG_ERROR_ABORT("%s: %s (%d)", fn_str, strerror(errno), errno); \
    }                                                                 \
  } while (0)

/**
 * @name CHECK_ZERO
 * @brief Checks if value is zero. If it is not zero print errno and exit the program.
 *
 * @param[in] value    Value to check
 * @param[in] fn_str   String describing checked function
 *
 */
#define CHECK_ZERO(value, fn_str)                                     \
  do {                                                                \
    if (UNLIKELY(0 != (value))) {                                     \
      LOG_ERROR_ABORT("%s: %s (%d)", fn_str, strerror(errno), errno); \
    }                                                                 \
  } while (0)

/**
 * @name CHECK_HIP
 * @brief Checks if HIP command succeeded. If it is not success then it exits the program.
 *
 * @param[in] instr    HIP function to run and check
 *
 */
#define CHECK_HIP(instr)                                                    \
  do {                                                                      \
    hipError_t error = (instr);                                             \
    if (error != hipSuccess) {                                              \
      LOG_ERROR_ABORT(#instr ": %s (%d)", hipGetErrorString(error), error); \
    }                                                                       \
  } while (0)

/**
 * @name CHECK_HSA
 * @brief Checks if HSA command succeeded. If it is not success then it exits the program.
 *
 * @param[in] cmd HSA function to run and check
 *
 */
#define CHECK_HSA(cmd)                    \
  do {                                    \
    hsa_status_t error = cmd;             \
    if (error != HSA_STATUS_SUCCESS) {    \
      LOG_ERROR_EXIT(#cmd ": %d", error); \
    }                                     \
  } while (0)

/* Helper Macros for handling dynamic libraries */
#define PPCAT_NX(prefix, func_name) prefix##func_name
#define PPCAT(prefix, func_name)    PPCAT_NX(prefix, func_name)

#define STRINGIFY_NX(name) #name
#define STRINGIFY(name)    STRINGIFY_NX(name)

#define DLSYM_OPT_HELPER(func_struct, prefix, handle, func_name)                            \
  do {                                                                                      \
    *(void**)(&func_struct.func_name) = dlsym(handle, STRINGIFY(PPCAT(prefix, func_name))); \
  } while (0)

#define DLSYM_HELPER(func_struct, prefix, handle, func_name)                                \
  do {                                                                                      \
    *(void**)(&func_struct.func_name) = dlsym(handle, STRINGIFY(PPCAT(prefix, func_name))); \
    if (!func_struct.func_name) {                                                           \
      LOG_WARN("Failed to find function %s", STRINGIFY(PPCAT(prefix, func_name)));          \
      dlclose(handle);                                                                      \
      handle = nullptr;                                                                     \
      return ROCSHMEM_ERROR;                                                                \
    }                                                                                       \
  } while (0)

#define DLSYM_VAR_HELPER(func_struct, handle, var_name)                    \
  do {                                                                     \
    *(void**)(&func_struct.var_name) = dlsym(handle, STRINGIFY(var_name)); \
    if (!func_struct.var_name) {                                           \
      LOG_WARN("Failed to find function %s", STRINGIFY(var_name));         \
      dlclose(handle);                                                     \
      handle = nullptr;                                                    \
      return ROCSHMEM_ERROR;                                               \
    }                                                                      \
  } while (0)

extern const int gpu_clock_freq_mhz;

typedef struct device_prop {
  int warpSize;
  int maxThreadsPerBlock;
  char gcnArchName[256];
  int integrated;  // APU (unified memory) vs discrete GPU
} device_prop_t;

extern std::vector<device_prop_t> device_properties;

[[maybe_unused]] static int get_threads_per_block(int device_id) {
  assert(static_cast<int>(device_properties.size()) > device_id);
  return device_properties[device_id].maxThreadsPerBlock;
}

[[maybe_unused]] static int get_wf_size(int device_id) {
  assert(static_cast<int>(device_properties.size()) > device_id);
  return device_properties[device_id].warpSize;
}

[[maybe_unused]] static const char* get_arch_name(int device_id) {
  assert(static_cast<int>(device_properties.size()) > device_id);
  return device_properties[device_id].gcnArchName;
}

// True on an APU / integrated GPU (CPU-GPU unified memory), false on a
// discrete GPU. Used to pick host-coherent vs fine-grained-device memory for
// CPU/GPU-shared control flags that are signaled with unfenced CPU stores.
[[maybe_unused]] static bool is_integrated_device(int device_id) {
  assert(static_cast<int>(device_properties.size()) > device_id);
  return device_properties[device_id].integrated != 0;
}

/* Device-side internal functions */
[[maybe_unused]] __device__ __forceinline__ uint32_t lowerID() {
  return __ffsll(__ballot(1)) - 1;
}

[[maybe_unused]] __device__ __forceinline__ int wave_SZ() {
  return __popcll(__ballot(1));
}

/*
 * Returns v as read from the first active lane, which tells the compiler the
 * value is wave-uniform so it can live in SGPRs and drive scalar branches.
 *
 * Only use this on values that are already identical in every active lane by
 * API contract: arguments of _wave/_wg calls and fields loaded from team or
 * context objects. The compiler cannot prove that on its own: arguments of an
 * out-of-line function arrive in VGPRs, and every load through a generic
 * (flat) pointer is treated as divergent. Divergent-looking values turn
 * barrier-containing path selection into exec-mask regions (see
 * IPCContext::reduce_wg) and force a v_readfirstlane waterfall around every
 * buffer load/store whose resource is built from them (copy_bulk).
 *
 * Do not use on per-thread API arguments (rocshmem_putmem, ...): lanes may
 * pass different values there.
 *
 * __builtin_amdgcn_readfirstlane only takes int, so 64-bit values (pointers,
 * size_t) are read as two 32-bit halves. A bool is read as an int; use it to
 * make a path selection uniform when the values it is computed from must keep
 * their provenance (pointers used for memory access).
 *
 * A pointer rebuilt from integers has lost its provenance, so every access
 * through it would be a flat_* instruction. The result is therefore returned
 * through the global address space, which turns those accesses into global_*.
 * Only pass pointers to global memory (symmetric heap, peer-mapped heap,
 * device buffers), never LDS or scratch.
 */
template <typename T>
[[maybe_unused]] __device__ __forceinline__ T wave_uniform(T v) {
  static_assert(sizeof(T) == 1 || sizeof(T) == 4 || sizeof(T) == 8,
                "wave_uniform: bool, 32- or 64-bit values only");
  if constexpr (sizeof(T) == 1) {
    static_assert(std::is_same_v<T, bool>, "wave_uniform: bool is the only 1-byte type");
    return __builtin_amdgcn_readfirstlane(static_cast<int>(v)) != 0;
  } else if constexpr (sizeof(T) == 4) {
    return __builtin_bit_cast(T, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v)));
  } else {
    uint64_t u  = __builtin_bit_cast(uint64_t, v);
    uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32)));
    const uint64_t r = (static_cast<uint64_t>(hi) << 32) | lo;
    if constexpr (std::is_pointer_v<T>) {
      using Pointee = std::remove_pointer_t<T>;
      return (T)(__attribute__((address_space(1))) Pointee*)r;
    } else {
      return __builtin_bit_cast(T, r);
    }
  }
}

/*
 * wave_uniform() for code shared by per-thread and _wave/_wg callers: only the
 * group callers may assume the value is uniform, so this is the identity
 * unless Uniform is set.
 */
template <bool Uniform, typename T>
[[maybe_unused]] __device__ __forceinline__ T wave_uniform_if(T v) {
  if constexpr (Uniform) {
    return wave_uniform(v);
  } else {
    return v;
  }
}

/*
 * Returns true if the caller's thread index is (0, 0, 0) in its block.
 */
[[maybe_unused]] __device__ __forceinline__ bool is_thread_zero_in_block() {
  return hipThreadIdx_x == 0 && hipThreadIdx_y == 0 && hipThreadIdx_z == 0;
}

/*
 * Returns true if the caller's block index is (0, 0, 0) in its grid.  All
 * threads in the same block will return the same answer.
 */
[[maybe_unused]] __device__ __forceinline__ bool is_block_zero_in_grid() {
  return hipBlockIdx_x == 0 && hipBlockIdx_y == 0 && hipBlockIdx_z == 0;
}

/*
 * Returns the number of threads in the caller's flattened thread block.
 */
[[maybe_unused]] __device__ __forceinline__ int get_flat_block_size() {
  return hipBlockDim_x * hipBlockDim_y * hipBlockDim_z;
}

/*
 * Returns the number of threads in the caller's flattened grid.
 */
[[maybe_unused]] __device__ __forceinline__ int get_flat_grid_size() {
  return get_flat_block_size() * hipGridDim_x * hipGridDim_y * hipGridDim_z;
}

/*
 * Returns the flattened thread index of the calling thread within its
 * thread block.
 */
[[maybe_unused]] __device__ __forceinline__ int get_flat_block_id() {
  return hipThreadIdx_x + hipThreadIdx_y * hipBlockDim_x +
         hipThreadIdx_z * hipBlockDim_x * hipBlockDim_y;
}

/*
 * Returns the number of blocks in the caller's flattened grid.
 */
[[maybe_unused]] __device__ __forceinline__ int get_grid_num_blocks() {
  return hipGridDim_x * hipGridDim_y * hipGridDim_z;
}

/*
 * Returns the flattened block index that the calling thread is a member of in
 * in the grid. Callers from the same block will have the same index.
 */
[[maybe_unused]] __device__ __forceinline__ int get_flat_grid_id() {
  return hipBlockIdx_x + hipBlockIdx_y * hipGridDim_x + hipBlockIdx_z * hipGridDim_x * hipGridDim_y;
}

/*
 * Returns the flattened thread index of the calling thread within the grid.
 */
[[maybe_unused]] __device__ __forceinline__ int get_flat_id() {
  return get_flat_grid_id() * (hipBlockDim_x * hipBlockDim_y * hipBlockDim_z) + get_flat_block_id();
}

/*
 * Returns true if the caller's thread flad_id is 0 in its wave.
 */
[[maybe_unused]] __device__ __forceinline__ bool is_thread_zero_in_wave() {
  return (get_flat_block_id() % WF_SIZE) == 0;
}

/*
 * Returns true if the caller's thread flat_id is in the zero'th wave.
 */
[[maybe_unused]] __device__ __forceinline__ bool is_wave_zero_in_block() {
  return (get_flat_block_id() / WF_SIZE) == 0;
}

[[maybe_unused]] __device__ __forceinline__ uint64_t get_active_lane_mask() {
  return __ballot(true);
}

[[maybe_unused]] __device__ __forceinline__ int get_active_lane_count(uint64_t active_lane_mask) {
  return popcount(active_lane_mask);
}

[[maybe_unused]] __device__ __forceinline__ int get_active_lane_count() {
  return get_active_lane_count(get_active_lane_mask());
}

[[maybe_unused]] __device__ __forceinline__ int get_active_lane_num(uint64_t active_lane_mask) {
  return popcount(active_lane_mask & (__lanemask_eq() - 1));
}

[[maybe_unused]] __device__ __forceinline__ int get_active_lane_num() {
  return get_active_lane_num(get_active_lane_mask());
}

[[maybe_unused]] __device__ __forceinline__ int get_first_active_lane_id(
    uint64_t active_lane_mask) {
  return countr_zero(active_lane_mask);
}

[[maybe_unused]] __device__ __forceinline__ int get_first_active_lane_id() {
  return get_first_active_lane_id(get_active_lane_mask());
}

[[maybe_unused]] __device__ __forceinline__ bool is_first_active_lane(uint64_t active_lane_mask) {
  return get_active_lane_num(active_lane_mask) == 0;
}

[[maybe_unused]] __device__ __forceinline__ bool is_first_active_lane() {
  return is_first_active_lane(get_active_lane_mask());
}

[[maybe_unused]] __device__ __forceinline__ int get_last_active_lane_id(uint64_t active_lane_mask) {
  return bit_log2(active_lane_mask);
}

[[maybe_unused]] __device__ __forceinline__ int get_last_active_lane_id() {
  return get_last_active_lane_id(get_active_lane_mask());
}

[[maybe_unused]] __device__ __forceinline__ bool is_last_active_lane(uint64_t active_lane_mask) {
  return get_active_lane_num(active_lane_mask) == get_active_lane_count(active_lane_mask) - 1;
}

__device__ __forceinline__ bool is_last_active_lane() {
  return is_last_active_lane(get_active_lane_mask());
}

/**
 * Grid barrier implementation using a global counter.
 * All the work-groups must be co-resident on the GPU for this to work
 * correctly.
 */
[[maybe_unused]] __forceinline__ __device__ void grid_barrier(int* global_counter, int num_blocks) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    atomic::fetch_add<atomic::memory_scope::device, atomic::memory_order::relaxed>(
        &global_counter[0], 1);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    while (atomic::load<atomic::memory_scope::device, atomic::memory_order::relaxed>(
               global_counter) != num_blocks)
      ;
  }
  __syncthreads();
}

#define SPIN_LOCK_INVALID  0xdead
#define SPIN_LOCK_UNLOCKED 0x1234
#define SPIN_LOCK_LOCKED   0xabcd

/*
 * Each thread in wave tries to acquire a different lock.
 */
[[maybe_unused]] __device__ __forceinline__ bool spin_lock_try_acquire_unique(uint32_t* lock) {
  uint32_t lock_val = SPIN_LOCK_UNLOCKED;

  atomic::compare_exchange_strong<atomic::memory_scope::device, atomic::memory_order::acquire,
                                  atomic::memory_order::acquire>(lock, lock_val, SPIN_LOCK_LOCKED);

  return lock_val == SPIN_LOCK_UNLOCKED;
}

/*
 * Each thread in wave acquires a different lock.
 * (deadlock if locks are not different)
 */
[[maybe_unused]] __device__ __forceinline__ void spin_lock_acquire_unique(uint32_t* lock) {
  while (!spin_lock_try_acquire_unique(lock)) {
    // spin
  }
}

/*
 * Each thread in wave releases a different lock.
 */
[[maybe_unused]] __device__ __forceinline__ void spin_lock_release_unique(uint32_t* lock) {
  atomic::store<atomic::memory_scope::device, atomic::memory_order::release>(lock,
                                                                             SPIN_LOCK_UNLOCKED);
}

/*
 * Threads in activemask together try to acquire the same lock.
 */
[[maybe_unused]] __device__ __forceinline__ bool spin_lock_try_acquire_shared(uint32_t* lock,
                                                                              uint64_t activemask) {
  uint32_t lock_val = SPIN_LOCK_INVALID;

  if (is_first_active_lane(activemask)) {
    lock_val = SPIN_LOCK_UNLOCKED;
    atomic::compare_exchange_strong<atomic::memory_scope::device, atomic::memory_order::acquire,
                                    atomic::memory_order::acquire>(lock, lock_val,
                                                                   SPIN_LOCK_LOCKED);
  }
  lock_val = __shfl(lock_val, get_first_active_lane_id(activemask));

  return lock_val == SPIN_LOCK_UNLOCKED;
}

/*
 * Threads in activemask together acquire the same lock.
 */
[[maybe_unused]] __device__ __forceinline__ void spin_lock_acquire_shared(uint32_t* lock,
                                                                          uint64_t activemask) {
  while (!spin_lock_try_acquire_shared(lock, activemask)) {
    // spin
  }
}

/*
 * Threads in activemask together release the same lock.
 */
[[maybe_unused]] __device__ __forceinline__ void spin_lock_release_shared(uint32_t* lock,
                                                                          uint64_t activemask) {
  if (is_first_active_lane(activemask)) {
    atomic::store<atomic::memory_scope::device, atomic::memory_order::release>(lock,
                                                                               SPIN_LOCK_UNLOCKED);
  }
}

#define LOAD(VAR)       __atomic_load_n((VAR), __ATOMIC_SEQ_CST)
#define STORE(DST, SRC) __atomic_store_n((DST), (SRC), __ATOMIC_SEQ_CST)

enum class MemcpyKind { Put, Get, PutBlocking, GetBlocking };

constexpr bool is_put(MemcpyKind k) {
  return k == MemcpyKind::Put || k == MemcpyKind::PutBlocking;
}

constexpr bool is_blocking(MemcpyKind k) {
  return k == MemcpyKind::PutBlocking || k == MemcpyKind::GetBlocking;
}

// Whenever LoadPolicy/StorePolicy isn't Standard, the tail loop's
// AsmAccess::load/store (assembly.hpp) require dst/src to be genuine global
// addresses (symmetric heap, or an IPC/RDMA-mapped remote of it).
//
// Uniform: dst/src/n_chunks are the same in every lane (wave/wg copies). The
// buffer resources are then built from wave_uniform() bases so they live in
// SGPRs; otherwise the backend wraps every buffer op in a v_readfirstlane
// waterfall loop, which also drains loadcnt before each load. Only the
// resource bases are made uniform: dst/src keep their provenance, so the
// tail loop's plain accesses stay global_* instead of degrading to flat_*.
template <typename ChunkT, CachePolicy LoadPolicy, CachePolicy StorePolicy, int Unroll,
          bool Uniform = false>
__device__ __forceinline__ void copy_bulk(void* dst, void* src, int n_chunks, int tid, int stride) {
  constexpr int ChunkSize = sizeof(ChunkT);
  using Acc               = AsmAccess<ChunkT, LoadPolicy, StorePolicy>;
  using T                 = typename Acc::type;

  const uint32_t buf_bytes = static_cast<uint32_t>(n_chunks * ChunkSize);
  i32x4_t src_rsrc, dst_rsrc;
  if constexpr (Uniform) {
    src_rsrc = make_buffer_resource(wave_uniform(src), buf_bytes);
    dst_rsrc = make_buffer_resource(wave_uniform(dst), buf_bytes);
  } else {
    src_rsrc = make_buffer_resource(src, buf_bytes);
    dst_rsrc = make_buffer_resource(dst, buf_bytes);
  }

  int chunk_batch = stride * Unroll;
  int offset      = 0;
  T regs[Unroll]  = {};

  auto load_batch = [&](T(&r)[Unroll], int base) {
#pragma unroll
    for (int u = 0; u < Unroll; ++u) {
      r[u] =
          Acc::load_buffer(src_rsrc, static_cast<uint32_t>((base + tid + u * stride) * ChunkSize));
    }
  };
  auto store_batch = [&](const T(&r)[Unroll], int base) {
#pragma unroll
    for (int u = 0; u < Unroll; ++u) {
      Acc::store_buffer(dst_rsrc, static_cast<uint32_t>((base + tid + u * stride) * ChunkSize),
                        r[u]);
    }
  };

  // Group copies: software-pipelined double buffering. The loads of batch k+1
  // are issued before the stores of batch k, so a wave keeps two batches in
  // flight. On gfx9, loads and stores retire through one in-order vmcnt, so in
  // the single-buffered loop below a batch's loads also wait for the previous
  // batch's stores. Costs Unroll more data registers than that loop.
  if constexpr (Uniform) {
    if (offset + 2 * chunk_batch <= n_chunks) {
      // Drain everything first. A FLAT access that may still be pending (from
      // the caller, or this copy's prefix) makes the waitcnt pass assume
      // out-of-order vmcnt and wait for vmcnt(0) inside the loop, which
      // serializes the pipeline. The builtin is a real s_waitcnt the pass sees.
      __builtin_amdgcn_s_waitcnt(0);
      // Write-back puts stream here: nt stores add about 5% one-wave bandwidth
      // (gfx950) and keep a large payload from displacing the caller's L2 lines.
      constexpr CachePolicy PipeSP =
          StorePolicy == CachePolicy::Global ? CachePolicy::Streaming : StorePolicy;
      auto store_batch = [&](const T(&r)[Unroll], int base) {
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
          AsmAccess<ChunkT, LoadPolicy, PipeSP>::store_buffer(
              dst_rsrc, static_cast<uint32_t>((base + tid + u * stride) * ChunkSize), r[u]);
        }
      };
      T next[Unroll];
      load_batch(regs, offset);
      while (true) {
        load_batch(next, offset + chunk_batch);
        store_batch(regs, offset);
        offset += chunk_batch;
        if (offset + 2 * chunk_batch > n_chunks) {
          store_batch(next, offset);
          offset += chunk_batch;
          break;
        }
        load_batch(regs, offset + chunk_batch);
        store_batch(next, offset);
        offset += chunk_batch;
        if (offset + 2 * chunk_batch > n_chunks) {
          store_batch(regs, offset);
          offset += chunk_batch;
          break;
        }
      }
    }
  }

  // Unrolled block copy: issue all Unroll loads first to fill the memory pipeline,
  // then drain with stores. Hardware RAW tracking ensures load→store ordering per reg.
  for (; offset + chunk_batch <= n_chunks; offset += chunk_batch) {
    load_batch(regs, offset);
    store_batch(regs, offset);
  }

  // Group copies: the resources span exactly n_chunks, and buffer accesses past
  // num_records load 0 and drop stores, so one more batch copies the tail with
  // no per-chunk loop. The loop below would make each chunk's load wait for
  // the previous chunk's store (shared vmcnt).
  if constexpr (Uniform) {
    if (offset < n_chunks) {
      load_batch(regs, offset);
      store_batch(regs, offset);
    }
    return;
  }

  // Tail: remaining chunks that don't fill a full unrolled batch
  for (int i = offset + tid; i < n_chunks; i += stride) {
    T val = Acc::load(static_cast<uint8_t*>(src) + i * ChunkSize);
    Acc::store(static_cast<uint8_t*>(dst) + i * ChunkSize, val);
  }
}

template <CachePolicy LP, CachePolicy SP>
__device__ __forceinline__ void copy_prefix(uint8_t* dst, uint8_t* src, size_t prefix) {
  // Bottom-up evaluation mathematically guarantees alignment buildup without checking
  if (prefix & 1) {
    AsmAccess<uint8_t, LP, SP>::store(dst, AsmAccess<uint8_t, LP, SP>::load(src));
    dst += 1;
    src += 1;
  }
  if (prefix & 2) {
    AsmAccess<uint16_t, LP, SP>::store(dst, AsmAccess<uint16_t, LP, SP>::load(src));
    dst += 2;
    src += 2;
  }
  if (prefix & 4) {
    AsmAccess<uint32_t, LP, SP>::store(dst, AsmAccess<uint32_t, LP, SP>::load(src));
    dst += 4;
    src += 4;
  }
  if (prefix & 8) {
    AsmAccess<uint64_t, LP, SP>::store(dst, AsmAccess<uint64_t, LP, SP>::load(src));
  }
}

template <CachePolicy LP, CachePolicy SP>
__device__ __forceinline__ void copy_suffix(uint8_t* dst, uint8_t* src, size_t remainder) {
  if (remainder & 8) {
    AsmAccess<uint64_t, LP, SP>::store(dst, AsmAccess<uint64_t, LP, SP>::load(src));
    dst += 8;
    src += 8;
  }
  if (remainder & 4) {
    AsmAccess<uint32_t, LP, SP>::store(dst, AsmAccess<uint32_t, LP, SP>::load(src));
    dst += 4;
    src += 4;
  }
  if (remainder & 2) {
    AsmAccess<uint16_t, LP, SP>::store(dst, AsmAccess<uint16_t, LP, SP>::load(src));
    dst += 2;
    src += 2;
  }
  if (remainder & 1) {
    AsmAccess<uint8_t, LP, SP>::store(dst, AsmAccess<uint8_t, LP, SP>::load(src));
  }
}

template <CachePolicy LP, CachePolicy SP>
__device__ __forceinline__ void copy_remainder(uint8_t* dst, uint8_t* src, int size) {
  while (size > 0) {
    // Dynamically check alignment at the current pointer position
    uintptr_t align = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);

    if (__builtin_expect(size >= 8 && __builtin_is_aligned(align, 8), 1)) {
      auto val = AsmAccess<uint64_t, LP, SP>::load(src);
      AsmAccess<uint64_t, LP, SP>::store(dst, val);
      dst += 8;
      src += 8;
      size -= 8;
    } else if (size >= 4 && __builtin_is_aligned(align, 4)) {
      auto val = AsmAccess<uint32_t, LP, SP>::load(src);
      AsmAccess<uint32_t, LP, SP>::store(dst, val);
      dst += 4;
      src += 4;
      size -= 4;
    } else if (size >= 2 && __builtin_is_aligned(align, 2)) {
      auto val = AsmAccess<uint16_t, LP, SP>::load(src);
      AsmAccess<uint16_t, LP, SP>::store(dst, val);
      dst += 2;
      src += 2;
      size -= 2;
    } else {
      auto val = AsmAccess<uint8_t, LP, SP>::load(src);
      AsmAccess<uint8_t, LP, SP>::store(dst, val);
      dst += 1;
      src += 1;
      size -= 1;
    }
  }
}

// Uniform: see copy_bulk. The caller must also pass a uniform size.
template <typename ChunkT, CachePolicy LP, CachePolicy SP, int Unroll, bool Uniform = false>
__device__ __forceinline__ void copy_aligned_body(uint8_t* dst, uint8_t* src, size_t size, int tid,
                                                  int stride) {
  constexpr int ChunkSize = sizeof(ChunkT);
  uintptr_t dst_addr      = reinterpret_cast<uintptr_t>(dst);
  uintptr_t src_addr      = reinterpret_cast<uintptr_t>(src);
  if constexpr (Uniform) {
    // Alignment/prefix decisions become scalar branches. Only the integer
    // copies are made uniform; dst/src themselves are left alone.
    dst_addr = wave_uniform(dst_addr);
    src_addr = wave_uniform(src_addr);
  }

  if (((dst_addr ^ src_addr) & (ChunkSize - 1)) != 0) {
    for (size_t i = static_cast<size_t>(tid); i < size; i += static_cast<size_t>(stride)) {
      auto val = AsmAccess<uint8_t, LP, SP>::load(src + i);
      AsmAccess<uint8_t, LP, SP>::store(dst + i, val);
    }
    return;
  }

  size_t prefix = __builtin_align_up(dst_addr, ChunkSize) - dst_addr;
  if (tid == 0 && prefix > 0) {
    copy_prefix<LP, SP>(dst, src, prefix);
  }
  dst += prefix;
  src += prefix;
  size -= prefix;

  int n_chunks  = static_cast<int>(size / ChunkSize);
  int remainder = static_cast<int>(size % ChunkSize);

  copy_bulk<ChunkT, LP, SP, Unroll, Uniform>(dst, src, n_chunks, tid, stride);

  if (tid == 0 && remainder > 0) {
    copy_suffix<LP, SP>(dst + static_cast<size_t>(n_chunks) * ChunkSize,
                        src + static_cast<size_t>(n_chunks) * ChunkSize, remainder);
  }
}

template <typename ChunkT, CachePolicy LP, CachePolicy SP>
__device__ __forceinline__ bool copy_one_pass_as(uint8_t* dst, uint8_t* src, size_t size, int tid,
                                                 int stride) {
  if (size > sizeof(ChunkT) * static_cast<size_t>(stride)) {
    return false;
  }
  const size_t offset = static_cast<size_t>(tid) * sizeof(ChunkT);
  if (offset < size) {
    AsmAccess<ChunkT, LP, SP>::store(dst + offset, AsmAccess<ChunkT, LP, SP>::load(src + offset));
  }
  return true;
}

// Group-cooperative copy of a region that needs at most one access per thread,
// at the widest width the alignment of dst, src and size allows. The width is a
// scalar decision and each thread does at most one load/store pair, so small
// _wg/_wave transfers avoid copy_aligned_body's prefix/suffix chains and
// copy_remainder's per-lane alignment loop. dst/src/size must be uniform.
// Returns false, having copied nothing, if one pass is not enough.
template <CachePolicy LP, CachePolicy SP>
__device__ __forceinline__ bool copy_one_pass(uint8_t* dst, uint8_t* src, size_t size, int tid,
                                              int stride) {
  const uintptr_t align =
      wave_uniform(reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | size);
  if ((align & 15) == 0) {
    return copy_one_pass_as<__uint128_t, LP, SP>(dst, src, size, tid, stride);
  }
  // Up to one byte per thread gains nothing from a wider access: skip the
  // remaining width tests.
  if (size > static_cast<size_t>(stride)) {
    if ((align & 7) == 0) {
      return copy_one_pass_as<uint64_t, LP, SP>(dst, src, size, tid, stride);
    }
    if ((align & 3) == 0) {
      return copy_one_pass_as<uint32_t, LP, SP>(dst, src, size, tid, stride);
    }
    if ((align & 1) == 0) {
      return copy_one_pass_as<uint16_t, LP, SP>(dst, src, size, tid, stride);
    }
  }
  return copy_one_pass_as<uint8_t, LP, SP>(dst, src, size, tid, stride);
}

// ==============================================================================
// LANE, WAVE, AND WG IMPLEMENTATIONS
// ==============================================================================
template <MemcpyKind Kind = MemcpyKind::Put, int Unroll = 8>
[[maybe_unused]] __device__ __forceinline__ void memcpy_lane(void* dst, void* src, size_t size) {
  if (size == 0)
    return;

  constexpr CachePolicy LP = is_put(Kind) ? CachePolicy::Standard : CachePolicy::SystemScope;
  constexpr CachePolicy SP = is_put(Kind) ? CachePolicy::SystemScope : CachePolicy::Standard;

  // Many threads, large transfer: use cached Standard policy + system fences
  if (size >= 16 && get_flat_block_size() > 4) {
    if constexpr (!is_put(Kind)) {
      atomic::threadfence<atomic::memory_scope::system, atomic::memory_order::acquire>();
    }

    copy_aligned_body<__uint128_t, CachePolicy::Standard, CachePolicy::Standard, Unroll>(
        static_cast<uint8_t*>(dst), static_cast<uint8_t*>(src), size, 0, 1);

    if constexpr (is_put(Kind)) {
      atomic::threadfence<atomic::memory_scope::system, atomic::memory_order::release>();
    }
  }
  // Normal cache-bypass path for small transfers or single-lane execution
  else {
    if (size >= 16) {
      copy_aligned_body<__uint128_t, LP, SP, Unroll>(static_cast<uint8_t*>(dst),
                                                     static_cast<uint8_t*>(src), size, 0, 1);
    } else {
      copy_remainder<LP, SP>(static_cast<uint8_t*>(dst), static_cast<uint8_t*>(src), size);
    }
  }
}

// memcpy_wave is group-cooperative: every lane in the wave passes the same
// dst/src and only differs by wave_tid/wave_size
template <MemcpyKind Kind = MemcpyKind::Put, int Unroll = 8>
[[maybe_unused]] __device__ __forceinline__ void memcpy_wave(void* dst, void* src, size_t size) {
  // See copy_bulk: size drives branches; dst/src are made uniform only where
  // they feed control flow or a buffer resource.
  size = wave_uniform(size);
  if (size == 0)
    return;

  constexpr CachePolicy LP = is_put(Kind) ? CachePolicy::Standard : CachePolicy::SystemScope;
  constexpr CachePolicy SP = is_put(Kind) ? kPutStorePolicy : CachePolicy::Standard;

  int wave_tid = get_flat_block_id() % WF_SIZE;
  int wave_size{wave_SZ()};

  if (copy_one_pass<LP, SP>(static_cast<uint8_t*>(dst), static_cast<uint8_t*>(src), size, wave_tid,
                            wave_size)) {
    return;
  }

  if (size >= 16) {
    copy_aligned_body<__uint128_t, LP, SP, Unroll, /*Uniform=*/true>(
        static_cast<uint8_t*>(dst), static_cast<uint8_t*>(src), size, wave_tid, wave_size);
  } else {
    // Small sizes skip bulk setup entirely
    if (wave_tid == 0) {
      copy_remainder<LP, SP>(static_cast<uint8_t*>(dst), static_cast<uint8_t*>(src), size);
    }
  }
}

template <MemcpyKind Kind = MemcpyKind::Put, int Unroll = 8>
[[maybe_unused]] __device__ __forceinline__ void memcpy_wg(void* dst, void* src, size_t size) {
  // Group-cooperative like memcpy_wave: every thread passes the same values.
  size = wave_uniform(size);
  if (size == 0)
    return;

  constexpr CachePolicy LP = is_put(Kind) ? CachePolicy::Standard : CachePolicy::SystemScope;
  constexpr CachePolicy SP = is_put(Kind) ? kPutStorePolicy : CachePolicy::Standard;

  int tid    = get_flat_block_id();
  int stride = get_flat_block_size();

  if (!copy_one_pass<LP, SP>(static_cast<uint8_t*>(dst), static_cast<uint8_t*>(src), size, tid,
                             stride)) {
    if (size >= 16) {
      copy_aligned_body<__uint128_t, LP, SP, Unroll, /*Uniform=*/true>(
          static_cast<uint8_t*>(dst), static_cast<uint8_t*>(src), size, tid, stride);
    } else {
      // Small sizes skip bulk setup entirely
      if (tid == 0) {
        copy_remainder<LP, SP>(static_cast<uint8_t*>(dst), static_cast<uint8_t*>(src), size);
      }
    }
  }

  // Write-back put stores sit in L2 until a system-scope release, which callers
  // typically issue from one thread (e.g. __syncthreads(), then quiet() on
  // thread 0). That release covers only stores already in L2, and on gfx9
  // neither s_barrier nor __syncthreads() waits for other waves' stores. So in
  // multi-wave groups each wave waits for its own stores to reach L2 (about
  // 130 ns). A single wave needs no wait: its later release is ordered behind
  // its own stores.
  if constexpr (SP == CachePolicy::Global) {
    if (stride > WF_SIZE) {
      __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
  }
}

/* Is ptr_b in range [ptr_a, ptr_a + len_a) */
[[maybe_unused]]
__host__ __device__ static bool is_ptr_in_range(uintptr_t ptr_a, size_t len_a, uintptr_t ptr_b) {
  if ((len_a == 0) || (ptr_b < ptr_a)) {
    return false;
  }

  return static_cast<size_t>(ptr_b - ptr_a) < len_a;
}

int rocm_init();

void rocm_memory_lock_to_fine_grain(void* ptr, size_t size, void** gpu_ptr, int gpu_id);

}  // namespace rocshmem

#endif  // LIBRARY_SRC_UTIL_HPP_
