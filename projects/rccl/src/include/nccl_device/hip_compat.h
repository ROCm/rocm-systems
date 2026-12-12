#ifndef _NCCL_DEVICE_HIP_COMPAT_H_
#define _NCCL_DEVICE_HIP_COMPAT_H_

/*
 * This header provides compatibility between CUDA and HIP for the nccl_device
 * headers. It defines unified macros and provides HIP implementations of
 * CUDA-specific constructs.
 *
 * Usage: Include this header FIRST in nccl_device headers, then use
 * NCCL_DEVICE_COMPILE instead of __CUDACC__ for device code guards.
 *
 * "NO HIP EQUIVALENT:" marks NVIDIA-only features (e.g. NVLINK multicast).
 */

////////////////////////////////////////////////////////////////////////////////
// Unified device compiler detection
//
// NCCL_DEVICE_COMPILE: defined when compiling device code (CUDA or HIP)
// NCCL_HIP_PLATFORM:   defined when targeting AMD/HIP
// NCCL_CUDA_PLATFORM:  defined when targeting NVIDIA/CUDA
////////////////////////////////////////////////////////////////////////////////

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define NCCL_HIP_PLATFORM 1
#elif defined(__CUDACC__)
#define NCCL_CUDA_PLATFORM 1
#endif
// Key device-compile on the device translation unit (compiled by hipcc/nvcc),
// not the HIP *platform* macro. A pure host-only build defines __HIP_PLATFORM_AMD__
// to get AMD types but is NOT compiled by hipcc, so it must not pull in device
// template bodies. __HIPCC__ / __CUDACC__ are set for BOTH the host and device
// passes of a real device compile, so real builds -- including the device-TU host
// pass that declares device-only types (ncclGin, ncclCoopCta, barrier sessions) --
// are unaffected.
#if defined(__HIPCC__) || defined(__CUDACC__)
#define NCCL_DEVICE_COMPILE 1
#else
#define NCCL_DEVICE_COMPILE 0
#endif

// Backward-compat aliases for the IR bitcode binding layer (PR #6435).
#define NCCL_CHECK_CUDACC NCCL_DEVICE_COMPILE

////////////////////////////////////////////////////////////////////////////////
// CUDA driver memory-location enum shim (host-NUMA)
// The GIN put-fence compares memType to HOST_NUMA, which dev_runtime.cc writes for host VMM segments.
// HIP below 7.12 has no such enumerator, so define it here; NVIDIA and ROCm >= 7.12 are untouched.
////////////////////////////////////////////////////////////////////////////////

// 7.0.2.x backport: alias the real HostNuma (hipify does not map it); the CMake probe tells it from stock 7.0.2.
// HIP_VERSION because rocmwrap.h is not included yet; unhipified host tests pin ROCM_VERSION < 7.12.
#if defined(__HIP_PLATFORM_AMD__) && ((HIP_VERSION) < 71260540 || (defined(ROCM_VERSION) && ROCM_VERSION < 71200)) && \
    !defined(CU_MEM_LOCATION_TYPE_HOST_NUMA)
#if (HIP_VERSION) >= 70051831 && (HIP_VERSION) < 70060000 && defined(RCCL_HIP_MEM_LOCATION_HOST_SUPPORTED)
// TODO: drop this alias once the 7.0.2.2 hipify ships the LCOMPILER-2603 mapping.
#define CU_MEM_LOCATION_TYPE_HOST_NUMA hipMemLocationTypeHostNuma
#else
#define CU_MEM_LOCATION_TYPE_HOST_NUMA 3
#endif
#endif

////////////////////////////////////////////////////////////////////////////////
// Device function qualifiers
////////////////////////////////////////////////////////////////////////////////

#if NCCL_DEVICE_COMPILE
#define NCCL_DEVICE_INLINE __device__ __forceinline__
#define NCCL_HOST_DEVICE_INLINE __host__ __device__ __forceinline__
#else
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#define NCCL_DEVICE_INLINE
#define NCCL_HOST_DEVICE_INLINE inline __attribute__((always_inline))
#endif

////////////////////////////////////////////////////////////////////////////////
// Architecture detection
//
// NCCL_DEVICE_ARCH: Non-zero when compiling for device
// Use this instead of __CUDA_ARCH__ or __HIP_DEVICE_COMPILE__
////////////////////////////////////////////////////////////////////////////////

#if defined(__CUDA_ARCH__)
#define NCCL_DEVICE_ARCH __CUDA_ARCH__
#elif defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
  // Map HIP GFX versions to a comparable value
  // MI200 (gfx90a) and MI300 (gfx942) are roughly Hopper-class
#if defined(__gfx942__) || defined(__gfx950__)
#define NCCL_DEVICE_ARCH 942  // MI300 class
#elif defined(__gfx90a__)
#define NCCL_DEVICE_ARCH 90   // MI200 class
#elif defined(__gfx908__)
#define NCCL_DEVICE_ARCH 80   // MI100 class
#else
#define NCCL_DEVICE_ARCH 70   // Generic GCN
#endif
#else
#define NCCL_DEVICE_ARCH 0
#endif

#define NCCL_CHECK_CUDA_ARCH NCCL_DEVICE_ARCH

// Hopper+ features (multimem, etc.) - NVIDIA only
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define NCCL_ARCH_HAS_MULTIMEM 1
#else
#define NCCL_ARCH_HAS_MULTIMEM 0
#endif

////////////////////////////////////////////////////////////////////////////////
// Wave/Warp size abstraction
////////////////////////////////////////////////////////////////////////////////

#if defined(NCCL_HIP_PLATFORM)
  // AMD GPUs use 64-wide waves (or 32 in wave32 mode)
#if defined(__GFX10__) || defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || \
  defined(__gfx1102__) || defined(__gfx1200__) || defined(__gfx1201__) || (defined(__gfx1250__) || defined(__gfx1250_strict__))
#define NCCL_WARP_SIZE 32
#else
#define NCCL_WARP_SIZE 64
#endif
#else
#define NCCL_WARP_SIZE 32
#endif

////////////////////////////////////////////////////////////////////////////////
// Memory ordering types for atomic operations
//
// These provide a unified interface matching cuda::memory_order
////////////////////////////////////////////////////////////////////////////////

#if NCCL_DEVICE_COMPILE

#if defined(NCCL_HIP_PLATFORM)

namespace nccl_hip {

// Memory order enumeration matching cuda::memory_order
enum memory_order {
  memory_order_relaxed = __ATOMIC_RELAXED,
  memory_order_acquire = __ATOMIC_ACQUIRE,
  memory_order_release = __ATOMIC_RELEASE,
  memory_order_acq_rel = __ATOMIC_ACQ_REL,
  memory_order_seq_cst = __ATOMIC_SEQ_CST
};

// Thread scope enumeration
enum thread_scope {
  thread_scope_thread = 0,
  thread_scope_block = 1,
  thread_scope_device = 2,
  thread_scope_system = 3
};

// Map thread_scope to Clang scoped-atomic memory scope
NCCL_DEVICE_INLINE constexpr int toMemoryScope(thread_scope scope) {
  switch (scope) {
  case thread_scope_thread:
    return __MEMORY_SCOPE_SINGLE;
  case thread_scope_block:
    return __MEMORY_SCOPE_WRKGRP;
  case thread_scope_device:
    return __MEMORY_SCOPE_DEVICE;
  case thread_scope_system:
  default:
    return __MEMORY_SCOPE_SYSTEM;
  }
}

////////////////////////////////////////////////////////////////////////////////
// atomic_ref implementation for HIP
//
// Provides cuda::atomic_ref-compatible interface using scoped atomics
////////////////////////////////////////////////////////////////////////////////

template <typename T, thread_scope Scope = thread_scope_system>
struct atomic_ref {
  T* ptr;

  NCCL_DEVICE_INLINE explicit atomic_ref(T& ref) : ptr(&ref) {}

  NCCL_DEVICE_INLINE void store(T val, memory_order order = memory_order_seq_cst) const {
    if constexpr (sizeof(T) == 4) {
      __scoped_atomic_store_n(reinterpret_cast<unsigned int*>(ptr), *reinterpret_cast<unsigned int*>(&val), order,
                              toMemoryScope(Scope));
    } else if constexpr (sizeof(T) == 8) {
      __scoped_atomic_store_n(reinterpret_cast<unsigned long long*>(ptr), *reinterpret_cast<unsigned long long*>(&val),
                              order, toMemoryScope(Scope));
    } else {
      __atomic_store_n(ptr, val, order);
    }
  }

  NCCL_DEVICE_INLINE T load(memory_order order = memory_order_seq_cst) const {
    T result;
    if constexpr (sizeof(T) == 4) {
      unsigned int tmp = __scoped_atomic_load_n(reinterpret_cast<unsigned int*>(ptr), order, toMemoryScope(Scope));
      result = *reinterpret_cast<T*>(&tmp);
    } else if constexpr (sizeof(T) == 8) {
      unsigned long long tmp =
        __scoped_atomic_load_n(reinterpret_cast<unsigned long long*>(ptr), order, toMemoryScope(Scope));
      result = *reinterpret_cast<T*>(&tmp);
    } else {
      result = __atomic_load_n(ptr, order);
    }
    return result;
  }

  NCCL_DEVICE_INLINE T fetch_add(T val, memory_order order = memory_order_seq_cst) const {
    if constexpr (sizeof(T) == 4) {
      return __scoped_atomic_fetch_add(ptr, val, order, toMemoryScope(Scope));
    } else if constexpr (sizeof(T) == 8) {
      return __scoped_atomic_fetch_add(ptr, val, order, toMemoryScope(Scope));
    } else {
      return __atomic_fetch_add(ptr, val, order);
    }
  }

  NCCL_DEVICE_INLINE bool compare_exchange_weak(T& expected, T desired, memory_order success,
                                                memory_order failure) const {
    if constexpr (sizeof(T) == 4) {
      return __scoped_atomic_compare_exchange_n(reinterpret_cast<unsigned int*>(ptr),
                                                reinterpret_cast<unsigned int*>(&expected),
                                                *reinterpret_cast<unsigned int*>(&desired), /*weak=*/true, success,
                                                failure, toMemoryScope(Scope));
    } else if constexpr (sizeof(T) == 8) {
      return __scoped_atomic_compare_exchange_n(reinterpret_cast<unsigned long long*>(ptr),
                                                reinterpret_cast<unsigned long long*>(&expected),
                                                *reinterpret_cast<unsigned long long*>(&desired), /*weak=*/true,
                                                success, failure, toMemoryScope(Scope));
    } else {
      return __atomic_compare_exchange_n(ptr, &expected, desired, /*weak=*/true, success, failure);
    }
  }

  NCCL_DEVICE_INLINE bool compare_exchange_weak(T& expected, T desired,
                                                memory_order order = memory_order_seq_cst) const {
    return compare_exchange_weak(expected, desired, order, order);
  }

  NCCL_DEVICE_INLINE bool compare_exchange_strong(T& expected, T desired, memory_order success,
                                                  memory_order failure) const {
    if constexpr (sizeof(T) == 4) {
      return __scoped_atomic_compare_exchange_n(reinterpret_cast<unsigned int*>(ptr),
                                                reinterpret_cast<unsigned int*>(&expected),
                                                *reinterpret_cast<unsigned int*>(&desired), /*weak=*/false, success,
                                                failure, toMemoryScope(Scope));
    } else if constexpr (sizeof(T) == 8) {
      return __scoped_atomic_compare_exchange_n(reinterpret_cast<unsigned long long*>(ptr),
                                                reinterpret_cast<unsigned long long*>(&expected),
                                                *reinterpret_cast<unsigned long long*>(&desired), /*weak=*/false,
                                                success, failure, toMemoryScope(Scope));
    } else {
      return __atomic_compare_exchange_n(ptr, &expected, desired, /*weak=*/false, success, failure);
    }
  }

  NCCL_DEVICE_INLINE bool compare_exchange_strong(T& expected, T desired,
                                                  memory_order order = memory_order_seq_cst) const {
    return compare_exchange_strong(expected, desired, order, order);
  }
};

// __builtin_amdgcn_fence requires compile-time constant arguments, so we
// dispatch order x scope with a helper macro instead of a runtime switch.
#define NCCL_HIP_FENCE_SCOPE(ORD, scope) \
  do { \
    switch (scope) { \
    case thread_scope_thread: \
      __atomic_signal_fence(ORD); \
      break; \
    case thread_scope_block: \
      __builtin_amdgcn_fence(ORD, "workgroup"); \
      break; \
    case thread_scope_device: \
      __builtin_amdgcn_fence(ORD, "agent"); \
      break; \
    case thread_scope_system: \
    default: \
      __builtin_amdgcn_fence(ORD, ""); \
      break; \
    } \
  } while (0)

NCCL_DEVICE_INLINE void atomic_thread_fence(memory_order order, thread_scope scope = thread_scope_device) {
  switch (order) {
  case memory_order_relaxed:
    break;
  case memory_order_acquire:
    NCCL_HIP_FENCE_SCOPE(__ATOMIC_ACQUIRE, scope);
    break;
  case memory_order_release:
    NCCL_HIP_FENCE_SCOPE(__ATOMIC_RELEASE, scope);
    break;
  case memory_order_acq_rel:
    NCCL_HIP_FENCE_SCOPE(__ATOMIC_ACQ_REL, scope);
    break;
  case memory_order_seq_cst:
  default:
    NCCL_HIP_FENCE_SCOPE(__ATOMIC_SEQ_CST, scope);
    break;
  }
}

#undef NCCL_HIP_FENCE_SCOPE

} // namespace nccl_hip

// Bring into cuda namespace for source compatibility
namespace cuda {
using nccl_hip::memory_order;
using nccl_hip::memory_order_relaxed;
using nccl_hip::memory_order_acquire;
using nccl_hip::memory_order_release;
using nccl_hip::memory_order_acq_rel;
using nccl_hip::memory_order_seq_cst;
using nccl_hip::thread_scope;
using nccl_hip::thread_scope_thread;
using nccl_hip::thread_scope_block;
using nccl_hip::thread_scope_device;
using nccl_hip::thread_scope_system;
using nccl_hip::atomic_ref;
using nccl_hip::atomic_thread_fence;
} // namespace cuda

#else // CUDA platform

// Include CUDA's atomic header when available
// #include <cuda/atomic>  // Uncomment when CUDA 11+ is required

#endif // NCCL_HIP_PLATFORM

#endif // NCCL_DEVICE_COMPILE

////////////////////////////////////////////////////////////////////////////////
// Warp/Wave synchronization primitives
////////////////////////////////////////////////////////////////////////////////

#if NCCL_DEVICE_COMPILE

#if defined(NCCL_HIP_PLATFORM)

// Lane ID - get the lane index within the wave
NCCL_DEVICE_INLINE int nccl_lane_id() {
  return __lane_id();
}

// Lane mask less than - lower 32 bits of the mask of lanes below current.
// For wave64 lanes 32-63, all lower 32 lanes are below -> 0xFFFFFFFF.
// A 64-bit variant would be needed for full wave64 cooperative groups.
NCCL_DEVICE_INLINE unsigned int nccl_lanemask_lt() {
  int lane = __lane_id();
#if NCCL_WARP_SIZE == 64
  if (lane >= 32) return 0xFFFFFFFFu;
  return (1u << lane) - 1;
#else
  return (1u << lane) - 1;
#endif
}

////////////////////////////////////////////////////////////////////////////////
// Wave64-compatible warp intrinsic wrappers
//
// CUDA warp intrinsics take an explicit lane mask; AMD CDNA waves execute in
// lockstep so the mask is implicit.  These wrappers let NCCL source use the
// CUDA signatures unchanged.
////////////////////////////////////////////////////////////////////////////////

NCCL_DEVICE_INLINE int __shfl_sync(unsigned int mask, int val, int srcLane, int width = NCCL_WARP_SIZE) {
  (void)mask;
  return __shfl(val, srcLane, width);
}
NCCL_DEVICE_INLINE unsigned int __shfl_sync(unsigned int mask, unsigned int val, int srcLane,
                                            int width = NCCL_WARP_SIZE) {
  (void)mask;
  return __shfl(val, srcLane, width);
}
NCCL_DEVICE_INLINE float __shfl_sync(unsigned int mask, float val, int srcLane, int width = NCCL_WARP_SIZE) {
  (void)mask;
  return __shfl(val, srcLane, width);
}

NCCL_DEVICE_INLINE unsigned long long __ballot_sync(unsigned int mask, int pred) {
  (void)mask;
  return __ballot(pred);
}

// __syncwarp(mask) — CUDA warp sync with lane mask.
// AMD CDNA waves are lockstep; this is a no-op.  common.h defines
// __syncwarp() (zero-arg macro) but coop.h needs the 1-arg form.
NCCL_DEVICE_INLINE void __syncwarp(unsigned int mask) {
  (void)mask;
}

// __activemask — HIP provides this natively (amd_warp_functions.h)
// __fns — HIP provides this natively (amd_device_functions.h)

// __barrier_sync_count — CUDA named barrier; HIP only has s_barrier.
NCCL_DEVICE_INLINE void __barrier_sync_count(int id, int count) {
  (void)id;
  (void)count;
  __syncthreads();
}

#else // CUDA platform

NCCL_DEVICE_INLINE int nccl_lane_id() {
  int ret;
  asm("mov.u32 %0, %%laneid;" : "=r"(ret));
  return ret;
}

NCCL_DEVICE_INLINE unsigned int nccl_lanemask_lt() {
  unsigned int ret;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(ret));
  return ret;
}

#endif // NCCL_HIP_PLATFORM

#endif // NCCL_DEVICE_COMPILE

////////////////////////////////////////////////////////////////////////////////
// Math intrinsics
////////////////////////////////////////////////////////////////////////////////

#if NCCL_DEVICE_COMPILE

#if defined(NCCL_HIP_PLATFORM)

NCCL_DEVICE_INLINE uint32_t nccl_umulhi(uint32_t a, uint32_t b) {
  return __umulhi(a, b);
}

NCCL_DEVICE_INLINE uint64_t nccl_umul64hi(uint64_t a, uint64_t b) {
  return __umul64hi(a, b);
}

#else // CUDA

NCCL_DEVICE_INLINE uint32_t nccl_umulhi(uint32_t a, uint32_t b) {
  return __umulhi(a, b);
}

NCCL_DEVICE_INLINE uint64_t nccl_umul64hi(uint64_t a, uint64_t b) {
  return __umul64hi(a, b);
}

#endif // NCCL_HIP_PLATFORM

#else // Host fallbacks

inline uint32_t nccl_umulhi(uint32_t a, uint32_t b) {
  return (uint64_t)a * b >> 32;
}

inline uint64_t nccl_umul64hi(uint64_t a, uint64_t b) {
  return (uint64_t)(((unsigned __int128)a) * b >> 64);
}

#endif // NCCL_DEVICE_COMPILE

////////////////////////////////////////////////////////////////////////////////
// Memory operations
////////////////////////////////////////////////////////////////////////////////

#if NCCL_DEVICE_COMPILE

#if defined(NCCL_HIP_PLATFORM)

// Load through constant cache (ldg) - HIP doesn't have direct equivalent
// Just use regular load
template <typename T>
NCCL_DEVICE_INLINE T nccl_ldg(const T* ptr) {
  return *ptr;
}

// Multimem reduction - NVLINK multicast, NO HIP EQUIVALENT.
// No-op stubs under the guard of their only caller (impl/lsa_barrier__funcs.h);
// NCCL_ARCH_HAS_MULTIMEM is 0 on every AMD target.
#if NCCL_ARCH_HAS_MULTIMEM
NCCL_DEVICE_INLINE void nccl_multimem_red_release_add_u32(void* ptr) {
  // NO HIP EQUIVALENT: Requires NVLINK multicast hardware
  (void)ptr;
}

NCCL_DEVICE_INLINE void nccl_multimem_red_relaxed_add_u32(void* ptr) {
  // NO HIP EQUIVALENT: Requires NVLINK multicast hardware
  (void)ptr;
}
#endif // NCCL_ARCH_HAS_MULTIMEM

#else // CUDA platform

template <typename T>
NCCL_DEVICE_INLINE T nccl_ldg(const T* ptr) {
  return __ldg(ptr);
}

NCCL_DEVICE_INLINE void nccl_multimem_red_release_add_u32(void* ptr) {
#if __CUDA_ARCH__ >= 900
  asm volatile("multimem.red.release.sys.add.u32 [%0],1;" ::"l"(ptr));
#else
  (void)ptr;
#endif
}

NCCL_DEVICE_INLINE void nccl_multimem_red_relaxed_add_u32(void* ptr) {
#if __CUDA_ARCH__ >= 900
  asm volatile("multimem.red.relaxed.sys.add.u32 [%0],1;" ::"l"(ptr));
#else
  (void)ptr;
#endif
}

#endif // NCCL_HIP_PLATFORM

#endif // NCCL_DEVICE_COMPILE

////////////////////////////////////////////////////////////////////////////////
// Diagnostic macros for NYI features
////////////////////////////////////////////////////////////////////////////////

#if defined(NCCL_HIP_PLATFORM) && NCCL_DEVICE_COMPILE
  // Mark features that are not yet implemented for HIP
#define NCCL_HIP_NYI(feature) \
  do { /* NYI: feature */ \
  } while (0)

  // Warning for features that have no HIP equivalent
#define NCCL_HIP_NO_EQUIVALENT(feature) \
  do { /* NO HIP EQUIVALENT: feature */ \
  } while (0)
#else
#define NCCL_HIP_NYI(feature) \
  do { \
  } while (0)
#define NCCL_HIP_NO_EQUIVALENT(feature) \
  do { \
  } while (0)
#endif

#endif // _NCCL_DEVICE_HIP_COMPAT_H_
