/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

#ifndef ROCSHMEM_KERNEL_LAUNCHERS_HPP
#define ROCSHMEM_KERNEL_LAUNCHERS_HPP

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstddef>

#include "rocshmem/rocshmem.hpp"

namespace rocshmem {

// Function pointer table for non-template on-stream kernels defined in the
// device lib (rocshmem_gpu.cpp).  The host lib stores this table and calls
// through it, avoiding direct references to __global__ kernel stubs that
// would otherwise appear as undefined symbols in librocshmem_host.so.
//
// All pointers default to nullptr.  rocshmem_kernel_ptrs_init() (device lib)
// fills the table at backend init time via rocshmem_register_kernel_ptrs().
struct KernelLaunchers {
  // Simple 1-thread launches (no occupancy query)
  void (*barrier_all)(hipStream_t)                                 = nullptr;
  void (*barrier)(rocshmem_team_t, hipStream_t)                    = nullptr;
  void (*quiet)(hipStream_t)                                       = nullptr;
  void (*sync_all)(hipStream_t)                                    = nullptr;
  void (*team_sync)(rocshmem_team_t, hipStream_t)                  = nullptr;
  void (*signal_add)(uint64_t*, uint64_t, int, hipStream_t)        = nullptr;
  void (*signal_set)(uint64_t*, uint64_t, int, hipStream_t)        = nullptr;
  void (*signal_wait_until)(uint64_t*, int, uint64_t, hipStream_t) = nullptr;

  // Variable-thread launches: device lib handles occupancy query + launch.
  // Caller (host lib) computes lds_bytes via rocshmem_query_lds_stage_bytes()
  // and passes it in; device lib uses it both for hipOccupancyMaxPotentialBlockSize
  // and as the dynamic LDS argument.
  void (*alltoallmem)(rocshmem_team_t, void*, const void*, size_t nelems, size_t lds_bytes,
                      hipStream_t)                                         = nullptr;
  void (*broadcastmem)(rocshmem_team_t, void*, const void*, size_t nelems, int pe_root,
                       size_t lds_bytes, hipStream_t)                      = nullptr;
  void (*getmem)(void*, const void*, size_t nelems, int pe, size_t lds_bytes,
                 hipStream_t)                                              = nullptr;
  void (*putmem)(void*, const void*, size_t nelems, int pe, size_t lds_bytes,
                 hipStream_t)                                              = nullptr;
  void (*putmem_signal)(void*, const void*, size_t nelems, uint64_t* sig_addr, uint64_t signal,
                        int sig_op, int pe, size_t lds_bytes, hipStream_t) = nullptr;

  // Type-erased reduce dispatcher: device lib switches on type_id/op and
  // launches the appropriate rocshmem_reduce_on_stream_kernel<T,Op>.
  // type_id values: 0=int, 1=long, 2=long long, 3=short, 4=float, 5=double
  hipError_t (*reduce_on_stream)(rocshmem_team_t, void* dest, const void* src, int nreduce,
                                 int type_id, ROCSHMEM_OP op, hipStream_t) = nullptr;
};

// Compile-time mapping from C++ type to reduce dispatcher type_id.
template <typename T>
inline int rocshmem_reduce_type_id();
template <>
inline int rocshmem_reduce_type_id<int>() {
  return 0;
}
template <>
inline int rocshmem_reduce_type_id<long>() {
  return 1;
}
template <>
inline int rocshmem_reduce_type_id<long long>() {
  return 2;
}
template <>
inline int rocshmem_reduce_type_id<short>() {
  return 3;
}
template <>
inline int rocshmem_reduce_type_id<float>() {
  return 4;
}
template <>
inline int rocshmem_reduce_type_id<double>() {
  return 5;
}

// Implemented in hipmodule_init.cpp (host lib)
void rocshmem_register_kernel_ptrs(const KernelLaunchers& launchers);
const KernelLaunchers& rocshmem_get_kernel_ptrs();

// rocshmem_register_device_init_fns() is called by an __attribute__((constructor))
// in rocshmem_gpu.cpp (device lib) to store pointers to its own init routines.
// rocshmem_call_device_init_fns() then invokes those stored pointers during
// backend init (after HIP is ready).  Both are no-ops when the device lib is
// absent (bitcode-only builds).
using DeviceInitFn = void (*)();
void rocshmem_register_device_init_fns(DeviceInitFn sym_ptrs_fn, DeviceInitFn kernel_ptrs_fn);
void rocshmem_call_device_init_fns();

}  // namespace rocshmem

#endif  // ROCSHMEM_KERNEL_LAUNCHERS_HPP
