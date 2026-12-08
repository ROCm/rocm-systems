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

#ifndef LIBRARY_SRC_REVERSE_OFFLOAD_OFI_RO_OFI_GPU_TEMPLATES_HPP_
#define LIBRARY_SRC_REVERSE_OFFLOAD_OFI_RO_OFI_GPU_TEMPLATES_HPP_

#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "constmem.hpp"
#include "reverse_offload/commands_types.hpp"
#include "context_ro_ofi_device.hpp"
#include "reverse_offload/queue_proxy.hpp"
#include "ro_ofi_team.hpp"
#include "log.hpp"
// build_queue_element declaration comes from context_ro_device.hpp
// GetROType<T> specializations come from context_ro_tmpl_device.hpp
#include "reverse_offload/context_ro_device.hpp"
#include "reverse_offload/context_ro_tmpl_device.hpp"

namespace rocshmem {

template <typename T, ROCSHMEM_OP Op>
__device__ int ROOFIContext::reduce_wg(rocshmem_team_t team, T *dest,
                                       const T *source, int nreduce) {
  if (!is_thread_zero_in_block()) {
    __syncthreads();
    return ROCSHMEM_SUCCESS;
  }

  ROOFITeam *team_obj{reinterpret_cast<ROOFITeam *>(team)};

  build_queue_element(RO_NET_TEAM_REDUCE, dest, const_cast<T *>(source),
                      nreduce, 0, 0, 0, 0, nullptr, nullptr,
                      reinterpret_cast<intptr_t>(team_obj), ro_net_win_id,
                      block_handle, true, get_status_flag(), is_default_ctx,
                      Op, GetROType<T>::Type);

  __syncthreads();
  return ROCSHMEM_SUCCESS;
}

template <typename T, ROCSHMEM_OP Op>
__device__ int ROOFIContext::reduce_wave([[maybe_unused]] rocshmem_team_t team,
                                         [[maybe_unused]] T *dest,
                                         [[maybe_unused]] const T *source,
                                         [[maybe_unused]] int nreduce) {
  LOGD_WARN("reduce_wave is not available on reverse offload backend");
  return ROCSHMEM_ERROR;
}

template <typename T>
__device__ void ROOFIContext::put(T *dest, const T *source, size_t nelems,
                                  int pe) {
  size_t size{sizeof(T) * nelems};
  putmem(dest, source, size, pe);
}

template <typename T>
__device__ void ROOFIContext::put_nbi(T *dest, const T *source, size_t nelems,
                                      int pe) {
  size_t size{sizeof(T) * nelems};
  putmem_nbi(const_cast<T *>(dest), const_cast<T *>(source), size, pe);
}

template <typename T>
__device__ void ROOFIContext::p(T *dest, T value, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    long L_offset{reinterpret_cast<char *>(dest) -
                  ipcImpl_.ipc_bases[ipcImpl_.shm_rank]};
    ipcImpl_.ipcCopy<MemcpyKind::Put>(
        ipcImpl_.ipc_bases[local_pe] + L_offset,
        reinterpret_cast<void *>(&value), sizeof(T), local_pe);
  } else {
    build_queue_element(RO_NET_P, dest, &value, sizeof(T), pe, 0, 0, 0,
                        nullptr, nullptr, NULL, ro_net_win_id, block_handle,
                        true, get_status_flag(), is_default_ctx);
  }
}

template <typename T>
__device__ T ROOFIContext::g(const T *source, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    const char *src_typed{reinterpret_cast<const char *>(source)};
    long L_offset{const_cast<char *>(src_typed) -
                  ipcImpl_.ipc_bases[ipcImpl_.shm_rank]};
    T dest;
    ipcImpl_.ipcCopy<MemcpyKind::Get>(&dest,
                                      ipcImpl_.ipc_bases[local_pe] + L_offset,
                                      sizeof(T), local_pe);
    return dest;
  } else {
    auto dest{get_g_ret_buf()};
    get<T>(reinterpret_cast<T *>(dest), source, 1, pe);
    if (is_default_ctx) {
      block_handle->default_ctx_g_ret->enqueue(dest);
    }
    return *(reinterpret_cast<T *>(dest));
  }
}

template <typename T>
__device__ void ROOFIContext::get(T *dest, const T *source, size_t nelems,
                                  int pe) {
  size_t size{sizeof(T) * nelems};
  getmem(dest, source, size, pe);
}

template <typename T>
__device__ void ROOFIContext::get_nbi(T *dest, const T *source, size_t nelems,
                                      int pe) {
  size_t size{sizeof(T) * nelems};
  getmem_nbi(dest, source, size, pe);
}

template <typename T>
__device__ T ROOFIContext::amo_fetch_cas(void *dst, T value, T cond, int pe) {
  auto source{get_atomic_ret_buf()};
  build_queue_element(
      RO_NET_AMO_FCAS, dst, reinterpret_cast<T *>(source), value, pe, 0, 0, 0,
      reinterpret_cast<void *>(static_cast<long long>(cond)), nullptr, NULL,
      ro_net_win_id, block_handle, true, get_status_flag(), is_default_ctx,
      ROCSHMEM_SUM, GetROType<T>::Type);
  __threadfence();
  if (is_default_ctx) {
    block_handle->default_ctx_atomic_ret->enqueue(source);
  }
  return *source;
}

template <typename T>
__device__ void ROOFIContext::amo_cas(void *dst, T value, T cond, int pe) {
  [[maybe_unused]] T ret{amo_fetch_cas(dst, value, cond, pe)};
}

template <typename T>
__device__ T ROOFIContext::amo_fetch_add(void *dst, T value, int pe) {
  auto source{get_atomic_ret_buf()};
  build_queue_element(RO_NET_AMO_FOP, dst, reinterpret_cast<T *>(source),
                      value, pe, 0, 0, 0, nullptr, nullptr, NULL,
                      ro_net_win_id, block_handle, true, get_status_flag(),
                      is_default_ctx, ROCSHMEM_SUM, GetROType<T>::Type);
  __threadfence();
  if (is_default_ctx) {
    block_handle->default_ctx_atomic_ret->enqueue(source);
  }
  return *source;
}

template <typename T>
__device__ void ROOFIContext::amo_add(void *dst, T value, int pe) {
  [[maybe_unused]] T ret{amo_fetch_add(dst, value, pe)};
}

template <typename T>
__device__ T ROOFIContext::amo_swap(void *dst, T value, int pe) {
  auto source{get_atomic_ret_buf()};
  build_queue_element(RO_NET_AMO_FOP, dst, reinterpret_cast<void *>(source),
                      value, pe, 0, 0, 0, nullptr, nullptr, NULL,
                      ro_net_win_id, block_handle, true, get_status_flag(),
                      is_default_ctx, ROCSHMEM_REPLACE, GetROType<T>::Type);
  __threadfence();
  if (is_default_ctx) {
    block_handle->default_ctx_atomic_ret->enqueue(source);
  }
  return *source;
}

template <typename T>
__device__ void ROOFIContext::amo_set(void *dst, T value, int pe) {
  [[maybe_unused]] T ret{amo_swap(dst, value, pe)};
}

template <typename T>
__device__ T ROOFIContext::amo_fetch_and(void *dst, T value, int pe) {
  auto source{get_atomic_ret_buf()};
  build_queue_element(RO_NET_AMO_FOP, dst, reinterpret_cast<void *>(source),
                      value, pe, 0, 0, 0, nullptr, nullptr, NULL,
                      ro_net_win_id, block_handle, true, get_status_flag(),
                      is_default_ctx, ROCSHMEM_AND, GetROType<T>::Type);
  __threadfence();
  if (is_default_ctx) {
    block_handle->default_ctx_atomic_ret->enqueue(source);
  }
  return *source;
}

template <typename T>
__device__ void ROOFIContext::amo_and(void *dst, T value, int pe) {
  [[maybe_unused]] T ret{amo_fetch_and(dst, value, pe)};
}

template <typename T>
__device__ T ROOFIContext::amo_fetch_or(void *dst, T value, int pe) {
  auto source{get_atomic_ret_buf()};
  build_queue_element(RO_NET_AMO_FOP, dst, reinterpret_cast<void *>(source),
                      value, pe, 0, 0, 0, nullptr, nullptr, NULL,
                      ro_net_win_id, block_handle, true, get_status_flag(),
                      is_default_ctx, ROCSHMEM_OR, GetROType<T>::Type);
  __threadfence();
  if (is_default_ctx) {
    block_handle->default_ctx_atomic_ret->enqueue(source);
  }
  return *source;
}

template <typename T>
__device__ void ROOFIContext::amo_or(void *dst, T value, int pe) {
  [[maybe_unused]] T ret{amo_fetch_or(dst, value, pe)};
}

template <typename T>
__device__ T ROOFIContext::amo_fetch_xor(void *dst, T value, int pe) {
  auto source{get_atomic_ret_buf()};
  build_queue_element(RO_NET_AMO_FOP, dst, reinterpret_cast<void *>(source),
                      value, pe, 0, 0, 0, nullptr, nullptr, NULL,
                      ro_net_win_id, block_handle, true, get_status_flag(),
                      is_default_ctx, ROCSHMEM_XOR, GetROType<T>::Type);
  __threadfence();
  if (is_default_ctx) {
    block_handle->default_ctx_atomic_ret->enqueue(source);
  }
  return *source;
}

template <typename T>
__device__ void ROOFIContext::amo_xor(void *dst, T value, int pe) {
  [[maybe_unused]] T ret{amo_fetch_xor(dst, value, pe)};
}

template <typename T, ROCSHMEM_OP Op>
__device__ int ROOFIContext::reduce_scatter_wg(rocshmem_team_t team, T *dest,
                                               const T *source, int nreduce) {
  if (!is_thread_zero_in_block()) {
    __syncthreads();
    return ROCSHMEM_SUCCESS;
  }

  ROOFITeam *team_obj{reinterpret_cast<ROOFITeam *>(team)};

  build_queue_element(RO_NET_TEAM_REDUCE_SCATTER, dest, const_cast<T *>(source),
                      nreduce, 0, 0, 0, 0, nullptr, nullptr,
                      reinterpret_cast<intptr_t>(team_obj), ro_net_win_id,
                      block_handle, true, get_status_flag(), is_default_ctx,
                      Op, GetROType<T>::Type);

  __syncthreads();
  return ROCSHMEM_SUCCESS;
}

template <typename T, ROCSHMEM_OP Op>
__device__ int ROOFIContext::reduce_scatter_wave(
    [[maybe_unused]] rocshmem_team_t team, [[maybe_unused]] T *dest,
    [[maybe_unused]] const T *source, [[maybe_unused]] int nreduce) {
  LOGD_WARN("reduce_scatter_wave is not available on reverse offload backend");
  return ROCSHMEM_ERROR;
}

template <typename T>
__device__ void ROOFIContext::broadcast_wg(rocshmem_team_t team, T *dest,
                                           const T *source, int nelems,
                                           int pe_root) {
  if (!is_thread_zero_in_block()) {
    __syncthreads();
    return;
  }

  ROOFITeam *team_obj{reinterpret_cast<ROOFITeam *>(team)};

  build_queue_element(RO_NET_TEAM_BROADCAST, dest, const_cast<T *>(source),
                      nelems, 0, 0, 0, pe_root, nullptr, nullptr,
                      reinterpret_cast<intptr_t>(team_obj), ro_net_win_id,
                      block_handle, true, get_status_flag(), is_default_ctx,
                      ROCSHMEM_SUM, GetROType<T>::Type);

  __syncthreads();
}

template <typename T>
__device__ void ROOFIContext::broadcast_wg(T *dest, const T *source,
                                           int nelems, int pe_root,
                                           int pe_start, int log_pe_stride,
                                           int pe_size,
                                           long *p_sync) {  // NOLINT
  LOGD_WARN("Legacy broadcast_wg not implemented for OFI backend");
}

template <typename T>
__device__ int ROOFIContext::broadcast_wave(
    [[maybe_unused]] rocshmem_team_t team, [[maybe_unused]] T *dest,
    [[maybe_unused]] const T *source, [[maybe_unused]] int nelems,
    [[maybe_unused]] int PE_root) {
  LOGD_WARN("Broadcast Wave API not implemented for reverse offload backend");
  return ROCSHMEM_ERROR;
}

template <typename T>
__device__ void ROOFIContext::alltoall_wg(rocshmem_team_t team, T *dest,
                                          const T *source, int nelems) {
  if (!is_thread_zero_in_block()) {
    __syncthreads();
    return;
  }

  ROOFITeam *team_obj{reinterpret_cast<ROOFITeam *>(team)};

  build_queue_element(RO_NET_ALLTOALL, dest, const_cast<T *>(source), nelems,
                      0, 0, 0, 0, team_obj->ata_buffer, nullptr,
                      reinterpret_cast<intptr_t>(team_obj), ro_net_win_id,
                      block_handle, true, get_status_flag(), is_default_ctx,
                      ROCSHMEM_SUM, GetROType<T>::Type);

  __syncthreads();
}

template <typename T>
__device__ int ROOFIContext::alltoall_wave(
    [[maybe_unused]] rocshmem_team_t team, [[maybe_unused]] T *dest,
    [[maybe_unused]] const T *source, [[maybe_unused]] int nelems) {
  LOGD_WARN("Alltoall_wave not implemented for reverse offload backend");
  return ROCSHMEM_ERROR;
}

template <typename T>
__device__ void ROOFIContext::alltoallv(
    [[maybe_unused]] rocshmem_team_t team, [[maybe_unused]] T *dest,
    [[maybe_unused]] const size_t dest_nelems[],
    [[maybe_unused]] const size_t dest_displs[],
    [[maybe_unused]] T *source,
    [[maybe_unused]] const size_t source_nelems[],
    [[maybe_unused]] const size_t source_displs[]) {
  LOGD_ERROR_ABORT("rocshmem::ofi:alltoallv not implemented");
}

template <typename T>
__device__ void ROOFIContext::fcollect_wg(rocshmem_team_t team, T *dest,
                                          const T *source, int nelems) {
  if (!is_thread_zero_in_block()) {
    __syncthreads();
    return;
  }

  ROOFITeam *team_obj{reinterpret_cast<ROOFITeam *>(team)};

  build_queue_element(RO_NET_FCOLLECT, dest, const_cast<T *>(source), nelems,
                      0, 0, 0, 0, team_obj->ata_buffer, nullptr,
                      reinterpret_cast<intptr_t>(team_obj), ro_net_win_id,
                      block_handle, true, get_status_flag(), is_default_ctx,
                      ROCSHMEM_SUM, GetROType<T>::Type);

  __syncthreads();
}

template <typename T>
__device__ int ROOFIContext::fcollect_wave(
    [[maybe_unused]] rocshmem_team_t team, [[maybe_unused]] T *dest,
    [[maybe_unused]] const T *source, [[maybe_unused]] int nelems) {
  LOGD_WARN("fcollect_wave is not available on reverse offload backend");
  return ROCSHMEM_ERROR;
}

// WG/wave put/get templates delegate to scalar put/get
template <typename T>
__device__ void ROOFIContext::put_wg(T *dest, const T *source, size_t nelems,
                                     int pe) {
  size_t size{sizeof(T) * nelems};
  putmem_wg(dest, source, size, pe);
}

template <typename T>
__device__ void ROOFIContext::put_nbi_wg(T *dest, const T *source, size_t nelems,
                                          int pe) {
  size_t size{sizeof(T) * nelems};
  putmem_nbi_wg(const_cast<T *>(dest), const_cast<T *>(source), size, pe);
}

template <typename T>
__device__ void ROOFIContext::put_wave(T *dest, const T *source, size_t nelems,
                                       int pe) {
  size_t size{sizeof(T) * nelems};
  putmem_wave(dest, source, size, pe);
}

template <typename T>
__device__ void ROOFIContext::put_nbi_wave(T *dest, const T *source,
                                            size_t nelems, int pe) {
  size_t size{sizeof(T) * nelems};
  putmem_nbi_wave(const_cast<T *>(dest), const_cast<T *>(source), size, pe);
}

template <typename T>
__device__ void ROOFIContext::get_wg(T *dest, const T *source, size_t nelems,
                                     int pe) {
  size_t size{sizeof(T) * nelems};
  getmem_wg(dest, source, size, pe);
}

template <typename T>
__device__ void ROOFIContext::get_nbi_wg(T *dest, const T *source, size_t nelems,
                                          int pe) {
  size_t size{sizeof(T) * nelems};
  getmem_nbi_wg(dest, source, size, pe);
}

template <typename T>
__device__ void ROOFIContext::get_wave(T *dest, const T *source, size_t nelems,
                                       int pe) {
  size_t size{sizeof(T) * nelems};
  getmem_wave(dest, source, size, pe);
}

template <typename T>
__device__ void ROOFIContext::get_nbi_wave(T *dest, const T *source,
                                            size_t nelems, int pe) {
  size_t size{sizeof(T) * nelems};
  getmem_nbi_wave(dest, source, size, pe);
}

// put_signal templates delegate to putmem_signal variants
template <typename T>
__device__ void ROOFIContext::put_signal(T *dest, const T *source, size_t nelems,
                                         uint64_t *sig_addr, uint64_t signal,
                                         int sig_op, int pe) {
  size_t size{sizeof(T) * nelems};
  putmem_signal(dest, source, size, sig_addr, signal, sig_op, pe);
}

template <typename T>
__device__ void ROOFIContext::put_signal_wg(T *dest, const T *source,
                                             size_t nelems, uint64_t *sig_addr,
                                             uint64_t signal, int sig_op,
                                             int pe) {
  size_t size{sizeof(T) * nelems};
  putmem_signal_wg(dest, source, size, sig_addr, signal, sig_op, pe);
}

template <typename T>
__device__ void ROOFIContext::put_signal_wave(T *dest, const T *source,
                                               size_t nelems, uint64_t *sig_addr,
                                               uint64_t signal, int sig_op,
                                               int pe) {
  size_t size{sizeof(T) * nelems};
  putmem_signal_wave(dest, source, size, sig_addr, signal, sig_op, pe);
}

template <typename T>
__device__ void ROOFIContext::put_signal_nbi(T *dest, const T *source,
                                              size_t nelems, uint64_t *sig_addr,
                                              uint64_t signal, int sig_op,
                                              int pe) {
  size_t size{sizeof(T) * nelems};
  putmem_signal_nbi(dest, source, size, sig_addr, signal, sig_op, pe);
}

template <typename T>
__device__ void ROOFIContext::put_signal_nbi_wg(T *dest, const T *source,
                                                 size_t nelems,
                                                 uint64_t *sig_addr,
                                                 uint64_t signal, int sig_op,
                                                 int pe) {
  size_t size{sizeof(T) * nelems};
  putmem_signal_nbi_wg(dest, source, size, sig_addr, signal, sig_op, pe);
}

template <typename T>
__device__ void ROOFIContext::put_signal_nbi_wave(T *dest, const T *source,
                                                   size_t nelems,
                                                   uint64_t *sig_addr,
                                                   uint64_t signal, int sig_op,
                                                   int pe) {
  size_t size{sizeof(T) * nelems};
  putmem_signal_nbi_wave(dest, source, size, sig_addr, signal, sig_op, pe);
}

}  // namespace rocshmem

#endif  // LIBRARY_SRC_REVERSE_OFFLOAD_OFI_RO_OFI_GPU_TEMPLATES_HPP_
