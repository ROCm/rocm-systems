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

#include "context_ro_ofi_device.hpp"
#include "context_ro_ofi_tmpl_device.hpp"

#include <hip/hip_runtime.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>

#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "rocshmem/rocshmem.hpp"
#include "backend_type.hpp"
#include "log.hpp"
#include "hdp_policy.hpp"
#include "reverse_offload/backend_proxy.hpp"
#include "reverse_offload/context_ro_device.hpp"
#include "backend_ro_ofi.hpp"
#include "ro_ofi_team.hpp"
#include "sync/abql_block_mutex.hpp"
#include "envvar.hpp"

namespace rocshmem {

__host__ ROOFIContext::ROOFIContext(Backend *b, size_t block_id,
                                    bool default_ctx)
    : Context(b),
      is_default_ctx{default_ctx} {

  ROOFIBackend *backend{static_cast<ROOFIBackend *>(b)};
  if (is_default_ctx) {
    block_handle = backend->default_block_handle_proxy_.get();
  } else {
    auto block_base{backend->block_handle_proxy_.get()};
    block_handle = &block_base[block_id];
  }
  ro_net_win_id = static_cast<int>(block_id % envvar::max_num_contexts);

  ipcImpl_.initFrom(b->ipcImpl);
  ipcImpl_.assignSdmaChannel(block_id);
}

__device__ void ROOFIContext::putmem(void *dest, const void *source,
                                     size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    uint64_t L_offset =
        reinterpret_cast<char *>(dest) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy<MemcpyKind::PutBlocking>(
        ipcImpl_.ipc_bases[local_pe] + L_offset, const_cast<void *>(source),
        nelems, local_pe);
  } else {
    bool must_send_message = wf_coal_.coalesce(pe, source, dest, &nelems);
    if (!must_send_message) {
      return;
    }
    build_queue_element(RO_NET_PUT, dest, const_cast<void *>(source), nelems,
                        pe, 0, 0, 0, nullptr, nullptr, NULL, ro_net_win_id,
                        block_handle, true, get_status_flag(), is_default_ctx);
  }
}

__device__ void ROOFIContext::getmem(void *dest, const void *source,
                                     size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    const char *src_typed = reinterpret_cast<const char *>(source);
    uint64_t L_offset =
        const_cast<char *>(src_typed) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy<MemcpyKind::GetBlocking>(
        dest, ipcImpl_.ipc_bases[local_pe] + L_offset, nelems, local_pe);
  } else {
    bool must_send_message = wf_coal_.coalesce(pe, source, dest, &nelems);
    if (!must_send_message) {
      return;
    }
    build_queue_element(RO_NET_GET, dest, const_cast<void *>(source), nelems,
                        pe, 0, 0, 0, nullptr, nullptr, NULL, ro_net_win_id,
                        block_handle, true, get_status_flag(), is_default_ctx);
  }
}

__device__ void ROOFIContext::putmem_nbi(void *dest, const void *source,
                                         size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    uint64_t L_offset =
        reinterpret_cast<char *>(dest) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy<MemcpyKind::Put>(
        ipcImpl_.ipc_bases[local_pe] + L_offset, const_cast<void *>(source),
        nelems, local_pe);
  } else {
    bool must_send_message = wf_coal_.coalesce(pe, source, dest, &nelems);
    if (!must_send_message) {
      return;
    }
    build_queue_element(RO_NET_PUT_NBI, dest, const_cast<void *>(source),
                        nelems, pe, 0, 0, 0, nullptr, nullptr, NULL,
                        ro_net_win_id, block_handle, false);
  }
}

__device__ void ROOFIContext::getmem_nbi(void *dest, const void *source,
                                         size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    const char *src_typed = reinterpret_cast<const char *>(source);
    uint64_t L_offset =
        const_cast<char *>(src_typed) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy<MemcpyKind::Get>(
        dest, ipcImpl_.ipc_bases[local_pe] + L_offset, nelems, local_pe);
  } else {
    bool must_send_message = wf_coal_.coalesce(pe, source, dest, &nelems);
    if (!must_send_message) {
      return;
    }
    build_queue_element(RO_NET_GET_NBI, dest, const_cast<void *>(source),
                        nelems, pe, 0, 0, 0, nullptr, nullptr, NULL,
                        ro_net_win_id, block_handle, false);
  }
}

__device__ void ROOFIContext::fence() {
  build_queue_element(RO_NET_FENCE, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr,
                      nullptr, NULL, ro_net_win_id, block_handle, true,
                      get_status_flag(), is_default_ctx);
  ipcImpl_.ipcFence();
}

__device__ void ROOFIContext::fence([[maybe_unused]] int pe) {
  build_queue_element(RO_NET_FENCE, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr,
                      nullptr, NULL, ro_net_win_id, block_handle, true,
                      get_status_flag(), is_default_ctx);
  ipcImpl_.ipcFence();
}

__device__ void ROOFIContext::quiet() {
  build_queue_element(RO_NET_QUIET, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr,
                      nullptr, NULL, ro_net_win_id, block_handle, true,
                      get_status_flag(), is_default_ctx);
  ipcImpl_.ipcQuiet();
}

__device__ void ROOFIContext::pe_quiet([[maybe_unused]] size_t pe) {
  quiet();
}

__device__ void *ROOFIContext::shmem_ptr(const void *dest, int pe) {
  void *ret = nullptr;
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    void *dst = const_cast<void *>(dest);
    uint64_t L_offset =
        reinterpret_cast<char *>(dst) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ret = ipcImpl_.ipc_bases[local_pe] + L_offset;
  }
  return ret;
}

__device__ void ROOFIContext::barrier_all() {
  build_queue_element(RO_NET_BARRIER, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr,
                      nullptr, NULL, ro_net_win_id, block_handle, true,
                      get_status_flag(), is_default_ctx);
}

__device__ void ROOFIContext::barrier_all_wave() {
  if (is_thread_zero_in_wave()) {
    build_queue_element(RO_NET_BARRIER, nullptr, nullptr, 0, 0, 0, 0, 0,
                        nullptr, nullptr, NULL, ro_net_win_id, block_handle,
                        true, get_status_flag(), is_default_ctx);
  }
}

__device__ void ROOFIContext::barrier_all_wg() {
  if (is_thread_zero_in_block()) {
    build_queue_element(RO_NET_BARRIER, nullptr, nullptr, 0, 0, 0, 0, 0,
                        nullptr, nullptr, NULL, ro_net_win_id, block_handle,
                        true, get_status_flag(), is_default_ctx);
  }
  __syncthreads();
}

__device__ void ROOFIContext::barrier(rocshmem_team_t team) {
  ROOFITeam *team_obj = reinterpret_cast<ROOFITeam *>(team);
  build_queue_element(RO_NET_BARRIER, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr,
                      nullptr, reinterpret_cast<intptr_t>(team_obj),
                      ro_net_win_id, block_handle, true, get_status_flag(),
                      is_default_ctx);
}

__device__ void ROOFIContext::barrier_wave(rocshmem_team_t team) {
  ROOFITeam *team_obj = reinterpret_cast<ROOFITeam *>(team);
  if (is_thread_zero_in_wave()) {
    build_queue_element(RO_NET_BARRIER, nullptr, nullptr, 0, 0, 0, 0, 0,
                        nullptr, nullptr, reinterpret_cast<intptr_t>(team_obj),
                        ro_net_win_id, block_handle, true, get_status_flag(),
                        is_default_ctx);
  }
}

__device__ void ROOFIContext::barrier_wg(rocshmem_team_t team) {
  ROOFITeam *team_obj = reinterpret_cast<ROOFITeam *>(team);
  if (is_thread_zero_in_block()) {
    build_queue_element(RO_NET_BARRIER, nullptr, nullptr, 0, 0, 0, 0, 0,
                        nullptr, nullptr, reinterpret_cast<intptr_t>(team_obj),
                        ro_net_win_id, block_handle, true, get_status_flag(),
                        is_default_ctx);
  }
  __syncthreads();
}

__device__ void ROOFIContext::sync_all() {
  build_queue_element(RO_NET_SYNC, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr,
                      nullptr, NULL, ro_net_win_id, block_handle, true,
                      get_status_flag(), is_default_ctx);
}

__device__ void ROOFIContext::sync_all_wave() {
  if (is_thread_zero_in_wave()) {
    build_queue_element(RO_NET_SYNC, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr,
                        nullptr, NULL, ro_net_win_id, block_handle, true,
                        get_status_flag(), is_default_ctx);
  }
}

__device__ void ROOFIContext::sync_all_wg() {
  if (is_thread_zero_in_block()) {
    build_queue_element(RO_NET_SYNC, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr,
                        nullptr, NULL, ro_net_win_id, block_handle, true,
                        get_status_flag(), is_default_ctx);
  }
  __syncthreads();
}

__device__ void ROOFIContext::sync(rocshmem_team_t team) {
  ROOFITeam *team_obj = reinterpret_cast<ROOFITeam *>(team);
  build_queue_element(RO_NET_SYNC, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr,
                      nullptr, reinterpret_cast<intptr_t>(team_obj),
                      ro_net_win_id, block_handle, true, get_status_flag(),
                      is_default_ctx);
}

__device__ void ROOFIContext::sync_wave(rocshmem_team_t team) {
  ROOFITeam *team_obj = reinterpret_cast<ROOFITeam *>(team);
  if (is_thread_zero_in_wave()) {
    build_queue_element(RO_NET_SYNC, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr,
                        nullptr, reinterpret_cast<intptr_t>(team_obj),
                        ro_net_win_id, block_handle, true, get_status_flag(),
                        is_default_ctx);
  }
}

__device__ void ROOFIContext::sync_wg(rocshmem_team_t team) {
  ROOFITeam *team_obj = reinterpret_cast<ROOFITeam *>(team);
  if (is_thread_zero_in_block()) {
    build_queue_element(RO_NET_SYNC, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr,
                        nullptr, reinterpret_cast<intptr_t>(team_obj),
                        ro_net_win_id, block_handle, true, get_status_flag(),
                        is_default_ctx);
  }
  __syncthreads();
}

__device__ void ROOFIContext::putmem_wg(void *dest, const void *source,
                                        size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    uint64_t L_offset =
        reinterpret_cast<char *>(dest) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy_wg<MemcpyKind::PutBlocking>(
        ipcImpl_.ipc_bases[local_pe] + L_offset, const_cast<void *>(source),
        nelems, local_pe);
  } else {
    if (is_thread_zero_in_block()) {
      build_queue_element(RO_NET_PUT, dest, const_cast<void *>(source), nelems,
                          pe, 0, 0, 0, nullptr, nullptr, NULL, ro_net_win_id,
                          block_handle, true, get_status_flag(), is_default_ctx);
    }
  }
  __syncthreads();
}

__device__ void ROOFIContext::getmem_wg(void *dest, const void *source,
                                        size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    const char *src_typed = reinterpret_cast<const char *>(source);
    uint64_t L_offset =
        const_cast<char *>(src_typed) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy_wg<MemcpyKind::GetBlocking>(
        dest, ipcImpl_.ipc_bases[local_pe] + L_offset, nelems, local_pe);
  } else {
    if (is_thread_zero_in_block()) {
      build_queue_element(RO_NET_GET, dest, const_cast<void *>(source), nelems,
                          pe, 0, 0, 0, nullptr, nullptr, NULL, ro_net_win_id,
                          block_handle, true, get_status_flag(), is_default_ctx);
    }
  }
  __syncthreads();
}

__device__ void ROOFIContext::putmem_nbi_wg(void *dest, const void *source,
                                            size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    uint64_t L_offset =
        reinterpret_cast<char *>(dest) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy_wg<MemcpyKind::Put>(
        ipcImpl_.ipc_bases[local_pe] + L_offset, const_cast<void *>(source),
        nelems, local_pe);
  } else {
    if (is_thread_zero_in_block()) {
      build_queue_element(RO_NET_PUT_NBI, dest, const_cast<void *>(source),
                          nelems, pe, 0, 0, 0, nullptr, nullptr, NULL,
                          ro_net_win_id, block_handle, false);
    }
  }
  __syncthreads();
}

__device__ void ROOFIContext::getmem_nbi_wg(void *dest, const void *source,
                                            size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    const char *src_typed = reinterpret_cast<const char *>(source);
    uint64_t L_offset =
        const_cast<char *>(src_typed) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy_wg<MemcpyKind::Get>(
        dest, ipcImpl_.ipc_bases[local_pe] + L_offset, nelems, local_pe);
  } else {
    if (is_thread_zero_in_block()) {
      build_queue_element(RO_NET_GET_NBI, dest, const_cast<void *>(source),
                          nelems, pe, 0, 0, 0, nullptr, nullptr, NULL,
                          ro_net_win_id, block_handle, false);
    }
  }
  __syncthreads();
}

__device__ void ROOFIContext::putmem_wave(void *dest, const void *source,
                                          size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    uint64_t L_offset =
        reinterpret_cast<char *>(dest) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy_wave<MemcpyKind::PutBlocking>(
        ipcImpl_.ipc_bases[local_pe] + L_offset, const_cast<void *>(source),
        nelems, local_pe);
  } else {
    if (is_thread_zero_in_wave()) {
      build_queue_element(RO_NET_PUT, dest, const_cast<void *>(source), nelems,
                          pe, 0, 0, 0, nullptr, nullptr, NULL, ro_net_win_id,
                          block_handle, true, get_status_flag(), is_default_ctx);
    }
  }
}

__device__ void ROOFIContext::getmem_wave(void *dest, const void *source,
                                          size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    const char *src_typed = reinterpret_cast<const char *>(source);
    uint64_t L_offset =
        const_cast<char *>(src_typed) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy_wave<MemcpyKind::GetBlocking>(
        dest, ipcImpl_.ipc_bases[local_pe] + L_offset, nelems, local_pe);
  } else {
    if (is_thread_zero_in_wave()) {
      build_queue_element(RO_NET_GET, dest, const_cast<void *>(source), nelems,
                          pe, 0, 0, 0, nullptr, nullptr, NULL, ro_net_win_id,
                          block_handle, true, get_status_flag(), is_default_ctx);
    }
  }
}

__device__ void ROOFIContext::putmem_nbi_wave(void *dest, const void *source,
                                              size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    uint64_t L_offset =
        reinterpret_cast<char *>(dest) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy_wave<MemcpyKind::Put>(
        ipcImpl_.ipc_bases[local_pe] + L_offset, const_cast<void *>(source),
        nelems, local_pe);
  } else {
    if (is_thread_zero_in_wave()) {
      build_queue_element(RO_NET_PUT_NBI, dest, const_cast<void *>(source),
                          nelems, pe, 0, 0, 0, nullptr, nullptr, NULL,
                          ro_net_win_id, block_handle, false);
    }
  }
}

__device__ void ROOFIContext::getmem_nbi_wave(void *dest, const void *source,
                                              size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    const char *src_typed = reinterpret_cast<const char *>(source);
    uint64_t L_offset =
        const_cast<char *>(src_typed) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy_wave<MemcpyKind::Get>(
        dest, ipcImpl_.ipc_bases[local_pe] + L_offset, nelems, local_pe);
  } else {
    if (is_thread_zero_in_wave()) {
      build_queue_element(RO_NET_GET_NBI, dest, const_cast<void *>(source),
                          nelems, pe, 0, 0, 0, nullptr, nullptr, NULL,
                          ro_net_win_id, block_handle, false);
    }
  }
}

__device__ void ROOFIContext::putmem_signal(void *dest, const void *source,
                                            size_t nelems, uint64_t *sig_addr,
                                            uint64_t signal, int sig_op,
                                            int pe) {
  putmem(dest, source, nelems, pe);
  fence();
  switch (sig_op) {
    case ROCSHMEM_SIGNAL_SET:
      amo_set<uint64_t>(static_cast<void *>(sig_addr), signal, pe);
      break;
    case ROCSHMEM_SIGNAL_ADD:
      amo_add<uint64_t>(static_cast<void *>(sig_addr), signal, pe);
      break;
    default:
      LOGD_WARN("[%s] Invalid sig_op value (%d)", __func__, sig_op);
      break;
  }
}

__device__ void ROOFIContext::putmem_signal_wg(void *dest, const void *source,
                                               size_t nelems, uint64_t *sig_addr,
                                               uint64_t signal, int sig_op,
                                               int pe) {
  putmem_wg(dest, source, nelems, pe);
  fence();
  if (is_thread_zero_in_block()) {
    switch (sig_op) {
      case ROCSHMEM_SIGNAL_SET:
        amo_set<uint64_t>(static_cast<void *>(sig_addr), signal, pe);
        break;
      case ROCSHMEM_SIGNAL_ADD:
        amo_add<uint64_t>(static_cast<void *>(sig_addr), signal, pe);
        break;
      default:
        LOGD_WARN("[%s] Invalid sig_op value (%d)", __func__, sig_op);
        break;
    }
  }
}

__device__ void ROOFIContext::putmem_signal_wave(void *dest, const void *source,
                                                 size_t nelems,
                                                 uint64_t *sig_addr,
                                                 uint64_t signal, int sig_op,
                                                 int pe) {
  putmem_wave(dest, source, nelems, pe);
  fence();
  if (is_thread_zero_in_wave()) {
    switch (sig_op) {
      case ROCSHMEM_SIGNAL_SET:
        amo_set<uint64_t>(static_cast<void *>(sig_addr), signal, pe);
        break;
      case ROCSHMEM_SIGNAL_ADD:
        amo_add<uint64_t>(static_cast<void *>(sig_addr), signal, pe);
        break;
      default:
        LOGD_WARN("[%s] Invalid sig_op value (%d)", __func__, sig_op);
        break;
    }
  }
}

__device__ void ROOFIContext::putmem_signal_nbi(void *dest, const void *source,
                                                size_t nelems, uint64_t *sig_addr,
                                                uint64_t signal, int sig_op,
                                                int pe) {
  putmem_signal(dest, source, nelems, sig_addr, signal, sig_op, pe);
}

__device__ void ROOFIContext::putmem_signal_nbi_wg(
    void *dest, const void *source, size_t nelems, uint64_t *sig_addr,
    uint64_t signal, int sig_op, int pe) {
  putmem_signal_wg(dest, source, nelems, sig_addr, signal, sig_op, pe);
}

__device__ void ROOFIContext::putmem_signal_nbi_wave(
    void *dest, const void *source, size_t nelems, uint64_t *sig_addr,
    uint64_t signal, int sig_op, int pe) {
  putmem_signal_wave(dest, source, nelems, sig_addr, signal, sig_op, pe);
}

__device__ uint64_t ROOFIContext::signal_fetch(const uint64_t *sig_addr) {
  uint64_t *dst = const_cast<uint64_t *>(sig_addr);
  return amo_fetch_add<uint64_t>(static_cast<void *>(dst), 0, constmem.my_pe);
}

__device__ uint64_t ROOFIContext::signal_fetch_wg(const uint64_t *sig_addr) {
  if (is_thread_zero_in_block()) {
    uint64_t *dst = const_cast<uint64_t *>(sig_addr);
    wg_signal_scratch =
        amo_fetch_add<uint64_t>(static_cast<void *>(dst), 0, constmem.my_pe);
  }
  __syncthreads();
  return wg_signal_scratch;
}

__device__ uint64_t ROOFIContext::signal_fetch_wave(const uint64_t *sig_addr) {
  uint64_t value = 0;
  if (is_thread_zero_in_wave()) {
    uint64_t *dst = const_cast<uint64_t *>(sig_addr);
    value =
        amo_fetch_add<uint64_t>(static_cast<void *>(dst), 0, constmem.my_pe);
  }
  __threadfence_block();
  value = __shfl(value, 0);
  return value;
}

__device__ int ROOFIContext::broadcastmem_wave(
    [[maybe_unused]] rocshmem_team_t team, [[maybe_unused]] void *dest,
    [[maybe_unused]] const void *source, [[maybe_unused]] int nelems,
    [[maybe_unused]] int PE_root) {
  LOGD_WARN("Broadcastmem Wave API not implemented for reverse offload backend");
  return ROCSHMEM_ERROR;
}

__device__ void ROOFIContext::broadcastmem_wg(rocshmem_team_t team, void *dest,
                                              const void *source, int nelems,
                                              int pe_root) {
  if (is_thread_zero_in_block()) {
    ROOFITeam *team_obj{reinterpret_cast<ROOFITeam *>(team)};
    build_queue_element(RO_NET_TEAM_BROADCAST, dest, const_cast<void *>(source),
                        nelems, 0, 0, 0, pe_root, nullptr, nullptr,
                        reinterpret_cast<intptr_t>(team_obj), ro_net_win_id,
                        block_handle, true, get_status_flag(), is_default_ctx,
                        ROCSHMEM_SUM, RO_NET_CHAR);
  }
  __syncthreads();
}

__device__ void ROOFIContext::alltoallmem_wg(rocshmem_team_t team, void *dest,
                                             const void *source, int nelems) {
  if (is_thread_zero_in_block()) {
    ROOFITeam *team_obj{reinterpret_cast<ROOFITeam *>(team)};
    build_queue_element(RO_NET_ALLTOALL, dest, const_cast<void *>(source),
                        nelems, 0, 0, 0, 0, team_obj->ata_buffer, nullptr,
                        reinterpret_cast<intptr_t>(team_obj), ro_net_win_id,
                        block_handle, true, get_status_flag(), is_default_ctx,
                        ROCSHMEM_SUM, RO_NET_CHAR);
  }
  __syncthreads();
}

__device__ int ROOFIContext::alltoallmem_wave(
    [[maybe_unused]] rocshmem_team_t team, [[maybe_unused]] void *dest,
    [[maybe_unused]] const void *source, [[maybe_unused]] int nelems) {
  LOGD_WARN("Alltoallmem_wave not implemented for reverse offload backend");
  return ROCSHMEM_ERROR;
}

__device__ void ROOFIContext::fcollectmem_wg(rocshmem_team_t team, void *dest,
                                             const void *source, int nelems) {
  if (is_thread_zero_in_block()) {
    ROOFITeam *team_obj{reinterpret_cast<ROOFITeam *>(team)};
    build_queue_element(RO_NET_FCOLLECT, dest, const_cast<void *>(source),
                        nelems, 0, 0, 0, 0, team_obj->ata_buffer, nullptr,
                        reinterpret_cast<intptr_t>(team_obj), ro_net_win_id,
                        block_handle, true, get_status_flag(), is_default_ctx,
                        ROCSHMEM_SUM, RO_NET_CHAR);
  }
  __syncthreads();
}

__device__ int ROOFIContext::fcollectmem_wave(
    [[maybe_unused]] rocshmem_team_t team, [[maybe_unused]] void *dest,
    [[maybe_unused]] const void *source, [[maybe_unused]] int nelems) {
  LOGD_WARN("fcollectmem_wave is not available on reverse offload backend");
  return ROCSHMEM_ERROR;
}

__device__ int ROOFIContext::tile_collective_wait(
    [[maybe_unused]] rocshmem_team_t team, [[maybe_unused]] uint64_t flags) {
  LOGD_WARN("Tile API not implemented for reverse offload backend");
  return ROCSHMEM_ERROR;
}

__device__ uint64_t *ROOFIContext::get_atomic_ret_buf() {
  uint64_t *buf_addr{nullptr};
  if (is_default_ctx) {
    buf_addr = block_handle->default_ctx_atomic_ret->dequeue();
  } else {
    uint64_t *atomic_base_ptr{
        reinterpret_cast<uint64_t *>(block_handle->atomic_ret)};
    int thread_id{get_flat_block_id()};
    buf_addr = &atomic_base_ptr[thread_id];
  }
  return buf_addr;
}

__device__ uint64_t *ROOFIContext::get_g_ret_buf() {
  uint64_t *buf_addr{nullptr};
  if (is_default_ctx) {
    buf_addr = block_handle->default_ctx_g_ret->dequeue();
  } else {
    uint64_t *g_ret{reinterpret_cast<uint64_t *>(block_handle->g_ret)};
    int thread_id{get_flat_block_id()};
    buf_addr = &g_ret[thread_id];
  }
  return buf_addr;
}

__device__ volatile char *ROOFIContext::get_status_flag() {
  volatile char *status_addr{nullptr};
  if (is_default_ctx) {
    status_addr = block_handle->default_ctx_status->dequeue();
  } else {
    volatile char *status{block_handle->status};
    int thread_id{get_flat_block_id()};
    status_addr = &status[thread_id];
  }
  return status_addr;
}

// Tile API stubs
#define TILE_STUB(Name, ...)                                                    \
  __device__ int ROOFIContext::Name(__VA_ARGS__) {                             \
    LOGD_WARN("Tile API not implemented for reverse offload backend");          \
    return ROCSHMEM_ERROR;                                                      \
  }

TILE_STUB(tile_put, void*, const void*, const size_t*, const size_t*,
          const size_t*, const size_t*, int, size_t, int, uint64_t)
TILE_STUB(tile_put_wave, void*, const void*, const size_t*, const size_t*,
          const size_t*, const size_t*, int, size_t, int, uint64_t)
TILE_STUB(tile_put_wg, void*, const void*, const size_t*, const size_t*,
          const size_t*, const size_t*, int, size_t, int, uint64_t)
TILE_STUB(tile_get, void*, const void*, const size_t*, const size_t*,
          const size_t*, const size_t*, int, size_t, int, uint64_t)
TILE_STUB(tile_get_wave, void*, const void*, const size_t*, const size_t*,
          const size_t*, const size_t*, int, size_t, int, uint64_t)
TILE_STUB(tile_get_wg, void*, const void*, const size_t*, const size_t*,
          const size_t*, const size_t*, int, size_t, int, uint64_t)
TILE_STUB(tile_allgather, rocshmem_team_t, void*, const void*, const size_t*,
          const size_t*, const size_t*, const size_t*, int, size_t, uint64_t)
TILE_STUB(tile_allgather_wave, rocshmem_team_t, void*, const void*,
          const size_t*, const size_t*, const size_t*, const size_t*, int,
          size_t, uint64_t)
TILE_STUB(tile_allgather_wg, rocshmem_team_t, void*, const void*,
          const size_t*, const size_t*, const size_t*, const size_t*, int,
          size_t, uint64_t)
TILE_STUB(tile_broadcast, rocshmem_team_t, void*, const void*, const size_t*,
          const size_t*, const size_t*, const size_t*, int, size_t, int,
          uint64_t)
TILE_STUB(tile_broadcast_wave, rocshmem_team_t, void*, const void*,
          const size_t*, const size_t*, const size_t*, const size_t*, int,
          size_t, int, uint64_t)
TILE_STUB(tile_broadcast_wg, rocshmem_team_t, void*, const void*,
          const size_t*, const size_t*, const size_t*, const size_t*, int,
          size_t, int, uint64_t)
TILE_STUB(tile_sum_reduce, rocshmem_team_t, void*, const void*, const size_t*,
          const size_t*, const size_t*, const size_t*, int, size_t, int,
          uint64_t)
TILE_STUB(tile_sum_reduce_wave, rocshmem_team_t, void*, const void*,
          const size_t*, const size_t*, const size_t*, const size_t*, int,
          size_t, int, uint64_t)
TILE_STUB(tile_sum_reduce_wg, rocshmem_team_t, void*, const void*,
          const size_t*, const size_t*, const size_t*, const size_t*, int,
          size_t, int, uint64_t)
TILE_STUB(tile_max_reduce, rocshmem_team_t, void*, const void*, const size_t*,
          const size_t*, const size_t*, const size_t*, int, size_t, int,
          uint64_t)
TILE_STUB(tile_max_reduce_wave, rocshmem_team_t, void*, const void*,
          const size_t*, const size_t*, const size_t*, const size_t*, int,
          size_t, int, uint64_t)
TILE_STUB(tile_max_reduce_wg, rocshmem_team_t, void*, const void*,
          const size_t*, const size_t*, const size_t*, const size_t*, int,
          size_t, int, uint64_t)
TILE_STUB(tile_min_reduce, rocshmem_team_t, void*, const void*, const size_t*,
          const size_t*, const size_t*, const size_t*, int, size_t, int,
          uint64_t)
TILE_STUB(tile_min_reduce_wave, rocshmem_team_t, void*, const void*,
          const size_t*, const size_t*, const size_t*, const size_t*, int,
          size_t, int, uint64_t)
TILE_STUB(tile_min_reduce_wg, rocshmem_team_t, void*, const void*,
          const size_t*, const size_t*, const size_t*, const size_t*, int,
          size_t, int, uint64_t)

#undef TILE_STUB

}  // namespace rocshmem
