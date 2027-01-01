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

#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "context_gda_host.hpp"
#include "context_gda_device.hpp"
#include "backend_type.hpp"
#include "context_incl.hpp"
#include "backend_gda.hpp"
#include "host/host.hpp"

namespace rocshmem {

__host__ GDAContext::GDAContext(Backend* b, unsigned int ctx_id) : Context(b) {
  GDABackend* backend{static_cast<GDABackend*>(b)};
  base_heap = backend->heap.get_heap_bases().data();

  barrier_sync         = backend->barrier_sync;
  wrk_sync_pool_bases_ = backend->get_wrk_sync_bases();

  ctx_id_        = ctx_id;
  num_qps_per_pe = ctx_id_ ? backend->qps_per_pe_usr_ctx_ : backend->qps_per_pe_default_ctx_;

  num_qps = num_qps_per_pe * num_pes;

  int offset = (ctx_id_ > 0) *
               (backend->qps_per_pe_default_ctx_ + backend->qps_per_pe_usr_ctx_ * (ctx_id_ - 1));
  offset *= num_pes;

  CHECK_HIP(hipMalloc(&qp_counter, sizeof(uint32_t) * num_pes));
  CHECK_HIP(hipMemset(qp_counter, 0, sizeof(uint32_t) * num_pes));
  CHECK_HIP(hipMalloc(&qps, sizeof(QueuePair) * num_qps));
  CHECK_HIP(hipMemset(qps, 0, sizeof(QueuePair) * num_qps));

  CHECK_HIP(
      hipMemcpy(qps, &backend->gpu_qps[offset], num_qps * sizeof(QueuePair), hipMemcpyDefault));

  ipcImpl_.initFrom(backend->ipcImpl);
  ipcImpl_.assignSdmaChannel(ctx_id);
}

__host__ GDAContext::~GDAContext() {
  CHECK_HIP(hipFree(qp_counter));
  CHECK_HIP(hipFree(qps));
}

__host__ GDAHostContext::GDAHostContext(Backend* backend, [[maybe_unused]] int64_t options)
    : Context(backend), backend_(backend) {
  GDABackend* b{static_cast<GDABackend*>(backend)};

  host_interface = b->host_interface;

  context_window_info = host_interface->acquire_window_context();

  int* pes_with_ipc_avail = new int[backend->ipcImpl.shm_size];
  char** ipc_bases        = new char*[b->ipcImpl.shm_size];
  if (backend->ipcImpl.pes_with_ipc_avail != nullptr) {
    CHECK_HIP(hipMemcpy(pes_with_ipc_avail, backend->ipcImpl.pes_with_ipc_avail,
                        backend->ipcImpl.shm_size * sizeof(int), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(ipc_bases, backend->ipcImpl.ipc_bases,
                        backend->ipcImpl.shm_size * sizeof(char*), hipMemcpyDeviceToHost));
  }
  ipcImpl_.pes_with_ipc_avail = pes_with_ipc_avail;
  ipcImpl_.ipc_bases          = ipc_bases;
  ipcImpl_.shm_size           = backend->ipcImpl.shm_size;
  ipcImpl_.shm_rank           = backend->ipcImpl.shm_rank;
  ipcImpl_.ipc_first_pe       = backend->ipcImpl.ipc_first_pe;
  ipcImpl_.ipc_stride         = backend->ipcImpl.ipc_stride;
}

__host__ GDAHostContext::~GDAHostContext() {
  delete[] ipcImpl_.pes_with_ipc_avail;
  delete[] ipcImpl_.ipc_bases;

  host_interface->release_window_context(context_window_info);
}

__host__ void GDAHostContext::putmem_nbi(void* dest, const void* source, size_t nelems, int pe) {
  host_interface->putmem_nbi(dest, source, nelems, pe, context_window_info);
}

__host__ void GDAHostContext::getmem_nbi(void* dest, const void* source, size_t nelems, int pe) {
  host_interface->getmem_nbi(dest, source, nelems, pe, context_window_info);
}

__host__ void GDAHostContext::putmem(void* dest, const void* source, size_t nelems, int pe) {
  host_interface->putmem(dest, source, nelems, pe, context_window_info);
}

__host__ void GDAHostContext::getmem(void* dest, const void* source, size_t nelems, int pe) {
  host_interface->getmem(dest, source, nelems, pe, context_window_info);
}

__host__ void GDAHostContext::putmem_signal(void* dest, const void* source, size_t nelems,
                                            uint64_t* sig_addr, uint64_t signal, int sig_op,
                                            int pe) {
  host_interface->putmem_signal(dest, source, nelems, sig_addr, signal, sig_op, pe,
                                context_window_info);
}

__host__ uint64_t GDAHostContext::signal_fetch(const uint64_t* sig_addr) {
  return host_interface->signal_fetch(sig_addr, context_window_info);
}

__host__ void GDAHostContext::signal_wait_until(uint64_t* sig_addr, int cmp, uint64_t cmp_value) {
  host_interface->signal_wait_until(sig_addr, cmp, cmp_value, context_window_info);
}

__host__ void GDAHostContext::fence() {
  host_interface->fence(context_window_info);
}

__host__ void GDAHostContext::quiet() {
  host_interface->quiet(context_window_info);
}

__host__ void* GDAHostContext::shmem_ptr(const void* dest, int pe) {
  /*
   * A directly dereferenceable peer pointer exists only for node-local peers
   * reachable over IPC (heap objects, or symmetric buffers registered over
   * IPC). NIC-only registered buffers and non-node-local peers return nullptr.
   */
  int local_pe{-1};
  if (!ipcImpl_.isIpcAvailable(my_pe, pe, &local_pe)) {
    return nullptr;
  }
  return backend_->host_peer_ptr(dest, local_pe, ipcImpl_.ipc_bases);
}

__host__ void GDAHostContext::sync_all() {
  host_interface->sync_all(context_window_info);
}

__host__ void GDAHostContext::sync(rocshmem_team_t team) {
  host_interface->sync(team, context_window_info);
}

__host__ void GDAHostContext::barrier_all() {
  host_interface->barrier_all(context_window_info);
}

__host__ void GDAHostContext::barrier(rocshmem_team_t team) {
  host_interface->barrier(team, context_window_info);
}

__host__ void GDAHostContext::barrier_all_on_stream(hipStream_t stream) {
  host_interface->barrier_all_on_stream(stream);
}

__host__ void GDAHostContext::barrier_on_stream(rocshmem_team_t team, hipStream_t stream) {
  host_interface->barrier_on_stream(team, stream);
}

__host__ void GDAHostContext::quiet_on_stream(hipStream_t stream) {
  LOG_TRACE("GDA backend: quiet_on_stream");
  host_interface->quiet_on_stream(stream);
}

__host__ void GDAHostContext::sync_all_on_stream(hipStream_t stream) {
  host_interface->sync_all_on_stream(stream);
}

__host__ void GDAHostContext::sync_on_stream(rocshmem_team_t team, hipStream_t stream) {
  host_interface->sync_on_stream(team, stream);
}

__host__ void GDAHostContext::alltoallmem_on_stream(rocshmem_team_t team, void* dest,
                                                    const void* source, size_t nelems,
                                                    hipStream_t stream) {
  host_interface->alltoallmem_on_stream(team, dest, source, nelems, stream);
}

__host__ void GDAHostContext::broadcastmem_on_stream(rocshmem_team_t team, void* dest,
                                                     const void* source, size_t nelems, int pe_root,
                                                     hipStream_t stream) {
  host_interface->broadcastmem_on_stream(team, dest, source, nelems, pe_root, stream);
}

__host__ void GDAHostContext::getmem_on_stream(void* dest, const void* source, size_t nelems,
                                               int pe, hipStream_t stream) {
  host_interface->getmem_on_stream(dest, source, nelems, pe, stream);
}

__host__ void GDAHostContext::putmem_on_stream(void* dest, const void* source, size_t nelems,
                                               int pe, hipStream_t stream) {
  LOG_TRACE("GDA backend: putmem_on_stream (pe=%d, size=%zu)", pe, nelems);
  host_interface->putmem_on_stream(dest, source, nelems, pe, stream);
}

__host__ void GDAHostContext::putmem_signal_on_stream(void* dest, const void* source, size_t nelems,
                                                      uint64_t* sig_addr, uint64_t signal,
                                                      int sig_op, int pe, hipStream_t stream) {
  host_interface->putmem_signal_on_stream(dest, source, nelems, sig_addr, signal, sig_op, pe,
                                          stream);
}

__host__ void GDAHostContext::signal_add_on_stream(uint64_t* sig_addr, uint64_t signal, int pe,
                                                   hipStream_t stream) {
  host_interface->signal_add_on_stream(sig_addr, signal, pe, stream);
}

__host__ void GDAHostContext::signal_set_on_stream(uint64_t* sig_addr, uint64_t signal, int pe,
                                                   hipStream_t stream) {
  host_interface->signal_set_on_stream(sig_addr, signal, pe, stream);
}

__host__ void GDAHostContext::signal_wait_until_on_stream(uint64_t* sig_addr, int cmp,
                                                          uint64_t cmp_value, hipStream_t stream) {
  host_interface->signal_wait_until_on_stream(sig_addr, cmp, cmp_value, stream);
}

}  // namespace rocshmem
