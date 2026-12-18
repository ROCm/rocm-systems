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

#include "context_ro_ofi_host.hpp"
#include "context_ro_ofi_tmpl_host.hpp"

#include "log.hpp"
#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "backend_type.hpp"
#include "context_incl.hpp"
#include "backend_ro_ofi.hpp"
#include "ofi_transport.hpp"
#include "ro_ofi_team.hpp"
#include "reverse_offload/commands_types.hpp"
#include "reverse_offload/queue_proxy.hpp"
#include "envvar.hpp"

namespace rocshmem {

__host__ ROOFIHostContext::ROOFIHostContext(Backend* backend, [[maybe_unused]] int64_t options)
    : Context(backend) {
  ROOFIBackend* b{static_cast<ROOFIBackend*>(backend)};
  transport_ = b->transport_;
  ctx_id_    = static_cast<int>(envvar::max_num_contexts);  // dedicated slot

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

__host__ ROOFIHostContext::~ROOFIHostContext() {
  delete[] ipcImpl_.pes_with_ipc_avail;
  delete[] ipcImpl_.ipc_bases;
}

__host__ void ROOFIHostContext::register_memory([[maybe_unused]] void* ptr,
                                                [[maybe_unused]] size_t size) {
  LOG_TRACE("ROOFIHostContext::register_memory not implemented");
}

__host__ void ROOFIHostContext::deregister_memory([[maybe_unused]] void* ptr) {
  LOG_TRACE("ROOFIHostContext::deregister_memory not implemented");
}

void ROOFIHostContext::submit_blocking(queue_element_t* elem) {
  volatile char status   = 0;
  elem->status           = &status;
  elem->notify_cpu.valid = 1;
  transport_->insertRequest(elem, ctx_id_);
  while (!status) {
    // spin until progress thread completes the operation
  }
}

__host__ void ROOFIHostContext::putmem(void* dest, const void* source, size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(my_pe, pe, &local_pe)) {
    uint64_t L_offset = reinterpret_cast<char*>(dest) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    memcpy(ipcImpl_.ipc_bases[local_pe] + L_offset, source, nelems);
    return;
  }
  queue_element_t elem{};
  elem.type          = RO_NET_PUT;
  elem.PE            = pe;
  elem.dst           = dest;
  elem.src           = const_cast<void*>(source);
  elem.ol1.size      = nelems;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ void ROOFIHostContext::getmem(void* dest, const void* source, size_t nelems, int pe) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(my_pe, pe, &local_pe)) {
    const char* src_typed = reinterpret_cast<const char*>(source);
    uint64_t L_offset     = const_cast<char*>(src_typed) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    memcpy(dest, ipcImpl_.ipc_bases[local_pe] + L_offset, nelems);
    return;
  }
  queue_element_t elem{};
  elem.type          = RO_NET_GET;
  elem.PE            = pe;
  elem.dst           = dest;
  elem.src           = const_cast<void*>(source);
  elem.ol1.size      = nelems;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ void ROOFIHostContext::putmem_nbi(void* dest, const void* source, size_t nelems, int pe) {
  putmem(dest, source, nelems, pe);
}

__host__ void ROOFIHostContext::getmem_nbi(void* dest, const void* source, size_t nelems, int pe) {
  getmem(dest, source, nelems, pe);
}

__host__ void ROOFIHostContext::fence() {
  queue_element_t elem{};
  elem.type          = RO_NET_FENCE;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ void ROOFIHostContext::quiet() {
  queue_element_t elem{};
  elem.type          = RO_NET_QUIET;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ void* ROOFIHostContext::shmem_ptr(const void* dest, int pe) {
  void* ret = nullptr;
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(my_pe, pe, &local_pe)) {
    void* dst         = const_cast<void*>(dest);
    uint64_t L_offset = reinterpret_cast<char*>(dst) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ret               = ipcImpl_.ipc_bases[local_pe] + L_offset;
  }
  return ret;
}

__host__ void ROOFIHostContext::sync_all() {
  queue_element_t elem{};
  elem.type          = RO_NET_SYNC;
  elem.team_comm     = 0;  // world team (NULL = world)
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ void ROOFIHostContext::barrier_all() {
  queue_element_t elem{};
  elem.type          = RO_NET_BARRIER;
  elem.team_comm     = 0;  // world team (NULL = world)
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ void ROOFIHostContext::sync(rocshmem_team_t team) {
  queue_element_t elem{};
  elem.type          = RO_NET_SYNC;
  elem.team_comm     = reinterpret_cast<intptr_t>(team);
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ void ROOFIHostContext::barrier(rocshmem_team_t team) {
  queue_element_t elem{};
  elem.type          = RO_NET_BARRIER;
  elem.team_comm     = reinterpret_cast<intptr_t>(team);
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

// on_stream variants fall back to blocking synchronous versions

__host__ void ROOFIHostContext::barrier_all_on_stream([[maybe_unused]] hipStream_t stream) {
  barrier_all();
}

__host__ void ROOFIHostContext::barrier_on_stream(rocshmem_team_t team,
                                                  [[maybe_unused]] hipStream_t stream) {
  barrier(team);
}

__host__ void ROOFIHostContext::quiet_on_stream([[maybe_unused]] hipStream_t stream) {
  quiet();
}

__host__ void ROOFIHostContext::sync_all_on_stream([[maybe_unused]] hipStream_t stream) {
  sync_all();
}

__host__ void ROOFIHostContext::sync_on_stream(rocshmem_team_t team,
                                               [[maybe_unused]] hipStream_t stream) {
  sync(team);
}

__host__ void ROOFIHostContext::alltoallmem_on_stream(rocshmem_team_t team, void* dest,
                                                      const void* source, size_t nelems,
                                                      [[maybe_unused]] hipStream_t stream) {
  queue_element_t elem{};
  elem.type          = RO_NET_ALLTOALL;
  elem.team_comm     = reinterpret_cast<intptr_t>(team);
  elem.dst           = dest;
  elem.src           = const_cast<void*>(source);
  elem.ol1.size      = nelems;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ void ROOFIHostContext::broadcastmem_on_stream(rocshmem_team_t team, void* dest,
                                                       const void* source, size_t nelems,
                                                       int pe_root,
                                                       [[maybe_unused]] hipStream_t stream) {
  queue_element_t elem{};
  elem.type          = RO_NET_TEAM_BROADCAST;
  elem.team_comm     = reinterpret_cast<intptr_t>(team);
  elem.dst           = dest;
  elem.src           = const_cast<void*>(source);
  elem.ol1.size      = nelems;
  elem.PE_root       = pe_root;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ void ROOFIHostContext::getmem_on_stream(void* dest, const void* source, size_t nelems,
                                                 int pe, [[maybe_unused]] hipStream_t stream) {
  getmem(dest, source, nelems, pe);
}

__host__ void ROOFIHostContext::putmem_on_stream(void* dest, const void* source, size_t nelems,
                                                 int pe, [[maybe_unused]] hipStream_t stream) {
  putmem(dest, source, nelems, pe);
}

__host__ void ROOFIHostContext::putmem_signal_on_stream(void* dest, const void* source,
                                                        size_t nelems, uint64_t* sig_addr,
                                                        uint64_t signal, int sig_op, int pe,
                                                        [[maybe_unused]] hipStream_t stream) {
  putmem(dest, source, nelems, pe);
  fence();
  // Execute signal operation
  queue_element_t elem{};
  elem.type    = RO_NET_AMO_FOP;
  elem.PE      = pe;
  elem.dst     = sig_addr;
  elem.src     = reinterpret_cast<void*>(&return_buf_);
  uint64_t val = signal;
  memcpy(&elem.ol1.atomic_value, &val, sizeof(val));
  elem.op            = sig_op == ROCSHMEM_SIGNAL_SET ? ROCSHMEM_REPLACE : ROCSHMEM_SUM;
  elem.datatype      = RO_NET_UNSIGNED_LONG;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ void ROOFIHostContext::signal_add_on_stream(uint64_t* sig_addr, uint64_t signal, int pe,
                                                     [[maybe_unused]] hipStream_t stream) {
  queue_element_t elem{};
  elem.type    = RO_NET_AMO_FOP;
  elem.PE      = pe;
  elem.dst     = sig_addr;
  elem.src     = reinterpret_cast<void*>(&return_buf_);
  uint64_t val = signal;
  memcpy(&elem.ol1.atomic_value, &val, sizeof(val));
  elem.op            = ROCSHMEM_SUM;
  elem.datatype      = RO_NET_UNSIGNED_LONG;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ void ROOFIHostContext::signal_set_on_stream(uint64_t* sig_addr, uint64_t signal, int pe,
                                                     [[maybe_unused]] hipStream_t stream) {
  queue_element_t elem{};
  elem.type    = RO_NET_AMO_FOP;
  elem.PE      = pe;
  elem.dst     = sig_addr;
  elem.src     = reinterpret_cast<void*>(&return_buf_);
  uint64_t val = signal;
  memcpy(&elem.ol1.atomic_value, &val, sizeof(val));
  elem.op            = ROCSHMEM_REPLACE;
  elem.datatype      = RO_NET_UNSIGNED_LONG;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

__host__ uint64_t ROOFIHostContext::signal_fetch(const uint64_t* sig_addr) {
  return __atomic_load_n(sig_addr, __ATOMIC_ACQUIRE);
}

__host__ void ROOFIHostContext::signal_wait_until(uint64_t* sig_addr, int cmp, uint64_t cmp_value) {
  while (true) {
    uint64_t val = __atomic_load_n(sig_addr, __ATOMIC_ACQUIRE);
    bool done    = false;
    switch (cmp) {
    case ROCSHMEM_CMP_EQ:
      done = (val == cmp_value);
      break;
    case ROCSHMEM_CMP_NE:
      done = (val != cmp_value);
      break;
    case ROCSHMEM_CMP_GT:
      done = (val > cmp_value);
      break;
    case ROCSHMEM_CMP_GE:
      done = (val >= cmp_value);
      break;
    case ROCSHMEM_CMP_LT:
      done = (val < cmp_value);
      break;
    case ROCSHMEM_CMP_LE:
      done = (val <= cmp_value);
      break;
    default:
      return;
    }
    if (done)
      return;
  }
}

__host__ void ROOFIHostContext::signal_wait_until_on_stream(uint64_t* sig_addr, int cmp,
                                                            uint64_t cmp_value,
                                                            [[maybe_unused]] hipStream_t stream) {
  // Poll locally on the signal address
  while (true) {
    uint64_t val = __atomic_load_n(sig_addr, __ATOMIC_ACQUIRE);
    bool done    = false;
    switch (cmp) {
    case ROCSHMEM_CMP_EQ:
      done = (val == cmp_value);
      break;
    case ROCSHMEM_CMP_NE:
      done = (val != cmp_value);
      break;
    case ROCSHMEM_CMP_GT:
      done = (val > cmp_value);
      break;
    case ROCSHMEM_CMP_GE:
      done = (val >= cmp_value);
      break;
    case ROCSHMEM_CMP_LT:
      done = (val < cmp_value);
      break;
    case ROCSHMEM_CMP_LE:
      done = (val <= cmp_value);
      break;
    default:
      return;
    }
    if (done)
      return;
  }
}

}  // namespace rocshmem
