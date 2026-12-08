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

#include "backend_ro_ofi.hpp"

#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <memory>
#include <thread>  // NOLINT

#include "rocshmem/rocshmem.hpp"
#include "backend_type.hpp"
#include "context_incl.hpp"
#include "envvar.hpp"
#include "log.hpp"
#include "ofi_transport.hpp"
#include "ro_ofi_team.hpp"
#include "ro_ofi_team_proxy.hpp"
#include "bootstrap/bootstrap.hpp"
#include "context_ro_ofi_host.hpp"
#include "context_ro_ofi_device.hpp"
#include "context_ro_ofi_proxy.hpp"
#include "stats.hpp"
#include "util.hpp"

namespace rocshmem {

extern rocshmem_ctx_t ROCSHMEM_HOST_CTX_DEFAULT;

void ROOFIBackend::init_common() {
  type = BackendType::RO_OFI_BACKEND;

  int device_id;
  CHECK_HIP(hipGetDevice(&device_id));

  max_wg_size_ = get_threads_per_block(device_id);
  wf_size_ = get_wf_size(device_id);

  setup_default_ctx_buffers();

  size_t num_buff_elems = envvar::max_num_contexts * max_wg_size_;

  g_ret_buffer_ = RetBufferProxyT(num_buff_elems, ret_buffer_alloc_);
  atomic_ret_buffer_ = RetBufferProxyT(num_buff_elems, ret_buffer_alloc_);
  status_ = StatusProxyT(num_buff_elems, status_alloc_);

  queue_ = Queue(envvar::max_num_contexts, queue_size_);

  transport_ = new OFITransport(this, &queue_);

  profiler_proxy_ = ProfilerProxy(envvar::max_num_contexts);

  auto *bp{backend_proxy.get()};

  bp->hdp_policy = hdp_proxy_.get();
  bp->profiler = profiler_proxy_.get();
  bp->worker_thread_exit = false;
  bp->heap_ptr = &heap;
  bp->heap_window_info = nullptr;  // no MPI windows for OFI

  transport_->initTransport(static_cast<int>(envvar::max_num_contexts),
                            &backend_proxy,
                            heap.get_local_heap_base(),
                            heap.get_size());

  num_pes = transport_->getNumPes();
  my_pe = transport_->getMyPe();

  if (!envvar::disable_mixed_ipc)
    initIPC();

  int world_team_id = OFITransport::allocTeamId();
  team_world_proxy_ = new ROOFITeamProxy(this, my_pe, num_pes, world_team_id);
  team_tracker.set_team_world(team_world_proxy_->get());

  host::ROCSHMEM_TEAM_WORLD =
      reinterpret_cast<rocshmem_team_t>(team_world_proxy_->get());
  set_team_world_device(host::ROCSHMEM_TEAM_WORLD);

  setup_team_shared();

  default_block_handle_proxy_ = DefaultBlockHandleProxy(
                                g_ret_buffer_.get(),
                                atomic_ret_buffer_.get(), &queue_,
                                status_.get(), default_ctx_status_.get(),
                                default_ctx_g_ret_buffer_.get(),
                                default_ctx_atomic_ret_buffer_.get());

  default_context_proxy_ = DefaultROOFIContextProxy(this);

  block_handle_proxy_ = BlockHandleProxy(g_ret_buffer_.get(),
                        atomic_ret_buffer_.get(), &queue_,
                        max_wg_size_, status_.get(), envvar::max_num_contexts);

  setup_ctxs();

  default_host_ctx = std::make_unique<ROOFIHostContext>(this, 0);
  ROCSHMEM_HOST_CTX_DEFAULT.ctx_opaque = default_host_ctx.get();

  worker_thread = std::thread(&ROOFIBackend::ro_ofi_poll, this);

  *done_init = 1;
}

ROOFIBackend::ROOFIBackend(MPI_Comm comm) : Backend(comm) {
  init_common();
}

ROOFIBackend::ROOFIBackend(TcpBootstrap *bootstrap) : Backend(bootstrap) {
  init_common();
}

int ROOFIBackend::backend_can_run() {
  auto handle = dlopen("libfabric.so.1", RTLD_LAZY);
  if (!handle) {
    LOG_TRACE("Could not open libfabric.so.1");
    return ROCSHMEM_ERROR;
  }
  dlclose(handle);
  return ROCSHMEM_SUCCESS;
}

void ROOFIBackend::setup_ctxs() {
  CHECK_HIP(
      hipMalloc(&ctx_array, sizeof(ROOFIContext) * envvar::max_num_contexts));
  for (size_t i = 0; i < envvar::max_num_contexts; i++) {
    new (&ctx_array[i]) ROOFIContext(this, i);
    ctx_free_list.get()->push_back(ctx_array + i);
  }
}

void ROOFIBackend::setup_default_ctx_buffers() {
  size_t num_buff_elems = envvar::max_wavefront_buffers * wf_size_;

  g_ret_buffer_default_ctx_ = RetBufferProxyT(num_buff_elems, ret_buffer_alloc_);
  atomic_ret_buffer_default_ctx_ =
      RetBufferProxyT(num_buff_elems, ret_buffer_alloc_);
  status_default_ctx_ = StatusProxyT(num_buff_elems, status_alloc_);

  default_ctx_status_.get()->allocate_queue(envvar::max_wavefront_buffers);
  default_ctx_g_ret_buffer_.get()->allocate_queue(envvar::max_wavefront_buffers);
  default_ctx_atomic_ret_buffer_.get()->allocate_queue(
      envvar::max_wavefront_buffers);

  char *status = status_default_ctx_.get();
  uint64_t *g_ret_buf = g_ret_buffer_default_ctx_.get();
  uint64_t *atomic_ret_buf = atomic_ret_buffer_default_ctx_.get();

  for (size_t i = 0; i < envvar::max_wavefront_buffers; i++) {
    size_t offset = i * wf_size_;
    default_ctx_status_.get()->push(status + offset);
    default_ctx_g_ret_buffer_.get()->push(g_ret_buf + offset);
    default_ctx_atomic_ret_buffer_.get()->push(atomic_ret_buf + offset);
  }
}

void ROOFIBackend::initIPC() {
  const auto &heap_bases{heap.get_heap_bases()};

  if (backend_bootstr != nullptr) {
    ipcImpl.ipcHostInit(my_pe, heap_bases, backend_bootstr);
  } else {
    ipcImpl.ipcHostInit(my_pe, heap_bases, backend_comm);
  }
}

void ROOFIBackend::setup_team_shared() {
#if defined(USE_IPC)
  if (ipcImpl.pes_with_ipc_avail == nullptr) {
    host::ROCSHMEM_TEAM_SHARED = ROCSHMEM_TEAM_INVALID;
    set_team_shared_device(ROCSHMEM_TEAM_INVALID);
    return;
  }

  int shm_size = ipcImpl.shm_size;
  int shm_rank = ipcImpl.shm_rank;

  std::vector<int> team_shared_pes(shm_size);
  CHECK_HIP(hipMemcpy(team_shared_pes.data(), ipcImpl.pes_with_ipc_avail,
                      shm_size * sizeof(int), hipMemcpyDeviceToHost));

  int pe_start = team_shared_pes[0];
  int stride = (shm_size > 1) ? (team_shared_pes[1] - team_shared_pes[0]) : 1;
  bool uniform = (stride > 0);
  for (int i = 2; i < shm_size && uniform; i++) {
    if (team_shared_pes[i] - team_shared_pes[i - 1] != stride) {
      uniform = false;
    }
  }

  if (!uniform) {
    host::ROCSHMEM_TEAM_SHARED = ROCSHMEM_TEAM_INVALID;
    set_team_shared_device(ROCSHMEM_TEAM_INVALID);
    return;
  }

  TeamInfo wrt_parent(nullptr, 0, 1, shm_size);
  TeamInfo wrt_world(nullptr, pe_start, stride, shm_size);

  ROOFITeam *team_shared{nullptr};
  CHECK_HIP(hipMalloc(&team_shared, sizeof(ROOFITeam)));
  int shared_team_id = OFITransport::allocTeamId();
  new (team_shared) ROOFITeam(this, wrt_parent, wrt_world,
                               shm_size, shm_rank, shared_team_id);

  team_tracker.set_team_shared(team_shared);

  host::ROCSHMEM_TEAM_SHARED = reinterpret_cast<rocshmem_team_t>(team_shared);
  set_team_shared_device(host::ROCSHMEM_TEAM_SHARED);
#else
  host::ROCSHMEM_TEAM_SHARED = ROCSHMEM_TEAM_INVALID;
  set_team_shared_device(ROCSHMEM_TEAM_INVALID);
#endif
}

ROOFIBackend::~ROOFIBackend() {
  if (!envvar::disable_mixed_ipc)
    ipcImpl.ipcHostStop();
  ro_ofi_free_runtime();
  CHECK_HIP(hipFree(ctx_array));
}

__device__ bool ROOFIBackend::create_ctx([[maybe_unused]] int64_t options,
                                         rocshmem_ctx_t *ctx) {
  ROOFIContext *ctx_;
  auto pop_result = ctx_free_list.get()->pop_front();
  if (!pop_result.success) {
    return false;
  }
  ctx_ = pop_result.value;
  ctx->ctx_opaque = ctx_;
  return true;
}

__device__ void ROOFIBackend::destroy_ctx(rocshmem_ctx_t *ctx) {
  ctx_free_list.get()->push_back(
      static_cast<ROOFIContext *>(ctx->ctx_opaque));
}

void ROOFIBackend::create_new_team(Team *parent_team,
                                   const TeamInfo &team_info_wrt_parent,
                                   const TeamInfo &team_info_wrt_world,
                                   int num_pes, int my_pe_in_new_team,
                                   [[maybe_unused]] MPI_Comm new_team_comm,
                                   rocshmem_team_t *new_team) {
  transport_->createNewTeam(this, parent_team, team_info_wrt_parent,
                            team_info_wrt_world, num_pes, my_pe_in_new_team,
                            new_team);
}

void ROOFIBackend::team_destroy(rocshmem_team_t team) {
  ROOFITeam *team_obj{reinterpret_cast<ROOFITeam *>(team)};
  team_obj->~ROOFITeam();
  CHECK_HIP(hipFree(team_obj));
}

void ROOFIBackend::ctx_create(int64_t options, void **ctx) {
  auto *new_ctx = new ROOFIHostContext(this, options);
  *ctx = new_ctx;
}

void ROOFIBackend::ctx_destroy(Context *ctx) {
  delete reinterpret_cast<ROOFIHostContext *>(ctx);
}

int ROOFIBackend::buffer_register_symmetric([[maybe_unused]] void *addr,
                                            [[maybe_unused]] size_t length,
                                            [[maybe_unused]] void **registered_addr) {
  LOG_WARN("rocshmem_buffer_register_symmetric is not supported by the "
           "RO-OFI backend");
  return ROCSHMEM_ERROR;
}

int ROOFIBackend::buffer_unregister_symmetric([[maybe_unused]] void *addr) {
  LOG_WARN("rocshmem_buffer_unregister_symmetric is not supported by the "
           "RO-OFI backend");
  return ROCSHMEM_ERROR;
}

void ROOFIBackend::ro_ofi_free_runtime() {
  auto *bp{backend_proxy.get()};
  assert(bp);

  bp->worker_thread_exit = true;

  worker_thread.join();

  transport_->finalizeTransport();

  delete team_world_proxy_;
  delete transport_;

  auto *team_shared{static_cast<ROOFITeam *>(team_tracker.get_team_shared())};
  if (team_shared) {
    team_shared->~ROOFITeam();
    CHECK_HIP(hipFree(team_shared));
  }
}

void ROOFIBackend::ro_ofi_poll() {
  auto *bp{backend_proxy.get()};
  while (!bp->worker_thread_exit) {
    for (size_t i{0}; i < envvar::max_num_contexts; i++) {
      int16_t request_count{0};
      const int16_t max_count{64};
      bool processed_req{true};
      while (processed_req && (request_count < max_count)) {
        processed_req = queue_.process(
            i, [this](queue_element_t *elem, int qid) {
              transport_->insertRequest(elem, qid);
            });
        request_count++;
      }
    }
  }
}

void ROOFIBackend::accumulate_ctx_device_stats() {
  ROCStats tmp;
  for (size_t i = 0; i < envvar::max_num_contexts; i++) {
    CHECK_HIP(hipMemcpy(&tmp, &ctx_array[i].ctxStats, sizeof(ROCStats),
                        hipMemcpyDeviceToHost));
    globalStats.hostAccumulateStats(tmp);
  }
}

void ROOFIBackend::accumulate_default_host_ctx_stats() {
  if (default_host_ctx) {
    globalHostStats.accumulateStats(default_host_ctx->ctxHostStats);
  }
}

void ROOFIBackend::reset_backend_stats() {
  auto *bp{backend_proxy.get()};
  for (size_t i = 0; i < envvar::max_num_contexts; i++) {
    bp->profiler[i].resetStats();
  }
}

void ROOFIBackend::dump_backend_stats() {
  uint64_t total{0};
  for (int i = 0; i < NUM_STATS; i++) {
    total += globalStats.getStat(i);
  }
  if (!total) return;

  int device_id;
  CHECK_HIP(hipGetDevice(&device_id));
  int wallClockMhz;
  CHECK_HIP(hipDeviceGetAttribute(&wallClockMhz,
                                  hipDeviceAttributeWallClockRate, device_id));

  uint64_t us_wait_slot{0};
  uint64_t us_pack{0};
  uint64_t us_fence1{0};
  uint64_t us_fence2{0};
  uint64_t us_wait_host{0};

  auto *bp{backend_proxy.get()};

  for (size_t i = 0; i < envvar::max_num_contexts; i++) {
    ROStats tmp;
    CHECK_HIP(hipMemcpy(&tmp, bp->profiler + i, sizeof(ROStats),
                        hipMemcpyDeviceToHost));
    us_wait_slot += tmp.getStat(WAITING_ON_SLOT) / wallClockMhz;
    us_pack      += tmp.getStat(PACK_QUEUE)      / wallClockMhz;
    us_fence1    += tmp.getStat(THREAD_FENCE_1)  / wallClockMhz;
    us_fence2    += tmp.getStat(THREAD_FENCE_2)  / wallClockMhz;
    us_wait_host += tmp.getStat(WAITING_ON_HOST) / wallClockMhz;
  }
  if (!us_wait_slot && !us_pack && !us_fence1 && !us_fence2 && !us_wait_host)
    return;

  char buf[1024];
  int pos = 0;
  auto append = [&](const char *fmt, ...) {
    if (pos >= static_cast<int>(sizeof(buf)) - 1) return;
    va_list args;
    va_start(args, fmt);
    int n = vsnprintf(buf + pos, sizeof(buf) - pos, fmt, args);
    va_end(args);
    if (n > 0) pos += n;
  };

  auto pstat = [&](const char *name, uint64_t cycles) {
    double us = static_cast<double>(cycles) / total;
    if (us != 0.0) append("  %-30s %.2f us\n", name, us);
  };

  append("RO-OFI PROXY STATS\n");
  pstat("Wait_On_Slot", us_wait_slot);
  pstat("Pack_Queue",   us_pack);
  pstat("Fence_1",      us_fence1);
  pstat("Fence_2",      us_fence2);
  pstat("Wait_Host",    us_wait_host);

  LOG_INFO("%s", buf);
}

void ROOFIBackend::global_exit(int status) {
  transport_->global_exit(status);
}

}  // namespace rocshmem
