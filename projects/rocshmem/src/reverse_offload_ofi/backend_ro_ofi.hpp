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

#ifndef LIBRARY_SRC_REVERSE_OFFLOAD_OFI_BACKEND_RO_OFI_HPP_
#define LIBRARY_SRC_REVERSE_OFFLOAD_OFI_BACKEND_RO_OFI_HPP_

#include <memory>
#include <thread>

#include "backend_bc.hpp"
#include "bootstrap/bootstrap.hpp"
#include "containers/free_list_impl.hpp"
#include "hdp_proxy.hpp"
#include "memory/hip_allocator.hpp"
#include "reverse_offload/backend_proxy.hpp"
#include "reverse_offload/block_handle.hpp"
#include "reverse_offload/context_proxy.hpp"
#include "reverse_offload/profiler.hpp"
#include "reverse_offload/queue.hpp"
#include "ofi_transport.hpp"
#include "ro_ofi_team_proxy.hpp"
#include "context_ro_ofi_proxy.hpp"

namespace rocshmem {

class ROOFIHostContext;
class ROOFIContext;

class ROOFIBackend : public Backend {
  using RetBufferProxyT = DeviceProxy<uint64_t>;
  using StatusProxyT = DeviceProxy<char>;

  friend class ROOFIHostContext;

 public:
  explicit ROOFIBackend(MPI_Comm comm);

  explicit ROOFIBackend(TcpBootstrap *bootstrap);

  virtual ~ROOFIBackend();

  static int backend_can_run();

  void global_exit(int status) override;

  void create_new_team(Team *parent_team,
                       const TeamInfo &team_info_wrt_parent,
                       const TeamInfo &team_info_wrt_world, int num_pes,
                       int my_pe_in_new_team, MPI_Comm new_team_comm,
                       rocshmem_team_t *new_team) override;

  void team_destroy(rocshmem_team_t team) override;

  __device__ bool create_ctx(int64_t options, rocshmem_ctx_t *ctx);

  __device__ void destroy_ctx(rocshmem_ctx_t *ctx);

  void ctx_create(int64_t options, void **ctx) override;

  void ctx_destroy(Context *ctx) override;

  int buffer_register_symmetric(void *addr, size_t length,
                                void **registered_addr) override;

  int buffer_unregister_symmetric(void *addr) override;

  void ro_ofi_free_runtime();

  void symm_allgather(void *inout, size_t bytes_per_pe) {
    Backend::symm_allgather(inout, bytes_per_pe);
  }

  BackendProxy backend_proxy{};

  BlockHandleProxy block_handle_proxy_;

  DefaultBlockHandleProxy default_block_handle_proxy_;

  Queue queue_;

 protected:
  void accumulate_ctx_device_stats() override;
  void accumulate_default_host_ctx_stats() override;
  void dump_backend_stats() override;
  void reset_backend_stats() override;

  void ro_ofi_poll();

  void setup_ctxs();

  void setup_default_ctx_buffers();

  void setup_team_shared();

  void initIPC();

  OFITransport *transport_{nullptr};

  ROOFITeamProxy *team_world_proxy_{nullptr};

  std::thread worker_thread{};

  std::unique_ptr<ROOFIHostContext> default_host_ctx{nullptr};

 private:
  void init_common();

  HdpProxy hdp_proxy_{};

  ProfilerProxy profiler_proxy_;

  DefaultROOFIContextProxy default_context_proxy_;

  ROOFIContext *ctx_array{nullptr};

  FreeListProxy<ROOFIContext *> ctx_free_list{};

  AtomicWFQueueProxy<volatile char *> default_ctx_status_{};

  AtomicWFQueueProxy<uint64_t *> default_ctx_g_ret_buffer_{};

  AtomicWFQueueProxy<uint64_t *> default_ctx_atomic_ret_buffer_{};

  int max_wg_size_{};

  int wf_size_{};

  size_t queue_size_{512};

  HIPAllocator ret_buffer_alloc_{};
  RetBufferProxyT g_ret_buffer_;
  RetBufferProxyT g_ret_buffer_default_ctx_;

  RetBufferProxyT atomic_ret_buffer_;
  RetBufferProxyT atomic_ret_buffer_default_ctx_;

  HIPAllocatorFinegrained status_alloc_{};
  StatusProxyT status_;
  StatusProxyT status_default_ctx_;
};

}  // namespace rocshmem

#endif  // LIBRARY_SRC_REVERSE_OFFLOAD_OFI_BACKEND_RO_OFI_HPP_
