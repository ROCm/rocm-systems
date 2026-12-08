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

#ifndef LIBRARY_SRC_REVERSE_OFFLOAD_OFI_OFI_TRANSPORT_HPP_
#define LIBRARY_SRC_REVERSE_OFFLOAD_OFI_OFI_TRANSPORT_HPP_

#include <atomic>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_rma.h>
#include <rdma/fi_tagged.h>
#include <rdma/fi_atomic.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_eq.h>
#include <rdma/fi_errno.h>

#include "reverse_offload/backend_proxy.hpp"
#include "reverse_offload/commands_types.hpp"
#include "reverse_offload/queue.hpp"
#include "reverse_offload/queue_proxy.hpp"
#include "ro_ofi_team.hpp"

namespace rocshmem {

class Backend;
class Team;
struct TeamInfo;

class OFITransport {
 public:
  explicit OFITransport(Backend* backend, Queue* queue);

  ~OFITransport();

  void initTransport(int num_queues, BackendProxy* proxy,
                     void* heap_base, size_t heap_size);

  void finalizeTransport();

  void insertRequest(const queue_element_t* element, int queue_id);

  void createNewTeam(Backend* backend_handle, Team* parent_team,
                     const TeamInfo& team_info_wrt_parent,
                     const TeamInfo& team_info_wrt_world,
                     int num_pes, int my_pe_in_new_team,
                     rocshmem_team_t* new_team);

  void global_exit(int status);

  int getMyPe() const { return my_pe_; }
  int getNumPes() const { return num_pes_; }

  static int allocTeamId() { return next_team_id_.fetch_add(1); }

 private:
  /* fi_context MUST be the first member; libfabric in FI_CONTEXT mode casts
   * the op_context pointer back to fi_context. */
  struct OFIRequest {
    struct fi_context ctx;
    int ctx_id{-1};
    bool is_blocking{false};
    volatile char* status{nullptr};
  };

  void threadProgressEngine();
  /* Returns false when fi_write/fi_read returns EAGAIN (needs retry). */
  bool processElement(const queue_element_t& elem, int queue_id);

  /* Returns false on EAGAIN; caller must retry after pollCompletions. */
  bool putMem(void* dst, void* src, int size, int pe, int ctx_id,
              volatile char* status, bool blocking);
  bool getMem(void* dst, void* src, int size, int pe, int ctx_id,
              volatile char* status, bool blocking);
  void amoFOP(void* dst, void* result, void* val, int pe, int ctx_id,
              volatile char* status, ROCSHMEM_OP op, ro_net_types type);
  void amoFCAS(void* dst, void* result, void* val, void* cond, int pe,
               int ctx_id, volatile char* status, ro_net_types type);

  void barrierImpl(ROOFITeam* team);

  void barrier(int ctx_id, volatile char* status, bool do_quiet,
               ROOFITeam* team);
  void team_reduction(void* dst, void* src, int count, int ctx_id,
                      ROOFITeam* team, ROCSHMEM_OP op, ro_net_types type,
                      volatile char* status);
  void team_reduce_scatter(void* dst, void* src, int nreduce, int ctx_id,
                           ROOFITeam* team, ROCSHMEM_OP op, ro_net_types type,
                           volatile char* status);
  void team_broadcast(void* dst, void* src, int size, int ctx_id,
                      ROOFITeam* team, int pe_root, volatile char* status);
  void alltoall(void* dst, void* src, int size, int ctx_id, ROOFITeam* team,
                ro_net_types type, volatile char* status);
  void fcollect(void* dst, void* src, int size, int ctx_id, ROOFITeam* team,
                ro_net_types type, volatile char* status);
  void quiet(int ctx_id, volatile char* status);

  void pollCompletions();
  void pollUntilDone(int* pending);
  void notifyWaitingQuiet(int ctx_id);

  uint64_t remoteAddr(int pe, const void* local_ptr) const;
  void* localDesc() const;

  struct fid_mr* registerLocalMR(void* buf, size_t len, uint64_t access);

  static fi_datatype convertDatatype(ro_net_types type);
  static fi_op convertOp(ROCSHMEM_OP op);
  static size_t datatypeSize(ro_net_types type);

  static void applyOp(void* dst, const void* src, int count,
                      ROCSHMEM_OP op, ro_net_types type);

  OFIRequest* allocRequest();

  struct fid_fabric* fabric_{nullptr};
  struct fid_domain* domain_{nullptr};
  struct fid_av*     av_{nullptr};
  struct fid_cq*     cq_{nullptr};
  struct fid_ep*     ep_{nullptr};
  struct fid_mr*     heap_mr_{nullptr};

  int my_pe_{-1};
  int num_pes_{-1};
  void* local_heap_base_{nullptr};
  bool  needs_local_mr_{false};

  std::vector<fi_addr_t> peer_addrs_;
  std::vector<uint64_t>  peer_keys_;
  std::vector<uint64_t>  peer_bases_;

  std::vector<int>                       outstanding_;
  std::vector<std::vector<volatile char*>> waiting_quiet_;

  std::queue<std::pair<queue_element_t, int>> pending_q_;
  std::mutex pending_mutex_;

  static constexpr size_t REQ_POOL_SIZE = 4096;
  std::vector<OFIRequest> req_pool_;
  std::atomic<size_t> req_pool_next_{0};

  std::atomic<uint64_t> next_local_key_{1};

  Queue*        queue_{nullptr};
  Backend*      backend_{nullptr};
  BackendProxy* backend_proxy_{nullptr};

  std::atomic<bool> transport_up_{false};
  std::thread       progress_thread_;

  static std::atomic<int> next_team_id_;

  /* Tag layout — all bits within mem_tag_format = 0xaaaa... (only ODD positions):
   *  bits 57,59,61,63 : op type   (barrier/gather/bcast/rs)
   *  bits 43-55       : team_id   (7 odd bits → up to 127 teams)
   *  bits 21-39       : peer2     (10 odd bits for second rank field)
   *  bits 1-19        : peer1/step (10 odd bits for first rank or step level) */
  static constexpr uint64_t OFI_BARRIER_TAG  = 1ULL << 57;
  static constexpr uint64_t OFI_GATHER_TAG   = 1ULL << 59;
  static constexpr uint64_t OFI_BCAST_TAG    = 1ULL << 61;
  static constexpr uint64_t OFI_RS_TAG       = 1ULL << 63;
};

}  // namespace rocshmem

#endif  // LIBRARY_SRC_REVERSE_OFFLOAD_OFI_OFI_TRANSPORT_HPP_
