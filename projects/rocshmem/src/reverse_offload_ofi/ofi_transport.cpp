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

#include "ofi_transport.hpp"

#include <cassert>
#include <cstring>
#include <sched.h>
#include <vector>

#include <hip/hip_runtime.h>
#include <hsa/hsa_ext_amd.h>

#include "backend_bc.hpp"
#include "log.hpp"
#include "util.hpp"

namespace rocshmem {

std::atomic<int> OFITransport::next_team_id_{1};

/* Spread a small integer value v (up to 10 bits) into the user-available ODD
 * bit positions of a 64-bit OFI tag, starting at odd bit position start_odd.
 * The OFI spec requires all tag bits to lie within mem_tag_format (which is
 * 0xaaaaaaaaaaaaaaaa on IB/TCP providers — only odd positions 1,3,5,...,63).
 * bit j of v → bit (start_odd + 2*j) of the result. */
static uint64_t odd_bits(uint32_t v, int start_odd) {
  uint64_t r = 0;
  for (int j = 0; j < 10; j++) {
    int bit = start_odd + 2 * j;
    if (bit >= 64) break;
    if (v & (1u << j)) r |= (1ULL << bit);
  }
  return r;
}

#define OFI_CHECK(call)                                                        \
  do {                                                                         \
    int _ret = (call);                                                         \
    if (_ret != 0) {                                                           \
      LOG_ERROR_ABORT("OFI call failed (%s:%d): %s",                          \
                      __FILE__, __LINE__, fi_strerror(-_ret));                 \
    }                                                                          \
  } while (0)

/* For data-path posting calls (fi_write, fi_read, fi_tsend, fi_trecv, etc.)
 * that can return -FI_EAGAIN when the provider's TX/RX queue is temporarily
 * full or a connection is being established (verbs;ofi_rxm). Progress the CQ
 * while spinning to let the provider make forward progress. */
#define OFI_POST(call)                                                         \
  do {                                                                         \
    int _post_ret = 0;                                                         \
    struct fi_cq_entry _cqe[8];                                                \
    while ((_post_ret = (call)) == -FI_EAGAIN) {                               \
      fi_cq_read(cq_, _cqe, 8);                                                \
      sched_yield();                                                            \
    }                                                                          \
    if (_post_ret != 0)                                                        \
      LOG_ERROR_ABORT("OFI post failed (%s:%d): %s",                          \
                      __FILE__, __LINE__, fi_strerror(-_post_ret));            \
  } while (0)

OFITransport::OFITransport(Backend* backend, Queue* queue)
    : queue_(queue), backend_(backend) {}

OFITransport::~OFITransport() {}

void OFITransport::initTransport(int num_queues, BackendProxy* proxy,
                                  void* heap_base, size_t heap_size) {
  backend_proxy_   = proxy;
  local_heap_base_ = heap_base;

  my_pe_   = backend_->getMyPE();
  num_pes_ = backend_->getNumPEs();

  /* ---- query provider ---- */
  struct fi_info* hints = fi_allocinfo();
  hints->caps          = FI_RMA | FI_TAGGED | FI_ATOMIC | FI_HMEM;
  hints->ep_attr->type = FI_EP_RDM;
  hints->domain_attr->mr_mode =
      FI_MR_LOCAL | FI_MR_VIRT_ADDR | FI_MR_ALLOCATED | FI_MR_PROV_KEY;
  /* FI_PROGRESS_AUTO: provider runs a background thread to advance connection
   * setup and completions without requiring explicit fi_cq_read calls.
   * Needed for verbs;ofi_rxm where lazy connections are established
   * asynchronously via rdma_cm. */
  hints->domain_attr->control_progress = FI_PROGRESS_AUTO;
  hints->domain_attr->data_progress    = FI_PROGRESS_AUTO;
  hints->tx_attr->op_flags = FI_COMPLETION;
  hints->rx_attr->op_flags = FI_COMPLETION;

  struct fi_info* info = nullptr;
  int fi_ret = fi_getinfo(FI_VERSION(1, 14), nullptr, nullptr, 0, hints, &info);
  if (fi_ret != 0) {
    /* Retry without FI_HMEM if provider doesn't support it */
    hints->caps &= ~FI_HMEM;
    OFI_CHECK(fi_getinfo(FI_VERSION(1, 14), nullptr, nullptr, 0, hints, &info));
  }
  fi_freeinfo(hints);

  needs_local_mr_ = (info->domain_attr->mr_mode & FI_MR_LOCAL) != 0;
  bool hmem_supported = (info->caps & FI_HMEM) != 0;

  /* ---- open objects ---- */
  OFI_CHECK(fi_fabric(info->fabric_attr, &fabric_, nullptr));
  OFI_CHECK(fi_domain(fabric_, info, &domain_, nullptr));

  struct fi_av_attr av_attr{};
  av_attr.type = FI_AV_MAP;
  OFI_CHECK(fi_av_open(domain_, &av_attr, &av_, nullptr));

  struct fi_cq_attr cq_attr{};
  cq_attr.format   = FI_CQ_FORMAT_CONTEXT;
  cq_attr.wait_obj = FI_WAIT_NONE;
  cq_attr.size     = 65536;
  OFI_CHECK(fi_cq_open(domain_, &cq_attr, &cq_, nullptr));

  OFI_CHECK(fi_endpoint(domain_, info, &ep_, nullptr));

  /* fi_setopt must be called on the endpoint fid after fi_endpoint() */
  if (hmem_supported) {
    /* Prefer direct GPU P2P RDMA but fall back to staging through host memory
     * if the HCA/driver does not support peer-to-peer with this GPU. */
    int p2p_opt = FI_HMEM_P2P_PREFERRED;
    fi_setopt(&ep_->fid, FI_OPT_ENDPOINT, FI_OPT_FI_HMEM_P2P,
              &p2p_opt, sizeof(p2p_opt));
  }

  OFI_CHECK(fi_ep_bind(ep_, &av_->fid, 0));
  OFI_CHECK(fi_ep_bind(ep_, &cq_->fid, FI_SEND | FI_RECV));
  OFI_CHECK(fi_enable(ep_));

  /* ---- register symmetric heap ---- */
  int hip_dev = 0;
  (void)hipGetDevice(&hip_dev);

  bool used_regattr = false;

  /* Attempt 1: dmabuf path.
   * Required on systems where ibv_reg_mr on GPU virtual addresses fails.
   * Export a dma-buf fd for the allocation, then register via FI_MR_DMABUF. */
  {
    int      dmabuf_fd     = -1;
    uint64_t dmabuf_offset = 0;
    hsa_status_t hsa_ret = hsa_amd_portable_export_dmabuf(
        heap_base, heap_size, &dmabuf_fd, &dmabuf_offset);

    if (hsa_ret == HSA_STATUS_SUCCESS) {
      struct fi_mr_dmabuf dmabuf_info{};
      dmabuf_info.fd        = dmabuf_fd;
      dmabuf_info.offset    = dmabuf_offset;
      dmabuf_info.len       = heap_size;
      dmabuf_info.base_addr = heap_base;

      struct fi_mr_attr mr_attr{};
      mr_attr.dmabuf        = &dmabuf_info;
      mr_attr.iov_count     = 1;
      mr_attr.access        = FI_READ | FI_WRITE | FI_REMOTE_READ | FI_REMOTE_WRITE;
      mr_attr.offset        = 0;
      mr_attr.requested_key = 0;
      mr_attr.context       = nullptr;
      mr_attr.auth_key_size = 0;
      mr_attr.iface         = FI_HMEM_ROCR;
      mr_attr.device.rocr   = hip_dev;

      if (fi_mr_regattr(domain_, &mr_attr, FI_MR_DMABUF, &heap_mr_) == 0) {
        used_regattr = true;
      } else {
        heap_mr_ = nullptr;
      }
      /* The dmabuf fd is not needed after MR registration */
      hsa_amd_portable_close_dmabuf(dmabuf_fd);
    }
  }

  /* Attempt 2: FI_HMEM_ROCR iov path */
  if (heap_mr_ == nullptr) {
    struct iovec heap_iov;
    heap_iov.iov_base = heap_base;
    heap_iov.iov_len  = heap_size;

    struct fi_mr_attr mr_attr{};
    mr_attr.mr_iov        = &heap_iov;
    mr_attr.iov_count     = 1;
    mr_attr.access        = FI_READ | FI_WRITE | FI_REMOTE_READ | FI_REMOTE_WRITE;
    mr_attr.offset        = 0;
    mr_attr.requested_key = 0;
    mr_attr.context       = nullptr;
    mr_attr.auth_key_size = 0;
    mr_attr.iface         = FI_HMEM_ROCR;
    mr_attr.device.rocr   = hip_dev;

    if (fi_mr_regattr(domain_, &mr_attr, 0, &heap_mr_) == 0) {
      used_regattr = true;
    } else {
      heap_mr_ = nullptr;
    }
  }

  /* Attempt 3: plain fi_mr_reg fallback */
  if (heap_mr_ == nullptr) {
    fprintf(stderr, "[OFI PE%d] WARNING: falling back to plain fi_mr_reg for GPU heap"
            " — RDMA to GPU memory may not work\n", my_pe_);
    OFI_CHECK(fi_mr_reg(domain_, heap_base, heap_size,
                        FI_READ | FI_WRITE | FI_REMOTE_READ | FI_REMOTE_WRITE,
                        0, 0, 0, &heap_mr_, nullptr));
  } else {
    fprintf(stderr, "[OFI PE%d] heap MR registered via %s path, key=0x%lx\n",
            my_pe_, used_regattr ? "HMEM/dmabuf" : "plain",
            (unsigned long)fi_mr_key(heap_mr_));
  }

  /* fi_mr_bind is only needed with FI_MR_ENDPOINT mode; ignore if unsupported */
  int bind_ret = fi_mr_bind(heap_mr_, &ep_->fid, 0);
  if (bind_ret != 0 && bind_ret != -FI_ENOSYS && bind_ret != -FI_EOPNOTSUPP) {
    LOG_ERROR_ABORT("fi_mr_bind failed: %s", fi_strerror(-bind_ret));
  }
  /* fi_mr_enable is needed after fi_mr_regattr on some providers;
   * providers that don't support it return ENOSYS which we ignore. */
  if (used_regattr) {
    int en_ret = fi_mr_enable(heap_mr_);
    if (en_ret != 0 && en_ret != -FI_ENOSYS && en_ret != -FI_EOPNOTSUPP) {
      LOG_ERROR_ABORT("fi_mr_enable failed: %s", fi_strerror(-en_ret));
    }
  }

  /* ---- exchange endpoint addresses ---- */
  size_t addrlen = 0;
  fi_getname(&ep_->fid, nullptr, &addrlen);

  struct PeAddrBuf {
    uint8_t addr[256];
  };
  std::vector<PeAddrBuf> all_addrs(num_pes_);
  PeAddrBuf my_addr{};
  OFI_CHECK(fi_getname(&ep_->fid, my_addr.addr, &addrlen));
  memcpy(&all_addrs[my_pe_], &my_addr, sizeof(my_addr));

  backend_->symm_allgather(all_addrs.data(), sizeof(PeAddrBuf));

  peer_addrs_.resize(num_pes_, FI_ADDR_UNSPEC);
  for (int i = 0; i < num_pes_; i++) {
    ssize_t inserted = fi_av_insert(av_, all_addrs[i].addr, 1,
                                    &peer_addrs_[i], 0, nullptr);
    if (inserted != 1) {
      LOG_ERROR_ABORT("fi_av_insert failed for PE %d", i);
    }
  }

  /* ---- exchange MR keys and heap base addresses ---- */
  struct PeInfo {
    uint64_t mr_key;
    uint64_t heap_base;
  };
  std::vector<PeInfo> all_info(num_pes_);
  all_info[my_pe_] = {fi_mr_key(heap_mr_),
                      reinterpret_cast<uint64_t>(heap_base)};

  backend_->symm_allgather(all_info.data(), sizeof(PeInfo));

  peer_keys_.resize(num_pes_);
  peer_bases_.resize(num_pes_);
  for (int i = 0; i < num_pes_; i++) {
    peer_keys_[i]  = all_info[i].mr_key;
    peer_bases_[i] = all_info[i].heap_base;
  }

  fi_freeinfo(info);

  /* ---- initialize per-context tracking ---- */
  /* +1 for the host context's dedicated slot at index num_queues
   * (ROOFIHostContext sets ctx_id_ = max_num_contexts). */
  outstanding_.resize(num_queues + 1, 0);
  waiting_quiet_.resize(num_queues + 1);

  req_pool_.resize(REQ_POOL_SIZE);

  /* ---- warmup: force RMA connections to all peers before first op ----
   * verbs;ofi_rxm lazily connects RC QPs on first operation. fi_write to a
   * new peer spins on EAGAIN until the QP is established, but the QP setup
   * requires both sides to call fi_cq_read simultaneously. OFI_POST blocks
   * per-call, causing a deadlock when both PEs do the warmup concurrently.
   *
   * Fix: post all fi_writes in a non-blocking round-robin retry loop so we
   * keep draining our own CQ while retrying. Both PEs participate because
   * init is lockstep (symm_allgather), so both endpoints are ready. */
  if (num_pes_ > 1) {
    void* heap_desc = needs_local_mr_ ? fi_mr_desc(heap_mr_) : nullptr;
    std::vector<OFIRequest*> wreqs(num_pes_, nullptr);
    std::vector<bool> posted(num_pes_, false);
    int total = 0;

    for (int i = 0; i < num_pes_; i++) {
      if (i == my_pe_) { posted[i] = true; continue; }
      OFIRequest* req = allocRequest();
      req->ctx_id = -1; req->is_blocking = false; req->status = nullptr;
      wreqs[i] = req;
    }

    /* Round-robin retry: attempt each peer's fi_write, drain CQ each pass */
    struct fi_cq_entry _cqe[8];
    bool all_posted = false;
    while (!all_posted) {
      all_posted = true;
      for (int i = 0; i < num_pes_; i++) {
        if (posted[i]) continue;
        int ret = fi_write(ep_, local_heap_base_, 1, heap_desc,
                           peer_addrs_[i], peer_bases_[i],
                           peer_keys_[i], &wreqs[i]->ctx);
        if (ret == 0) {
          posted[i] = true;
          total++;
        } else if (ret == -FI_EAGAIN) {
          all_posted = false;
        } else {
          LOG_ERROR_ABORT("warmup fi_write to PE %d failed: %s", i, fi_strerror(-ret));
        }
      }
      fi_cq_read(cq_, _cqe, 8);
    }
    pollUntilDone(&total);
    /* Brief settle: allow rxm/FI_PROGRESS_AUTO to finalize HMEM state */
    usleep(50000);  /* 50ms */
  }

  transport_up_ = true;
  progress_thread_ = std::thread(&OFITransport::threadProgressEngine, this);
  while (!transport_up_) {
  }
}

void OFITransport::finalizeTransport() {
  progress_thread_.join();
  if (heap_mr_) fi_close(&heap_mr_->fid);
  if (ep_)      fi_close(&ep_->fid);
  if (cq_)      fi_close(&cq_->fid);
  if (av_)      fi_close(&av_->fid);
  if (domain_)  fi_close(&domain_->fid);
  if (fabric_)  fi_close(&fabric_->fid);
}

void OFITransport::insertRequest(const queue_element_t* element, int queue_id) {
  std::unique_lock<std::mutex> lk(pending_mutex_);
  pending_q_.push({*element, queue_id});
}

void OFITransport::threadProgressEngine() {
  auto* bp = backend_proxy_->get();

  while (!bp->worker_thread_exit) {
    queue_element_t elem{};
    int qid = -1;
    bool have_pending = false;
    {
      std::unique_lock<std::mutex> lk(pending_mutex_);
      if (!pending_q_.empty()) {
        auto [e, q] = pending_q_.front();
        pending_q_.pop();
        elem = e; qid = q; have_pending = true;
      }
    }

    if (have_pending) {
      if (!processElement(elem, qid)) {
        /* fi_write/fi_read returned EAGAIN: re-queue for retry after progress */
        std::unique_lock<std::mutex> lk(pending_mutex_);
        pending_q_.push({elem, qid});
      }
    }

    /* Always drain CQ each iteration — mirrors OMPI btl_ofi_component_progress:
     * one fi_cq_read per loop pass, never spin on EAGAIN inside a provider call. */
    pollCompletions();
  }

  transport_up_ = false;
}

bool OFITransport::processElement(const queue_element_t& elem, int queue_id) {
  ROOFITeam* team = elem.team_comm
      ? reinterpret_cast<ROOFITeam*>(elem.team_comm)
      : nullptr;

  switch (elem.type) {
    case RO_NET_PUT:
      if (!putMem(elem.dst, elem.src, (int)elem.ol1.size, elem.PE,
                  queue_id, elem.status, true))
        return false;
      break;
    case RO_NET_P: {
      /* scalar value packed into src pointer field — copy to temp */
      void* tmp = malloc(elem.ol1.size);
      memcpy(tmp, &elem.src, elem.ol1.size);
      bool ok = putMem(elem.dst, tmp, (int)elem.ol1.size, elem.PE,
                       queue_id, elem.status, true);
      free(tmp);
      if (!ok) return false;
      break;
    }
    case RO_NET_GET:
      if (!getMem(elem.dst, elem.src, (int)elem.ol1.size, elem.PE,
                  queue_id, elem.status, true))
        return false;
      break;
    case RO_NET_PUT_NBI:
      if (!putMem(elem.dst, elem.src, (int)elem.ol1.size, elem.PE,
                  queue_id, elem.status, false))
        return false;
      break;
    case RO_NET_GET_NBI:
      if (!getMem(elem.dst, elem.src, (int)elem.ol1.size, elem.PE,
                  queue_id, elem.status, false))
        return false;
      break;
    case RO_NET_AMO_FOP:
      amoFOP(elem.dst, elem.src,
             const_cast<unsigned long long*>(&elem.ol1.atomic_value),
             elem.PE, queue_id, elem.status,
             static_cast<ROCSHMEM_OP>(elem.op),
             static_cast<ro_net_types>(elem.datatype));
      break;
    case RO_NET_AMO_FCAS:
      amoFCAS(elem.dst, elem.src,
              const_cast<unsigned long long*>(&elem.ol1.atomic_value),
              const_cast<unsigned long long*>(&elem.ol2.atomic_cond),
              elem.PE, queue_id, elem.status,
              static_cast<ro_net_types>(elem.datatype));
      break;
    case RO_NET_TEAM_REDUCE:
      team_reduction(elem.dst, elem.src, (int)elem.ol1.size, queue_id,
                     team, static_cast<ROCSHMEM_OP>(elem.op),
                     static_cast<ro_net_types>(elem.datatype), elem.status);
      break;
    case RO_NET_TEAM_REDUCE_SCATTER:
      team_reduce_scatter(elem.dst, elem.src, (int)elem.ol1.size, queue_id,
                          team, static_cast<ROCSHMEM_OP>(elem.op),
                          static_cast<ro_net_types>(elem.datatype), elem.status);
      break;
    case RO_NET_TEAM_BROADCAST:
      team_broadcast(elem.dst, elem.src, (int)elem.ol1.size, queue_id,
                     team, elem.PE_root, elem.status);
      break;
    case RO_NET_ALLTOALL:
      alltoall(elem.dst, elem.src, (int)elem.ol1.size, queue_id,
               team, static_cast<ro_net_types>(elem.datatype), elem.status);
      break;
    case RO_NET_FCOLLECT:
      fcollect(elem.dst, elem.src, (int)elem.ol1.size, queue_id,
               team, static_cast<ro_net_types>(elem.datatype), elem.status);
      break;
    case RO_NET_BARRIER:
      barrier(queue_id, elem.status, true, team);
      break;
    case RO_NET_SYNC:
      barrier(queue_id, elem.status, false, team);
      break;
    case RO_NET_FENCE:
    case RO_NET_QUIET:
    case RO_NET_FINALIZE:
      quiet(queue_id, elem.status);
      break;
    default:
      LOG_ERROR_ABORT("OFI transport: invalid GPU command %d", (int)elem.type);
  }
  return true;
}

bool OFITransport::putMem(void* dst, void* src, int size, int pe,
                           int ctx_id, volatile char* status, bool blocking) {
  queue_->flush_hdp();

  void* desc = needs_local_mr_ ? fi_mr_desc(heap_mr_) : nullptr;
  uint64_t raddr = remoteAddr(pe, dst);

  OFIRequest* req = allocRequest();
  req->ctx_id = ctx_id;
  req->is_blocking = blocking;
  req->status = status;

  int ret = fi_write(ep_, src, (size_t)size, desc, peer_addrs_[pe],
                     raddr, peer_keys_[pe], &req->ctx);
  if (ret == -FI_EAGAIN) {
    /* Reclaim the request slot and signal the caller to retry after progress. */
    req_pool_next_.fetch_sub(1);
    return false;
  }
  OFI_CHECK(ret);
  outstanding_[ctx_id]++;
  return true;
}

bool OFITransport::getMem(void* dst, void* src, int size, int pe,
                           int ctx_id, volatile char* status, bool blocking) {
  void* desc = needs_local_mr_ ? fi_mr_desc(heap_mr_) : nullptr;
  uint64_t raddr = remoteAddr(pe, src);

  OFIRequest* req = allocRequest();
  req->ctx_id = ctx_id;
  req->is_blocking = blocking;
  req->status = status;

  int ret = fi_read(ep_, dst, (size_t)size, desc, peer_addrs_[pe],
                    raddr, peer_keys_[pe], &req->ctx);
  if (ret == -FI_EAGAIN) {
    req_pool_next_.fetch_sub(1);
    return false;
  }
  OFI_CHECK(ret);
  outstanding_[ctx_id]++;
  return true;
}

void OFITransport::amoFOP(void* dst, void* result, void* val, int pe,
                           [[maybe_unused]] int ctx_id, volatile char* status,
                           ROCSHMEM_OP op, ro_net_types type) {
  queue_->flush_hdp();

  OFIRequest* req    = allocRequest();
  req->ctx_id        = -1;  // sync: not counted in outstanding_
  req->is_blocking   = false;
  req->status        = nullptr;

  void* heap_desc = needs_local_mr_ ? fi_mr_desc(heap_mr_) : nullptr;
  uint64_t raddr = remoteAddr(pe, dst);

  /* result and val may point into heap, so heap_desc covers them */
  int pending = 1;
  OFI_POST(fi_fetch_atomic(ep_, val, 1, heap_desc,
                            result, heap_desc,
                            peer_addrs_[pe], raddr, peer_keys_[pe],
                            convertDatatype(type), convertOp(op),
                            &req->ctx));
  pollUntilDone(&pending);

  queue_->notify(status);
  queue_->sfence_flush_hdp();
}

void OFITransport::amoFCAS(void* dst, void* result, void* val, void* cond,
                            int pe, [[maybe_unused]] int ctx_id,
                            volatile char* status, ro_net_types type) {
  queue_->flush_hdp();

  OFIRequest* req    = allocRequest();
  req->ctx_id        = -1;
  req->is_blocking   = false;
  req->status        = nullptr;

  void* heap_desc = needs_local_mr_ ? fi_mr_desc(heap_mr_) : nullptr;
  uint64_t raddr = remoteAddr(pe, dst);

  int pending = 1;
  OFI_POST(fi_compare_atomic(ep_, val, 1, heap_desc,
                              cond, heap_desc,
                              result, heap_desc,
                              peer_addrs_[pe], raddr, peer_keys_[pe],
                              convertDatatype(type), FI_CSWAP,
                              &req->ctx));
  pollUntilDone(&pending);

  queue_->notify(status);
  queue_->sfence_flush_hdp();
}

/* Synchronous dissemination barrier — no GPU notification */
void OFITransport::barrierImpl(ROOFITeam* team) {
  int team_size = team ? team->num_pes  : num_pes_;
  int my_rank   = team ? team->my_pe    : my_pe_;
  int team_id   = team ? team->team_id_ : 0;

  /* Use heap-allocated buffers — stack memory may not be pinnable for RDMA */
  char* send_buf = static_cast<char*>(malloc(1));
  char* recv_buf = static_cast<char*>(malloc(1));
  *send_buf = 0; *recv_buf = 0;

  struct fid_mr* s_mr = registerLocalMR(send_buf, 1, FI_SEND);
  struct fid_mr* r_mr = registerLocalMR(recv_buf, 1, FI_RECV);

  void* sdesc = s_mr ? fi_mr_desc(s_mr) : nullptr;
  void* rdesc = r_mr ? fi_mr_desc(r_mr) : nullptr;

  for (int d = 1; d < team_size; d <<= 1) {
    int send_rank  = (my_rank + d) % team_size;
    int recv_rank  = ((my_rank - d) + team_size) % team_size;
    int world_send = team ? team->get_pe_in_world(send_rank) : send_rank;
    int world_recv = team ? team->get_pe_in_world(recv_rank) : recv_rank;

    /* Encode step level (ctz of d = 0,1,2,...) in bits 1-19; team in bits 43-55 */
    uint64_t tag = OFI_BARRIER_TAG
                 | odd_bits((uint32_t)team_id, 43)
                 | odd_bits((uint32_t)__builtin_ctz(d), 1);

    OFIRequest* sreq = allocRequest();
    OFIRequest* rreq = allocRequest();
    sreq->ctx_id = rreq->ctx_id = -1;
    sreq->is_blocking = rreq->is_blocking = false;
    sreq->status = rreq->status = nullptr;

    int pending = 2;
    {
      struct fi_cq_entry _cqe[8];
      int _ret = 0;
      while ((_ret = fi_trecv(ep_, recv_buf, 1, rdesc,
                               peer_addrs_[world_recv], tag, 0, &rreq->ctx)) == -FI_EAGAIN) {
        fi_cq_read(cq_, _cqe, 8);
        sched_yield();
      }
      if (_ret != 0)
        LOG_ERROR_ABORT("fi_trecv failed: %s", fi_strerror(-_ret));
    }
    {
      struct fi_cq_entry _cqe[8];
      int _ret = 0;
      while ((_ret = fi_tsend(ep_, send_buf, 1, sdesc,
                               peer_addrs_[world_send], tag, &sreq->ctx)) == -FI_EAGAIN) {
        fi_cq_read(cq_, _cqe, 8);
        sched_yield();
      }
      if (_ret != 0)
        LOG_ERROR_ABORT("fi_tsend failed: %s", fi_strerror(-_ret));
    }
    pollUntilDone(&pending);
  }

  if (s_mr) fi_close(&s_mr->fid);
  if (r_mr) fi_close(&r_mr->fid);
  free(send_buf);
  free(recv_buf);
}

void OFITransport::barrier(int ctx_id, volatile char* status, bool do_quiet,
                            ROOFITeam* team) {
  barrierImpl(team);
  if (do_quiet) {
    quiet(ctx_id, status);
  } else {
    if (status) {
      queue_->notify(status);
      queue_->sfence_flush_hdp();
    }
  }
}

void OFITransport::team_reduction(void* dst, void* src, int count, int ctx_id,
                                   ROOFITeam* team, ROCSHMEM_OP op,
                                   ro_net_types type, volatile char* status) {
  int team_size = team ? team->num_pes  : num_pes_;
  int my_rank   = team ? team->my_pe    : my_pe_;
  int team_id   = team ? team->team_id_ : 0;
  int root      = 0;

  size_t type_sz  = datatypeSize(type);
  size_t buf_size = (size_t)count * type_sz;

  /* sender rank in bits 1-19, team_id in bits 43-55 */
  uint64_t base_tag = OFI_GATHER_TAG | odd_bits((uint32_t)team_id, 43);

  if (my_rank == root) {
    /* Accumulate into dst, starting from src */
    if (dst != src) memcpy(dst, src, buf_size);

    for (int peer = 1; peer < team_size; peer++) {
      std::vector<char> tmp(buf_size);
      int world_peer = team ? team->get_pe_in_world(peer) : peer;
      uint64_t tag   = base_tag | odd_bits((uint32_t)peer, 1);

      struct fid_mr* mr = registerLocalMR(tmp.data(), buf_size, FI_RECV);
      void* rdesc       = mr ? fi_mr_desc(mr) : nullptr;

      OFIRequest* req = allocRequest();
      req->ctx_id     = -1;
      req->is_blocking = false;
      req->status     = nullptr;

      int pending = 1;
      OFI_POST(fi_trecv(ep_, tmp.data(), buf_size, rdesc,
                         peer_addrs_[world_peer], tag, 0, &req->ctx));
      pollUntilDone(&pending);
      if (mr) fi_close(&mr->fid);

      applyOp(dst, tmp.data(), count, op, type);
    }
  } else {
    int world_root = team ? team->get_pe_in_world(root) : root;
    uint64_t tag   = base_tag | odd_bits((uint32_t)my_rank, 1);

    struct fid_mr* mr = registerLocalMR(src, buf_size, FI_SEND);
    void* sdesc       = mr ? fi_mr_desc(mr) : nullptr;

    OFIRequest* req = allocRequest();
    req->ctx_id     = -1;
    req->is_blocking = false;
    req->status     = nullptr;

    int pending = 1;
    OFI_POST(fi_tsend(ep_, src, buf_size, sdesc,
                       peer_addrs_[world_root], tag, &req->ctx));
    pollUntilDone(&pending);
    if (mr) fi_close(&mr->fid);
  }

  /* Broadcast reduced result from root to all */
  team_broadcast(dst, dst, (int)buf_size, ctx_id, team, root, nullptr);

  if (status) {
    queue_->notify(status);
    queue_->sfence_flush_hdp();
  }
}

void OFITransport::team_reduce_scatter(void* dst, void* src, int nreduce,
                                        [[maybe_unused]] int ctx_id,
                                        ROOFITeam* team,
                                        ROCSHMEM_OP op, ro_net_types type,
                                        volatile char* status) {
  int team_size = team ? team->num_pes  : num_pes_;
  int my_rank   = team ? team->my_pe    : my_pe_;
  int team_id   = team ? team->team_id_ : 0;

  size_t type_sz   = datatypeSize(type);
  size_t chunk_sz  = (size_t)nreduce * type_sz;

  /* sender in bits 1-19, receiver in bits 21-39, team_id in bits 43-55 */
  uint64_t base_tag = OFI_RS_TAG | odd_bits((uint32_t)team_id, 43);

  /* Each PE sends chunk[target] to target, receives chunks from all */
  std::vector<std::vector<char>> recv_bufs(team_size, std::vector<char>(chunk_sz));
  std::vector<OFIRequest*> recv_reqs(team_size, nullptr);
  std::vector<struct fid_mr*> recv_mrs(team_size, nullptr);
  int total_recv = team_size - 1;
  int total_ops  = total_recv; /* receives only counted */

  /* Post all receives first */
  for (int peer = 0; peer < team_size; peer++) {
    if (peer == my_rank) continue;
    int world_peer  = team ? team->get_pe_in_world(peer) : peer;
    /* sender=peer in bits 1-19, receiver=my_rank in bits 21-39 */
    uint64_t tag    = base_tag | odd_bits((uint32_t)peer, 1) | odd_bits((uint32_t)my_rank, 21);

    recv_mrs[peer]  = registerLocalMR(recv_bufs[peer].data(), chunk_sz, FI_RECV);
    void* rdesc     = recv_mrs[peer] ? fi_mr_desc(recv_mrs[peer]) : nullptr;

    OFIRequest* req = allocRequest();
    req->ctx_id     = -1;
    req->is_blocking = false;
    req->status     = nullptr;
    recv_reqs[peer] = req;

    OFI_POST(fi_trecv(ep_, recv_bufs[peer].data(), chunk_sz, rdesc,
                       peer_addrs_[world_peer], tag, 0, &req->ctx));
  }

  /* Send my chunk to all peers */
  char* src_base = static_cast<char*>(src);
  std::vector<struct fid_mr*> send_mrs(team_size, nullptr);
  for (int target = 0; target < team_size; target++) {
    if (target == my_rank) continue;
    int world_target = team ? team->get_pe_in_world(target) : target;
    void* chunk_src  = src_base + (size_t)target * chunk_sz;
    /* sender=my_rank in bits 1-19, receiver=target in bits 21-39 */
    uint64_t tag     = base_tag | odd_bits((uint32_t)my_rank, 1) | odd_bits((uint32_t)target, 21);

    send_mrs[target] = registerLocalMR(chunk_src, chunk_sz, FI_SEND);
    void* sdesc      = send_mrs[target] ? fi_mr_desc(send_mrs[target]) : nullptr;

    OFIRequest* req = allocRequest();
    req->ctx_id     = -1;
    req->is_blocking = false;
    req->status     = nullptr;

    total_ops++;
    OFI_POST(fi_tsend(ep_, chunk_src, chunk_sz, sdesc,
                       peer_addrs_[world_target], tag, &req->ctx));
  }

  /* Wait for all sends + receives */
  pollUntilDone(&total_ops);

  /* Clean up MRs */
  for (int i = 0; i < team_size; i++) {
    if (recv_mrs[i]) fi_close(&recv_mrs[i]->fid);
    if (send_mrs[i]) fi_close(&send_mrs[i]->fid);
  }

  /* Reduce received chunks into dst */
  void* my_chunk = src_base + (size_t)my_rank * chunk_sz;
  memcpy(dst, my_chunk, chunk_sz);

  for (int peer = 0; peer < team_size; peer++) {
    if (peer == my_rank) continue;
    applyOp(dst, recv_bufs[peer].data(), nreduce, op, type);
  }

  barrierImpl(team);

  if (status) {
    queue_->notify(status);
    queue_->sfence_flush_hdp();
  }
}

void OFITransport::team_broadcast(void* dst, void* src, int size,
                                   [[maybe_unused]] int ctx_id,
                                   ROOFITeam* team, int pe_root,
                                   volatile char* status) {
  int team_size = team ? team->num_pes : num_pes_;
  int my_rank   = team ? team->my_pe   : my_pe_;

  void* heap_desc = needs_local_mr_ ? fi_mr_desc(heap_mr_) : nullptr;

  if (my_rank == pe_root) {
    /* Root: fi_write directly into each peer's symmetric dst slot */
    std::vector<OFIRequest*> reqs;
    int total = 0;
    for (int i = 0; i < team_size; i++) {
      if (i == pe_root) continue;
      int world_i = team ? team->get_pe_in_world(i) : i;

      OFIRequest* req = allocRequest();
      req->ctx_id     = -1;
      req->is_blocking = false;
      req->status     = nullptr;
      reqs.push_back(req);
      total++;

      OFI_POST(fi_write(ep_, src, (size_t)size, heap_desc,
                         peer_addrs_[world_i],
                         remoteAddr(world_i, dst),
                         peer_keys_[world_i], &req->ctx));
    }
    if (total > 0) pollUntilDone(&total);
  }

  /* Barrier ensures all writes landed before anyone reads dst */
  barrierImpl(team);

  if (status) {
    queue_->notify(status);
    queue_->sfence_flush_hdp();
  }
}

void OFITransport::alltoall(void* dst, void* src, int size,
                             [[maybe_unused]] int ctx_id,
                             ROOFITeam* team, ro_net_types type,
                             volatile char* status) {
  int team_size = team ? team->num_pes : num_pes_;
  int my_rank   = team ? team->my_pe   : my_pe_;
  size_t type_sz = datatypeSize(type);
  size_t chunk   = (size_t)size * type_sz;

  void* heap_desc = needs_local_mr_ ? fi_mr_desc(heap_mr_) : nullptr;

  char* src_base = static_cast<char*>(src);
  char* dst_base = static_cast<char*>(dst);

  int total = 0;
  for (int i = 0; i < team_size; i++) {
    if (i == my_rank) {
      /* Copy local portion directly */
      memcpy(dst_base + (size_t)my_rank * chunk,
             src_base + (size_t)my_rank * chunk, chunk);
      continue;
    }
    int world_i = team ? team->get_pe_in_world(i) : i;

    /* Write src[i*chunk] into dst[my_rank*chunk] on PE i */
    uint64_t raddr = remoteAddr(world_i,
                                dst_base + (size_t)my_rank * chunk);

    OFIRequest* req = allocRequest();
    req->ctx_id     = -1;
    req->is_blocking = false;
    req->status     = nullptr;
    total++;

    OFI_POST(fi_write(ep_, src_base + (size_t)i * chunk, chunk, heap_desc,
                       peer_addrs_[world_i], raddr, peer_keys_[world_i],
                       &req->ctx));
  }
  if (total > 0) pollUntilDone(&total);

  barrierImpl(team);

  if (status) {
    queue_->notify(status);
    queue_->sfence_flush_hdp();
  }
}

void OFITransport::fcollect(void* dst, void* src, int size,
                             [[maybe_unused]] int ctx_id,
                             ROOFITeam* team, ro_net_types type,
                             volatile char* status) {
  int team_size = team ? team->num_pes : num_pes_;
  int my_rank   = team ? team->my_pe   : my_pe_;
  size_t type_sz = datatypeSize(type);
  size_t chunk   = (size_t)size * type_sz;

  void* heap_desc = needs_local_mr_ ? fi_mr_desc(heap_mr_) : nullptr;

  char* dst_base = static_cast<char*>(dst);

  /* Every PE writes src to dst[my_rank*chunk] on every other PE */
  int total = 0;
  for (int i = 0; i < team_size; i++) {
    if (i == my_rank) {
      memcpy(dst_base + (size_t)my_rank * chunk, src, chunk);
      continue;
    }
    int world_i = team ? team->get_pe_in_world(i) : i;
    uint64_t raddr = remoteAddr(world_i, dst_base + (size_t)my_rank * chunk);

    OFIRequest* req = allocRequest();
    req->ctx_id     = -1;
    req->is_blocking = false;
    req->status     = nullptr;
    total++;

    OFI_POST(fi_write(ep_, src, chunk, heap_desc,
                       peer_addrs_[world_i], raddr, peer_keys_[world_i],
                       &req->ctx));
  }
  if (total > 0) pollUntilDone(&total);

  barrierImpl(team);

  if (status) {
    queue_->notify(status);
    queue_->sfence_flush_hdp();
  }
}

void OFITransport::quiet(int ctx_id, volatile char* status) {
  if (outstanding_[ctx_id] == 0) {
    if (status) {
      queue_->notify(status);
      queue_->sfence_flush_hdp();
    }
    return;
  }
  if (status) waiting_quiet_[ctx_id].push_back(status);
}

void OFITransport::pollCompletions() {
  static thread_local struct fi_cq_entry cqes[64];
  ssize_t n = fi_cq_read(cq_, cqes, 64);

  if (n > 0) {
    for (ssize_t i = 0; i < n; i++) {
      OFIRequest* req = static_cast<OFIRequest*>(cqes[i].op_context);
      if (req->ctx_id < 0) continue;  // sync/barrier op — not tracked

      int cid = req->ctx_id;
      outstanding_[cid]--;

      if (req->is_blocking) {
        queue_->notify(req->status);
        queue_->sfence_flush_hdp();
      }

      if (!req->is_blocking && outstanding_[cid] == 0 &&
          !waiting_quiet_[cid].empty()) {
        notifyWaitingQuiet(cid);
      }
    }
  } else if (n == -FI_EAVAIL) {
    struct fi_cq_err_entry err{};
    fi_cq_readerr(cq_, &err, 0);
    LOG_ERROR_ABORT("OFI CQ error: prov_errno=%d", err.prov_errno);
  }
}

/* Poll CQ, handling both sync and tracked completions, until *pending reaches 0 */
void OFITransport::pollUntilDone(int* pending) {
  static thread_local struct fi_cq_entry cqes[64];
  while (*pending > 0) {
    ssize_t n = fi_cq_read(cq_, cqes, 64);
    if (n > 0) {
      for (ssize_t i = 0; i < n; i++) {
        OFIRequest* req = static_cast<OFIRequest*>(cqes[i].op_context);
        if (req->ctx_id < 0) {
          (*pending)--;
        } else {
          /* RMA completion arrived while we were doing sync work */
          int cid = req->ctx_id;
          outstanding_[cid]--;
          if (req->is_blocking) {
            queue_->notify(req->status);
            queue_->sfence_flush_hdp();
          }
          if (!req->is_blocking && outstanding_[cid] == 0 &&
              !waiting_quiet_[cid].empty()) {
            notifyWaitingQuiet(cid);
          }
        }
      }
    } else if (n == -FI_EAVAIL) {
      struct fi_cq_err_entry err{};
      fi_cq_readerr(cq_, &err, 0);
      LOG_ERROR_ABORT("OFI CQ error in pollUntilDone: prov_errno=%d",
                      err.prov_errno);
    }
  }
}

void OFITransport::notifyWaitingQuiet(int ctx_id) {
  for (auto s : waiting_quiet_[ctx_id]) {
    queue_->notify(s);
  }
  waiting_quiet_[ctx_id].clear();
  queue_->sfence_flush_hdp();
}

uint64_t OFITransport::remoteAddr(int pe, const void* local_ptr) const {
  ptrdiff_t offset = reinterpret_cast<const char*>(local_ptr) -
                     reinterpret_cast<const char*>(local_heap_base_);
  return peer_bases_[pe] + static_cast<uint64_t>(offset);
}

void* OFITransport::localDesc() const {
  return needs_local_mr_ ? fi_mr_desc(heap_mr_) : nullptr;
}

struct fid_mr* OFITransport::registerLocalMR(void* buf, size_t len,
                                              uint64_t access) {
  if (!needs_local_mr_) return nullptr;
  struct fid_mr* mr = nullptr;
  uint64_t key = next_local_key_.fetch_add(1) & 0x0FFFFFFFULL;
  int ret = fi_mr_reg(domain_, buf, len, access, 0, key, 0, &mr, nullptr);
  if (ret != 0) return nullptr;
  return mr;
}

fi_datatype OFITransport::convertDatatype(ro_net_types type) {
  switch (type) {
    case RO_NET_FLOAT:         return FI_FLOAT;
    case RO_NET_DOUBLE:        return FI_DOUBLE;
    case RO_NET_INT:           return FI_INT32;
    case RO_NET_LONG:          return FI_INT64;
    case RO_NET_UNSIGNED_LONG: return FI_UINT64;
    case RO_NET_LONG_LONG:     return FI_INT64;
    case RO_NET_SHORT:         return FI_INT16;
    case RO_NET_CHAR:          return FI_INT8;
    case RO_NET_SIGNED_CHAR:   return FI_INT8;
    case RO_NET_UNSIGNED_CHAR: return FI_UINT8;
    case RO_NET_LONG_DOUBLE:
      LOG_ERROR_ABORT("OFI transport: long double not supported for atomics");
    default:
      LOG_ERROR_ABORT("OFI transport: unknown datatype %d", (int)type);
  }
}

fi_op OFITransport::convertOp(ROCSHMEM_OP op) {
  switch (op) {
    case ROCSHMEM_SUM:     return FI_SUM;
    case ROCSHMEM_MAX:     return FI_MAX;
    case ROCSHMEM_MIN:     return FI_MIN;
    case ROCSHMEM_PROD:    return FI_PROD;
    case ROCSHMEM_AND:     return FI_BAND;
    case ROCSHMEM_OR:      return FI_BOR;
    case ROCSHMEM_XOR:     return FI_BXOR;
    case ROCSHMEM_REPLACE: return FI_ATOMIC_WRITE;
    default:
      LOG_ERROR_ABORT("OFI transport: unknown op %d", (int)op);
  }
}

size_t OFITransport::datatypeSize(ro_net_types type) {
  switch (type) {
    case RO_NET_FLOAT:         return sizeof(float);
    case RO_NET_DOUBLE:        return sizeof(double);
    case RO_NET_INT:           return sizeof(int);
    case RO_NET_LONG:          return sizeof(long);
    case RO_NET_UNSIGNED_LONG: return sizeof(unsigned long);
    case RO_NET_LONG_LONG:     return sizeof(long long);
    case RO_NET_SHORT:         return sizeof(short);
    case RO_NET_CHAR:          return sizeof(char);
    case RO_NET_SIGNED_CHAR:   return sizeof(signed char);
    case RO_NET_UNSIGNED_CHAR: return sizeof(unsigned char);
    case RO_NET_LONG_DOUBLE:   return sizeof(long double);
    default:
      LOG_ERROR_ABORT("OFI transport: unknown datatype size %d", (int)type);
  }
}

template <typename T>
static void applyOpTyped(void* dst, const void* src, int count,
                          ROCSHMEM_OP op) {
  T* d = static_cast<T*>(dst);
  const T* s = static_cast<const T*>(src);
  for (int i = 0; i < count; i++) {
    switch (op) {
      case ROCSHMEM_SUM:     d[i] += s[i]; break;
      case ROCSHMEM_MAX:     if (s[i] > d[i]) d[i] = s[i]; break;
      case ROCSHMEM_MIN:     if (s[i] < d[i]) d[i] = s[i]; break;
      case ROCSHMEM_PROD:    d[i] *= s[i]; break;
      case ROCSHMEM_REPLACE: d[i] = s[i]; break;
      default:
        LOG_ERROR_ABORT("OFI transport: unsupported reduction op for type");
    }
  }
}

template <typename T>
static void applyBitwiseOp(void* dst, const void* src, int count,
                            ROCSHMEM_OP op) {
  T* d = static_cast<T*>(dst);
  const T* s = static_cast<const T*>(src);
  for (int i = 0; i < count; i++) {
    switch (op) {
      case ROCSHMEM_AND:  d[i] &= s[i]; break;
      case ROCSHMEM_OR:   d[i] |= s[i]; break;
      case ROCSHMEM_XOR:  d[i] ^= s[i]; break;
      default: applyOpTyped<T>(dst, src, count, op); return;
    }
  }
}

void OFITransport::applyOp(void* dst, const void* src, int count,
                            ROCSHMEM_OP op, ro_net_types type) {
  switch (type) {
    case RO_NET_FLOAT:         applyOpTyped<float>(dst, src, count, op);  break;
    case RO_NET_DOUBLE:        applyOpTyped<double>(dst, src, count, op); break;
    case RO_NET_INT:           applyBitwiseOp<int>(dst, src, count, op); break;
    case RO_NET_LONG:          applyBitwiseOp<long>(dst, src, count, op); break;
    case RO_NET_UNSIGNED_LONG: applyBitwiseOp<unsigned long>(dst, src, count, op); break;
    case RO_NET_LONG_LONG:     applyBitwiseOp<long long>(dst, src, count, op); break;
    case RO_NET_SHORT:         applyBitwiseOp<short>(dst, src, count, op); break;
    case RO_NET_CHAR:          applyBitwiseOp<char>(dst, src, count, op); break;
    case RO_NET_SIGNED_CHAR:   applyBitwiseOp<signed char>(dst, src, count, op); break;
    case RO_NET_UNSIGNED_CHAR: applyBitwiseOp<unsigned char>(dst, src, count, op); break;
    case RO_NET_LONG_DOUBLE:   applyOpTyped<long double>(dst, src, count, op); break;
    default:
      LOG_ERROR_ABORT("OFI transport: unknown type for reduction");
  }
}

OFITransport::OFIRequest* OFITransport::allocRequest() {
  size_t idx = req_pool_next_.fetch_add(1) % REQ_POOL_SIZE;
  return &req_pool_[idx];
}

void OFITransport::createNewTeam(Backend* backend_handle,
                                  [[maybe_unused]] Team* parent_team,
                                  const TeamInfo& team_info_wrt_parent,
                                  const TeamInfo& team_info_wrt_world,
                                  int num_pes, int my_pe_in_new_team,
                                  rocshmem_team_t* new_team) {
  ROOFITeam* new_team_obj = nullptr;
  CHECK_HIP(hipMalloc(&new_team_obj, sizeof(ROOFITeam)));

  int team_id = allocTeamId();
  new (new_team_obj) ROOFITeam(backend_handle, team_info_wrt_parent,
                                team_info_wrt_world, num_pes,
                                my_pe_in_new_team, team_id);

  *new_team = reinterpret_cast<rocshmem_team_t>(new_team_obj);
}

void OFITransport::global_exit(int status) {
  /* Best effort: abort all PEs via a barrier that times out, then exit */
  exit(status);
}

}  // namespace rocshmem
