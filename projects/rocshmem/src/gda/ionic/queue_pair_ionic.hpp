// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef LIBRARY_SRC_GDA_IONIC_QUEUE_PAIR_HPP_
#define LIBRARY_SRC_GDA_IONIC_QUEUE_PAIR_HPP_

#include <utility>

#include "log.hpp"
#include "util.hpp"

#include "gda/endian.hpp"
#include "gda/ionic/provider_gda_ionic.hpp"
#include "gda/queue_pair/queue_pair_device.hpp"

namespace rocshmem {

class QueuePairIONIC;

template <>
struct QueuePairTraits<QueuePairIONIC> {
  enum class OpCode : uint8_t {
    RDMA_WRITE = IONIC_V2_OP_RDMA_WRITE,
    RDMA_READ  = IONIC_V2_OP_RDMA_READ,
    ATOMIC_CS  = IONIC_V2_OP_ATOMIC_CS,
    ATOMIC_FA  = IONIC_V2_OP_ATOMIC_FA,
  };

  /**
   * @brief ionic uses big-endian ordering
   */
  static constexpr endian::Order Endianness = endian::Order::Big;

  /**
   * @brief ionic inlining maximum is the WQE's payload segment, sizeof(ionic_v1_pld) = 32 bytes
   */
  static constexpr size_t InlineMax = sizeof(ionic_v1_pld);
  static_assert(InlineMax == 32, "ionic can send up to 32 bytes inline in a WQE");

  /*
   * @brief ionic preferred inlining threshold matches the hardware maximum.
   * Inlining up to InlineMax (32B) avoids a second NIC DMA for the payload.
   * The earlier byte-by-byte inline copy made larger inlines costly; with the
   * constant-width copy_inline_payload (one or two wide VMEM ops, no byte loop)
   * latency is flat across 1..32B, so there is no reason to cap below InlineMax.
   */
  static constexpr size_t InlineThreshold = InlineMax;
};

class QueuePairIONIC : public QueuePairDevice<QueuePairIONIC> {
 private:
  ionic_device_sq sq;
  ionic_device_cq cq;

 public:
  __host__ explicit QueuePairIONIC(uint32_t qpn, QueuePairInitInfo&& init_info,
                                   ionic_device_sq&& sq, ionic_device_cq&& cq)
      : QueuePairDevice{qpn, std::move(init_info)}, sq{std::move(sq)}, cq{std::move(cq)} {}

  __host__ explicit QueuePairIONIC(uint32_t qpn, uint64_t* nonfetching_atomic,
                                   uint32_t nonfetching_atomic_lkey, ionic_device_sq&& sq,
                                   ionic_device_cq&& cq)
      : QueuePairDevice{qpn, nonfetching_atomic, nonfetching_atomic_lkey},
        sq{std::move(sq)},
        cq{std::move(cq)} {}

  __host__ QueuePairIONIC(const QueuePairIONIC& other)            = delete;
  __host__ QueuePairIONIC& operator=(const QueuePairIONIC& other) = delete;
  __host__ QueuePairIONIC(QueuePairIONIC&& other) noexcept        = default;
  __host__ QueuePairIONIC& operator=(QueuePairIONIC&& other)      = default;
  __host__ ~QueuePairIONIC()                                      = default;

 public:
  template <OpCode Op, typename... Options>
  __device__ __noinline__ void post_wqe_rma(uintptr_t laddr, uint32_t lkey, uintptr_t raddr,
                                            uint32_t rkey, size_t size, const ActiveWFInfo& wf_info,
                                            PostOpt<Options...> = {});

  template <OpCode Op, typename... Options>
  __device__ __noinline__ void post_wqe_rma_single(uintptr_t laddr, uint32_t lkey, uintptr_t raddr,
                                                   uint32_t rkey, size_t size,
                                                   PostOpt<Options...> = {});

  template <OpCode Op, AMOFetchType Fetch, typename... Options>
  __device__ __noinline__ amo_ret_t<Fetch> post_wqe_amo(uintptr_t raddr, uint32_t rkey,
                                                        uint64_t swap_add, uint64_t compare,
                                                        const ActiveWFInfo& wf_info,
                                                        PostOpt<Options...> = {});

  template <OpCode Op, AMOFetchType Fetch, typename... Options>
  __device__ __noinline__ amo_ret_t<Fetch> post_wqe_amo_single(uintptr_t raddr, uint32_t rkey,
                                                               uint64_t swap_add, uint64_t compare,
                                                               PostOpt<Options...> = {});

  __device__ __noinline__ void quiet_single();

  __device__ __forceinline__ uint64_t cq_target();

  __device__ __forceinline__ bool poll_cq_once(uint64_t target);

 private:
  /**
   * @brief Reserve space in the sq to post this many wqes.
   * @param num_wqes number of sq wqes to reserve for this wave.
   * @tparam PostOptions PostOpt<Options...> from caller.
   * @return position of my_tid=0's wqe.
   */
  template <typename PostOptions>
  __device__ uint32_t reserve_sq(uint32_t num_wqes);

  /**
   * @brief Ring the sq doorbell maintaining order between waves.
   * @param my_sq_prod position of my_tid=0's wqe.
   * @param num_wqes number of sq wqes posted in this wave.
   * @param wqe this thread's wqe.
   * @tparam PostOptions PostOpt<Options...> from caller.
   * @return doorbell producer index.
   */
  template <typename PostOptions>
  __device__ uint32_t commit_sq(uint32_t my_sq_prod, uint32_t num_wqes);

  __device__ void ring_doorbell(uint32_t pos);

  /**
   * @brief Helper method to drain completion queue entries.
   * @param cons wait for sq.msn to catch up to this position.
   */
  __device__ void poll_cq_until(uint32_t cons);

  enum ionic_v1_cqe_qtf_bits_be : uint32_t {
    IONIC_V1_CQE_COLOR_BE = endian::to_be<uint32_t>(IONIC_V1_CQE_COLOR),
    IONIC_V1_CQE_ERROR_BE = endian::to_be<uint32_t>(IONIC_V1_CQE_ERROR),
  };

  enum ionic_v1_op_be : uint16_t {
    IONIC_V1_FLAG_INL_BE   = endian::to_be<uint16_t>(IONIC_V1_FLAG_INL),
    IONIC_V1_FLAG_SIG_BE   = endian::to_be<uint16_t>(IONIC_V1_FLAG_SIG),
    IONIC_V1_FLAG_COLOR_BE = endian::to_be<uint16_t>(IONIC_V1_FLAG_COLOR),
  };
};

// can be called with all active lanes using any number of different QPs, don't assume anything
template <QueuePairIONIC::OpCode Op, typename... Options>
__device__ __noinline__ void QueuePairIONIC::post_wqe_rma(uintptr_t laddr, uint32_t lkey,
                                                          uintptr_t raddr, uint32_t rkey,
                                                          size_t size, const ActiveWFInfo& wf_info,
                                                          PostOpt<Options...>) {
  using PostOptions   = PostOpt<Options...>;
  uint32_t num_wqes   = wf_info.num_pe_group_lanes;
  uint32_t my_sq_prod = 0;
  if (wf_info.is_pe_group_first) {
    my_sq_prod = reserve_sq<PostOptions>(num_wqes);
  }
  my_sq_prod               = __shfl(my_sq_prod, wf_info.pe_group_first_phys_lane_id);
  uint32_t my_sq_pos       = my_sq_prod + wf_info.pe_group_logical_lane_id;
  struct ionic_v1_wqe* wqe = &sq.buf[my_sq_pos & sq.mask];
  uint16_t wqe_flags       = 0;

  if (!(my_sq_pos & (sq.mask + 1))) {
    wqe_flags |= IONIC_V1_FLAG_COLOR_BE;
  }

  if (PostOptions::signal_completion(wf_info)) {
    wqe_flags |= IONIC_V1_FLAG_SIG_BE;
  }

  // TODO why is this needed?
  if constexpr (Op == OpCode::RDMA_WRITE) {
    if (size && !laddr) {
      size = 1;
    }
  }

  wqe->base.wqe_idx      = my_sq_pos;
  wqe->base.op           = static_cast<uint8_t>(Op);
  wqe->base.num_sge_key  = size ? 1 : 0;
  wqe->base.imm_data_key = 0;

  wqe->common.rdma.remote_va_high = endian::to_be<uint32_t>(raddr >> 32);
  wqe->common.rdma.remote_va_low  = endian::to_be<uint32_t>(raddr);
  wqe->common.rdma.remote_rkey    = rkey;
  wqe->common.length              = endian::to_be<uint32_t>(size);

  if (size) {
    bool send_inline = can_inline<Op>(size);
    if (send_inline) {
      wqe_flags |= IONIC_V1_FLAG_INL_BE;
      wqe->base.num_sge_key = 0;
      if (!laddr) {
        // TODO why is this needed?
        wqe->common.pld.data[0] = 1;
      } else {
        copy_inline_payload(wqe->common.pld.data, laddr, size);
      }
    } else {
      wqe->common.pld.sgl[0].va   = endian::to_be<uint64_t>(laddr);
      wqe->common.pld.sgl[0].len  = endian::to_be<uint32_t>(size);
      wqe->common.pld.sgl[0].lkey = lkey;
    }
  }

  __scoped_atomic_store_n(&wqe->base.flags, wqe_flags, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);

  if (wf_info.is_pe_group_first) {
    commit_sq<PostOptions>(my_sq_prod, num_wqes);
  }
}

// precondition: called with all active lanes using different QPs
template <QueuePairIONIC::OpCode Op, typename... Options>
__device__ __noinline__ void QueuePairIONIC::post_wqe_rma_single(uintptr_t laddr, uint32_t lkey,
                                                                 uintptr_t raddr, uint32_t rkey,
                                                                 size_t size, PostOpt<Options...>) {
  using PostOptions                  = PostOpt<Options...>;
  static constexpr uint32_t num_wqes = 1;
  uint32_t my_sq_prod                = reserve_sq<PostOptions>(num_wqes);
  uint32_t my_sq_pos                 = my_sq_prod;
  struct ionic_v1_wqe* wqe           = &sq.buf[my_sq_pos & sq.mask];
  uint16_t wqe_flags                 = 0;

  if (!(my_sq_pos & (sq.mask + 1))) {
    wqe_flags |= IONIC_V1_FLAG_COLOR_BE;
  }

  if (PostOptions::signal_completion_single()) {
    wqe_flags |= IONIC_V1_FLAG_SIG_BE;
  }

  // TODO why is this needed?
  if constexpr (Op == OpCode::RDMA_WRITE) {
    if (size && !laddr) {
      size = 1;
    }
  }

  wqe->base.wqe_idx      = my_sq_pos;
  wqe->base.op           = static_cast<uint8_t>(Op);
  wqe->base.num_sge_key  = size ? 1 : 0;
  wqe->base.imm_data_key = 0;

  wqe->common.rdma.remote_va_high = endian::to_be<uint32_t>(raddr >> 32);
  wqe->common.rdma.remote_va_low  = endian::to_be<uint32_t>(raddr);
  wqe->common.rdma.remote_rkey    = rkey;
  wqe->common.length              = endian::to_be<uint32_t>(size);

  if (size) {
    bool send_inline = can_inline<Op>(size);
    if (send_inline) {
      wqe_flags |= IONIC_V1_FLAG_INL_BE;
      wqe->base.num_sge_key = 0;
      if (!laddr) {
        // TODO why is this needed?
        wqe->common.pld.data[0] = 1;
      } else {
        copy_inline_payload(wqe->common.pld.data, laddr, size);
      }
    } else {
      wqe->common.pld.sgl[0].va   = endian::to_be<uint64_t>(laddr);
      wqe->common.pld.sgl[0].len  = endian::to_be<uint32_t>(size);
      wqe->common.pld.sgl[0].lkey = lkey;
    }
  }

  __scoped_atomic_store_n(&wqe->base.flags, wqe_flags, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);

  commit_sq<PostOptions>(my_sq_prod, num_wqes);
}

// can be called with all active lanes using any number of different QPs, don't assume anything
template <QueuePairIONIC::OpCode Op, AMOFetchType Fetch, typename... Options>
__device__ __noinline__ QueuePairIONIC::amo_ret_t<Fetch> QueuePairIONIC::post_wqe_amo(
    uintptr_t raddr, uint32_t rkey, uint64_t swap_add, uint64_t compare,
    const ActiveWFInfo& wf_info, PostOpt<Options...>) {
  static_assert(Fetch != AMOFetchType::NonBlocking, "non-blocking AMOs not yet implemented");
  using PostOptions           = PostOpt<Options...>;
  uint32_t num_wqes           = wf_info.num_pe_group_lanes;
  uint32_t my_sq_prod         = 0;
  uint64_t* wave_fetch_atomic = nullptr;

  if (wf_info.is_pe_group_first) {
    my_sq_prod = reserve_sq<PostOptions>(num_wqes);
    if constexpr (Fetch == AMOFetchType::Blocking) {
      using PopBackResult = decltype(fetching_atomic_freelist->pop_front());
      PopBackResult res{nullptr, false};
      do {
        // PostOptions::ThreadSafe: can't elide mutex inside FreeListT::pop_front
        res = fetching_atomic_freelist->pop_front();
      } while (!res.success);
      wave_fetch_atomic = res.value;
    }
  }

  if constexpr (Fetch == AMOFetchType::Blocking) {
    wave_fetch_atomic = reinterpret_cast<uint64_t*>(__shfl(
        reinterpret_cast<uintptr_t>(wave_fetch_atomic), wf_info.pe_group_first_phys_lane_id));
  }

  my_sq_prod               = __shfl(my_sq_prod, wf_info.pe_group_first_phys_lane_id);
  uint32_t my_sq_pos       = my_sq_prod + wf_info.pe_group_logical_lane_id;
  struct ionic_v1_wqe* wqe = &sq.buf[my_sq_pos & sq.mask];
  uint16_t wqe_flags       = 0;

  if (!(my_sq_pos & (sq.mask + 1))) {
    wqe_flags |= IONIC_V1_FLAG_COLOR_BE;
  }

  if (PostOptions::signal_completion(wf_info)) {
    wqe_flags |= IONIC_V1_FLAG_SIG_BE;
  }

  wqe->base.wqe_idx      = my_sq_pos;
  wqe->base.op           = static_cast<uint8_t>(Op);
  wqe->base.num_sge_key  = 1;
  wqe->base.imm_data_key = 0;

  wqe->atomic_v2.remote_va_high = endian::to_be<uint32_t>(raddr >> 32);
  wqe->atomic_v2.remote_va_low  = endian::to_be<uint32_t>(raddr);
  wqe->atomic_v2.remote_rkey    = rkey;
  wqe->atomic_v2.swap_add_high  = endian::to_be<uint32_t>(swap_add >> 32);
  wqe->atomic_v2.swap_add_low   = endian::to_be<uint32_t>(swap_add);
  wqe->atomic_v2.compare_high   = endian::to_be<uint32_t>(compare >> 32);
  wqe->atomic_v2.compare_low    = endian::to_be<uint32_t>(compare);

  uint64_t* atomic_laddr = nonfetching_atomic;
  if constexpr (Fetch == AMOFetchType::Blocking) {
    atomic_laddr = wave_fetch_atomic + wf_info.pe_group_logical_lane_id;
  }
  wqe->atomic_v2.local_va = endian::to_be(reinterpret_cast<uintptr_t>(atomic_laddr));
  wqe->atomic_v2.lkey     = get_atomic_lkey<Fetch>();

  __scoped_atomic_store_n(&wqe->base.flags, wqe_flags, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);

  if (wf_info.is_pe_group_first) {
    uint32_t cons = commit_sq<PostOptions>(my_sq_prod, num_wqes);
    if constexpr (Fetch == AMOFetchType::Blocking) {
      poll_cq_until(cons);
    }
  }

  if constexpr (Fetch == AMOFetchType::Blocking) {
    uint64_t ret = wave_fetch_atomic[wf_info.pe_group_logical_lane_id];
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    if (wf_info.is_pe_group_first) {
      fetching_atomic_freelist->push_back(wave_fetch_atomic);
    }
    return ret;
  }
}

// precondition: called with all active lanes using different QPs
template <QueuePairIONIC::OpCode Op, AMOFetchType Fetch, typename... Options>
__device__ __noinline__ QueuePairIONIC::amo_ret_t<Fetch> QueuePairIONIC::post_wqe_amo_single(
    uintptr_t raddr, uint32_t rkey, uint64_t swap_add, uint64_t compare, PostOpt<Options...>) {
  static_assert(Fetch != AMOFetchType::NonBlocking, "non-blocking AMOs not yet implemented");
  using PostOptions                  = PostOpt<Options...>;
  static constexpr uint32_t num_wqes = 1;
  uint32_t my_sq_prod                = reserve_sq<PostOptions>(num_wqes);
  uint64_t* wave_fetch_atomic        = nullptr;

  if constexpr (Fetch == AMOFetchType::Blocking) {
    using PopBackResult = decltype(fetching_atomic_freelist->pop_front());
    PopBackResult res{nullptr, false};
    do {
      // PostOptions::ThreadSafe: can't elide mutex inside FreeListT::pop_front
      res = fetching_atomic_freelist->pop_front();
    } while (!res.success);
    wave_fetch_atomic = res.value;
  }

  uint32_t my_sq_pos       = my_sq_prod;
  struct ionic_v1_wqe* wqe = &sq.buf[my_sq_pos & sq.mask];
  uint16_t wqe_flags       = 0;

  if (!(my_sq_pos & (sq.mask + 1))) {
    wqe_flags |= IONIC_V1_FLAG_COLOR_BE;
  }

  if (PostOptions::signal_completion_single()) {
    wqe_flags |= IONIC_V1_FLAG_SIG_BE;
  }

  wqe->base.wqe_idx      = my_sq_pos;
  wqe->base.op           = static_cast<uint8_t>(Op);
  wqe->base.num_sge_key  = 1;
  wqe->base.imm_data_key = 0;

  wqe->atomic_v2.remote_va_high = endian::to_be<uint32_t>(raddr >> 32);
  wqe->atomic_v2.remote_va_low  = endian::to_be<uint32_t>(raddr);
  wqe->atomic_v2.remote_rkey    = rkey;
  wqe->atomic_v2.swap_add_high  = endian::to_be<uint32_t>(swap_add >> 32);
  wqe->atomic_v2.swap_add_low   = endian::to_be<uint32_t>(swap_add);
  wqe->atomic_v2.compare_high   = endian::to_be<uint32_t>(compare >> 32);
  wqe->atomic_v2.compare_low    = endian::to_be<uint32_t>(compare);

  uint64_t* atomic_laddr = nonfetching_atomic;
  if constexpr (Fetch == AMOFetchType::Blocking) {
    atomic_laddr = wave_fetch_atomic;
  }
  wqe->atomic_v2.local_va = endian::to_be(reinterpret_cast<uintptr_t>(atomic_laddr));
  wqe->atomic_v2.lkey     = get_atomic_lkey<Fetch>();

  __scoped_atomic_store_n(&wqe->base.flags, wqe_flags, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);

  uint32_t cons = commit_sq<PostOptions>(my_sq_prod, num_wqes);

  if constexpr (Fetch == AMOFetchType::Blocking) {
    poll_cq_until(cons);
    uint64_t ret = wave_fetch_atomic[0];
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    fetching_atomic_freelist->push_back(wave_fetch_atomic);
    return ret;
  }
}

// precondition: called with all active lanes using different QPs
__device__ inline __noinline__ void QueuePairIONIC::quiet_single() {
  poll_cq_until(sq.pos);
}

__device__ __forceinline__ uint64_t QueuePairIONIC::cq_target() {
  return __scoped_atomic_load_n(&sq.pos, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}

// Only reads queue state, so lanes sharing a queue pair can call it.
__device__ __forceinline__ bool QueuePairIONIC::poll_cq_once(uint64_t target) {
  volatile struct ionic_v1_cqe* cqe = &cq.buf[0];
  uint32_t qtf_be                   = cqe->qid_type_flags;
  uint32_t msn                      = endian::from_be(cqe->send.msg_msn);

  if (!!(qtf_be & IONIC_V1_CQE_ERROR_BE)) {
#if defined(BUILD_DEBUG_DEVICE)
    uint32_t qtf    = endian::from_be(qtf_be);
    uint32_t qid    = qtf >> IONIC_V1_CQE_QID_SHIFT;
    uint32_t type   = (qtf >> IONIC_V1_CQE_TYPE_SHIFT) & IONIC_V1_CQE_TYPE_MASK;
    uint32_t flag   = qtf & 0xf;
    uint32_t status = endian::from_be(cqe->status_length);
    uint64_t npg    = cqe->send.npg_wqe_idx_timestamp & IONIC_V1_CQE_WQE_IDX_MASK;

    LOGD_ERROR("QUIET ERROR (CCQE): qid %u type %u flag %#x status %u msn %u npg %lu", qid, type,
               flag, status, msn, npg);
#endif
    /* No other way to signal an error, so just crash. */
    abort();
  }

  return !((msn - static_cast<uint32_t>(target)) & 0x800000);
}

// precondition: called with all active lanes using different QPs
template <typename PostOptions>
__device__ __forceinline__ uint32_t QueuePairIONIC::reserve_sq(uint32_t num_wqes) {
  // reserve space for wqes in sq
  uint32_t my_sq_prod = 0;
  if constexpr (PostOptions::ThreadSafe) {
    my_sq_prod =
        __scoped_atomic_fetch_add(&sq.pos, num_wqes, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  } else {
    // need to at least acquire so that SQ values are current
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    // we don't need thread safety, so just do plain loads/stores
    my_sq_prod = sq.pos;
    sq.pos     = my_sq_prod + num_wqes;
  }

  if constexpr (PostOptions::CheckSQ) {
    // wait for that space to be available
    poll_cq_until(my_sq_prod + num_wqes - sq.mask);
  }

  return my_sq_prod;
}

// precondition: called with all active lanes using different QPs
template <typename PostOptions>
__device__ __forceinline__ uint32_t QueuePairIONIC::commit_sq(uint32_t my_sq_prod,
                                                              uint32_t num_wqes) {
  uint32_t dbprod = my_sq_prod + num_wqes;

  if constexpr (PostOptions::RingDB) {
    auto ring = [&] {
      // ring doorbell if some other wave farther ahead hasn't already done so
      if ((sq.dbpos - dbprod) & (1u << 31)) {
        sq.dbpos = dbprod;
        ring_doorbell(dbprod);
      }
    };
    if constexpr (PostOptions::ThreadSafe) {
      // the active lanes hold different QPs: try, don't spin, on each lock (see for_each_locked_group)
      for_each_locked_group<0>(
          1ull << __lane_id(), true, [&] { return spin_lock_try_acquire_unique(&sq.lock); },
          [&] {
            ring();
            spin_lock_release_unique(&sq.lock);
          });
    } else {
      ring();
    }
  }

  return dbprod;
}

// precondition: called with all active lanes using different QPs
__device__ __forceinline__ void QueuePairIONIC::ring_doorbell(uint32_t pos) {
  /*
   * Notes on ionic doorbell ringing:
   *   - The size of doorbell page is 4 KiB.
   *   - The size of a doorbell is 8 B.
   *   - There are 8 queue types (qtype0, qtype1, qtype2, ..., qtype7).
   *   - Each queue type has a separate doorbell.
   *   - Doorbells repeat across the entire page,
   *     i.e. doorbell for qtype7 is followed by qtype0 again:
   *     [db0, db1, db2, db3, db4, db5, db6, db7, db0, db1, ..., db7, db0, db1, ...]
   *   - A queue can be signalled using any doorbell for that queue type.
   *
   * In conclusion:
   * A doorbell page has 64 doorbells for each queue type, strided by 8 doorbells (64 B).
   * Since wf_size <= 64, each lane can ring using a different doorbell in the doorbell page.
   * This avoids the missed-write issue when multiple lanes write to the same address.
   */
  static constexpr size_t num_qtypes = 8;
  uint64_t* lane_sq_dbreg            = &sq.dbreg[__lane_id() * num_qtypes];
  uint64_t dbval                     = sq.dbval | (pos & sq.mask);
  __scoped_atomic_store_n(lane_sq_dbreg, dbval, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

// precondition: called with all active lanes using different QPs
__device__ inline void QueuePairIONIC::poll_cq_until(uint32_t cons) {
  volatile struct ionic_v1_cqe* cqe = &cq.buf[0];
  uint32_t qtf_be                   = cqe->qid_type_flags;
  uint32_t msn                      = endian::from_be(cqe->send.msg_msn);
  while ((msn - cons) & 0x800000) {
    if (!!(qtf_be & IONIC_V1_CQE_ERROR_BE)) {
      break;
    }

    qtf_be = cqe->qid_type_flags;
    msn    = endian::from_be(cqe->send.msg_msn);
  }

  if (!!(qtf_be & IONIC_V1_CQE_ERROR_BE)) {
#if defined(BUILD_DEBUG_DEVICE)
    uint32_t qtf    = endian::from_be(qtf_be);
    uint32_t qid    = qtf >> IONIC_V1_CQE_QID_SHIFT;
    uint32_t type   = (qtf >> IONIC_V1_CQE_TYPE_SHIFT) & IONIC_V1_CQE_TYPE_MASK;
    uint32_t flag   = qtf & 0xf;
    uint32_t status = endian::from_be(cqe->status_length);
    uint64_t npg    = cqe->send.npg_wqe_idx_timestamp & IONIC_V1_CQE_WQE_IDX_MASK;

    LOGD_ERROR("QUIET ERROR (CCQE): qid %u type %u flag %#x status %u msn %u npg %lu", qid, type,
               flag, status, msn, npg);
#endif
    /* No other way to signal an error, so just crash. */
    abort();
  }
}

}  // namespace rocshmem

#endif  // LIBRARY_SRC_GDA_IONIC_QUEUE_PAIR_HPP_
