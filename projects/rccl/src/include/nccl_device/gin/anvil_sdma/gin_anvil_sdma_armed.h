/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Experimental, RCCL-only: pre-armed puts on the GIN Anvil SDMA backend, gfx1250 only.
//
// An armed channel is an SDMA queue of its own to one peer on the same host. A device thread posts
// puts on it ahead of time (rcclGinArmedPost): each is one COPY_LINEAR_WAIT_SIGNAL packet that waits
// until the channel's trigger word reaches the put's sequence number, copies, then adds 1 to a GIN
// signal on the peer. The queue parks on the first put not yet released. rcclGinArmedSend releases the
// next posted put with a single store, so building and submitting packets is off the critical path;
// rcclGinArmedSendMany does the same for several channels with one fence. The receiver waits with the
// ordinary gin.waitSignal.
//
// Rules:
// - Puts are sent in the order they were posted. A channel's puts are posted by one thread at a time,
//   and sent by one thread at a time.
// - At most `depth` puts may be posted and not yet complete (rcclGinArmedDone).
// - Source, destination and size are fixed when a put is posted (the engine reads the whole packet
//   before its wait is satisfied, so a posted put cannot be changed).
// - The trigger word lives in coherent host memory: on gfx1250 the SDMA wait does not see a device
//   memory word written by a running kernel.
// - Reading the queue's read index from a kernel costs about 3 us on MI450, so rcclGinArmedDone reads
//   it only when the completion it has cached falls short.
// - Each channel takes one SDMA queue. A gfx1250 GPU time-slices all its SDMA queues once it has more
//   than about 12, so channels are limited per GPU (RCCL_GIN_ARMED_MAX_QUEUES, default 8).

#ifndef _NCCL_DEVICE_GIN_ANVIL_SDMA_ARMED_H_
#define _NCCL_DEVICE_GIN_ANVIL_SDMA_ARMED_H_

#include "../../../nccl_device.h"

#define NCCL_GIN_ANVIL_ARMED_MAGIC 0xA4D3E901u
/** Default and largest depth: an armed put is 76 bytes and the queue's ring is 1 MiB. */
#define NCCL_GIN_ANVIL_ARMED_DEPTH_DEFAULT 4096
#define NCCL_GIN_ANVIL_ARMED_DEPTH_MAX 8192
/** Largest armed put: one packet copies at most this much (as kGinPutSegBytes). */
#define NCCL_GIN_ANVIL_ARMED_MAX_BYTES (128ull << 20)

/** Device-visible channel state. Created and owned by ncclGinAnvilArmedChannelCreate. */
struct ncclGinAnvilArmedChannel {
  uint32_t magic;      // NCCL_GIN_ANVIL_ARMED_MAGIC
  int peer;            // world rank the queue goes to
  uint32_t depth;      // most posted, not yet complete puts; size of endWptr
  uint32_t reserved;
  void* queue;         // sdma_anvil::SdmaQueueDeviceHandle* of the dedicated queue
  uint64_t* trigger;   // coherent host memory, device-mapped: the engine releases puts with seq <= *trigger
  uint64_t* endWptr;   // [depth]: queue write index just past put seq, at seq % depth
  // Counters, kept in this struct (device memory) so that reaching one costs a single load:
  uint64_t postSeq;    // last posted sequence number
  uint64_t sendSeq;    // last sent sequence number
  uint64_t doneSeq;    // highest sequence known complete, so rcclGinArmedDone need not read the queue's
                       // read index (about 3 us on MI450) every time
};

/** A channel, as passed to device code: a device pointer. */
typedef struct ncclGinAnvilArmedChannel* ncclGinAnvilArmedChannel_t;

/**
 * Creates an armed channel from this rank to `peer` (a world rank on the same host). Needs the GIN
 * Anvil SDMA backend active on `comm` and a gfx1250 GPU; returns ncclInvalidUsage otherwise, or when
 * the GPU already has RCCL_GIN_ARMED_MAX_QUEUES channels. `depth` 0 picks
 * NCCL_GIN_ANVIL_ARMED_DEPTH_DEFAULT; it is capped at NCCL_GIN_ANVIL_ARMED_DEPTH_MAX. Not collective.
 */
NCCL_EXTERN_C ncclResult_t ncclGinAnvilArmedChannelCreate(ncclComm_t comm, int peer, int depth,
                                                          ncclGinAnvilArmedChannel_t* channel);

/**
 * Releases every put still posted on the channel, waits for the queue to drain, and frees it. No
 * kernel may use the channel any more. Not collective.
 */
NCCL_EXTERN_C ncclResult_t ncclGinAnvilArmedChannelDestroy(ncclComm_t comm, ncclGinAnvilArmedChannel_t channel);

#if defined(__CUDACC__) && NCCL_GIN_ANVIL_SDMA_ENABLE

namespace nccl {
namespace gin {
namespace anvil {
namespace armed {

NCCL_DEVICE_INLINE bool channelValid(ncclGinAnvilArmedChannel_t ch) {
  return ch != nullptr && nccl::utility::loadConst(&ch->magic) == NCCL_GIN_ANVIL_ARMED_MAGIC;
}

NCCL_DEVICE_INLINE ::sdma_anvil::SdmaQueueDeviceHandle* queueOf(ncclGinAnvilArmedChannel_t ch) {
  return reinterpret_cast<::sdma_anvil::SdmaQueueDeviceHandle*>(nccl::utility::loadConst(&ch->queue));
}

// True once put `seq` (1 <= seq) has completed. Answers from ch->doneSeq when it can. Otherwise a put
// not yet sent cannot be complete; for one that was, it reads the queue's read index once and tries
// the newest sent put first, so one read usually covers the next several calls, then raises
// ch->doneSeq.
NCCL_DEVICE_INLINE bool doneUpTo(ncclGinAnvilArmedChannel_t ch, uint64_t seq) {
  using nccl::utility::loadConst;
  if (seq <= __scoped_atomic_load_n(&ch->doneSeq, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)) return true;
  const uint64_t sent = __scoped_atomic_load_n(&ch->sendSeq, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  if (seq > sent) return false;
  const uint64_t posted = __scoped_atomic_load_n(&ch->postSeq, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
  const uint32_t depth = loadConst(&ch->depth);
  uint64_t done;
  if (sent + depth <= posted) {
    // A later put reused sent's slot, which it could only do once sent had completed.
    done = sent;
  } else {
    // One read of the read index; then find the newest sent put it covers (puts complete in order),
    // looking back at most a few puts, so the cache moves as far as it can.
    const uint64_t hw = __scoped_atomic_load_n(queueOf(ch)->rptr, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    constexpr uint64_t kLookBack = 8;
    done = 0;
    for (uint64_t k = sent; k > seq && k + kLookBack > sent; --k)
      if (hw >= ch->endWptr[k % depth]) {
        done = k;
        break;
      }
    if (done == 0) {
      if (seq + depth <= posted || hw >= ch->endWptr[seq % depth])
        done = seq;
      else
        return false;
    }
  }
  __scoped_atomic_fetch_max(&ch->doneSeq, done, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  return true;
}

}  // namespace armed
}  // namespace anvil
}  // namespace gin
}  // namespace nccl

/**
 * Posts one put on the channel, to be sent later by rcclGinArmedSend: `bytes` from srcWin + srcOffset
 * to the channel's peer at dstWin + dstOffset, then a SignalInc of `signal` on the peer. Window
 * arguments are as for gin.put. Call from one thread. Returns the put's sequence number (1, 2, ...),
 * or 0 if nothing was posted: not gfx1250, not the Anvil SDMA backend, an invalid channel or window,
 * bytes out of range, or `depth` puts already outstanding.
 */
template <unsigned beMask>
NCCL_DEVICE_INLINE uint64_t rcclGinArmedPost(ncclGin_BackendMask<beMask> const& gin, ncclGinAnvilArmedChannel_t ch,
                                             ncclWindow_t dstWin, size_t dstOffset, ncclWindow_t srcWin,
                                             size_t srcOffset, size_t bytes, ncclGin_SignalInc signal) {
#if SDMA_IS_OSS7
  using nccl::gin::anvil::armed::channelValid;
  using nccl::gin::anvil::armed::doneUpTo;
  using nccl::gin::anvil::armed::queueOf;
  using nccl::gin::anvil::detail::anvilCtxValid;
  using nccl::gin::anvil::detail::anvilGpuCtx;
  using nccl::gin::anvil::detail::remoteSignalAddr;
  using nccl::gin::anvil::detail::resolveRemotePeerVa;
  using nccl::utility::loadConst;
  if (!channelValid(ch) || bytes == 0 || bytes > NCCL_GIN_ANVIL_ARMED_MAX_BYTES) return 0;
  ncclGinCtx_M<beMask> ctx = gin._makeCtx();
  if ((int)ctx.backend != (int)NCCL_NET_DEVICE_GIN_ANVIL_SDMA) return 0;
  ncclGinAnvilSdmaGPUContext* rsCtx = anvilGpuCtx(ctx);
  if (!anvilCtxValid(rsCtx)) return 0;

  const int peer = nccl::gin::internal::teamRankToGinRank(gin.comm, ncclTeamWorld(gin.comm), loadConst(&ch->peer));
  auto* dstMh = (ncclGinAnvilSdmaMemHandle*)nccl::gin::internal::getGinWindow(dstWin, gin.comm.backendIndex,
                                                                             gin.connectionId);
  auto* srcMh = (ncclGinAnvilSdmaMemHandle*)nccl::gin::internal::getGinWindow(srcWin, gin.comm.backendIndex,
                                                                             gin.connectionId);
  if (dstMh == nullptr || srcMh == nullptr) return 0;
  void* dst = resolveRemotePeerVa(rsCtx, dstMh, peer, nccl::gin::internal::windowOffsetToGinOffset(dstWin, dstOffset));
  void* src = reinterpret_cast<void*>(loadConst(&srcMh->baseAddr) +
                                      nccl::gin::internal::windowOffsetToGinOffset(srcWin, srcOffset));
  uint64_t* sig = remoteSignalAddr(rsCtx, peer, ncclGin_getSignalDescriptor(gin, signal));
  if (dst == nullptr || sig == nullptr) return 0;

  // A slot is free once the put depth places earlier has completed.
  const uint32_t depth = loadConst(&ch->depth);
  ::sdma_anvil::SdmaQueueDeviceHandle* q = queueOf(ch);
  const uint64_t seq = __scoped_atomic_load_n(&ch->postSeq, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1;
  if (seq > depth && !doneUpTo(ch, seq - depth)) return 0;

  auto pkt = ::sdma_anvil::CreateCopyWaitSignalPacketMI4(src, dst, (long long)bytes, sig, 1, /*enableWait=*/true,
                                                         loadConst(&ch->trigger), seq, ~0ull);
  uint64_t offset = 0;
  const uint64_t base = q->ReserveQueueSpace(sizeof(pkt), offset);
  uint64_t wptr = base;
  q->placePacket(pkt, wptr, offset);
  q->submitPacket(base, wptr);
  ch->endWptr[seq % depth] = wptr;
  __scoped_atomic_store_n(&ch->postSeq, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
  return seq;
#else
  (void)gin, (void)ch, (void)dstWin, (void)dstOffset, (void)srcWin, (void)srcOffset, (void)bytes, (void)signal;
  return 0;
#endif
}

/**
 * Sends the next posted put on each of `n` channels, to their peers at once: one system-scope fence,
 * so the caller's writes to the sources are visible, then one store to each channel's trigger. On
 * MI450 a store to host memory (where the triggers are) holds up the next one, so this loads every
 * channel's state before the first trigger store and issues the stores back to back; for several
 * peers it is much cheaper than rcclGinArmedSend on each. A null or invalid channel, or one with no
 * posted put waiting, is skipped. If `seqs` is not null, seqs[i] gets the sequence number sent on
 * chans[i], or 0. Call from one thread; each channel must be sent from one thread at a time. Returns
 * the number of puts sent.
 */
NCCL_DEVICE_INLINE int rcclGinArmedSendMany(const ncclGinAnvilArmedChannel_t* chans, int n, uint64_t* seqs) {
#if SDMA_IS_OSS7
  using nccl::utility::loadConst;
  constexpr int kBatch = 8;
  int sent = 0;
  for (int base = 0; base < n; base += kBatch) {
    // Every load comes first, one pass per level so the channels' loads overlap; they also overlap
    // the fence below, which waits for the caller's writes to drain.
    ncclGinAnvilArmedChannel_t ch[kBatch];
#pragma unroll
    for (int i = 0; i < kBatch; ++i) ch[i] = base + i < n ? chans[base + i] : nullptr;
    bool ok[kBatch];
    uint64_t* trigger[kBatch];
    uint64_t* sendSeq[kBatch];
    uint64_t* postSeq[kBatch];
#pragma unroll
    for (int i = 0; i < kBatch; ++i) {
      ok[i] = ch[i] != nullptr && loadConst(&ch[i]->magic) == NCCL_GIN_ANVIL_ARMED_MAGIC;
      trigger[i] = ok[i] ? loadConst(&ch[i]->trigger) : nullptr;
      sendSeq[i] = ok[i] ? &ch[i]->sendSeq : nullptr;
      postSeq[i] = ok[i] ? &ch[i]->postSeq : nullptr;
    }
    uint64_t seq[kBatch];
#pragma unroll
    for (int i = 0; i < kBatch; ++i) {
      seq[i] = 0;
      if (!ok[i]) continue;
      const uint64_t next = __scoped_atomic_load_n(sendSeq[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1;
      if (next <= __scoped_atomic_load_n(postSeq[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)) seq[i] = next;
    }
    // Orders the caller's writes (the sources) before the trigger stores, and acts as the acquire for
    // the postSeq loads above, so each put's packet is in its queue before it is released.
    __threadfence_system();
#pragma unroll
    for (int i = 0; i < kBatch; ++i)
      if (seq[i] != 0) __scoped_atomic_store_n(trigger[i], seq[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
#pragma unroll
    for (int i = 0; i < kBatch; ++i) {
      if (base + i >= n) continue;
      if (seq[i] != 0) {
        __scoped_atomic_store_n(sendSeq[i], seq[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        ++sent;
      }
      if (seqs != nullptr) seqs[base + i] = seq[i];
    }
  }
  return sent;
#else
  (void)chans, (void)n;
  if (seqs != nullptr)
    for (int i = 0; i < n; ++i) seqs[i] = 0;
  return 0;
#endif
}

/**
 * Sends the next posted put: one system-scope fence, so the caller's writes to its source are
 * visible, then one store to the channel's trigger. Call from one thread. Returns the sequence number
 * sent, or 0 if no posted put is waiting. For several channels, rcclGinArmedSendMany is cheaper.
 */
NCCL_DEVICE_INLINE uint64_t rcclGinArmedSend(ncclGinAnvilArmedChannel_t ch) {
  uint64_t seq = 0;
  rcclGinArmedSendMany(&ch, 1, &seq);
  return seq;
}

/**
 * True once put `seq` has completed on this side: the engine has copied it and sent its signal, so
 * its source may be rewritten and its slot reused. Puts complete in order. A put found complete is
 * remembered, so asking again for it or an earlier put costs no read of the queue.
 */
NCCL_DEVICE_INLINE bool rcclGinArmedDone(ncclGinAnvilArmedChannel_t ch, uint64_t seq) {
#if SDMA_IS_OSS7
  if (ch == nullptr || seq == 0) return false;
  // Both loads issued together, so the common case (already known complete) waits for one.
  const uint32_t magic = nccl::utility::loadConst(&ch->magic);
  const uint64_t done = __scoped_atomic_load_n(&ch->doneSeq, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  if (magic != NCCL_GIN_ANVIL_ARMED_MAGIC) return false;
  return seq <= done || nccl::gin::anvil::armed::doneUpTo(ch, seq);
#else
  (void)ch, (void)seq;
  return false;
#endif
}

#endif  // __CUDACC__ && NCCL_GIN_ANVIL_SDMA_ENABLE

#endif  // _NCCL_DEVICE_GIN_ANVIL_SDMA_ARMED_H_
