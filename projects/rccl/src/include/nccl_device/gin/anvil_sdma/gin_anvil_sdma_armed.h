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
// next posted put with a single store, so building and submitting packets is off the critical path.
// The receiver waits with the ordinary gin.waitSignal.
//
// Rules:
// - Puts are sent in the order they were posted. A channel's puts are posted by one thread at a time,
//   and sent by one thread at a time.
// - At most `depth` puts may be posted and not yet complete (rcclGinArmedDone).
// - Source, destination and size are fixed when a put is posted (the engine reads the whole packet
//   before its wait is satisfied, so a posted put cannot be changed).
// - The trigger word lives in coherent host memory: on gfx1250 the SDMA wait does not see a device
//   memory word written by a running kernel.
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
  uint64_t* postSeq;   // last posted sequence number (device memory)
  uint64_t* sendSeq;   // last sent sequence number (device memory)
  uint64_t* endWptr;   // [depth]: queue write index just past put seq, at seq % depth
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
  const uint64_t seq = __scoped_atomic_load_n(ch->postSeq, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1;
  if (seq > depth && !q->isFlushed(ch->endWptr[(seq - depth) % depth])) return 0;

  auto pkt = ::sdma_anvil::CreateCopyWaitSignalPacketMI4(src, dst, (long long)bytes, sig, 1, /*enableWait=*/true,
                                                         loadConst(&ch->trigger), seq, ~0ull);
  uint64_t offset = 0;
  const uint64_t base = q->ReserveQueueSpace(sizeof(pkt), offset);
  uint64_t wptr = base;
  q->placePacket(pkt, wptr, offset);
  q->submitPacket(base, wptr);
  ch->endWptr[seq % depth] = wptr;
  __scoped_atomic_store_n(ch->postSeq, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
  return seq;
#else
  (void)gin, (void)ch, (void)dstWin, (void)dstOffset, (void)srcWin, (void)srcOffset, (void)bytes, (void)signal;
  return 0;
#endif
}

/**
 * Sends the next posted put: one system-scope fence, so the caller's writes to its source are
 * visible, then one store to the channel's trigger. Call from one thread. Returns the sequence number
 * sent, or 0 if no posted put is waiting.
 */
NCCL_DEVICE_INLINE uint64_t rcclGinArmedSend(ncclGinAnvilArmedChannel_t ch) {
#if SDMA_IS_OSS7
  using nccl::gin::anvil::armed::channelValid;
  if (!channelValid(ch)) return 0;
  const uint64_t seq = __scoped_atomic_load_n(ch->sendSeq, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1;
  if (seq > __scoped_atomic_load_n(ch->postSeq, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)) return 0;
  __threadfence_system();
  __scoped_atomic_store_n(nccl::utility::loadConst(&ch->trigger), seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  __scoped_atomic_store_n(ch->sendSeq, seq, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  return seq;
#else
  (void)ch;
  return 0;
#endif
}

/**
 * True once put `seq` has completed on this side: the engine has copied it and sent its signal, so
 * its source may be rewritten and its slot reused. Puts complete in order.
 */
NCCL_DEVICE_INLINE bool rcclGinArmedDone(ncclGinAnvilArmedChannel_t ch, uint64_t seq) {
#if SDMA_IS_OSS7
  using nccl::gin::anvil::armed::channelValid;
  using nccl::gin::anvil::armed::queueOf;
  if (!channelValid(ch) || seq == 0) return false;
  if (seq > __scoped_atomic_load_n(ch->postSeq, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)) return false;
  return queueOf(ch)->isFlushed(ch->endWptr[seq % nccl::utility::loadConst(&ch->depth)]);
#else
  (void)ch, (void)seq;
  return false;
#endif
}

#endif  // __CUDACC__ && NCCL_GIN_ANVIL_SDMA_ENABLE

#endif  // _NCCL_DEVICE_GIN_ANVIL_SDMA_ARMED_H_
