/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef _NCCL_DEVICE_GIN_ANVIL_SDMA_H_
#define _NCCL_DEVICE_GIN_ANVIL_SDMA_H_

#include "../gin_device_common.h"
#include "../../coop.h"
#include "../../hip_compat.h"
#include "gin_anvil_sdma_device_host_common.h"
#include "gin_anvil_sdma_put_policy.h"
#include "gin_anvil_ipc_copy.h"
#include "sdma/anvil_device.hpp"
#include "sdma/sdma_opcodes.h"

#include <type_traits>

namespace nccl {
namespace gin {
namespace anvil {
namespace detail {

using nccl::utility::loadConst;

static constexpr int kSdmaDirtyBitWidth = NCCL_GIN_ANVIL_SDMA_DIRTY_BITS;
static constexpr int kSdmaDirtyWords = NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS;

// Words of a dirty mask that nRanks peers at numCh channels reach, and always word 0. A communicator
// of up to 64 slots only ever touches word 0.
NCCL_DEVICE_INLINE int sdmaDirtyWords(int nRanks, int numCh) {
  const int words = (nRanks * numCh + 63) / 64;
  return words < 1 ? 1 : words < kSdmaDirtyWords ? words : kSdmaDirtyWords;
}

// The words of mask that nRanks peers at numCh channels reach; out's other words are 0.
NCCL_DEVICE_INLINE void loadSdmaDirty(uint64_t* mask, int nRanks, int numCh, uint64_t (&out)[kSdmaDirtyWords]) {
  const int words = mask == nullptr ? 0 : sdmaDirtyWords(nRanks, numCh);
  for (int w = 0; w < kSdmaDirtyWords; ++w) {
    out[w] = w < words ? __scoped_atomic_load_n(mask + w, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) : 0;
  }
}

NCCL_DEVICE_INLINE bool anySdmaDirty(const uint64_t (&dirty)[kSdmaDirtyWords]) {
  uint64_t any = 0;
  for (int w = 0; w < kSdmaDirtyWords; ++w) any |= dirty[w];
  return any != 0;
}

struct ncclGinAnvilSdmaRequest {
  int peer;
  uint32_t channelMask;
  uint64_t target;
};
static_assert(sizeof(ncclGinAnvilSdmaRequest) <= sizeof(ncclGinRequest_t),
              "ncclGinAnvilSdmaRequest must fit in ncclGinRequest_t");

// The request has room for one queue target, so a request spanning several channels waits on their live targets.
static constexpr uint64_t kSdmaLiveTarget = ~0ULL;
// Request for a peer split to (splitPeerMarked), whose puts can be on its own queue (splitting needs one
// channel) and its pieces' queues (splitHandle). The request has no room for a 64-bit target per queue,
// so it keeps the low kSdmaSnapBits of each write index at FlushAsync (snapTarget): the own queue's in
// channelMask beside this flag, piece p's in target bits [kSdmaSnapBits * p, kSdmaSnapBits * (p + 1)).
// Channel masks never reach this bit (at most 8 channels).
static constexpr uint32_t kSdmaSplitRequest = 1u << 31;
static constexpr int kSdmaSnapBits = 16;
static constexpr uint64_t kSdmaSnapMask = (1ULL << kSdmaSnapBits) - 1;
static constexpr int kSdmaSnapParts = 64 / kSdmaSnapBits;

NCCL_DEVICE_INLINE bool anvilCtxValid(ncclGinAnvilSdmaGPUContext* rsCtx) {
  return rsCtx != nullptr && loadConst(&rsCtx->layoutMagic) == NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC;
}

// Logical contexts index distinct GPU-context slots. Counters are sliced per
// context (countersDev + contextId * nCounters), matching proxy/gdaki.
NCCL_DEVICE_INLINE ncclGinAnvilSdmaGPUContext* anvilGpuCtx(ncclGinCtx ctx) {
  return &reinterpret_cast<ncclGinAnvilSdmaGPUContext*>(ctx.handle)[ctx.contextId];
}

NCCL_DEVICE_INLINE void* resolveRemotePeerVa(ncclGinAnvilSdmaGPUContext* rsCtx, ncclGinAnvilSdmaMemHandle* mh, int peer,
                                             size_t off) {
  ptrdiff_t stride = loadConst(&mh->vmmStride);
  if (stride != 0) {
    int rank = loadConst(&rsCtx->rank);
    uintptr_t base = loadConst(&mh->baseAddr);
    return reinterpret_cast<void*>(base + static_cast<ptrdiff_t>(peer - rank) * stride + off);
  }
  uintptr_t* remoteVas = loadConst(&mh->remote_vas);
  if (remoteVas != nullptr) {
    uintptr_t remote = loadConst(&remoteVas[peer]);
    if (remote != 0) return reinterpret_cast<void*>(remote + off);
  }
  return nullptr;
}

NCCL_DEVICE_INLINE uint64_t* remoteSignalAddr(ncclGinAnvilSdmaGPUContext* rsCtx, int peer, ncclGinSignal_t signalId) {
  uintptr_t* signalRemoteAddrs = loadConst(&rsCtx->signal_remote_addrs);
  if (signalRemoteAddrs != nullptr) {
    uintptr_t base = loadConst(&signalRemoteAddrs[peer]);
    if (base != 0) {
      return reinterpret_cast<uint64_t*>(base + static_cast<size_t>(signalId) * sizeof(uint64_t));
    }
  }
  return nullptr;
}

// A VA signal cell sits in a registered window at a GIN offset, so it resolves
// exactly like a put destination.
NCCL_DEVICE_INLINE uint64_t* remoteSignalAddr(ncclGinAnvilSdmaGPUContext* rsCtx, int peer,
                                              const ncclGinSignalDescriptor& signal) {
  if (signal.type == NCCL_GIN_SIGNAL_TYPE_INDEXED) return remoteSignalAddr(rsCtx, peer, signal.indexedSignal.signalId);
  if (signal.type != NCCL_GIN_SIGNAL_TYPE_VA) return nullptr;
  auto* mh = (ncclGinAnvilSdmaMemHandle*)signal.vaSignal.signalWindow;
  if (mh == nullptr) return nullptr;
  return reinterpret_cast<uint64_t*>(resolveRemotePeerVa(rsCtx, mh, peer, signal.vaSignal.signalOffset));
}

NCCL_DEVICE_INLINE uint64_t* remoteSdmaFusedSignalAddr(ncclGinAnvilSdmaGPUContext* rsCtx, int peer,
                                                       const ncclGinSignalDescriptor& signal) {
  // Same peer resolution as signalPeer, so fused and unfused signals hit the same cell.
  return remoteSignalAddr(rsCtx, peer, signal);
}

NCCL_DEVICE_INLINE bool useSdmaFusedSignal(ncclGinAnvilSdmaGPUContext* rsCtx, bool sdmaDataPath, bool hasSignal,
                                           bool hasCounter, ncclGinSignalOp_t signalOp) {
#if SDMA_IS_OSS7
  return anvilCtxValid(rsCtx) && sdmaDataPath && hasSignal && !hasCounter && signalOp == ncclGinSignalInc &&
         loadConst(&rsCtx->signals) != nullptr && loadConst(&rsCtx->signal_remote_addrs) != nullptr &&
         loadConst(&rsCtx->fusedSdmaSignal) != 0;
#else
  (void)rsCtx;
  (void)sdmaDataPath;
  (void)hasSignal;
  (void)hasCounter;
  (void)signalOp;
  return false;
#endif
}

// Callers must mark *after* the doorbell. That gives Flush the invariant "bit
// observed set => the descriptor is already on the queue", so a quiet() that
// sees the bit is guaranteed to drain it. Marking before the doorbell would let
// Flush clear a bit for a descriptor still inside ReserveQueueSpace.
NCCL_DEVICE_INLINE void markSdmaDirty(ncclGinAnvilSdmaGPUContext* rsCtx, int peer, int numCh, int effCh) {
  uint64_t* dirty = loadConst(&rsCtx->sdmaDirty);
  if (dirty == nullptr) return;
  const int bitIdx = peer * numCh + effCh;
  if (bitIdx < 0 || bitIdx >= kSdmaDirtyBitWidth) return;
  __scoped_atomic_fetch_or(dirty + bitIdx / 64, 1ULL << (bitIdx % 64), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}

NCCL_DEVICE_INLINE int effectiveChannel(ncclGinAnvilSdmaGPUContext* rsCtx, int blockId) {
  int numCh = loadConst(&rsCtx->numChannels);
  int baseCh = loadConst(&rsCtx->sdmaChannel);
  int stride = loadConst(&rsCtx->sdmaChannelStride);
  if (!stride) return baseCh;
  int warpId = __builtin_amdgcn_readfirstlane(threadIdx.x) / NCCL_WARP_SIZE;
  int nWarpsPerBlock = blockDim.x / NCCL_WARP_SIZE;
  if (nWarpsPerBlock <= 0) nWarpsPerBlock = 1;
  int slot = blockId * nWarpsPerBlock + warpId;
  return (baseCh + stride * slot) % numCh;
}

NCCL_DEVICE_INLINE ::sdma_anvil::SdmaQueueDeviceHandle* queueHandle(ncclGinAnvilSdmaGPUContext* rsCtx, int peer,
                                                                    int blockId) {
  int numCh = loadConst(&rsCtx->numChannels);
  int effCh = effectiveChannel(rsCtx, blockId);
  auto** handles = (::sdma_anvil::SdmaQueueDeviceHandle**)loadConst(&rsCtx->queueHandles);
  if (handles == nullptr) return nullptr;
  return loadConst(handles + peer * numCh + effCh);
}

// While puts are split (ranks share queues and splitMinBytes != 0), a put to one peer can also sit on
// the pooled queues its pieces go on (splitHandle), so once one has been split (splitPeerMarked)
// every "queues to this peer" drain covers those too.
NCCL_DEVICE_INLINE bool splitPoolActive(ncclGinAnvilSdmaGPUContext* rsCtx) {
  return loadConst(&rsCtx->splitSegments) > 1 && loadConst(&rsCtx->splitMinBytes) != 0 &&
         loadConst(&rsCtx->splitSlots) != nullptr && loadConst(&rsCtx->splitPeers) != nullptr &&
         loadConst(&rsCtx->queueHandles) != nullptr;
}

// Set after the pieces' doorbells, like markSdmaDirty, and never cleared, so a drain that sees the bit
// covers every earlier split put to the peer from any thread. Peers past the mask always count as split.
NCCL_DEVICE_INLINE void markSplitPeer(ncclGinAnvilSdmaGPUContext* rsCtx, int peer) {
  if (peer < 0 || peer >= kSdmaDirtyBitWidth) return;
  __scoped_atomic_fetch_or(loadConst(&rsCtx->splitPeers) + peer / 64, 1ULL << (peer % 64), __ATOMIC_RELAXED,
                           __MEMORY_SCOPE_DEVICE);
}

NCCL_DEVICE_INLINE bool splitPeerMarked(ncclGinAnvilSdmaGPUContext* rsCtx, int peer) {
  if (peer < 0 || peer >= kSdmaDirtyBitWidth) return true;
  const uint64_t peers =
    __scoped_atomic_load_n(loadConst(&rsCtx->splitPeers) + peer / 64, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  return (peers >> (peer % 64)) & 1ULL;
}

NCCL_DEVICE_INLINE int splitSegmentsFor(ncclGinAnvilSdmaGPUContext* rsCtx, size_t bytes) {
  if (!splitPoolActive(rsCtx) || bytes < loadConst(&rsCtx->splitMinBytes)) return 1;
  return loadConst(&rsCtx->splitSegments);
}

NCCL_DEVICE_INLINE ::sdma_anvil::SdmaQueueDeviceHandle* poolHandle(ncclGinAnvilSdmaGPUContext* rsCtx, int j,
                                                                   int* slotOut = nullptr) {
  auto** handles = (::sdma_anvil::SdmaQueueDeviceHandle**)loadConst(&rsCtx->queueHandles);
  const int slot = loadConst(loadConst(&rsCtx->splitSlots) + j);
  if (slotOut != nullptr) *slotOut = slot;
  return loadConst(handles + slot);
}

// The pooled queue piece `part` of every split put from this rank to `peer` goes on, from any thread.
NCCL_DEVICE_INLINE ::sdma_anvil::SdmaQueueDeviceHandle* splitHandle(ncclGinAnvilSdmaGPUContext* rsCtx, int peer,
                                                                    int part, int* slotOut = nullptr) {
  const int j = gin_sdma::ginSplitQueueIndex(peer, loadConst(&rsCtx->rank), loadConst(&rsCtx->nRanks),
                                             loadConst(&rsCtx->splitQueueCount), part);
  return poolHandle(rsCtx, j, slotOut);
}

// The peer's own queues are drained separately, so a split queue that is one of them is skipped.
NCCL_DEVICE_INLINE bool isPeerQueue(ncclGinAnvilSdmaGPUContext* rsCtx, int peer,
                                    const ::sdma_anvil::SdmaQueueDeviceHandle* h) {
  auto** handles = (::sdma_anvil::SdmaQueueDeviceHandle**)loadConst(&rsCtx->queueHandles);
  const int numCh = loadConst(&rsCtx->numChannels);
  for (int ch = 0; ch < numCh; ++ch) {
    if (loadConst(handles + peer * numCh + ch) == h) return true;
  }
  return false;
}

// The SDMA linear-copy count field is 30 bits (max 1 GiB), and a single fused copy+signal >=256 MiB
// stalls the engine on MI355X, so a put goes out in <= kGinPutSegBytes (128 MiB) segments on one
// in-order queue. A fused signal (finalSignal) rides the final segment, so it still means the whole
// put landed. The first segment gives up `lead` bytes (gin_sdma::ginPutLeadBytes, 0 for none). See
// gin_anvil_sdma_put_policy.h.
NCCL_DEVICE_INLINE void putSegmented(::sdma_anvil::SdmaQueueDeviceHandle* h, char* dst, char* src, size_t bytes,
                                     uint64_t* finalSignal = nullptr, size_t lead = 0) {
  const size_t segMax = gin_sdma::kGinPutSegBytes;
  const size_t nSeg = gin_sdma::ginPutLeadSegmentCount(bytes, segMax, lead);
  for (size_t si = 0; si < nSeg; ++si) {
    const gin_sdma::PutSegment seg = gin_sdma::ginPutLeadSegmentAt(bytes, segMax, lead, si);
    if (seg.isFinal && finalSignal != nullptr) {
      ::sdma_anvil::putSignal(*h, dst + seg.offset, src + seg.offset, seg.bytes, finalSignal);
    } else {
      ::sdma_anvil::put(*h, dst + seg.offset, src + seg.offset, seg.bytes);
    }
  }
}

// Posts one put as `parts` pieces on distinct pooled queues, each in its sub-round and piece 0's tail last,
// marking each queue's slot dirty after its doorbell. quietAfter drains them, as fenceBeforeSignal would.
NCCL_DEVICE_INLINE void splitPut(ncclGinAnvilSdmaGPUContext* rsCtx, int peer, char* dst, char* src, size_t bytes,
                                 int parts, bool quietAfter) {
  const int nRanks = loadConst(&rsCtx->nRanks);
  const int rank = loadConst(&rsCtx->rank);
  const int nq = loadConst(&rsCtx->splitQueueCount);
  const int myRound = gin_sdma::ginSplitPostRound(peer, rank, nRanks, nq);
  const int rounds = gin_sdma::ginSplitPostRounds(nRanks, nq);
  const gin_sdma::PutSegment opening = gin_sdma::ginSplitPartAt(bytes, parts, 0);
  const size_t tail = gin_sdma::ginSplitStaggerBytes(peer, rank, nRanks, nq, opening.bytes);
#pragma unroll 1
  for (int part = 0; part < parts; ++part) {
    gin_sdma::PutSegment piece = gin_sdma::ginSplitPartAt(bytes, parts, part);
    if (part == 0) piece.bytes -= tail;
#pragma unroll 1
    for (int round = 0; round < rounds; ++round) {
      int slot = 0;
      auto* h = (round == myRound && piece.bytes != 0) ? splitHandle(rsCtx, peer, part, &slot) : nullptr;
      if (h != nullptr) {
        putSegmented(h, dst + piece.offset, src + piece.offset, piece.bytes);
        markSdmaDirty(rsCtx, slot, /*numCh=*/1, /*effCh=*/0);
      }
      // Convergent, so the compiler keeps every round instead of folding the loop to the one
      // round that posts, which would let lanes of different rounds post together.
      __builtin_amdgcn_wave_barrier();
    }
  }
  if (tail != 0) {
    int slot = 0;
    auto* h = splitHandle(rsCtx, peer, 0, &slot);
    if (h != nullptr) {
      const size_t off = opening.offset + opening.bytes - tail;
      putSegmented(h, dst + off, src + off, tail);
      markSdmaDirty(rsCtx, slot, /*numCh=*/1, /*effCh=*/0);
    }
  }
  markSplitPeer(rsCtx, peer);
  if (!quietAfter) return;
#pragma unroll 1
  for (int part = 0; part < parts; ++part) {
    if (gin_sdma::ginSplitPartAt(bytes, parts, part).bytes == 0) continue;
    if (auto* h = splitHandle(rsCtx, peer, part)) ::sdma_anvil::quiet(*h);
  }
}

// Weak signals quiet only when this call itself posted SDMA: the signal orders
// its own payload and nothing earlier. Pure IPC puts (A2A small messages) touch
// no queue and skip quiet(). Strong signals take quietPeerQueues instead.
NCCL_DEVICE_INLINE bool needSdmaQuietBeforeSignal(ncclGinAnvilSdmaGPUContext* rsCtx, int peer, int blockId,
                                                  ::sdma_anvil::SdmaQueueDeviceHandle** handle,
                                                  bool issuedSdmaThisCall) {
  if (!issuedSdmaThisCall) return false;
  if (*handle == nullptr) *handle = queueHandle(rsCtx, peer, blockId);
  return *handle != nullptr;
}

NCCL_DEVICE_INLINE void signalPeer(ncclGinAnvilSdmaGPUContext* rsCtx, int peer, const ncclGinSignalDescriptor& signal,
                                   uint64_t value) {
  uint64_t* remoteSig = remoteSignalAddr(rsCtx, peer, signal);
  if (remoteSig == nullptr) return;
  // The remote add is relaxed, so the system release must run *before* it or
  // ipcPut stores can pass the signal cell. It is the only release on the
  // clean-queue IPC SignalInc path (skipFenceBeforeSignal drops the one in
  // fenceBeforeSignal).
  NCCL_GIN_THREADFENCE_SYSTEM();
  ipcFlatAtomicAddSys64(remoteSig, value);
}

NCCL_DEVICE_INLINE void fenceBeforeSignal(bool needSdmaQuiet, ::sdma_anvil::SdmaQueueDeviceHandle* handle) {
  // quiet() drains this peer/channel queue. Sub-threshold IPC stores are not
  // on that queue, so a system fence still orders them ahead of the signal.
  if (needSdmaQuiet && handle != nullptr) ::sdma_anvil::quiet(*handle);
  NCCL_GIN_THREADFENCE_SYSTEM();
}

// True when fenceBeforeSignal would only duplicate signalPeer's pre-atomic
// release. Clean-queue IPC SignalInc (small A2A) takes this path: skip the extra
// __threadfence_system, which is ~0.2us per peer (~1.6us on 8-GPU A2A).
NCCL_DEVICE_INLINE bool skipFenceBeforeSignal(bool needSdmaQuiet, bool hasSignal, bool hasCounter) {
  return !needSdmaQuiet && hasSignal && !hasCounter;
}

// Per-call path: no coop.sync() runs before this signal, so sdmaDirty cannot
// answer "every earlier put to this peer" here. A re-mark racing Flush's clear
// is lost (see quietOwnedSdmaDirtyBits), and another thread's put is not in
// this thread's bits. Drain every queue to the peer: after this call's own put
// for an unfused signal, before it for a fused one (see
// fenceBeforeStrongFusedSignal). The barrier does not use this path. It
// reports no strong-signal support, so fenceFlush (quietOwnedSdmaDirtyBits,
// then coop.sync()) plus a weak signal is the equivalent the barrier contract
// requires. Once a put to the peer has been split (splitPeerMarked) the queues
// to it also include the pooled queues its pieces go on, but no other pooled queue.
NCCL_DEVICE_INLINE void quietPeerQueues(ncclGinAnvilSdmaGPUContext* rsCtx, int peer) {
  auto** handles = (::sdma_anvil::SdmaQueueDeviceHandle**)loadConst(&rsCtx->queueHandles);
  if (handles == nullptr) return;
  int numCh = loadConst(&rsCtx->numChannels);
#pragma unroll 1
  for (int ch = 0; ch < numCh; ++ch) {
    auto* h = loadConst(handles + peer * numCh + ch);
    if (h != nullptr) ::sdma_anvil::quiet(*h);
  }
  if (!splitPoolActive(rsCtx) || !splitPeerMarked(rsCtx, peer)) return;
  const int parts = loadConst(&rsCtx->splitSegments);
#pragma unroll 1
  for (int part = 0; part < parts; ++part) {
    auto* h = splitHandle(rsCtx, peer, part);
    if (h != nullptr && !isPeerQueue(rsCtx, peer, h)) ::sdma_anvil::quiet(*h);
  }
}

// A fused putSignal orders only the payload queued behind it, so a strong one
// must first retire everything earlier: SDMA puts on any channel to this peer
// (quietPeerQueues) and this thread's IPC stores, which the engine's signal
// write does not wait for (system release, as signalPeer does before its
// atomic). The put itself is not waited on.
NCCL_DEVICE_INLINE void fenceBeforeStrongFusedSignal(ncclGinAnvilSdmaGPUContext* rsCtx, int peer) {
  quietPeerQueues(rsCtx, peer);
  NCCL_GIN_THREADFENCE_SYSTEM();
}

NCCL_DEVICE_INLINE void maybeFenceBeforeSignal(ncclGinAnvilSdmaGPUContext* rsCtx, int peer, int blockId,
                                               ::sdma_anvil::SdmaQueueDeviceHandle** handle,
                                               bool issuedSdmaThisCall, bool hasSignal, bool hasCounter,
                                               bool strongSignal) {
  if (hasSignal && strongSignal) {
    // signalPeer releases before the atomic. A fence here would only duplicate
    // that, and when the signal address is missing no signal is sent at all.
    quietPeerQueues(rsCtx, peer);
    return;
  }
  bool needSdmaQuiet = needSdmaQuietBeforeSignal(rsCtx, peer, blockId, handle, issuedSdmaThisCall);
  if (!skipFenceBeforeSignal(needSdmaQuiet, hasSignal, hasCounter)) {
    fenceBeforeSignal(needSdmaQuiet, *handle);
  }
}

// Bits of mask word `word` this thread owns, given its stride over the peer list.
// Peers past the mask width are skipped because markSdmaDirty never set them.
NCCL_DEVICE_INLINE uint64_t ownedSdmaDirtyMask(int nRanks, int numCh, int threadRank, int stride, int word = 0) {
  const int lo = word * 64;
  const int hi = lo + 64 < kSdmaDirtyBitWidth ? lo + 64 : kSdmaDirtyBitWidth;
  uint64_t owned = 0;
  for (int p = threadRank; p < nRanks; p += stride) {
    int first = p * numCh;
    int last = first + numCh;
    if (first >= hi) break;
    if (last <= lo) continue;
    if (first < lo) first = lo;
    if (last > hi) last = hi;
    const int n = last - first;
    owned |= ((n >= 64) ? ~0ULL : ((1ULL << n) - 1)) << (first - lo);
  }
  return owned;
}

// Each thread drains the peers it owns, then clears exactly the bits it
// drained. The owned mask is disjoint from every other thread's, so the drain
// stays parallel -- quiet() is hardware-latency bound, and serializing it
// across 8 peers costs far more than the extra atomic -- and no snapshot has to
// be broadcast, which ncclCoopAny cannot do anyway.
//
// The clear must follow the drain, not precede it. Several coops can flush the
// same context (a CTA-per-context binding gives them identical owned masks), so
// clearing first would let one coop observe a clean mask and return from Flush
// while another is still inside quiet(). Clearing afterwards keeps the
// invariant "bit clear => that queue is drained": a racing coop either still
// sees the bit and quiets the queue a second time, which is cheap and
// harmless, or sees it clear and is entitled to proceed.
//
// Because markSdmaDirty runs after the doorbell, an observed bit names a queue
// whose descriptor is already submitted, so quiet() drains it. A mark landing
// after the fetch_and keeps its bit set for the next Flush. One case the mask
// cannot express: a re-mark of the same peer/channel between the load and the
// fetch_and is cleared here, and is only covered if its doorbell rang before
// this quiet(). Distinguishing that needs a monotone per-queue submission
// counter rather than one bit.
NCCL_DEVICE_INLINE void quietOwnedSdmaDirtyBits(ncclGinAnvilSdmaGPUContext* rsCtx, uint64_t* sdmaDirty,
                                                int nRanks, int threadRank, int stride) {
  if (sdmaDirty == nullptr) return;
  auto** handles = (::sdma_anvil::SdmaQueueDeviceHandle**)loadConst(&rsCtx->queueHandles);
  int numCh = loadConst(&rsCtx->numChannels);
  if (numCh <= 0) return;

  const int words = sdmaDirtyWords(nRanks, numCh);
#pragma unroll 1
  for (int w = 0; w < words; ++w) {
    const uint64_t owned = ownedSdmaDirtyMask(nRanks, numCh, threadRank, stride, w);
    if (owned == 0) continue;
    // Plain load, not an RMW: a small-message A2A never marks, so the mask stays
    // zero and Flush touches no atomic at all on that path.
    const uint64_t dirty = __scoped_atomic_load_n(sdmaDirty + w, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) & owned;
    if (dirty == 0) continue;
    // Without a queue table there is nothing to drain, so drop every owned bit
    // rather than leave the mask reporting work no quiet() can ever retire.
    if (handles == nullptr) {
      __scoped_atomic_fetch_and(sdmaDirty + w, ~owned, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      continue;
    }
    // Bit p * numCh + ch is also that queue's index in handles[], and owned has
    // already dropped bits past kSdmaDirtyBitWidth.
    uint64_t rem = dirty;
#pragma unroll 1
    while (rem != 0) {
      const int bitIdx = w * 64 + __builtin_ctzll(rem);
      rem &= rem - 1;
      auto* h = loadConst(handles + bitIdx);
      if (h != nullptr) ::sdma_anvil::quiet(*h);
    }
    __scoped_atomic_fetch_and(sdmaDirty + w, ~dirty, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
}

NCCL_DEVICE_INLINE uint32_t dirtyChannelMask(const uint64_t (&dirty)[kSdmaDirtyWords], int peer, int numCh) {
  uint32_t mask = 0;
  for (int ch = 0; ch < numCh; ++ch) {
    int bitIdx = peer * numCh + ch;
    if (bitIdx < 0 || bitIdx >= kSdmaDirtyBitWidth) continue;
    if ((dirty[bitIdx / 64] >> (bitIdx % 64)) & 1ULL) mask |= 1u << ch;
  }
  return mask;
}

NCCL_DEVICE_INLINE ::sdma_anvil::SdmaQueueDeviceHandle* channelHandle(ncclGinAnvilSdmaGPUContext* rsCtx, int peer,
                                                                      int ch) {
  auto** handles = (::sdma_anvil::SdmaQueueDeviceHandle**)loadConst(&rsCtx->queueHandles);
  if (handles == nullptr) return nullptr;
  return loadConst(handles + peer * loadConst(&rsCtx->numChannels) + ch);
}

// Polls instead of calling quiet() so untimed callers still return on abort.
template <bool HasTimeout>
NCCL_DEVICE_INLINE ncclResult_t waitFlushed(::sdma_anvil::SdmaQueueDeviceHandle* handle, uint64_t target,
                                            uint32_t* abortFlag, uint64_t startCycle, uint64_t timeoutCycles) {
  using nccl::utility::testAbort;
  uint32_t steps = 0;
  while (!::sdma_anvil::isFlushed(*handle, target)) {
    if NCCL_IF_CONSTEXPR (HasTimeout) {
      if (clock64() - startCycle >= timeoutCycles) return ncclTimeout;
    }
    if (testAbort(abortFlag, steps)) return ncclSuccess;
  }
  return ncclSuccess;
}

template <bool HasTimeout>
NCCL_DEVICE_INLINE ncclResult_t drainChannels(ncclGinAnvilSdmaGPUContext* rsCtx, int peer, uint32_t channelMask,
                                              uint32_t* abortFlag, uint64_t startCycle, uint64_t timeoutCycles) {
  int numCh = loadConst(&rsCtx->numChannels);
  for (int ch = 0; ch < numCh; ++ch) {
    if ((channelMask & (1u << ch)) == 0) continue;
    auto* handle = channelHandle(rsCtx, peer, ch);
    if (handle == nullptr) continue;
    ncclResult_t ret =
      waitFlushed<HasTimeout>(handle, ::sdma_anvil::quietTarget(*handle), abortFlag, startCycle, timeoutCycles);
    if (ret != ncclSuccess) return ret;
  }
  return ncclSuccess;
}

// The latest write index at or below the queue's current one whose low bits match snap. It is never
// before the index snap was taken from, so no earlier put is missed, and never past what was posted.
// A queue that moved 2^kSdmaSnapBits or more since the snapshot also waits for some later work.
NCCL_DEVICE_INLINE uint64_t snapTarget(uint64_t live, uint64_t snap) {
  return live - ((live - snap) & kSdmaSnapMask);
}

NCCL_DEVICE_INLINE uint64_t snapOf(::sdma_anvil::SdmaQueueDeviceHandle* h) {
  return h == nullptr ? 0 : ::sdma_anvil::quietTarget(*h) & kSdmaSnapMask;
}

NCCL_DEVICE_INLINE void recordSplitRequest(ncclGinAnvilSdmaGPUContext* rsCtx, int peer,
                                           ncclGinAnvilSdmaRequest* request) {
  request->channelMask = kSdmaSplitRequest | static_cast<uint32_t>(snapOf(channelHandle(rsCtx, peer, 0)));
  uint64_t snaps = 0;
  const int segments = loadConst(&rsCtx->splitSegments);
  const int parts = segments < kSdmaSnapParts ? segments : kSdmaSnapParts;
  for (int part = 0; part < parts; ++part) snaps |= snapOf(splitHandle(rsCtx, peer, part)) << (kSdmaSnapBits * part);
  request->target = snaps;
}

// The peer's own queue, then the pooled queues its split pieces go on, each to the write index
// recordSplitRequest saw (pieces past kSdmaSnapParts to the live one).
template <bool HasTimeout>
NCCL_DEVICE_INLINE ncclResult_t drainSplitPeer(ncclGinAnvilSdmaGPUContext* rsCtx, const ncclGinAnvilSdmaRequest& req,
                                               uint32_t* abortFlag, uint64_t startCycle, uint64_t timeoutCycles) {
  if (auto* own = channelHandle(rsCtx, req.peer, 0)) {
    const uint64_t target = snapTarget(::sdma_anvil::quietTarget(*own), req.channelMask & kSdmaSnapMask);
    ncclResult_t ret = waitFlushed<HasTimeout>(own, target, abortFlag, startCycle, timeoutCycles);
    if (ret != ncclSuccess) return ret;
  }
  if (!splitPoolActive(rsCtx)) return ncclSuccess;
  const int parts = loadConst(&rsCtx->splitSegments);
  for (int part = 0; part < parts; ++part) {
    auto* handle = splitHandle(rsCtx, req.peer, part);
    if (handle == nullptr || isPeerQueue(rsCtx, req.peer, handle)) continue;
    const uint64_t live = ::sdma_anvil::quietTarget(*handle);
    const uint64_t target =
      part < kSdmaSnapParts ? snapTarget(live, (req.target >> (kSdmaSnapBits * part)) & kSdmaSnapMask) : live;
    ncclResult_t ret = waitFlushed<HasTimeout>(handle, target, abortFlag, startCycle, timeoutCycles);
    if (ret != ncclSuccess) return ret;
  }
  return ncclSuccess;
}

template <bool HasTimeout>
NCCL_DEVICE_INLINE ncclResult_t waitRequest(ncclGinCtx ctx, ncclGinRequest_t& request, uint32_t* abortFlag,
                                            uint64_t timeoutCycles) {
  auto& req = reinterpret_cast<ncclGinAnvilSdmaRequest&>(request);
  ncclGinAnvilSdmaGPUContext* rsCtx = anvilGpuCtx(ctx);
  ncclResult_t ret = ncclSuccess;
  if (req.channelMask != 0 && anvilCtxValid(rsCtx)) {
    uint64_t startCycle = HasTimeout ? clock64() : 0;
    if (req.channelMask & kSdmaSplitRequest) {
      ret = drainSplitPeer<HasTimeout>(rsCtx, req, abortFlag, startCycle, timeoutCycles);
    } else if (req.target == kSdmaLiveTarget) {
      ret = drainChannels<HasTimeout>(rsCtx, req.peer, req.channelMask, abortFlag, startCycle, timeoutCycles);
    } else if (auto* handle = channelHandle(rsCtx, req.peer, __builtin_ctz(req.channelMask))) {
      ret = waitFlushed<HasTimeout>(handle, req.target, abortFlag, startCycle, timeoutCycles);
    }
  }
  NCCL_GIN_THREADFENCE_SYSTEM();
  return ret;
}

// Coop types PutCoop makes a put for: more than one thread, the first WARP_SIZE ranks all in rank 0's
// wave. Rank 0's fence before the signal waits only for its own wave's stores, so a type that may order
// its ranks otherwise (a user's class, or ncclCoopAny, which can hold one) must not copy by lanes.
template <typename Coop>
struct PutCoopTakes : std::false_type {};
template <int nThreads>
struct PutCoopTakes<ncclCoopTile<nThreads>> : std::integral_constant<bool, (nThreads > 1)> {};
template <>
struct PutCoopTakes<ncclCoopLanes> : std::true_type {};
template <>
struct PutCoopTakes<ncclCoopWarpSpan> : std::true_type {};
template <>
struct PutCoopTakes<ncclCoopCta> : std::true_type {};

// Lanes that copy a coop put: ranks [0, n), all in rank 0's wave.
template <typename Coop>
NCCL_DEVICE_INLINE int putCoopLanes(Coop coop) {
  if (!PutCoopTakes<Coop>::value) return 1;
  return coop.size() < WARP_SIZE ? coop.size() : WARP_SIZE;
}

// Put copies with ipcPut at or below the SDMA threshold, or with no queue to the peer (looked up into *handle).
NCCL_DEVICE_INLINE bool putUsesIpc(ncclGinAnvilSdmaGPUContext* rsCtx, int peer, int blockId, size_t bytes,
                                   ::sdma_anvil::SdmaQueueDeviceHandle** handle) {
  if (bytes <= loadConst(&rsCtx->sdmaThreshold)) return true;
  *handle = queueHandle(rsCtx, peer, blockId);
  return *handle == nullptr;
}

// Put's SDMA copy. Returns whether the signal rode it; *issuedSdma is whether it went whole on the peer's queue.
NCCL_DEVICE_INLINE bool putSdma(ncclGinAnvilSdmaGPUContext* rsCtx, ::sdma_anvil::SdmaQueueDeviceHandle* handle,
                                int peer, int blockId, char* dstAddr, char* srcAddr, size_t bytes,
                                const ncclGinSignalDescriptor& signal, ncclGinSignalOp_t signalOp, bool hasCounter,
                                bool* issuedSdma) {
  const bool hasSignal = signal.type != NCCL_GIN_SIGNAL_TYPE_NONE;
  const bool strongSignal = hasSignal && signal.isStrong;
  uint64_t* remoteSig = nullptr;
  bool sdmaFusedSignal = false;
  if (useSdmaFusedSignal(rsCtx, /*sdmaDataPath=*/true, hasSignal, hasCounter, signalOp)) {
    remoteSig = remoteSdmaFusedSignalAddr(rsCtx, peer, signal);
    if (remoteSig != nullptr) sdmaFusedSignal = true;
  }
  if (sdmaFusedSignal && strongSignal) fenceBeforeStrongFusedSignal(rsCtx, peer);
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  // A fused signal rides the last copy of one queue, so a fused put stays whole.
  const int splitParts = sdmaFusedSignal ? 1 : splitSegmentsFor(rsCtx, bytes);
  if (splitParts > 1) {
    // A strong signal drains every queue to the peer below (quietPeerQueues), these pieces'
    // included, so only a weak signal or a counter needs them drained here.
    splitPut(rsCtx, peer, dstAddr, srcAddr, bytes, splitParts, (hasSignal || hasCounter) && !strongSignal);
  } else {
    *issuedSdma = true;
    // numChannels is forced to 1, so the peer's queue is in order and the explicit
    // SignalInc below (when the copy is not fused) also follows the whole put. The lead shortens
    // a longer put's first segment so one sender's queues cross segment boundaries at different
    // times; split pieces are staggered by splitPut instead.
    const size_t lead = gin_sdma::ginPutLeadBytes(bytes, gin_sdma::kGinPutSegBytes, peer, loadConst(&rsCtx->rank),
                                                  loadConst(&rsCtx->nRanks));
    putSegmented(handle, dstAddr, srcAddr, bytes, sdmaFusedSignal ? remoteSig : nullptr, lead);
    markSdmaDirty(rsCtx, peer, loadConst(&rsCtx->numChannels), effectiveChannel(rsCtx, blockId));
  }
  return sdmaFusedSignal;
}

// Put's signal and counter, when the signal did not ride the SDMA copy.
NCCL_DEVICE_INLINE void putSignalAndCount(ncclGinAnvilSdmaGPUContext* rsCtx, int peer, int blockId,
                                          ::sdma_anvil::SdmaQueueDeviceHandle** handle, bool issuedSdmaThisCall,
                                          const ncclGinSignalDescriptor& signal, ncclGinSignalOp_t signalOp,
                                          uint64_t signalOpArg, bool hasCounter, ncclGinCounter_t counterId) {
  const bool hasSignal = signal.type != NCCL_GIN_SIGNAL_TYPE_NONE;
  maybeFenceBeforeSignal(rsCtx, peer, blockId, handle, issuedSdmaThisCall, hasSignal, hasCounter,
                         hasSignal && signal.isStrong);
  if (hasSignal) signalPeer(rsCtx, peer, signal, signalOp == ncclGinSignalInc ? 1 : signalOpArg);
  if (hasCounter) atomicAdd((unsigned long long*)&loadConst(&rsCtx->counters)[counterId], 1ULL);
}

}  // namespace detail
}  // namespace anvil
}  // namespace gin
}  // namespace nccl

template <>
struct ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, bool hasWins, ncclGinWindow_t dstWin,
                                      size_t dstOff, ncclGinWindow_t srcWin, size_t srcOff, size_t bytes,
                                      ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                      bool hasCounter, ncclGinCounter_t counterId, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, cuda::thread_scope required,
                                      cuda::thread_scope given, uint32_t optFlags = ncclGinOptFlagsDefault) {
    using nccl::gin::anvil::detail::anvilCtxValid;
    using nccl::gin::anvil::detail::putSdma;
    using nccl::gin::anvil::detail::putSignalAndCount;
    using nccl::gin::anvil::detail::putUsesIpc;
    using nccl::gin::anvil::detail::resolveRemotePeerVa;
    using nccl::gin::anvil::ipcPut;
    using nccl::utility::loadConst;
    bool hasSignal = signal.type != NCCL_GIN_SIGNAL_TYPE_NONE;

    if (coop.thread_rank() != 0) return;

    ncclGinAnvilSdmaGPUContext* rsCtx = nccl::gin::anvil::detail::anvilGpuCtx(ctx);
    if (!anvilCtxValid(rsCtx)) return;
    const int blockId = blockIdx.x + blockIdx.y * gridDim.x;

    // HIP thread_scope (hip_compat.h): system is the MAX value, so a caller that
    // only guaranteed a weaker scope has given < required -> add a system fence.
    if ((required == cuda::thread_scope_system) && (given < required)) {
      NCCL_GIN_THREADFENCE_SYSTEM();
    }

    ::sdma_anvil::SdmaQueueDeviceHandle* handle = nullptr;
    const bool useIpcPut = hasWins && putUsesIpc(rsCtx, peer, blockId, bytes, &handle);
    bool issuedSdmaThisCall = false;
    bool sdmaFusedSignal = false;

    if (hasWins) {
      ncclGinAnvilSdmaMemHandle* dstMh = (ncclGinAnvilSdmaMemHandle*)dstWin;
      ncclGinAnvilSdmaMemHandle* srcMh = (ncclGinAnvilSdmaMemHandle*)srcWin;
      void* srcAddr = reinterpret_cast<void*>(loadConst(&srcMh->baseAddr) + srcOff);

      if (useIpcPut) {
        void* dstAddr = resolveRemotePeerVa(rsCtx, dstMh, peer, dstOff);
        if (dstAddr != nullptr && srcAddr != nullptr) {
          ipcPut(dstAddr, srcAddr, bytes);
        }
      } else if (handle != nullptr) {
        void* dstAddr = resolveRemotePeerVa(rsCtx, dstMh, peer, dstOff);
        if (dstAddr != nullptr && srcAddr != nullptr) {
          sdmaFusedSignal = putSdma(rsCtx, handle, peer, blockId, static_cast<char*>(dstAddr),
                                    static_cast<char*>(srcAddr), bytes, signal, signalOp, hasCounter,
                                    &issuedSdmaThisCall);
        }
      }
    }

    if ((hasSignal || hasCounter) && !sdmaFusedSignal) {
      putSignalAndCount(rsCtx, peer, blockId, &handle, issuedSdmaThisCall, signal, signalOp, signalOpArg, hasCounter,
                        counterId);
    }
  }
};

// Put of more than 128 B from a multi-thread NCCL coop (PutCoopTakes): its ipcPut copy split over the lanes of
// coop rank 0's wave, or its SDMA copy from rank 0, which is not declined to Put since Put would load the context
// again. Either way rank 0 then signals as Put does.
template <>
struct ncclGinApi_PutCoop<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  static constexpr size_t kPutCoopMinBytes = 128;

  template <typename Coop>
  NCCL_DEVICE_INLINE static bool call(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t dstWin, size_t dstOff,
                                      ncclGinWindow_t srcWin, size_t srcOff, size_t bytes,
                                      ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                      bool hasCounter, ncclGinCounter_t counterId, cuda::thread_scope required,
                                      cuda::thread_scope given) {
    using nccl::gin::anvil::detail::anvilCtxValid;
    using nccl::gin::anvil::detail::putSdma;
    using nccl::gin::anvil::detail::putSignalAndCount;
    using nccl::gin::anvil::detail::putUsesIpc;
    using nccl::gin::anvil::detail::resolveRemotePeerVa;
    using nccl::utility::loadConst;
    if (!nccl::gin::anvil::detail::PutCoopTakes<Coop>::value) return false;
    // Up to 128 B one thread already loads it all before its first store. Tested before any load.
    if (bytes <= kPutCoopMinBytes) return false;
    ncclGinAnvilSdmaGPUContext* rsCtx = nccl::gin::anvil::detail::anvilGpuCtx(ctx);
    if (!anvilCtxValid(rsCtx)) return true;  // As Put: nothing.
    const int blockId = blockIdx.x + blockIdx.y * gridDim.x;
    ::sdma_anvil::SdmaQueueDeviceHandle* handle = nullptr;
    const bool useIpcPut = putUsesIpc(rsCtx, peer, blockId, bytes, &handle);
    ncclGinAnvilSdmaMemHandle* dstMh = (ncclGinAnvilSdmaMemHandle*)dstWin;
    ncclGinAnvilSdmaMemHandle* srcMh = (ncclGinAnvilSdmaMemHandle*)srcWin;
    void* dstAddr = resolveRemotePeerVa(rsCtx, dstMh, peer, dstOff);
    void* srcAddr = reinterpret_cast<void*>(loadConst(&srcMh->baseAddr) + srcOff);
    const bool hasData = dstAddr != nullptr && srcAddr != nullptr;  // else, as Put, only the signal and counter
    // As Put: a caller that gave a weaker scope than required gets a system fence.
    const bool fence = (required == cuda::thread_scope_system) && (given < required);
    const int rank = coop.thread_rank();

    if (!useIpcPut || !hasData) {
      if (rank == 0) {
        if (fence) NCCL_GIN_THREADFENCE_SYSTEM();
        bool issuedSdma = false;
        bool fused = false;
        if (hasData) {
          fused = putSdma(rsCtx, handle, peer, blockId, static_cast<char*>(dstAddr), static_cast<char*>(srcAddr),
                          bytes, signal, signalOp, hasCounter, &issuedSdma);
        }
        if ((signal.type != NCCL_GIN_SIGNAL_TYPE_NONE || hasCounter) && !fused) {
          putSignalAndCount(rsCtx, peer, blockId, &handle, issuedSdma, signal, signalOp, signalOpArg, hasCounter,
                            counterId);
        }
      }
      return true;
    }

    // Here, not before: coop.size() of an ncclCoopCta reads the dispatch packet.
    const int nLanes = nccl::gin::anvil::detail::putCoopLanes(coop);
    if (rank < nLanes) {
      if (fence) NCCL_GIN_THREADFENCE_SYSTEM();
      nccl::gin::anvil::ipcPutLanes(dstAddr, srcAddr, bytes, rank, nLanes);
    }
    if (signal.type == NCCL_GIN_SIGNAL_TYPE_NONE && !hasCounter) return true;
    // Orders the lanes' stores before rank 0's fence in the memory model.
    coop.sync();
    if (rank == 0) {
      putSignalAndCount(rsCtx, peer, blockId, &handle, /*issuedSdmaThisCall=*/false, signal, signalOp, signalOpArg,
                        hasCounter, counterId);
    }
    return true;
  }
};

template <>
struct ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  template <typename Coop, typename T>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t dstWin, size_t dstOff,
                                      T srcVal, ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                      cuda::thread_scope required, cuda::thread_scope given,
                                      uint32_t optFlags = ncclGinOptFlagsDefault) {
    using nccl::gin::anvil::detail::anvilCtxValid;
    using nccl::gin::anvil::detail::maybeFenceBeforeSignal;
    using nccl::gin::anvil::detail::resolveRemotePeerVa;
    using nccl::gin::anvil::detail::signalPeer;
    using nccl::gin::anvil::ipcPutScalar;
    bool hasSignal = signal.type != NCCL_GIN_SIGNAL_TYPE_NONE;
    bool strongSignal = hasSignal && signal.isStrong;

    if (coop.thread_rank() != 0) return;

    ncclGinAnvilSdmaGPUContext* rsCtx = nccl::gin::anvil::detail::anvilGpuCtx(ctx);
    if (!anvilCtxValid(rsCtx)) return;
    const int blockId = blockIdx.x + blockIdx.y * gridDim.x;
    ncclGinAnvilSdmaMemHandle* dstMh = (ncclGinAnvilSdmaMemHandle*)dstWin;

    // HIP thread_scope (hip_compat.h): system is the MAX value, so a caller that
    // only guaranteed a weaker scope has given < required -> add a system fence.
    if ((required == cuda::thread_scope_system) && (given < required)) {
      NCCL_GIN_THREADFENCE_SYSTEM();
    }

    // srcVal is in this thread's private memory, which the SDMA engine cannot read, so the value
    // is always stored directly, whatever sdmaThreshold says.
    void* dstAddr = resolveRemotePeerVa(rsCtx, dstMh, peer, dstOff);
    if (dstAddr != nullptr) {
      ipcPutScalar(dstAddr, &srcVal, sizeof(T));
    }

    if (hasSignal) {
      ::sdma_anvil::SdmaQueueDeviceHandle* handle = nullptr;
      maybeFenceBeforeSignal(rsCtx, peer, blockId, &handle, /*issuedSdmaThisCall=*/false, /*hasSignal=*/true,
                             /*hasCounter=*/false, strongSignal);
      if (signalOp == ncclGinSignalInc) signalOpArg = 1;
      signalPeer(rsCtx, peer, signal, signalOpArg);
    }
  }
};

template <>
struct ncclGinApi_GetCounterPtr<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx ctx, ncclGinCounter_t counterId) {
    ncclGinAnvilSdmaGPUContext* rsCtx = nccl::gin::anvil::detail::anvilGpuCtx(ctx);
    if (!nccl::gin::anvil::detail::anvilCtxValid(rsCtx)) return {nullptr, 0};
    return {nccl::utility::loadConst(&rsCtx->counters) + counterId, 0};
  }
};

template <>
struct ncclGinApi_ResetCounter<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinCounter_t counterId) {
    ncclGinAnvilSdmaGPUContext* rsCtx = nccl::gin::anvil::detail::anvilGpuCtx(ctx);
    if (!nccl::gin::anvil::detail::anvilCtxValid(rsCtx)) return;
    uint64_t* counters = nccl::utility::loadConst(&rsCtx->counters);
    if (counters != nullptr) counters[counterId] = 0;
  }
};

template <>
struct ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx ctx, ncclGinSignal_t signalId) {
    using nccl::gin::anvil::detail::anvilCtxValid;
    using nccl::utility::loadConst;
    ncclGinAnvilSdmaGPUContext* rsCtx = nccl::gin::anvil::detail::anvilGpuCtx(ctx);
    assert(anvilCtxValid(rsCtx));
    uint64_t* signals = loadConst(&rsCtx->signals);
    assert(signals != nullptr);
    return {signals + signalId, 0};
  }
};

template <>
struct ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinSignalDescriptor signal) {
    ncclGinAnvilSdmaGPUContext* rsCtx = nccl::gin::anvil::detail::anvilGpuCtx(ctx);
    if (!nccl::gin::anvil::detail::anvilCtxValid(rsCtx)) return;
    if (signal.type == NCCL_GIN_SIGNAL_TYPE_INDEXED) {
      uint64_t* signals = nccl::utility::loadConst(&rsCtx->signals);
      if (signals != nullptr) signals[signal.indexedSignal.signalId] = 0;
    } else if (signal.type == NCCL_GIN_SIGNAL_TYPE_VA) {
      auto* mh = (ncclGinAnvilSdmaMemHandle*)signal.vaSignal.signalWindow;
      if (mh == nullptr) return;
      uintptr_t base = nccl::utility::loadConst(&mh->baseAddr);
      if (base != 0) *reinterpret_cast<uint64_t*>(base + signal.vaSignal.signalOffset) = 0;
    }
  }
};

template <>
struct ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                      cuda::memory_order ord, uint32_t* abortFlag) {
    (void)hasDescriptor;
    (void)descriptor;
    (void)ord;
    (void)abortFlag;
    using nccl::utility::loadConst;
    ncclGinAnvilSdmaGPUContext* rsCtx = nccl::gin::anvil::detail::anvilGpuCtx(ctx);
    if (!nccl::gin::anvil::detail::anvilCtxValid(rsCtx)) {
      __threadfence_system();
      return;
    }
    uint64_t* sdmaDirty = loadConst(&rsCtx->sdmaDirty);
    nccl::gin::anvil::detail::quietOwnedSdmaDirtyBits(rsCtx, sdmaDirty, ctx.nRanks, coop.thread_rank(),
                                                      coop.size());
    coop.sync();
    __threadfence_system();
  }
  template <typename Coop>
  NCCL_DEVICE_INLINE static ncclResult_t call(ncclGinCtx ctx, Coop coop, bool hasDescriptor,
                                              ncclGinDescriptorSmem* descriptor, cuda::memory_order ord,
                                              uint32_t* abortFlag, uint64_t timeoutCycles) {
    (void)hasDescriptor;
    (void)descriptor;
    (void)ord;
    using nccl::gin::anvil::detail::anvilCtxValid;
    using nccl::gin::anvil::detail::anySdmaDirty;
    using nccl::gin::anvil::detail::dirtyChannelMask;
    using nccl::gin::anvil::detail::drainChannels;
    using nccl::gin::anvil::detail::kSdmaDirtyWords;
    using nccl::gin::anvil::detail::loadSdmaDirty;
    using nccl::utility::loadConst;
    ncclGinAnvilSdmaGPUContext* rsCtx = nccl::gin::anvil::detail::anvilGpuCtx(ctx);
    uint64_t* sdmaDirty = anvilCtxValid(rsCtx) ? loadConst(&rsCtx->sdmaDirty) : nullptr;
    ncclResult_t ret = ncclSuccess;
    if (sdmaDirty != nullptr) {
      uint64_t startCycle = clock64();
      int numCh = loadConst(&rsCtx->numChannels);
      uint64_t dirty[kSdmaDirtyWords];
      loadSdmaDirty(sdmaDirty, ctx.nRanks, numCh, dirty);
      uint64_t drained[kSdmaDirtyWords] = {};
      const bool anyDirty = anySdmaDirty(dirty);
#pragma unroll 1
      for (int p = coop.thread_rank(); anyDirty && p < ctx.nRanks; p += coop.size()) {
        uint32_t mask = dirtyChannelMask(dirty, p, numCh);
        if (mask == 0) continue;
        ret = drainChannels</*HasTimeout=*/true>(rsCtx, p, mask, abortFlag, startCycle, timeoutCycles);
        if (ret != ncclSuccess) break;
        for (uint32_t rem = mask; rem != 0; rem &= rem - 1) {
          const int bitIdx = p * numCh + __builtin_ctz(rem);
          drained[bitIdx / 64] |= 1ULL << (bitIdx % 64);
        }
      }
      // A thread can stop early on timeout, so each one clears only the bits it drained.
      for (int w = 0; w < kSdmaDirtyWords; ++w) {
        if (drained[w] != 0)
          __scoped_atomic_fetch_and(sdmaDirty + w, ~drained[w], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      }
    }
    __threadfence_system();
    return ret;
  }
};

template <>
struct ncclGinApi_Get<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t remoteWin,
                                      size_t remoteOff, ncclGinWindow_t localWin, size_t localOff, size_t bytes,
                                      bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                      uint32_t optFlags = ncclGinOptFlagsDefault) {
    (void)hasDescriptor;
    (void)descriptor;
    (void)optFlags;
    using nccl::gin::anvil::detail::anvilCtxValid;
    using nccl::gin::anvil::detail::effectiveChannel;
    using nccl::gin::anvil::detail::markSdmaDirty;
    using nccl::gin::anvil::detail::queueHandle;
    using nccl::gin::anvil::detail::resolveRemotePeerVa;
    using nccl::gin::anvil::ipcPut;
    using nccl::utility::loadConst;

    if (coop.thread_rank() != 0 || bytes == 0) return;

    ncclGinAnvilSdmaGPUContext* rsCtx = nccl::gin::anvil::detail::anvilGpuCtx(ctx);
    if (!anvilCtxValid(rsCtx)) return;
    const int blockId = blockIdx.x + blockIdx.y * gridDim.x;
    ncclGinAnvilSdmaMemHandle* remoteMh = (ncclGinAnvilSdmaMemHandle*)remoteWin;
    ncclGinAnvilSdmaMemHandle* localMh = (ncclGinAnvilSdmaMemHandle*)localWin;
    if (remoteMh == nullptr || localMh == nullptr) return;
    void* remoteSrc = resolveRemotePeerVa(rsCtx, remoteMh, peer, remoteOff);
    void* localDst = reinterpret_cast<void*>(loadConst(&localMh->baseAddr) + localOff);
    // Pre-PR Get trapped here. Returning would let a following Get-fenced
    // barrier complete over a stale local buffer. AICOMRCCL-2241 is still the
    // host-side registration fix; this path must not look like success.
    if (remoteSrc == nullptr || localDst == nullptr) __builtin_trap();

    size_t threshold = loadConst(&rsCtx->sdmaThreshold);
    auto* handle = bytes > threshold ? queueHandle(rsCtx, peer, blockId) : nullptr;
    if (handle == nullptr) {
      ipcPut(localDst, remoteSrc, bytes);
      return;
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    const size_t segMax = gin_sdma::kGinPutSegBytes;
    const size_t nSeg = gin_sdma::ginPutSegmentCount(bytes, segMax);
    for (size_t si = 0; si < nSeg; ++si) {
      const gin_sdma::PutSegment seg = gin_sdma::ginPutSegmentAt(bytes, segMax, si);
      void* segDst = static_cast<void*>(static_cast<char*>(localDst) + seg.offset);
      void* segSrc = static_cast<void*>(static_cast<char*>(remoteSrc) + seg.offset);
      ::sdma_anvil::put(*handle, segDst, segSrc, seg.bytes);
    }
    markSdmaDirty(rsCtx, peer, loadConst(&rsCtx->numChannels), effectiveChannel(rsCtx, blockId));
  }
};

template <>
struct ncclGinApi_FlushAsync<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, int peer, ncclGinRequest_t* outRequest, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, uint32_t optFlags) {
    (void)hasDescriptor;
    (void)descriptor;
    (void)optFlags;
    using nccl::gin::anvil::detail::channelHandle;
    using nccl::gin::anvil::detail::kSdmaLiveTarget;
    using nccl::utility::loadConst;
    auto* request = reinterpret_cast<nccl::gin::anvil::detail::ncclGinAnvilSdmaRequest*>(outRequest);
    request->peer = peer;
    request->channelMask = 0;
    request->target = 0;

    ncclGinAnvilSdmaGPUContext* rsCtx = nccl::gin::anvil::detail::anvilGpuCtx(ctx);
    if (nccl::gin::anvil::detail::anvilCtxValid(rsCtx)) {
      const int numCh = loadConst(&rsCtx->numChannels);
      uint64_t dirty[nccl::gin::anvil::detail::kSdmaDirtyWords];
      nccl::gin::anvil::detail::loadSdmaDirty(loadConst(&rsCtx->sdmaDirty), ctx.nRanks, numCh, dirty);
      // A split put to this peer marked the pooled queues it used, not the peer's bit.
      if (nccl::gin::anvil::detail::splitPoolActive(rsCtx) && nccl::gin::anvil::detail::splitPeerMarked(rsCtx, peer)) {
        if (nccl::gin::anvil::detail::anySdmaDirty(dirty))
          nccl::gin::anvil::detail::recordSplitRequest(rsCtx, peer, request);
        return;
      }
      uint32_t mask = nccl::gin::anvil::detail::dirtyChannelMask(dirty, peer, numCh);
      request->channelMask = mask;
      if (__builtin_popcount(mask) > 1) {
        request->target = kSdmaLiveTarget;
      } else if (mask != 0) {
        auto* handle = channelHandle(rsCtx, peer, __builtin_ctz(mask));
        if (handle != nullptr) request->target = ::sdma_anvil::quietTarget(*handle);
      }
    }
  }
};

template <>
struct ncclGinApi_Wait<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinRequest_t& request, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, cuda::memory_order ord, uint32_t* abortFlag) {
    (void)hasDescriptor;
    (void)descriptor;
    (void)ord;
    (void)nccl::gin::anvil::detail::waitRequest</*HasTimeout=*/false>(ctx, request, abortFlag, 0);
  }
  NCCL_DEVICE_INLINE static ncclResult_t call(ncclGinCtx ctx, ncclGinRequest_t& request, bool hasDescriptor,
                                              ncclGinDescriptorSmem* descriptor, cuda::memory_order ord,
                                              uint32_t* abortFlag, uint64_t timeoutCycles) {
    (void)hasDescriptor;
    (void)descriptor;
    (void)ord;
    return nccl::gin::anvil::detail::waitRequest</*HasTimeout=*/true>(ctx, request, abortFlag, timeoutCycles);
  }
};

// Strong signals are honoured per call (quietPeerQueues). This still reports
// false: a Put-fenced barrier does one fenceFlush, whose drain is
// quietOwnedSdmaDirtyBits, then sends weak signals. That is the
// flush-plus-weak equivalent of a strong signal, and it avoids draining every
// queue again inside each barrier signal.
template <>
struct ncclGinApi_SupportsStrongSignal<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  NCCL_DEVICE_INLINE static bool call(ncclGinCtx) {
    return false;
  }
};

// A signal does not order earlier Puts; keep the per-peer flush.
template <>
struct ncclGinApi_FlushesAllPutsOnAnySignal<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  NCCL_DEVICE_INLINE static bool call(ncclGinCtx) {
    return false;
  }
};

// Mirrors ginAnvilGetGinProperties()'s barrierOptions on the host side.
template <>
struct ncclGinApi_BarrierOptions<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  NCCL_DEVICE_INLINE static ncclGinBarrierOptions_t call(ncclGinCtx) {
    return NCCL_GIN_BARRIER_DEFAULT;
  }
};

#endif
