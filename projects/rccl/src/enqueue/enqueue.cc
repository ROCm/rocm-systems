/*************************************************************************
 * Copyright (c) 2017-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "enqueue.h"
#include "argcheck.h"
#include "coll_net.h"
#include "graph/topo.h"
#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>
#include <hip/hip_ext.h>
#include "gdrwrap.h"
#include "bootstrap.h"
#include <cstring>
#include "channel.h"
#include "rocmwrap.h"
#include "rccl_vars.h"
#include "rccl_arch_thresholds.h"
#include "profiler.h"
#include "transport.h"
#include "register_inline.h"
#include "ce_coll.h"
#include "nvtx.h"
#include "scheduler.h"
#include "common.h"
#include "api_trace.h"
#include "rccl_common.h"
#include "archinfo.h"
#include "warp_speed_plan.h"
#include "rccl_float8.h"
#include "net.h"
#include "compiler.h"
#include "rma/rma.h"
#include "sym_kernels.h"
#include "config/collconfig.h"
#include "config/algorithm_registry.h"
#include "coll_sizes.h"

#include <cstring> // std::memcpy
#include <cinttypes> // PRIx64
#include <cfloat> // FLT_MAX
#include "latency_profiler/CollTraceFunc.h"

#ifdef ENABLE_ROCSHMEM
#include <rocshmem/rocshmem.hpp>
#endif

#include "compiler.h"
#include "dev_runtime.h"
using namespace rccl;

struct ncclKernelMatch {
  void* kernelFn;
  bool specialized;
};

#define ncclGetKernelIndex(p_comm) ((p_comm)->unroll)
static ncclKernelMatch const ncclKerns[6] = {
  {(void*)ncclDevKernel_Generic_1, true},  {(void*)ncclDevKernel_Generic_2, true},
  {(void*)ncclDevKernel_Generic_4, true},  {(void*)ncclDevKernel_Generic_8, true},
  {(void*)ncclDevKernel_Generic_16, true}, {(void*)ncclDevKernel_Generic_32, true}
};

/* Host mirror of device side NCCL_LL128_SHMEM_ELEMS_PER_THREAD. Must match the arch gate in
 * device.h; gfx1250 reports cudaArch 1250 (100 * major + 10 * minor). */
constexpr int rcclLL128ShmemElemsPerThread(int cudaArch) { return cudaArch == 1250 ? 32 : 8; }

/* Copy of ncclShmemScratchWarpSize */
constexpr int rcclShmemScratchWarpSize(int cudaArch = NCCL_CUDA_ARCH, int WarpSize = 32) {
  return (max_constexpr<int>(
            /*LL    */ 0,
            /*LL128 */ (rcclLL128ShmemElemsPerThread(cudaArch) * WarpSize) * sizeof(uint64_t),
            /*SIMPLE*/ (ncclCollUnroll(cudaArch) * WarpSize + 1) * 16,
      // NVLS needs an extra 16B to read unaligned data.
            /*NVLS  */ WarpSize * (cudaArch >= 900 ? ncclNvlsUnrollBytes(cudaArch) : 0) + 16) +
          15) &
         -16; // pad to 16 bytes
}

/* Copy of ncclShmemDynamicSize */
constexpr int rcclShmemDynamicSize(int cudaArch = NCCL_CUDA_ARCH, int WarpSize = 32) {
#ifdef RCCL_DEVICE_LINKER
  // In device-linker builds the scratch/ncclShmem are static __shared__ (see device/common.h);
  // requesting it as dynamic shmem too would double-count and overflow the per-block LDS budget.
  (void)cudaArch;
  (void)WarpSize;
  return 0;
#else
  const int maxNthreads = (cudaArch == 950) ? RCCL_GFX950_MAX_NTHREADS : RCCL_DEFAULT_MAX_NTHREADS;
  return cudaArch < 700 ? 0 : rcclShmemScratchWarpSize(cudaArch, WarpSize) * (maxNthreads / WarpSize);
#endif
}

#include <vector>

NCCL_PARAM(L1SharedMemoryCarveout, "L1_SHARED_MEMORY_CARVEOUT", 0);
NCCL_PARAM(SymCeThreshold, "SYM_CE_THRESHOLD", 8 * 1024 * 1024);
// RCCL keeps AllGatherv opt-in (upstream defaults it on).
NCCL_PARAM(AllgathervEnable, "ALLGATHERV_ENABLE", 0);
NCCL_PARAM(EnqueueRearchEnable, "ENQUEUE_REARCH_ENABLE", 0);
NCCL_PARAM(P2pPerChannelRegNetBw, "P2P_PER_CHANNEL_REG_NET_BW", /*GB/s*/ -1); // -1 = full network bw

// NCCL params accessed in per-call config values resolving.
int64_t ncclParamMinCTAs();
int64_t ncclParamMaxCTAs();
int64_t ncclParamNvlsChannels();
int64_t ncclParamCGAClusterSize();

// Higher CE threshold for AllGather since TMA kernels continue to perform better till higher message sizes.
static int64_t symCeAllGatherThreshold(struct ncclComm* comm) {
  int64_t threshold = ncclParamSymCeThreshold();
  const char* env = ncclGetEnv("NCCL_SYM_CE_THRESHOLD");
  if (env == nullptr || strlen(env) == 0) {
    bool useMcSync = comm->symkState.hasLsaMultimem;
    if (!useMcSync && comm->minCompCap >= 100 && ncclSymkTmaAvailable(comm)) threshold *= 4;
  }
  return threshold;
}

// Returns maximum kernel stack size of all CUDA kernels
ncclResult_t ncclInitKernelsForDevice(int cudaArch, int maxSharedMem, size_t* maxStackSize) {
  constexpr int KernelCount = sizeof(ncclKerns) / sizeof(ncclKerns[0]);
  ncclResult_t result = ncclSuccess;

  if (maxStackSize) *maxStackSize = 0;
  int carveout = ncclParamL1SharedMemoryCarveout();

  int WarpSize = -1;
  int cudaDev = -1;
  CUDACHECK(cudaGetDevice(&cudaDev));
  CUDACHECK(hipDeviceGetAttribute(&WarpSize, hipDeviceAttributeWarpSize, cudaDev));
  int ncclMaxSharedMem = rcclShmemDynamicSize(cudaArch, WarpSize);

  enum {
    kernelSetDev,
    kernelSetSymk,
    kernelSetGenk,
    kernelSetCount
  };
#ifdef GENERATE_SYM_KERNELS
  // RCCL: the generic kernels come from ncclKerns (indexed by unroll), not ncclDevKernelList, and no kernel set is
  // skipped on a driver-version requirement.
  int const kcounts[kernelSetCount] = {KernelCount, ncclSymkKernelCount, ncclGenkKernelCount};
  void** const kptrsList[kernelSetCount] = {nullptr, ncclSymkKernelList, ncclGenkKernelList};
  // Symk and Genk each have a parallel list of instrumented variants indexed
  // identically to their kernel list; both share the same smem footprint.
  void** const kptrsProfileList[kernelSetCount] = {nullptr, ncclSymkKernelListProfile, ncclGenkKernelListProfile};
  int* const kmaxDynamicSmemList[kernelSetCount] = {nullptr, ncclSymkKernelMaxDynamicSmem,
                                                    ncclGenkKernelMaxDynamicSmem};

  for (int set = 0; set < kernelSetCount; set++) {
    int kcount = kcounts[set];
    void** kptrsProfile = kptrsProfileList[set];
    int* kmaxDynamicSmem = kmaxDynamicSmemList[set];
    for (int k = 0; k < kcount; k++) {
      void* kfn = set == kernelSetDev ? ncclKerns[k].kernelFn : kptrsList[set][k];
#else
  for (int k = 0; k < KernelCount; k++) {
    constexpr int set = kernelSetDev;
    void* kfn = ncclKerns[k].kernelFn;
    void** kptrsProfile = nullptr;
#endif
      // Configure the default and, for Symk/Genk, the instrumented variant.
      void* variants[2] = {kfn, kptrsProfile != nullptr ? kptrsProfile[k] : nullptr};
      int nVariants = kptrsProfile != nullptr ? 2 : 1;
      for (int v = 0; v < nVariants; v++) {
        void* fn = variants[v];
        cudaFuncAttributes attr = {0};
        if (fn == nullptr) continue;

        if (!CUDASUCCESS(cudaFuncGetAttributes(&attr, fn))) continue; // Silently ignore failures

        if (set == kernelSetSymk && v == 0) {
          // AlltoAll LL derives its warp and CTA layout from this exact
          // kernel's device-specific thread limit.
          ncclSymkKernelMaxThreads[k] = attr.maxThreadsPerBlock;
        }

        if (maxStackSize) {
          if (attr.localSizeBytes > *maxStackSize) *maxStackSize = attr.localSizeBytes;
        }
        if (carveout) {
          CUDACHECKGOTO(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout), result,
                        ignore1);
        ignore1:;
        }
#ifdef GENERATE_SYM_KERNELS
        if (set != kernelSetDev) {
          // Symk/Genk kernels get max dynamic LDS, recorded in ncclSymkKernelMaxDynamicSmem[] /
          // ncclGenkKernelMaxDynamicSmem[] so device (args->maxDynamicSmem) and launch (plan->kernelDynSmem) agree.
          int dynSmem = maxSharedMem - attr.sharedSizeBytes;
          if (dynSmem < 0) dynSmem = 0;
          CUDACHECKGOTO(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dynSmem), result,
                        next_variant);
          if (v == 0) kmaxDynamicSmem[k] = dynSmem;
          continue; // Symk/Genk kernels skip the generic-kernel ncclMaxSharedMem path
        }
#endif
        if (ncclMaxSharedMem != 0) {
          int sharedMemSize = ncclMaxSharedMem;
          if (sharedMemSize > (maxSharedMem - attr.sharedSizeBytes)) {
            WARN("cudaArch %d ncclMaxSharedMem %d exceeds device/fn maxSharedMem %zu", cudaArch, sharedMemSize,
                 maxSharedMem - attr.sharedSizeBytes);
            return ncclSystemError;
          }
          CUDACHECKGOTO(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sharedMemSize), result,
                        next_variant);
        }
      next_variant:;
      }
    }
#ifdef GENERATE_SYM_KERNELS
  }
#endif
  return result;
}

////////////////////////////////////////////////////////////////////////////////
// Data movement metrics. ncclFuncTrafficPerByte() now lives in channel.cc.

// Reporting helper: the single-collective channel count scheduleCollTasksToPlan()
// packs traffic into, so rcclGetCollImplInfo reports the channels that actually run
// rather than the tuning cap. Mirrors the native-kernel packer (channelId=0,
// currentTraffic=0): for one coll, 1+nMid+(cellsHi!=0) reduces to divUp(cells,cellsPerChannel).
rccl_static int rcclKernelPackedChannels(struct ncclComm* comm, ncclFunc_t func, size_t count, ncclDataType_t datatype,
                                         int protocol, int nMaxChannels) {
  if (nMaxChannels <= 0 || count == 0) return nMaxChannels;
  // scheduleCollTasksToPlan caps tuner/CSV nMaxChannels against comm->nChannels.
  // Without this, CsvTuner can report 32/56 while the kernel
  // launches on channel{Lo..Hi}={0..3}. Host microtests leave nChannels=0.
  if (comm->nChannels > 0) nMaxChannels = std::min(nMaxChannels, comm->nChannels);
  constexpr size_t MinTrafficPerChannel = ncclMinTrafficPerChannel;
  size_t elementSize = ncclTypeSize(datatype);
  int trafficPerByte = ncclFuncTrafficPerByte(func, comm->nRanks);
  if (protocol == NCCL_PROTO_LL) trafficPerByte *= 4;
  size_t trafficBytes = std::max(MinTrafficPerChannel, count * elementSize * (size_t)trafficPerByte);
  size_t trafficPerChannel = std::max<size_t>(MinTrafficPerChannel, divUp(trafficBytes / nMaxChannels, 16) * 16);
  size_t cellSize = divUp(divUp(MinTrafficPerChannel, (size_t)trafficPerByte), 16) * 16;
  size_t cells = divUp(count * elementSize, cellSize);
  size_t trafficPerCell = cellSize * (size_t)trafficPerByte;
  size_t cellsPerChannel = std::min(cells, divUp(trafficPerChannel, trafficPerCell));
  if (cellsPerChannel == 0) return nMaxChannels;
  return (int)std::min((size_t)nMaxChannels, divUp(cells, cellsPerChannel));
}

/*****************************************************************************/
/*       Launch system : synchronization and CUDA kernel launch              */
/*****************************************************************************/
static ncclResult_t addProxyOpIfNeeded(struct ncclComm* comm, struct ncclKernelPlan* plan, struct ncclProxyOp* op) {
  bool needed = true;
  NCCLCHECK(ncclProxySaveOp(comm, op, &needed));
  if (needed) {
    struct ncclProxyOp* q = ncclMemoryPoolAlloc<struct ncclProxyOp>(&comm->memPool_ncclProxyOp, &comm->memPermanent);
    *q = *op; // C++ struct assignment
    ncclIntruQueueEnqueue(&comm->planner.wipPlan.channels[op->channelId].proxyOpQueue, q);
  }
  return ncclSuccess;
}

// Widened tiles of different rounds overlap, so widened works on a channel share a batch and run
// concurrently instead of one round after another. They only use proxy-less P2P connections, so no
// peer depends on how this rank batches them. Sharing skips the round epoch check and is validated
// on one node only, so multi-node keeps per-epoch batching.
static bool rcclP2pSharesWideBatch(struct ncclComm* comm, ncclKernelPlanner::WipPlan::Channel* chan, bool wideP2P) {
  return wideP2P && chan->wipBatch.wideP2P && comm->nNodes == 1;
}

static bool rcclP2pWideBatchClosed(ncclKernelPlanner::WipPlan::Channel* chan, int p2pRound) {
  if (chan->wipBatch.nP2ps == NCCL_MAX_DEV_WORK_P2P_PER_BATCH) return true;
  for (int i = 0; i < chan->wipBatch.nP2ps; i++)
    if (chan->wipBatch.p2pRounds[i] == p2pRound) return true;
  return false;
}

static void addWorkBatchToPlan(struct ncclComm* comm, struct ncclKernelPlan* plan, int channelId,
                               enum ncclDevWorkType workType, int devFuncId, int progressSlot, uint32_t workOffset,
                               int p2pRound = -1, bool batchP2P = false, bool wideP2P = false) {
  ncclKernelPlanner::WipPlan::Channel* chan = &comm->planner.wipPlan.channels[channelId];
  size_t workSize = ncclDevWorkSize(workType);
  // Conditions causing us to create a new blank batch.
  bool newBatch = (chan->workBatchQueue.tail == nullptr);
  struct ncclDevWorkBatch* batch = nullptr;
  if (!newBatch) {
    batch = &chan->workBatchQueue.tail->batch;
    // All of the conditions that prevent us from appending to current batch.
    newBatch |= batch->workType != (uint8_t)workType;
    newBatch |= batch->funcId != devFuncId;
    // The following ensure the device can handle a batch this large. They have to
    // account for all extension batches being fused together which is why
    // wipBatch.workBytes and wipBatch.nP2ps aren't reset to 0 for a new extension
    // batch further down.
    if (workType == ncclDevWorkTypeP2p && rcclP2pSharesWideBatch(comm, chan, wideP2P)) {
      newBatch |= rcclP2pWideBatchClosed(chan, p2pRound);
    } else if (workType == ncclDevWorkTypeP2p) {
      newBatch |= !chan->wipBatch.batchP2P;
      newBatch |= (comm->nNodes > 2 && batchP2P) ? (chan->wipBatch.nP2ps == NCCL_MAX_DEV_WORK_P2P_PER_BATCH) :
                                                   (chan->wipBatch.nP2ps == 1);
      for (int i = 0; i < chan->wipBatch.nP2ps; i++) {
        newBatch |= p2pRound == chan->wipBatch.p2pRounds[i];
        // Make sure we only aggregate p2p operations within the same p2p round epoch (one epoch is NCCL_MAX_DEV_WORK_P2P_PER_BATCH ops).
        // This enforces uniform batching accross ranks in the communicator and prevents hangs.
        newBatch |= (p2pRound / NCCL_MAX_DEV_WORK_P2P_PER_BATCH) !=
                    (chan->wipBatch.p2pRounds[i] / NCCL_MAX_DEV_WORK_P2P_PER_BATCH);
      }
    }
    if (workType == ncclDevWorkTypeBcast) {
      int maxitem = ncclMaxDevWorkBatchBytes(comm->cudaArch) / sizeof(ncclDevWorkBcast);
      newBatch |= chan->wipBatch.nBcasts == maxitem;
    } else {
      newBatch |= NCCL_MAX_DEV_WORK_BATCH_BYTES < chan->wipBatch.workBytes + workSize;
    }
  }
  // Conditions causing us to create an extension batch (prev->nextExtends=1)
  uint32_t offset = newBatch ? 0 : (workOffset - batch->offsetBase);
  bool extendBatch = 63 * workSize < offset;
  extendBatch |= 0 != offset % workSize;
  if (newBatch || extendBatch) {
    if (!newBatch) batch->nextExtends = extendBatch; // Extending the previous batch.
    struct ncclWorkBatchList* batchNode = ncclMemoryStackAlloc<ncclWorkBatchList>(&comm->memScoped);
    // Coverity thinks that ncclIntruQueueEnqueue will access chan->workBatchQueue->tail, which might
    // be NULL.  But that code is guarded by chan->workBatchQueue->head not being NULL, in which
    // case tail won't be NULL either.
    // coverity[var_deref_model:FALSE]
    ncclIntruQueueEnqueue(&chan->workBatchQueue, batchNode);
    batch = &batchNode->batch;
    batch->nextExtends = 0;
    batch->workType = (uint32_t)workType;
    batch->funcId = devFuncId;
    batch->func = progressSlot;
    batch->offsetBase = workOffset;
    batch->offsetBitset = 0;
    offset = 0;
    if (newBatch) {
      // Since extension batches are fused together on the device, and these values
      // account for constraints on the fused batch, we only reset the values on
      // a new batch
      chan->wipBatch.workBytes = 0;
      chan->wipBatch.nP2ps = 0;
      chan->wipBatch.nBcasts = 0;
      // We don't count extension batches since this is used to derive a proxyOpCount,
      // and we wan't all ops which are fused together to have the same value.
      chan->nWorkBatchesP2p += (workType == ncclDevWorkTypeP2p ? 1 : 0);
      chan->nWorkBatchesBcast += (workType == ncclDevWorkTypeBcast ? 1 : 0);
    }
    plan->nWorkBatches += 1;
  }
  batch->offsetBitset |= 1ull << (offset / workSize);
  chan->wipBatch.workBytes += workSize;
  if (workType == ncclDevWorkTypeP2p) {
    // if batching is enabled (RCCL_P2P_BATCH_ENABLE=1),
    // but this op is not eligible for batching with other ops (i.e. alltoallv where sendBytes != recvBytes),
    // mark eligibility/ineligibility so that future ops that may be eligible, are not batched with ineligible ones
    if (chan->wipBatch.nP2ps == 0) chan->wipBatch.batchP2P = batchP2P;
    if (chan->wipBatch.nP2ps == 0) chan->wipBatch.wideP2P = wideP2P;
    // We need to ensure that a single batch doesn't have multiple p2p's
    // of the same round since they would use the same connections.
    chan->wipBatch.p2pRounds[chan->wipBatch.nP2ps++] = p2pRound;
  }
  if (workType == ncclDevWorkTypeBcast) {
    chan->wipBatch.nBcasts += 1;
  }
}

static void finishPlan(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  ncclKernelPlanner::WipPlan::Channel* wipChannels = comm->planner.wipPlan.channels;
  size_t workBytes = plan->workBytes;
  size_t batchBytes = plan->nWorkBatches * sizeof(struct ncclDevWorkBatch);

  if (plan->isSymColl) return;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#else
  plan->threadPerBlock = std::max(plan->threadPerBlock, 256 /*NCCL_MIN_NTHREADS*/);
#endif
  // If we can fit everything into the kernel args we do so.
  if (sizeof(ncclDevKernelArgs) + batchBytes + workBytes <= comm->workArgsBytes) {
    plan->workStorageType = ncclDevWorkStorageTypeArgs;
  }
  plan->kernelArgsSize = sizeof(struct ncclDevKernelArgs) + batchBytes;
  plan->kernelArgsSize += (plan->workStorageType == ncclDevWorkStorageTypeArgs) ? workBytes : 0;
  plan->kernelArgsSize = max(plan->kernelArgsSize, sizeof(ncclDevKernelArgsDefaultStorage));
  plan->kernelArgsSize = alignUp(plan->kernelArgsSize, 16);
  plan->kernelArgs =
    (struct ncclDevKernelArgs*)ncclMemoryStackAlloc(&comm->memScoped, plan->kernelArgsSize, /*align=*/16);
  plan->kernelArgs->comm = comm->devComm;
  plan->kernelArgs->channelMask = plan->channelMask;
  plan->kernelArgs->workStorageType = plan->workStorageType;
  plan->kernelArgs->devFlags = (ncclProfilerPluginLoaded() ? RCCL_DEV_FLAG_PROFILER : 0) |
                               (comm->deviceCountersBlock != nullptr ? RCCL_DEV_FLAG_PROGRESS : 0);
#ifdef ENABLE_WARP_SPEED
  plan->kernelArgs->warpLevelComm = plan->warpSpeedPlan;
#endif

  // Put batches into the kernel arguments. The first batch for each channel
  // must be located at batchZero[blockIdx.x]. To achieve this we round robin
  // over the channels in ascending order until they're exhausted.
  struct channelMasks hasBatchMask = plan->channelMask;
  struct ncclDevWorkBatch* batchPrev[MAXCHANNELS] = {}; // {0...}
  struct ncclDevWorkBatch* batchZero = (struct ncclDevWorkBatch*)(plan->kernelArgs + 1);

  // [RCCL] Preparing batchZero slightly different to support > 64 Channels
  //        Need to ensure that all channels are processed first before dealing with
  //        adding additional batches
  int batchIx = 0;
  int done = 0;
  while (!done) {
    done = 1;
    for (int c = 0; c < MAXCHANNELS; c++) {
      if (hasBatchMask.masks[c / 64] & (1ULL << (c % 64))) {
        if (!ncclIntruQueueEmpty(&wipChannels[c].workBatchQueue)) {
          struct ncclWorkBatchList* batchNode = ncclIntruQueueDequeue(&wipChannels[c].workBatchQueue);
          if (batchPrev[c] != nullptr) {
            batchPrev[c]->nextJump = int(&batchZero[batchIx] - batchPrev[c]);
          }
          batchPrev[c] = &batchZero[batchIx];
          batchZero[batchIx++] = batchNode->batch;
        }
        if (ncclIntruQueueEmpty(&wipChannels[c].workBatchQueue)) {
          hasBatchMask.masks[c / 64] ^= (1ULL << (c % 64));
        } else {
          done = 0;
        }
      }
    }
  }

  // Merge-sort per-channel proxy-op lists by opCount when merging them into plan->proxyOpQueue
  // Phase 1: scan first op of each channel, store opCount in headIds[c].
  uint64_t headIds[MAXCHANNELS];
  int nHeads = 0;
  int channelUbound = 0;
  for (int c = 0; c < MAXCHANNELS; c++) {
    struct ncclProxyOp* op = ncclIntruQueueHead(&wipChannels[c].proxyOpQueue);
    headIds[c] = op ? op->opCount : uint64_t(-1);
    if (op) nHeads += 1;
    if (op) plan->hasProxyOps = true;
    if (op) channelUbound = c + 1;
  }

  if (ncclProfilerPluginLoaded()) {
    // hasProfilerOps gates the captured host callback for KernelCh-only plans.
    for (struct ncclTaskColl* ct = ncclIntruQueueHead(&plan->collTaskQueue); ct != nullptr; ct = ct->next) {
      if (ct->eActivationMask & ncclProfileKernelCh) {
        plan->hasProfilerOps = true;
        break;
      }
    }
    if (!plan->hasProfilerOps) {
      for (struct ncclTaskP2p* pt = ncclIntruQueueHead(&plan->p2pTaskQueue); pt != nullptr; pt = pt->next) {
        if (pt->eActivationMask & ncclProfileKernelCh) {
          plan->hasProfilerOps = true;
          break;
        }
      }
    }
  }
  // Phase 2: Dequeue from planner->channels[c], enqueue in merged order to plan
  while (nHeads != 0) {
    int c = -1;
    uint64_t minId = uint64_t(-1);
    // Find channel with least proxy-op id. We store the heads[c]->opCount in
    // headIds[c] to remove indirect loads from this loop.
    for (int c1 = 0; c1 < channelUbound; c1++) {
      uint64_t id = headIds[c1];
      id = (id >> 1 | id << 63); // Move tag bit to order collectives before p2p's
      if (id < minId) {
        c = c1;
        minId = id;
      }
    }
    struct ncclProxyOp* op = ncclIntruQueueDequeue(&wipChannels[c].proxyOpQueue);
    struct ncclProxyOp* opNext = ncclIntruQueueHead(&wipChannels[c].proxyOpQueue);
    headIds[c] = opNext ? opNext->opCount : uint64_t(-1);
    nHeads -= opNext ? 0 : 1;
    ncclIntruQueueEnqueue(&plan->proxyOpQueue, op);
  }
}

#if ROCM_VERSION >= 71200
NCCL_PARAM(GraphRegister, "GRAPH_REGISTER", 1);
#else
NCCL_PARAM(GraphRegister, "GRAPH_REGISTER", 0);
#endif

static ncclResult_t getCollNetSupport(struct ncclComm* comm, struct ncclTaskColl* task, int* collNetSupport);
rccl_static ncclResult_t getAlgoInfo(struct ncclComm* comm, struct ncclTaskColl* task, int collNetSupport,
                                     int nvlsSupport, int numPipeOps, ncclSimInfo_t* simInfo = NULL);
static ncclResult_t calcCollChunking(struct ncclComm* comm, struct ncclTaskColl* task, int nChannels, size_t nBytes,
                                     /*outputs*/ uint32_t* outChunkSize, uint32_t* outDirectFlags,
                                     struct ncclProxyOp* proxyOp);

struct ncclKernelPlanBudget {
  ssize_t inArgsBytes; // Space available within kernel args struct
  ssize_t outArgsBytes; // Space available outside of args struct (fifo or persistent buf)
};

bool ncclTestBudget(struct ncclKernelPlanBudget* budget, int nWorkBatches, ssize_t workBytes) {
  ssize_t batchBytes = nWorkBatches * sizeof(struct ncclDevWorkBatch);
  bool ok = false;
  ok |= (batchBytes + workBytes <= budget->inArgsBytes);
  ok |= (batchBytes <= budget->inArgsBytes) && (workBytes <= budget->outArgsBytes);
  return ok;
}

ncclResult_t ncclTasksRegAndEnqueue(struct ncclComm* comm) {
  struct ncclKernelPlanner* planner = &comm->planner;
  struct ncclTaskColl* task;
  task = ncclIntruQueueHead(&planner->collTaskQueue);
  while (task != nullptr) {
    // Build a ncclDevWorkColl[Reg?] struct for each task.
    void* regBufSend[NCCL_MAX_LOCAL_RANKS];
    void* regBufRecv[NCCL_MAX_LOCAL_RANKS];
    bool regNeedConnect = true;
    struct ncclWorkList* workNode = NULL;
    struct ncclDevWorkColl devWork = {};

    if (task->algorithm == NCCL_ALGO_NVLS_TREE || task->algorithm == NCCL_ALGO_NVLS) {
      workNode = ncclIntruQueueDequeue(&planner->tmpCollWorkQueue);
      goto next;
    }
    ncclRegisterCollBuffers(comm, task, regBufSend, regBufRecv, &planner->collCleanupQueue, &regNeedConnect);

    devWork.sendbuff = (void*)task->sendbuff;
    devWork.recvbuff = (void*)task->recvbuff;
    devWork.acc = (void*)task->acc;
    devWork.sendbuffOffset = task->sendbuffOffset;
    devWork.recvbuffOffset = task->recvbuffOffset;
    devWork.sendbuffRmtAddrs = task->sendbuffRmtAddrs;
    devWork.recvbuffRmtAddrs = task->recvbuffRmtAddrs;
    devWork.root = task->root;
    devWork.nWarps = task->nWarps;
    devWork.redOpArg = task->opDev.scalarArg;
    devWork.redOpArgIsPtr = task->opDev.scalarArgIsPtr;
    devWork.oneNode = (comm->nNodes == 1);
    devWork.rcclUseOneSlice = comm->rcclUseOneSlice;
    //[Added-comment] opCount is missing for collDevWork, adding here
    devWork.opCount = task->opCount;
#ifdef ENABLE_ROCSHMEM
    if (comm->enableRocshmem && (task->func == ncclFuncAlltoAllGda || task->func == ncclFuncAlltoAllvGda)) {
      devWork.enableRocshmem = comm->enableRocshmem;
      devWork.team = comm->team_reduce_world_dup;

      devWork.sndbuff = (void*)((char*)comm->sourceRshmem + comm->symId * comm->bufThreshold);
      devWork.tempbuff = (void*)((char*)comm->destRshmem + comm->symId * comm->bufThreshold);

      if (task->func == ncclFuncAlltoAllGda || (task->func == ncclFuncAlltoAllvGda && (task->count <= 131072))) {
        comm->symId = (comm->symId + 1) % comm->numSymBuf;
      }

      devWork.size = task->count;
      if (task->func == ncclFuncAlltoAllvGda) {
        devWork.rank = comm->rank;
        devWork.sizes = task->sizes;
      }
    }
#endif
    // Direct Reduce Scatter
    if (task->func == ncclFuncReduceScatter && comm->enableDirectReduceScatter) {
      devWork.enableDirectReduceScatter = comm->enableDirectReduceScatter;
      int64_t directReduceScatterLimit = rcclParamDirectReduceScatterThreshold();
      if (directReduceScatterLimit >= 0) {
        // set threshold to 8MiB hard limit
        if (comm->nNodes == 8 || comm->nNodes == 16) {
          directReduceScatterLimit = std::min(directReduceScatterLimit, (int64_t)8388608);
        } else if (comm->nNodes == 4) {
          directReduceScatterLimit = std::min(directReduceScatterLimit, (int64_t)4194304);
        } else if (comm->nNodes == 2) {
          directReduceScatterLimit = std::min(directReduceScatterLimit, (int64_t)2097152);
        }
        devWork.directReduceScatterLimitBytes = (uint32_t)directReduceScatterLimit;
      } else {
        devWork.directReduceScatterLimitBytes = (uint32_t)0;
      }
      devWork.tempBuff = (void*)comm->tempBuff;
      devWork.currentRank = comm->rank;
      devWork.count = task->count;
    }

    devWork.isOneRPN = comm->isOneRPN;
    devWork.netRegUsed = devWork.regUsed = 0;
    devWork.profilerEnabled = ncclProfilerPluginLoaded() && (task->eActivationMask & ncclProfileKernelCh);
    if (task->regBufType & NCCL_NET_REG_BUFFER) devWork.netRegUsed = 1;
    if (task->regBufType & (NCCL_IPC_REG_BUFFER | NCCL_NVLS_REG_BUFFER)) devWork.regUsed = 1;

    // LL128 for the reg-variant collectives is compiled as two separate kernels
    // (registered vs non-registered user buffer). Now that registration status is
    // known, select the matching device function index.
    if (ncclDevFuncIsLL128RegVariant(task->func, task->protocol)) {
      int accFlag = (task->func == ncclFuncAllReduce && task->acc != nullptr) ? 1 : 0;
      int regMode = (devWork.regUsed || devWork.netRegUsed) ? 1 : 2;
      int id = ncclDevFuncId(task->func, task->opDev.op, task->datatype, task->algorithm, task->protocol, accFlag,
                             task->pipeline, regMode);
      if (id < 0) {
        WARN("%s: unsupported collective. Please ensure the collective has been enabled in build.", __func__);
        return ncclInvalidUsage;
      }
      task->devFuncId = id;
    }

    if (task->regBufType & NCCL_NVLS_REG_BUFFER) {
      struct ncclDevWorkCollReg workReg = {};
      workReg.coll = devWork; // C++ struct assignment
      /* NVLS only has one send and recv buffer registered */
      workReg.dnInputs[0] = regBufSend[0];
      workReg.dnOutputs[0] = regBufRecv[0];
      workNode = ncclMemoryStackAllocInlineArray<ncclWorkList, ncclDevWorkCollReg>(&comm->memScoped, 1);
      workNode->workType = ncclDevWorkTypeCollReg;
      workNode->size = sizeof(struct ncclDevWorkCollReg);
      memcpy((void*)(workNode + 1), (void*)&workReg, workNode->size);
    } else {
      workNode = ncclMemoryStackAllocInlineArray<ncclWorkList, ncclDevWorkColl>(&comm->memScoped, 1);
      workNode->workType = ncclDevWorkTypeColl;
      workNode->size = sizeof(struct ncclDevWorkColl);
      memcpy((void*)(workNode + 1), (void*)&devWork, workNode->size);
    }
  next:
    ncclIntruQueueEnqueue(&planner->collWorkQueue, workNode);
    task = task->next;
  }
  if (!ncclIntruQueueEmpty(&planner->tmpCollWorkQueue)) {
    WARN("Temporary collective work queue is not empty");
    return ncclInternalError;
  }
  return ncclSuccess;
}

ncclResult_t ncclValidateCollConfigLaunchCompletionEvents(struct ncclComm* comm) {
  if (comm->planner.nCollConfigLaunchCompletionEvents > 1) {
    WARN("Only one launch-completion event may be provided in one NCCL group");
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}

// Direct AllGather is lowered to per-peer sends, so no collective task is costed and
// ncclGroupSimulateEnd leaves estimatedTime at the initializer (-1). Estimate the
// AllGather the caller issued. This runs only for a simulation, on a stack task
// the planner does not launch, so the algorithm that actually runs stays Direct.
static ncclResult_t rcclSimulateDirectAllGather(struct ncclComm* comm, ncclSimInfo_t* simInfo) {
  if (simInfo == nullptr || simInfo->estimatedTime >= 0.0f) return ncclSuccess;
  for (int peer = 0; peer < comm->nRanks; peer++) {
    for (struct ncclTaskP2p* p2p = ncclIntruQueueHead(&comm->planner.peers[peer].sendQueue); p2p != nullptr;
         p2p = p2p->next) {
      if (p2p->collAPI != ncclFuncAllGather || p2p->count == 0) continue;
      struct ncclTaskColl task = {};
      task.func = ncclFuncAllGather;
      task.sendbuff = p2p->buff;
      task.count = p2p->count;
      task.datatype = p2p->datatype;
      task.opHost = ncclSum;
      task.minCTAs = comm->config.minCTAs;
      task.maxCTAs = comm->config.maxCTAs;
      task.nvlsCTAs = comm->config.nvlsCTAs;
      task.cgaClusterSize = comm->config.cgaClusterSize;
      task.CTAPolicy = comm->config.CTAPolicy;
      int nvlsSupport = ncclNvlsTransportEnabled(comm) ? 1 : 0;
      return getAlgoInfo(comm, &task, /*collNetSupport=*/0, nvlsSupport, /*numPipeOps=*/1, simInfo);
    }
  }
  return ncclSuccess;
}

// Called once per ncclGroup to organize the user submitted tasks in
// comm->planner so that they can be peeled off into plans.
ncclResult_t ncclPrepareTasks(struct ncclComm* comm, bool* algoNeedConnect, bool* needConnect, bool* needGenkDevComm,
                              ncclSimInfo_t* simInfo) {
  struct ncclKernelPlanner* planner = &comm->planner;
  if (needGenkDevComm) *needGenkDevComm = false;

  NCCLCHECK(ncclValidateCollConfigLaunchCompletionEvents(comm));
  planner->persistent = ncclCudaGraphValid(planner->capturingGraph);

  // Put bcast tasks into collSorter if there's only one bcast peer
  if (planner->bcast_info.BcastPeers == 1) {
    while (!ncclIntruQueueEmpty(&planner->peers[planner->bcast_info.minBcastPeer].bcastQueue)) {
      struct ncclTaskBcast* bcastTask =
        ncclIntruQueueDequeue(&planner->peers[planner->bcast_info.minBcastPeer].bcastQueue);
      struct ncclTaskColl* t =
        ncclMemoryPoolAlloc<struct ncclTaskColl>(&comm->memPool_ncclTaskColl, &comm->memPermanent);
      t->func = ncclFuncBroadcast;
      t->sendbuff = bcastTask->sendbuff;
      t->recvbuff = bcastTask->recvbuff;
      t->count = bcastTask->count;
      t->root = bcastTask->root;
      t->datatype = bcastTask->datatype;
      // Preserve profiler metadata when a single-root batch becomes a regular collective.
      t->profilerTag = bcastTask->profilerTag;
      t->eActivationMask = bcastTask->eActivationMask;
      t->groupApiEventHandle = bcastTask->groupApiEventHandle;
      t->collApiEventHandle = bcastTask->collApiEventHandle;
      t->trafficBytes = t->count * ncclFuncTrafficPerByte(t->func, comm->nRanks);
      t->chunkSteps = BROADCAST_CHUNKSTEPS;
      t->sliceSteps = BROADCAST_SLICESTEPS;
      // This task carries no per-call config, so inherit the comm's resolved resource settings
      // (which already fold in any env overrides). scheduleCollTasksToPlan applies these caps
      // unconditionally; leaving them memset-zeroed would clamp nMaxChannels to 0.
      t->minCTAs = comm->config.minCTAs;
      t->maxCTAs = comm->config.maxCTAs;
      t->nvlsCTAs = comm->config.nvlsCTAs;
      t->cgaClusterSize = comm->config.cgaClusterSize;
      ncclTaskCollSorterInsert(&planner->collSorter, t, t->trafficBytes);
      planner->nTasksColl += 1;
      ncclMemoryPoolFree(&comm->memPool_ncclTaskBcast, bcastTask);
    }
    // reset bcast info
    planner->nTasksBcast = 0;
    planner->bcast_info.BcastPeers = 0;
  }

  // Tasks from the sorter come out ordered size descending.
  struct ncclTaskColl* task = ncclTaskCollSorterDequeueAll(&planner->collSorter);
  // Tasks are assembled by (fn,op,ty) size ascending.
  struct ncclTaskColl* tasksByFnOpTy[ncclNumFuncs * ncclNumDevRedOps * ncclNumTypes];
  memset(tasksByFnOpTy, 0, sizeof(tasksByFnOpTy));
  int fnOpTyIndices[ncclNumFuncs * ncclNumDevRedOps * ncclNumTypes];
  int fnOpTyCount = 0;

  rcclSetCeAllReduceFastPath(comm);
  // Skip symmetric kernels for cross-clique
  if (comm->symmetricSupport && !comm->p2pCrossClique) {
    NCCLCHECK(ncclMakeSymmetricTaskList(comm, task, &planner->collSymTaskQueue, &task, needGenkDevComm));
  }

  // Walk the size sorted tasks, binning them by (fn,op,ty).
  while (task != nullptr) {
    struct ncclTaskColl* next = task->next;
    int index = ((int)task->func * ncclNumDevRedOps + (int)task->opDev.op) * ncclNumTypes + (int)task->datatype;
    // Add to set of (fn,op,ty) indices on first occurrence
    if (tasksByFnOpTy[index] == nullptr) fnOpTyIndices[fnOpTyCount++] = index;
    // Add to LIFO for this (fn,op,ty)
    task->next = tasksByFnOpTy[index];
    tasksByFnOpTy[index] = task;
    // Next task
    task = next;
  }

  // Walk (fn,op,ty) bins, compute algo and proto etc. Then bin them by their
  // scheduling constraints (collnet x nvls).
  struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next> collBins[2][2] = {};
  for (int cursor = 0; cursor < fnOpTyCount; cursor++) {
    struct ncclTaskColl* aggBeg = tasksByFnOpTy[fnOpTyIndices[cursor]];
    int collNetSupport = 0;
    NCCLCHECK(ncclGetCollNetSupport(comm, aggBeg, &collNetSupport));
    int nvlsTransportEnabled =
      ncclNvlsTransportEnabled(comm) &&
      (ncclNvlsSupported(aggBeg->opDev.op, aggBeg->datatype) || aggBeg->func == ncclFuncAllGather);
    // Crudely estimate number of tasks per channel. This is using the wrong number
    // of channels for NVLS algos, but knowing the algo requires having this value,
    // so either be crude our iterate until fixed point, we chose the former.
    int nTasksPerChannel = divUp(comm->planner.nTasksColl, comm->nChannels);
    do {
      struct ncclTaskColl* aggEnd = aggBeg->next;
      struct ncclTaskColl agg = *aggBeg;
      // We aggregate operations that are within 4X size of each other.
      while (aggEnd != nullptr && aggEnd->trafficBytes < 4 * aggBeg->trafficBytes && !aggBeg->aggIsolate &&
             !aggEnd->aggIsolate) {
        agg.count += aggEnd->count;
        agg.trafficBytes += aggEnd->trafficBytes;
        aggEnd = aggEnd->next;
      }

      NCCLCHECK(getAlgoInfo(comm, &agg, collNetSupport, nvlsTransportEnabled, nTasksPerChannel, simInfo));
      // LL128 reg-variant collectives have no UserRegMode=0 kernel; use the
      // non-registered (2) variant as a valid placeholder here. The final choice
      // is made in ncclTasksRegAndEnqueue() once registration status is known.
      int reg0 = ncclDevFuncIsLL128RegVariant(agg.func, agg.protocol) ? 2 : 0;
      if (agg.func == ncclFuncAllReduce && agg.acc != nullptr)
        agg.devFuncId =
          ncclDevFuncId(agg.func, agg.opDev.op, agg.datatype, agg.algorithm, agg.protocol, 1, agg.pipeline, reg0);
      else
        agg.devFuncId =
          ncclDevFuncId(agg.func, agg.opDev.op, agg.datatype, agg.algorithm, agg.protocol, 0, agg.pipeline, reg0);
      if (agg.devFuncId < 0) {
        WARN("%s: unsupported collective. Please ensure the collective has been enabled in build.", __func__);
        return ncclInvalidUsage;
      }

      if (!rcclIsArchSupportedForFunc(&agg, comm->archName)) {
        WARN("%s: unsupported architecture (%s) for collective %s(%s, %s, %s, %s, Acc=%d, Pipeline=%d).", __func__,
             comm->archName, ncclFuncToString(agg.func), ncclAlgoToString(agg.algorithm),
             ncclProtoToString(agg.protocol), ncclDevRedOpToString(agg.opDev.op), ncclDatatypeToString(agg.datatype),
             (agg.acc != nullptr), agg.pipeline);
        return ncclInvalidUsage;
      }

      int isCollnet = 0, isNvls = 0;
      switch (agg.algorithm) {
      case NCCL_ALGO_NVLS:
      case NCCL_ALGO_NVLS_TREE:
        isNvls = 1;
        isCollnet = agg.algorithm == NCCL_ALGO_NVLS && comm->nNodes > 1;
        break;
      case NCCL_ALGO_PAT:
        // Multi-RPN PAT uses NVLS for intra-node transfers.
        isNvls = !comm->isOneRPN;
        break;
      case NCCL_ALGO_COLLNET_CHAIN:
      case NCCL_ALGO_COLLNET_DIRECT:
        isCollnet = 1;
        break;
      }
      // Update the aggregated tasks with the computed values.
      do {
        struct ncclTaskColl* next = aggBeg->next;
        aggBeg->algorithm = agg.algorithm;
        aggBeg->protocol = agg.protocol;
        aggBeg->acc = agg.acc;
        aggBeg->pipeline = agg.pipeline;
#ifdef ENABLE_WARP_SPEED
        aggBeg->useWarpSpeed = agg.useWarpSpeed;
#endif
        if (aggBeg->protocol == NCCL_PROTO_LL) aggBeg->trafficBytes *= 4;
        aggBeg->nMaxChannels = agg.nMaxChannels;
        aggBeg->nWarps = agg.nWarps;
        aggBeg->devFuncId = agg.devFuncId;
        aggBeg->isCollnet = isCollnet;
        aggBeg->isNvls = isNvls;
        ncclIntruQueueEnqueue(&collBins[isCollnet][isNvls], aggBeg);
        aggBeg = next;
      } while (aggBeg != aggEnd);
    } while (aggBeg != nullptr);
  }

  // Concatenate `collBins[*][*]` together into final list `planner->collTaskQueue`.
  // Collnet is the outer dimension since that affects how we divide over the
  // channels.
  for (int isCollnet = 0; isCollnet <= 1; isCollnet++) {
    for (int isNvls = 0; isNvls <= 1; isNvls++) {
      ncclIntruQueueTransfer(&planner->collTaskQueue, &collBins[isCollnet][isNvls]);
    }
  }

  // Walk tasks again to:
  // 1. Possibly register buffers.
  // 2. Build ncclDevWorkColl structs.
  // 3. Bin the work structs according to the number of valid channels they
  //    may be assigned to {collnet, nvls, standard}
  task = ncclIntruQueueHead(&planner->collTaskQueue);
  while (task != nullptr) {
    // Build a ncclDevWorkColl[Reg?] struct for each task.
    void* regBufSend[NCCL_MAX_LOCAL_RANKS];
    void* regBufRecv[NCCL_MAX_LOCAL_RANKS];
    bool regNeedConnect = true;
    ncclRegisterCollNvlsBuffers(comm, task, regBufSend, regBufRecv, &planner->collCleanupQueue, &regNeedConnect);

    // Connect PAT on demand even when runtimeConn is off (ROCm default), so PAT QPs are created lazily on first PAT collective.
    if ((comm->runtimeConn || task->algorithm == NCCL_ALGO_PAT) && comm->initAlgoChannels[task->algorithm] == false) {
      if (task->algorithm == NCCL_ALGO_NVLS_TREE && comm->initAlgoChannels[NCCL_ALGO_NVLS] == false &&
          regNeedConnect == true) {
        comm->initAlgoChannels[NCCL_ALGO_NVLS] = true;
        algoNeedConnect[NCCL_ALGO_NVLS] = true;
      }
      if (task->algorithm != NCCL_ALGO_NVLS || regNeedConnect == true) {
        comm->initAlgoChannels[task->algorithm] = true;
        algoNeedConnect[task->algorithm] = true;
        *needConnect = true;
      }
    }

    if (task->algorithm == NCCL_ALGO_NVLS_TREE || task->algorithm == NCCL_ALGO_NVLS) {
      struct ncclDevWorkColl devWork = {};
      devWork.sendbuff = (void*)task->sendbuff;
      devWork.recvbuff = (void*)task->recvbuff;
      devWork.acc = (void*)task->acc;
      devWork.sendbuffOffset = task->sendbuffOffset;
      devWork.recvbuffOffset = task->recvbuffOffset;
      devWork.sendbuffRmtAddrs = task->sendbuffRmtAddrs;
      devWork.recvbuffRmtAddrs = task->recvbuffRmtAddrs;
      devWork.root = task->root;
      devWork.nWarps = task->nWarps;
      devWork.redOpArg = task->opDev.scalarArg;
      devWork.redOpArgIsPtr = task->opDev.scalarArgIsPtr;
      devWork.oneNode = (comm->nNodes == 1);
      devWork.netRegUsed = devWork.regUsed = 0;
      devWork.profilerEnabled = ncclProfilerPluginLoaded() && (task->eActivationMask & ncclProfileKernelCh);
      if (task->regBufType & NCCL_NET_REG_BUFFER) devWork.netRegUsed = 1;
      if (task->regBufType & (NCCL_IPC_REG_BUFFER | NCCL_NVLS_REG_BUFFER)) devWork.regUsed = 1;
      devWork.pivotA2ANumBiRings = comm->topo->pivotA2ANumBiRings;
      devWork.opCount = task->opCount;

      struct ncclWorkList* workNode;
      if (task->regBufType & NCCL_NVLS_REG_BUFFER) {
        struct ncclDevWorkCollReg workReg = {};
        workReg.coll = devWork; // C++ struct assignment
        /* NVLS only has one send and recv buffer registered */
        workReg.dnInputs[0] = regBufSend[0];
        workReg.dnOutputs[0] = regBufRecv[0];
        workNode = ncclMemoryStackAllocInlineArray<ncclWorkList, ncclDevWorkCollReg>(&comm->memScoped, 1);
        workNode->workType = ncclDevWorkTypeCollReg;
        workNode->size = sizeof(struct ncclDevWorkCollReg);
        memcpy((void*)(workNode + 1), (void*)&workReg, workNode->size);
      } else {
        workNode = ncclMemoryStackAllocInlineArray<ncclWorkList, ncclDevWorkColl>(&comm->memScoped, 1);
        workNode->workType = ncclDevWorkTypeColl;
        workNode->size = sizeof(struct ncclDevWorkColl);
        memcpy((void*)(workNode + 1), (void*)&devWork, workNode->size);
      }

      ncclIntruQueueEnqueue(&planner->tmpCollWorkQueue, workNode);
    }
    task = task->next;
  }

  // Process broadcast tasks for runtimeConn
  if (comm->runtimeConn && planner->nTasksBcast > 0) {
    for (int peer = planner->bcast_info.minBcastPeer; peer <= planner->bcast_info.maxBcastPeer; peer++) {
      struct ncclTaskBcast* bcastTask = ncclIntruQueueHead(&planner->peers[peer].bcastQueue);
      while (bcastTask != nullptr) {
        if (comm->initAlgoChannels[NCCL_ALGO_RING] == false) {
          comm->initAlgoChannels[NCCL_ALGO_RING] = true;
          algoNeedConnect[NCCL_ALGO_RING] = true;
          *needConnect = true;
        }
        bcastTask = bcastTask->next;
      }
    }
  }

  NCCLCHECK(rcclSimulateDirectAllGather(comm, simInfo));
  return ncclSuccess;
}

// Restored from upstream NCCL 2.29.7 (src/enqueue.cc): the definition was
// dropped from the RCCL tree at some point but the declaration in
// include/enqueue.h and several call sites (enqueue.cc, scheduler/*) were
// kept, leaving librccl.so with an unresolved symbol that only triggered at
// the first multi-rank ncclAllReduce. Reinstating the upstream body verbatim
// (it has no AMD divergence).
ncclResult_t ncclAddProxyOpIfNeeded(struct ncclComm* comm, struct ncclKernelPlan* plan, struct ncclProxyOp* op) {
  bool needed = true;
  NCCLCHECK(ncclProxySaveOp(comm, op, &needed));
  if (needed) {
    struct ncclProxyOp* q = ncclMemoryPoolAlloc<struct ncclProxyOp>(&comm->memPool_ncclProxyOp, &comm->memPermanent);
    *q = *op; // C++ struct assignment
    ncclIntruQueueEnqueue(&comm->planner.wipPlan.channels[op->channelId].proxyOpQueue, q);
  }
  return ncclSuccess;
}

RCCL_PARAM(IntraNetThreshold, "INTRANET_THRESHOLD", 8388608);

#ifdef RCCL_TEST_ENQUEUE_HOOKS
static size_t g_rcclScheduleCollEstimateVisits;
static bool g_rcclLaunchPrepareStopAfterPlanning;
#endif

// The collective is over budget. With work already in the plan it waits for the next plan;
// in an empty plan it will never fit.
static ncclResult_t collOverBudget(struct ncclKernelPlan* plan, struct ncclTaskColl* task, int nChannels,
                                   struct ncclKernelPlanBudget* budget) {
  if (plan->workBytes != 0) return ncclSuccess;
  WARN("%s with %d channels does not fit an empty kernel plan (%zd bytes of kernel args); "
       "lower NCCL_MAX_NCHANNELS",
       ncclFuncToString(task->func), nChannels, budget->inArgsBytes);
  return ncclInvalidUsage;
}

static ncclResult_t scheduleCollTasksToPlan(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                            struct ncclKernelPlanBudget* budget) {
  struct ncclKernelPlanner* planner = &comm->planner;
  // Estimate number of tasks that will fit in this plan.
  int nPlanColls = 0;
  size_t trafficBytes[2 * 2] = {0, 0, 0, 0}; // [collnet][nvls]
  int nChannels[2 * 2] = {0, 0, 0, 0}; // [collnet][nvls]
  int const nMaxChannels[2 * 2] = // [collnet][nvls]
    {ncclCommNMaxChannels(comm, 0, 0), ncclCommNMaxChannels(comm, 0, 1), ncclCommNMaxChannels(comm, 1, 0),
     ncclCommNMaxChannels(comm, 1, 1)};
  // RCCL: one minimum-traffic constant shared with the cell layout (ncclComputeCollChannelLayout) and
  // rcclKernelPackedChannels, so the per-channel traffic budget and the cell size agree.
  constexpr size_t MinTrafficPerChannel = ncclMinTrafficPerChannel;
  auto accountTask = [&](struct ncclTaskColl* task) {
    int kind = 2 * task->isCollnet + task->isNvls;
    trafficBytes[kind] += std::max(MinTrafficPerChannel, task->trafficBytes);
    // minCTAs/maxCTAs are resolved (env > per-call > comm) at task-append time.
    // Check the minimum first because a per-call max may be below the comm minimum.
    task->nMaxChannels = ncclClampChannels(task->nMaxChannels, task->minCTAs, task->maxCTAs);
    // nvlsCTAs has no comm default, so apply it only when resolved.
    if (task->isNvls && task->nvlsCTAs != NCCL_CONFIG_UNDEF_INT)
      task->nMaxChannels = std::min<int>(task->nMaxChannels, task->nvlsCTAs);
    nChannels[kind] += task->nMaxChannels;
    nChannels[kind] = std::min(nChannels[kind], nMaxChannels[kind]);
  };
#ifdef ENABLE_WARP_SPEED
  bool capProven = false;
#endif
  do {
    size_t workBytes = 0;
    struct ncclTaskColl* task = ncclIntruQueueHead(&planner->collTaskQueue);
    struct ncclWorkList* workNode = ncclIntruQueueHead(&planner->collWorkQueue);
    while (task != nullptr) {
#ifdef RCCL_TEST_ENQUEUE_HOOKS
      g_rcclScheduleCollEstimateVisits += 1;
#endif
      int nBatches = divUp(nPlanColls, 4); // Rough guess: 4 colls per batch.
      if (!ncclTestBudget(budget, nBatches, workBytes + workNode->size)) goto plan_full;

      // A per-call-configured collective is scheduled alone in its own plan so its
      // resource caps are realized exactly rather than blended into the plan's shared
      // per-kind channel budget.
      bool taskAggIsolate = task->aggIsolate;
      if (taskAggIsolate && nPlanColls > 0) goto plan_full; // leave it to start a fresh plan
      nPlanColls += 1;
      workBytes += workNode->size;
      accountTask(task);
#ifdef ENABLE_WARP_SPEED
      if (nPlanColls == RCCL_WARP_SPEED_MAX_PLAN_COLLS + 1 &&
          rcclShouldCapGroupedPlan(
            comm, plan, ncclIntruQueueHead(&planner->collTaskQueue), nPlanColls)) {
        capProven = true;
        goto plan_full;
      }
#endif
      task = task->next;
      workNode = workNode->next;
      if (taskAggIsolate) goto plan_full; // configured collective is alone in this plan
    }
  plan_full:;
  } while (0);

#ifdef ENABLE_WARP_SPEED
  // Preserve the three-task limit for WarpSpeed and the historical ordinary signature.
  if (capProven) {
    nPlanColls = RCCL_WARP_SPEED_MAX_PLAN_COLLS;
    for (int kind = 0; kind < 2 * 2; kind++) {
      trafficBytes[kind] = 0;
      nChannels[kind] = 0;
    }
    struct ncclTaskColl* task = ncclIntruQueueHead(&planner->collTaskQueue);
    for (int i = 0; i < nPlanColls; i++) {
      accountTask(task);
      task = task->next;
    }
  }
#endif

  int kindPrev = -1;
  size_t trafficPerChannel = 0;
  int channelId = 0;
  size_t currentTraffic = 0;

#ifdef ENABLE_TRACE
  size_t channelCounts[MAXCHANNELS];
  for (int c = 0; c < MAXCHANNELS; c++) channelCounts[c] = 0;
#endif

  int const planCollCount = nPlanColls;

#ifdef ENABLE_WARP_SPEED
  // Classify the budgeted prefix once; finishPlan and launch reuse plan->warpSpeedPlan.
  plan->warpSpeedPlan =
    rcclWarpSpeedSupported(comm, plan, ncclIntruQueueHead(&planner->collTaskQueue), planCollCount);
  bool const warpSpeedPlan = plan->warpSpeedPlan;
#endif

  while (nPlanColls != 0 && !ncclIntruQueueEmpty(&planner->collTaskQueue)) {
    struct ncclTaskColl* task = ncclIntruQueueHead(&planner->collTaskQueue);
    struct ncclWorkList* workNode = ncclIntruQueueHead(&planner->collWorkQueue);
    struct ncclDevWorkColl* devWork = (struct ncclDevWorkColl*)(workNode + 1);
    size_t elementSize = ncclTypeSize(task->datatype);

    int kind = 2 * task->isCollnet + task->isNvls;
#ifdef ENABLE_WARP_SPEED
    // WarpSpeed loads one batch chain from the lead channel per physical block.
    // Multi-collective plans must reuse the same channel range so every channel
    // queues all colls (AG#1 then AG#2 via nextJump), not sequential channel slices.
    // Pack each coll from its own trafficBytes across the full channel set. The
    // plan-wide trafficBytes[kind] sum would keep each coll on nChannels/K even
    // after resetting channelId to 0 (Argus/Alex on ROCM-29990 / PR 10799).
    bool const warpSpeedReuseChannels = warpSpeedPlan && planCollCount > 1;
    if (warpSpeedReuseChannels) {
      int const nPackChannels = nMaxChannels[kind] > 0 ? nMaxChannels[kind] : 1;
      size_t const taskTraffic = std::max(MinTrafficPerChannel, task->trafficBytes);
      trafficPerChannel =
          std::max<size_t>(MinTrafficPerChannel, divUp(taskTraffic / nPackChannels, 16) * 16);
      if ((planCollCount - nPlanColls) > 0) {
        channelId = 0;
        currentTraffic = 0;
      }
    }
#endif
    if (kind != kindPrev) {
#ifdef ENABLE_WARP_SPEED
      if (!warpSpeedReuseChannels)
#endif
      {
        trafficPerChannel =
            std::max<size_t>(MinTrafficPerChannel, ncclCollTrafficPerChannel(trafficBytes[kind], nChannels[kind]));
      }
      kindPrev = kind;
      channelId = 0;
      currentTraffic = 0;
    }

    if (task->isCollnet) {
      int nChannels = task->nMaxChannels;
      // Ensure room for worst case of one new batch per channel
      if (!ncclTestBudget(budget, plan->nWorkBatches + nChannels, plan->workBytes + workNode->size)) {
        return collOverBudget(plan, task, nChannels, budget);
      }

      size_t globalBytesPerElement = elementSize * ncclFuncMaxSendRecvCount(task->func, comm->nRanks, 1);
      struct ncclProxyOp proxyOp;
      uint32_t chunkSize, directFlags = 0;
      size_t nBytes = globalBytesPerElement * task->count;
      NCCLCHECK(calcCollChunking(comm, task, nChannels, nBytes, &chunkSize, &directFlags, &proxyOp));
      devWork->channelLo = 0;
      devWork->channelHi = nChannels - 1;
      // RCCL: CollNet path never set task->nChannels; profiler received 0.
      // task->nChannels is uint16_t — clamp to UINT16_MAX so ENABLE_WARP_SPEED
      // (MAXCHANNELS=512) doesn't wrap.
      task->nChannels = (nChannels <= UINT16_MAX) ? (uint16_t)nChannels : UINT16_MAX;
      devWork->collnet.count = task->count;
      devWork->collnet.chunkCount = chunkSize / ncclTypeSize(task->datatype);
      devWork->direct = directFlags;

      uint64_t proxyOpId = uint64_t(plan->collOpCount++) << 1 | 0;
      for (int c = devWork->channelLo; c <= (int)devWork->channelHi; c++) {
        proxyOp.channelId = c;
        proxyOp.opCount = proxyOpId;
        proxyOp.task.coll = task;
        proxyOp.rank = comm->rank;
        proxyOp.eActivationMask = task->eActivationMask;
        addWorkBatchToPlan(comm, plan, c, workNode->workType, task->devFuncId, task->func, plan->workBytes);
        // for Direct Reduce Scatter (DRS), we don't need to add proxy op
        bool isDRS = task->func == ncclFuncReduceScatter && comm->enableDirectReduceScatter;
        if (!isDRS && task->func != ncclFuncAlltoAllGda && task->func != ncclFuncAlltoAllvGda) {
          NCCLCHECK(addProxyOpIfNeeded(comm, plan, &proxyOp));
        }
      }
    } else {
      // not task->isCollnet
      int trafficPerByte = ncclFuncTrafficPerByte(task->func, comm->nRanks);
      if (task->protocol == NCCL_PROTO_LL) trafficPerByte *= 4;
      struct ncclCollChannelLayout layout = ncclComputeCollChannelLayout(
        task->count, elementSize, trafficPerByte, trafficPerChannel, currentTraffic, channelId, nMaxChannels[kind]);
      channelId += layout.channelOffset;
      int elementsPerCell = layout.elementsPerCell;
      size_t trafficPerElement = elementSize * trafficPerByte;
      int nMidChannels = layout.nMidChannels;
      int nChannels = layout.nChannels;
      size_t countLo = layout.countLo;
      size_t countMid = layout.countMid;
      size_t countHi = layout.countHi;

      // Update number of channels propagated to the profiler. task->nChannels
      // is uint16_t — wide enough for MAXCHANNELS=256 without wrap.
      task->nChannels = (uint16_t)nChannels;

      // Ensure room for worst case of one new batch per channel
      if (!ncclTestBudget(budget, plan->nWorkBatches + nChannels, plan->workBytes + workNode->size)) {
        return collOverBudget(plan, task, nChannels, budget);
      }

      devWork->channelLo = channelId;
      devWork->channelHi = channelId + nChannels - 1;
      task->channelLo = (uint16_t)channelId;
      task->channelHi = (uint16_t)(channelId + nChannels - 1);
      devWork->cbd.countLo = countLo;
      devWork->cbd.countMid = countMid;
      devWork->cbd.countHi = countHi;

      // calcCollChunking() uses global bytes instead of traffic which differs
      // in that allreduce isn't multiplied by 2.
      size_t globalBytesPerElement = elementSize * ncclFuncMaxSendRecvCount(task->func, comm->nRanks, 1);
      struct ncclProxyOp proxyOpLo, proxyOpMid, proxyOpHi;

      size_t nBytes = globalBytesPerElement * task->count;
      devWork->connIndex = 0;
      if (task->protocol == NCCL_PROTO_SIMPLE && task->algorithm == NCCL_ALGO_RING) {
        if (comm->useIntraNet && nBytes > rcclParamIntraNetThreshold()) {
          devWork->connIndex = NCCL_CONN_IDX_P2P_NET;
        }
      }

      uint32_t chunkSize, directFlags = 0;
      size_t grainSize = rcclProtoGrainSize(task->protocol, comm);

      if (countLo != 0) {
        NCCLCHECK(calcCollChunking(comm, task, /*nChannels=*/1, globalBytesPerElement * countLo, &chunkSize,
                                   &directFlags, &proxyOpLo));
        devWork->cbd.chunkGrainsLo = chunkSize / grainSize;
      }
      if (countHi != 0) {
        NCCLCHECK(calcCollChunking(comm, task, /*nChannels=*/1, globalBytesPerElement * countHi, &chunkSize,
                                   &directFlags, &proxyOpHi));
        devWork->cbd.chunkGrainsHi = chunkSize / grainSize;
      }
      if (nMidChannels != 0) {
        NCCLCHECK(calcCollChunking(comm, task, /*nChannels=*/1, globalBytesPerElement * countMid, &chunkSize,
                                   &directFlags, &proxyOpMid));
        devWork->cbd.chunkGrainsMid = chunkSize / grainSize;
      }
      devWork->direct = directFlags;

      // Update the current channel and vacant traffic budget.
      if (countHi != 0) {
        channelId += nChannels - 1;
        currentTraffic = layout.cellsHi * elementsPerCell * trafficPerElement;
      } else if (nMidChannels != 0) {
        channelId += nChannels;
        currentTraffic = 0;
      } else {
        currentTraffic += layout.cellsLo * elementsPerCell * trafficPerElement;
      }

      if (currentTraffic >= trafficPerChannel && channelId + 1 != nMaxChannels[kind]) {
        channelId += 1;
        currentTraffic = 0;
      }

      uint64_t proxyOpId = uint64_t(plan->collOpCount++) << 1 | 0;
      for (int c = devWork->channelLo; c <= (int)devWork->channelHi; c++) {
        struct ncclProxyOp* proxyOp;
        if (c == (int)devWork->channelLo) {
          proxyOp = &proxyOpLo;
          proxyOp->loopOffset = 0;
          proxyOp->channelSize = countLo * elementSize;
        } else if (c == (int)devWork->channelHi) {
          proxyOp = &proxyOpHi;
          proxyOp->loopOffset = (countLo + nMidChannels * countMid) * elementSize;
          proxyOp->channelSize = countHi * elementSize;
        } else {
          proxyOp = &proxyOpMid;
          proxyOp->loopOffset = (countLo + (c - devWork->channelLo - 1) * countMid) * elementSize;
          proxyOp->channelSize = countMid * elementSize;
        }
        proxyOp->channelId = c;
        proxyOp->opCount = proxyOpId;
        proxyOp->task.coll = task;
        proxyOp->rank = comm->rank;
        proxyOp->ringAlgo = NULL;
        if (proxyOp->reg && task->algorithm == NCCL_ALGO_RING && (task->recvNetHandles[c] || task->sendNetHandles[c])) {
          if (task->func == ncclFuncAllGather) {
            proxyOp->ringAlgo =
              new RingAGAlgorithm(task->sendbuff, task->recvbuff, comm->nRanks, comm->channels[c].ring.userRanks,
                                  proxyOp->chunkSteps, proxyOp->sliceSteps, proxyOp->chunkSize, proxyOp->sliceSize,
                                  proxyOp->loopOffset, proxyOp->channelSize, elementSize, task->count * elementSize,
                                  task->sendNetHandles[c], task->recvNetHandles[c], task->srecvNetHandles[c]);
          } else if (task->func == ncclFuncAllReduce) {
            proxyOp->ringAlgo =
              new RingARAlgorithm(task->sendbuff, task->recvbuff, comm->nRanks, comm->channels[c].ring.index,
                                  proxyOp->chunkSteps, proxyOp->sliceSteps, proxyOp->chunkSize, proxyOp->sliceSize,
                                  proxyOp->loopOffset, proxyOp->channelSize, elementSize, task->sendNetHandles[c],
                                  task->recvNetHandles[c], task->srecvNetHandles[c]);
          } else if (task->func == ncclFuncBroadcast) {
            proxyOp->ringAlgo =
              new RingBCAlgorithm(task->sendbuff, task->recvbuff, comm->rank, task->root, comm->nRanks,
                                  comm->channels[c].ring.userRanks, proxyOp->chunkSteps, proxyOp->sliceSteps,
                                  proxyOp->chunkSize, proxyOp->sliceSize, proxyOp->loopOffset, proxyOp->channelSize,
                                  task->sendNetHandles[c], task->recvNetHandles[c], task->srecvNetHandles[c]);
          }
          proxyOp->ringAlgo->incRefCount();
        }
        proxyOp->eActivationMask = task->eActivationMask;
        proxyOp->nChannels = nChannels;
        proxyOp->connIndex = 0;
        if (task->protocol == NCCL_PROTO_SIMPLE && task->algorithm == NCCL_ALGO_RING) {
          if (comm->useIntraNet && nBytes > rcclParamIntraNetThreshold()) {
            proxyOp->connIndex = NCCL_CONN_IDX_P2P_NET;
          }
        }
        addWorkBatchToPlan(comm, plan, c, workNode->workType, task->devFuncId, task->func, plan->workBytes);
        // Coverity reports "proxyOp->connection" as being possibly uninitialized.  It's hard to
        // determine if that's actually true but it's also not clear if that would be an issue.
        // coverity[uninit_use_in_call:FALSE]
        // for Direct Reduce Scatter (DRS), we don't need to add proxy op
        bool isDRS = task->func == ncclFuncReduceScatter && comm->enableDirectReduceScatter;
        if (!isDRS && task->func != ncclFuncAlltoAllGda && task->func != ncclFuncAlltoAllvGda) {
          NCCLCHECK(addProxyOpIfNeeded(comm, plan, proxyOp));
        }
      }
    }

    for (int c = devWork->channelLo; c <= devWork->channelHi; ++c) {
      int maskIdx = c / 64;
      int relativeIdx = c % 64;
      plan->channelMask.masks[maskIdx] |= (1ull << relativeIdx);
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    plan->threadPerBlock = std::max(plan->threadPerBlock, rcclPlanThreadsPerBlock(comm, task->nWarps));
#else
    plan->threadPerBlock = std::max(plan->threadPerBlock, 192 /* 3*WARP_SIZE */);
#endif
    // per-coll cgaClusterSize is applied to the plan. User should use consistent cgaClusterSize in a Group.
    plan->cgaClusterSize = task->cgaClusterSize;
    if (task->launchCompletionEvent != nullptr) {
      plan->launchCompletionEvent = task->launchCompletionEvent;
    }
    if (!plan->kernelSpecialized) {
      int kernelIndex = ncclGetKernelIndex(comm);
      plan->kernelFn = ncclKerns[kernelIndex].kernelFn;
      plan->kernelSpecialized = ncclKerns[kernelIndex].specialized;
    }
    // Profiler
    plan->groupApiEventHandle = task->groupApiEventHandle;

    if (comm->rank == 0) {
      int chLo = devWork->channelLo, chHi = devWork->channelHi;
      const char* algoStr = ncclAlgoToString(task->algorithm);
#ifdef ENABLE_WARP_SPEED
      // WarpSpeed packs task->nWarps logical channels per physical block; report it as
      // "RING*" over the physical block count so this line matches rcclGetCollImplInfo.
      if (task->useWarpSpeed && task->nWarps > 0) {
        int phys = task->nMaxChannels / task->nWarps;
        chLo = 0;
        chHi = phys > 0 ? phys - 1 : 0;
        algoStr = "RING*";
      }
#endif
      char cgaCSBuf[30];
      // Append the cgaClusterSize info only if the value is non-default (not 4).
      if (plan->cgaClusterSize != 4 && ncclDebugShouldLog(NCCL_LOG_INFO, NCCL_TUNING, ncclDebugMask)) {
        snprintf(cgaCSBuf, sizeof(cgaCSBuf), " cgaClusterSize %d", plan->cgaClusterSize);
      } else {
        cgaCSBuf[0] = '\0';
      }
      INFO(NCCL_TUNING, "%s: %ld Bytes -> Algo %s proto %s channel{Lo..Hi}={%d..%d}%s", ncclFuncToString(task->func),
           task->count * ncclTypeSize(task->datatype), algoStr, ncclProtoToString(task->protocol), chLo, chHi,
           cgaCSBuf);

      if (task->isCollnet) {
        TRACE(NCCL_COLL,
              "Collective %s(%s, %s, %s, %s) count=%ld devFuncId=%d channel{Lo..Hi}={%d..%d} count=%ld chunkCount=%d",
              ncclFuncToString(task->func), ncclDevRedOpToString(task->opDev.op), ncclDatatypeToString(task->datatype),
              ncclAlgoToString(task->algorithm), ncclProtoToString(task->protocol), (long)task->count, task->devFuncId,
              devWork->channelLo, devWork->channelHi, (long)devWork->collnet.count, devWork->collnet.chunkCount);
      } else {
        TRACE(NCCL_COLL,
              "Collective %s(%s, %s, %s, %s) count=%ld devFuncId=%d channel{Lo..Hi}={%d..%d} "
              "count{Lo,Mid,Hi}={%ld,%ld,%ld} chunkBytes{Lo,Mid,Hi}={%d,%d,%d}",
              ncclFuncToString(task->func), ncclDevRedOpToString(task->opDev.op), ncclDatatypeToString(task->datatype),
              ncclAlgoToString(task->algorithm), ncclProtoToString(task->protocol), (long)task->count, task->devFuncId,
              devWork->channelLo, devWork->channelHi, (long)devWork->cbd.countLo, (long)devWork->cbd.countMid,
              (long)devWork->cbd.countHi, int(devWork->cbd.chunkGrainsLo * rcclProtoGrainSize(task->protocol, comm)),
              int(devWork->cbd.chunkGrainsMid * rcclProtoGrainSize(task->protocol, comm)),
              int(devWork->cbd.chunkGrainsHi * rcclProtoGrainSize(task->protocol, comm)));
        // channel traffic counter
#ifdef ENABLE_TRACE
        channelCounts[devWork->channelLo] += (long)devWork->cbd.countLo;
        if (devWork->channelLo != devWork->channelHi) channelCounts[devWork->channelHi] += (long)devWork->cbd.countHi;
        for (int c = devWork->channelLo + 1; c < devWork->channelHi; c++)
          channelCounts[c] += (long)devWork->cbd.countMid;
#endif
      }
    }

    for (int i = 0; i < task->nCleanupQueueElts; i++) {
      ncclIntruQueueEnqueue(&plan->cleanupQueue, ncclIntruQueueDequeue(&planner->collCleanupQueue));
    }
    ncclIntruQueueDequeue(&planner->collTaskQueue);
    ncclIntruQueueDequeue(&planner->collWorkQueue);
    nPlanColls -= 1;
    planner->nTasksColl -= 1;
    ncclIntruQueueEnqueue(&plan->collTaskQueue, task);
    ncclIntruQueueEnqueue(&plan->workQueue, workNode);
    plan->workBytes += workNode->size;
  }

#ifdef ENABLE_TRACE
  char line[1024];
  int offset = 0;
  for (int c = 0; c < MAXCHANNELS; c++) {
    sprintf(line + offset, "%ld ", channelCounts[c]);
    offset = strlen(line);
  }
  TRACE(NCCL_COLL, "Channel traffic counts: %s", line);
#endif

  return ncclSuccess;
}

// Per-channel payload (in bytes) at/below which P2P send/recv uses the legacy LL protocol; above it
// SIMPLE. Legacy LL carries one flag word per data word (~2x wire overhead), so it loses to SIMPLE
// relatively early -- internode alltoall sweeps show it regressing past ~16-32 KiB/channel. Default
// 4 KiB: the largest cutoff that avoids the legacy-LL mid-size regressions while keeping its win.
NCCL_PARAM(P2pLLThreshold, "P2P_LL_THRESHOLD", 4096);
// Non-empty only. ncclLoadParam treats "" as the default, so an empty value is not a user set.
// Read on each call: this is not the parameter's cached load, and a later set or unset must show.
static bool p2pLLThresholdUserSet() {
  const char* str = ncclGetEnv("NCCL_P2P_LL_THRESHOLD");
  return str && str[0] != '\0';
}
// Separate, independent threshold for the LL128 latency path (used on gfx942/gfx950 with
// NCCL_ALLOC_P2P_NET_LL_BUFFERS=1 and comm LL128 enabled, and on gfx1250 when
// NCCL_P2P_LL128_ENABLE=1). Default 16 KiB: internode alltoall/scatter/gather sweeps (1-16 nodes)
// show LL128 beats SIMPLE for every per-peer size <= 16 KiB at all scales; LL128's low (~1/8 gfx950,
// ~1/16 gfx1250) flag overhead keeps it beneficial well past the legacy-LL crossover, so it
// warrants a higher threshold than legacy LL. 0 means no upper bound (use LL128 for all sizes
// when the path is eligible).
NCCL_PARAM(P2pLL128Threshold, "P2P_LL128_THRESHOLD", 16384);
// gfx1250 P2P LL128 enablement. Default -1: SendRecv stays on legacy LL up to
// NCCL_P2P_LL_THRESHOLD (4 KiB/channel) then SIMPLE; no auto LL128. 0 = off.
// 1 = SendRecv uses LL128 from 0 through rcclGfx1250SendRecvLl128MaxBytes
// (4/8/16 ranks: 1 MiB / 512 KiB / 256 KiB); other rank counts and AlltoAll keep
// the NCCL_P2P_LL128_THRESHOLD opt-in. gfx942/gfx950 ignore this flag.
NCCL_PARAM(P2pLL128Enable, "P2P_LL128_ENABLE", -1);
RCCL_PARAM(P2pNetThreshold, "P2P_NET_THRESHOLD", 131072);
NCCL_PARAM(ChunkSize, "CHUNK_SIZE", 0);

// Need this temporary parameter to disable p2p batching to avoid some dips at 4MB - 32 MB message size at large scale
// This parameter must be removed after further investigation,
// Note that NCCL enables batching by default and it is needed to achieve perf for with smaller messages <= 4MB
// Fusion size cutoff policy: see rcclP2pBatchCutoff in channel.h.
RCCL_PARAM(P2pBatchEnable, "P2P_BATCH_ENABLE", -1);
RCCL_PARAM(P2pBatchThreshold, "P2P_BATCH_THRESHOLD", -1);
// Let direct Send/Recv/SendRecv operations use a wider P2P channel tile while
// preserving the communicator-wide peer split for P2P-backed collectives.
// 128 is the largest validated width for one work; a single direct work over 256 channels starved
// progress in testing. Launches whose works together span 256 channels are as common as AllToAll's.
RCCL_PARAM(P2pDirectMaxChannels, "P2P_DIRECT_MAX_CHANNELS", 0);

int rcclEffectiveP2pBatchEnable(struct ncclComm* comm) {
  auto userInput = rcclParamP2pBatchEnable();
  if (userInput >= 0) return userInput;
  if (comm->nNodes <= 1) return 0;
  bool isGfx950 = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950");
  return (isGfx950 && !rcclUseAinic()) ? 1 : 0;
}

// With P2P batching off, an in-place send/recv-to-self pair is never run: scheduleP2pTasksToPlan
// drops it, and taskAppend's per-peer fan-out does not post it. One predicate, so the two agree.
static bool p2pDropsInPlaceSelfPair(struct ncclComm* comm, const void* selfSendBuff, const void* selfRecvBuff) {
  return selfSendBuff == selfRecvBuff && rcclEffectiveP2pBatchEnable(comm) == 0;
}

static bool rcclP2pBatchEligible(struct ncclComm* comm, ssize_t sendBytes, ssize_t recvBytes) {
  const char* gcn = comm->topo->nodes[GPU].nodes[0].gpu.gcn;
  ssize_t cutoff = rcclP2pBatchCutoff(gcn, comm->nNodes, sendBytes, recvBytes, (ssize_t)rcclParamP2pBatchThreshold());
  return rcclP2pBatchEligible(rcclEffectiveP2pBatchEnable(comm), sendBytes, recvBytes, cutoff);
}

bool rcclP2pDirectApi(ncclFunc_t collAPI) {
  return collAPI == ncclFuncSend || collAPI == ncclFuncRecv || collAPI == ncclFuncSendRecv;
}

bool rcclP2pTaskUsesCe(struct ncclComm* comm, ncclFunc_t collAPI, int peer) {
  if (!rcclP2pDirectApi(collAPI) || !ncclP2pUsesMemcpy() || !comm->isAllDirectP2p || !comm->isAllCudaP2p) return false;
  if (peer < 0 || peer >= comm->nRanks || peer == comm->rank || comm->peerInfo == nullptr) return false;
  return comm->peerInfo[peer].hostHash == comm->peerInfo[comm->rank].hostHash && comm->peerInfo[peer].hasFineGrain &&
         comm->peerInfo[comm->rank].hasFineGrain;
}

int rcclP2pTaskConnIndex(struct ncclComm* comm, ncclFunc_t collAPI, int peer) {
  return rcclP2pTaskUsesCe(comm, collAPI, peer) ? NCCL_CONN_IDX_P2P_CE : 1;
}

// Number of the p2pnChannelsPerPeer parts a task of collAPI uses and connects. Multi-node AINIC Scatter
// and AlltoAll use and connect only the most parts whose nRanks - 1 flows per rank still fit the pool;
// connecting more slows them down. A user-set nChannelsPerNetPeer is kept, as in
// ncclTopoComputeP2pChannels. Depend only on values both ends of a pair share, or they disagree on the parts.
int rcclP2pTaskParts(struct ncclComm* comm, ncclFunc_t collAPI, int peer) {
  if (rcclP2pTaskUsesCe(comm, collAPI, peer))
    return rcclP2pCeChannelsPerPeerCap(comm->p2pnChannelsPerPeer, comm->p2pnChannels, comm->cudaArch == 1250,
                                       /*useMemcpy=*/true, rcclParamP2pCeChannelsPerPeer());
  if ((collAPI == ncclFuncScatter || collAPI == ncclFuncAlltoAll) && comm->nNodes > 1 &&
      comm->config.nChannelsPerNetPeer == NCCL_CONFIG_UNDEF_INT && rcclUseAinic()) {
    int partsThatFit = comm->p2pnChannels / (comm->nRanks - 1);
    return std::min(comm->p2pnChannelsPerPeer, partsThatFit >= 1 ? pow2Down(partsThatFit) : 1);
  }
  return comm->p2pnChannelsPerPeer;
}

RCCL_PARAM_DECLARE(SaturateP2pNChannels);

static int rcclP2pPolicyChannels(struct ncclComm* comm, struct ncclTaskP2p* task) {
  struct Policy {
    const char* arch;
    ncclFunc_t collAPI;
    int nChannels;
  };
  if (task == nullptr) return -1;
  // The Scatter/AlltoAll part limit is about network flows, so it applies with P2P disabled too.
  int taskParts = rcclP2pTaskParts(comm, task->collAPI, task->root);
  if (taskParts < comm->p2pnChannelsPerPeer) return taskParts;
  // Remote gfx942 alltoall peers share one NIC. 2 is the count the 2x8
  // sweep restored. paths.cc already fitted the stored count to p2pMaxPeers,
  // so 2 or below is left alone. Same-node peers, send, and sendrecv are
  // not capped. The fallback still uses the NIC when P2P is disabled.
  // Skipped when the user set nChannelsPerNetPeer or RCCL_SATURATE_P2P_NCHANNELS.
  if (comm->nNodes > 1 && task->collAPI == ncclFuncAlltoAll &&
      comm->config.nChannelsPerNetPeer == NCCL_CONFIG_UNDEF_INT &&
      (rcclParamSaturateP2pNChannels() == 0 || rcclParamSaturateP2pNChannels() == RCCL_VALUE_UNSET) &&
      comm->rankToNode[task->root] != comm->node &&
      IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942") &&
      comm->p2pnChannelsPerPeer > 2)
    return 2;
  // The policies below target direct P2P/IPC traffic only. When P2P is disabled,
  // preserve the normal channel selection for the fallback transport.
  if (ncclParamP2pDisable()) return -1;
  constexpr Policy policies[] = {
    // Two-channel full-mesh traffic has high variance on gfx110x. Keep the
    // workaround specific to AllToAll (outside the AINIC part limit above) so Gather,
    // SendRecv and Scatter retain their higher-throughput multi-channel paths.
    {"gfx110", ncclFuncAlltoAll, 1},
  };
  for (const auto& policy : policies) {
    if (task->collAPI == policy.collAPI &&
        IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, policy.arch)) return policy.nChannels;
  }
  return -1;
}

static int computeP2pChannels(ssize_t bytes, int nChannelsMin, int nChannelsMax, ssize_t stepSize, int nNodes) {
  if (bytes == -1) return 0;
  if (bytes == 0) return 1;

  ssize_t minPartSize = nNodes > 1 ? stepSize / 2 : stepSize / 8;
  ssize_t maxPartSize = nNodes > 1 ? stepSize : stepSize * 32;
  // Compare in ssize_t: with a one-byte minimum part the part count is the byte count, which does
  // not fit an int from 2 GiB.
  int nChannels = (int)std::min<ssize_t>(nChannelsMin, divUp(bytes, minPartSize));
  size_t partSize = std::max(minPartSize, divUp(bytes, nChannels));
  while (partSize > maxPartSize && nChannels <= nChannelsMax / 2) {
    nChannels *= 2;
    partSize = divUp(bytes, nChannels);
  }
  return nChannels;
}

// FIFO bytes per scheduled P2P chunk (before LL flag packing). A CE connector's step buffer is
// sized independently of NCCL_CHUNK_SIZE, so clamp a user-set paramChunkSize to it instead of
// using it directly.
static int computeP2pChunkSize(int stepSize, int protocol, ssize_t bytes, bool network, bool copyEngine,
                               ssize_t paramChunkSize) {
  if (paramChunkSize != 0) return copyEngine ? (int)std::min<ssize_t>(paramChunkSize, stepSize) : (int)paramChunkSize;
  int chunkSize = stepSize;
  if (network) {
    if (protocol == NCCL_PROTO_SIMPLE && bytes < stepSize) chunkSize /= 4;
    else if (bytes < 8 * stepSize) chunkSize /= 2;
  }
  return chunkSize;
}

static inline int p2pPayloadPerChunk(int chunkSize, int protocol) {
  return protocol == NCCL_PROTO_LL ? chunkSize / 2 : chunkSize;
}

// Peers reached through the P2P transport: the same host, or the same MNNVL clique.
bool rcclP2pPeerIsLocal(struct ncclComm* comm, int peer) {
  if (peer < 0 || peer >= comm->nRanks || comm->peerInfo == nullptr) return false;
  if (comm->peerInfo[peer].hostHash == comm->peerInfo[comm->rank].hostHash) return true;
  if (!comm->MNNVL || comm->clique.ranks == nullptr) return false;
  for (int i = 0; i < comm->clique.size; i++)
    if (comm->clique.ranks[i] == peer) return true;
  return false;
}

// Depends only on what both ends of a transfer share (API, peer pair, comm-wide sizes), never on
// the other tasks of a group, so sender and receiver agree on the channels.
int rcclP2pChannelStrideForApi(struct ncclComm* comm, ncclFunc_t collAPI, int peer, int directMaxChannels,
                               bool useMemcpy) {
  bool directApi = collAPI == ncclFuncSend || collAPI == ncclFuncRecv || collAPI == ncclFuncSendRecv;
  // A self transfer is one local copy work with one partitioning for both directions. Mixed API
  // groups can otherwise widen only one side and copy beyond the other side's final partition.
  if (peer == comm->rank || directMaxChannels <= 0 || !directApi || useMemcpy || ncclParamP2pDisable() ||
      comm->p2pNet || !rcclP2pPeerIsLocal(comm, peer))
    return comm->p2pnChannelsPerPeer;
  // A split round needs both work records plus the widened and per-peer batches in one empty plan.
  // Work spills only when the non-persistent FIFO budget can hold both records; otherwise reserve
  // their inline bytes before deriving how many channel batches fit.
  ssize_t splitWorkBytes = 2 * sizeof(struct ncclDevWorkP2p);
  ssize_t inlineWorkBytes = splitWorkBytes <= comm->workFifoBytes / 2 ? 0 : splitWorkBytes;
  ssize_t batchBytes =
    ssize_t(comm->workArgsBytes) - ssize_t(sizeof(struct ncclDevKernelArgs)) - inlineWorkBytes;
  int argsRoom = std::max<ssize_t>(0, batchBytes / ssize_t(sizeof(struct ncclDevWorkBatch))) -
                 comm->p2pnChannelsPerPeer;
  // The shifted multi-node mapping only tells p2pnChannels >> shift parts apart.
  int poolParts = (comm->nNodes > 2 && comm->p2pChannelShiftSize >= 0) ?
                    comm->p2pnChannels >> comm->p2pChannelShiftSize :
                    comm->p2pnChannels;
  int limit = std::min(std::min(poolParts, argsRoom), std::min(directMaxChannels, 128));
  if (limit <= comm->p2pnChannelsPerPeer) return comm->p2pnChannelsPerPeer;
  return std::max(comm->p2pnChannelsPerPeer, pow2Down(limit));
}

static int rcclP2pChannelStride(struct ncclComm* comm, const struct ncclTaskP2p* task) {
  if (task == nullptr) return comm->p2pnChannelsPerPeer;
  return rcclP2pChannelStrideForApi(comm, task->collAPI, task->root, rcclParamP2pDirectMaxChannels(),
                                    ncclP2pUsesMemcpy());
}

// Whether a direction takes its whole widened tile: only when its SIMPLE plan reaches that tile, a
// function of its size that both ends share. Widened connectors are kernel P2P, whose SIMPLE step is
// p2pChunkSize, so the scheduler's reservation and addP2pToPlan's emission agree on it.
static bool rcclP2pTakesWideTile(struct ncclComm* comm, ssize_t bytes, int wideStride, int perPeerStride,
                                 int policyChannels, int maxCTAs) {
  return wideStride > perPeerStride && wideStride <= maxCTAs &&
         (policyChannels <= 0 || policyChannels >= wideStride) && bytes > 0 &&
         computeP2pChannels(bytes, wideStride, wideStride, comm->p2pChunkSize, comm->nNodes) >= wideStride;
}

// nChannelsMax is the per-peer tile. A widened direct direction takes its whole tile only when its
// SIMPLE plan reaches it, a function of its size that both ends share. Any smaller transfer keeps the
// per-peer bounds, so it is planned, protocol included, exactly as without widening. Both ends see
// the same transport, so network connections stay on the per-peer tile on both.
static void rcclP2pWidenChannelBounds(struct ncclComm* comm, struct ncclTaskP2p* const* p2pTasks, const ssize_t* bytes,
                                      const bool* directP2p, const int* kChannels, int nChannelsMax, int maxCTAs,
                                      int* p2pChMin, int* p2pChMax, int* dirMax) {
  for (int dir = 0; dir < 2; dir++) {
    int requestedStride = std::max(nChannelsMax, rcclP2pChannelStride(comm, p2pTasks[dir]));
    bool takesWide =
      directP2p[dir] && rcclP2pTakesWideTile(comm, bytes[dir], requestedStride, nChannelsMax, kChannels[dir], maxCTAs);
    dirMax[dir] = takesWide ? requestedStride : nChannelsMax;
    if (!takesWide) continue;
    p2pChMax[dir] = kChannels[dir] > 0 ? std::min(kChannels[dir], requestedStride) : requestedStride;
    p2pChMin[dir] = kChannels[dir] > 0 ? p2pChMax[dir] : requestedStride;
  }
}

// Whether a connector runs on the kernel P2P transport, the only one a widened tile uses.
static bool rcclP2pConnIsDirect(const struct ncclConnector* conn, bool isSendNotRecv) {
  return conn->transportComm == (isSendNotRecv ? &p2pTransport.send : &p2pTransport.recv);
}

// Match addP2pToPlan's transport check before reserving the round. A direct task
// can be local by peer identity yet use NET or another proxy transport, in
// which case addP2pToPlan keeps it on the per-peer tile.
static bool rcclP2pTaskUsesNarrowTransport(struct ncclComm* comm, const struct ncclTaskP2p* task, int p2pRound,
                                           bool isSendNotRecv) {
  if (task == nullptr || task->root == comm->rank) return false;
  int connIndex = comm->p2pNet && task->bytes > rcclParamP2pNetThreshold() ? NCCL_CONN_IDX_P2P_NET : 1;
  uint8_t base = ncclP2pChannelBaseForRound(comm, p2pRound, rcclEffectiveP2pBatchEnable(comm));
  for (int part = 0; part < comm->p2pnChannelsPerPeer; part++) {
    int channelId = ncclP2pChannelForPart(comm->p2pnChannels, base, part, comm->p2pnChannelsPerPeer, comm->nNodes,
                                          comm->p2pChannelShiftSize);
    struct ncclChannelPeer* peer = comm->channels[channelId].peers[task->root];
    if (!rcclP2pConnIsDirect(isSendNotRecv ? &peer->send[connIndex] : &peer->recv[connIndex], isSendNotRecv))
      return true;
  }
  return false;
}

// The values addP2pToPlan selected for one round, which its work items carry.
struct rcclP2pRoundWorkArgs {
  uint8_t base;
  int p2pRound;
  bool batchP2P;
  int funcIdx;
  bool profileP2p;
  bool selfSend;
  int nProxyOps;
  int sendRank, recvRank;
  void *sendAddr, *recvAddr;
  ssize_t sendBytes, recvBytes;
  uint64_t sendOpCount, recvOpCount;
  int a2aMinPeers, a2aMaxPeers;
  const ssize_t* bytes; // recv: 0, send: 1 for every array below
  const int* connIndex;
  const int* nChannels;
  const bool* protoLatency;
  const bool* netRegistered;
  const bool* ipcRegistered;
  const int* chunkDataSize_u32fp8;
  const bool* proxied;
  void*** handles;
  struct ncclProxyOp* proxyOps;
  struct ncclTaskP2p** p2pTasks;
  struct channelMasks* p2pDirChannelMask;
};

// A work maps its parts with one stride (see sendrecv.h), the larger of the per-peer tile and
// its channel count.
static ncclResult_t rcclAddP2pWork(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                   const struct rcclP2pRoundWorkArgs* a, bool useRecv, bool useSend) {
  int workChannels[2] = {useRecv ? a->nChannels[0] : 0, useSend ? a->nChannels[1] : 0};
  int nWorkParts = std::max(workChannels[0], workChannels[1]);
  int channelStride = ncclP2pWorkChannelStride(comm->p2pnChannelsPerPeer, workChannels[1], workChannels[0]);
  bool wideP2P =
    channelStride > comm->p2pnChannelsPerPeer && !(useRecv && a->proxied[0]) && !(useSend && a->proxied[1]);

  struct ncclWorkList* workNode = ncclMemoryStackAllocInlineArray<ncclWorkList, ncclDevWorkP2p>(&comm->memScoped, 1);
  workNode->workType = ncclDevWorkTypeP2p;
  workNode->size = sizeof(struct ncclDevWorkP2p);
  ncclIntruQueueEnqueue(&plan->workQueue, workNode);
  uint32_t workOffset = plan->workBytes;
  plan->workBytes += sizeof(struct ncclDevWorkP2p);

  struct ncclDevWorkP2p* work = (struct ncclDevWorkP2p*)(workNode + 1);
  work->nP2pChannels = comm->p2pnChannels;
  work->channelBase = a->base;
  work->nSendChannels = workChannels[1];
  work->sendProtoLL = a->protoLatency[1];
  work->sendNetReg = a->netRegistered[1];
  work->sendIpcReg = a->ipcRegistered[1];
  work->sendChunkSize_u32fp8 = a->chunkDataSize_u32fp8[1];
  work->sendRank = a->sendRank;
  work->sendAddr = a->sendAddr;
  work->sendBytes = (!useSend || a->sendBytes == -1) ? 0 : a->sendBytes;
  work->sendConnIndex = a->connIndex[1];
  work->sendOpCount = a->sendOpCount;
  work->nRecvChannels = workChannels[0];
  work->recvProtoLL = a->protoLatency[0];
  work->recvNetReg = a->netRegistered[0];
  work->recvIpcReg = a->ipcRegistered[0];
  work->recvChunkSize_u32fp8 = a->chunkDataSize_u32fp8[0];
  work->recvRank = a->recvRank;
  work->recvAddr = a->recvAddr;
  work->recvBytes = (!useRecv || a->recvBytes == -1) ? 0 : a->recvBytes;
  // One bit covers both directions, so it has to hold if either task asked for KernelCh.
  work->profilerEnabled = 0;
  if (ncclProfilerPluginLoaded()) {
    for (int dir = 0; dir < 2; dir++) {
      if (workChannels[dir] && a->p2pTasks[dir] && (a->p2pTasks[dir]->eActivationMask & ncclProfileKernelCh)) {
        work->profilerEnabled = 1;
        break;
      }
    }
  }
  work->recvConnIndex = a->connIndex[0];
  work->recvOpCount = a->recvOpCount;

  for (int part = 0; part < nWorkParts; part++) {
    int channelId =
      ncclP2pChannelForPart(comm->p2pnChannels, a->base, part, channelStride, comm->nNodes, comm->p2pChannelShiftSize);
    plan->channelMask.masks[channelId / 64] |= uint64_t(1) << (channelId % 64);
    // Each direction uses its first a->nChannels[dir] parts; track per-direction
    // channels so the profiler emits KernelCh per direction (see profiler.cc).
    if (a->profileP2p) {
      for (int i = 0; i < 2; i++)
        if (part < workChannels[i]) a->p2pDirChannelMask[i].masks[channelId / 64] |= uint64_t(1) << (channelId % 64);
    }
    // Add batch first.
    addWorkBatchToPlan(comm, plan, channelId, ncclDevWorkTypeP2p, a->funcIdx, NCCL_PROGRESS_P2P_COUNTER_INDEX,
                       workOffset, a->p2pRound, a->batchP2P, wideP2P);
    // Add proxy ops.
    for (int dir = 0; dir < a->nProxyOps; dir++) {
      // Partition steps across channels.
      int nParts = dir ? work->nSendChannels : work->nRecvChannels;
      void* addr = dir ? work->sendAddr : work->recvAddr;
      size_t bytes = dir ? work->sendBytes : work->recvBytes;
      if (ncclProfilerProxyDiagEnabled()) {
        a->proxyOps[dir].totalBytes = bytes;
      }
      a->proxyOps[dir].recvbuff = nullptr;
      if (nParts <= part) {
        a->proxyOps[dir].nsteps = 0;
      } else if (bytes == 0) {
        a->proxyOps[dir].nsteps = 1;
        a->proxyOps[dir].nbytes = 0;
      } else {
        size_t chunkDataSize = u32fp8Decode(dir ? work->sendChunkSize_u32fp8 : work->recvChunkSize_u32fp8);
        size_t partBeg, partEnd;
        ncclP2pPartBounds(nParts, part, bytes, &partBeg, &partEnd);
        if (a->proxyOps[dir].reg) {
          (dir ? a->proxyOps[dir].sendbuff : a->proxyOps[dir].recvbuff) = (uint8_t*)addr + partBeg;
          (dir ? a->proxyOps[dir].sendMhandle : a->proxyOps[dir].recvMhandle) = a->handles[dir][part];
          a->proxyOps[dir].nbytes = partEnd - partBeg;
          a->proxyOps[dir].nsteps = DIVUP(a->proxyOps[dir].nbytes, NCCL_MAX_NET_SIZE);
        } else {
          a->proxyOps[dir].nsteps = divUp(partEnd - partBeg, chunkDataSize);
          a->proxyOps[dir].nbytes = std::min(partEnd - partBeg, chunkDataSize);
        }
        if (a->proxyOps[dir].protocol == NCCL_PROTO_LL) {
          // Convert data bytes to wire bytes (legacy LL carries one flag word per data word).
          a->proxyOps[dir].nbytes *= 2;
          a->proxyOps[dir].nbytes = roundUp(a->proxyOps[dir].nbytes, sizeof(union ncclLLFifoLine));
        } else if (a->proxyOps[dir].protocol == NCCL_PROTO_LL128) {
          // Convert data bytes to wire bytes (LL128 data lines carry an extra flag word).
          a->proxyOps[dir].nbytes = divUp(a->proxyOps[dir].nbytes, comm->ll128DataElems * sizeof(uint64_t)) *
                                    comm->ll128LineElems * sizeof(uint64_t);
        }
      }

      if (a->proxyOps[dir].nsteps != 0) {
        // Calculate the opCount after adding batch since then the batch count will
        // equal one plus the batch index this p2p settled in.
        a->proxyOps[dir].channelId = channelId;
        a->proxyOps[dir].opCount = uint64_t(comm->planner.wipPlan.channels[channelId].nWorkBatchesP2p) << 1 | 1;
        a->proxyOps[dir].nChannels = a->nChannels[dir];
        a->proxyOps[dir].nPeers = a->a2aMaxPeers;
        a->proxyOps[dir].minPeers = a->a2aMinPeers;
        NCCLCHECK(ncclAddProxyOpIfNeeded(comm, plan, &a->proxyOps[dir]));
      }
    }
  }
  return ncclSuccess;
}

static ncclResult_t rcclAddP2pRoundWorks(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                         const struct rcclP2pRoundWorkArgs* a, bool* recvFirstOut) {
  // Each direction uses the per-peer tile, or the widened tile of a large direct transfer, as
  // the peer does. Directions on different tiles need separate works; the widened one goes first
  // on every rank so both ends see the same order on channels the two tiles share.
  int tile[2] = {std::max(comm->p2pnChannelsPerPeer, a->nChannels[0]),
                 std::max(comm->p2pnChannelsPerPeer, a->nChannels[1])};
  // The profiler counts one KernelCh step per work and channel, so each work of a split round is a
  // pair of its own, numbered in emission order.
  if (!a->selfSend && a->bytes[0] != -1 && a->bytes[1] != -1 && tile[0] != tile[1]) {
    bool recvFirst = tile[0] > tile[1];
    if (a->profileP2p) a->p2pTasks[recvFirst ? 0 : 1]->p2pPairId = ++plan->p2pPairCounter;
    NCCLCHECK(rcclAddP2pWork(comm, plan, a, recvFirst, !recvFirst));
    if (a->profileP2p) a->p2pTasks[recvFirst ? 1 : 0]->p2pPairId = ++plan->p2pPairCounter;
    NCCLCHECK(rcclAddP2pWork(comm, plan, a, !recvFirst, recvFirst));
    if (recvFirstOut) *recvFirstOut = recvFirst;
  } else {
    if (a->profileP2p) {
      ++plan->p2pPairCounter;
      for (int i = 0; i < 2; i++) {
        if (a->p2pTasks[i]) a->p2pTasks[i]->p2pPairId = plan->p2pPairCounter;
      }
    }
    NCCLCHECK(rcclAddP2pWork(comm, plan, a, true, true));
  }
  return ncclSuccess;
}

// Put p2p op in plan assuming there is sizeof(ncclDevWorkBatch) in batch budget
// and sizeof(ncclDevWorkP2p) in work budget. "sendRank" and "recvRank" must
// match the corresponding values for this round of the p2p schedule (no -1's).
// No-op's are encoded with a -1 size.
static ncclResult_t addP2pToPlan(struct ncclComm* comm, struct ncclKernelPlan* plan, int nChannelsMin, int nChannelsMax,
                                 int p2pRound, int sendRank, void* sendAddr, ssize_t sendBytes, int recvRank,
                                 void* recvAddr, ssize_t recvBytes, uint64_t sendOpCount, uint64_t recvOpCount,
                                 struct ncclTaskP2p** p2pTasks, int maxCTAs = MAXCHANNELS,
                                 bool* recvFirstOut = nullptr) {
  ncclResult_t ret = ncclSuccess;
  if (recvFirstOut) *recvFirstOut = false;
  int connIndex[2] = {p2pTasks[0] ? rcclP2pTaskConnIndex(comm, p2pTasks[0]->collAPI, recvRank) : 1,
                      p2pTasks[1] ? rcclP2pTaskConnIndex(comm, p2pTasks[1]->collAPI, sendRank) : 1};
  bool selfSend = (sendRank == comm->rank);
  const bool profileP2p = ncclProfilerPluginLoaded();
  // recv: dir=0, send: dir=1
  void* addrs[2] = {recvAddr, sendAddr};
  ssize_t bytes[2] = {recvBytes, sendBytes};
  bool hasLL[2] = {!selfSend, !selfSend};
  bool hasLL128[2] = {!selfSend, !selfSend};
  bool network[2] = {false, false};
  bool proxied[2] = {false, false}; // connections progressed by the proxy thread
  bool proxySameProcess[2] = {true, true};
  bool copyEngine[2] = {false, false};
  bool directP2p[2] = {!selfSend, !selfSend};
  void** handles[2] = {NULL, NULL};
  struct channelMasks p2pDirChannelMask[2] = {}; // per-direction channels (idx 0 recv, 1 send)
  // Keep policy direction-local so a different task paired in the same planner
  // round cannot change the channel count selected by this task's peer.
  int kChannels[2] = {rcclP2pPolicyChannels(comm, p2pTasks[0]), rcclP2pPolicyChannels(comm, p2pTasks[1])};
  int taskParts[2];
  for (int dir = 0; dir < 2; dir++)
    taskParts[dir] =
      p2pTasks[dir] ?
        std::min(nChannelsMax, rcclP2pTaskParts(comm, p2pTasks[dir]->collAPI, dir ? sendRank : recvRank)) :
        nChannelsMax;
  bool batchP2P = rcclP2pBatchEligible(comm, sendBytes, recvBytes);
  // Keep work-fusion size-gated (batchP2P) but select the channel map from the
  // communicator flag. Keying the map to eligibility collapsed large AllToAll
  // onto the flags-off layout and forced a dual pre-connect. Channel base must
  // also match task_posttuning / init, which have no per-op size.
  uint8_t base = ncclP2pChannelBaseForRound(comm, p2pRound, rcclEffectiveP2pBatchEnable(comm));
  struct ncclProxyOp proxyOps[2] = {};
  int nProxyOps = selfSend ? 0 : 2;
  // Latency-bound send/recv uses one of two separately-generated kernel variants:
  //   - LL128 kernel (reg=1): gfx942/gfx950 when NCCL_ALLOC_P2P_NET_LL_BUFFERS=1, and gfx1250 when
  //     NCCL_P2P_LL128_ENABLE=1. The kernel is built for all three so the table slot is a real
  //     function. Wire<->data chunk conversion uses comm->ll128LineElems/ll128DataElems
  //     (8/7 on gfx9, 16/15 on gfx1250) rather than the legacy-LL x2 factor.
  //   - legacy LL kernel (reg=0): every other arch/comm, or when the LL128 path is not selected.
  // The kernel variant is per P2P round (useLL128SendRecv is recomputed from protocol[0/1]
  // after selection). sendProtoLL/recvProtoLL can still differ for SIMPLE vs latency.
  // cudaArch is 100*major + 10*minor: 940 = gfx942, 950 = gfx950, 1250 = gfx1250.
  // LL128 send/recv requires ALL of:
  //   - ENABLE_LL128 compiled in: otherwise the reg=1 LL128 kernel is not built (see the arch guard
  //     in generate.py and DeviceLinker.cmake), yet the host func-id table still maps it, so
  //     selecting it would dispatch to a null/trap device slot.
  //   - comm->topo->ll128Enabled: the comm's LL128 gate (topology tuning / RCCL_LL128_FORCE_ENABLE;
  //     gfx1250 default-enables this in init).
  //   - gfx942/gfx950: NCCL_ALLOC_P2P_NET_LL_BUFFERS=1, which also stages the net LL128
  //     buffer for internodal P2P.
  //   - gfx1250: NCCL_P2P_LL128_ENABLE=1. SendRecv on 4/8/16 ranks uses LL128 from 0 through
  //     rcclGfx1250SendRecvLl128MaxBytes (1 MiB / 512 KiB / 256 KiB). Other rank counts and
  //     AlltoAll use NCCL_P2P_LL128_THRESHOLD. Default ENABLE=-1 stays on legacy LL then SIMPLE.
  //     Internodal still needs the LL128 staging buffer (allocated when ENABLE=1); if it is
  //     missing the op falls back to SIMPLE.
#if defined(ENABLE_LL128)
  bool p2pLl128Gfx9 = (comm->cudaArch == 940 || comm->cudaArch == 950) && comm->allocP2pNetLLBuffers;
  bool p2pLl128Gfx1250 = (comm->cudaArch == 1250) && ncclParamP2pLL128Enable() > 0;
  bool useLL128OptIn = comm->topo->ll128Enabled && (p2pLl128Gfx9 || p2pLl128Gfx1250);
  ssize_t srLl128Hi[2] = {0, 0};
  // ENABLE=1 SendRecv windows only. Default (ENABLE < 0) must not take LL128.
  if (p2pLl128Gfx1250 && comm->topo->ll128Enabled) {
    for (int t = 0; t < 2; t++) {
      if (p2pTasks[t] && (p2pTasks[t]->collAPI == ncclFuncSend || p2pTasks[t]->collAPI == ncclFuncRecv ||
                          p2pTasks[t]->collAPI == ncclFuncSendRecv))
        srLl128Hi[t] = rcclGfx1250SendRecvLl128MaxBytes(comm->cudaArch, comm->nNodes, comm->nRanks);
    }
  }
#else
  bool useLL128OptIn = false; // LL128 kernels not built (e.g. HIP < 6.1.33591)
  ssize_t srLl128Hi[2] = {0, 0};
#endif
  bool useLL128SendRecv = useLL128OptIn;
  if (comm->p2pNet) {
    for (int dir = 0; dir <= 1; dir++) {
      if (bytes[dir] > rcclParamP2pNetThreshold()) {
        bool ceConnector = connIndex[dir] == NCCL_CONN_IDX_P2P_CE;
        connIndex[dir] = NCCL_CONN_IDX_P2P_NET;
        if (ceConnector) {
          taskParts[dir] = std::min(nChannelsMax, comm->p2pnChannelsPerPeer);
          kChannels[dir] = -1;
        }
      }
    }
  }

  // RCCL: per-direction channel bounds for the P2P channel count. Gather/Scatter start from nChannelsMax on a single
  // node and arch/AINIC policies (kChannels) pin the count. Both are keyed off collAPI so both ends of a pair agree;
  // planTotalTasks would vary per rank.
  int p2pChMin[2], p2pChMax[2];
  for (int dir = 0; dir < 2; dir++) {
    bool asymmetric =
      p2pTasks[dir] && (p2pTasks[dir]->collAPI == ncclFuncGather || p2pTasks[dir]->collAPI == ncclFuncScatter);
    p2pChMax[dir] = kChannels[dir] > 0 ? std::min(kChannels[dir], nChannelsMax) : nChannelsMax;
    p2pChMin[dir] =
      kChannels[dir] > 0 ? p2pChMax[dir] : ((comm->nNodes <= 1 && asymmetric) ? nChannelsMax : nChannelsMin);
  }
  int a2aMinPeers = NCCL_NET_ATTR_UNDEF, a2aMaxPeers = NCCL_NET_ATTR_UNDEF;
  int connStepSize[2] = {0, 0};
  if (!selfSend) {
    for (int part = 0; part < nChannelsMax; part++) {
      int channelId = ncclP2pChannelForPart(comm->p2pnChannels, base, part, comm->p2pnChannelsPerPeer, comm->nNodes,
                                            comm->p2pChannelShiftSize);
      struct ncclChannelPeer** channelPeers = comm->channels[channelId].peers;
      for (int dir = 0; dir <= 1; dir++) {
        if (part >= taskParts[dir]) continue;
        int peerRank = dir ? sendRank : recvRank;
        struct ncclConnector* conn =
          dir ? &channelPeers[peerRank]->send[connIndex[dir]] : &channelPeers[peerRank]->recv[connIndex[dir]];
        // Record which latency staging buffers exist. Protocol selection below picks LL, LL128,
        // or SIMPLE per dir; missing buffers drop that protocol, not the other LL-family one.
        hasLL[dir] &= conn->conn.buffs[NCCL_PROTO_LL] != nullptr;
        hasLL128[dir] &= conn->conn.buffs[NCCL_PROTO_LL128] != nullptr;
        int partStepSize = rcclP2pConnectorStepSize(comm->p2pChunkSize, conn->useCe, conn->conn.stepSize);
        connStepSize[dir] = connStepSize[dir] == 0 ? partStepSize : std::min(connStepSize[dir], partStepSize);
        copyEngine[dir] |= conn->useCe;
        bool isNet = conn->transportComm == (dir ? &netTransport.send : &netTransport.recv);
        network[dir] |= isNet;
        // Only AND sameProcess on NET connectors. Unused/unconnected P2P parts
        // leave sameProcess=0 (calloc), which previously blocked NET UBR for
        // Direct AllGather even when the live IB proxy was in-process.
        if (isNet) proxySameProcess[dir] &= conn->proxyConn.sameProcess;
        proxied[dir] |= conn->proxyConn.proxyProgress != nullptr;
        directP2p[dir] &= rcclP2pConnIsDirect(conn, dir);
      }
    }
  }
  int dirMax[2];
  rcclP2pWidenChannelBounds(comm, p2pTasks, bytes, directP2p, kChannels, nChannelsMax, maxCTAs, p2pChMin, p2pChMax,
                            dirMax);

  ssize_t paramChunkSize = ncclParamChunkSize();
  const int64_t p2pLlThreshold = ncclParamP2pLLThreshold();
  const int llStoragePerStep = comm->buffSizes[NCCL_PROTO_LL] / NCCL_STEPS;
  // Arrays indexed by dir where recv=0, send=1:
  int nChannels[2];
  int protocol[2];
  bool protoLatency[2];
  int stepSize[2];
  int chunkSize[2];
  int chunkDataSize[2];
  int chunkDataSize_u32fp8[2];
  bool netRegistered[2] = {false, false};
  bool ipcRegistered[2] = {false, false};
  int simpleStepSize[2];

  for (int dir = 0; dir < 2; dir++) { // 0=recv, 1=send
    simpleStepSize[dir] = connStepSize[dir] > 0 ? connStepSize[dir] : comm->p2pChunkSize;
    // Assume SIMPLE protocol to start with to determine number of channels
    stepSize[dir] = simpleStepSize[dir];
    nChannels[dir] = computeP2pChannels(bytes[dir], p2pChMin[dir], p2pChMax[dir], stepSize[dir], comm->nNodes);
    nChannels[dir] = rcclP2pDirectTileChannels(nChannels[dir], nChannelsMax, dirMax[dir]);

    // Select protocol. gfx1250 ENABLE=1 SendRecv uses a message-size window (not per-channel):
    // 0 through the topology max LL128, above that SIMPLE. Default ENABLE=-1 and ENABLE=0 stay
    // on the threshold path: LL128 (gfx9 + ALLOC, or gfx1250 ENABLE=1 without a window) or
    // legacy LL, then SIMPLE. P2P_LL128_THRESHOLD=0 means no upper bound. Protocol is
    // f(bytes[dir]) so both ends of a link agree; do not key off this rank's register cache.
    if (bytes[dir] == -1) {
      protocol[dir] = NCCL_PROTO_SIMPLE;
    } else if (srLl128Hi[dir] > 0) {
      protocol[dir] = rcclGfx1250SendRecvEnableProtocol(bytes[dir], srLl128Hi[dir], hasLL128[dir]);
    } else if (useLL128OptIn) {
      bool lat = hasLL128[dir];
      ssize_t latencyThreshold = ncclParamP2pLL128Threshold();
      if (latencyThreshold != 0) lat &= bytes[dir] <= nChannels[dir] * latencyThreshold;
      protocol[dir] = lat ? NCCL_PROTO_LL128 : NCCL_PROTO_SIMPLE;
    } else {
      // Legacy LL: the SIMPLE-derived per-channel threshold first, then one LL data step across the
      // LL channel plan, capped by the channel bound * P2P_LL_THRESHOLD.
      // Single-node all-XGMI gfx942/gfx950 widens that cap to p2pChunkSize/8, capped at 64 KiB/peer
      // (the measured crossover; the stock cap stops at 32 KiB/peer). The LL fit check still applies.
      // A non-empty NCCL_P2P_LL_THRESHOLD, and the LL128 path, keep the stock cap.
      bool const userSetP2pLLThreshold = p2pLLThresholdUserSet();
      ssize_t llEligibleMax = (ssize_t)p2pChMax[dir] * p2pLlThreshold;
      if (comm->nNodes <= 1 && comm->isAllNvlink && (comm->cudaArch == 940 || comm->cudaArch == 950) &&
          !userSetP2pLLThreshold) {
        llEligibleMax = std::max<ssize_t>(llEligibleMax, std::min<ssize_t>(comm->p2pChunkSize / 8, 65536));
      }
      protocol[dir] = hasLL[dir] && bytes[dir] <= (ssize_t)nChannels[dir] * p2pLlThreshold ? NCCL_PROTO_LL
                                                                                           : NCCL_PROTO_SIMPLE;
      if (hasLL[dir] && protocol[dir] == NCCL_PROTO_SIMPLE && bytes[dir] <= llEligibleMax) {
        int llChannels = computeP2pChannels(bytes[dir], p2pChMin[dir], p2pChMax[dir], llStoragePerStep, comm->nNodes);
        // NCCL_CHUNK_SIZE overrides the executed chunk only; eligibility still uses the LL FIFO step.
        int llChunkSize = computeP2pChunkSize(llStoragePerStep, NCCL_PROTO_LL, bytes[dir],
                                              paramChunkSize == 0 && network[dir], copyEngine[dir], 0);
        if (bytes[dir] <= (ssize_t)llChannels * p2pPayloadPerChunk(llChunkSize, NCCL_PROTO_LL))
          protocol[dir] = NCCL_PROTO_LL;
      }
    }
  }

  for (int dir = 0; dir < 2; dir++) { // 0=recv, 1=send
    protoLatency[dir] = protocol[dir] == NCCL_PROTO_LL || protocol[dir] == NCCL_PROTO_LL128;

    // Emit the selected protocol so tests (and NCCL_DEBUG=INFO with NCCL_DEBUG_SUBSYS=COLL) can confirm
    // the latency protocol was actually chosen rather than silently falling back to SIMPLE.
    if (bytes[dir] != -1)
      INFO(NCCL_COLL, "RCCL P2P SendRecv protocol=%s dir=%s bytes=%ld nChannels=%d", ncclProtoStr[protocol[dir]],
           dir ? "send" : "recv", (long)bytes[dir], nChannels[dir]);

    stepSize[dir] = (protocol[dir] == NCCL_PROTO_LL128 ? comm->p2pLl128BuffSize : comm->buffSizes[protocol[dir]]) /
                    NCCL_STEPS;
    if (protocol[dir] == NCCL_PROTO_SIMPLE) stepSize[dir] = simpleStepSize[dir];
    chunkSize[dir] =
      computeP2pChunkSize(stepSize[dir], protocol[dir], bytes[dir], network[dir], copyEngine[dir], paramChunkSize);

    // Convert wire chunk size to data (payload) chunk size. Legacy LL carries one flag word per
    // data word (half the wire is payload); LL128 carries one flag word per line.
    chunkDataSize[dir] = p2pPayloadPerChunk(chunkSize[dir], protocol[dir]);
    if (protocol[dir] == NCCL_PROTO_LL128) {
      chunkDataSize[dir] = (chunkSize[dir] / comm->ll128LineElems) * comm->ll128DataElems;
    }
    chunkDataSize_u32fp8[dir] = u32fp8Encode(chunkDataSize[dir]);
    chunkDataSize[dir] = u32fp8Decode(chunkDataSize_u32fp8[dir]);
    chunkSize[dir] = chunkDataSize[dir];
    // Convert data chunk size back to wire chunk size (used for proxy chunk steps).
    if (protocol[dir] == NCCL_PROTO_LL) {
      chunkSize[dir] *= 2;
    } else if (protocol[dir] == NCCL_PROTO_LL128) {
      chunkSize[dir] = (chunkSize[dir] / comm->ll128DataElems) * comm->ll128LineElems;
    }

    if (p2pTasks[dir] && p2pTasks[dir]->allowUB) {
      if (network[dir]) {
        bool pxnUsed = !ncclPxnDisable(comm) && comm->isAllNvlink && comm->maxLocalRanks > 1;
        if (bytes[dir] > 0 && proxySameProcess[dir] && protocol[dir] == NCCL_PROTO_SIMPLE && (!pxnUsed)) {
          int regFlag = 0;
          NCCLCHECKGOTO(ncclCalloc(&handles[dir], nChannelsMax), ret, cleanup);
          for (int part = 0; part < taskParts[dir]; part++) {
            int channelId = ncclP2pChannelForPart(comm->p2pnChannels, base, part, comm->p2pnChannelsPerPeer,
                                                  comm->nNodes, comm->p2pChannelShiftSize);
            struct ncclChannelPeer** channelPeers = comm->channels[channelId].peers;
            int peerRank = dir ? sendRank : recvRank;
            struct ncclConnector* conn =
              dir ? &channelPeers[peerRank]->send[connIndex[dir]] : &channelPeers[peerRank]->recv[connIndex[dir]];
            if (conn->conn.flags & NCCL_DIRECT_NIC)
              ncclRegisterP2pNetBuffer(comm, addrs[dir], bytes[dir], conn, &regFlag, &handles[dir][part],
                                       &plan->cleanupQueue);
            if (!regFlag) break;
          }
          netRegistered[dir] = regFlag ? true : false;
        }
      } else if (bytes[dir] > 0 && addrs[dir] && protocol[dir] == NCCL_PROTO_SIMPLE && !selfSend) {
        int peerRank = dir ? sendRank : recvRank;
        int regFlag = 0;
        int channelId = ncclP2pChannelForPart(comm->p2pnChannels, base, 0, comm->p2pnChannelsPerPeer, comm->nNodes,
                                              comm->p2pChannelShiftSize);
        struct ncclChannelPeer** channelPeers = comm->channels[channelId].peers;
        struct ncclConnector* conn =
          dir ? &channelPeers[peerRank]->send[connIndex[dir]] : &channelPeers[peerRank]->recv[connIndex[dir]];
        void* regAddr = NULL;
        // CE/memcpy connections stage through proxy buffers and do not provide
        // the pointer-exchange slot required by the direct registered path.
        if ((conn->conn.flags & (NCCL_P2P_WRITE | NCCL_P2P_READ)) && conn->conn.ptrExchange != nullptr) {
          // We require users registering buffers on both sides
          NCCLCHECKGOTO(ncclRegisterP2pIpcBuffer(comm, addrs[dir], bytes[dir], peerRank, &regFlag, &regAddr,
                                                 &plan->cleanupQueue),
                        ret, cleanup);
          if (regFlag) {
            if (dir == 0 && (conn->conn.flags & NCCL_P2P_WRITE)) recvAddr = regAddr;
            else if (dir == 1 && (conn->conn.flags & NCCL_P2P_READ)) sendAddr = regAddr;
          }
        }
        ipcRegistered[dir] = regFlag ? true : false;
      }
    }

    // Recompute the channel count from the selected protocol's step (the LL plan for LL).
    nChannels[dir] = computeP2pChannels(bytes[dir], p2pChMin[dir], p2pChMax[dir], stepSize[dir], comm->nNodes);
    nChannels[dir] = rcclP2pDirectTileChannels(nChannels[dir], nChannelsMax, dirMax[dir]);
    // Tune channel count for registered NET buffers
    if (netRegistered[dir]) {
      // Keep at least one channel per local NET device, then use the bw per channel value if defined
      int regChannels = std::max(1, comm->minNetCount);
      if (ncclParamP2pPerChannelRegNetBw() > 0)
        regChannels = std::max(regChannels, divUp((int)comm->minLocalNetBw, (int)ncclParamP2pPerChannelRegNetBw()));

      nChannels[dir] = std::min(nChannels[dir], regChannels);
    }
    // Update number of channels propagated to the profiler
    if (p2pTasks[dir]) p2pTasks[dir]->nChannels = nChannels[dir];
  }
  useLL128SendRecv = protocol[0] == NCCL_PROTO_LL128 || protocol[1] == NCCL_PROTO_LL128;

  for (int dir = 0; dir < nProxyOps; dir++) {
    struct ncclProxyOp* op = &proxyOps[dir];
    op->root = dir ? sendRank : recvRank;
    op->sliceSteps = 1;
    op->chunkSteps = 1;
    op->dtype = ncclInt8;
    op->redOp = ncclSum;
    op->protocol = protocol[dir];
    op->pattern = dir ? ncclPatternSend : ncclPatternRecv;
    op->chunkSize = chunkSize[dir];
    op->reg = netRegistered[dir];
    op->coll = p2pTasks[dir] ? p2pTasks[dir]->func : 0;
    op->collAPI = p2pTasks[dir] ? p2pTasks[dir]->collAPI : 0;
    op->task.p2p = p2pTasks[dir];
    op->rank = comm->rank;
    op->eActivationMask = p2pTasks[dir] ? p2pTasks[dir]->eActivationMask : 0;
    op->connIndex = connIndex[dir];
    if (ncclProfilerProxyDiagEnabled()) {
      op->coll = dir ? ncclFuncSend : ncclFuncRecv;
    }
    // The following are modified per channel part in addWorkToChannels():
    // op->buffer, op->nbytes, op->nsteps = ...;
  }

  if (!selfSend && p2pTasks[1] && p2pTasks[1]->collAPI == ncclFuncAlltoAll) {
    a2aMinPeers = comm->p2pA2aMinPeers;
    a2aMaxPeers = comm->p2pA2aMaxPeers;
  }
  {
    int funcIdx = ncclDevFuncId_P2p(useLL128SendRecv);
    if (funcIdx < 0) {
      WARN("%s: unsupported collective. Please ensure the collective has been enabled in build.", __func__);
      ret = ncclInvalidUsage;
      goto cleanup;
    }

    struct rcclP2pRoundWorkArgs args = {.base = base,
                                        .p2pRound = p2pRound,
                                        .batchP2P = batchP2P,
                                        .funcIdx = funcIdx,
                                        .profileP2p = profileP2p,
                                        .selfSend = selfSend,
                                        .nProxyOps = nProxyOps,
                                        .sendRank = sendRank,
                                        .recvRank = recvRank,
                                        .sendAddr = sendAddr,
                                        .recvAddr = recvAddr,
                                        .sendBytes = sendBytes,
                                        .recvBytes = recvBytes,
                                        .sendOpCount = sendOpCount,
                                        .recvOpCount = recvOpCount,
                                        .a2aMinPeers = a2aMinPeers,
                                        .a2aMaxPeers = a2aMaxPeers,
                                        .bytes = bytes,
                                        .connIndex = connIndex,
                                        .nChannels = nChannels,
                                        .protoLatency = protoLatency,
                                        .netRegistered = netRegistered,
                                        .ipcRegistered = ipcRegistered,
                                        .chunkDataSize_u32fp8 = chunkDataSize_u32fp8,
                                        .proxied = proxied,
                                        .handles = handles,
                                        .proxyOps = proxyOps,
                                        .p2pTasks = p2pTasks,
                                        .p2pDirChannelMask = p2pDirChannelMask};
    NCCLCHECKGOTO(rcclAddP2pRoundWorks(comm, plan, &args, recvFirstOut), ret, cleanup);
  }
  if (profileP2p) {
    for (int i = 0; i < 2; i++) {
      if (p2pTasks[i]) p2pTasks[i]->channelMask = p2pDirChannelMask[i];
    }
  }
cleanup:
  free(handles[0]);
  free(handles[1]);
  return ret;
}

static int calcP2pChannelCount(size_t totalSize, int minChannels, int maxChannels, size_t minSize, size_t maxSize) {
  size_t size = std::max(minSize, divUp(totalSize, minChannels));
  int nChannels = minChannels;
  while (size > maxSize && nChannels <= maxChannels / 2) {
    nChannels *= 2;
    size = divUp(totalSize, nChannels);
  }
  return nChannels;
}

static int rcclP2pReservationChannels(struct ncclComm* comm, struct ncclTaskP2p* recv, struct ncclTaskP2p* send) {
  int channels = 1;
  struct ncclTaskP2p* tasks[2] = {recv, send};
  for (int dir = 0; dir < 2; dir++) {
    if (tasks[dir] == nullptr) continue;
    int taskChannels = rcclP2pTaskParts(comm, tasks[dir]->collAPI, tasks[dir]->root);
    if (comm->p2pNet && tasks[dir]->bytes > rcclParamP2pNetThreshold() &&
        rcclP2pTaskUsesCe(comm, tasks[dir]->collAPI, tasks[dir]->root))
      taskChannels = comm->p2pnChannelsPerPeer;
    channels = std::max(channels, taskChannels);
  }
  return channels;
}

// Reserve the widened tile for a direction only when addP2pToPlan will emit it, using the same
// predicate. A direction whose connectors turn out not to be direct P2P keeps the reservation, which
// only over-reserves.
static int rcclP2pReservationStride(struct ncclComm* comm, struct ncclTaskP2p* task, int pairChannelsMax,
                                    int maxCTAs) {
  if (task == nullptr) return pairChannelsMax;
  int requested = rcclP2pChannelStride(comm, task);
  return rcclP2pTakesWideTile(comm, task->bytes, requested, pairChannelsMax, rcclP2pPolicyChannels(comm, task), maxCTAs)
           ? requested
           : pairChannelsMax;
}

// Each direction's channel tile for this round: the widened tile when addP2pToPlan will emit it,
// otherwise the per-peer tile. A direct task can be local by peer identity yet use NET or another
// proxy transport, which keeps it on the per-peer tile.
struct rcclP2pRoundTiles {
  int strides[2]; // recv: 0, send: 1
};

static struct rcclP2pRoundTiles rcclP2pRoundTilesFor(struct ncclComm* comm, struct ncclTaskP2p* recv,
                                                     struct ncclTaskP2p* send, int p2pRound, int pairChannelsMax,
                                                     int maxCTAs) {
  struct rcclP2pRoundTiles tiles = {{rcclP2pReservationStride(comm, recv, pairChannelsMax, maxCTAs),
                                     rcclP2pReservationStride(comm, send, pairChannelsMax, maxCTAs)}};
  if (std::max(tiles.strides[0], tiles.strides[1]) > pairChannelsMax) {
    if (rcclP2pTaskUsesNarrowTransport(comm, recv, p2pRound, /*isSendNotRecv=*/false))
      tiles.strides[0] = pairChannelsMax;
    if (rcclP2pTaskUsesNarrowTransport(comm, send, p2pRound, /*isSendNotRecv=*/true))
      tiles.strides[1] = pairChannelsMax;
  }
  return tiles;
}

// The CTA cap covers the union of normal and widened direction tiles.
static void rcclP2pRoundChannelMask(struct ncclComm* comm, struct channelMasks* channelMask, int base,
                                    struct ncclTaskP2p* recv, struct ncclTaskP2p* send,
                                    const struct rcclP2pRoundTiles* tiles) {
  struct ncclTaskP2p* tasks[2] = {recv, send};
  for (int dir = 0; dir < 2; dir++) {
    if (tasks[dir] == nullptr) continue;
    int channelStride = std::max(tiles->strides[dir], comm->p2pnChannelsPerPeer);
    for (int part = 0; part < tiles->strides[dir]; part++) {
      int channelId =
        ncclP2pChannelForPart(comm->p2pnChannels, base, part, channelStride, comm->nNodes, comm->p2pChannelShiftSize);
      channelMask->masks[channelId / 64] |= uint64_t(1) << (channelId % 64);
    }
  }
}

// A widened round reserves its widened tile, plus the per-peer tile and a second work when its two
// directions may land on different tiles. Returns the works to reserve.
static int rcclP2pRoundReservation(struct ncclComm* comm, struct ncclTaskP2p* recv, struct ncclTaskP2p* send,
                                   const struct rcclP2pRoundTiles* tiles, int pairChannelsMax,
                                   int* reservationChannels) {
  int maxStride = std::max(tiles->strides[0], tiles->strides[1]);
  if (maxStride <= pairChannelsMax) return 1;
  bool maySplit =
    recv && send && send->root != comm->rank && (tiles->strides[0] != tiles->strides[1] || recv->bytes != send->bytes);
  *reservationChannels = maySplit ? maxStride + pairChannelsMax : maxStride;
  return maySplit ? 2 : 1;
}

// The profiler posts KernelCh steps in p2pTaskQueue order, which must follow work emission. The
// round enqueued send before recv, but a split round emits the widened recv work first.
static void rcclP2pOrderSplitRoundTasks(struct ncclKernelPlan* plan, struct ncclTaskP2p* recv, struct ncclTaskP2p* send,
                                        bool recvFirst) {
  if (!recvFirst || recv == nullptr || send == nullptr) return;
  struct ncclTaskP2p* prev = nullptr;
  for (struct ncclTaskP2p* t = plan->p2pTaskQueue.head; t != send; t = t->next) prev = t;
  (prev ? prev->next : plan->p2pTaskQueue.head) = recv;
  recv->next = send;
  send->next = nullptr;
  plan->p2pTaskQueue.tail = send;
}

// A widened direct task uses the per-peer tile for smaller transfers and the widened tile for
// larger ones, so it also connects the widened tile. Copy Engine connectors never widen.
static void rcclP2pPreconnectWideTile(struct ncclComm* comm, const struct ncclTaskP2p* task, int peer,
                                      bool isSendNotRecv, int connIndex) {
  int stride = rcclP2pChannelStride(comm, task);
  if (connIndex == NCCL_CONN_IDX_P2P_CE || stride <= comm->p2pnChannelsPerPeer) return;
  bool& seen = isSendNotRecv ? comm->planner.peers[peer].sendWideSeen : comm->planner.peers[peer].recvWideSeen;
  if (seen) return;
  seen = true;
  int round = 0;
  while (peer != (isSendNotRecv ? comm->p2pSchedule[round].sendRank : comm->p2pSchedule[round].recvRank)) round += 1;
  uint8_t base = ncclP2pChannelBaseForRound(comm, round, rcclEffectiveP2pBatchEnable(comm));
  for (int c = 0; c < stride; c++) {
    int channelId = ncclP2pChannelForPart(comm->p2pnChannels, base, c, stride, comm->nNodes, comm->p2pChannelShiftSize);
    struct ncclConnector* conn = isSendNotRecv ? &comm->channels[channelId].peers[peer]->send[connIndex] :
                                                 &comm->channels[channelId].peers[peer]->recv[connIndex];
    if (conn->hasSeen) continue;
    conn->hasSeen = 1;
    conn->p2pOnly = 1;
    struct channelMasks* masks = isSendNotRecv ?
                                   &comm->connectSend[peer + CHANNEL_MASK_OFFSET(comm->nRanks, connIndex)] :
                                   &comm->connectRecv[peer + CHANNEL_MASK_OFFSET(comm->nRanks, connIndex)];
    masks->masks[channelId / 64] |= 1UL << (channelId % 64);
    ncclGroupCommPreconnect(comm);
  }
}

static ncclResult_t scheduleP2pTasksToPlan(struct ncclComm* comm, int* p2pEpoch, int* p2pRound,
                                           struct ncclKernelPlan* plan, struct ncclKernelPlanBudget* budget) {
  int nRanks = comm->nRanks;
  struct ncclKernelPlanner::Peer* peers = comm->planner.peers;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  plan->threadPerBlock = std::max(plan->threadPerBlock, RCCL_P2P_MAX_NTHREADS);
#else
  plan->threadPerBlock = std::max(plan->threadPerBlock, NCCL_MAX_NTHREADS);
#endif
  if (!plan->kernelSpecialized) {
    plan->kernelFn = ncclKerns[ncclGetKernelIndex(comm)].kernelFn;
    plan->kernelSpecialized = ncclKerns[ncclGetKernelIndex(comm)].specialized;
  }

  // Compute how much to split operations
  // Try to use all channels, but one channel per operation.
  int minChannelsPerPeer = comm->p2pnChannelsPerPeer;
  while (minChannelsPerPeer * nRanks > comm->p2pnChannels && minChannelsPerPeer > 1) minChannelsPerPeer /= 2;

  int planMaxCTAs = MAXCHANNELS;
  while (comm->planner.nTasksP2p != 0) {
    auto* collQueue = &comm->planner.p2pCollTaskQueue;
    if (comm->planner.nTasksP2p == collQueue->nElems) {
      // Drain explicit P2P first, then one originating collective per plan sequence.
      // This keeps unrelated send/recv directions from weakening a collective's cap.
      if (plan->workBytes != 0) return ncclSuccess;
      int collOpCount = ncclIntruQueueHead(collQueue)->collOpCount;
      while (!ncclIntruQueueEmpty(collQueue) && ncclIntruQueueHead(collQueue)->collOpCount == collOpCount) {
        struct ncclTaskP2p* task = ncclIntruQueueDequeue(collQueue);
        ncclIntruQueueEnqueue(task->func == ncclFuncSend ? &peers[task->root].sendQueue : &peers[task->root].recvQueue,
                              task);
      }
      *p2pRound = 0;
      (*p2pEpoch)++;
    }
    for (; *p2pRound < nRanks; (*p2pRound)++) {
      int sendRank = comm->p2pSchedule[*p2pRound].sendRank;
      int recvRank = comm->p2pSchedule[*p2pRound].recvRank;
      struct ncclTaskP2p* send = ncclIntruQueueHead(&peers[sendRank].sendQueue);
      struct ncclTaskP2p* recv = ncclIntruQueueHead(&peers[recvRank].recvQueue);
      if (send == nullptr && recv == nullptr) continue;

      if (sendRank == comm->rank) {
        if (send != nullptr && recv == nullptr) {
          WARN("Trying to send to self without a matching recv");
          return ncclInvalidUsage;
        }
        if (send == nullptr && recv != nullptr) {
          WARN("Trying to recv to self without a matching send");
          return ncclInvalidUsage;
        }
      }
      ssize_t sendBytes = send ? send->bytes : -1;
      ssize_t recvBytes = recv ? recv->bytes : -1;
      void* sendBuff = send ? send->buff : nullptr;
      void* recvBuff = recv ? recv->buff : nullptr;
      // Add check to keep in-place send to self when P2P batching is enabled
      // Such case is not supported currently and is causing hangs
      if (sendRank == comm->rank && p2pDropsInPlaceSelfPair(comm, send->buff, recv->buff)) {
        // Skip send to self in-place (we don't need to support this).
        ncclIntruQueueDequeue(&peers[sendRank].sendQueue);
        ncclIntruQueueDequeue(&peers[recvRank].recvQueue);
        ncclMemoryPoolFree(&comm->memPool_ncclTaskP2p, send);
        ncclMemoryPoolFree(&comm->memPool_ncclTaskP2p, recv);
        comm->planner.nTasksP2p -= 2;
        comm->planner.nTasksP2pSend -= 1;
        comm->planner.nTasksP2pRecv -= 1;
      } else {
        // Isolated collective tasks have the same bounds in both directions.
        int pairMaxCTAs = std::max(send ? send->maxCTAs : 0, recv ? recv->maxCTAs : 0);
        int pairChannelsMax = std::min(comm->p2pnChannelsPerPeer, pairMaxCTAs);
        int maxCTAs = std::min(planMaxCTAs, pairMaxCTAs);
        struct rcclP2pRoundTiles tiles = rcclP2pRoundTilesFor(comm, recv, send, *p2pRound, pairChannelsMax, maxCTAs);
        if (maxCTAs < MAXCHANNELS) {
          // RCCL: multi-word channel mask, and the same round base / part mapping addP2pToPlan uses.
          struct channelMasks channelMask = plan->channelMask;
          int base = ncclP2pChannelBaseForRound(comm, *p2pRound, rcclEffectiveP2pBatchEnable(comm));
          rcclP2pRoundChannelMask(comm, &channelMask, base, recv, send, &tiles);
          // The cap covers the union across peers, not just each peer's stripe.
          if (countOneBits(channelMask) > maxCTAs) return ncclSuccess;
        }
        // Ensure room for worst case of one new batch per channel. Cap by both the round's
        // maxCTAs-derived pairChannelsMax and the CE-connector-aware per-task channel policy.
        int reservationChannels = std::min(pairChannelsMax, rcclP2pReservationChannels(comm, recv, send));
        int reservationWorks = rcclP2pRoundReservation(comm, recv, send, &tiles, pairChannelsMax, &reservationChannels);
        if (!ncclTestBudget(budget, plan->nWorkBatches + reservationChannels,
                            plan->workBytes + reservationWorks * sizeof(struct ncclDevWorkP2p))) {
          if (plan->nWorkBatches == 0) {
            WARN("P2P round requiring %d batches does not fit an empty kernel plan (%zd bytes of kernel args); "
                 "lower NCCL_MAX_P2P_NCHANNELS or RCCL_P2P_DIRECT_MAX_CHANNELS",
                 reservationChannels, budget->inArgsBytes);
            return ncclInvalidUsage;
          }
          return ncclSuccess;
        }
        planMaxCTAs = maxCTAs;
        struct ncclTaskP2p* p2pTasks[2] = {recv, send};
        bool recvFirst = false;
        NCCLCHECK(addP2pToPlan(comm, plan, std::min(minChannelsPerPeer, pairChannelsMax), pairChannelsMax, *p2pRound,
                               sendRank, sendBuff, sendBytes, recvRank, recvBuff, recvBytes, send ? send->opCount : 0,
                               recv ? recv->opCount : 0, p2pTasks, maxCTAs, &recvFirst));
        if (send != nullptr) {
          ncclIntruQueueDequeue(&peers[sendRank].sendQueue);
          // Profiler - We can overwrite groupAPI event handles here since all operations here belong to the same group
          plan->groupApiEventHandle = send->groupApiEventHandle;
          if (send->launchCompletionEvent != nullptr) {
            plan->launchCompletionEvent = send->launchCompletionEvent;
          }
          ncclIntruQueueEnqueue(&plan->p2pTaskQueue, send);
          comm->planner.nTasksP2p -= 1;
          comm->planner.nTasksP2pSend -= 1;
        }
        if (recv != nullptr) {
          ncclIntruQueueDequeue(&peers[recvRank].recvQueue);
          // Profiler - We can overwrite groupAPI event handles here since all operations here belong to the same group
          plan->groupApiEventHandle = recv->groupApiEventHandle;
          if (recv->launchCompletionEvent != nullptr) {
            plan->launchCompletionEvent = recv->launchCompletionEvent;
          }
          ncclIntruQueueEnqueue(&plan->p2pTaskQueue, recv);
          comm->planner.nTasksP2p -= 1;
          comm->planner.nTasksP2pRecv -= 1;
        }
        rcclP2pOrderSplitRoundTasks(plan, recv, send, recvFirst);
      }
    }
    *p2pRound = 0;
    (*p2pEpoch)++;
  }
  return ncclSuccess;
}

// Spin until its safe to increase comm->workFifoProduced to desiredProduced.
static ncclResult_t waitWorkFifoAvailable(struct ncclComm* comm, uint32_t desiredProduced) {
  bool hasRoom = (desiredProduced - comm->workFifoConsumed) <= comm->workFifoBytes;
  uint64_t count = 0;
  int warned = 0;
  if (!hasRoom) {
    while (true) {
      // Check abort flag to break deadlock when abort is signaled
      if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire)) {
        return ncclInternalError;
      }

      NCCLCHECK(ncclCommPollEventCallbacks(comm, /*waitSome=*/true));
      hasRoom = (desiredProduced - comm->workFifoConsumed) <= comm->workFifoBytes;
      if (hasRoom) break;
      sched_yield();

      /* Warn if we get stuck waiting for workFifo. */
      count++;
      if (warned == 0 && count == 100000 && comm->rank == 0) {
        warned = 1;
        WARN("Waiting for work FIFO to become available. "
             "Work fifo exhaustion can happen in large scale/high iteration count of alltoall. "
             "In order to increase work FIFO size, set NCCL_WORK_FIFO_BYTES to higher number (current: %" PRId32
             ").\n\n"
             "RCCL continues to retry...",
             comm->workFifoBytes);
      }
    }
  }
  return ncclSuccess;
}

namespace {
struct uploadWork_cleanup_t {
  struct ncclCommEventCallback base;
  void* hostBuf;
};
ncclResult_t uploadWork_cleanup_fn(struct ncclComm* comm, struct ncclCommEventCallback* cb) {
  struct uploadWork_cleanup_t* me = (struct uploadWork_cleanup_t*)cb;
  ncclOsAlignedFree(me->hostBuf);
  CUDACHECK(cudaEventDestroy(me->base.event));
  free(me);
  return ncclSuccess;
}
} // namespace

static ncclResult_t uploadWork(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  if (plan->isSymColl || plan->isCeColl || plan->isRma) return ncclSuccess;

  size_t workBytes = plan->workBytes;
  size_t batchBytes = plan->nWorkBatches * sizeof(struct ncclDevWorkBatch);
  void* fifoBufHost;
  uint32_t fifoCursor, fifoMask;

  switch (plan->workStorageType) {
  case ncclDevWorkStorageTypeArgs:
    plan->kernelArgs->workBuf = nullptr;
    fifoBufHost = (void*)plan->kernelArgs;
    fifoCursor = sizeof(ncclDevKernelArgs) + batchBytes;
    fifoMask = ~0u;
    break;
  case ncclDevWorkStorageTypeFifo:
    fifoBufHost = comm->workFifoBuf;
    fifoCursor = comm->workFifoProduced;
    fifoMask = comm->workFifoBytes - 1;
    NCCLCHECK(waitWorkFifoAvailable(comm, fifoCursor + workBytes));
    plan->kernelArgs->workBuf = comm->workFifoBufDev;
    break;
  case ncclDevWorkStorageTypePersistent:
// We rely on 16-byte alignment. Use aligned alloc when available (C++11+ or MSVC with /std:c++11+).
// MSVC keeps __cplusplus at 199711L
#if (__cplusplus >= 201103L) || (defined(_MSC_VER) && _MSVC_LANG >= 201103L)
    fifoBufHost = ncclOsAlignedAlloc(16, ROUNDUP(workBytes, 16));
#else
    static_assert(16 <= alignof(max_align_t), "We rely on 16-byte alignment.");
    fifoBufHost = malloc(workBytes);
#endif
    if (fifoBufHost == nullptr) {
      WARN("Failed to allocate %zu bytes for work FIFO buffer", workBytes);
      return ncclSystemError;
    }
    fifoCursor = 0;
    fifoMask = ~0u;
    break;
  default:
    return ncclInternalError;
  }
  plan->kernelArgs->workMask = fifoMask;

  // Batches were placed after kernelArgs by finishPlan(). Only thing left to
  // do is translate the work offset from zero based (in plan) to:
  //  ncclDevWorkStorageTypeArgs: offset from beginning of kernel args
  //  ncclDevWorkStorageTypeFifo: offset from base of fifo
  //  ncclDevWorkStorageTypePersistent: no translation since our dedicated buffer will also begin at zero.
  struct ncclDevWorkBatch* batchZero = (struct ncclDevWorkBatch*)(plan->kernelArgs + 1);
  for (int b = 0; b < plan->nWorkBatches; b++) {
    batchZero[b].offsetBase += fifoCursor;
  }

  // Write the channel-shared work structs.
  struct ncclWorkList* workNode = ncclIntruQueueHead(&plan->workQueue);
  while (workNode != nullptr) {
    char* dst = (char*)fifoBufHost;
    char* src = (char*)(workNode + 1);
    for (int n = workNode->size; n != 0; n -= 16) {
      memcpy(COMPILER_ASSUME_ALIGNED(dst + (fifoCursor & fifoMask), 16), COMPILER_ASSUME_ALIGNED(src, 16), 16);
      fifoCursor += 16;
      src += 16;
    }
    workNode = workNode->next;
  }

  switch (plan->workStorageType) {
  case ncclDevWorkStorageTypeFifo:
    comm->workFifoProduced = fifoCursor;
    if (comm->workFifoBufGdrHandle != nullptr) wc_store_fence();
    break;
  case ncclDevWorkStorageTypePersistent:
    {
      ncclResult_t result = ncclSuccess;
      struct uploadWork_cleanup_t* cleanup = nullptr;
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      void* fifoBufDev = nullptr;
      cudaStream_t deviceStream;

      CUDACHECKGOTO(cudaThreadExchangeStreamCaptureMode(&mode), result, fail);

      // Acquire deviceStream. Since the user's graph will be launched later and it also
      // acquires the deviceStream, it will observe this upload.
      NCCLCHECKGOTO(ncclStrongStreamAcquire(ncclCudaGraphNone(comm->config.graphUsageMode),
                                            &comm->sharedRes->deviceStream, /*concurrent=*/false, &deviceStream),
                    result, fail);

      if (comm->memPool) {
        CUDACHECKGOTO(cudaMallocAsync(&fifoBufDev, workBytes, comm->memPool, deviceStream), result, fail);
        INFO_LOC(NCCL_ALLOC, "Persistent cudaMallocAsync work buf Size %zu pointer %p", workBytes, fifoBufDev);
      } else {
        CUDACHECKGOTO(cudaMalloc(&fifoBufDev, workBytes), result, fail);
        INFO_LOC(NCCL_ALLOC, "Persistent cudaMalloc work buf Size %zu pointer %p", workBytes, fifoBufDev);
      }
      plan->workBufPersistent = fifoBufDev;
      plan->kernelArgs->workBuf = fifoBufDev;

      // coverity[uninit_use_in_call:FALSE] => fifoBufHost is never NULL
      CUDACHECKGOTO(cudaMemcpyAsync(fifoBufDev, fifoBufHost, workBytes, cudaMemcpyDefault, deviceStream), result, fail);
      cudaEvent_t memcpyDone;
      CUDACHECKGOTO(cudaEventCreateWithFlags(&memcpyDone, cudaEventDisableTiming), result, fail);
      CUDACHECKGOTO(cudaEventRecord(memcpyDone, deviceStream), result, fail);

      NCCLCHECKGOTO(ncclCalloc(&cleanup, 1), result, fail);
      cleanup->base.fn = uploadWork_cleanup_fn;
      cleanup->base.event = memcpyDone;
      cleanup->hostBuf = fifoBufHost;
      ncclIntruQueueEnqueue(&comm->eventCallbackQueue, (struct ncclCommEventCallback*)cleanup);

      NCCLCHECKGOTO(ncclStrongStreamRelease(ncclCudaGraphNone(comm->config.graphUsageMode),
                                            &comm->sharedRes->deviceStream, /*concurrent=*/false),
                    result, fail);
      NCCLCHECKGOTO(ncclCommPollEventCallbacks(comm, /*waitSome=*/false), result, fail);

    finish_scope:
      if (mode != cudaStreamCaptureModeRelaxed) (void)cudaThreadExchangeStreamCaptureMode(&mode);
      return result;
    fail:
      if (!cleanup) ncclOsAlignedFree(fifoBufHost);
      goto finish_scope;
    }
    break;
  default:
    break;
  }
  return ncclSuccess;
}

static int geteActivationMask(struct ncclProxyOp* op) {
  if (ncclFuncSendRecv <= op->coll && op->coll <= ncclFuncRecv) {
    return op->task.p2p->eActivationMask;
  }
  if (op->coll == ncclFuncAllGatherV) {
    return 0;
  }
  return op->task.coll->eActivationMask;
}

static struct ncclProfilerEventRef gettaskEventHandle(struct ncclProxyOp* op) {
  if (ncclFuncSendRecv <= op->coll && op->coll <= ncclFuncRecv) {
    return op->task.p2p->eventHandle;
  }
  if (op->coll == ncclFuncAllGatherV) {
    return {};
  }
  return op->task.coll->eventHandle;
}

static ncclResult_t uploadProxyOps(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  uint64_t collOpCount = comm->sharedRes->collOpCount;
  uint64_t p2pOpBump[MAXCHANNELS] = {/*0...*/};
  // Advance comm's collOpCount by number of colls in this plan.
  int hasp2p = 0;
  comm->sharedRes->collOpCount += plan->collOpCount;
  comm->collOpCount += plan->collOpCount;

  struct ncclProxyOp* op = ncclIntruQueueHead(&plan->proxyOpQueue);
  while (op != nullptr) {
    op->profilerContext = comm->profilerContext;
    op->eActivationMask = geteActivationMask(op);
    op->taskEventHandle = gettaskEventHandle(op);
    ncclProfilerAddPidToProxyOp(op);

    uint64_t oldId = op->opCount;
    // Ignoring the bottom tag bit, opCount's are zero-based within plan so
    // translate them to the tip of the comm's history.
    if (oldId & 1) {
      // p2p
      // opCount is monotonic increasing within a plan's channel so just
      // remember last value to compute max.
      p2pOpBump[op->channelId] = (oldId >> 1) + 1; // +1 to ensure next plan doesn't collide
      op->opCount = (comm->sharedRes->p2pOpCount[op->channelId] << 1) + oldId;
      hasp2p = 1;
    } else { // coll
      op->opCount = (collOpCount << 1) + oldId;
    }

    NCCLCHECK(ncclProxySaveOp(comm, op, nullptr));
    op->opCount = oldId; // Restore for next uploadProxyOps()
    op = op->enqNext;
  }

  if (hasp2p) {
    for (int c = 0; c < MAXCHANNELS; c++) {
      // Advance channel's p2pOpCount by number of p2p's in this plan channel.
      comm->sharedRes->p2pOpCount[c] += p2pOpBump[c];
    }
  }
  return ncclSuccess;
}

static ncclResult_t hostStreamPlanTask(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  // Start/post/stop profiler events for every plan (sym and non-sym) so start and stop
  // stay balanced -- once per launch in eager mode, once per replay under graph capture.
  // Sym plans reserve their device counters pre-launch; the events are handled here.
  NCCLCHECK(ncclProfilerStartGroupEvent(plan));
  NCCLCHECK(ncclProfilerStartTaskEvents(plan));
  NCCLCHECK(ncclProfilerPostPlanWork(comm, plan));
  if (ncclIntruQueueHead(&plan->proxyOpQueue)) {
    NCCLCHECK(uploadProxyOps(comm, plan));
    NCCLCHECK(ncclProxyStart(comm));
  }
  // Balances the start above (one stop per invocation); the stops also null their handles.
  NCCLCHECK(ncclProfilerStopTaskEvents(plan));
  NCCLCHECK(ncclProfilerStopGroupEvent(plan));
  if (!plan->persistent) {
    // Notify main thread of our reclaiming. This will reclaim plan concurrently.
    ncclIntruQueueMpscEnqueue(&comm->callbackQueue, &plan->reclaimer);
  }
  return ncclSuccess;
}

static void HIPRT_CB hostStreamPlanCallback(void* plan_) {
  NCCL_NVTX3_FUNC_RANGE;
  struct ncclKernelPlan* plan = (struct ncclKernelPlan*)plan_;
  if (plan->persistent &&
      (COMPILER_ATOMIC_LOAD(&plan->comm->revokedFlag, std::memory_order_acquire) != 0 ||
       COMPILER_ATOMIC_LOAD(plan->comm->abortFlag, std::memory_order_acquire) != 0)) {
    return;
  }
  ncclResult_t result = hostStreamPlanTask(plan->comm, plan);
  if (result != ncclSuccess) {
    WARN("hostStreamPlanCallback() failed : %s", ncclGetErrorString(result));
  }
  return;
}

static ncclResult_t reclaimPlan(struct ncclComm* comm, struct ncclCommCallback* me) {
  struct ncclKernelPlan* plan = (struct ncclKernelPlan*)me; // cast from first member `reclaim`
  if (plan->persistent) {
    comm->sharedRes->persistentRefs -= 1;
    comm->localPersistentRefs -= 1;
    if (plan->workStorageType == ncclDevWorkStorageTypePersistent) {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
      CUDACHECK(cudaFree(plan->workBufPersistent));
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    }
  }
  if (plan->isSymColl) {
    free(plan->kernelSymArgs);
  }
  // Free coll tasks
  struct ncclTaskColl* ct = ncclIntruQueueHead(&plan->collTaskQueue);
  while (ct != nullptr) {
    struct ncclTaskColl* ct1 = ct->next;
    free(ct->sendNetHandles);
    free(ct->recvNetHandles);
    free(ct->srecvNetHandles);
    ncclMemoryPoolFree(&comm->memPool_ncclTaskColl, ct);
    ct = ct1;
  }
  // Free p2p tasks
  struct ncclTaskP2p* pt = ncclIntruQueueHead(&plan->p2pTaskQueue);
  while (pt != nullptr) {
    struct ncclTaskP2p* pt1 = pt->next;
    ncclMemoryPoolFree(&comm->memPool_ncclTaskP2p, pt);
    pt = pt1;
  }
  // Free broadcast tasks
  struct ncclTaskBcast* bt = ncclIntruQueueHead(&plan->bcastTaskQueue);
  while (bt != nullptr) {
    struct ncclTaskBcast* bt1 = bt->next;
    ncclMemoryPoolFree(&comm->memPool_ncclTaskBcast, bt);
    bt = bt1;
  }
  // Free proxy ops
  struct ncclProxyOp* q = ncclIntruQueueHead(&plan->proxyOpQueue);
  while (q != nullptr) {
    struct ncclProxyOp* q1 = q->enqNext;
    if (q->ringAlgo && q->ringAlgo->decRefCount() == 0) delete q->ringAlgo;
    ncclMemoryPoolFree(&comm->memPool_ncclProxyOp, q);
    q = q1;
  }
  // Free RMA persistent descriptors (graph mode)
  // Pure RMA plans always create persistent descs; CE plans only do so in the hierarchical
  // (multi-node) path where ncclHierCeAllGather uses the RMA proxy.
  if (plan->persistent && (plan->isRma || (plan->isCeColl && comm->nNodes > 1))) {
    NCCLCHECK(ncclRmaProxyReclaimPlan(comm, plan));
  }
  // Run other free callbacks
  ncclResult_t result = ncclSuccess;
  while (!ncclIntruQueueEmpty(&plan->cleanupQueue)) {
    struct ncclCommCallback* cb = ncclIntruQueueDequeue(&plan->cleanupQueue);
    ncclResult_t res1 = cb->fn(comm, cb); // Expect to reclaim memory of cb
    if (res1 != ncclSuccess) result = res1;
  }
  NCCLCHECK(result);
  // Free plan struct
  ncclMemoryPoolFree(&comm->memPool_ncclKernelPlan, plan);
  return ncclSuccess;
}

static bool claimPersistentPlanRef(struct ncclPersistentPlanRef* ref) {
  int expected;
  bool won;
  do {
    expected = ncclPersistentPlanRefLive;
    won = COMPILER_ATOMIC_COMPARE_EXCHANGE(&ref->state, &expected, (int)ncclPersistentPlanRefReleased,
                                           std::memory_order_acq_rel, std::memory_order_acquire);
  } while (!won && expected == ncclPersistentPlanRefLive);
  return won || expected == ncclPersistentPlanRefOrphaned;
}

static void enqueuePlanChain(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  while (plan != nullptr) {
    struct ncclKernelPlan* next = plan->next;
    ncclIntruQueueMpscEnqueue(&comm->callbackQueue, &plan->reclaimer);
    plan = next;
  }
}

static void persistentDestructor(void* ref_) {
  struct ncclPersistentPlanRef* ref = (struct ncclPersistentPlanRef*)ref_;
  struct ncclComm* comm = ref->comm;
  struct ncclKernelPlan* plan = ref->planHead;
  bool reclaim = claimPersistentPlanRef(ref);
  ncclPersistentPlanRefDrop(ref);
  if (reclaim) enqueuePlanChain(comm, plan);
}

static ncclResult_t addPersistentPlanRef(struct ncclComm* comm, struct ncclCudaGraph graph,
                                         struct ncclKernelPlan* planHead) {
  ncclPersistentPlanRefsLock(comm);
  struct ncclPersistentPlanRef** pref = &comm->persistentPlanRefs;
  while (*pref != nullptr) {
    struct ncclPersistentPlanRef* ref = *pref;
    if (COMPILER_ATOMIC_LOAD(&ref->state, std::memory_order_acquire) == ncclPersistentPlanRefLive) {
      pref = &ref->next;
    } else {
      *pref = ref->next;
      ncclPersistentPlanRefDrop(ref);
    }
  }
  ncclPersistentPlanRefsUnlock(comm);

  struct ncclPersistentPlanRef* ref;
  NCCLCHECK(ncclCalloc(&ref, 1));
  ref->comm = comm;
  ref->planHead = planHead;
  COMPILER_ATOMIC_STORE(&ref->state, (int)ncclPersistentPlanRefLive, std::memory_order_relaxed);
  COMPILER_ATOMIC_STORE(&ref->refCount, 2, std::memory_order_relaxed);
  ncclResult_t result = ncclCudaGraphAddDestructor(graph, persistentDestructor, ref);
  if (result != ncclSuccess) {
    free(ref);
    return result;
  }
  ncclPersistentPlanRefsLock(comm);
  ref->next = comm->persistentPlanRefs;
  comm->persistentPlanRefs = ref;
  ncclPersistentPlanRefsUnlock(comm);
  return ncclSuccess;
}

NCCL_PARAM(GraphStreamOrdering, "GRAPH_STREAM_ORDERING", NCCL_CONFIG_UNDEF_INT);
RCCL_PARAM(AddonDoneEventOrdering, "ADDON_DONE_EVENT_ORDERING", 1);

namespace {
enum ncclImplicitOrder {
  ncclImplicitOrderNone,
  ncclImplicitOrderSerial,
  ncclImplicitOrderLaunch
};

// When true, NCCL applies internal capture-time serialization of communication kernels (captureStream path).
static bool ncclGraphStreamOrderingSerialize(struct ncclComm* comm) {
  return comm->config.graphStreamOrdering != 0;
}
} // namespace

static ncclResult_t getImplicitOrder(enum ncclImplicitOrder* mode, struct ncclComm* comm, bool capturing,
                                     int driver = -1) {
  if (comm->config.launchOrderImplicit == 1) {
#if !defined(__HIP_PLATFORM_AMD__) || !defined(__HIPCC__)
    if (driver < 0) {
      NCCLCHECK(ncclCudaDriverVersion(&driver));
    }
    if (capturing && driver < 12090) {
      *mode = ncclImplicitOrderSerial;
      return ncclSuccess;
    }
    *mode = 12030 <= std::min<int>(CUDART_VERSION, driver) ? ncclImplicitOrderLaunch : ncclImplicitOrderSerial;
#else
    *mode = ncclImplicitOrderSerial;
#endif
    return ncclSuccess;
  }
  *mode = ncclImplicitOrderNone;
  return ncclSuccess;
}

// The launchOrder halves of an implicitly ordered launch, shared by kernel plans (ncclLaunchPrepare /
// ncclLaunchFinish) and addon launches. A capture with GRAPH_STREAM_ORDERING=0 (useLaunchStream) is
// ordered through the graph origin and acquires nothing. Otherwise context->launchOrder is acquired and the
// caller owes ncclStrongStreamRelease on it, including when the launch fails. `acquired` may be null for a
// caller that releases on !useLaunchStream instead, as ncclLaunchFinish does.
static ncclResult_t implicitOrderPrepare(struct ncclComm* comm, struct ncclCudaGraph graph, bool useLaunchStream,
                                         cudaStream_t stream, bool* acquired) {
  cudaStream_t launchOrder;
  if (useLaunchStream) {
    launchOrder = graph.origin;
  } else {
    // Concurrent access is required under capture. Outside it, concurrency would break the deterministic
    // program order of launches.
    NCCLCHECK(ncclStrongStreamAcquire(graph, &comm->context->launchOrder, /*concurrent=*/ncclCudaGraphValid(graph),
                                      &launchOrder));
    if (acquired) *acquired = true;
  }
  if (launchOrder != stream) {
    NCCLCHECK(ncclStreamWaitStream(stream, launchOrder, comm->sharedRes->scratchEvent));
  }
  return ncclSuccess;
}

// `event` marks the point the next launch on this device must wait for: the launch event under
// ncclImplicitOrderLaunch, an event recorded after the work under ncclImplicitOrderSerial.
static ncclResult_t implicitOrderFinish(struct ncclComm* comm, struct ncclCudaGraph graph, bool useLaunchStream,
                                        cudaEvent_t event) {
  cudaStream_t launchOrder;
  if (useLaunchStream) {
    launchOrder = graph.origin;
  } else {
    NCCLCHECK(ncclStrongStreamAcquiredWorkStream(graph, &comm->context->launchOrder,
                                                 /*concurrent=*/ncclCudaGraphValid(graph), &launchOrder));
  }
  CUDACHECK(cudaStreamWaitEvent(launchOrder, event, 0));
  return ncclSuccess;
}

// GRAPH_STREAM_ORDERING=0: makes a capture on the graph origin wait on serialEvent via
// hipEventWaitExternal, which HIP allows on the origin stream during capture. That wait is what
// serializes graph launches of one communicator.
static ncclResult_t rcclGraphOriginWaitSerialEvent(struct ncclComm* comm, cudaStream_t stream) {
  struct ncclStrongStream* ss = &comm->sharedRes->deviceStream;
  if (!COMPILER_ATOMIC_LOAD(&ss->graphOriginCaptured, std::memory_order_relaxed)) {
    // Bootstrap: signal serialEvent on the live stream so the first graph's ExternalWait
    // node can fire immediately. The wait stays unconditional, so graph structure is identical
    // across all captures (ExternalWait always present) and hipGraphExecUpdate succeeds.
    // Latch after the record so a failed record is retried instead of suppressed for good.
    CUDACHECK(cudaEventRecord(ss->serialEvent, ss->liveStream));
    COMPILER_ATOMIC_STORE(&ss->graphOriginCaptured, true, std::memory_order_relaxed);
  }
  // everCaptured still has to be set: ncclStrongStream{Acquire,Release} read it to interlock
  // non-captured work with graphs when a comm sharing this sharedRes uses graphUsageMode=2.
  COMPILER_ATOMIC_STORE(&ss->everCaptured, true, std::memory_order_relaxed);
  CUDACHECK(cudaStreamWaitEvent(stream, ss->serialEvent, hipEventWaitExternal));
  return ncclSuccess;
}

// Joins a captured addon launch to the per-communicator capture chain, as ncclLaunchPrepare does for
// kernel plans. The deviceStream half is a copy of ncclLaunchPrepare's and has to follow any change
// to it by hand.
static ncclResult_t rcclAddonCaptureOrderBegin(struct ncclComm* comm, cudaStream_t stream,
                                               struct rcclAddonLaunchState* state) {
  struct ncclStrongStream* ss = &comm->sharedRes->deviceStream;
  if (!ncclGraphStreamOrderingSerialize(comm)) {
    return rcclGraphOriginWaitSerialEvent(comm, stream);
  }
  NCCLCHECK(ncclStrongStreamAcquire(state->graph, ss, /*concurrent=*/false, &state->deviceStream));
  state->deviceStreamAcquired = true;
  if (state->deviceStream != stream) {
    NCCLCHECK(ncclStreamWaitStream(stream, state->deviceStream, comm->sharedRes->scratchEvent));
  }
  return ncclSuccess;
}

// The ncclLaunchFinish side of rcclAddonCaptureOrderBegin, under the same constraint. Releasing
// deviceStream is left to the caller so that it also happens when the launch failed.
static ncclResult_t rcclAddonCaptureOrderEnd(struct ncclComm* comm, cudaStream_t stream,
                                             const struct rcclAddonLaunchState& state) {
  struct ncclStrongStream* ss = &comm->sharedRes->deviceStream;
  if (!ncclGraphStreamOrderingSerialize(comm)) {
    return ncclCudaGraphRecordEvent(state.graph, ss->serialEvent, stream);
  }
  NCCLCHECK(ncclStreamAdvanceToStream(state.deviceStream, stream));
  return ncclSuccess;
}

ncclResult_t rcclAddonLaunchBegin(struct ncclComm* comm, cudaStream_t stream, struct rcclAddonLaunchState* state) {
  state->savedDev = -1;
  state->eventOffered = false;
  state->doneEventOrdering = rcclParamAddonDoneEventOrdering() != 0;
  state->capturing = false;
  state->deviceStreamAcquired = false;
  state->deviceStream = nullptr;
  state->launchOrderAcquired = false;
  state->implicitOrdered = false;
  state->implicitUseLaunchStream = false;
  comm->addonStopEvent = nullptr;

  CUDACHECK(hipGetDevice(&state->savedDev));
  if (state->savedDev != comm->cudaDev) {
    CUDACHECK(hipSetDevice(comm->cudaDev));
  }

  // Both decisions below need the capture state, and one query serves both.
  const bool streamChanged = comm->lastStreamTag != 0 && comm->lastStreamTag != ncclStreamTag(stream);
  NCCLCHECK(ncclCudaGetCapturingGraph(&state->graph, stream, comm->config.graphUsageMode));
  state->capturing = ncclCudaGraphValid(state->graph);

  if (state->doneEventOrdering && streamChanged && !state->capturing) {
    // doneEvent may carry a node from another capture or from outside one, and waiting on such an
    // event inside a capture breaks capture isolation, so a captured stream gets no edge here and is
    // ordered through deviceStream below instead, as native captured launches are.
    CUDACHECK(hipStreamWaitEvent(stream, comm->doneEvent, 0));
  }

  // Capture never binds a fused stopEvent, so under capture nothing is offered and the epilogue
  // records instead, exactly as the native general path does.
  if (state->capturing) {
    NCCLCHECK(rcclAddonCaptureOrderBegin(comm, stream, state));
  } else if (state->doneEventOrdering) {
    state->eventOffered = true;
    comm->addonStopEvent = comm->doneEvent;
  }

  // Without this an addon kernel would bypass the per-device order the other communicators rely on.
  enum ncclImplicitOrder implicitOrder;
  NCCLCHECK(getImplicitOrder(&implicitOrder, comm, state->capturing));
  if (implicitOrder != ncclImplicitOrderNone) {
    state->implicitOrdered = true;
    state->implicitUseLaunchStream = state->capturing && !ncclGraphStreamOrderingSerialize(comm);
    NCCLCHECK(implicitOrderPrepare(comm, state->graph, state->implicitUseLaunchStream, stream,
                                   &state->launchOrderAcquired));
  }

  return ncclSuccess;
}

ncclResult_t rcclAddonLaunchEnd(struct ncclComm* comm, cudaStream_t stream,
                                const struct rcclAddonLaunchState& state, ncclResult_t launchRes) {
  ncclResult_t result = launchRes;
  // A cleared field after an offer is the only sign that a kernel took the event and will record
  // it. Anything else, capture included, still owes the record.
  const bool taken = state.eventOffered && comm->addonStopEvent == nullptr;
  comm->addonStopEvent = nullptr;

  if (result == ncclSuccess) {
    if (state.doneEventOrdering && !taken) {
      CUDACHECKGOTO(hipEventRecord(comm->doneEvent, stream), result, release);
    }
    // lastStreamTag is what makes a later launch on another stream wait on doneEvent. Advance it
    // only when this launch recorded (or fused a record into) that event. With ordering disabled
    // the event does not cover this addon work, so leaving the tag alone keeps the next native
    // stream-change wait from blocking on an unrelated older record; the application must order
    // a native collective after this addon one itself.
    if (state.doneEventOrdering) {
      comm->lastStreamTag = ncclStreamTag(stream);
    }
    if (state.capturing) {
      NCCLCHECKGOTO(rcclAddonCaptureOrderEnd(comm, stream, state), result, release);
    }
    if (state.implicitOrdered) {
      // An addon launch has no launch-completion event, so it is always ordered Serial: the next launch on
      // this device waits for this one to finish.
      CUDACHECKGOTO(cudaEventRecord(comm->sharedRes->scratchEvent, stream), result, release);
      NCCLCHECKGOTO(implicitOrderFinish(comm, state.graph, state.implicitUseLaunchStream,
                                        comm->sharedRes->scratchEvent),
                    result, release);
    }
  }

release:
  if (state.launchOrderAcquired) {
    ncclResult_t releaseRes =
        ncclStrongStreamRelease(state.graph, &comm->context->launchOrder, /*concurrent=*/state.capturing);
    if (result == ncclSuccess) result = releaseRes;
  }
  if (state.deviceStreamAcquired) {
    ncclResult_t releaseRes = ncclStrongStreamRelease(state.graph, &comm->sharedRes->deviceStream,
                                                      /*concurrent=*/false);
    if (result == ncclSuccess) result = releaseRes;
  }

  if (state.savedDev != -1 && state.savedDev != comm->cudaDev) {
    cudaError_t restoreErr = hipSetDevice(state.savedDev);
    if (restoreErr != cudaSuccess) {
      ncclResult_t restoreRes = rcclCudaErrorHandler(restoreErr);
      if (result == ncclSuccess) result = restoreRes;
    }
  }
  return result;
}

static bool ncclPlanCanScheduleP2p(struct ncclKernelPlan* plan) {
#ifdef ENABLE_WARP_SPEED
  return !plan->warpSpeedPlan;
#else
  return true;
#endif
}

static void isolateP2pCollTasks(struct ncclComm* comm) {
  auto* planner = &comm->planner;
  if (!planner->p2pCollNeedsIsolation) return;
  std::vector<ncclTaskP2p*> tasks;
  for (int peer = 0; peer < comm->nRanks; peer++) {
    for (auto* queue : {&planner->peers[peer].sendQueue, &planner->peers[peer].recvQueue}) {
      for (auto* task = ncclIntruQueueHead(queue); task != nullptr; task = task->next) {
        tasks.push_back(task);
      }
    }
  }
  std::stable_sort(tasks.begin(), tasks.end(),
                   [](ncclTaskP2p* a, ncclTaskP2p* b) { return a->collOpCount < b->collOpCount; });
  for (int peer = 0; peer < comm->nRanks; peer++) {
    ncclIntruQueueConstruct(&planner->peers[peer].sendQueue);
    ncclIntruQueueConstruct(&planner->peers[peer].recvQueue);
  }
  for (auto* task : tasks) {
    auto* queue = task->collOpCount != 0 ? &planner->p2pCollTaskQueue :
                                           (task->func == ncclFuncSend ? &planner->peers[task->root].sendQueue :
                                                                         &planner->peers[task->root].recvQueue);
    ncclIntruQueueEnqueue(queue, task);
  }
}

ncclResult_t ncclLaunchPrepare(struct ncclComm* comm) {
  ncclResult_t result = ncclSuccess;
  struct ncclKernelPlanner* planner = &comm->planner;
  bool persistent = ncclCudaGraphValid(planner->capturingGraph);
  planner->persistent = persistent;
  // Operations from different plans will not be batched together. A new batch will be created for each new plan that
  // is used to schedule the ops (see ncclAddWorkBatchToPlan).
  // For p2p ops, we further guarantee that ops from different epochs will not be batched together (to avoid hangs).
  // The p2pEpoch value is incremented in scheduleP2pTasksToPlan and its value is carried over from one plan to another (even if not strictly required)
  int nPlans = 0, p2pEpoch = 0, p2pRound = 0;
  if (planner->nTasksP2p != 0) isolateP2pCollTasks(comm);

  if (planner->nTasksColl + planner->nTasksP2p + planner->nTasksBcast != 0 ||
      !ncclIntruQueueEmpty(&planner->collSymTaskQueue) || !ncclIntruQueueEmpty(&planner->collCeTaskQueue) ||
      planner->nTasksRma != 0) {
    do {
      memset(&planner->wipPlan, 0, sizeof(planner->wipPlan));

      struct ncclKernelPlan* plan =
        ncclMemoryPoolAlloc<struct ncclKernelPlan>(&comm->memPool_ncclKernelPlan, &comm->memPermanent);
      plan->comm = comm;
      plan->reclaimer.fn = reclaimPlan;
      plan->persistent = persistent;
      // finishPlan() promotes ncclDevWorkStorageType[Fifo|Persistent]->Args if the work can fit.
      plan->workStorageType = persistent ? ncclDevWorkStorageTypePersistent : ncclDevWorkStorageTypeFifo;
      plan->cgaClusterSize = comm->config.cgaClusterSize;

      if (planner->nTasksRma != 0) {
        NCCLCHECKGOTO(scheduleRmaTasksToPlan(comm, plan), result, failure);
        if (plan->isRma && plan->rmaArgs != NULL && plan->rmaArgs->nRmaTasks > 0) {
          ncclIntruQueueEnqueue(&planner->planQueue, plan);
          nPlans += 1;
        }
      } else if (!ncclIntruQueueEmpty(&planner->collCeTaskQueue)) {
        struct ncclTaskColl* task = ncclIntruQueueHead(&planner->collCeTaskQueue);
        plan->isCeColl = true;
        plan->ceCollArgs = ncclMemoryStackAlloc<struct ncclCeCollArgs>(&comm->memScoped);
        plan->ceCollArgs->rootRank = task->root;
        plan->ceCollArgs->datatype = task->datatype;
        plan->ceCollArgs->nElts = task->count;
        plan->ceCollArgs->eltSize = ncclTypeSize(task->datatype);
        plan->ceCollArgs->sendBuff = (uint8_t*)task->sendbuff;
        plan->ceCollArgs->recvBuff = (uint8_t*)task->recvbuff;
        plan->ceCollArgs->func = task->func;
        plan->ceCollArgs->sendWin = task->sendWin;
        plan->ceCollArgs->recvWin = task->recvWin;
        plan->ceCollArgs->useDda = task->useDda;
        plan->ceCollArgs->allReduceFastPath = task->ceAllReduceFastPath;
        plan->ceCollArgs->ddaPeerBases = task->ddaPeerBases;
        plan->ceCollArgs->ddaUserRecvBuff = task->ddaUserRecvBuff;
        plan->ceCollArgs->ddaCopyBackBytes = task->ddaCopyBackBytes;
        plan->ceCollArgs->datatype = task->datatype;
        plan->ceCollArgs->redOp = task->opHost;
        plan->ceCollArgs->collApiEventHandle = task->collApiEventHandle;
        plan->ceCollArgs->userTag = task->profilerTag;
        plan->ceCollArgs->sizes = (task->func == ncclFuncAlltoAllv) ? task->sizes : nullptr;

        if (comm->rank == 0) {
          if (!ncclDevrIsOneLsaTeam(comm)) {
            INFO(NCCL_TUNING, "%s [Hierarchical CE]: %ld Bytes -> RMA proxy + CE", ncclFuncToString(task->func),
                 task->count * ncclTypeSize(task->datatype));
          } else {
            const char* nvlsSync = comm->nvlsSupport ? "; CE synchronization with NVLS" : "";
            INFO(NCCL_TUNING, "%s [Copy Engine]: %ld Bytes -> cudaMemcpy%s", ncclFuncToString(task->func),
                 task->count * ncclTypeSize(task->datatype), nvlsSync);
          }
        }

        ncclIntruQueueEnqueue(&planner->planQueue, plan);
        ncclIntruQueueDequeue(&planner->collCeTaskQueue);
        ncclMemoryPoolFree(&comm->memPool_ncclTaskColl, task);
        nPlans += 1;
      } else {
        if (!ncclIntruQueueEmpty(&planner->collSymTaskQueue)) {
          NCCLCHECKGOTO(ncclSymmetricTaskScheduler(comm, &planner->collSymTaskQueue, plan), result, failure);
        } else {
          struct ncclKernelPlanBudget budget;
          budget.inArgsBytes = comm->workArgsBytes - sizeof(struct ncclDevKernelArgs);
          // Non-persistent kernels fill up at most half of our fifo per kernel.
          budget.outArgsBytes = plan->persistent ? (1 << 30) : comm->workFifoBytes / 2;

          // Drain coll tasks first. This is essential since we partition tasks based
          // on the work budget and p2p work isn't collective. If we were to drain p2p
          // first, the place where we cut the kernel could vary by rank which would
          // cause the "shortest channel first" channel picker to have divergent results.
          if (planner->nTasksColl != 0) {
            NCCLCHECKGOTO(scheduleCollTasksToPlan(comm, plan, &budget), result, failure);
          }
          if (planner->nTasksColl == 0 && planner->nTasksBcast != 0) {
            NCCLCHECKGOTO(ncclScheduleBcastTasksToPlan(comm, plan, &budget), result, failure);
          }
          // And only drain p2p tasks once colls are depleted. WarpSpeed mode
          // is collective-global while P2P counts are rank-local, so never let
          // rank-local P2P presence change the collective plan's mode.
          if (planner->nTasksColl == 0 && planner->nTasksBcast == 0 &&
              planner->nTasksP2p != 0 && ncclPlanCanScheduleP2p(plan)) {
            NCCLCHECKGOTO(scheduleP2pTasksToPlan(comm, &p2pEpoch, &p2pRound, plan, &budget), result, failure);
          }
        }

        finishPlan(comm, plan);
        if (plan->workBytes != 0) {
          ncclIntruQueueEnqueue(&planner->planQueue, plan);
          nPlans += 1;
        } else {
          ncclMemoryPoolFree(&comm->memPool_ncclKernelPlan, plan);
        }
      }
    } while (planner->nTasksColl + planner->nTasksP2p + planner->nTasksBcast != 0 ||
             !ncclIntruQueueEmpty(&planner->collSymTaskQueue) || !ncclIntruQueueEmpty(&planner->collCeTaskQueue) ||
             planner->nTasksRma != 0);

    struct ncclKernelPlan* planHead = ncclIntruQueueHead(&planner->planQueue);
    planner->unlaunchedPlansHead = planHead;

    if (nPlans == 0) return ncclSuccess;

#ifdef RCCL_TEST_ENQUEUE_HOOKS
    if (g_rcclLaunchPrepareStopAfterPlanning) return ncclSuccess;
#endif

    cudaStream_t launchStream = planner->streams->stream;
    cudaStream_t deviceStream;
    bool capturing = ncclCudaGraphValid(planner->capturingGraph);
    bool useLaunchStream = capturing && !ncclGraphStreamOrderingSerialize(comm);

    if (useLaunchStream) {
      // GRAPH_STREAM_ORDERING=0: run kernels on the graph origin (launchStream) without a
      // secondary captureStream.
      NCCLCHECKGOTO(rcclGraphOriginWaitSerialEvent(comm, launchStream), result, failure);
      deviceStream = launchStream;
    } else {
      NCCLCHECKGOTO(ncclStrongStreamAcquire(planner->capturingGraph, &comm->sharedRes->deviceStream,
                                            /*concurrent=*/false, &deviceStream),
                    result, failure);
    }

    if (persistent || planner->numStreams != 1) {
      // userStream[0] waits on each userStream[i]...
      for (struct ncclCudaStreamList* l = planner->streams->next; l != nullptr; l = l->next) {
        CUDACHECKGOTO(cudaEventRecord(comm->sharedRes->scratchEvent, l->stream), result, failure);
        CUDACHECKGOTO(cudaStreamWaitEvent(launchStream, comm->sharedRes->scratchEvent, 0), result, failure);
      }
      // userStream[0] waits on deviceStream (skip when same to avoid a self-loop in the graph)
      if (deviceStream != launchStream) {
        NCCLCHECKGOTO(ncclStreamWaitStream(launchStream, deviceStream, comm->sharedRes->scratchEvent), result, failure);
      }
    } else if (comm->lastStreamTag != 0 &&
               comm->lastStreamTag != ncclStreamTag(launchStream)) {
      // Stream changed. Wait on doneEvent, recorded by ncclLaunchKernel on the previous launch
      // stream; deviceStream is stale here because the fast path skips the Finish-side advance.
      // Don't record it here — that stream may already be destroyed (ROCM-29677).
      CUDACHECKGOTO(hipStreamWaitEvent(launchStream, comm->doneEvent, 0), result, failure);
    }

    enum ncclImplicitOrder implicitOrder;
    cudaError_t status = cudaSuccess;
    NCCLCHECKGOTO(getImplicitOrder(&implicitOrder, comm, capturing), result, failure);

    if (implicitOrder != ncclImplicitOrderNone) {
      // userStream[0] waits on per-device (context) launchOrder; ncclLaunchFinish releases it.
      NCCLCHECKGOTO(implicitOrderPrepare(comm, planner->capturingGraph, useLaunchStream, launchStream, nullptr),
                    result, failure);
    }

    if (!persistent && comm->sharedRes->persistentRefs)
      status = CUDACLEARERROR(cudaEventQuery(comm->sharedRes->hostStream.serialEvent));
    if (persistent || ncclCudaLaunchBlocking || status == cudaErrorNotReady) {
      // We have to launch host tasks to push proxy args. We are careful to only
      // do this if necessary since host tasks impose a high performance cost in CUDA.
      bool acquired = false;
      cudaStream_t hostStream;
      for (struct ncclKernelPlan* plan = planHead; plan != nullptr; plan = plan->next) {
        // hasProfilerOps: pure NVL/SHM plans still need the host callback per replay.
        if (plan->hasProxyOps || plan->hasProfilerOps) {
          if (!acquired) {
            acquired = true;
            NCCLCHECKGOTO(ncclStrongStreamAcquire(planner->capturingGraph, &comm->sharedRes->hostStream,
                                                  /*concurrent=*/false, &hostStream),
                          result, failure);
          }
          plan->isHostCbEnq = true;
          CUDACHECKGOTO(cudaLaunchHostFunc(hostStream, hostStreamPlanCallback, plan), result, failure);
        }
      }
      if (acquired) {
        // Make to-be-launched kernels dependent on just-launched host stream tasks.
        NCCLCHECKGOTO(ncclStreamWaitStream(launchStream, hostStream, comm->sharedRes->scratchEvent), result, failure);
        NCCLCHECKGOTO(ncclStrongStreamRelease(planner->capturingGraph, &comm->sharedRes->hostStream,
                                              /*concurrent=*/false),
                      result, failure);
      }
    }

    if (persistent) {
      NCCLCHECKGOTO(addPersistentPlanRef(comm, planner->capturingGraph, planHead), result, failure);
      comm->sharedRes->persistentRefs += nPlans;
      comm->localPersistentRefs += nPlans;
    }
  }
failure:
  return result;
}

ncclResult_t ncclLaunchKernelBefore_NoUncapturedCuda(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  // This code is called after we've checked in to the intra-process barrier
  // but before launching the kernel. We are not allowed to call CUDA unless the
  // kernel launch is captured.
  NCCLCHECK(uploadWork(comm, plan));
  // Reserve sym per-channel profiler counters into the args buffer before the driver
  // snapshots it at cuLaunchKernel (below). The events themselves fire from the host
  // callback (hostStreamPlanTask). No-op for the clean kernel.
  if (plan->isSymColl) ncclProfilerReserveSymCounters(comm, plan);
  return ncclSuccess;
}

#if CUDART_VERSION >= 12000
// NCCL uses the "Remote" Mem Sync domain by default
NCCL_PARAM(MemSyncDomain, "MEM_SYNC_DOMAIN", cudaLaunchMemSyncDomainRemote);
#endif

static int ncclPlanLaunchChannels(struct ncclComm* comm, struct ncclKernelPlan* plan, int nChannels) {
#ifdef ENABLE_WARP_SPEED
  if (plan->warpSpeedPlan) {
    int const warpsPerBlock = plan->threadPerBlock / comm->WarpSize;
    return divUp(nChannels, warpsPerBlock);
  }
#endif
  return nChannels;
}

ncclResult_t ncclLaunchKernel(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  ncclResult_t ret = ncclSuccess;
  struct ncclKernelPlanner* planner = &comm->planner;
  int nChannels = 0;
  for (int i = 0; i < MAXCHANNELS / CHANNELS_PER_MASK_WORD; i++) nChannels += countOneBits(plan->channelMask.masks[i]);
  void* sym = plan->kernelFn;
  nChannels = ncclPlanLaunchChannels(comm, plan, nChannels);
  dim3 grid = {(unsigned)nChannels, 1, 1};
  dim3 block = {(unsigned)plan->threadPerBlock, 1, 1};
  int smem = plan->isSymColl ? plan->kernelDynSmem : rcclShmemDynamicSize(comm->cudaArch, comm->WarpSize);
  cudaStream_t launchStream = planner->streams->stream;
  bool userKernelEvent = plan->launchCompletionEvent != nullptr;
  bool userKernelEventArmed = false;
  bool relayUserLaunchCompletionEvent = false;
  cudaStream_t relayStream = nullptr;

  // Verify actual kernel launch geometry against init-time channel counts.
  bool isP2pPlan = !ncclIntruQueueEmpty(&plan->p2pTaskQueue);
  INFO(NCCL_COLL,
       "Launch %s kernel: gridDim.x=%u blockDim.x=%u (p2pnChannels=%d, p2pnChannelsPerPeer=%d, nChannels=%d, "
       "nWorkBatches=%d)",
       isP2pPlan ? "P2P" : "COLL", grid.x, block.x, comm->p2pnChannels, comm->p2pnChannelsPerPeer, comm->nChannels,
       plan->nWorkBatches);

  NCCLCHECK(ncclProfilerStartKernelLaunchEvent(plan, launchStream));

  void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, plan->kernelArgs, CU_LAUNCH_PARAM_BUFFER_SIZE, &plan->kernelArgsSize,
                   CU_LAUNCH_PARAM_END};

  auto event = latency_profiler::collTraceAquireEventBaseline(plan, launchStream);

  int driverVersion;
  NCCLCHECKGOTO(ncclCudaDriverVersion(&driverVersion), ret, do_return);

  CUfunction fn;
  CUDACHECKGOTO(cudaGetFuncBySymbol(&fn, sym), ret, do_return);

  if (planner->numStreams == 1 && !plan->persistent) {
    // No launch-completion attribute on this path; record the user event before launch as upstream's fallback does.
    if (userKernelEvent) CUDACHECKGOTO(cudaEventRecord(plan->launchCompletionEvent, launchStream), ret, do_return);
    latency_profiler::collTraceRecordStartEvent(comm, launchStream, event.get());
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    // Sizes are work-items (grid*block), not blocks. Passing doneEvent as stopEvent fuses the record into the
    // dispatch, so no separate hipEventRecord. Fast path only: graph capture never binds a fused stopEvent.
    CUDACHECKGOTO(hipExtModuleLaunchKernel(fn, grid.x * block.x, grid.y * block.y, grid.z * block.z, block.x, block.y,
                                           block.z, smem, launchStream, nullptr, extra, /*startEvent=*/nullptr,
                                           /*stopEvent=*/comm->doneEvent, /*flags=*/0),
                  ret, do_return);
#else
    CUCHECKGOTO(cuLaunchKernel(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z, smem, launchStream, nullptr,
                               extra),
                ret, do_return);
    // Record while launchStream is guaranteed live; bookkeeping after, so a failed record leaves no false claim.
    CUDACHECKGOTO(cudaEventRecord(comm->doneEvent, launchStream), ret, do_return);
#endif
    comm->lastStreamTag = ncclStreamTag(launchStream);
    latency_profiler::collTraceRecordEndEvent(comm, plan, launchStream, std::move(event));
    return ncclSuccess;
  }

#if !defined(__HIP_PLATFORM_AMD__) || !defined(__HIPCC__)
  if (CUDART_VERSION >= 11080 && driverVersion >= 11080) {
#if CUDART_VERSION >= 11080
    int compCap = comm->compCap;
    unsigned int clusterSize = (compCap >= 90) ? plan->cgaClusterSize : 0;

    CUlaunchConfig launchConfig = {0};
    CUlaunchAttribute launchAttrs[6] = {};
    int attrs = 0;
    /* Cooperative Group Array (CGA)
     * On sm90 and later we have an extra level of hierarchy where we
     * can group together several blocks within the Grid, called
     * Thread Block Clusters.
     * Clusters enable multiple thread blocks running concurrently
     * across multiple SMs to synchronize and collaboratively fetch
     * and exchange data. A cluster of blocks are guaranteed to be
     * concurrently scheduled onto a group of SMs.
     * The maximum value is 8 and it must be divisible into the grid dimensions
     */
    if (clusterSize) {
      // Grid dimension must be divisible by clusterSize
      if (grid.x % clusterSize) clusterSize = 1;
      launchAttrs[attrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
      launchAttrs[attrs++].value.clusterDim = {clusterSize, 1, 1};
      launchAttrs[attrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE;
      launchAttrs[attrs++].value.clusterSchedulingPolicyPreference = CU_CLUSTER_SCHEDULING_POLICY_SPREAD;
    }
#if CUDART_VERSION >= 12000
    if (compCap >= 90 && driverVersion >= 12000) {
      // Set the NCCL Mem Sync domain on CUDA 12.0 and later (sm90)
      launchAttrs[attrs].id = CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN;
      launchAttrs[attrs++].value.memSyncDomain = (CUlaunchMemSyncDomain)ncclParamMemSyncDomain();
    }
#endif
#if CUDART_VERSION >= 12030
    enum ncclImplicitOrder implicitOrder;
    NCCLCHECKGOTO(getImplicitOrder(&implicitOrder, comm, plan->persistent, driverVersion), ret, do_return);
    if (implicitOrder == ncclImplicitOrderLaunch) {
      launchAttrs[attrs].id = CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT;
      launchAttrs[attrs].value.launchCompletionEvent.event = comm->sharedRes->launchEvent;
      launchAttrs[attrs].value.launchCompletionEvent.flags = 0;
      attrs++;
      if (userKernelEvent) {
        NCCLCHECKGOTO(ncclUncapturedStreamPoolAcquire(&comm->sharedRes->uncapturedStreamPool, &relayStream), ret,
                      do_return);
        relayUserLaunchCompletionEvent = true;
        userKernelEventArmed = true;
      }
    } else if (userKernelEvent && driverVersion >= 12030) {
      launchAttrs[attrs].id = CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT;
      launchAttrs[attrs].value.launchCompletionEvent.event = plan->launchCompletionEvent;
      launchAttrs[attrs].value.launchCompletionEvent.flags = 0;
      attrs++;
      userKernelEventArmed = true;
    }
    if (plan->isSymColl && compCap >= 90 && driverVersion >= 12030) {
      launchAttrs[attrs].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
      launchAttrs[attrs].value.programmaticStreamSerializationAllowed = 1;
      attrs++;
    }
#endif
#if CUDART_VERSION >= 13000
    if (compCap >= 100 && driverVersion >= 13000) {
      launchAttrs[attrs].id = CU_LAUNCH_ATTRIBUTE_NVLINK_UTIL_CENTRIC_SCHEDULING;
      launchAttrs[attrs].value.nvlinkUtilCentricScheduling = comm->config.nvlinkCentricSched;
      attrs++;
    }
#endif
    launchConfig.gridDimX = grid.x;
    launchConfig.gridDimY = grid.y;
    launchConfig.gridDimZ = grid.z;
    launchConfig.blockDimX = block.x;
    launchConfig.blockDimY = block.y;
    launchConfig.blockDimZ = block.z;
    launchConfig.sharedMemBytes = smem;
    launchConfig.attrs = launchAttrs;
    launchConfig.numAttrs = attrs;
    launchConfig.hStream = launchStream;
    if (userKernelEvent && !userKernelEventArmed) {
      WARN("CUDA launch-completion events require CUDA 12.3 or newer; recording the user event before launch");
      CUDACHECKGOTO(cudaEventRecord(plan->launchCompletionEvent, launchStream), ret, do_return);
    }

    latency_profiler::collTraceRecordStartEvent(comm, launchStream, event.get());
    CUCHECKGOTO(cuLaunchKernelEx(&launchConfig, fn, nullptr, extra), ret, do_return);
    latency_profiler::collTraceRecordEndEvent(comm, plan, launchStream, std::move(event));
    if (relayUserLaunchCompletionEvent) {
      CUDACHECKGOTO(cudaStreamWaitEvent(relayStream, comm->sharedRes->launchEvent, 0), ret, do_return);
      CUDACHECKGOTO(cudaEventRecord(plan->launchCompletionEvent, relayStream), ret, do_return);
    }
#endif
  } else {
    // Standard kernel launch
    if (userKernelEvent) {
      WARN("CUDA launch-completion events require CUDA 12.3 or newer; recording the user event before launch");
      CUDACHECKGOTO(cudaEventRecord(plan->launchCompletionEvent, launchStream), ret, do_return);
    }
    latency_profiler::collTraceRecordStartEvent(comm, launchStream, event.get());
    CUCHECKGOTO(cuLaunchKernel(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z, smem, launchStream, nullptr,
                               extra),
                ret, do_return);
    latency_profiler::collTraceRecordEndEvent(comm, plan, launchStream, std::move(event));
  }
#endif
  // Standard kernel launch
  if (userKernelEvent) CUDACHECKGOTO(cudaEventRecord(plan->launchCompletionEvent, launchStream), ret, do_return);
  latency_profiler::collTraceRecordStartEvent(comm, launchStream, event.get());
  CUCHECKGOTO(cuLaunchKernel(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z, smem, launchStream, nullptr, extra),
              ret, do_return);
  latency_profiler::collTraceRecordEndEvent(comm, plan, launchStream, std::move(event));
  // Mirror the fast path. Deliberately not fused into the launch: this path also serves graph-captured plans, where
  // a stopEvent is silently dropped (never bound), while hipEventRecord still does its stream-capture bookkeeping.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  CUDACHECKGOTO(hipEventRecord(comm->doneEvent, launchStream), ret, do_return);
#else
  CUDACHECKGOTO(cudaEventRecord(comm->doneEvent, launchStream), ret, do_return);
#endif
  comm->lastStreamTag = ncclStreamTag(launchStream);

do_return:
  NCCLCHECK(ncclProfilerStopKernelLaunchEvent(plan));
  return ret;
}

ncclResult_t ncclLaunchKernelAfter_NoCuda(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  if (!plan->isHostCbEnq) {
    // we are not using the host stream for proxy ops and reclaimation submission, call
    // hostStreamPlanTask directly
    NCCLCHECK(hostStreamPlanTask(comm, plan));
  }

  // Increment the opCount for intranode comms as well. Previously if proxyOpQueue was empty
  // opCount was not incremented because ncclProxyStart wasn't called in hostStreamPlanTask
  if (!plan->persistent && ncclIntruQueueHead(&plan->proxyOpQueue) == nullptr) {
    comm->opCount++;
  }
  return ncclSuccess;
}

namespace {
struct KernelFinishCallback {
  struct ncclCommEventCallback base;
  uint32_t workFifoConsumed;
};
ncclResult_t KernelFinishCallback_fn(struct ncclComm* comm, struct ncclCommEventCallback* cb) {
  struct KernelFinishCallback* me = (struct KernelFinishCallback*)cb;
  comm->workFifoConsumed = me->workFifoConsumed;
  CUDACHECK(cudaEventDestroy(me->base.event));
  free(me);
  return ncclSuccess;
}
} // namespace

ncclResult_t ncclLaunchFinish(struct ncclComm* comm) {
  struct ncclKernelPlanner* planner = &comm->planner;
  if (!ncclIntruQueueEmpty(&planner->planQueue)) {
    // Reset queue to empty without destroying plans since those will be sent
    // back to us for reclaiming via callbackQueue.
    ncclIntruQueueConstruct(&planner->planQueue);

    bool capturing = ncclCudaGraphValid(planner->capturingGraph);
    bool useLaunchStream = capturing && !ncclGraphStreamOrderingSerialize(comm);
    cudaStream_t launchStream = planner->streams->stream; // First user stream gets launch
    cudaStream_t deviceStream;
    cudaEvent_t finishedEvent = comm->sharedRes->scratchEvent;

    if (comm->workFifoProduced - comm->workFifoProducedLastRecorded > comm->workFifoBytes / 8) {
      comm->workFifoProducedLastRecorded = comm->workFifoProduced;
      struct KernelFinishCallback* cb;
      NCCLCHECK(ncclCalloc(&cb, 1));
      cb->base.event = finishedEvent;
      cb->base.fn = KernelFinishCallback_fn;
      cb->workFifoConsumed = comm->workFifoProduced;
      // Record completion on launchStream so the FIFO-recycling callback fires only after kernels finish.
      CUDACHECK(cudaEventRecord(finishedEvent, launchStream));
      ncclIntruQueueEnqueue(&comm->eventCallbackQueue, &cb->base);
      // We just stole scratchEvent so must create a new one.
      CUDACHECK(cudaEventCreateWithFlags(&comm->sharedRes->scratchEvent, cudaEventDisableTiming));
    }

    if (capturing || planner->numStreams != 1 || comm->config.launchOrderImplicit == 1) {
      CUDACHECK(cudaEventRecord(finishedEvent, launchStream));

      if (!useLaunchStream) {
        // deviceStream waits on userStream[0]
        NCCLCHECK(ncclStrongStreamAcquiredWorkStream(planner->capturingGraph, &comm->sharedRes->deviceStream,
                                                     /*concurrent=*/false, &deviceStream));

        // We know that deviceStream is strictly behind the launchStream because launchStream
        // synced with it before kernel launch. This allows us to to see deviceStream waiting
        // on launchStream as a fast-forward. When building CUDA graphs fast forwards should
        // be handled specially so as not to create graphs with a blowup in the number of edges.
        // So we could do this:
        //   CUDACHECK(cudaStreamWaitEvent(deviceStream, finishedEvent, 0));
        // But instead we do:
        if (capturing && planner->numStreams == 1) {
          // launchStream has captured nothing since finishedEvent, so its frontier is the event's.
          NCCLCHECK(ncclStreamAdvanceToStream(deviceStream, launchStream));
        } else {
          NCCLCHECK(ncclStreamAdvanceToEvent(planner->capturingGraph, deviceStream, finishedEvent));
        }
      }

      // Each userStream[i] waits on userStream[0]
      for (struct ncclCudaStreamList* l = planner->streams->next; l != nullptr; l = l->next) {
        CUDACHECK(cudaStreamWaitEvent(l->stream, finishedEvent, 0));
      }
    }
    enum ncclImplicitOrder implicitOrder;
    NCCLCHECK(getImplicitOrder(&implicitOrder, comm, capturing));
    if (implicitOrder != ncclImplicitOrderNone) {
      // Incorporate launch event into per-device (context) launch order.
      // NOTE: launchOrder cannot be eliminated even when NCCL_GRAPH_STREAM_ORDERING=0.
      // comm->sharedRes->launchEvent is filled by CUDA via CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT
      // when cuLaunchKernelEx returns. Users cannot query a stream for the launch event of its last
      // kernel, so this ordering dependency can never be delegated to the user's stream.
      // If we don't have launch events (requires CUDA 12.3) then just use completion event (serialize execution).
      NCCLCHECK(implicitOrderFinish(
        comm, planner->capturingGraph, useLaunchStream,
        implicitOrder == ncclImplicitOrderLaunch ? comm->sharedRes->launchEvent : finishedEvent));
      if (!useLaunchStream) {
        // Release launchOrder as acquired in ncclLaunchPrepare()
        NCCLCHECK(ncclStrongStreamRelease(planner->capturingGraph, &comm->context->launchOrder,
                                          /*concurrent=*/capturing));
      }
    }
    if (!useLaunchStream) {
      NCCLCHECK(ncclStrongStreamRelease(planner->capturingGraph, &comm->sharedRes->deviceStream, /*concurrent=*/false));
    } else {
      NCCLCHECK(ncclCudaGraphRecordEvent(planner->capturingGraph, comm->sharedRes->deviceStream.serialEvent,
                                         launchStream));
    }
  }
  return ncclSuccess;
}

/*****************************************************************************/
/* Enqueueing system : computation of kernel and proxy operations parameters */
/*****************************************************************************/

ncclResult_t ncclGetCollNetSupport(struct ncclComm* comm, struct ncclTaskColl* info, int* collNetSupport) {
  // Translate ncclAvg and PreMulSum
  ncclRedOp_t netOp = info->opHost;
  if (info->opDev.op == ncclDevPreMulSum || info->opDev.op == ncclDevSumPostDiv) {
    netOp = ncclSum;
  }
  *collNetSupport = comm->config.collnetEnable;
  switch (info->func) {
  case ncclFuncAllReduce:
  case ncclFuncReduce:
  case ncclFuncReduceScatter:
    *collNetSupport &= comm->collNetSupportMatrix[netOp][info->datatype];
    break;
  default:
    break;
  }
  return ncclSuccess;
}

static void initCollCostTable(float** collCostTable) {
  float (*table)[NCCL_NUM_PROTOCOLS] = (float (*)[NCCL_NUM_PROTOCOLS])collCostTable;
  for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      table[a][p] = NCCL_ALGO_PROTO_IGNORE;
    }
  }
}

// numPipeOps: number of pipelined ops. Can be greater than 1 in aggregation mode. Used to adjust latency.
// Narrowing the table here does not bind the whole pipeline: getAlgoInfo's arch windows and
// rcclUpdateCollectiveProtocol (rccl_wrap.cc) rewrite the choice after this returns, a tuner plugin may
// refill a blanked cell, and a CE/DDA backend is picked in rcclSelect*() before the task exists.
static ncclResult_t updateCollCostTable(struct ncclComm* comm, struct ncclTaskColl* info, size_t nBytes,
                                        int collNetSupport, int nvlsSupport, int numPipeOps, int userAlgoInput,
                                        float** collCostTable) {
  float (*table)[NCCL_NUM_PROTOCOLS] = (float (*)[NCCL_NUM_PROTOCOLS])collCostTable;

  // comm->latencies[]/bandwidths[] only hold the NCCL_NUM_FUNCTIONS kernel
  // collectives, so ncclTopoGetAlgoTime() must never be reached with a func
  // beyond that (AllToAll and friends run as p2p or addon kernels, not as a
  // tuned ring/tree kernel); indexing the tables with those would read past
  // their end.
  if (comm->nRanks == 1 || (int)info->func >= NCCL_NUM_FUNCTIONS) {
    table[NCCL_ALGO_RING][NCCL_PROTO_SIMPLE] = 0.0;
    return ncclSuccess;
  }

  // Per-call algSelection mask. A registry mask bit IS its tuning id, so a general row sits at
  // (a * NCCL_NUM_PROTOCOLS + p); see src/config/algorithm_registry.cc.
  // NCCL_ALGO/NCCL_PROTO/NCCL_SYM_KERNEL set forced[] and win here, as in ncclMakeSymmetricTaskList.
  // RCCL_OVERRIDE_* do not, and getAlgoInfo drops their error, so a blanked cell loses the override.
  rcclTuningMask effAlgMask = comm->tuningContext.forced[info->func] ? rcclTuningMask() : info->algMask;
  rcclTuningMask generalMask = effAlgMask & NCCL_TUNING_MASK_GENERAL_KERNELS;
  // Naming a row per call is as explicit as naming it in NCCL_ALGO or NCCL_PROTO, so it lifts the
  // same heuristic gates those env vars lift. Otherwise one selection string succeeds at 1 MiB and
  // fails at 4 MiB, or works only on an all-XGMI node.
  auto algNamed = [&](int a, int p) { return generalMask.test(a * NCCL_NUM_PROTOCOLS + p); };

  for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
    if ((a == NCCL_ALGO_COLLNET_DIRECT || a == NCCL_ALGO_COLLNET_CHAIN) && collNetSupport != 1) continue;
    // CollNetDirect is only supported for up to 8 local GPUs
    if (a == NCCL_ALGO_COLLNET_DIRECT && comm->maxLocalRanks > NCCL_MAX_DIRECT_ARITY + 1) continue;
    // Disable CollNet Chain for more than 8 local GPUs
    if (a == NCCL_ALGO_COLLNET_CHAIN && comm->maxLocalRanks > NCCL_MAX_DIRECT_ARITY + 1) continue;
    if ((a == NCCL_ALGO_NVLS || a == NCCL_ALGO_NVLS_TREE) &&
        (!nvlsSupport || (info->func != ncclFuncAllReduce && comm->localRanks > NCCL_MAX_NVLS_ARITY)))
      continue;
    if (a == NCCL_ALGO_NVLS && collNetSupport != 1 && comm->nNodes > 1) continue;
    /* Tree reduceScatter doesn't support scaling yet */
    if (a == NCCL_ALGO_PAT && info->func == ncclFuncReduceScatter &&
        (info->opDev.op == ncclDevPreMulSum || info->opDev.op == ncclDevSumPostDiv))
      continue;
    if (a == NCCL_ALGO_PAT && (info->func == ncclFuncReduceScatter || info->func == ncclFuncAllGather)) {
      if (!userAlgoInput && !algNamed(NCCL_ALGO_PAT, NCCL_PROTO_SIMPLE)) {
        int nNodes = comm->nNodes;
        bool inRange = false;
        if (nNodes <= 4) {
          inRange = (nBytes >= (512 << 10) && nBytes <= (2 << 20));
        } else if (nNodes <= 8) {
          inRange = (nBytes >= (32 << 10) && nBytes <= (4 << 20));
        } else {
          inRange = (nBytes <= (32 << 20));
        }
        if (!inRange) continue;
      }
    }
    // Cache NCCL_PROTO env once: when the user explicitly asks for LL128
    // (e.g. NCCL_PROTO=LL128 cross-node), bypass the XGMI-only gate below.
    static bool userProtoInputCached = false;
    static int userProtoInput = 0;
    if (!userProtoInputCached) {
      const char* protoEnv = ncclGetEnv("NCCL_PROTO");
      userProtoInput = !protoEnv ? 0 : 1;
      userProtoInputCached = true;
    }
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      if (p == NCCL_PROTO_LL128 && !(comm->topo->type & RCCL_TOPO_XGMI_ALL) && !userProtoInput &&
          !algNamed(a, p)) {
        table[a][p] = NCCL_ALGO_PROTO_IGNORE;
        continue;
      }
      NCCLCHECK(ncclTopoGetAlgoTime(comm, info->func, a, p, nBytes, numPipeOps, &table[a][p]));
      // Relegate fp8 reduction trees of sufficient depth that they incur precision loss
      // to be least preferred.
      if (a == NCCL_ALGO_RING) {
        // Any factor large enough to act as a partition between lossy and non-lossy algos.
        table[a][p] *= rcclFp8RingCostFactor(info->datatype, info->func, comm->nRanks, comm->nNodes,
                                             rcclDdaLL128Threshold(comm, ncclFuncAllReduce), comm->archName);
      }
    }
  }

  // Apply the filter. A symmetric-only selection ("SYMK_LL") names no general row; leave the table
  // as the fallback the symmetric scheduler declines to.
  if (generalMask.any()) {
    // Decide before blanking. `>= 0.0`, not `!= IGNORE`: the fp8 relegation above scales a -1.0
    // sentinel cell to -1024.0, and topoGetAlgoInfo's argmin accepts only a non-negative time.
    bool anyLeft = false;
    for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
      for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
        if (algNamed(a, p) && table[a][p] >= 0.0) anyLeft = true;
      }
    }
    // Every named row is ineligible here (NVLS_SIMPLE without NVLS). nccl.h.in makes that an error
    // by default; with force off the contract is automatic selection, so leave the table alone.
    if (!anyLeft && info->forceAlgSelection) {
      WARN("algSelection names only general algorithm(s) that are unavailable for %s", ncclFuncToString(info->func));
      return ncclInvalidArgument;
    }
    if (anyLeft) {
      for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
        for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
          if (!algNamed(a, p)) table[a][p] = NCCL_ALGO_PROTO_IGNORE;
        }
      }
    }
  }

  return ncclSuccess;
}

extern int64_t ncclParamMinNchannels();
extern int64_t ncclParamMaxNchannels();

static ncclResult_t topoGetAlgoInfo(struct ncclComm* comm, struct ncclTaskColl* info, size_t nBytes,
                                    float** collCostTable, ncclSimInfo_t* simInfo) {
  float (*table)[NCCL_NUM_PROTOCOLS] = (float (*)[NCCL_NUM_PROTOCOLS])collCostTable;

  float minTime = FLT_MAX;
  int algorithm = info->algorithm = NCCL_ALGO_UNDEF;
  int protocol = info->protocol = NCCL_PROTO_UNDEF;
  for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      if (table[a][p] == NCCL_ALGO_PROTO_IGNORE) continue;
      if (table[a][p] >= 0.0 && table[a][p] < minTime) {
        algorithm = a;
        protocol = p;
        minTime = table[a][p];
      }
    }
  }
  if (algorithm == NCCL_ALGO_UNDEF) {
    INFO(NCCL_INIT, "Optimal algorithm is not found in collCostTable, Setting it a default value NCCL_ALGO_RING");
    algorithm = NCCL_ALGO_RING;
  }
  if (protocol == NCCL_PROTO_UNDEF) {
    INFO(NCCL_INIT, "Optimal protocol is not found in collCostTable, Setting it a default value NCCL_PROTO_SIMPLE");
    protocol = NCCL_PROTO_SIMPLE;
  }

  info->algorithm = algorithm;
  info->protocol = protocol;
  float time = minTime;

  // Tuner plugin sets cost to 0.0 if it finds a match
  bool isTunerMatchFound = (comm->tuner != NULL && minTime == 0.0);

  // Yes, we are first assigning and then testing if protocol is sane, but that's OK in this case.
  // coverity[check_after_sink]
  if (info->algorithm == NCCL_ALGO_UNDEF || info->protocol == NCCL_PROTO_UNDEF) {
    char ncclAlgoEnvStr[1024] = "";
    char ncclProtoEnvStr[1024] = "";
    const char* algoEnv = ncclGetEnv("NCCL_ALGO");
    if (algoEnv) {
      snprintf(ncclAlgoEnvStr, 1023, " NCCL_ALGO was set to %s.", algoEnv);
    }
    const char* protoEnv = ncclGetEnv("NCCL_PROTO");
    if (protoEnv) {
      snprintf(ncclProtoEnvStr, 1023, " NCCL_PROTO was set to %s.", protoEnv);
    }
    WARN("No algorithm/protocol available for function %s with datatype %s.%s%s", ncclFuncToString(info->func),
         ncclDatatypeToString(info->datatype), ncclAlgoEnvStr, ncclProtoEnvStr);
    return (algoEnv || protoEnv) ? ncclInvalidUsage : ncclInternalError;
  }
  // Honor Tuner config if available
  int remoteFlushChannels = 0;
  if (!isTunerMatchFound && info->algorithm != NCCL_ALGO_PAT) {
    rcclUpdateCollectiveAlgorithm(comm, nBytes, info, table);
    rcclUpdateCollectiveProtocol(comm, nBytes, info, table);
    remoteFlushChannels = rcclUpdateRemoteFlushAlgoProto(comm, nBytes, info, table);
  }
  rcclSetPipelining(comm, nBytes, info);
  if (simInfo) simInfo->estimatedTime = time;
  TRACE(NCCL_COLL, "%ld Bytes -> Algo %d proto %d time %f", nBytes, info->algorithm, info->protocol, time);
  int nc = comm->nChannels;
#ifdef ENABLE_WARP_SPEED
  nc = rcclWarpSpeedAdjustChannels(comm, info, nc);
#endif
  int nt = comm->maxThreads[info->algorithm][info->protocol];
  int threadThreshold = comm->threadThresholds[info->algorithm][info->protocol];
  if (info->algorithm == NCCL_ALGO_COLLNET_DIRECT) {
    // CollNet channel tuning
    int ncSwitch = 16;
    bool flag = true;
    while (ncSwitch >= 1 && flag) {
      while ((flag = nBytes < nc * nt * comm->channels[0].collnetDirect.nHeads * threadThreshold) && nc > ncSwitch) {
        if (nc == ncSwitch + ncSwitch / 2) threadThreshold /= 2;
        nc--;
      }
      ncSwitch /= 2;
    }
  } else if (info->algorithm == NCCL_ALGO_NVLS || info->algorithm == NCCL_ALGO_NVLS_TREE) {
    // NVLS should not need more than 16 channels to get peak BW.
    if (comm->nNodes > 1 && info->algorithm == NCCL_ALGO_NVLS) {
      nc = std::min(comm->nvlsChannels, comm->nChannels);
    } else {
      nc = comm->nvlsChannels;
    }
  } else if (info->algorithm == NCCL_ALGO_PAT) {
    nc = (nBytes <= (32 << 10)) ? 1 : (nBytes <= (64 << 10)) ? 2 : (nBytes <= (1 << 20)) ? 4 : comm->nChannels;

    int minNChannels = ncclParamMinNchannels();
    int maxNChannels = ncclParamMaxNchannels();
    if (minNChannels > 0) {
      nc = std::max(minNChannels, nc);
    }
    if (maxNChannels > 0) {
      nc = std::min(maxNChannels, nc);
    }
  } else {
    rcclUpdateThreadThreshold(comm, nBytes, info, threadThreshold);
    INFO(NCCL_TUNING, "pre-adjustment threadThreshold:%i nBytes:%lu nc:%i", threadThreshold, nBytes, nc);

    int minNChannels = ncclParamMinNchannels();
    // Ring/Tree channel tuning
    INFO(NCCL_TUNING, "minNChannels:%i", minNChannels);
    if (nBytes < nc * nt * threadThreshold && nc > minNChannels) {
      nc = std::max(1, std::max(minNChannels, (int)(nBytes / std::max(1, nt * threadThreshold))));
    }
    INFO(NCCL_TUNING, "post-adjustment based on threadThreshold:%i nBytes:%lu nc:%i", threadThreshold, nBytes, nc);
    rcclOverrideChannels(comm, info->func, nBytes, nc);
    rcclUpdateCollectiveChannels(comm, nBytes, info, nc);
    if (remoteFlushChannels > 0) {
      nc = std::min(remoteFlushChannels, comm->nChannels);
      INFO(NCCL_TUNING, "AllReduce channel count set to %d (requested %d)", nc, remoteFlushChannels);
    }
  }

#ifdef ENABLE_ROCSHMEM
  if (info->func == ncclFuncAlltoAllvGda || info->func == ncclFuncAlltoAllGda) {
    nc = 1;
  }
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#else
  if (info->algorithm != NCCL_ALGO_NVLS && info->algorithm != NCCL_ALGO_NVLS_TREE &&
      info->algorithm != NCCL_ALGO_COLLNET_DIRECT) {
    while (nBytes < nc * nt * threadThreshold) {
      if (nt % 128 == 0) nt /= 2;
      else break;
    }
  }
  if (info->protocol == NCCL_PROTO_SIMPLE) {
    if (info->algorithm == NCCL_ALGO_RING) nt += comm->WarpSize; // Extra warp for sync
    // More threads or sync warps needed due to split thread model
    if (info->algorithm == NCCL_ALGO_TREE) nt += 4 * comm->WarpSize;
  }
  nt = nt / comm->WarpSize < 3 ? 3 * comm->WarpSize : nt;
#endif
  if (info->func == ncclFuncAllReduce && comm->topo->pivotA2ANumBiRings == 3) {
    static int userTuneInput = -2;
    if (userTuneInput == -2) {
      const char* protoStr = getenv("NCCL_PROTO");
      const char* algoStr = getenv("NCCL_ALGO");
      if (!protoStr && !algoStr) userTuneInput = 0;
      else userTuneInput = 1;
    }
    info->nMaxChannels = nc;
    if (!userTuneInput) {
      // always respect user settings
      if (nBytes <= 2200008) {
        info->protocol = NCCL_PROTO_LL;
        info->algorithm = NCCL_ALGO_TREE;
        info->nMaxChannels = std::min(24, comm->nChannels);
      } else {
        info->protocol = NCCL_PROTO_SIMPLE;
        info->algorithm = NCCL_ALGO_RING;
      }
    }
  } else if (info->func == ncclFuncAllReduce && comm->topo->treeDefined == 1) {
    info->algorithm = NCCL_ALGO_TREE;
#ifdef ENABLE_WARP_SPEED
    nc = std::min(nc, 64); // Tree uses at most 64 channels as we don't support WarpSpeed Tree.
  } else if (info->algorithm == NCCL_ALGO_TREE) {
    nc = std::min(nc, 64); // Tree uses at most 64 channels as we don't support WarpSpeed Tree.
#else
    // Mirror the WarpSpeed cap: TREE multi-node correctness has not been
    // validated past 64 channels even though MAXCHANNELS now permits 256.
    // Cap nc to 64 here so an opt-in NCCL_MAX_NCHANNELS=256 doesn't push TREE
    // into the unvalidated regime; RING is unaffected and scales to 256.
    nc = std::min(nc, 64);
    info->nMaxChannels = nc;
#endif
  } else if (info->algorithm == NCCL_ALGO_TREE) {
    // Same TREE cap for the non-AllReduce path (in case a tree-only collective
    // ends up here under an opt-in higher max).
    nc = std::min(nc, 64);
    info->nMaxChannels = nc;
  } else {
    info->nMaxChannels = nc;
  }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#else
  if (info->algorithm == NCCL_ALGO_TREE) nt = NCCL_MAX_NTHREADS; // Tree now uses all threads always.
  if (info->algorithm == NCCL_ALGO_PAT) nt = NCCL_MAX_NTHREADS;
#endif
  rcclOptThreadBlockSize(comm, info, nBytes, nt);
  // Tree's split thread model needs 3 warps at a minimum; clamp here so a
  // degenerate thread count can never reach the kernel launch geometry.
  nt = std::max(nt, 3 * comm->WarpSize);
  info->nWarps = nt / comm->WarpSize;
  rcclOverrideAlgorithm(ncclAlgoStr, table, info);
  rcclOverrideProtocol(ncclProtoStr, table, info);
#ifdef ENABLE_WARP_SPEED
  NCCLCHECK(rcclSetWarpSpeedAuto(comm, info, nBytes));
  if (info->useWarpSpeed) {
    rcclSetWarpSpeedCUs(comm, info->algorithm, info->nWarps * comm->WarpSize, nc);
  }
  info->nMaxChannels = nc;
#endif
  return ncclSuccess;
}

ncclResult_t ncclGetRegBuff(struct ncclComm* comm, struct ncclTaskColl* info, int* regBuff) {
  struct ncclReg* regSendBuf = NULL;
  struct ncclReg* regRecvBuf = NULL;
  bool isSendValid, isRecvValid;
  size_t sendbuffSize = ncclTypeSize(info->datatype) * ncclFuncSendCount(info->func, comm->nRanks, info->count);
  size_t recvbuffSize = ncclTypeSize(info->datatype) * ncclFuncRecvCount(info->func, comm->nRanks, info->count);
  NCCLCHECK(ncclRegFind(comm, info->sendbuff, sendbuffSize, &regSendBuf));
  NCCLCHECK(ncclRegFind(comm, info->recvbuff, recvbuffSize, &regRecvBuf));
  NCCLCHECK(ncclRegLocalIsValid(regSendBuf, &isSendValid));
  NCCLCHECK(ncclRegLocalIsValid(regRecvBuf, &isRecvValid));
  *regBuff = (regSendBuf && regRecvBuf && isSendValid && isRecvValid) ||
             (ncclCudaGraphValid(comm->planner.capturingGraph) && ncclParamGraphRegister());
  return ncclSuccess;
}

// Use the default topo-based tuner if tuner plugin is not successful.
// Call the plugin first. Let it set algo+proto, and/or nChannels.
// Then, topoGetAlgoInfo will set algo/proto if not set, then nChannels and nThreads based on algo/proto.
// Finally, nChannels will be overriden by the plugin setting.
rccl_static ncclResult_t getAlgoInfo(struct ncclComm* comm, struct ncclTaskColl* info, int collNetSupport,
                                     int nvlsSupport, int numPipeOps, ncclSimInfo_t* simInfo /* = NULL*/
) {
  size_t elementSize = ncclTypeSize(info->datatype);
  size_t nBytes = elementSize * ncclFuncMaxSendRecvCount(info->func, comm->nRanks, info->count);
  struct ncclReg* regSendBuf = NULL;
  struct ncclReg* regRecvBuf = NULL;
  int regBuff;
  bool isSendValid, isRecvValid;
  size_t sendbuffSize = elementSize * ncclFuncSendCount(info->func, comm->nRanks, info->count);
  size_t recvbuffSize = elementSize * ncclFuncRecvCount(info->func, comm->nRanks, info->count);
  info->algorithm = NCCL_ALGO_UNDEF;
  info->protocol = NCCL_PROTO_UNDEF;
  int nMaxChannels = 0;
  float collCostTable[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];

  static int userAlgoInput = -2;
  if (userAlgoInput == -2) {
    const char* algoEnv = ncclGetEnv("NCCL_ALGO");
    userAlgoInput = !algoEnv ? 0 : 1;
  }
  initCollCostTable((float**)collCostTable);
  NCCLCHECK(updateCollCostTable(comm, info, nBytes, collNetSupport, nvlsSupport, numPipeOps, userAlgoInput,
                                (float**)collCostTable));
  if (comm->tuner != NULL) {
    NCCLCHECK(ncclRegFind(comm, info->sendbuff, sendbuffSize, &regSendBuf));
    NCCLCHECK(ncclRegFind(comm, info->recvbuff, recvbuffSize, &regRecvBuf));
    NCCLCHECK(ncclRegLocalIsValid(regSendBuf, &isSendValid));
    NCCLCHECK(ncclRegLocalIsValid(regRecvBuf, &isRecvValid));
    regBuff = (regSendBuf && regRecvBuf && isSendValid && isRecvValid) ||
              (ncclCudaGraphValid(comm->planner.capturingGraph) && ncclParamGraphRegister());
    NCCLCHECK(comm->tuner->getCollInfo(comm->tunerContext, info->func, nBytes, numPipeOps, (float**)collCostTable,
                                       NCCL_NUM_ALGORITHMS, NCCL_NUM_PROTOCOLS, regBuff, &nMaxChannels));
    NCCLCHECK(topoGetAlgoInfo(comm, info, nBytes, (float**)collCostTable, simInfo));
    // The CSV tuner forces its choice by writing 0 into that cost-table cell. The 0
    // selects the algorithm; it is not the cost model's time. Report that time.
    // updateCollCostTable also stores 0, and does not ask the model, for one rank
    // and for any collective at or past NCCL_NUM_FUNCTIONS. The bandwidth tables
    // have that many rows, so those 0s stay 0.
    if (simInfo != nullptr && simInfo->estimatedTime == 0.0f && comm->nRanks > 1 &&
        (int)info->func < NCCL_NUM_FUNCTIONS) {
      float modelTime = NCCL_ALGO_PROTO_IGNORE;
      NCCLCHECK(ncclTopoGetAlgoTime(comm, info->func, info->algorithm, info->protocol, nBytes, numPipeOps, &modelTime));
      if (modelTime > 0.0f) simInfo->estimatedTime = modelTime;
    }
  } else {
    NCCLCHECK(topoGetAlgoInfo(comm, info, nBytes, (float**)collCostTable, simInfo));
    // override algo, tree doesn't work with fewer than 64 bytes
    size_t sizePerRank = rcclGetSizePerRank(info->func, nBytes, comm->nRanks);
    if (!userAlgoInput && IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") && comm->nNodes == 1 &&
        (info->func == ncclFuncAllReduce) && sizePerRank >= 64 && sizePerRank <= 262144) {
      info->algorithm = NCCL_ALGO_TREE;
      info->protocol = NCCL_PROTO_LL;
    }

    if (!userAlgoInput &&
        (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1200") ||
         IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1201")) &&
        comm->nNodes == 1 && (info->func == ncclFuncAllReduce)) {
      info->algorithm = NCCL_ALGO_RING; // for Navi RING algo always performs better than Tree based on data.
    }

    // NCCL_CTA_POLICY_EFFICIENCY requires user (non-symmetric) buffer registration (currently unsupported with MNNVL)
    if (comm->config.CTAPolicy == NCCL_CTA_POLICY_EFFICIENCY && !userAlgoInput && ncclGetEnv("NCCL_PROTO") == NULL &&
        !comm->MNNVL) {
      // make algorithm selection based on buffer registration
      // there can be other specialized policies for algorithms and protocols pickup in the future
      NCCLCHECK(ncclRegFind(comm, info->sendbuff, sendbuffSize, &regSendBuf));
      NCCLCHECK(ncclRegFind(comm, info->recvbuff, recvbuffSize, &regRecvBuf));
      NCCLCHECK(ncclRegLocalIsValid(regSendBuf, &isSendValid));
      NCCLCHECK(ncclRegLocalIsValid(regRecvBuf, &isRecvValid));
      regBuff = (regSendBuf && regRecvBuf && isSendValid && isRecvValid) ||
                (ncclCudaGraphValid(comm->planner.capturingGraph) && ncclParamGraphRegister());
      if (regBuff && (info->func == ncclFuncAllGather || info->func == ncclFuncReduceScatter)) {
        if ((comm->nNodes > 1 && collNetSupport && nvlsSupport) || (comm->nNodes == 1 && nvlsSupport)) {
          int recChannels = info->nMaxChannels + 1; // RCCL: We can revisit this logic later.
          // RCCL: NCCLCHECK(ncclNvlsRegResourcesQuery(comm, info, &recChannels));
          if (recChannels <= info->nMaxChannels) {
            info->algorithm = NCCL_ALGO_NVLS;
            info->protocol = NCCL_PROTO_SIMPLE;
            info->nMaxChannels = recChannels;
            info->nWarps = comm->maxThreads[info->algorithm][info->protocol] / WARP_SIZE;
          }
        }
      }
    }
  }

  info->nMaxChannels = nMaxChannels == 0 ? info->nMaxChannels : nMaxChannels;

  // Direct ReduceScatter only works with the RING/Simple kernel (reduceCopy path
  // is compiled only for ProtoSimple). Force RING/SIMPLE regardless of tuner choice.
  if (info->func == ncclFuncReduceScatter && comm->enableDirectReduceScatter) {
    if (info->algorithm != NCCL_ALGO_RING || info->protocol != NCCL_PROTO_SIMPLE) {
      INFO(NCCL_TUNING, "%s: %ld Bytes -> Direct ReduceScatter overrides tuner Algo %s proto %s with Ring/Simple",
           ncclFuncToString(info->func), (long)nBytes, ncclAlgoToString(info->algorithm),
           ncclProtoToString(info->protocol));
    }
    info->algorithm = NCCL_ALGO_RING;
    info->protocol = NCCL_PROTO_SIMPLE;
    info->nWarps = comm->maxThreads[info->algorithm][info->protocol] / comm->WarpSize;
  }
  return ncclSuccess;
}

// External entry point matching the declaration in include/enqueue.h.
// Forwards to RCCL's getAlgoInfo so out-of-TU callers (e.g. the scheduler
// sources synced from upstream NCCL) can link.
ncclResult_t ncclGetAlgoInfo(struct ncclComm* comm, struct ncclTaskColl* task, int collNetSupport, int nvlsSupport,
                             int numPipeOps, ncclSimInfo_t* simInfo) {
  return getAlgoInfo(comm, task, collNetSupport, nvlsSupport, numPipeOps, simInfo);
}

// Out-of-TU shims for the upstream symbols ncclAddWorkBatchToPlan and the
// ncclDevKernelForFunc[] / ncclDevKernelForFuncIsSpecialized[] kernel lookup.
// RCCL's equivalents (static addWorkBatchToPlan, file-local ncclKerns table)
// aren't reachable from sources synced verbatim from upstream NCCL.

void ncclAddWorkBatchToPlan(struct ncclComm* comm, struct ncclKernelPlan* plan, int channelId,
                            enum ncclDevWorkType workType, int devFuncId, int progressSlot, uint32_t workOffset,
                            int /*p2pEpoch*/, int p2pRound, bool /*newBatch*/
) {
  // RCCL's static addWorkBatchToPlan determines new-batch internally from
  // chan->workBatchQueue.tail and has no notion of p2pEpoch. Forwarding the
  // remaining args matches the call patterns at enqueue.cc:835, :985, :1329.
  addWorkBatchToPlan(comm, plan, channelId, workType, devFuncId, progressSlot, workOffset, p2pRound,
                     /*batchP2P=*/false);
}

void ncclPlanSetDefaultKernel(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  plan->kernelFn = ncclKerns[ncclGetKernelIndex(comm)].kernelFn;
  plan->kernelSpecialized = ncclKerns[ncclGetKernelIndex(comm)].specialized;
}

static ncclResult_t calcCollChunking(struct ncclComm* comm, struct ncclTaskColl* info, int nChannels, size_t nBytes,
                                     /*outputs*/ uint32_t* outChunkSize, uint32_t* outDirectFlags,
                                     struct ncclProxyOp* proxyOp) {
  ncclPattern_t pattern;
  size_t grainSize = rcclProtoGrainSize(info->protocol, comm);

  switch (info->func) {
  case ncclFuncBroadcast:
    pattern = info->algorithm == NCCL_ALGO_TREE ? ncclPatternTreeDown : ncclPatternPipelineFrom;
    break;
  case ncclFuncReduce:
    pattern = info->algorithm == NCCL_ALGO_TREE ? ncclPatternTreeUp : ncclPatternPipelineTo;
    break;
  case ncclFuncReduceScatter:
    pattern = info->algorithm == NCCL_ALGO_PAT            ? ncclPatternPatUp :
              info->algorithm == NCCL_ALGO_NVLS           ? ncclPatternNvls :
              info->algorithm == NCCL_ALGO_COLLNET_DIRECT ? ncclPatternCollnetDirect :
                                                            ncclPatternRing;
    break;
  case ncclFuncAllGather:
    pattern = info->algorithm == NCCL_ALGO_PAT            ? ncclPatternPatDown :
              info->algorithm == NCCL_ALGO_NVLS           ? ncclPatternNvls :
              info->algorithm == NCCL_ALGO_COLLNET_DIRECT ? ncclPatternCollnetDirect :
                                                            ncclPatternRing;
    break;
  case ncclFuncAlltoAllPivot:
    pattern = ncclPatternRing;
    break;
  case ncclFuncAlltoAllGda:
    pattern = ncclPatternRing;
    break;
  case ncclFuncAlltoAllvGda:
    pattern = ncclPatternRing;
    break;
  case ncclFuncAllReduce:
    pattern = info->algorithm == NCCL_ALGO_NVLS           ? ncclPatternNvls :
              info->algorithm == NCCL_ALGO_NVLS_TREE      ? ncclPatternNvlsTree :
              info->algorithm == NCCL_ALGO_COLLNET_DIRECT ? ncclPatternCollnetDirect :
              info->algorithm == NCCL_ALGO_COLLNET_CHAIN  ? ncclPatternCollnetChain :
              info->algorithm == NCCL_ALGO_TREE           ? ncclPatternTreeUpDown :
                                                            ncclPatternRingTwice;
    break;
  default:
    WARN("Unknown pattern for collective %d algorithm %d", info->func, info->algorithm);
    return ncclInternalError;
  }

  int nstepsPerLoop, nchunksPerLoop;
  size_t loopOffset = 0;
  int stepSize = comm->buffSizes[info->protocol] / NCCL_STEPS;
  int chunkSteps = ncclGetChunkSteps(info->protocol, info->algorithm, info->chunkSteps);
  int sliceSteps = ncclGetSliceSteps(info->protocol, info->algorithm, info->sliceSteps);
  // RCCL: LL128 line geometry is arch-dependent (comm->ll128LineElems/ll128DataElems), so it cannot use
  // ncclGetChunkSize's NCCL_LL128_LINEELEMS/NCCL_LL128_DATAELEMS.
  int chunkSize = info->protocol == NCCL_PROTO_LL128
                    ? (stepSize * chunkSteps / comm->ll128LineElems) * comm->ll128DataElems
                    : (int)ncclGetChunkSize(info->protocol, stepSize, chunkSteps);
  // Buffer-based ceiling; plugins may increase chunk size up to this limit.
  int bufferMaxChunkSize = chunkSize;

  if (info->algorithm == NCCL_ALGO_TREE && info->protocol == NCCL_PROTO_SIMPLE) {
    if (pattern == ncclPatternTreeUpDown) {
      // Optimize chunkSize / nSteps
      while (nBytes / (nChannels * chunkSize) < comm->channels[0].tree.depth * 8 && chunkSize > 131072) chunkSize /= 2;
      while (nBytes / (nChannels * chunkSize) < comm->channels[0].tree.depth * 4 && chunkSize > 65536) chunkSize /= 2;
      while (nBytes / (nChannels * chunkSize) < comm->channels[0].tree.depth && chunkSize > 32768) chunkSize /= 2;
    }
  } else if (info->algorithm == NCCL_ALGO_RING && info->protocol == NCCL_PROTO_SIMPLE) {
    if (pattern == ncclPatternPipelineFrom || pattern == ncclPatternPipelineTo) {
      // Optimize chunkSize / nSteps
      while (nBytes / (nChannels * chunkSize) < 64 && chunkSize > 262144) chunkSize /= 2;
      while (nBytes / (nChannels * chunkSize) < 32 && chunkSize > 131072) chunkSize /= 2;
      while (nBytes / (nChannels * chunkSize) < 16 && chunkSize > 65536) chunkSize /= 2;
      while (nBytes / (nChannels * chunkSize) < 8 && chunkSize > 32768) chunkSize /= 2;
    }
  } else if (info->algorithm == NCCL_ALGO_COLLNET_DIRECT) {
    // Optimize chunkSize / nSteps
    while (nBytes / (nChannels * comm->channels[0].collnetDirect.nHeads * chunkSize) <
             comm->channels[0].collnetDirect.depth * 64 &&
           chunkSize > 131072)
      chunkSize /= 2;
    while (nBytes / (nChannels * comm->channels[0].collnetDirect.nHeads * chunkSize) <
             comm->channels[0].collnetDirect.depth * 8 &&
           chunkSize > 65536)
      chunkSize /= 2;
    while (nBytes / (nChannels * comm->channels[0].collnetDirect.nHeads * chunkSize) <
             comm->channels[0].collnetDirect.depth * 8 &&
           chunkSize > 32768)
      chunkSize /= 2;
  } else if (info->algorithm == NCCL_ALGO_COLLNET_CHAIN) {
    stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
    chunkSize = std::min(256 * 1024, stepSize * chunkSteps);
    while (nBytes / (nChannels * chunkSize) < comm->channels[0].collnetChain.depth * 64 && chunkSize > 131072)
      chunkSize /= 2;
    while (nBytes / (nChannels * chunkSize) < comm->channels[0].collnetChain.depth * 8 && chunkSize > 65536)
      chunkSize /= 2;
    while (nBytes / (nChannels * chunkSize) < comm->channels[0].collnetChain.depth && chunkSize > 32768) chunkSize /= 2;
  } else if (info->algorithm == NCCL_ALGO_NVLS) {
    if ((info->regBufType & NCCL_NVLS_REG_BUFFER) &&
        (info->func == ncclFuncAllGather || info->func == ncclFuncReduceScatter)) {
      chunkSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
    } else {
      int maxChunkSize = comm->nvlsChunkSize;
      if (comm->nNodes > 1 && comm->bandwidths[ncclFuncAllReduce][NCCL_ALGO_NVLS][NCCL_PROTO_SIMPLE] < 150)
        maxChunkSize = 32768;
      if (chunkSize > maxChunkSize) chunkSize = maxChunkSize;
      // Use uint64_t so that concurrentOps*chunkSize*X does not overflow.
      // However, nChannels * comm->channels[0].nvls.nHeads should easily fit in 32 bits.
      // coverity[overflow_before_widen]
      uint64_t concurrentOps = nChannels * comm->channels[0].nvls.nHeads;
      if ((nBytes < (64 * (concurrentOps * chunkSize))) && (chunkSize > 65536)) chunkSize = 65536;
      if ((nBytes < (8 * (concurrentOps * chunkSize))) && (chunkSize > 32768)) chunkSize = 32768;
      if ((nBytes < (2 * (concurrentOps * chunkSize))) && (chunkSize > 16384)) chunkSize = 16384;
    }
  } else if (info->algorithm == NCCL_ALGO_NVLS_TREE) {
    // Use uint64_t so that concurrentOps*chunkSize*X does not overflow.
    // However, nChannels * comm->channels[0].nvls.nHeads should easily fit in 32 bits.
    // coverity[overflow_before_widen]
    uint64_t concurrentOps = nChannels * comm->channels[0].nvls.nHeads;
    if ((nBytes < (32 * (concurrentOps * chunkSize))) && (chunkSize > 262144)) chunkSize = 262144;
    if ((nBytes < (16 * (concurrentOps * chunkSize))) && (chunkSize > 131072)) chunkSize = 131072;
    if ((nBytes < (4 * (concurrentOps * chunkSize))) && (chunkSize > 65536)) chunkSize = 65536;
    if ((nBytes < (1 * (concurrentOps * chunkSize))) && (chunkSize > 32768)) chunkSize = 32768;
    int ratio = 1;
    // Account for using multiple NICs on VR.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    // RCCL: AMD compCaps (gfx11xx, gfx1250 -> 125) would match RUBIN_AND_LATER, so this check is NVIDIA-only.
    if (comm->cpuArch == NCCL_TOPO_CPU_ARCH_ARM && RUBIN_AND_LATER(comm->minCompCap)) ratio = 2;
#endif
    chunkSize = std::min({comm->nvlsChunkSize, comm->nvlsTreeMaxChunkSize, ratio * chunkSize});
  } else if (info->algorithm == NCCL_ALGO_RING && info->protocol == NCCL_PROTO_LL128 &&
             (pattern == ncclPatternPipelineFrom || pattern == ncclPatternPipelineTo) &&
             comm->buffSizes[NCCL_PROTO_LL128] > comm->p2pLl128BuffSize) {
    // Broadcast and reduce pass each chunk along the whole ring, so a scaled-up LL128 chunk only pays off once a
    // channel carries at least nRanks / 2 chunks (gfx950, 2-8 nodes: -25 to -37% at 8-64 MB with the 4x chunk,
    // +6% from 512 MB); below that the chunk shrinks back toward the default.
    const int defaultChunkSize = (comm->p2pLl128BuffSize / NCCL_STEPS / comm->ll128LineElems) * comm->ll128DataElems;
    while (nBytes / ((size_t)nChannels * chunkSize) < (size_t)comm->nRanks / 2 && chunkSize / 2 >= defaultChunkSize)
      chunkSize /= 2;
  } else if (info->algorithm == NCCL_ALGO_TREE && info->protocol == NCCL_PROTO_LL128) {
    int nNodes = comm->nNodes;
    float ppn = comm->nRanks / (float)nNodes;
    float nstepsLL128 = 1 + log2i(nNodes) + 0.1 * ppn;
    // A scaled-up collective LL128 buffer is for Ring; Tree keeps the default chunk, since the halving below
    // stops at 128 KiB and a larger chunk leaves the tree pipeline fewer steps (-8% at 8 nodes, 64M).
    if (comm->buffSizes[NCCL_PROTO_LL128] > comm->p2pLl128BuffSize)
      chunkSize =
        std::min(chunkSize, (comm->p2pLl128BuffSize / NCCL_STEPS / comm->ll128LineElems) * comm->ll128DataElems);
    // Yes, we are OK with the division on the left side of the < operand being integer.
    // coverity[integer_division]
    while (nBytes / (nChannels * chunkSize) < nstepsLL128 * 64 / ppn && chunkSize > 131072) chunkSize /= 2;
    // coverity[integer_division]
    while (nBytes / (nChannels * chunkSize) < nstepsLL128 * 16 / ppn && chunkSize > 32768) chunkSize /= 2;
  } else if (info->func == ncclFuncAllGather && info->algorithm == NCCL_ALGO_PAT) {
    while (chunkSize * nChannels * 32 > nBytes && chunkSize > 65536) chunkSize /= 2;
  } else if (info->func == ncclFuncReduceScatter && info->algorithm == NCCL_ALGO_PAT) {
    while (chunkSize * nChannels * 16 > nBytes && chunkSize > 65536) chunkSize /= 2;
  }

  // Compute directFlags of work struct.
  if (info->algorithm == NCCL_ALGO_COLLNET_DIRECT) {
    *outDirectFlags = NCCL_P2P_WRITE;
  } else {
    *outDirectFlags = 0;
  }

  if (comm->tuner != nullptr && comm->tuner->getChunkSize != nullptr) {
    size_t tunerChunkSize = chunkSize;
    NCCLCHECK(comm->tuner->getChunkSize(comm->tunerContext, info->func, nBytes, info->algorithm, info->protocol,
                                        nChannels, &tunerChunkSize));
    if (tunerChunkSize > (size_t)bufferMaxChunkSize) {
      INFO(NCCL_TUNING, "%s: tuner chunk size %zu exceeds buffer max %d, clamping", ncclFuncToString(info->func),
           tunerChunkSize, bufferMaxChunkSize);
      tunerChunkSize = bufferMaxChunkSize;
    }
    chunkSize = (int)tunerChunkSize;
  }

  // Multi-RPN PAT stages through the NVLS FIFO, so the per-step chunk
  // must fit a single NVLS slot (nvlsChunkSize).
  if ((info->func == ncclFuncAllGather || info->func == ncclFuncReduceScatter) && info->algorithm == NCCL_ALGO_PAT &&
      !comm->isOneRPN && comm->nvlsChunkSize > 0) {
    chunkSize = std::min(comm->nvlsChunkSize, chunkSize);
  }

  // Compute nSteps for proxies
  chunkSize = chunkSize / grainSize * grainSize; // align chunkSize to multiple grainSize
  switch (pattern) {
  case ncclPatternTreeUp:
  case ncclPatternTreeDown:
  case ncclPatternTreeUpDown:
  case ncclPatternPatUp:
  case ncclPatternPatDown:
  case ncclPatternPipelineFrom:
  case ncclPatternPipelineTo:
  case ncclPatternCollnetChain:
    nstepsPerLoop = nchunksPerLoop = 1;
    break;
  case ncclPatternNvls:
    nstepsPerLoop = 1;
    nchunksPerLoop = comm->channels[0].nvls.nHeads;
    loopOffset = nChannels * chunkSize * comm->channels[0].nvls.headRank;
    break;
  case ncclPatternCollnetDirect:
    nstepsPerLoop = 1;
    nchunksPerLoop = comm->channels[0].collnetDirect.nHeads;
    loopOffset = nChannels * chunkSize * comm->channels[0].collnetDirect.headRank;
    break;
  case ncclPatternRing:
    nstepsPerLoop = comm->nRanks - 1;
    nchunksPerLoop = comm->nRanks;
    break;
  case ncclPatternRingTwice:
    nstepsPerLoop = 2 * (comm->nRanks - 1);
    nchunksPerLoop = comm->nRanks;
    break;
  case ncclPatternNvlsTree:
    nstepsPerLoop = 1;
    nchunksPerLoop = comm->channels[0].nvls.nHeads;
    break;
  default:
    WARN("Unknown pattern %d", pattern);
    return ncclInternalError;
  }

  // Compute nSteps for proxies
  size_t loopSize = size_t(nChannels) * nchunksPerLoop * chunkSize;
  int nLoops = (int)DIVUP(nBytes, loopSize);
  memset(proxyOp, 0, sizeof(*proxyOp));
  proxyOp->nsteps = nstepsPerLoop * nLoops * chunkSteps;
  proxyOp->sliceSteps = sliceSteps;
  proxyOp->chunkSteps = chunkSteps;
  proxyOp->chunkSize = chunkSize;
  proxyOp->sliceSize = ncclNominalSliceSize(chunkSize, chunkSteps, sliceSteps);
  proxyOp->loopSize = loopSize;
  proxyOp->loopOffset = loopOffset;
  proxyOp->protocol = info->protocol;
  proxyOp->dtype = info->datatype;
  proxyOp->algorithm = info->algorithm;
  if (info->opDev.op == ncclDevPreMulSum || info->opDev.op == ncclDevSumPostDiv) {
    proxyOp->redOp = ncclSum; // Network sees avg as sum
  } else {
    proxyOp->redOp = info->opHost;
  }
  proxyOp->pattern = pattern;
  proxyOp->coll = info->func;
  proxyOp->collAPI = info->func;
  proxyOp->root = info->root;
  proxyOp->isOneRPN = comm->isOneRPN;
  // This is used by P2P to reduce the receive buffer size. We don't use it in collectives
  // because some protocols need to transmit more than the total size, plus they sometimes
  // round up
  proxyOp->nbytes = stepSize * sliceSteps;

  if (info->regBufType & NCCL_NET_REG_BUFFER) {
    proxyOp->reg = 1;
    if (info->algorithm == NCCL_ALGO_COLLNET_DIRECT || info->algorithm == NCCL_ALGO_NVLS ||
        info->algorithm == NCCL_ALGO_COLLNET_CHAIN) {
      if (proxyOp->isOneRPN) {
        proxyOp->nsteps = 1;
        proxyOp->loopOffset = 0;
        proxyOp->sendbuff = (uint8_t*)info->sendbuff;
        proxyOp->sendMhandle = info->sendMhandle;
      } else {
        if (info->func == ncclFuncAllGather || info->func == ncclFuncReduceScatter) {
          proxyOp->nbytes = nBytes / nchunksPerLoop;
          proxyOp->loopSize = proxyOp->loopSize / nchunksPerLoop;
          proxyOp->loopOffset = 0;
          if (info->func == ncclFuncAllGather) {
            proxyOp->sendbuff = (uint8_t*)info->sendbuff;
            proxyOp->sendMhandle = info->sendMhandle;
          }
        } else {
          proxyOp->sendbuff = (uint8_t*)info->recvbuff;
          proxyOp->sendMhandle = info->recvMhandle;
        }
      }
    } else if (info->algorithm == NCCL_ALGO_RING) {
      // Use the large-step schedule only when the device can select the matching kernel specialization.
#if NCCL_ALLGATHER_NET_OFFLOAD_SUPPORTED
      if (proxyOp->isOneRPN && info->func == ncclFuncAllGather) {
        proxyOp->chunkSize = NCCL_MAX_NET_SIZE;
        proxyOp->sliceSize = NCCL_MAX_NET_SIZE;
        proxyOp->chunkSteps = 1;
        proxyOp->sliceSteps = 1;
        proxyOp->loopSize = size_t(nChannels) * nchunksPerLoop * proxyOp->chunkSize;
        proxyOp->nsteps = DIVUP(nBytes, proxyOp->loopSize) * nstepsPerLoop;
        proxyOp->loopOffset = 0;
      }
#endif
    } else {
      WARN("Net registration invalid algorithm %s", ncclAlgoToString(info->algorithm));
      return ncclInternalError;
    }

    proxyOp->recvMhandle = info->recvMhandle;
    proxyOp->recvbuff = (uint8_t*)info->recvbuff;
    proxyOp->nbytes = nBytes;
  } else {
    proxyOp->reg = 0;
  }

  if (pattern == ncclPatternCollnetDirect || pattern == ncclPatternNvls) {
    proxyOp->specifics.collnetDirect.nNodes = comm->nNodes;
    proxyOp->specifics.collnetDirect.node = comm->node;
    if (info->func == ncclFuncAllGather || info->func == ncclFuncReduceScatter) {
      proxyOp->specifics.collnetDirect.sizePerRank = info->count * ncclTypeSize(info->datatype);
    }
  }

  if (pattern == ncclPatternPatUp || pattern == ncclPatternPatDown) {
    proxyOp->nbytes = DIVUP(nBytes, nChannels);
  }

  // Set peer count hints used by network plugin
  switch (proxyOp->pattern) {
  case ncclPatternRing:
  case ncclPatternRingTwice:
  case ncclPatternPipelineFrom:
  case ncclPatternPipelineTo:
  case ncclPatternPatUp:
  case ncclPatternPatDown:
    proxyOp->nPeers = proxyOp->minPeers = 1;
    break;
  case ncclPatternTreeUp:
  case ncclPatternTreeDown:
  case ncclPatternTreeUpDown:
  case ncclPatternNvlsTree:
    proxyOp->nPeers = proxyOp->minPeers = (NCCL_MAX_TREE_ARITY - 1) * 2;
    break;
  case ncclPatternCollnetChain:
  case ncclPatternCollnetDirect:
  case ncclPatternNvls:
    // Peer count hints unused
    break;
  case ncclPatternSend:
  case ncclPatternRecv:
  default:
    WARN("Unknown pattern %d", pattern);
    return ncclInternalError;
  }

  *outChunkSize = proxyOp->chunkSize;
  return ncclSuccess;
}

static ncclResult_t hostToDevRedOp(ncclDevRedOpFull* opFull, ncclRedOp_t op, ncclDataType_t datatype, ncclComm* comm) {
  union {
    int8_t i8;
    uint8_t u8;
    int32_t i32;
    uint32_t u32;
    int64_t i64;
    uint64_t u64;
    __half f16;
    float f32;
    double f64;
#if defined(RCCL_BFLOAT16)
    hip_bfloat16 bf16;
#endif
    void* ptr;
  };
  u64 = 0;
  opFull->scalarArgIsPtr = false;
  opFull->proxyOp = op;

  int nbits = 8 * ncclTypeSize(datatype);
  if (nbits <= 0) return ncclInvalidArgument;
  uint64_t allBits = uint64_t(-1) >> (64 - nbits);
  uint64_t signBit = allBits ^ (allBits >> 1);
  bool datatype_signed = false;

  switch (int(op)) {
  case ncclSum:
    opFull->op = ncclDevSum;
    break;
  case ncclProd:
    opFull->op = ncclDevProd;
    break;
  case ncclMin:
  case ncclMax:
    opFull->op = ncclDevMinMax;
    opFull->scalarArg = 0;
    // The xormask used by ncclFuncMinMax<[u]int> is the XOR of the sign bit
    // for signed (opposed to unsigned) types and all the bits for max (opposed to min).
    if (datatype == ncclInt8 || datatype == ncclInt32 || datatype == ncclInt64) {
      opFull->scalarArg ^= signBit;
    }
    opFull->scalarArg ^= (op == ncclMax) ? allBits : 0;
    break;
  case ncclAvg:
    switch ((int)datatype) {
    case ncclInt8:
    case ncclInt32:
    case ncclInt64:
      datatype_signed = true;
      // fall through...
    case ncclUint8:
    case ncclUint32:
    case ncclUint64:
      opFull->op = ncclDevSumPostDiv;
      u64 = comm->nRanks << 1 | datatype_signed;
      break;
#if defined(RCCL_FLOAT8)
    case ncclFloat8e4m3:
    case ncclFloat8e5m2:
      // FuncPreMulSum<fp8> takes a float scalar (reduce_kernel.h). An fp8 scalar would
      // be encoded with the host typedef, which is OCP even where the device decodes
      // FNUZ, and 1/nRanks is not representable in fp8 for most rank counts.
      opFull->op = ncclDevPreMulSum;
      f32 = float(1.0 / comm->nRanks);
      break;
#endif
    case ncclFloat16:
      opFull->op = ncclDevPreMulSum;
      f16 = __float2half(float(1.0 / comm->nRanks)); // __double2half not supported pre CUDA 11.x
      break;
#if defined(RCCL_BFLOAT16)
    case ncclBfloat16:
      opFull->op = ncclDevPreMulSum;
      bf16 = (hip_bfloat16)(float(1.0 / comm->nRanks));
      break;
#endif
    case ncclFloat32:
      opFull->op = ncclDevPreMulSum;
      f32 = float(1.0 / comm->nRanks);
      break;
    case ncclFloat64:
      opFull->op = ncclDevPreMulSum;
      f64 = 1.0 / comm->nRanks;
      break;
    }
    opFull->scalarArgIsPtr = false;
    opFull->scalarArg = u64;
    break;
  default: // user created
    int ix = int(ncclUserRedOpMangle(comm, op)) - int(ncclNumOps);
    ncclUserRedOp* user = &comm->userRedOps[ix];
    if (datatype != user->datatype) {
      WARN("Data type supplied to user-created ncclRedOp_t does not match type "
           "given to reduction operation");
      return ncclInvalidArgument;
    }
    *opFull = user->opFull;
    break;
  }
  return ncclSuccess;
}

ncclResult_t ncclPlannerSetCapturingGraph(struct ncclComm* comm, struct ncclInfo* info) {
  struct ncclKernelPlanner* planner = &comm->planner;
  if (info->stream != planner->streamRecent || planner->streams == nullptr) {
    planner->streamRecent = info->stream;
    struct ncclCudaStreamList* l = planner->streams;
    while (true) {
      if (l == nullptr) {
        // Got to the end, this must be a new stream.
        struct ncclCudaGraph graph;
        NCCLCHECK(ncclCudaGetCapturingGraph(&graph, info->stream, comm->config.graphUsageMode));
        if (planner->streams != nullptr && !ncclCudaGraphSame(planner->capturingGraph, graph)) {
          WARN("Streams given to a communicator within a NCCL group must either be all uncaptured or all captured by "
               "the same graph.");
          return ncclInvalidUsage;
        }
        planner->capturingGraph = graph; // C++ struct assignment
        // Add stream to list
        l = ncclMemoryStackAlloc<struct ncclCudaStreamList>(&comm->memScoped);
        l->stream = info->stream;
        l->next = planner->streams;
        planner->streams = l;
        planner->numStreams++;
        break;
      }
      if (l->stream == info->stream) break; // Already seen stream.
      l = l->next;
    }
  }
  return ncclSuccess;
}

static ncclResult_t p2pTaskAppend(struct ncclComm* comm, struct ncclInfo* info, ncclFunc_t coll, ncclFunc_t collAPI,
                                  void* buff, size_t count, ncclDataType_t datatype, int peer, bool allowUB) {
  struct ncclKernelPlanner* planner = &comm->planner;

  // Determine peer and basic parameters.
  ssize_t nBytes = count * ncclTypeSize(datatype);
  bool isSendNotRecv = coll == ncclFuncSend;

  // Must be in thread local group before tasks can be alloc'd in `comm->memScoped`.
  ncclGroupCommJoin(comm, ncclGroupTaskTypeCollective);
  info->coll = coll;
  // Set capturing graph. Called here so that profiler can emit a group API event with this information
  NCCLCHECK(ncclPlannerSetCapturingGraph(comm, info));
  bool isGraphCaptured = ncclCudaGraphValid(planner->capturingGraph);
  NCCLCHECK(ncclProfilerStartGroupApiEvent(info, isGraphCaptured));
  NCCLCHECK(ncclProfilerRecordGroupApiEventState(ncclProfilerGroupStartApiStop));

  NCCLCHECK(ncclProfilerStartP2pApiEvent(info, isGraphCaptured));
  if (isGraphCaptured && info->comm->config.graphUsageMode == 0) {
    INFO(NCCL_P2P | NCCL_ENV,
         "Comm config graphUsageMode is set to %d but the user is capturing graphs on the stream. Violating "
         "graphUsageMode semantics can lead to hangs!",
         info->comm->config.graphUsageMode);
  }

  struct ncclTaskP2p* p2p = ncclMemoryPoolAlloc<struct ncclTaskP2p>(&comm->memPool_ncclTaskP2p, &comm->memPermanent);
  p2p->func = coll;
  p2p->collAPI = collAPI;
  p2p->buff = buff;
  p2p->count = count;
  p2p->datatype = datatype;
  p2p->root = peer;
  p2p->bytes = nBytes;
  p2p->allowUB = allowUB;
  p2p->maxCTAs = MAXCHANNELS;
  p2p->collOpCount = 0;
  if (collAPI == ncclFuncAlltoAll || collAPI == ncclFuncGather || collAPI == ncclFuncScatter) {
    p2p->collOpCount = planner->p2pCollOpCount;
    NCCL_CONFIG_SET(p2p, maxCTAs, ncclParamMaxCTAs(), std::min(info->collConfig.maxCTAs, comm->config.maxCTAs),
                    comm->config.maxCTAs, 1, MAXCHANNELS);
    planner->p2pCollNeedsIsolation |= p2p->maxCTAs < MAXCHANNELS;
  }
  p2p->launchCompletionEvent = info->collConfig.size == 0 ? nullptr : info->collConfig.launchCompletionEvent;
  p2p->eActivationMask = ncclProfilerApiState.eActivationMask;
  p2p->groupApiEventHandle = ncclProfilerApiState.groupApiEventHandle;
  p2p->p2pApiEventHandle = ncclProfilerApiState.p2pApiEventHandle;
  p2p->profilerTag = info->collConfig.userProfilerTag;
  ncclIntruQueueEnqueue(isSendNotRecv ? &planner->peers[peer].sendQueue : &planner->peers[peer].recvQueue, p2p);
  planner->nTasksP2p += 1;
  if (isSendNotRecv) planner->nTasksP2pSend += 1;
  else planner->nTasksP2pRecv += 1;

  // Mark channels that need pre-connect
  if (comm->rank != peer) {
    int connIndex = rcclP2pTaskConnIndex(comm, collAPI, peer);
    bool& seen =
      isSendNotRecv ?
        (connIndex == NCCL_CONN_IDX_P2P_CE ? planner->peers[peer].sendCeSeen : planner->peers[peer].sendSeen) :
        (connIndex == NCCL_CONN_IDX_P2P_CE ? planner->peers[peer].recvCeSeen : planner->peers[peer].recvSeen);
    if (!seen) {
      int nParts = rcclP2pTaskParts(comm, collAPI, peer);
      // planner->peers[peer].send/recvSeen is private to each comm, so we need to set it anyway.
      // Leave it clear when only some parts are connected, so a later task to this peer that uses
      // all of them still connects the rest.
      if (nParts == comm->p2pnChannelsPerPeer || connIndex == NCCL_CONN_IDX_P2P_CE) seen = true;
      int round = 0;
      while (peer != (isSendNotRecv ? comm->p2pSchedule[round].sendRank : comm->p2pSchedule[round].recvRank)) {
        round += 1;
      }
      uint8_t base = ncclP2pChannelBaseForRound(comm, round, rcclEffectiveP2pBatchEnable(comm));
      for (int c = 0; c < nParts; c++) {
        int channelId = ncclP2pChannelForPart(comm->p2pnChannels, base, c, comm->p2pnChannelsPerPeer, comm->nNodes,
                                              comm->p2pChannelShiftSize);
        if (isSendNotRecv) {
          if (comm->channels[channelId].peers[peer]->send[connIndex].hasSeen == 0) {
            // P2P uses only 1 connector
            // the send/recv connector is shared among split shared comms. We need to set hasSeen to
            // 1 in order to avoid duplicate connection setup if user group sendrecv ops with split
            // shared comms together.
            comm->channels[channelId].peers[peer]->send[connIndex].hasSeen = 1;
            comm->channels[channelId].peers[peer]->send[connIndex].p2pOnly = 1;
            // comm->connectSend[peer] |= (1UL<<channelId);
            comm->connectSend[peer + CHANNEL_MASK_OFFSET(comm->nRanks, connIndex)].masks[channelId / 64] |=
              (1UL << (channelId % 64));
            ncclGroupCommPreconnect(comm);
          }
          if (comm->p2pNet && comm->channels[channelId].peers[peer]->send[NCCL_CONN_IDX_P2P_NET].hasSeen == 0) {
            comm->channels[channelId].peers[peer]->send[NCCL_CONN_IDX_P2P_NET].hasSeen = 1;
            comm->channels[channelId].peers[peer]->send[NCCL_CONN_IDX_P2P_NET].p2pOnly = 1;
            // comm->connectSend[peer+comm->nRanks*NCCL_CONN_IDX_P2P_NET] |= (1UL<<channelId);
            comm->connectSend[peer + comm->nRanks * NCCL_CONN_IDX_P2P_NET].masks[channelId / 64] |=
              (1UL << (channelId % 64));
            ncclGroupCommPreconnect(comm);
          }
        } else {
          if (comm->channels[channelId].peers[peer]->recv[connIndex].hasSeen == 0) {
            // P2P uses only 1 connector
            comm->channels[channelId].peers[peer]->recv[connIndex].hasSeen = 1;
            comm->channels[channelId].peers[peer]->recv[connIndex].p2pOnly = 1;
            // comm->connectRecv[peer] |= (1UL<<channelId);
            comm->connectRecv[peer + CHANNEL_MASK_OFFSET(comm->nRanks, connIndex)].masks[channelId / 64] |=
              (1UL << (channelId % 64));
            ncclGroupCommPreconnect(comm);
          }
          if (comm->p2pNet && comm->channels[channelId].peers[peer]->recv[NCCL_CONN_IDX_P2P_NET].hasSeen == 0) {
            comm->channels[channelId].peers[peer]->recv[NCCL_CONN_IDX_P2P_NET].hasSeen = 1;
            comm->channels[channelId].peers[peer]->recv[NCCL_CONN_IDX_P2P_NET].p2pOnly = 1;
            // comm->connectRecv[peer+comm->nRanks*NCCL_CONN_IDX_P2P_NET] |= (1UL<<channelId);
            comm->connectRecv[peer + comm->nRanks * NCCL_CONN_IDX_P2P_NET].masks[channelId / 64] |=
              (1UL << (channelId % 64));
            ncclGroupCommPreconnect(comm);
          }
        }
      }
        // A direct CE task may switch to the P2P-NET connector at plan time for
        // large messages. Keep that connector's masks uncapped while the CE
        // connector itself stays within its per-peer resource limit.
        if (comm->p2pNet && connIndex == NCCL_CONN_IDX_P2P_CE) {
          for (int c = nParts; c < comm->p2pnChannelsPerPeer; c++) {
            int channelId = ncclP2pChannelForPart(comm->p2pnChannels, base, c, comm->p2pnChannelsPerPeer, comm->nNodes,
                                                  comm->p2pChannelShiftSize);
            struct ncclConnector* netConn = isSendNotRecv ?
                                              &comm->channels[channelId].peers[peer]->send[NCCL_CONN_IDX_P2P_NET] :
                                              &comm->channels[channelId].peers[peer]->recv[NCCL_CONN_IDX_P2P_NET];
            if (netConn->hasSeen == 0) {
              netConn->hasSeen = 1;
              netConn->p2pOnly = 1;
              struct channelMasks* masks = isSendNotRecv ?
                                             &comm->connectSend[peer + comm->nRanks * NCCL_CONN_IDX_P2P_NET] :
                                             &comm->connectRecv[peer + comm->nRanks * NCCL_CONN_IDX_P2P_NET];
              masks->masks[channelId / 64] |= (1UL << (channelId % 64));
              ncclGroupCommPreconnect(comm);
            }
          }
        }
    }
    rcclP2pPreconnectWideTile(comm, p2p, peer, isSendNotRecv, connIndex);
  }
  ncclProfilerStopP2pApiEvent();
  return ncclSuccess;
}

// True when a user config sets only the observational userProfilerTag (nothing scheduling-
// significant): no resource cap or algorithm selection (ncclCollConfigNeedAggIsolate), no CGA
// cluster size, and no per-call CTAPolicy override. CTAPolicy is resolved in place before this
// runs, so it is compared against the comm default (commCTAPolicy).
static bool collConfigIsProfilerTagOnly(const ncclCollConfig_t* config, int commCTAPolicy) {
  if (config->size == 0) return false; // no user config at all (not profiler-tag-only)
  if (ncclCollConfigNeedAggIsolate(config)) return false;
  if (config->cgaClusterSize != NCCL_CONFIG_UNDEF_INT) return false;
  if (config->CTAPolicy != commCTAPolicy) return false;
  return true;
}

// What a collective call does before its CollApi event: join the group, record the capturing graph,
// and open the GroupApi event that the CollApi event hangs off.
static ncclResult_t collApiPrologue(struct ncclComm* comm, struct ncclInfo* info, bool* isGraphCaptured) {
  // Must be in thread local group before tasks can be alloc'd in `comm->memScoped`.
  ncclGroupCommJoin(comm, ncclGroupTaskTypeCollective);
  // Set capturing graph. Called here so that profiler can emit a group API event with this information
  NCCLCHECK(ncclPlannerSetCapturingGraph(comm, info));
  *isGraphCaptured = ncclCudaGraphValid(comm->planner.capturingGraph);
  NCCLCHECK(ncclProfilerStartGroupApiEvent(info, *isGraphCaptured));
  NCCLCHECK(ncclProfilerRecordGroupApiEventState(ncclProfilerGroupStartApiStop));
  return ncclSuccess;
}

// Stops the call's CollApi event when the scope exits, error returns included. One left open would
// be taken, by a plugin tracking the open CollApi event, as the parent of the thread's next Send/Recv.
struct ncclCollApiEventScope {
  bool active;
  explicit ncclCollApiEventScope(bool started = false) : active(started) {}
  ~ncclCollApiEventScope() {
    if (active) ncclProfilerStopCollApiEvent();
  }
  ncclCollApiEventScope(const ncclCollApiEventScope&) = delete;
  ncclCollApiEventScope& operator=(const ncclCollApiEventScope&) = delete;
};

static ncclResult_t collTaskAppend(struct ncclComm* comm, struct ncclInfo* info, struct ncclDevRedOpFull opDev) {
  struct ncclKernelPlanner* planner = &comm->planner;

  bool isGraphCaptured;
  NCCLCHECK(collApiPrologue(comm, info, &isGraphCaptured));
  NCCLCHECK(ncclProfilerStartCollApiEvent(info, isGraphCaptured));
  ncclCollApiEventScope collApiEvent{true};
  if (isGraphCaptured && info->comm->config.graphUsageMode == 0) {
    INFO(NCCL_COLL | NCCL_ENV,
         "Comm config graphUsageMode is set to %d but the user is capturing graphs on the stream. Violating "
         "graphUsageMode semantics can lead to hangs!",
         info->comm->config.graphUsageMode);
  }

  // Plain broadcasts (no user config) use the batched-broadcast (AllGatherV) optimization. A config
  // that sets only the observational profiler tag is schedule-neutral, so admit it too and carry the
  // profiler tag through; a config with any resource/algorithm/CTA override still falls to the
  // regular path.
  if (info->coll == ncclFuncBroadcast && ncclParamAllgathervEnable() && !comm->ccEnable &&
      (info->collConfig.size == 0 /* no user config passed */ ||
       collConfigIsProfilerTagOnly(&info->collConfig, comm->config.CTAPolicy))) {
    // Must be in thread local group before tasks can be alloc'd in `comm->memScoped`.
    struct ncclTaskBcast* t =
      ncclMemoryPoolAlloc<struct ncclTaskBcast>(&comm->memPool_ncclTaskBcast, &comm->memPermanent);
    t->func = ncclFuncAllGatherV;
    t->sendbuff = info->sendbuff;
    t->recvbuff = info->recvbuff;
    t->count = info->count * ncclTypeSize(info->datatype);
    t->datatype = ncclInt8;
    t->root = info->root;
    // 0 for a plain broadcast; the user value for a profiler-tag-only ncclBroadcastConfig.
    t->profilerTag = info->collConfig.userProfilerTag;
    t->eActivationMask = ncclProfilerApiState.eActivationMask;
    t->groupApiEventHandle = ncclProfilerApiState.groupApiEventHandle;
    t->collApiEventHandle = ncclProfilerApiState.collApiEventHandle;

    // update bcast min/max peer
    planner->bcast_info.minBcastPeer = std::min(planner->bcast_info.minBcastPeer, info->root);
    planner->bcast_info.maxBcastPeer = std::max(planner->bcast_info.maxBcastPeer, info->root);
    if (ncclIntruQueueEmpty(&planner->peers[info->root].bcastQueue)) {
      planner->bcast_info.BcastPeers += 1;
    }

    // enqueue to peer's bcast queue instead of collSorter
    ncclIntruQueueEnqueue(&planner->peers[info->root].bcastQueue, t);
    planner->nTasksBcast += 1;
    comm->opCount++;
  } else {
    struct ncclTaskColl* t = ncclMemoryPoolAlloc<struct ncclTaskColl>(&comm->memPool_ncclTaskColl, &comm->memPermanent);
    // RCCL: ncclMemoryPoolAlloc does not zero-initialize; default to 0 so
    // scheduleCollTasksToPlan overwrites with the correct value and the inspector plugin
    // never sees garbage in eDescr->coll.nChannels.
    t->nChannels = 0;
    t->func = info->coll;
    t->sendbuff = info->sendbuff;
    t->recvbuff = info->recvbuff;
    t->count = info->count;
    t->root = info->root;
    t->datatype = info->datatype;
    // A per-call CTAPolicy that resolves to something other than the comm default must also be
    // isolated from aggregation. It is resolved in place, so compare against the comm policy
    // rather than the UNDEF sentinel the other per-call options use.
    t->aggIsolate =
      ncclCollConfigNeedAggIsolate(&info->collConfig) || info->collConfig.CTAPolicy != comm->config.CTAPolicy;
    // Resolve the config options (env > per-call > comm) here at task-append:
    // info->collConfig holds the raw per-call values.
    NCCL_CONFIG_SET(t, minCTAs, ncclParamMinCTAs(), info->collConfig.minCTAs, comm->config.minCTAs, 1, MAXCHANNELS);
    NCCL_CONFIG_SET(t, maxCTAs, ncclParamMaxCTAs(),
                    (std::min(info->collConfig.maxCTAs, comm->config.maxCTAs)) /* clamp config's maxCTAs by comm's */,
                    comm->config.maxCTAs, 1, MAXCHANNELS);
    if (t->minCTAs > t->maxCTAs) {
      INFO(NCCL_COLL, "Task minCTAs(%d) is larger than maxCTAs(%d), reset task minCTAs to 1", t->minCTAs, t->maxCTAs);
      t->minCTAs = 1;
    }
    NCCL_CONFIG_SET(t, nvlsCTAs, ncclParamNvlsChannels(), info->collConfig.nvlsCTAs, comm->config.nvlsCTAs, 1,
                    MAXCHANNELS);
    NCCL_CONFIG_SET(t, cgaClusterSize, ncclParamCGAClusterSize(), info->collConfig.cgaClusterSize,
                    comm->config.cgaClusterSize, 0, NCCL_MAX_CGA_CLUSTER_SIZE);
    NCCLCHECK(ncclCollConfigGetAlgMask(&info->collConfig, info->coll, &t->algMask));
    t->CTAPolicy = info->collConfig.CTAPolicy;
    t->forceAlgSelection = info->collConfig.forceAlgSelection;
    t->profilerTag = info->collConfig.userProfilerTag;
    t->launchCompletionEvent = ncclCollConfigGetLaunchCompletionEvent(&info->collConfig);

#ifdef ENABLE_ROCSHMEM
    if (t->func == ncclFuncAlltoAllvGda && info->sizes != nullptr) {
      size_t nSizes = 4 * comm->nRanks;
      CUDACHECK(hipMallocManaged((void**)&t->sizes, nSizes * sizeof(size_t)));
      ncclCommPushCudaFree(comm, t->sizes);
      memcpy(t->sizes, info->sizes, nSizes * sizeof(size_t));
    }
#endif

    size_t elementSize = ncclTypeSize(t->datatype);
    if (t->func == ncclFuncAllGather || t->func == ncclFuncBroadcast || t->func == ncclFuncAlltoAll ||
        t->func == ncclFuncAlltoAllPivot || t->func == ncclFuncAlltoAllGda || t->func == ncclFuncAlltoAllvGda) {
      t->count *= elementSize;
      t->datatype = ncclInt8;
      elementSize = 1;
    }
    t->trafficBytes = t->count * elementSize * ncclFuncTrafficPerByte(t->func, comm->nRanks);
    t->opHost = info->op;
    t->opDev = opDev; // C++ struct assignment
    t->chunkSteps = info->chunkSteps;
    t->sliceSteps = info->sliceSteps;
    t->eActivationMask = ncclProfilerApiState.eActivationMask;
    t->groupApiEventHandle = ncclProfilerApiState.groupApiEventHandle;
    t->collApiEventHandle = ncclProfilerApiState.collApiEventHandle;
    t->opCount = comm->opCount;
    t->acc = info->acc;
    // Honor rcclSelectAllReduce / rcclSelectAllGather / rcclSelectReduceScatter:
    // collTaskAppend is used for both RCCL_SYMMETRIC and ring/tree. Without this,
    // ncclMakeSymmetricTaskList would still extract -R 2 after the selector
    // withdrew symk (NCCL_ALGO, or AllReduce/AllGather size windows).
    t->symkExtract = RCCL_SYMK_EXTRACT_NONE;
    if (info->decisionValid) {
      t->symkExtract = RCCL_SYMK_EXTRACT_DENY;
      if (info->decision.algo == RCCL_SYMMETRIC) {
        t->symkExtract = info->decision.symkTdmOnly ? RCCL_SYMK_EXTRACT_ALLOW_TDM_ONLY : RCCL_SYMK_EXTRACT_ALLOW;
      }
    }

    planner->nTasksColl += 1;
    ncclTaskCollSorterInsert(&planner->collSorter, t, t->trafficBytes);
  }
  return ncclSuccess;
}

struct ncclCeInitAsyncJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
};

static void ncclCeInitAsyncJobFree(void* _job) {
  delete (struct ncclCeInitAsyncJob*)_job;
}

static ncclResult_t ncclCeInitJob(struct ncclAsyncJob* job_) {
  struct ncclCeInitAsyncJob* job = (struct ncclCeInitAsyncJob*)job_;
  ncclResult_t ret = ncclSuccess;

  CUDACHECKGOTO(cudaSetDevice(job->comm->cudaDev), ret, fail);
  NCCLCHECKGOTO(ncclCeInit(job->comm), ret, fail);

exit:
  return ret;
fail:
  job->comm->ceColl.initialized = false;
  goto exit;
}

static ncclResult_t ceCollTaskAppend(struct ncclComm* comm, struct ncclInfo* info, struct ncclDevrWindow* sendWin,
                                     struct ncclDevrWindow* recvWin,
                                     void* ddaRecvBase, // non-null -> DDA path: local scratch buffer
                                     void** ddaPeerBasesHost, // host [nRanks] peer scratch bases (DDA path)
                                     struct ncclDevRedOpFull opDev) {
  ncclResult_t ret = ncclSuccess;
  struct ncclKernelPlanner* planner = &comm->planner;
  struct ncclCeInitAsyncJob* ceInitJob = nullptr;
  struct ncclCeInitTask* ceTask = nullptr;
  bool isGraphCaptured = false;
  struct ncclTaskColl* t = nullptr;
  size_t elementSize;

  // CE init is triggered in taskAppend() before this function is called,
  // covering all CE-capable collectives including AllReduce (when user buffers
  // are symmetrically registered via ncclMemAlloc / -R 2).
  // Check if CE needs initialization
  if (ncclParamEnqueueRearchEnable()) {
    if (!comm->ceColl.initialized) {
      NEW_NOTHROW_GOTO(ceInitJob, ncclCeInitAsyncJob, ret, fail);
      ceInitJob->comm = comm;
      ret = ncclMgmtTaskEnqueue((struct ncclAsyncJob*)ceInitJob, ncclCeInitJob, ncclCeInitAsyncJobFree, comm);
      ceInitJob = nullptr; // ncclMgmtTaskEnqueue owns the job: it enqueues it on success and frees it on failure
      NCCLCHECKGOTO(ret, ret, fail);
      comm->ceColl.initialized = true;
    }
  } else if (!comm->ceColl.initialized) {
    NCCLCHECKGOTO(ncclCalloc(&ceTask, 1), ret, fail);
    ceTask->comm = comm;
    ncclIntruQueueEnqueue(&comm->ceInitTaskQueue, ceTask);
    ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister);
    comm->ceColl.initialized = true;
    ceTask = nullptr; // ceTask is now owned by the ceInitTaskQueue
  }
  // Staging setup is collective: at launch it deadlocks when one thread drives several ranks (rccl-tests -g N).
  if (ncclCeCollNeedsStaging(info->coll) && comm->ceColl.ceARTmpBuf == nullptr) {
    comm->ceColl.stagingPending = true;
    ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister);
  }

  NCCLCHECK(collApiPrologue(comm, info, &isGraphCaptured));
  // Stopped by hand below, not by an ncclCollApiEventScope: the gotos above jump past this point to
  // fail. Nothing between the start and the stop can return early.
  NCCLCHECK(ncclProfilerStartCollApiEvent(info, isGraphCaptured));
  if (isGraphCaptured && info->comm->config.graphUsageMode == 0) {
    INFO(NCCL_COLL | NCCL_ENV,
         "Comm config graphUsageMode is set to %d but the user is capturing graphs on the stream. Violating "
         "graphUsageMode semantics can lead to hangs!",
         info->comm->config.graphUsageMode);
  }

  t = ncclMemoryPoolAlloc<struct ncclTaskColl>(&comm->memPool_ncclTaskColl, &comm->memPermanent);

  t->func = info->coll;
  t->sendbuff = info->sendbuff;
  t->recvbuff = ddaRecvBase != nullptr ? ddaRecvBase : info->recvbuff;
  t->useDda = ddaRecvBase != nullptr;
  t->ceAllReduceFastPath = false;
  t->ddaPeerBases = ddaPeerBasesHost;
  // DDA path stages results in scratch (t->recvbuff); remember the real user
  // recvbuff. The copy-back size is collective-specific and computed at the copy
  // site (ncclLaunchCeColl).
  t->ddaUserRecvBuff = ddaRecvBase != nullptr ? info->recvbuff : nullptr;
  t->ddaCopyBackBytes = 0;
  t->count = info->count;
  t->root = info->root;
  t->datatype = info->datatype;
  elementSize = ncclTypeSize(t->datatype);
  if (t->func == ncclFuncAllGather || t->func == ncclFuncBroadcast) {
    t->count *= elementSize;
    t->datatype = ncclInt8;
    elementSize = 1;
  }
  t->trafficBytes = t->count * elementSize * ncclFuncTrafficPerByte(t->func, comm->nRanks);
  t->opHost = info->op;
  t->opDev = opDev; // C++ struct assignment
  t->chunkSteps = info->chunkSteps;
  t->sliceSteps = info->sliceSteps;
  t->profilerTag = info->collConfig.userProfilerTag;
  t->launchCompletionEvent = ncclCollConfigGetLaunchCompletionEvent(&info->collConfig);
  t->eActivationMask = ncclProfilerCurrentEventMask();
  t->groupApiEventHandle = ncclProfilerApiState.groupApiEventHandle;
  t->collApiEventHandle = ncclProfilerApiState.collApiEventHandle;
  t->sendWin = sendWin;
  t->recvWin = recvWin;
  t->sizes = nullptr;
  if (t->func == ncclFuncAlltoAllv && info->sizes != nullptr) {
    size_t nSizes = 4 * comm->nRanks * comm->nRanks;
    t->sizes = ncclMemoryStackAlloc<size_t>(&comm->memScoped, nSizes);
    memcpy(t->sizes, info->sizes, nSizes * sizeof(size_t));
    for (int r = 0; r < comm->nRanks; r++) t->trafficBytes += t->sizes[comm->rank * 4 * comm->nRanks + r];
  }
  ncclIntruQueueEnqueue(&planner->collCeTaskQueue, t);
  ncclProfilerStopCollApiEvent();

exit:
  return ret;
fail:
  if (ceInitJob) ncclCeInitAsyncJobFree(ceInitJob);
  free(ceTask);
  goto exit;
}

// Shared by rmaTaskAppend and rawTaskAppend so both paths accept and reject the same WaitSignal arguments.
static ncclResult_t validateWaitSignalDescs(struct ncclComm* comm, struct ncclInfo* info) {
  if (info->nDesc <= 0 || info->signalDescs == NULL) {
    WARN("ncclWaitSignal: invalid arguments");
    return ncclInvalidArgument;
  }
  for (int i = 0; i < info->nDesc; i++) {
    if (info->signalDescs[i].opCnt <= 0) {
      WARN("ncclWaitSignal: descriptor %d has invalid opCnt %d", i, info->signalDescs[i].opCnt);
      return ncclInvalidArgument;
    }
    if (info->signalDescs[i].sigIdx < 0 || info->signalDescs[i].sigIdx >= comm->config.numRmaSig) {
      WARN("ncclWaitSignal: descriptor %d has invalid sigIdx %d (must be in [0, %d))", i, info->signalDescs[i].sigIdx,
           comm->config.numRmaSig);
      return ncclInvalidArgument;
    }
    if (info->signalDescs[i].ctx < 0 || info->signalDescs[i].ctx >= comm->config.numRmaCtx) {
      WARN("ncclWaitSignal: descriptor %d has invalid context %d (must be in [0, %d))", i, info->signalDescs[i].ctx,
           comm->config.numRmaCtx);
      return ncclInvalidArgument;
    }
    // peer indexes signalsHost via ncclRmaSignalSlot(nRanks, sigIdx, peer). ArgsCheck never
    // sees these descriptors (ncclWaitSignal passes root = 0).
    if (info->signalDescs[i].peer < 0 || info->signalDescs[i].peer >= comm->nRanks) {
      WARN("ncclWaitSignal: descriptor %d has invalid peer %d (must be in [0, %d))", i, info->signalDescs[i].peer,
           comm->nRanks);
      return ncclInvalidArgument;
    }
  }
  return ncclSuccess;
}

static ncclResult_t rmaTaskAppend(struct ncclComm* comm, struct ncclInfo* info) {
  struct ncclKernelPlanner* planner = &comm->planner;

  void const* srcBuff = info->sendbuff;

  if (!comm->hostRmaSupport) {
    WARN("One sided RMA: host RMA is not supported in this communicator.");
    return ncclInvalidArgument;
  }

#if !defined(__HIP_PLATFORM_AMD__)
  int driverVersion;
  NCCLCHECK(ncclCudaDriverVersion(&driverVersion));
  if (driverVersion < 12050) {
    WARN("One-sided RMA requires CUDA driver 12.5 or later (found %d.%d).", driverVersion / 1000,
         (driverVersion % 1000) / 10);
    return ncclInvalidUsage;
  }
#endif

  // Check if context is valid: 0 <= ctx < numRmaCtx.
  // (For WaitSignal the per-descriptor ctx is validated below; info->ctx is 0 there.)
  if (info->ctx < 0 || info->ctx >= comm->config.numRmaCtx) {
    WARN("Context %d is invalid (must be in [0, %d))", info->ctx, comm->config.numRmaCtx);
    return ncclInvalidArgument;
  }

  // Check if signal index is valid
  if (info->sigIdx < 0 || info->sigIdx >= comm->config.numRmaSig) {
    WARN("Signal index %d is invalid (must be in [0, %d))", info->sigIdx, comm->config.numRmaSig);
    return ncclInvalidArgument;
  }

  // Check if flags is valid
  if (info->flags != 0) {
    WARN("Flags %u is invalid (must be 0)", info->flags);
    return ncclInvalidArgument;
  }

  // Initialize window pointers - only needed for Put and Signal
  struct ncclDevrWindow* peerWinHost = NULL;
  struct ncclDevrWindow* srcWinHost = NULL;
  size_t srcWinOffset = 0;

  if (info->coll == ncclFuncPutSignal) {
    // Validate peer window with detailed debugging
    if (info->peerWin == NULL) {
      WARN("ncclPutSignal: peerWin is NULL");
      return ncclInvalidArgument;
    }

    struct ncclWindow_vidmem* peerWinDevHost = NULL;
    NCCLCHECK(ncclShadowPoolToHost(&comm->devrState.shadows, info->peerWin, &peerWinDevHost));
    peerWinHost = (struct ncclDevrWindow*)peerWinDevHost->winHost;
    if (!ncclDevrWinRegEnabled(peerWinHost->winFlags, ncclDevrRegisterRma)) {
      WARN("ncclPutSignal requires a window registered for RMA");
      return ncclInvalidArgument;
    }

    // Validate source buffer and window
    if (srcBuff == NULL) {
      WARN("ncclPutSignal: srcBuff is NULL");
      return ncclInvalidArgument;
    }
    if (info->peerWinOffset >= peerWinHost->size) {
      WARN("ncclPutSignal: peerWinOffset %zu is greater than peerWin size %zu", info->peerWinOffset, peerWinHost->size);
      return ncclInvalidArgument;
    }

    // RCCL: Source buffer must be inside a registered window. The winFlags
    // symmetric hint is enforced only on the sym VMM path (user contract:
    // offsets symmetric across ranks); IPC and proxy do not require the flag.
    NCCLCHECK(ncclDevrFindWindow(comm, srcBuff, &srcWinHost));
    if (srcWinHost == NULL) {
      WARN("ncclPutSignal: srcBuff is not inside a registered ncclWindow");
      return ncclInvalidArgument;
    }
    if (comm->symmetricSupport && !(srcWinHost->winFlags & NCCL_WIN_COLL_SYMMETRIC)) {
      WARN("ncclPutSignal: srcWinHost is not in a valid symmetric window");
      return ncclInvalidArgument;
    }
    if (!ncclDevrWinRegEnabled(srcWinHost->winFlags, ncclDevrRegisterRma)) {
      WARN("ncclPutSignal requires a window registered for RMA");
      return ncclInvalidArgument;
    }
    srcWinOffset = (char*)srcBuff - (char*)srcWinHost->userPtr;

    // Relevant for symmetric window only
    bool isMultiSegment = (comm->symmetricSupport) &&
                          (ncclDevrWindowIsMultiSegment(srcWinHost) || ncclDevrWindowIsMultiSegment(peerWinHost));
    bool hasSysmemSegment = (comm->symmetricSupport) &&
                            (ncclDevrWindowHasSysmemSegment(srcWinHost) || ncclDevrWindowHasSysmemSegment(peerWinHost));

    if (isMultiSegment) {
      WARN("ncclPutSignal currently does not support VAs backed by multiple physical cuMem segments");
      return ncclInvalidArgument;
    }
    if (hasSysmemSegment) {
      WARN("ncclPutSignal currently does not support VAs with host-backed cuMem segments");
      return ncclInvalidArgument;
    }
  } else if (info->coll == ncclFuncSignal) {
    // Check if count is valid
    if (info->count != 0) {
      WARN("ncclSignal: count must be 0");
      return ncclInvalidArgument;
    }
  } else if (info->coll == ncclFuncWaitSignal) {
    NCCLCHECK(validateWaitSignalDescs(comm, info));
  }

  // ncclSignal / ncclWaitSignal take no window, so they cannot trigger the collective RMA init that
  // runs at the first window registration. Initializing here for a subset of ranks would deadlock,
  // so instead require the user to register a symmetric window first or opt into eager init.
  if ((info->coll == ncclFuncSignal || info->coll == ncclFuncWaitSignal) && !ncclRmaInitialized(comm)) {
    WARN("ncclSignal/ncclWaitSignal called before RMA is initialized. Register a symmetric window "
         "first, or set NCCL_RMA_EAGER_INIT=1 to initialize RMA at communicator creation.");
    return ncclInvalidUsage;
  }

  // Must be in thread local group before tasks can be alloc'd in `comm->memScoped`.
  ncclGroupCommJoin(info->comm, ncclGroupTaskTypeCollective);
  NCCLCHECK(ncclPlannerSetCapturingGraph(comm, info));

  // Handle WaitSignal separately
  if (info->coll == ncclFuncWaitSignal) {
    // A single ncclWaitSignal may span multiple contexts (ctx is per-descriptor).
    // Group descriptors by ctx and emit one task per distinct ctx, filed into that
    // ctx's queue. numRmaCtx is small, so a numRmaCtx x nDesc scan is fine; every
    // descriptor ctx is already validated to be in [0, numRmaCtx) above.
    for (int c = 0; c < comm->config.numRmaCtx; c++) {
      // Count descriptors targeting context c.
      int nForCtx = 0;
      for (int i = 0; i < info->nDesc; i++) {
        if (info->signalDescs[i].ctx == c) nForCtx++;
      }
      if (nForCtx == 0) continue;

      struct ncclTaskRma* t = ncclMemoryPoolAlloc<struct ncclTaskRma>(&comm->memPool_ncclTaskRma, &comm->memPermanent);

      t->func = ncclFuncWaitSignal;
      t->ctx = c;
      t->count = 0;
      t->bytes = 0;
      t->srcBuff = NULL;
      t->srcWinOffset = 0;
      t->srcWinHost = NULL;
      t->peer = 0;
      t->peerWinOffset = 0;
      t->peerWinHost = NULL;
      t->signalMode = NCCL_SIGNAL;
      t->signalIdx = 0;

      // Convert the descriptors targeting ctx c into peers, nsignals and signalIdxs arrays.
      t->npeers = nForCtx;
      t->peers = ncclMemoryStackAlloc<int>(&comm->memScoped, nForCtx);
      t->nsignals = ncclMemoryStackAlloc<int>(&comm->memScoped, nForCtx);
      t->signalIdxs = ncclMemoryStackAlloc<int>(&comm->memScoped, nForCtx);

      int k = 0;
      for (int i = 0; i < info->nDesc; i++) {
        if (info->signalDescs[i].ctx != c) continue;
        t->peers[k] = info->signalDescs[i].peer;
        t->nsignals[k] = info->signalDescs[i].opCnt;
        t->signalIdxs[k] = info->signalDescs[i].sigIdx;
        k++;
      }

      t->eActivationMask = ncclProfilerCurrentEventMask();
      planner->nTasksRma++;
      ncclIntruQueueEnqueue(&planner->rmaTaskQueues[t->ctx], t);
    }

  } else if (info->coll == ncclFuncPutSignal || info->coll == ncclFuncSignal) {
    // Calculate total bytes for the operation
    size_t totalBytes = info->count * ncclTypeSize(info->datatype);

    // Define 1GB chunk size for splitting large put operations
    const size_t chunkSize = 1ULL << 30; // 1GB = 1073741824 bytes

    // Determine if we need to split the operation
    int numChunks = 1;
    if (info->coll == ncclFuncPutSignal && totalBytes > chunkSize) {
      numChunks = (totalBytes + chunkSize - 1) / chunkSize;
    }

    // Create tasks for each chunk
    for (int chunkIdx = 0; chunkIdx < numChunks; chunkIdx++) {
      struct ncclTaskRma* t = ncclMemoryPoolAlloc<struct ncclTaskRma>(&comm->memPool_ncclTaskRma, &comm->memPermanent);

      // Calculate chunk-specific size and offsets
      size_t chunkBytes = (chunkIdx == numChunks - 1) ? (totalBytes - chunkIdx * chunkSize) : chunkSize;

      size_t chunkOffset = chunkIdx * chunkSize;

      t->func = info->coll;
      t->srcBuff = (const char*)srcBuff + chunkOffset;
      t->srcWinOffset = srcWinOffset + chunkOffset;
      t->srcWinHost = srcWinHost;
      t->count = chunkBytes / ncclTypeSize(info->datatype);
      t->datatype = info->datatype;
      t->bytes = chunkBytes;
      t->ctx = info->ctx;
      t->signalIdx = info->sigIdx;
      t->peer = info->root;
      t->peerWinOffset = info->peerWinOffset + chunkOffset;
      t->peerWinHost = peerWinHost;

      // Signal handling: only the last chunk gets the signal
      bool isLastChunk = (chunkIdx == numChunks - 1);
      if (isLastChunk) {
        t->signalMode = NCCL_SIGNAL;
      } else {
        // Earlier chunks: no signal
        t->signalMode = NCCL_SIGNAL_NONE;
      }
      t->peers = NULL;
      t->nsignals = NULL;
      t->signalIdxs = NULL;
      t->npeers = 0;

      t->eActivationMask = ncclProfilerCurrentEventMask();

      planner->nTasksRma++;
      // Enqueue the task into the appropriate context queue
      ncclIntruQueueEnqueue(&planner->rmaTaskQueues[t->ctx], t);
    }
  }

  return ncclSuccess;
}

RCCL_PARAM(ForceCe, "FORCE_CE", 1);
// TODO(raw task): move this raw task capture implementation into raw_task.cc
// once the remaining enqueue-local profiler and red-op dependencies are split.
static ncclResult_t rawTaskAppend(struct ncclComm* comm, struct ncclInfo* info) {
  struct ncclRawTaskQueue* rtq = &comm->rawTaskQueue;
  struct ncclRawTask* t;

  if (info->coll == ncclFuncSend || info->coll == ncclFuncRecv) {
    t = ncclMemoryPoolAlloc<struct ncclRawTask>(&comm->memPool_ncclRawTask, &comm->memPermanent);
    t->kind = ncclTaskKindSendRecv;
    t->sendRecv.func = info->coll;
    t->sendRecv.collAPI = info->coll;
    t->sendRecv.buff = info->recvbuff;
    t->sendRecv.count = info->count;
    t->sendRecv.datatype = info->datatype;
    t->sendRecv.peer = info->root;
    t->sendRecv.bytes = info->count * ncclTypeSize(info->datatype);
    t->sendRecv.stream = info->stream;
    t->sendRecv.launchCompletionEvent = nullptr;
    t->sendRecv.maxCTAs = MAXCHANNELS;
    t->sendRecv.collOpCount = 0;
    ncclIntruQueueEnqueue(&rtq->genericQueue, t);
  } else if (info->coll == ncclFuncPutSignal || info->coll == ncclFuncSignal) {
    if (info->ctx < 0 || info->ctx >= comm->config.numRmaCtx) {
      WARN("ncclPutSignal/ncclSignal: invalid context %d (must be in [0, %d))", info->ctx, comm->config.numRmaCtx);
      return ncclInvalidArgument;
    }
    t = ncclMemoryPoolAlloc<struct ncclRawTask>(&comm->memPool_ncclRawTask, &comm->memPermanent);
    t->kind = ncclTaskKindRma;
    t->rma.func = info->coll;
    if (info->coll == ncclFuncPutSignal) {
      struct ncclRawTaskPutSignal* put = &t->rma.rmaOp.putSignal;
      put->localbuff = info->sendbuff;
      put->count = info->count;
      put->datatype = info->datatype;
      put->peer = info->root;
      put->peerWin = info->peerWin;
      put->peerWinOffset = info->peerWinOffset;
      put->sigIdx = info->sigIdx;
      put->ctx = info->ctx;
      put->flags = info->flags;
      put->stream = info->stream;
    } else {
      if (info->count != 0) {
        WARN("ncclSignal: count must be 0");
        return ncclInvalidArgument;
      }
      struct ncclRawTaskSignal* sig = &t->rma.rmaOp.signal;
      sig->peer = info->root;
      sig->sigIdx = info->sigIdx;
      sig->ctx = info->ctx;
      sig->flags = info->flags;
      sig->stream = info->stream;
    }
    ncclIntruQueueEnqueue(&rtq->genericQueue, t);
  } else if (info->coll == ncclFuncWaitSignal) {
    NCCLCHECK(validateWaitSignalDescs(comm, info));
    t = ncclMemoryPoolAlloc<struct ncclRawTask>(&comm->memPool_ncclRawTask, &comm->memPermanent);
    t->kind = ncclTaskKindRma;
    t->rma.func = ncclFuncWaitSignal;
    t->rma.rmaOp.waitSignal.nDesc = info->nDesc;
    t->rma.rmaOp.waitSignal.signalDescs = ncclMemoryStackAlloc<ncclWaitSignalDesc_t>(&comm->memScoped, info->nDesc);
    memcpy(t->rma.rmaOp.waitSignal.signalDescs, info->signalDescs, info->nDesc * sizeof(ncclWaitSignalDesc_t));
    t->rma.rmaOp.waitSignal.stream = info->stream;
    ncclIntruQueueEnqueue(&rtq->genericQueue, t);
  } else {
    struct ncclDevRedOpFull opDev;

    if (info->count == 0) return ncclSuccess;

    // Validate any per-call algorithm selection up front.
    rcclTuningMask algMask{};
    NCCLCHECK(ncclCollConfigGetAlgMask(&info->collConfig, info->coll, &algMask));

    // Reductions in FP8 require sm90+.
    if (info->datatype == ncclFloat8e4m3 || info->datatype == ncclFloat8e5m2) {
      if (comm->minCompCap < 90 &&
          (info->coll == ncclFuncReduce || info->coll == ncclFuncReduceScatter || info->coll == ncclFuncAllReduce)) {
        WARN("FP8 reduction support begins with sm90 capable devices.");
        return ncclInvalidArgument;
      }
    }

    NCCLCHECK(hostToDevRedOp(&opDev, info->op, info->datatype, comm));
    if (comm->nRanks == 1) {
      NCCLCHECK(ncclLaunchOneRank(info->recvbuff, info->sendbuff, info->count, opDev, info->datatype, info->stream,
                                  ncclCollConfigGetLaunchCompletionEvent(&info->collConfig), info->acc));
      return ncclSuccess;
    }
    t = ncclMemoryPoolAlloc<struct ncclRawTask>(&comm->memPool_ncclRawTask, &comm->memPermanent);
    t->kind = ncclTaskKindColl;
    t->coll.func = info->coll;
    t->coll.sendbuff = info->sendbuff;
    t->coll.recvbuff = info->recvbuff;
    t->coll.count = info->count;
    t->coll.root = info->root;
    t->coll.datatype = info->datatype;
    t->coll.opHost = info->op;
    t->coll.opDev = opDev;
    t->coll.stream = info->stream;
    t->coll.collConfig = info->collConfig;
    t->coll.acc = info->acc;
    t->coll.opCount = comm->opCount;
    if (info->coll == ncclFuncBroadcast) {
      ncclIntruQueueEnqueue(&rtq->bcastQueue, t);
    } else {
      ncclIntruQueueEnqueue(&rtq->genericQueue, t);
    }
  }

  ncclGroupCommJoin(comm, ncclGroupTaskTypeRawTask);

  NCCLCHECK(ncclPlannerSetCapturingGraph(comm, info));

  return ncclSuccess;
}

static bool ncclInfoHasLaunchCompletionEvent(const struct ncclInfo* info) {
  // Only collective Config APIs accept a CollConfig; P2P and RMA APIs leave it empty.
  return info->count != 0 && ncclCollConfigGetLaunchCompletionEvent(&info->collConfig) != nullptr;
}

static void ncclRecordCollConfigLaunchCompletionEvent(struct ncclComm* comm) {
  // Multi-rank operations join through their task append function. Single-rank collectives
  // execute immediately, so join them here to retain the count until group validation.
  if (comm->nRanks == 1) {
    ncclGroupTaskType_t groupTaskType =
      ncclParamEnqueueRearchEnable() ? ncclGroupTaskTypeRawTask : ncclGroupTaskTypeCollective;
    ncclGroupCommJoin(comm, groupTaskType);
  }
  comm->planner.nCollConfigLaunchCompletionEvents += 1;
}

// Collectives that taskAppend lowers to per-peer Send/Recv tasks. Each still reports one CollApi
// event, and every P2pApi event started inside it belongs to that call: that nesting is the only
// link a profiler gets from those tasks back to the collective. Direct ReduceScatter is left out
// because its reduce phase is a regular collective that already reports the call.
static bool p2pFanoutReportsCollApi(const struct ncclInfo* info) {
  return info->coll == ncclFuncAlltoAll || (info->coll == ncclFuncAllGather && info->useDirect) ||
         info->coll == ncclFuncGather || info->coll == ncclFuncScatter;
}

// Converts `info` to a task and adds it to `comm->planner`. Single-rank collectives
// execute immediately and do not need a task.
static ncclResult_t taskAppend(struct ncclComm* comm, struct ncclInfo* info) {
  ncclFunc_t collAPI = info->coll;
  bool hasLaunchCompletionEvent = ncclInfoHasLaunchCompletionEvent(info);

  if (ncclParamEnqueueRearchEnable()) {
    NCCLCHECK(rawTaskAppend(comm, info));
  } else if (info->coll == ncclFuncSend || info->coll == ncclFuncRecv) {
    NCCLCHECK(p2pTaskAppend(comm, info, info->coll, collAPI, (void*)info->recvbuff, info->count, info->datatype,
                            info->root, true));
  } else if (info->coll == ncclFuncPutSignal || info->coll == ncclFuncSignal || info->coll == ncclFuncWaitSignal) {
    NCCLCHECK(rmaTaskAppend(comm, info));
  } else {
    // Empty collectives can be discarded.
    if (info->count == 0 && info->coll != ncclFuncAlltoAllv) return ncclSuccess;

    // Validate any per-call algorithm selection up front, before the single-rank early-out and
    // before AllToAll/Gather/Scatter lower to point-to-point tasks. Those paths never reach the
    // kernel selector, so without this an unsatisfiable selection (bad syntax, or a function with
    // no selectable algorithm) would be silently accepted despite forceAlgSelection. getAlgMask
    // rejects it when forceAlgSelection is set, else logs and falls back to automatic.
    rcclTuningMask algMask{};
    NCCLCHECK(ncclCollConfigGetAlgMask(&info->collConfig, info->coll, &algMask));

    if (info->datatype == ncclFloat8e4m3 || info->datatype == ncclFloat8e5m2) {
      if (comm->minCompCap < 90 && info->coll != ncclFuncAllGather && info->coll != ncclFuncBroadcast &&
          info->coll != ncclFuncAlltoAll && info->coll != ncclFuncAlltoAllv && info->coll != ncclFuncScatter &&
          info->coll != ncclFuncGather) {
        WARN("FP8 reduction support begins with sm90 capable devices.");
        return ncclInvalidArgument;
      }
    }

    // Copy reduction op state from op handle into info struct here since the
    // op handle may be destroyed before ncclGroupEnd().
    struct ncclDevRedOpFull opDev;
    NCCLCHECK(hostToDevRedOp(&opDev, info->op, info->datatype, comm));

    if (comm->nRanks == 1 && info->coll != ncclFuncAlltoAllv) {
      NCCLCHECK(ncclLaunchOneRank(info->recvbuff, info->sendbuff, info->count, opDev, info->datatype, info->stream,
                                  ncclCollConfigGetLaunchCompletionEvent(&info->collConfig), info->acc));
      if (hasLaunchCompletionEvent) ncclRecordCollConfigLaunchCompletionEvent(comm);
      return ncclSuccess;
    } else {
      struct ncclDevrWindow* sendWin;
      struct ncclDevrWindow* recvWin;
      ncclDevrFindWindow(comm, info->sendbuff, &sendWin);
      ncclDevrFindWindow(comm, info->recvbuff, &recvWin);

      bool hasSysmemSegment = ncclDevrWindowHasSysmemSegment(sendWin) || ncclDevrWindowHasSysmemSegment(recvWin);

      // CE collectives are not graph-capture-safe (hipMemcpyBatchAsync and the
      // cross-rank memop barrier deadlock on graph replay), so skip CE entirely
      // while the stream is capturing and fall through to the graph-safe
      // DDA/symmetric/kernel paths.
      bool ceCapturing, ceArGraphAllowed;
      if (info->decisionValid) {
        // Already computed by ncclAllReduce_impl(), ncclReduceScatter_impl(),
        // ncclAllGather_impl(), or ncclAlltoAll_impl() via rcclSelect*().
        ceCapturing = info->decision.ceCapturing;
        ceArGraphAllowed = info->decision.ceArGraphAllowed;
      } else {
        struct ncclCudaGraph ceGraph;
        NCCLCHECK(ncclCudaGetCapturingGraph(&ceGraph, info->stream, comm->config.graphUsageMode));
        ceCapturing = ncclCudaGraphValid(ceGraph);
        rcclCeAllReduceGraphLatchTick(comm, ceCapturing);
        ceArGraphAllowed = rcclCeArGraphSafe(comm);
      }

      // Size gate for CE AllReduce / ReduceScatter without symmetric memory registration:
      // the 2-shot window is rcclCeAr2ShotMax (arch table or RCCL_CE_AR_2SHOT_MAX_BYTES).
      bool ceAllReduceFits = false;
      bool ceReduceScatterFits = false;
      ncclSymRegType_t winRegType;
      NCCLCHECK(ncclGetSymRegType(sendWin, recvWin, &winRegType));
      bool ceAvailable =
        !ceCapturing && ncclCeAvailable(comm, info->coll, info->op, info->datatype, winRegType, sendWin, recvWin);
      // Hierarchical CE (sync feature) rides the same symmetric-window ceCollTaskAppend
      // path; keep it graph-capture-safe by gating on !ceCapturing like ceAvailable.
      bool hierCeAvailable = !ceCapturing && ncclHierCeAvailable(comm, info->coll, info->op, info->datatype, winRegType,
                                                                 sendWin, recvWin);

      // Trigger CE initialization on the first CE-capable collective.
      // This covers collectives whose user buffers ARE registered (AllGather,
      // AlltoAll, Scatter, Gather) as well as AllReduce, which may bypass the
      // ceCollTaskAppend path when user buffers are not symmetrically registered.
      // Without this trigger, CE AllReduce-only workloads would never initialize
      // the CE runtime (ceARTmpBuf stays NULL). Hierarchical CE is multi-node by
      // construction, so it needs the same trigger despite nNodes > 1. Keep
      // that arm behind the policy bit which actually selects hierarchical CE;
      // otherwise a default-policy collective initializes and registers CE
      // resources only to take the kernel path.
      // ReduceScatter is opt-in (RCCL_CE_REDUCESCATTER defaults to 0). The other
      // collectives in ncclCeImplemented() already initialize CE today.
      const bool ceInitForThisColl =
          info->coll != ncclFuncReduceScatter || rcclParamCeReduceScatter();
      if (ceInitForThisColl && !ceCapturing && ncclCeImplemented(info->coll, info->op, info->datatype) && comm->symmetricSupport &&
          (comm->nNodes == 1 ||
           (hierCeAvailable && (comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO))) &&
          comm->ceColl.baseUCSymReadyPtr == NULL &&
          ncclIntruQueueEmpty(&comm->ceInitTaskQueue)) {
        struct ncclCeInitTask* ceTask;
        NCCLCHECK(ncclCalloc(&ceTask, 1));
        ceTask->comm = comm;
        ncclIntruQueueEnqueue(&comm->ceInitTaskQueue, ceTask);
        ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister);
      }
      if (info->coll == ncclFuncAllReduce) {
        const bool ceAllReduceOpSupported =
          (info->op == ncclSum || info->op == ncclProd || info->op == ncclMin || info->op == ncclMax);
        // The CE kernels never read the bias buffer, so every CE AllReduce sub-path below
        // (registered-window ceAvailable path and the unregistered force-mode ceAllReduceFits
        // path) must be closed off when a bias buffer is present, or ncclAllReduceWithBias would
        // silently drop it. Checked once here rather than inside rcclUseCeAr2Shot(), since this
        // function no longer calls it for the AllReduce case.
        if (info->acc != nullptr || !ceArGraphAllowed || !ceAllReduceOpSupported ||
            (info->count % (size_t)comm->nRanks != 0) || !rcclCeAllReduceEnabled(comm)) {
          ceAvailable = false;
        } else if (ceAllReduceOpSupported) {
          // Unregistered 2-shot: computed via rcclCeArNonRegCap (safe before ncclCeInit);
          // returns 0 when disabled, NCCL_CE_AR_TMPBUF_DEFAULT_BYTES under ZERO policy
          // for placeholder arches (e.g. gfx950 ceNonRegMax[AR]=0).
          size_t totalBytes = info->count * ncclTypeSize(info->datatype);
          const size_t twoShotMax = rcclCeArNonRegCap(comm);
          const size_t twoShotMin = rcclCeAr2ShotMin(comm);
          if (!rcclWindowFits(totalBytes, twoShotMin, twoShotMax) ||
              !rcclForceCeAllReduceEnabled(comm) || !comm->symmetricSupport || comm->nNodes > 1 ||
              !ncclCeImplemented(info->coll, info->op, info->datatype) || !ncclDevrIsOneLsaTeam(comm)) {
            ceAllReduceFits = false;
          } else {
            ceAllReduceFits = true;
          }
        }
      }
      if (info->coll == ncclFuncReduceScatter) {
        const bool ceReduceScatterOpSupported =
          (info->op == ncclSum || info->op == ncclProd || info->op == ncclMin || info->op == ncclMax ||
           (info->op == ncclAvg && info->datatype == ncclBfloat16));
        if (!ceArGraphAllowed || !ceReduceScatterOpSupported || !rcclParamCeReduceScatter()) {
          ceAvailable = false;
        } else if (ceReduceScatterOpSupported) {
          // Unregistered CE ReduceScatter. Staging is always used and pipelined,
          // so there is no message-size cap and user-buffer registration is not
          // required. CTA_POLICY_ZERO + single-node symmetricSupport still apply.
          if (!(comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) || !comm->symmetricSupport ||
              comm->nNodes > 1) {
            ceReduceScatterFits = false;
          } else {
            ceReduceScatterFits = true;
          }
        }
      }

      // Append CE collective task if CE is supported and requested by user
      bool CeScratchAvailable =
        !ceCapturing && ncclCeScratchAvailable(comm, info->coll, info->op, info->datatype, winRegType);
      // Uncapped sym-window CE AllReduce (-R 2), without flipping whole comm to CE mode.
      // CE ReduceScatter always stages through ceARTmpBuf, so it does not use this path.
      bool ceArSymRegistered =
        (info->coll == ncclFuncAllReduce && rcclForceCeAllReduceEnabled(comm) && ceAvailable && !hasSysmemSegment);
      size_t recvBytes = (size_t)comm->nRanks * info->count * ncclTypeSize(info->datatype);
      // Sym-window CE AllGather (-R 2) above the symk/CE crossover. Mirrors
      // rcclSelectAllGather Branch #3 (ZERO || window) so ncclAllGatherConfig
      // and the selector agree. The selector's !symEligible guard prevents CE
      // from overriding symk; enqueue.cc never computes symEligible and has no
      // competing symk path here, so window alone suffices.
      bool ceAgSymRegistered =
        !rcclNcclAlgoEnvIsSet() &&
        info->coll == ncclFuncAllGather && ceAvailable && !hasSysmemSegment &&
        ((comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) ||
         rcclAllGatherCeRegisteredWindow(comm, recvBytes, winRegType, ceCapturing));
      const bool allGatherDecided = (info->coll == ncclFuncAllGather && info->decisionValid);
      const bool alltoAllDecided = (info->coll == ncclFuncAlltoAll && info->decisionValid);
      if ((info->coll == ncclFuncAllReduce || info->coll == ncclFuncReduceScatter) && info->decisionValid) {
        // Backend was already chosen once by rcclSelectAllReduce() / rcclSelectReduceScatter();
        // honor it here instead of recomputing CE eligibility.
        // rcclSelectAllReduce step 5 reproduces both of develop's CE-append conditions exactly -- registered
        // windows (ceAvailable && ((CTAPolicy & ZERO) || force)) and forced CE on
        // unregistered buffers (ceAllReduceFits), each with !hasSysmemSegment -- so
        // decision.algo == RCCL_CE_REGISTERED <=> the CE branches below would fire.
        if (rcclEnqueueUsesCe(info->coll, info->decision.algo)) {
          INFO(NCCL_INIT, "Taking CE collective path for %s",
               info->coll == ncclFuncAllReduce ? "AllReduce" : "ReduceScatter");
          NCCLCHECK(ceCollTaskAppend(comm, info, sendWin, recvWin, /*ddaRecvBase=*/nullptr, /*ddaPeerBases=*/nullptr,
                                     opDev));
        } else {
          NCCLCHECK(collTaskAppend(comm, info, opDev));
        }
        // hierCeAvailable is AllGather/AlltoAll/AlltoAllv-only (ncclHierCeAvailable rejects
        // AllReduce / ReduceScatter), so it never affects this branch.
      } else if ((allGatherDecided || alltoAllDecided) &&
                 rcclEnqueueUsesCe(info->coll, info->decision.algo)) {
        // AllGather / AlltoAll CE was chosen once by rcclSelect*(); honor it so
        // decision and dispatch agree. Non-CE (Direct) falls through to the
        // shared funnel below.
        const char* collName = alltoAllDecided ? "AlltoAll" : "AllGather";
        if (info->decision.algo == RCCL_CE_REGISTERED) {
          INFO(NCCL_INIT, "Taking CE collective path for %s via registered windows", collName);
          NCCLCHECK(ceCollTaskAppend(comm, info, sendWin, recvWin, /*ddaRecvBase=*/nullptr, /*ddaPeerBases=*/nullptr,
                                     opDev));
        } else {
          INFO(NCCL_TUNING, "Taking CE collective path for %s via DDA scratch, count=%zu", collName, info->count);
          NCCLCHECK(ceCollTaskAppend(comm, info, /*sendWin=*/nullptr, /*recvWin=*/nullptr,
                                     comm->ddaScratch, comm->ddaPeerPtrsHost, opDev));
        }
      } else if ((!allGatherDecided && !alltoAllDecided &&
                  (comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) &&
                  !(rcclNcclAlgoEnvIsSet() && (info->coll == ncclFuncAllGather || info->coll == ncclFuncReduceScatter)) &&
                  (ceAvailable || hierCeAvailable) && !hasSysmemSegment) ||
                 ceArSymRegistered || (!allGatherDecided && ceAgSymRegistered)) {
        INFO(NCCL_INIT, "Taking CE collective path with symmetric registered windows for user buffers");
        NCCLCHECK(ceCollTaskAppend(comm, info, sendWin, recvWin, /*ddaRecvBase=*/nullptr, /*ddaPeerBases=*/nullptr,
                                   opDev));

      } else if (!rcclNcclAlgoEnvIsSet() && !allGatherDecided && !alltoAllDecided &&
                 rcclForceCeScratchEnabled(comm) && CeScratchAvailable && !hasSysmemSegment &&
                 comm->ddaScratch != nullptr && recvBytes <= comm->ddaScratchBytes && info->coll != ncclFuncAllReduce &&
                 info->coll != ncclFuncReduceScatter) {
        INFO(NCCL_TUNING, "Using DDA scratch for CE collective, count=%zu, recvBytes=%zu", info->count, recvBytes);
        NCCLCHECK(ceCollTaskAppend(comm, info, /*sendWin=*/nullptr, /*recvWin=*/nullptr, comm->ddaScratch,
                                   comm->ddaPeerPtrsHost, opDev));
      } else if ((ceAllReduceFits || ceReduceScatterFits) && !hasSysmemSegment) {
        INFO(NCCL_COLL, "CE %s path without symmetric memory registration, count=%zu",
             info->coll == ncclFuncReduceScatter ? "ReduceScatter" : "AllReduce", info->count);
        NCCLCHECK(ceCollTaskAppend(comm, info, sendWin, recvWin, /*ddaRecvBase=*/nullptr, /*ddaPeerBases=*/nullptr,
                                   opDev));
      } else {
        // currently legacy sendrecv needs src and dst buffers to be registered
        // we cannot allow UB if alltoall/scatter/gather fallback to legacy sendrecv
        // when src or dst buffers are not registered
        struct ncclReg* sendReg = NULL;
        struct ncclReg* recvReg = NULL;
        bool allowUB = false;
        bool captured = false;
        struct ncclCudaGraph graph;
        // For cuda graph checking
        NCCLCHECK(ncclCudaGetCapturingGraph(&graph, info->stream, comm->config.graphUsageMode));
        captured = ncclCudaGraphValid(graph);
        bool useSymmetricAlltoAll = info->coll == ncclFuncAlltoAll && ncclSymkAlltoAllLLForced(comm);
        if (useSymmetricAlltoAll && !ncclSymkAvailable(comm, info->coll, opDev.op, info->datatype, info->count)) {
          WARN("NCCL_SYM_KERNEL requests AlltoAll_LL, but the kernel is unavailable for this operation");
          return ncclInvalidUsage;
        }
        if (!useSymmetricAlltoAll &&
            (collAPI == ncclFuncAlltoAll || collAPI == ncclFuncGather || collAPI == ncclFuncScatter)) {
          ncclGroupCommJoin(comm, ncclGroupTaskTypeCollective);
          comm->planner.p2pCollOpCount++;
        }
        // Decide before the fan-out: p2pTaskAppend overwrites info->coll with Send/Recv. The
        // symmetric AlltoAll goes through collTaskAppend, which reports its own CollApi event. The
        // mask check skips the prologue when no plugin could take this CollApi event.
        ncclCollApiEventScope collApiEvent;
        if (!useSymmetricAlltoAll && p2pFanoutReportsCollApi(info) &&
            ncclProfilerMaskTakesP2pCollApi(ncclProfilerCurrentEventMask())) {
          bool isGraphCaptured;
          NCCLCHECK(collApiPrologue(comm, info, &isGraphCaptured));
          NCCLCHECK(ncclProfilerStartP2pCollApiEvent(info, isGraphCaptured, &collApiEvent.active));
        }
        // The fan-outs below skip an in-place pair to self that the scheduler would drop, so every
        // task they post reaches a plan and reports its P2p event: a profiler counting a call's tasks
        // would otherwise wait for two that never come.
        if (useSymmetricAlltoAll) {
          NCCLCHECK(collTaskAppend(comm, info, opDev));
        } else if (info->coll == ncclFuncAlltoAll) {
          bool sendLocalValid = false;
          bool recvLocalValid = false;
          NCCLCHECK(ncclRegFind(comm, info->sendbuff, comm->nRanks * info->count * ncclTypeSize(info->datatype),
                                &sendReg));
          NCCLCHECK(ncclRegFind(comm, info->recvbuff, comm->nRanks * info->count * ncclTypeSize(info->datatype),
                                &recvReg));
          if (sendReg) NCCLCHECK(ncclRegLocalIsValid(sendReg, &sendLocalValid));
          if (recvReg) NCCLCHECK(ncclRegLocalIsValid(recvReg, &recvLocalValid));
          // In non-captured mode, UB requires local-valid registration on both
          // sides; graph-only registration visibility must not enable UB.
          allowUB = captured || (sendLocalValid && recvLocalValid);
          size_t rankOffset = info->count * ncclTypeSize(info->datatype);
          const bool skipSelf = p2pDropsInPlaceSelfPair(comm, (char*)info->sendbuff + comm->rank * rankOffset,
                                                        (char*)info->recvbuff + comm->rank * rankOffset);
          for (int r = 0; r < comm->nRanks; r++) {
            if (r == comm->rank && skipSelf) continue;
            NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncSend, collAPI, (void*)((char*)info->sendbuff + r * rankOffset),
                                    info->count, info->datatype, r, allowUB));
            NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncRecv, collAPI, (void*)((char*)info->recvbuff + r * rankOffset),
                                    info->count, info->datatype, r, allowUB));
          }
        } else if (info->coll == ncclFuncAllGather && info->useDirect) {
          NCCLCHECK(ncclRegFind(comm, info->sendbuff, info->count * ncclTypeSize(info->datatype), &sendReg));
          NCCLCHECK(ncclRegFind(comm, info->recvbuff, comm->nRanks * info->count * ncclTypeSize(info->datatype),
                                &recvReg));
          allowUB = captured || (sendReg != NULL && recvReg != NULL);
          size_t rankOffset = info->count * ncclTypeSize(info->datatype);
          const bool skipSelf =
            p2pDropsInPlaceSelfPair(comm, info->sendbuff, (char*)info->recvbuff + comm->rank * rankOffset);
          for (int r = 0; r < comm->nRanks; r++) {
            if (r == comm->rank && skipSelf) continue;
            NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncSend, collAPI, (void*)info->sendbuff, info->count,
                                    info->datatype, r, allowUB));
            NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncRecv, collAPI, (void*)((char*)info->recvbuff + r * rankOffset),
                                    info->count, info->datatype, r, allowUB));
          }
        } else if (info->coll == ncclFuncReduceScatter && info->useDirect) {
          NCCLCHECK(ncclRegFind(comm, info->sendbuff, comm->nRanks * info->count * ncclTypeSize(info->datatype),
                                &sendReg));
          NCCLCHECK(ncclRegFind(comm, info->recvbuff, comm->nRanks * info->count * ncclTypeSize(info->datatype),
                                &recvReg));
          allowUB = captured || (sendReg != NULL && recvReg != NULL);
          size_t rankOffset = info->count * ncclTypeSize(info->datatype);
          for (int r = 0; r < comm->nRanks; r++) {
            NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncSend, collAPI, (void*)((char*)info->sendbuff + r * rankOffset),
                                    info->count, info->datatype, r, allowUB));
            NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncRecv, collAPI, (void*)((char*)info->recvbuff + r * rankOffset),
                                    info->count, info->datatype, r, allowUB));
          }
        } else if (info->coll == ncclFuncGather) {
          size_t rankOffset = info->count * ncclTypeSize(info->datatype);
          allowUB = captured;
          const bool isRoot = comm->rank == info->root;
          const bool skipSelf =
            isRoot && p2pDropsInPlaceSelfPair(comm, info->sendbuff, (char*)info->recvbuff + comm->rank * rankOffset);
          if (!skipSelf) {
            NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncSend, collAPI, (void*)info->sendbuff, info->count,
                                    info->datatype, info->root, allowUB));
          }
          if (isRoot) {
            for (int r = 0; r < comm->nRanks; r++) {
              if (r == comm->rank && skipSelf) continue;
              void* buff = (void*)((char*)info->recvbuff + r * rankOffset);
              NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncRecv, collAPI, buff, info->count, info->datatype, r,
                                      allowUB));
            }
          }
        } else if (info->coll == ncclFuncScatter) {
          size_t rankOffset = info->count * ncclTypeSize(info->datatype);
          allowUB = captured;
          const bool isRoot = comm->rank == info->root;
          const bool skipSelf =
            isRoot && p2pDropsInPlaceSelfPair(comm, (char*)info->sendbuff + comm->rank * rankOffset, info->recvbuff);
          if (isRoot) {
            for (int r = 0; r < comm->nRanks; r++) {
              if (r == comm->rank && skipSelf) continue;
              void* buff = (void*)((char*)info->sendbuff + r * rankOffset);
              NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncSend, collAPI, buff, info->count, info->datatype, r,
                                      allowUB));
            }
          }
          if (!skipSelf) {
            NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncRecv, collAPI, (void*)info->recvbuff, info->count,
                                    info->datatype, info->root, allowUB));
          }
        } else if (!allGatherDecided && ceAvailable && comm->symmetricSupport && info->coll == ncclFuncAllGather &&
                   info->count > ncclParamSymCeThreshold() && comm->minCompCap >= 100 &&
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
                   // Keep Rubin AllGather on the kernel path. RCCL: on AMD compCap is major*10+minor
                   // (gfx1250 -> 125), which RUBIN_AND_LATER would misread, so this check is NVIDIA-only.
                   !RUBIN_AND_LATER(comm->minCompCap) &&
#endif
                   comm->isAllDirectNvlink) {
          // Use CE for Allgather on Blackwell with size > 8MB
          NCCLCHECK(ceCollTaskAppend(comm, info, sendWin, recvWin, /*ddaRecvBase=*/nullptr, /*ddaPeerBases=*/nullptr,
                                     opDev));
        } else {
          NCCLCHECK(collTaskAppend(comm, info, opDev));
        }
      }
    }
  }

  if (hasLaunchCompletionEvent) ncclRecordCollConfigLaunchCompletionEvent(comm);

  return ncclSuccess;
}

void rcclLogCollInfo(const struct ncclInfo& info) {
  INFO(NCCL_COLL,
       "%s: opCount %lx sendbuff %p recvbuff %p acc %p count %zu datatype %d op %d root %d comm %p [nranks=%d] stream "
       "%p task %d globalrank %d",
       info.opName, info.comm->opCount, info.sendbuff, info.recvbuff, info.acc, info.count, info.datatype, info.op,
       info.root, info.comm, info.comm->nRanks, info.stream,
       info.comm->planner.nTasksP2p + info.comm->planner.nTasksColl,
       info.comm->localRankToRank[info.comm->localRank]);
}

// Early-out on an invalid, revoked or not-yet-ready comm. Call it before any comm read that precedes ncclEnqueueCheck.
ncclResult_t ncclEnqueueCommCheck(struct ncclComm* comm, const char* opName) {
  ncclResult_t ret = CommCheck(comm, opName, "comm");
  if (ret != ncclSuccess) {
    return ncclGroupErrCheck(ret);
  }
  if (COMPILER_ATOMIC_LOAD(&comm->revokedFlag, std::memory_order_acquire) != 0) {
    WARN("%s: communicator was revoked", opName);
    return ncclGroupErrCheck(ncclInvalidUsage);
  }
  // A comm whose init or grow job has not finished passes CommCheck while the job still writes the fields callers
  // read next. initState also covers a comm used in the same group as its own init, where asyncResult is still zero.
  // Read the atomics directly: ncclCommGetAsyncError also reads proxyState and ginState and records to the Recorder.
  if (COMPILER_ATOMIC_LOAD(&comm->initState, std::memory_order_acquire) == ncclInProgress ||
      COMPILER_ATOMIC_LOAD(&comm->asyncResult, std::memory_order_acquire) == ncclInProgress) {
    WARN("%s: communicator %p is not ready; wait until ncclCommGetAsyncError no longer returns ncclInProgress",
         opName, comm);
    return ncclGroupErrCheck(ncclInvalidArgument);
  }
  return ncclSuccess;
}

ncclResult_t ncclEnqueueCheck(struct ncclInfo* info) {
  ncclResult_t ret = ncclEnqueueCommCheck(info->comm, info->opName);
  if (ret != ncclSuccess) {
    return ret;
  }
  // Profiler - If a group API event has already started, update the profilerGroupDepth so that the depth
  // updates correctly for implicit ncclGroupStartInternal and ncclGroupEndInternal calls
  if (ncclProfilerApiState.profilerGroupDepth > 0) {
    ncclProfilerApiState.profilerGroupDepth++;
  }
  NCCLCHECK(ncclGroupStartInternal());
  ret = ncclSuccess;
  int devOld = -1;
  // Check whether communicator is ready to communicate
  NCCLCHECKGOTO(ncclCommEnsureReady(info->comm), ret, fail);

  if (__atomic_load_n(&info->comm->revokedFlag, __ATOMIC_ACQUIRE)) {
    WARN("%s: communicator %p has been revoked; no new collectives may be enqueued", info->opName, info->comm);
    ret = ncclInvalidUsage;
    goto fail;
  }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // RCCL: a collective must not be issued on a suspended communicator. The queues cover a suspend or resume still
  // pending in this group, which the group drains before launching.
  if (info->comm->memManager) {
    if (ncclCommIsSuspended(info->comm)) {
      WARN("%s: communicator %p is suspended; call ncclCommResume before issuing collectives", info->opName,
           info->comm);
      ret = ncclInvalidUsage;
      goto fail;
    }
  }
#endif

  if (info->comm->checkMode != ncclCheckModeDefault) {
    CUDACHECKGOTO(cudaGetDevice(&devOld), ret, fail);
    CUDACHECKGOTO(cudaSetDevice(info->comm->cudaDev), ret, fail);
  }
  NCCLCHECKGOTO(ArgsCheck(info), ret, fail);

  rcclLogCollInfo(*info);
  TRACE_CALL("nccl%s(%" PRIx64 ",%" PRIx64 ",%zu,%d,%d,%d,%p,%p)", info->opName,
             reinterpret_cast<int64_t>(info->sendbuff), reinterpret_cast<int64_t>(info->recvbuff), info->count,
             info->datatype, info->op, info->root, info->comm, info->stream);

  NCCLCHECKGOTO(taskAppend(info->comm, info), ret, fail);

  info->comm->opCount++;
exit:
  if (devOld != -1) CUDACHECK(cudaSetDevice(devOld));
  ncclGroupErrCheck(ret);
  NCCLCHECK(ncclGroupEndInternal());
  /* if depth is 1, ncclGroupEndInternal() will trigger group ops. The state can change
   * so we have to check state here. */
  if (info->comm && !info->comm->config.blocking && ret == ncclSuccess)
    NCCLCHECK(ncclCommGetAsyncError(info->comm, &ret));
  return ret;
fail:
  // ncclInvalidArgument is returned to the caller and leaves the communicator untouched; only errors that
  // are fatal for the communicator become its async state.
  if (info->comm && !info->comm->config.blocking && ret != ncclInvalidArgument)
    (void)ncclCommSetAsyncError(info->comm, ret);
  goto exit;
}

NCCL_API(ncclResult_t, ncclRedOpCreatePreMulSum, ncclRedOp_t* op, void* scalar, ncclDataType_t datatype,
         ncclScalarResidence_t residence, ncclComm_t comm);
ncclResult_t ncclRedOpCreatePreMulSum_impl(ncclRedOp_t* op, void* scalar, ncclDataType_t datatype,
                                           ncclScalarResidence_t residence, ncclComm_t comm) {
  NCCLCHECK(CommCheck(comm, "ncclRedOpCreatePreMulSum", "comm"));
  /* join init thread before creating PreMulSum op. */
  NCCLCHECK(ncclCommEnsureReady(comm));

  if (comm->userRedOpFreeHead == comm->userRedOpCapacity) {
    // double capacity and resize
    int cap = 2 * comm->userRedOpCapacity;
    if (cap < 4) cap = 4;
    ncclUserRedOp* ops = new ncclUserRedOp[cap];
    if (comm->userRedOpCapacity > 0)
      std::memcpy(ops, comm->userRedOps, comm->userRedOpCapacity * sizeof(ncclUserRedOp));
    for (int ix = comm->userRedOpCapacity; ix < cap; ix++) ops[ix].freeNext = ix + 1;
    delete[] comm->userRedOps;
    comm->userRedOps = ops;
    comm->userRedOpCapacity = cap;
  }
  // pop from free list
  int ix = comm->userRedOpFreeHead;
  ncclUserRedOp* user = &comm->userRedOps[ix];
  comm->userRedOpFreeHead = user->freeNext;

  user->freeNext = -1; // allocated
  user->datatype = datatype;
  user->opFull.op = ncclDevPreMulSum;
  if (residence == ncclScalarHostImmediate) {
    int size = ncclTypeSize(datatype);
    if (size < 1) return ncclInternalError;
    user->opFull.scalarArgIsPtr = false;
    std::memcpy(&user->opFull.scalarArg, scalar, size);
#if defined(RCCL_FLOAT8)
    if (datatype == ncclFloat8e4m3 || datatype == ncclFloat8e5m2) {
      // FuncPreMulSum<fp8> takes a float scalar. The byte is in the device's fp8 encoding,
      // like the payload and like an ncclScalarDevice scalar, so decode it as the device would.
      float f = rcclFp8ToFloat(*static_cast<uint8_t const*>(scalar), datatype == ncclFloat8e5m2,
                               rcclFp8DeviceIsFnuz(comm->archName));
      user->opFull.scalarArg = 0;
      std::memcpy(&user->opFull.scalarArg, &f, sizeof(f));
    }
#endif
  } else {
    user->opFull.scalarArgIsPtr = true;
    user->opFull.scalarArg = reinterpret_cast<uint64_t>(scalar);
  }
  *op = ncclRedOp_t(int(ncclNumOps) + ix);
  *op = ncclUserRedOpMangle(comm, *op);

  // ! recording at sink
  NCCLCHECK(Recorder::instance().record(rrRedOpCreatePreMulSum, *op, comm, datatype, residence, scalar));
  TRACE_CALL("ncclRedOpCreatePreMulSum(%d,%p,%d,%d,%p)", *op, scalar, datatype, residence, comm);
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclRedOpDestroy, ncclRedOp_t op, ncclComm_t comm);
ncclResult_t ncclRedOpDestroy_impl(ncclRedOp_t op, ncclComm_t comm) {
  NCCLCHECK(Recorder::instance().record(rrRedOpDestroy, op, comm));
  if (0 <= int(op) && int(op) < int(ncclNumOps)) {
    WARN("ncclRedOpDestroy : operator is a NCCL builtin.");
    return ncclInvalidArgument;
  }
  // int(ncclMaxRedOp) < int(op) will always be false due to the sizes of
  // the datatypes involved, and that's by design.  We keep the check though
  // just as a reminder.
  // coverity[result_independent_of_operands]
  if (int(op) < 0 || int(ncclMaxRedOp) < int(op)) {
    WARN("ncclRedOpDestroy :  operator is garbage.");
    return ncclInvalidArgument;
  }
  if (comm == NULL) {
    WARN("ncclRedOpDestroy : invalid communicator passed.");
    return ncclInvalidArgument;
  }

  int ix = int(ncclUserRedOpMangle(comm, op)) - int(ncclNumOps);
  if (comm->userRedOpCapacity <= ix || comm->userRedOps[ix].freeNext != -1) {
    WARN("ncclRedOpDestroy : operator unknown to this communicator.");
    return ncclInvalidArgument;
  }
  // push to free list
  comm->userRedOps[ix].freeNext = comm->userRedOpFreeHead;
  comm->userRedOpFreeHead = ix;
  TRACE_CALL("ncclRedOpDestroy(%d,%p)", op, comm);
  return ncclSuccess;
}
