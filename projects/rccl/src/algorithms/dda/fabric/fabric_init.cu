/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/fabric/fabric_init.h"

#include "alloc.h"
#include "archinfo.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "algorithms/dda/fabric/fabric_mem_handler.h"
#include "bootstrap.h"
#include "rccl_common.h"
#include "param.h"

#include <cuda_runtime.h>

#include <utility>
#include <vector>

using dda::common::kDdaMaxNranks;
using nccl_dda_detail::ddaFabricAgreedBlocks;
using nccl_dda_detail::ddaFabricMaxNBlocksForScratch;
using nccl_dda_detail::ddaFabricScratchSizing;
using nccl_dda_detail::ddaLLEpochCount;
using nccl_dda_detail::DdaFabricBarrierState;
using nccl_dda_detail::DdaFabricInitInfo;
using nccl_dda_detail::DdaFabricMaxBlocksOverride;

RCCL_PARAM(DdaFabricBufferSizeForScratch, "DDA_FABRIC_BUFFER_SIZE", -1);
// RCCL_DDA_A2A_PUSH_PEER_EPOCH: 1 (default) uses epoch flags for the peer-major vector and TDM alltoall pushes, 0 the
// one-token CAS flags (see FabricGpuBarrier::signalWaitPeer / postPeer / waitPeer). Must be the same on every rank.
// With 0 the pushes run without drain blocks (RCCL_DDA_A2A_PUSH_PEER_DRAIN is ignored).
RCCL_PARAM(DdaA2APushPeerEpoch, "DDA_A2A_PUSH_PEER_EPOCH", 1);

// Ranks per physical device when the ranks form two or more equal groups of consecutive ranks per device (the
// partitions of a GPU in DPX), else 0. Same rule as the symmetric kernels' computeHierScaleInSize.
static int ddaFabricHierScaleIn(const ncclComm* comm) {
  const ncclPeerInfo* peerInfo = comm->peerInfo;
  const int nRanks = comm->nRanks;
  if (peerInfo == nullptr || nRanks < 4) return 0;
  auto sameCard = [&](int a, int b) {
    return peerInfo[a].hostHash == peerInfo[b].hostHash && (peerInfo[a].busId & ~0xfLL) == (peerInfo[b].busId & ~0xfLL);
  };
  int size = 1;
  while (size < nRanks && sameCard(size, 0)) size++;
  if (size < 2 || size == nRanks || nRanks % size != 0) return 0;
  for (int r = 1; r < nRanks; r++) {
    if (sameCard(r, r - 1) != (r % size != 0)) return 0;
  }
  return size;
}

bool ncclDdaUseFabricPath(ncclComm* comm) {
  if (comm == nullptr) {
    return false;
  }
  return comm->MNNVL == 1 && IsArchMatch(comm->archName, "gfx1250");
}

// Device and host copies of the per-rank scratch pointers. On error, the caller frees what was allocated.
static ncclResult_t ddaFabricPeerTables(ncclFabricMemHandler* handler, int nRanks, std::vector<void*>& h_ptrs,
                                        void** peerDev, void*** peerHost) {
  CUDACHECK(cudaMalloc(peerDev, nRanks * sizeof(void*)));
  for (int i = 0; i < nRanks; ++i) {
    NCCLCHECK(handler->getPeerDeviceMemPtr(i, &h_ptrs[i]));
  }
  CUDACHECK(cudaMemcpy(*peerDev, h_ptrs.data(), nRanks * sizeof(void*), cudaMemcpyHostToDevice));
  NCCLCHECK(ncclCalloc(peerHost, nRanks));
  CUDACHECK(cudaMemcpy(*peerHost, h_ptrs.data(), nRanks * sizeof(void*), cudaMemcpyHostToHost));
  return ncclSuccess;
}

ncclResult_t ncclDdaFabricCommInit(ncclComm* comm) {
  if (comm == nullptr) {
    return ncclSuccess;
  }

  if (comm->nRanks < 2 || comm->nRanks > kDdaMaxNranks || comm->bootstrap == nullptr) {
    return ncclSuccess;
  }

  // Fabric DDA assumes every rank shares one UALink clique; skip (fall back to
  // normal RCCL) if this comm spans multiple cliques -- e.g. multiple racks.
  if (comm->clique.size != comm->nRanks) {
    INFO(
      NCCL_INIT,
      "ncclDdaFabricCommInit: comm spans multiple fabric cliques (nRanks %d, clique.size %d); skipping fabric DDA path",
      comm->nRanks, comm->clique.size);
    return ncclSuccess;
  }

  const int nRanks = comm->nRanks;
  const int64_t llEnabled = rcclParamDdaLL();
  const int64_t ll128Enabled = rcclParamDdaLL128();
  // Size scratch to the largest DDA/CE-scratch table cap (all collectives,
  // including graph VMM), not AllReduce VMM alone. Otherwise AG CE-Scratch
  // or AR LL128 can win the selector and then fail the ddaScratchBytes check.
  // ddaVmmMaxGraph is in that max even if this comm never captures: scratch
  // is allocated once and exported across the clique, so a later graph AR
  // must still fit. On gfx1250 that is a silent 256 MiB tax vs eager VMM.
  // RCCL_DDA_FABRIC_BUFFER_SIZE overrides.
  const size_t llThresh = rcclDdaLLThreshold(comm, ncclFuncAllReduce);
  const size_t ll128Thresh = rcclDdaLL128Threshold(comm, ncclFuncAllReduce);
  const size_t simpleThresh = rcclDdaScratchPayloadCap(comm);
  const int64_t fabricScratchOverride = rcclParamDdaFabricBufferSizeForScratch();

  // Right-sized from the DDA thresholds and nRanks (env-overridable) instead of
  // a fixed 10 GiB. RCCL_DDA_FABRIC_BUFFER_SIZE=0 disables the fabric DDA path.
  const size_t bytes = ddaFabricScratchSizing(nRanks, fabricScratchOverride, rcclParamDdaEnable(), simpleThresh,
                                              llEnabled, ll128Enabled, ll128Thresh);

  // The checks below are local (env, VMM), so they only set what this rank
  // publishes. Returning here would leave the peers blocked in the gather.
  DdaFabricInitInfo localInfo{};
  int localBlocksMax = 0;
  if (bytes == 0) {
    INFO(NCCL_INIT, "ncclDdaFabricCommInit: fabric scratch size is 0 (RCCL_DDA_FABRIC_BUFFER_SIZE=0 or DDA disabled)");
  } else if (!ncclCuMemEnable()) {
    // Scratch (temp) buffer via VMM: the fabric path requires a fabric-capable
    // (cuMem) allocation so the handle can be exported across the clique.
    // ncclCuMemAlloc rounds size up to the allocation granularity.
    INFO(NCCL_INIT, "ncclDdaFabricCommInit: VMM unavailable on this rank");
  } else {
    const char* fabricMaxBlocksOverride = getenv("RCCL_DDA_FABRIC_MAXBLOCKS");
    DdaFabricMaxBlocksOverride parsedOverride;
    localBlocksMax = ddaFabricMaxNBlocksForScratch(comm->cuCount, fabricMaxBlocksOverride, &parsedOverride);

    if (parsedOverride.specified && !parsedOverride.valid) {
      WARN("ncclDdaFabricCommInit: Ignoring invalid RCCL_DDA_FABRIC_MAXBLOCKS='%s'; using CU-derived cap %d.",
           fabricMaxBlocksOverride, localBlocksMax);
    } else if (parsedOverride.valid && parsedOverride.requested < 1) {
      WARN("ncclDdaFabricCommInit: RCCL_DDA_FABRIC_MAXBLOCKS=%ld is below the minimum; using 1.",
           parsedOverride.requested);
    } else if (parsedOverride.valid && parsedOverride.requested > localBlocksMax) {
      WARN("ncclDdaFabricCommInit: RCCL_DDA_FABRIC_MAXBLOCKS=%ld exceeds CU-derived cap (%d); using %d. "
           "The override can only lower the block count, not raise it.",
           parsedOverride.requested, localBlocksMax, localBlocksMax);
    }
    localInfo.scratchBytes = bytes;
    localInfo.blocksCap = localBlocksMax;
  }

  // Fabric cliques are normally homogeneous, but harvested or disabled CUs
  // can produce different local caps. Every rank must launch the same number
  // of blocks because the barrier pairs participants by blockIdx.
  std::vector<DdaFabricInitInfo> infos(nRanks);
  infos[comm->rank] = localInfo;
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, infos.data(), sizeof(DdaFabricInitInfo)));
  int badRank = -1;
  const int nBlocksMax = ddaFabricAgreedBlocks(infos.data(), nRanks, &badRank);
  if (nBlocksMax == 0) {
    INFO(NCCL_INIT,
         "ncclDdaFabricCommInit: rank %d published scratch %llu bytes, block cap %d (rank 0: %llu bytes); "
         "skipping fabric DDA path on every rank",
         badRank, (unsigned long long)infos[badRank].scratchBytes, (int)infos[badRank].blocksCap,
         (unsigned long long)infos[0].scratchBytes);
    return ncclSuccess;
  }

  const size_t eagerVmmAr = rcclDdaVmmThreshold(comm, ncclFuncAllReduce);
  INFO(NCCL_INIT,
       "ncclDdaFabricCommInit: allocating %zu-byte scratch; payload cap %lld includes graph VMM "
       "(ddaVmmMaxGraph) even for eager-only comms; AR eager VMM=%zu. "
       "Override with RCCL_DDA_FABRIC_BUFFER_SIZE.",
       bytes, (long long)simpleThresh, eagerVmmAr);

  // Owned resources: handed to comm on success, freed at `fail` otherwise.
  // All declared before any goto so the cleanup label is reachable without
  // jumping over an initialization.
  void* scratch = nullptr;
  CUmemGenericAllocationHandle scratchHandle{};
  ncclFabricMemHandler* handler = nullptr;
  void* peerDev = nullptr;
  void** peerHost = nullptr;
  DdaFabricBarrierState* barrierState = nullptr;
  uint32_t* epochDev = nullptr;
  std::vector<void*> h_ptrs(nRanks, nullptr);
  const size_t epochLen = ddaLLEpochCount(nRanks, nBlocksMax);
  ncclResult_t res = ncclSuccess;
  // Every rank must make the same bootstrap calls: agree on local failures before
  // the scratch exchange, and fold later ones into the ready flag.
  bool allOk = false;

  res = ncclCuMemAlloc(&scratch, &scratchHandle, ncclCuMemHandleType, bytes, comm->memManager);
  if (res != ncclSuccess || scratch == nullptr) {
    INFO(NCCL_INIT, "ncclDdaFabricCommInit: VMM scratch alloc failed; skipping fabric DDA path");
    scratch = nullptr;
  } else {
    handler = new (std::nothrow) ncclFabricMemHandler(comm->bootstrap, comm->rank, nRanks, comm->memManager);
    if (handler == nullptr) {
      WARN("ncclDdaFabricCommInit: OOM allocating ncclFabricMemHandler");
    } else {
      res = handler->addSelfDeviceMem(scratch, scratchHandle, bytes);
    }
  }
  NCCLCHECKGOTO(ncclFabricAllRanksOk(comm->bootstrap, comm->rank, nRanks, handler != nullptr && res == ncclSuccess,
                                     &allOk),
                res, fail);
  if (!allOk) goto fail;

  // exchangeMemPtrs fails on every rank together.
  NCCLCHECKGOTO(handler->exchangeMemPtrs(), res, fail);

  {
    auto cudaOk = [](cudaError_t err, const char* what) {
      if (CUDACLEARERROR(err) != cudaSuccess) {
        WARN("ncclDdaFabricCommInit: %s failed: %s", what, cudaGetErrorString(err));
        return false;
      }
      return true;
    };
    // Past the scratch exchange, failures set !ready so every rank still reaches the allgather.
    bool ready = ddaFabricPeerTables(handler, nRanks, h_ptrs, &peerDev, &peerHost) == ncclSuccess;
    auto barrierPair =
      dda::common::FabricGpuBarrier::mallocAndInit(nRanks, nBlocksMax, comm->rank, comm->bootstrap, comm->memManager,
                                                   dda::common::DdaKernelParams{comm->abortFlagDev});
    if (!barrierPair.first) {
      WARN("ncclDdaFabricCommInit: FabricGpuBarrier malloc/init failed");
      ready = false;
    } else if ((barrierState = new (std::nothrow) DdaFabricBarrierState()) == nullptr) {
      WARN("ncclDdaFabricCommInit: OOM allocating DdaFabricBarrierState");
      ready = false;
    } else {
      barrierState->resources = std::move(barrierPair.first);
      barrierState->barrierHost = barrierPair.second;
      barrierState->barrierHost.setEpochFlags(rcclParamDdaA2APushPeerEpoch() != 0);
    }

    // Own stream: syncing the null stream would also consume async errors from the app's blocking streams.
    cudaStream_t zeroStream = nullptr;
    ready = ready && cudaOk(cudaStreamCreateWithFlags(&zeroStream, cudaStreamNonBlocking), "zero-fill stream create");
    // Zeroed once; later LL calls rely on monotonic epochs (>= 1) and two banks, not re-zeroing.
    ready = ready && cudaOk(cudaMemsetAsync(scratch, 0, bytes, zeroStream), "scratch memset");
    // Zeroed epoch cells make the first device-derived LL flag 1.
    ready = ready && cudaOk(cudaMalloc(&epochDev, epochLen * sizeof(uint32_t)), "epoch alloc") &&
            cudaOk(cudaMemsetAsync(epochDev, 0, epochLen * sizeof(uint32_t), zeroStream), "epoch memset");
    // Fills must land before any rank's first LL kernel (and before `fail` frees scratch); the allgather orders ranks.
    if (zeroStream != nullptr) {
      ready = cudaOk(cudaStreamSynchronize(zeroStream), "zero-fill sync") && ready;
      CUDACHECKIGNORE(cudaStreamDestroy(zeroStream));
    }

    std::vector<int> allReady(nRanks, 0);
    allReady[comm->rank] = ready ? 1 : 0;
    NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allReady.data(), sizeof(int)), res, fail);
    for (int r = 0; r < nRanks; ++r) {
      if (!allReady[r]) {
        INFO(NCCL_INIT, "ncclDdaFabricCommInit: rank %d failed to set up its LL buffers; skipping fabric DDA path", r);
        goto fail;
      }
    }
  }

  // Success: hand ownership of every resource to comm.
  comm->ddaFabricMemHandler = handler;
  comm->ddaScratch = scratch;
  comm->ddaScratchBytes = bytes;
  comm->ddaScratchIsVmm = true;
  comm->ddaPeerPtrsDev = peerDev;
  comm->ddaPeerPtrsHost = peerHost;
  comm->ddaFabricBarrierState = barrierState;
  comm->ddaFabricMaxBlocks = nBlocksMax;
  comm->ddaHierScaleIn = ddaFabricHierScaleIn(comm);
  comm->ddaLLEpochDev = epochDev;
  comm->ddaLLEpochLen = (int)epochLen;
  INFO(NCCL_INIT,
       "ncclDdaFabricCommInit: nRanks %d, scratch %zu bytes (vmm, gfx1250 fabric path; derived from RCCL DDA params; "
       "RCCL_DDA_FABRIC_BUFFER_SIZE=%lld), LL enabled=%lld threshold=%lld, "
       "LL128 enabled=%lld threshold=%lld, Simple threshold=%lld, FabricGpuBarrier nBlocks=%d, peer table on device",
       nRanks, bytes, (long long)fabricScratchOverride, (long long)llEnabled, (long long)llThresh,
       (long long)ll128Enabled, (long long)ll128Thresh, (long long)simpleThresh, nBlocksMax);
  INFO(NCCL_INIT,
       "ncclDdaFabricCommInit: CU count=%d, local max blocks=%d, communicator max blocks=%d, ranks per device=%d",
       comm->cuCount, localBlocksMax, nBlocksMax, comm->ddaHierScaleIn);
  return ncclSuccess;

fail:
  if (barrierState != nullptr) {
    delete barrierState;
  }
  if (epochDev != nullptr) {
    CUDACHECKIGNORE(cudaFree(epochDev));
  }
  if (peerHost != nullptr) {
    free(peerHost);
  }
  if (peerDev != nullptr) {
    CUDACHECKIGNORE(cudaFree(peerDev));
  }
  if (handler != nullptr) {
    delete handler;
  }
  if (scratch != nullptr) {
    (void)ncclCuMemFree(scratch, comm->memManager);
  }
  return ncclSuccess;
}

ncclResult_t ncclDdaFabricCommFini(ncclComm* comm) {
  if (comm == nullptr) {
    return ncclSuccess;
  }
  if (comm->ddaFabricBarrierState != nullptr) {
    delete static_cast<DdaFabricBarrierState*>(comm->ddaFabricBarrierState);
    comm->ddaFabricBarrierState = nullptr;
  }
  CUDACHECKIGNORE(cudaFree(comm->ddaPeerPtrsDev));
  comm->ddaPeerPtrsDev = nullptr;
  CUDACHECKIGNORE(cudaFree(comm->ddaLLEpochDev));
  comm->ddaLLEpochDev = nullptr;
  comm->ddaLLEpochLen = 0;
  comm->ddaHierScaleIn = 0;
  free(comm->ddaPeerPtrsHost);
  comm->ddaPeerPtrsHost = nullptr;
  // Destroying the fabric handler unmaps/frees the imported peer scratch buffers.
  if (comm->ddaFabricMemHandler != nullptr) {
    delete static_cast<ncclFabricMemHandler*>(comm->ddaFabricMemHandler);
    comm->ddaFabricMemHandler = nullptr;
  }
  // Free this rank's scratch buffer with the allocator that produced it.
  if (comm->ddaScratch != nullptr) {
    if (comm->ddaScratchIsVmm) {
      (void)ncclCuMemFree(comm->ddaScratch, comm->memManager);
    } else {
      CUDACHECKIGNORE(cudaFree(comm->ddaScratch));
    }
  }
  comm->ddaScratch = nullptr;
  comm->ddaScratchBytes = 0;
  comm->ddaScratchIsVmm = false;
  return ncclSuccess;
}
