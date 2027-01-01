/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "dev_runtime_internal.h"
#include "comm.h"
#include "nccl_device/core_tmp.h"
#include "nccl_device/gin_barrier.h"
#include "nccl_device/impl/core__types.h"
#include "nccl_device/lsa_barrier.h"
#include "rma/rma.h"
#include "rma/rma_ce.h"
#include "device.h"
#include "sym_kernels.h"
#include "transport.h"
#include "group.h"
#include "nccl_device.h"
#include "utils.h"
#if defined(NCCL_OS_WINDOWS)
#include "gin/gin_host_win_stub.h"
#else
#include "gin/gin_host.h"
#endif
#ifdef ENABLE_ROCSHMEM_GIN
#include "gin/gin_host_anvil_sdma.h"
#endif
#include "argcheck.h"
#include "alloc.h"
#include "p2p.h"
#include <mutex>

int64_t ncclParamEnqueueRearchEnable();

NCCL_PARAM(WinStride, "WIN_STRIDE", -1);
NCCL_PARAM(EnableVersionCheck, "ENABLE_VERSION_CHECK", 1);
NCCL_PARAM(ElasticBufferRegister, "ELASTIC_BUFFER_REGISTER", 1);
NCCL_PARAM(SymReuseSysmemHandles, "SYM_REUSE_SYSMEM_HANDLES", 0);
NCCL_PARAM(DevApiJit, "DEV_API_JIT", 0);

// Defined in init.cc, where comm->symmetricSupport is derived from it. Window
// registration honors the same opt-out (see ncclCommWindowRegister_impl).
extern int64_t ncclParamWinEnable();

// Elastic buffers use host-NUMA VMM on CUDA. HIP has no host-NUMA member, so AMD
// host segments are hipMemLocationTypeHost (alloc.h). Each platform treats only
// its own host location type as CPU-backed sysmem.
static inline bool ncclSymIsHostSegment(CUmemLocationType type) {
#if defined(__HIP_PLATFORM_AMD__)
#if NCCL_CUMEM_HOST_GATE
  if (type == hipMemLocationTypeHost) return true;
#endif
#else
  if (type == CU_MEM_LOCATION_TYPE_HOST_NUMA) return true;
#endif
  return false;
}

extern struct ncclDevCommCompat ncclDevCommCompat_v22902, ncclDevCommCompat_v22907, ncclDevCommCompat_v23000,
  ncclDevCommCompat_v23100, ncclDevCommCompat_v23204;

// The order of entries in the array shouldn't matter (with the exception of the terminating nullptr)
static struct ncclDevCommCompat* devCommCompat[] = {&ncclDevCommCompat_v22902, &ncclDevCommCompat_v22907,
                                                    &ncclDevCommCompat_v23000, &ncclDevCommCompat_v23100,
                                                    &ncclDevCommCompat_v23204, nullptr};

// Device code before 2.32.4 has `barrierIndex * team.nRanks` compiled into ncclGinBarrierSession and no
// signal-efficient barrier, whatever the plugin reports.
ncclResult_t ncclDevCommGinSignalsPerBarrier_v22902(ncclComm_t comm, struct ncclGinBackendState const* backend,
                                                    int nRanks, int* outSlots) {
  (void)comm;
  (void)backend;
  *outSlots = nRanks;
  return ncclSuccess;
}

// Device code from 2.32.4 strides by the same function it uses here, keyed on the barrier preference the
// selected backend's plugin reported.
ncclResult_t ncclDevCommGinSignalsPerBarrier_v23204(ncclComm_t comm, struct ncclGinBackendState const* backend,
                                                    int nRanks, int* outSlots) {
  (void)comm;
  *outSlots = ncclGinBarrierSlots(backend->barrierOptions, nRanks);
  return ncclSuccess;
}

// Flags that restrict which window-registration capabilities are enabled. Keep this mask and
// ncclDevrRegisterMaskFromWinFlags in sync with all public NCCL_WIN_*_ONLY flags.
static constexpr int ncclDevrWinCapRestrictionMask = NCCL_WIN_GIN_ONLY;

static int ncclDevrRegisterMaskFromWinFlags(int winFlags) {
  int requested = winFlags & ncclDevrWinCapRestrictionMask;
  if (requested == 0) return ncclDevrRegisterAll;

  int registerMask = 0;
  if (requested & NCCL_WIN_GIN_ONLY) registerMask |= ncclDevrRegisterGin;
  return registerMask;
}

bool ncclDevrWinRegEnabled(int winFlags, enum ncclDevrRegisterCapability capability) {
  return (ncclDevrRegisterMaskFromWinFlags(winFlags) & capability) != 0;
}

// Returns ncclInvalidUsage if the compiled version is greater than the runtime version
// and NCCL_ENABLE_VERSION_CHECK=0 is not set
static ncclResult_t getNcclVersionCompat(int version, struct ncclDevCommCompat** devCompatPtr) {
  *devCompatPtr = nullptr;

  if (version > NCCL_VERSION_CODE && ncclParamEnableVersionCheck()) {
    char compiledBuf[16], runtimeBuf[16];
    WARN("NCCL library is too old. This application was compiled with NCCL version %s, but is running with NCCL "
         "library version %s.",
         ncclVersionToString(version, compiledBuf, sizeof(compiledBuf)),
         ncclVersionToString(NCCL_VERSION_CODE, runtimeBuf, sizeof(runtimeBuf)));
    return ncclInvalidUsage;
  }

  struct ncclDevCommCompat* devCompat = nullptr;
  for (int i = 0; devCommCompat[i]; i++) {
    if (version >= devCommCompat[i]->minVersion && version <= devCommCompat[i]->maxVersion) {
      devCompat = devCommCompat[i];
      break;
    }
  }
  if (devCompat == nullptr) {
    char compiledBuf[16], runtimeBuf[16];
    WARN("NCCL library is not backwards compatible. This application was compiled with NCCL version %s, but is running "
         "with NCCL library version %s.",
         ncclVersionToString(version, compiledBuf, sizeof(compiledBuf)),
         ncclVersionToString(NCCL_VERSION_CODE, runtimeBuf, sizeof(runtimeBuf)));
    return ncclInvalidUsage;
  }
  *devCompatPtr = devCompat;

  return ncclSuccess;
}

// Global window map using intrusive address map
// Uses ncclDevrWindow directly (vidmem as key, next pointer embedded in struct)
static std::mutex ncclWindowMapMutex;
static ncclIntruAddressMap<ncclDevrWindow, struct ncclWindow_vidmem*, &ncclDevrWindow::vidmem, &ncclDevrWindow::next>
  ncclWindowMap;
static ncclResult_t symWindowDestroy(struct ncclComm* comm, struct ncclWindow_vidmem* winDev, cudaStream_t stream);

////////////////////////////////////////////////////////////////////////////////
// Helpers at the bottom:

// Find least index such that `arg < sorted[i].key` (least upper bound)
template <typename Obj, typename Key>
static int listFindSortedLub(Key Obj::* key, Obj* sorted, int count, Key arg);

template <typename Obj>
static void listInsert(Obj** list, int* capacity, int* count, int index, Obj val);

template <typename Obj>
static void listRemove(Obj* list, int* count, int index);

////////////////////////////////////////////////////////////////////////////////

static ncclResult_t initLsaDomainData(struct ncclComm* comm) {
  struct ncclDevrState* devr = &comm->devrState;

  if (!comm->p2pCrossClique) {
    int* ranks;
    if (comm->MNNVL) {
      ranks = comm->clique.ranks;
      devr->lsaDomainSelf = comm->cliqueRank;
      devr->lsaDomainSize = comm->clique.size;
    } else {
      ranks = comm->localRankToRank;
      devr->lsaDomainSelf = comm->localRank;
      devr->lsaDomainSize = comm->localRanks;
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    // RCCL: host-only / mock communicators have no node-local rank map yet; leave the domain list unset so
    // ncclDevrInitOnce's non-symmetric path takes its no-team exit instead of copying from nullptr.
    if (ranks == nullptr || devr->lsaDomainSize <= 0) {
      devr->lsaDomainRankList = nullptr;
      devr->lsaDomainSize = 0;
      devr->lsaDomainSelf = 0;
      return ncclSuccess;
    }
#endif

    NCCLCHECK(ncclCalloc(&devr->lsaDomainRankList, devr->lsaDomainSize));
    memcpy(devr->lsaDomainRankList, ranks, devr->lsaDomainSize * sizeof(devr->lsaDomainRankList[0]));
  } else {
    devr->lsaDomainSize = comm->nvlDomainSize;
    NCCLCHECK(ncclCalloc(&devr->lsaDomainRankList, devr->lsaDomainSize));
    int slot = 0;
    for (int peer = 0; peer < comm->nRanks; peer++) {
      if (memcmp(comm->peerInfo[comm->rank].fabricInfo.clusterUuid, comm->peerInfo[peer].fabricInfo.clusterUuid,
                 sizeof(comm->peerInfo[0].fabricInfo.clusterUuid)) != 0)
        continue;
      devr->lsaDomainRankList[slot] = peer;
      if (peer == comm->rank) devr->lsaDomainSelf = slot;
      slot++;
    }
  }
  return ncclSuccess;
}

NCCL_PARAM(LsaTeamSize, "LSA_TEAM_SIZE", 0)

// Compute the LSA team size from the comm topology without any side effects.
int computeLsaTeamSize(struct ncclComm* comm) {
  if (comm->devrState.bigSize != 0) return comm->devrState.lsaTeamSize;

  // LSA needs to be the same size for all ranks, and it needs to represent
  // a consecutive set of ranks.
  int lsaTeamSize = ncclParamLsaTeamSize();
  if (comm->p2pCrossClique && comm->nvlDomainSize == comm->nRanks) {
    // Single NVLD: all ranks share memory via fabric handles. Extend LSA to full domain.
    // Multi-NVLD (with potentially unequal domain sizes) is not yet supported for cross-clique LSA
    lsaTeamSize = comm->nRanks;
    INFO(NCCL_INIT, "LSA team extended to full NVL domain: lsaTeamSize=%d (cross-clique P2P)", lsaTeamSize);
  } else {
    // Standard node-based gcd LSA calculation
    int nodeSize = 1;
    for (int r = 1; r < comm->nRanks; r++) {
      if (comm->rankToNode[r] == comm->rankToNode[r - 1]) {
        nodeSize += 1;
      } else {
        lsaTeamSize = gcd(lsaTeamSize, nodeSize);
        nodeSize = 1;
      }
    }
    lsaTeamSize = gcd(lsaTeamSize, nodeSize);
  }

  return lsaTeamSize;
}

size_t computeBigSize(struct ncclComm* comm) {
  int64_t bigSize = ncclParamWinStride();
  if (bigSize <= 0) {
    bigSize = 1;
    for (int r = 0; r < comm->nRanks; ++r) {
      bigSize = std::max<int64_t>(bigSize, comm->peerInfo[r].totalGlobalMem);
    }
  }
  return alignUp((size_t)bigSize, size_t(1) << 32);
}

bool ncclDevrIsOneLsaTeam(struct ncclComm* comm) {
  int lsaTeamSize = computeLsaTeamSize(comm);
  return lsaTeamSize == comm->nRanks; // Same as comm->nRanks / comm->devrState.lsaTeamSize == 1
}

ncclResult_t ncclDevrInitOnce(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  if (comm == nullptr) return ncclInvalidArgument;
  struct ncclDevrState* devr = &comm->devrState;
  if (devr->bigSize != 0) return ncclSuccess;

  NCCLCHECK(initLsaDomainData(comm));

  // LSA team needs to be the same size for all ranks, and it needs to represent
  // a consecutive set of ranks (unlike the just initialized LSA domain).
  int lsaTeamSize = computeLsaTeamSize(comm);
  int cftSize = 0, cftMcSize = 0;
  ret = computeCftSizes(comm, &cftSize, &cftMcSize);
  if (ret != ncclSuccess) {
    // Not a goto fail_lsaRankList: that would jump past the initialisations below.
    free(devr->lsaDomainRankList);
    devr->lsaDomainRankList = nullptr;
    return ret;
  }

  devr->lsaTeamSize = lsaTeamSize;
  devr->nLsaTeams = comm->nRanks / devr->lsaTeamSize;
  devr->lsaTeamSelf = comm->rank % lsaTeamSize;

  devr->cftSize = cftSize;
  devr->cftSelf = comm->rank % devr->cftSize;

  devr->cftMcSize = cftMcSize;
  devr->cftMcSelf = comm->rank % devr->cftMcSize;

  devr->le[0].baseId = devr->le[1].baseId = NCCL_LE_ID_INVALID;

  int lsaDomainTeamRank0 = devr->lsaDomainSelf - devr->lsaTeamSelf;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // RCCL: no pointer arithmetic on the null list a mock communicator leaves (initLsaDomainData).
  devr->lsaTeamRankList = devr->lsaDomainRankList ? devr->lsaDomainRankList + lsaDomainTeamRank0 : nullptr;
#else
  devr->lsaTeamRankList = devr->lsaDomainRankList + lsaDomainTeamRank0;
#endif

  // RCCL: shadow pool is used by both sym VMM and IPC backings (rmaTaskAppend
  // decodes peer windows via ncclShadowPoolToHost). Construct unconditionally;
  // it's just a small zero-init for the hash table head, see allocator.cc.
  ncclShadowPoolConstruct(&devr->shadows);

  if (comm->symmetricSupport) {
    if (comm->peerInfo == nullptr) {
      INFO(NCCL_INIT, "ncclDevrInitOnce: symmetricSupport set but peerInfo is null");
      ret = ncclInternalError;
      goto fail_lsaRankList;
    }
    CUmemAllocationProp memProp = {};
#if defined(HIP_VMM_UNCACHED_MEMORY)
    memProp.type = hipMemAllocationTypeUncached;
#else
    memProp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
#endif
    memProp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    memProp.requestedHandleType = ncclCuMemHandleType;
    memProp.location.id = comm->cudaDev;
    CUCHECKGOTO(cuMemGetAllocationGranularity(&devr->granularity, &memProp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED), ret,
                fail_lsaRankList);

    devr->bigSize = computeBigSize(comm);
    INFO(NCCL_INIT, "Symmetric VA size=%ldGB", (long)devr->bigSize >> 30);

    ncclSpaceConstruct(&devr->bigSpace);
  } else {
    devr->bigSize = 1; // proxy-only: marks devrState as initialized
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    // RCCL: the non-sym (host API) path routes co-located peers through CE/IPC
    // over the full node-local team, which the gcd-based consecutive LSA
    // team above cannot represent. Reuse the lsaTeam* fields for this team.
    // Without MNNVL or cross-clique P2P the LSA domain is exactly the node-local ranks, so the team can alias the
    // domain list. With MNNVL (AMD scale-up fabric under HIP_FABRIC_API) the domain is the fabric clique and can
    // span nodes, so narrow it back to the node-local ranks first (sym path keeps the clique-wide domain).
    // diagnostics/p2p.cc (ncclDiagP2pBuildRankSet) also reads lsaDomainRankList and therefore probes node-local
    // peers on non-sym MNNVL comms after this narrowing; that is intentional.
    if (comm->localRanks <= 0 || comm->localRankToRank == nullptr || devr->lsaDomainRankList == nullptr) {
      // Host-only / mock communicators have no node-local rank map yet.
      devr->lsaTeamSize = 0;
      devr->lsaTeamSelf = 0;
      devr->nLsaTeams = 0;
      devr->lsaTeamRankList = nullptr;
      return ncclSuccess;
    }
    if (comm->MNNVL || comm->p2pCrossClique) {
      int* nodeRanks = nullptr;
      ret = ncclCalloc(&nodeRanks, comm->localRanks);
      if (ret != ncclSuccess) {
        devr->bigSize = 0;
        goto fail_lsaRankList;
      }
      memcpy(nodeRanks, comm->localRankToRank, comm->localRanks * sizeof(nodeRanks[0]));
      free(devr->lsaDomainRankList);
      devr->lsaDomainRankList = nodeRanks;
      devr->lsaDomainSize = comm->localRanks;
      devr->lsaDomainSelf = comm->localRank;
    }
    devr->lsaTeamSize = devr->lsaDomainSize;
    devr->lsaTeamSelf = devr->lsaDomainSelf;
    devr->nLsaTeams = comm->nRanks / devr->lsaTeamSize;
    // Part of lsaDomainRankList, so it is not free'd separately.
    devr->lsaTeamRankList = devr->lsaDomainRankList;
#endif
  }
  return ncclSuccess;

fail_lsaRankList:
  free(devr->lsaDomainRankList);
  devr->lsaDomainRankList = nullptr;
  return ret;
}

static ncclResult_t symTeamDestroyAll(struct ncclComm* comm); // Further down
static void symMemoryDestroy(struct ncclComm* comm, struct ncclDevrMemory* mem); // Further down
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
static ncclResult_t windowDeregisterNonSym(struct ncclComm* comm, struct ncclWindow_vidmem* winDev,
                                           bool forceCleanup = false); // Further down
#endif

static bool symHasCountedCftMemory(struct ncclDevrState* devr) {
  for (struct ncclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
    if (mem->winFlags & NCCL_WIN_CFT_COUNTED) return true;
  }
  return false;
}

ncclResult_t ncclDevrFinalize(struct ncclComm* comm) {
  struct ncclDevrState* devr = &comm->devrState;
  cudaStream_t stream;
  ncclResult_t ret = ncclSuccess;
  ncclResult_t fatalRet = ncclSuccess;
  cudaStreamCaptureMode captureMode = cudaStreamCaptureModeRelaxed;
  if (devr->bigSize == 0) return ncclSuccess;

  CUDACHECKIGNORE(cudaThreadExchangeStreamCaptureMode(&captureMode));
  CUDACHECKIGNORE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  while (!ncclIntruQueueEmpty(&devr->regTaskQueue)) {
    struct ncclDevrRegTask* task = ncclIntruQueueDequeue(&devr->regTaskQueue);
    free(task);
  }

  // During abort or any other cases, users might not call deregister API for
  // symmetric window objects, we need to destroy all remaining window objects
  // that are not deregistered by user to avoid memory leaks here.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // RCCL: non-sym windows aren't backed by the symmetric VMM machinery, so drain
  // them through the matching non-sym deregister instead of symWindowDestroy.
  if (!comm->symmetricSupport) {
    while (devr->winSortedCount > 0) {
      int before = devr->winSortedCount;
      struct ncclDevrWindow* win = devr->winSorted[0].win;
      NCCLCHECKIGNORE(windowDeregisterNonSym(comm, win->vidmem, /*forceCleanup=*/true), ret);
      // forceCleanup drops the entry on every failure path past the lookup; this
      // guard keeps the drain finite if the lookup itself ever fails.
      if (devr->winSortedCount >= before) {
        listRemove(devr->winSorted, &devr->winSortedCount, 0);
      }
    }
  } else
#endif
  {
    while (devr->winSortedCount > 0) {
      struct ncclDevrWindow* win = devr->winSorted[0].win;
      NCCLCHECKIGNORE(symWindowDestroy(comm, win->vidmem, stream), ret);
    }
    CUDACHECKIGNORE(cudaStreamSynchronize(stream));
  }

  if (comm->symmetricSupport) {
    NCCLCHECKIGNORE(symTeamDestroyAll(comm), ret);
    { // delete windowTable
      struct ncclDevCommWindowTable* tableDev = devr->windowTable;
      while (tableDev != nullptr) {
        struct ncclDevCommWindowTable* tableHost;
        if (ncclSuccess != ncclShadowPoolToHost(&devr->shadows, tableDev, &tableHost)) break;
        struct ncclDevCommWindowTable* next = tableHost->next;
        ncclShadowPoolFree(&devr->shadows, tableDev, stream);
        tableDev = next;
      }
      CUDACHECKIGNORE(cudaStreamSynchronize(stream));
    }
    // Drain memories whose owning windows were never explicitly destroyed
    // (e.g. resource windows created by ncclDevCommCreate when the caller
    // skips the matching ncclDevCommDestroy). Without this, every per-rank
    // cuMemMap slice inside lsaFlatBase is still live when cuMemAddressFree
    // is called below, and HIP returns hipErrorInvalidValue (AICOMRCCL-835).
    if (devr->memHead != nullptr) {
      int leftover = 0;
      for (struct ncclDevrMemory* m = devr->memHead; m != nullptr; m = m->next) leftover++;
      INFO(NCCL_INIT, "ncclDevrFinalize: draining %d leftover device-API memory record(s)", leftover);
    }
    while (devr->memHead != nullptr) {
      symMemoryDestroy(comm, devr->memHead);
    }
    if (devr->lsaFlatBase != nullptr) {
      // The drain above unmapped every per-rank slice via symMemoryDestroy,
      // so this is now expected to succeed. Surface failures instead of
      // masking with CUCHECKIGNORE — a regression in the drain path should
      // not be silently swallowed (AICOMRCCL-835).
      // Temporary ROCM-30633 skip (gfx1250 or NCCL_CUMEM_SKIP_FREE=1); see rcclSkipLsaFlatAddressFree in alloc.h.
      CUdeviceptr flatAddr = reinterpret_cast<CUdeviceptr>(devr->lsaFlatBase);
      size_t flatBytes = devr->lsaDomainSize * devr->bigSize;
      devr->lsaFlatBase = nullptr;
      if (!rcclSkipLsaFlatAddressFree()) {
        CUCHECKGOTO(cuMemAddressFree(flatAddr, flatBytes), fatalRet, cleanup);
      } else {
        INFO(NCCL_INIT, "ncclDevrFinalize: skipping lsaFlatBase cuMemAddressFree "
             "(temporary gfx1250/NCCL_CUMEM_SKIP_FREE; VA unreclaimed until exit)");
      }
    }
    ncclSpaceDestruct(&devr->bigSpace);
  }

cleanup:
  // RCCL: shadows is constructed unconditionally in ncclDevrInitOnce; destruct
  // is safe whether or not it ever held pages (hbits==0 shortcuts the cleanup).
  ncclShadowPoolDestruct(&devr->shadows, stream);

  CUDACHECKIGNORE(cudaStreamDestroy(stream));
  CUDACHECKIGNORE(cudaThreadExchangeStreamCaptureMode(&captureMode));
  // devr->lsaTeamRankList is part of devr->lsaDomainRankList so we don't free it separately.
  free(devr->lsaDomainRankList);
  free(devr->winSorted);
  return fatalRet;
}

////////////////////////////////////////////////////////////////////////////////

// Message layout used for P2P-domain all-gather (one per rank per segment).
struct symLsaMessage {
  union {
    CUmemGenericAllocationHandle memHandle;
    CUmemFabricHandle fabricHandle;
  };
  CUmemLocationType type;
  size_t segmentSize;
  // RCCL: 1 when this rank holds the creating POSIX fd for the segment.
  int hostExportable;
  // RCCL: how this segment is shared; selects the memHandle (POSIX fd via proxy) or fabricHandle arm.
  CUmemAllocationHandleType handleType;
};

static bool symLsaRanksShareHost(struct ncclComm* comm, int lsaRankA, int lsaRankB) {
  const int* ranks = comm->devrState.lsaDomainRankList;
  return comm->peerInfo[ranks[lsaRankA]].hostHash == comm->peerInfo[ranks[lsaRankB]].hostHash;
}

// RCCL: a POSIX fd only travels over the proxy's local socket, so a POSIX segment cannot reach another host.
static bool symPeerSharesHost(struct ncclComm* comm, int lsaRank) {
  return symLsaRanksShareHost(comm, lsaRank, comm->devrState.lsaDomainSelf);
}

// RCCL: decided from the gathered messages, so every LSA rank refuses together instead of some waiting at the
// closing barrier. A segment the importer maps from its own handle is never fetched.
static ncclResult_t symLsaRefusePosixAcrossHosts(struct ncclComm* comm, const symLsaMessage* messages, int maxSegments,
                                                 const int* segmentCounts) {
  struct ncclDevrState* devr = &comm->devrState;
  for (int r = 0; r < devr->lsaDomainSize; r++) {
    for (int segment = 0; segment < segmentCounts[r]; segment++) {
      const symLsaMessage* msg = messages + r * maxSegments + segment;
      if (msg->handleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) continue;
      for (int importer = 0; importer < devr->lsaDomainSize; importer++) {
        if (importer == r || symLsaRanksShareHost(comm, importer, r)) continue;
        if (segment < segmentCounts[importer] && ncclParamSymReuseSysmemHandles() && ncclSymIsHostSegment(msg->type)) {
          continue;
        }
        WARN("Symmetric window: LSA rank %d shares segment %d as a POSIX fd, which cannot reach LSA rank %d on another "
             "host; allocate it with CU_MEM_HANDLE_TYPE_FABRIC",
             r, segment, importer);
        return ncclInvalidUsage;
      }
    }
  }
  return ncclSuccess;
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
// RCCL: a segment whose properties cannot be read counts as POSIX, so the refusal is still agreed on.
static bool symHasPosixSegment(const CUmemGenericAllocationHandle* memHandles, int numSegments) {
  for (int segment = 0; segment < numSegments; segment++) {
    CUmemAllocationProp prop;
    if (cuMemGetAllocationPropertiesFromHandle(&prop, memHandles[segment]) != CUDA_SUCCESS) return true;
    if (rcclShareableHandleType(prop) == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) return true;
  }
  return false;
}
#endif

static ncclResult_t symMemorySetAccessForVASegment(struct ncclComm* comm, symLsaMessage* message, CUdeviceptr addr) {
  CUmemAccessDesc accessDesc;
  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = comm->cudaDev;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUCHECK(cuMemSetAccess(addr, message->segmentSize, &accessDesc, 1));
  return ncclSuccess;
}

// RCCL: fills type, size and handle type, plus the handle a peer's proxy exports for a POSIX segment; exports nothing.
static ncclResult_t symMemoryDescribeSegmentHandle(symLsaMessage* msg, CUmemGenericAllocationHandle memHandle,
                                                   size_t segmentSize) {
  ncclResult_t ret = ncclSuccess;
  CUmemAllocationProp prop;
  CUCHECKGOTO(cuMemGetAllocationPropertiesFromHandle(&prop, memHandle), ret, fail);
  msg->type = prop.location.type;
  msg->segmentSize = segmentSize;
  msg->handleType = rcclShareableHandleType(prop);
  if (msg->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) msg->memHandle = memHandle;
fail:
  return ret;
}

static ncclResult_t symMemoryExportSegmentHandle(struct ncclComm* comm, symLsaMessage* msg,
                                                 CUmemGenericAllocationHandle memHandle, size_t segmentSize) {
  ncclResult_t ret = ncclSuccess;
  NCCLCHECKGOTO(symMemoryDescribeSegmentHandle(msg, memHandle, segmentSize), ret, fail); // RCCL: shared with GIN-only.
  if (msg->handleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    CUCHECKGOTO(cuMemExportToShareableHandle(&msg->fabricHandle, memHandle, msg->handleType, 0), ret, fail);
  }
fail:
  return ret;
}

// RCCL: names the peer and the step, so the first failing GPU pair can be found by matching ranks' logs.
static void symMemoryWarnSegmentFailure(struct ncclComm* comm, int r, int segment, const symLsaMessage* msg,
                                        bool reuseLocal, const char* step, CUdeviceptr addr) {
  if (comm->peerInfo == nullptr || comm->devrState.lsaDomainRankList == nullptr) {
    WARN("Symmetric window: %s failed for segment %d of LSA rank %d", step, segment, r);
    return;
  }
  const struct ncclPeerInfo* self = comm->peerInfo + comm->rank;
  const struct ncclPeerInfo* peer = comm->peerInfo + comm->devrState.lsaDomainRankList[r];
  const char* handle = "unknown";
  if (reuseLocal) {
    handle = "local";
  } else if (msg->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
    handle = "fabric";
  } else if (msg->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    handle = "POSIX fd";
  }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  WARN("Symmetric window: %s failed for segment %d of LSA rank %d (rank %d, busId %lx, hostHash %lx, fabric accel %u "
       "from accel %u), %zu bytes, %s handle, at %p",
       step, segment, r, peer->rank, peer->busId, peer->hostHash, peer->fabricInfo.acceleratorId,
       self->fabricInfo.acceleratorId, msg->segmentSize, handle, reinterpret_cast<void*>(addr));
#else
  WARN("Symmetric window: %s failed for segment %d of LSA rank %d (rank %d, busId %lx, hostHash %lx), %zu bytes, %s "
       "handle, at %p",
       step, segment, r, peer->rank, peer->busId, peer->hostHash, msg->segmentSize, handle,
       reinterpret_cast<void*>(addr));
#endif
}

static ncclResult_t symMemoryImportAndMapSegmentHandle(struct ncclComm* comm, int r, int segment, CUdeviceptr addr,
                                                       symLsaMessage* msg, CUmemGenericAllocationHandle memHandle,
                                                       bool reuseLocal) {
  ncclResult_t ret = ncclSuccess;
  CUmemGenericAllocationHandle impHandle;
  const char* step = "import";
  if (reuseLocal) {
    impHandle = memHandle;
  } else {
    if (msg->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      ncclIpcFd fd = NCCL_INVALID_IPC_FD;
      step = "fd fetch";
      NCCLCHECKGOTO(ncclProxyClientGetFdBlocking(comm, comm->devrState.lsaDomainRankList[r], msg, &fd), ret, fail);
      step = "import";
      CUCHECKGOTO(cuMemImportFromShareableHandle(&impHandle, reinterpret_cast<void*>((uintptr_t)fd),
                                                 CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR),
                  ret, fail);
      step = "fd close";
      SYSCHECKGOTO(ncclIpcFdClose(fd), "close", ret, fail);
    } else {
      CUCHECKGOTO(cuMemImportFromShareableHandle(&impHandle, (void*)&msg->fabricHandle, msg->handleType), ret, fail);
    }
  }
  step = "map";
  CUCHECKGOTO(cuMemMap(addr, msg->segmentSize, 0, impHandle, 0), ret, fail);
  // ROCr imports a fabric handle into the GPU only here, so a fabric import failure surfaces as "access".
  step = "access";
  NCCLCHECKGOTO(symMemorySetAccessForVASegment(comm, msg, addr), ret, fail);
  if (!reuseLocal) {
    step = "release";
    CUCHECKGOTO(cuMemRelease(impHandle), ret, fail);
  }
fail:
  if (ret != ncclSuccess) symMemoryWarnSegmentFailure(comm, r, segment, msg, reuseLocal, step, addr);
  return ret;
}

// RCCL: a peer can own a later host segment, so reuse the local handle only
// when that segment exists on this rank.
static ncclResult_t symMemoryImportAndMapSegmentsForRank(struct ncclComm* comm, int r, symLsaMessage* messages,
                                                         int maxSegments, int numSegments,
                                                         CUmemGenericAllocationHandle* memHandles, int nLocalHandles,
                                                         size_t bigOffset) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  uintptr_t base = reinterpret_cast<uintptr_t>(devr->lsaFlatBase);
  uintptr_t addr = base + r * devr->bigSize + bigOffset;
  for (int segment = 0; segment < numSegments; segment++) {
    symLsaMessage* msg = messages + r * maxSegments + segment;
    // memHandles is this rank's array. A peer can own a later host segment.
    bool reuseLocal = r == devr->lsaDomainSelf ||
                      (segment < nLocalHandles && ncclParamSymReuseSysmemHandles() &&
                       ncclSymIsHostSegment(msg->type));
    if (reuseLocal && segment >= nLocalHandles) {
      ret = ncclInternalError;
      goto fail;
    }
    if (r != devr->lsaDomainSelf && reuseLocal) {
      INFO(NCCL_REG, "Symmetric window reusing system-memory handle rank %d segment %d", r, segment);
    }
    CUmemGenericAllocationHandle handle = reuseLocal ? memHandles[segment] : (CUmemGenericAllocationHandle)0ULL;
    NCCLCHECKGOTO(symMemoryImportAndMapSegmentHandle(comm, r, segment, reinterpret_cast<CUdeviceptr>(addr), msg,
                                                     handle, reuseLocal),
                  ret, fail);
    addr += msg->segmentSize;
  }
fail:
  return ret;
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
// RCCL: lazily make the per-segment owner-fd table, every entry -1.
static ncclResult_t symMemoryEnsureHostOwnerFds(struct ncclDevrMemory* mem) {
  if (mem->hostOwnerFds != nullptr) return ncclSuccess;
  NCCLCHECK(ncclCalloc(&mem->hostOwnerFds, mem->numSegments));
  for (int s = 0; s < mem->numSegments; s++) mem->hostOwnerFds[s] = -1;
  return ncclSuccess;
}

// RCCL: an imported host handle cannot export a DMA-BUF, so NIC registration uses the owner's POSIX fd.
static ncclResult_t symMemoryGetHostOwnerFd(struct ncclComm* comm, struct ncclDevrMemory* mem, int segment,
                                            int owner, symLsaMessage* ownerMsg) {
  struct ncclDevrState* devr = &comm->devrState;
  if (owner < 0 || owner == devr->lsaDomainSelf || segment >= mem->numSegments ||
      ownerMsg->handleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR || !symPeerSharesHost(comm, owner)) {
    return ncclSuccess;
  }
  NCCLCHECK(symMemoryEnsureHostOwnerFds(mem));
  ncclIpcFd fd = NCCL_INVALID_IPC_FD;
  NCCLCHECK(ncclProxyClientGetFdBlocking(comm, devr->lsaDomainRankList[owner], ownerMsg, &fd));
  mem->hostOwnerFds[segment] = (int)fd;
  INFO(NCCL_REG, "Symmetric window segment %d: NIC registration uses host owner rank %d DMA-BUF fd", segment, owner);
  return ncclSuccess;
}
#endif

// RCCL: publishes the owner fds by VA so window registration can look them up.
static void symMemoryPublishHostOwnerFds(struct ncclDevrMemory* mem) {
  if (mem->hostOwnerFds == nullptr) return;
  uintptr_t va = (uintptr_t)mem->primaryAddr;
  for (int s = 0; s < mem->numSegments; s++) {
    if (mem->hostOwnerFds[s] >= 0) rcclHostSegmentFdRegister((void*)va, mem->segmentSizes[s], mem->hostOwnerFds[s]);
    va += mem->segmentSizes[s];
  }
}

// RCCL: unpublishes each owner fd before closing it, so a reused fd number never matches a stale entry.
static void symMemoryCloseHostOwnerFds(struct ncclDevrMemory* mem) {
  if (mem->hostOwnerFds == nullptr) return;
  for (int s = 0; s < mem->numSegments; s++) {
    if (mem->hostOwnerFds[s] < 0) continue;
    rcclHostSegmentFdDeregister(mem->hostOwnerFds[s]);
    (void)ncclIpcFdClose(mem->hostOwnerFds[s]);
  }
  free(mem->hostOwnerFds);
  mem->hostOwnerFds = nullptr;
}

// The flat VA space has one bigSize slot per P2P-domain rank. Slot r maps the memory exported by that rank at
// lsaFlatBase + r * bigSize.
//
// The regular LSA team occupies a contiguous subrange starting at lsaDomainSelf-lsaTeamSelf. Device windows bias their
// lsaFlatBase to the beginning of that subrange so ncclGetLsaPointer can use direct LSA-rank arithmetic, while
// ncclGetPeerPointer uses lsaPeerDelta4G to convert a world rank into an offset from the base.
static ncclResult_t symMemoryMapLsa(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  symLsaMessage* messages = nullptr;
  int* localHostFds = nullptr;
  int* segmentCounts = mem->lsaNumSegments; // filled from global allgather in symMemoryObtain
  int maxSegments = 0;
  const int numSegments = mem->numSegments;
  size_t* segmentSizes = mem->segmentSizes;
  // When LSA registration is not requested, do not import or map peer handles.
  const bool registerLsa = ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterLsa);
  bool needHostOwners = false;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // RCCL: a GIN-only hybrid window still exchanges messages so importers learn their host segments' owner fds.
  needHostOwners = !registerLsa && ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterGin) &&
                   ncclParamSymReuseSysmemHandles() && mem->globalHasSysmemSegment;
#endif
  const bool exchangeMessages = registerLsa || needHostOwners;

  for (int rank = 0; rank < devr->lsaDomainSize; rank++) {
    maxSegments = std::max(maxSegments, segmentCounts[rank]);
  }

  mem->hostOwnerFdStatus = ncclSuccess;

  NCCLCHECKGOTO(ncclCalloc(&messages, (size_t)devr->lsaDomainSize * maxSegments), ret, fail);
  // RCCL: without this table the allgather still runs, but the window fails on every rank rather than let a
  // creating rank borrow a peer's fd.
  if (ncclCalloc(&localHostFds, numSegments) == ncclSuccess) {
    for (int segment = 0; segment < numSegments; segment++) localHostFds[segment] = -1;
  }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  if (localHostFds == nullptr && ncclParamSymReuseSysmemHandles() && mem->globalHasSysmemSegment) {
    mem->hostOwnerFdStatus = ncclSystemError;
  }
#endif

  for (int segment = 0; segment < numSegments; segment++) {
    symLsaMessage* msg = messages + devr->lsaDomainSelf * maxSegments + segment;
    if (!exchangeMessages) {
      // The local handle is reused directly, so only its segment size is needed.
      msg->segmentSize = segmentSizes[segment];
    } else {
      if (registerLsa) {
        NCCLCHECKGOTO(symMemoryExportSegmentHandle(comm, msg, mem->memHandles[segment], segmentSizes[segment]), ret,
                      fail);
      } else { // RCCL: a GIN-only window only fetches host owner fds, so nothing is exported for peers to import.
        NCCLCHECKGOTO(symMemoryDescribeSegmentHandle(msg, mem->memHandles[segment], segmentSizes[segment]), ret, fail);
      }
      INFO(NCCL_REG, "[%d] Segment %d, Type : %d, numSegments : %d, Segment size : %ld, memHandle : %lld",
           devr->lsaDomainSelf, segment, msg->type, numSegments, msg->segmentSize, msg->memHandle);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
      // RCCL: imported host handles fail this export. The creating rank's fd is what GIN can register.
      if (localHostFds != nullptr && ncclParamSymReuseSysmemHandles() && ncclSymIsHostSegment(msg->type) &&
          msg->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
          mem->memHandles[segment] != 0) {
        int fd = -1;
        CUresult st =
          cuMemExportToShareableHandle(&fd, mem->memHandles[segment], CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
        if (st == CUDA_SUCCESS && fd >= 0) {
          msg->hostExportable = 1;
          localHostFds[segment] = fd;
        }
      }
#endif
    }
  }

  if (exchangeMessages) {
    NCCLCHECKGOTO(bootstrapIntraNodeAllGather(comm->bootstrap, devr->lsaDomainRankList, devr->lsaDomainSelf,
                                              devr->lsaDomainSize, messages, sizeof(symLsaMessage) * maxSegments),
                  ret, fail);
  }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // RCCL: give every rank the one host owner's segment type; scan maxSegments so all ranks agree.
  if (ncclParamSymReuseSysmemHandles()) {
    for (int segment = 0; segment < maxSegments; segment++) {
      int nHost = 0, nDevice = 0;
      CUmemLocationType hostType = CU_MEM_LOCATION_TYPE_DEVICE;
      for (int r = 0; r < devr->lsaDomainSize; r++) {
        if (segment >= segmentCounts[r]) continue;
        CUmemLocationType type = messages[r * maxSegments + segment].type;
        if (ncclSymIsHostSegment(type)) {
          nHost++;
          hostType = type;
        } else {
          nDevice++;
        }
      }
      if (nHost > 1 && nDevice > 0) {
        WARN("Symmetric LSA segment %d mixes host and device owners", segment);
        // RCCL: decided from gathered messages, so symMemoryObtain can share it with other LSA domains.
        mem->hostOwnerFdStatus = ncclInvalidUsage;
        goto leave;
      }
      if (nHost == 1) {
        for (int r = 0; r < devr->lsaDomainSize; r++) {
          if (segment >= segmentCounts[r]) continue;
          messages[r * maxSegments + segment].type = hostType;
        }
      }
      // RCCL: a rank that exported its own fd registers it. With one same-host exporter (fds cannot cross hosts),
      // other ranks import its fd, as an imported handle cannot export; with several it could be a peer's pages.
      int exporter = -1, nExporters = 0;
      for (int r = 0; r < devr->lsaDomainSize; r++) {
        if (segment >= segmentCounts[r] || !messages[r * maxSegments + segment].hostExportable) continue;
        if (r != devr->lsaDomainSelf && !symPeerSharesHost(comm, r)) continue;
        if (nExporters++ == 0) exporter = r;
      }
      if (segment < numSegments && localHostFds != nullptr && localHostFds[segment] >= 0) {
        if (mem->hostOwnerFdStatus == ncclSuccess) mem->hostOwnerFdStatus = symMemoryEnsureHostOwnerFds(mem);
        if (mem->hostOwnerFds != nullptr) {
          mem->hostOwnerFds[segment] = localHostFds[segment];
          localHostFds[segment] = -1;
          INFO(NCCL_REG, "Symmetric window segment %d: NIC registration uses the local host allocation fd", segment);
        }
      } else if (nExporters == 1) {
        // RCCL: no fallback to a non-exporter. Its proxy would repeat the failed export and never reply.
        if (mem->hostOwnerFdStatus == ncclSuccess) {
          mem->hostOwnerFdStatus =
            symMemoryGetHostOwnerFd(comm, mem, segment, exporter, messages + exporter * maxSegments + segment);
        }
      }
    }
  }
#endif

  if (registerLsa) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    // RCCL: the whole LSA domain refuses together and maps nothing; symMemoryObtain shares the refusal with other
    // domains, which would otherwise go on into the next communicator-wide step and hang.
    ncclResult_t refused = symLsaRefusePosixAcrossHosts(comm, messages, maxSegments, segmentCounts);
    if (refused != ncclSuccess) {
      mem->hostOwnerFdStatus = refused;
      goto leave;
    }
#else
    NCCLCHECKGOTO(symLsaRefusePosixAcrossHosts(comm, messages, maxSegments, segmentCounts), ret, fail);
#endif
  }

  if (devr->lsaFlatBase == nullptr) {
    // Create on first need.
    CUdeviceptr addr;
    CUCHECKGOTO(cuMemAddressReserve(&addr, devr->lsaDomainSize * devr->bigSize, NCCL_MAX_PAGE_SIZE, 0, 0), ret, fail);
    devr->lsaFlatBase = reinterpret_cast<void*>(addr);
  }

  if (!registerLsa) {
    NCCLCHECKGOTO(symMemoryImportAndMapSegmentsForRank(comm, devr->lsaDomainSelf, messages, maxSegments, numSegments,
                                                       mem->memHandles, mem->numSegments, mem->bigOffset),
                  ret, fail);
  } else {
    for (int r = 0; r < devr->lsaDomainSize; r++) {
      NCCLCHECKGOTO(symMemoryImportAndMapSegmentsForRank(comm, r, messages, maxSegments, segmentCounts[r],
                                                         mem->memHandles, mem->numSegments, mem->bigOffset),
                    ret, fail);
    }
    // Ensure everyone has imported my mem handles.
    NCCLCHECKGOTO(bootstrapIntraNodeBarrier(comm->bootstrap, devr->lsaDomainRankList, devr->lsaDomainSelf,
                                            devr->lsaDomainSize, 0xbeef),
                  ret, fail);
  }
leave:
  if (localHostFds != nullptr) { // RCCL: close host fds this rank exported but did not keep.
    for (int s = 0; s < numSegments; s++) {
      if (localHostFds[s] >= 0) (void)ncclIpcFdClose(localHostFds[s]);
    }
    free(localHostFds);
  }
  free(messages);
  return ret;
fail:
  goto leave;
}

static ncclResult_t symBindTeamMemory(struct ncclComm* comm, struct ncclDevrTeam* tm, struct ncclDevrMemory* mem) {
  if (ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterLsa) && comm->nvlsSupport &&
      tm->mcPartition.ptr != nullptr) {
#if CUDART_VERSION >= 12010
      // Multimem teams are currently unsupported for memory containing CPU-backed physical segments
    if (mem->globalHasSysmemSegment) {
      INFO(NCCL_NVLS, "Skipping bind multicast for maxGlobalNumSegments = %d, big=%lx, team {%d x %d}",
           mem->maxGlobalNumSegments, mem->bigOffset, tm->team.nRanks, tm->team.stride);
    } else {
      INFO(NCCL_NVLS, "Binding multicast memory at big=%lx size=%zu to team {%d x %d}", mem->bigOffset, mem->lsaMinSize,
           tm->team.nRanks, tm->team.stride);
      enum ncclMcBindStatus status;
      NCCLCHECK(ncclMcPartitionTryBindAddr(&tm->mcPartition, mem->bigOffset,
                                           reinterpret_cast<CUdeviceptr>(mem->primaryAddr), mem->lsaMinSize, &status));
      // Symmetric memory has no unregistered fallback, so a rejected bind is fatal here.
      if (status != ncclMcBindStatusOk) {
        WARN("Failed to bind multicast memory at big=%lx size=%zu to team {%d x %d}", mem->bigOffset, mem->lsaMinSize,
             tm->team.nRanks, tm->team.stride);
        return status == ncclMcBindStatusNoSupport ? ncclInvalidUsage : ncclUnhandledCudaError;
      }
    }
#endif
  }
  return ncclSuccess;
}

static ncclResult_t symUnbindTeamMemory(struct ncclComm* comm, struct ncclDevrTeam* tm, struct ncclDevrMemory* mem) {
  if (ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterLsa) && comm->nvlsSupport &&
      tm->mcPartition.ptr != nullptr && !mem->globalHasSysmemSegment) {
#if CUDART_VERSION >= 12010
    NCCLCHECK(ncclMcPartitionUnbind(&tm->mcPartition, mem->bigOffset, mem->lsaMinSize));
#endif
  }
  return ncclSuccess;
}

// Whether the team is exactly the comm's NVLS local ranks, and so can bind into the slice
// the NVLS transport reserved for it. Both lists are in ascending comm-rank order.
static bool symTeamIsNvlsDomain(struct ncclComm* comm, struct ncclDevrTeam* t) {
  return comm->devrState.nvlsMcPartition.ptr != nullptr && t->team.nRanks == comm->localRanks &&
         memcmp(t->worldRankList, comm->localRankToRank, t->team.nRanks * sizeof(int)) == 0;
}

// Caller must barrier the team afterward unless *needBarrier == false on return.
ncclResult_t symTeamObtain(struct ncclComm* comm, struct ncclTeam team, bool multimem, bool counted, bool cftUc,
                           bool cftMc, struct ncclDevrTeam** outTeam, bool* needBarrier) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  struct ncclDevrTeam* t = devr->teamHead;
  if (needBarrier != nullptr) *needBarrier = false;
  bool teamIsNew = false;

  while (true) {
    if (t == nullptr) {
      teamIsNew = true;
      t = (struct ncclDevrTeam*)malloc(sizeof(struct ncclDevrTeam) + team.nRanks * sizeof(int));
      t->team = team;
      t->mcGroup = nullptr;
      t->mcPartition = {};
      t->ucLeId[0] = t->ucLeId[1] = NCCL_LE_ID_INVALID;
      t->mcLeId[0] = t->mcLeId[1] = NCCL_LE_ID_INVALID;
      for (int i = 0; i < team.nRanks; i++) {
        t->worldRankList[i] = comm->rank + (i - team.rank) * team.stride;
      }
      break;
    } else if (t->team.rank == team.rank && t->team.nRanks == team.nRanks && t->team.stride == team.stride) {
      bool needsMultimem = multimem && t->mcPartition.ptr == nullptr;
      bool needsCft =
        (cftUc && t->ucLeId[counted] == NCCL_LE_ID_INVALID) || (cftMc && t->mcLeId[counted] == NCCL_LE_ID_INVALID);
      if (!needsMultimem && !needsCft) {
        if (outTeam) *outTeam = t;
        return ncclSuccess;
      }
      break; // Need to enable multimem and/or LEs
    } else {
      t = t->next;
    }
  }

  if (multimem) {
    if (!comm->nvlsSupport) {
      WARN("Multicast support requested for team but none available on system.");
      ret = ncclInvalidArgument;
      goto fail;
    } else {
#if CUDART_VERSION >= 12010
      // Either way the team gets one bigSize partition, so a memory's bigOffset is also
      // its offset within the partition (see ncclDevrState::nvlsMcPartition).
      if (symTeamIsNvlsDomain(comm, t)) {
        t->mcPartition = devr->nvlsMcPartition;
        INFO(NCCL_NVLS, "Team {%d x %d} shares the NVLS transport's MC group %llx", team.nRanks, team.stride,
             t->mcPartition.mcHandle);
      } else {
        struct ncclMcRequest request = {devr->bigSize, NCCL_MAX_PAGE_SIZE};
        struct ncclMcRankSet ranks = {team.rank, team.nRanks, t->worldRankList};
        NCCLCHECKGOTO(ncclMcGroupBuildPartitions(comm, &ranks, &request, 1, &t->mcGroup, &t->mcPartition), ret, fail);
      }

      // Bind new team with all existing memories.
      for (struct ncclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
        NCCLCHECKGOTO(symBindTeamMemory(comm, t, mem), ret, fail_mcGroup_mems);
      }
      if (needBarrier != nullptr) *needBarrier = true;

      if (false) {
        // Error labels:
      fail_mcGroup_mems:
        for (struct ncclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
          symUnbindTeamMemory(comm, t, mem);
        }
        NCCLCHECKIGNORE(ncclMcGroupDestroy(&t->mcGroup), ret);
        t->mcPartition = {};
        goto fail; // silence unused label warning
      }
#else
      goto fail; // silence unused label warning
#endif
    }
  }

  if (cftUc && t->ucLeId[counted] == NCCL_LE_ID_INVALID) {
    NCCLCHECKGOTO(symTeamObtainUcLe(comm, t, devr, needBarrier, counted), ret, fail);
  }
  if (cftMc && t->mcLeId[counted] == NCCL_LE_ID_INVALID) {
    NCCLCHECKGOTO(symTeamObtainMcLe(comm, t, devr, needBarrier, counted), ret, fail);
  }

  if (teamIsNew) {
    // Add to list
    t->next = devr->teamHead;
    devr->teamHead = t;
  }
  if (outTeam) *outTeam = t;
  return ret;

fail:
  if (teamIsNew) free(t);
  return ret;
}

static ncclResult_t symTeamDestroyAll(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  while (devr->teamHead != nullptr) {
    struct ncclDevrTeam* t = devr->teamHead;
    devr->teamHead = t->next;
    bool hasLe = false;
    hasLe |= t->mcLeId[0] != NCCL_LE_ID_INVALID || t->mcLeId[1] != NCCL_LE_ID_INVALID;
    if (t->mcPartition.ptr != nullptr || hasLe) {
      for (struct ncclDevrMemory* m = devr->memHead; m != nullptr; m = m->next) {
        symUnbindTeamMemory(comm, t, m);
        for (int i = 0; i <= 1; i++) {
          NCCLCHECKIGNORE(symUnbindTeamLe(comm, m, t->mcLeId[i]), ret);
        }
      }
    }
#if CUDART_VERSION >= 12010
    // No-op (mcGroup == NULL) for a team bound into the NVLS transport's group.
    NCCLCHECKIGNORE(ncclMcGroupDestroy(&t->mcGroup), ret);
#endif
#if CUDA_VERSION >= 13030
    bool relMcLeIds = false;
    for (int i = 0; i <= 1; i++) {
      if (t->mcLeId[i] != NCCL_LE_ID_INVALID) {
        // Each rank owns its own local MC reference (created by rank 0, imported by others).
        CUCHECKIGNORE(cuLogicalEndpointDestroy(t->mcLeId[i]));
        relMcLeIds = true;
      }
    }
    if (relMcLeIds) {
      ncclCftLeId mcLeIdBase = t->mcLeId[0] != NCCL_LE_ID_INVALID ? t->mcLeId[0] : t->mcLeId[1] - 1;
      CUCHECKIGNORE(cuLogicalEndpointIdRelease(mcLeIdBase, 2));
    }
#endif
    free(t);
  }

  bool relUcLeIds = false;
  for (int i = 0; i <= 1; i++) {
    struct ncclDevrStateCftUc* cftUc = &devr->le[i];
    if (cftUc->baseId != NCCL_LE_ID_INVALID) {
      ncclCftLeId leUcSelf = cftUc->baseId + devr->cftSelf;
      for (struct ncclDevrMemory* m = devr->memHead; m != nullptr; m = m->next) {
        NCCLCHECKIGNORE(symUnbindTeamLe(comm, m, leUcSelf), ret);
      }
#if CUDA_VERSION >= 13030
      for (int flatRank = 0; flatRank < devr->cftSize; flatRank++) {
        CUCHECKIGNORE(cuLogicalEndpointDestroy(cftUc->baseId + flatRank));
      }
#endif
      relUcLeIds = true;
    }
  }
  if (relUcLeIds) {
#if CUDA_VERSION >= 13030
    ncclCftLeId ucLeIdBase =
      devr->le[0].baseId != NCCL_LE_ID_INVALID ? devr->le[0].baseId : devr->le[1].baseId - devr->cftSize;
    CUCHECKIGNORE(cuLogicalEndpointIdRelease(ucLeIdBase, devr->cftSize * 2));
#endif
    devr->le[0].baseId = NCCL_LE_ID_INVALID;
    devr->le[1].baseId = NCCL_LE_ID_INVALID;
  }
  return ret;
}

static ncclResult_t symMemoryRegisterGin(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  ncclResult_t ret = ncclSuccess;
  int numSegmentsRegistered = 0;
  size_t offset = 0;

  if (!ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterGin)) {
    mem->numGinSegments = 1;
    return ncclSuccess;
  }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // One HIP DMA-BUF covers only the first segment, so GPU-only multi-segment
  // windows stay off GIN. A GIN-only window has no other path, so that case
  // still fails. Other windows stay usable for LSA collectives.
  // RCCL: a backend that registers per segment takes the window instead.
  if (mem->maxGlobalNumSegments > 1 && !mem->globalHasSysmemSegment &&
      !rcclDevrGinRegistersMultiSegment(comm, mem->minGlobalNumSegments, mem->maxGlobalNumSegments)) {
    if (mem->winFlags & NCCL_WIN_GIN_ONLY) {
      WARN("Window %p spans %d device-memory segments; GIN-only windows cannot be registered on HIP without a GIN "
           "proxy over an RMA backend that registers per segment",
           mem->primaryAddr, mem->maxGlobalNumSegments);
      ret = ncclInvalidUsage;
      goto fail;
    }
    INFO(NCCL_INIT, "Window %p spans %d device-memory segments; leaving it unregistered with GIN", mem->primaryAddr,
         mem->maxGlobalNumSegments);
    mem->numGinSegments = 0;
    return ncclSuccess;
  }
#endif

  NCCLCHECKGOTO(ncclDevrVerifySegmentLayouts(mem, comm), ret, fail);
  NCCLCHECKGOTO(ncclDevrBuildGinSegmentInfos(mem), ret, fail);

  for (int segment = 0; segment < mem->numGinSegments; segment++) {
    CUmemLocationType cuMemLocType = (CUmemLocationType)mem->ginSegmentInfos[segment].memType;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    int ptrType;
    bool needDmabuf;
#if NCCL_CUMEM_HOST_GATE
    // RCCL: an owner fd marks a host segment; an imported one reads as device here, so record it as host.
    if (mem->hostOwnerFds != nullptr && segment < mem->numSegments && mem->hostOwnerFds[segment] >= 0) {
      cuMemLocType = hipMemLocationTypeHost;
    }
#endif
    NCCLCHECKGOTO(
        rcclDevrGinSegmentRegType(mem->globalHasSysmemSegment, mem->maxGlobalNumSegments, &ptrType, &needDmabuf),
        ret, fail);
#else
    // CUDA HOST_NUMA is pin-able CPU pages (NCCL_PTR_HOST); device VMM is NCCL_PTR_CUDA.
    int ptrType = ncclSymIsHostSegment(cuMemLocType) ? NCCL_PTR_HOST : NCCL_PTR_CUDA;
    bool needDmabuf = mem->maxGlobalNumSegments > 1;
#endif
    // Device put-fence checks HOST_NUMA. Below 7.12 that enumerator is an int
    // #define, so a ternary with locType would not assign to hipMemLocationType.
    if (ncclSymIsHostSegment(cuMemLocType)) {
      cuMemLocType = static_cast<CUmemLocationType>(CU_MEM_LOCATION_TYPE_HOST_NUMA);
      mem->ginSegmentInfos[segment].memType = cuMemLocType;
    }
    // RCCL: one device window over several segments only gets here with a per-segment backend (checked above).
    bool ginMultiSeg = false;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    ginMultiSeg = (mem->maxGlobalNumSegments > 1) && !mem->globalHasSysmemSegment;
#endif
    if (ginMultiSeg) {
      NCCLCHECKGOTO(rcclGinRegisterMultiSeg(comm, mem->primaryAddr, mem->ginSegmentInfos[segment].segmentSize,
                                            mem->ginSegmentInfos[segment].ginHostWins,
                                            mem->ginSegmentInfos[segment].ginDevWins,
                                            mem->ginSegmentInfos[segment].ginWinGenerations, mem->winFlags, ptrType),
                    ret, fail);
    } else {
      NCCLCHECKGOTO(ncclGinRegister(comm, (char*)mem->primaryAddr + offset, mem->ginSegmentInfos[segment].segmentSize,
                                    mem->ginSegmentInfos[segment].ginHostWins, mem->ginSegmentInfos[segment].ginDevWins,
                                    mem->ginSegmentInfos[segment].ginWinGenerations, mem->winFlags, needDmabuf,
                                    ptrType),
                    ret, fail);
    }
    numSegmentsRegistered++;
    offset += mem->ginSegmentInfos[segment].segmentSize;
  }

  // Cache ginWins for the single segment case to avoid additional pointer dereference on the device
  if (mem->numGinSegments == 1) {
    for (int i = 0; i < NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS; i++) {
      mem->ginDevWins[i] = mem->ginSegmentInfos[0].ginDevWins[i];
      mem->ginHostWins[i] = mem->ginSegmentInfos[0].ginHostWins[i];
    }
  }
  return ret;
fail:
  for (int i = 0; mem->ginSegmentInfos != nullptr && i <= numSegmentsRegistered && i < mem->numGinSegments; i++) {
    (void)ncclGinDeregister(comm, mem->ginSegmentInfos[i].ginHostWins,
                            mem->ginSegmentInfos[i].ginWinGenerations);
  }
  free(mem->ginSegmentInfos);
  mem->ginSegmentInfos = nullptr;
  // Defensive only: mem-level ginHostWins/ginDevWins are populated solely by
  // the numGinSegments==1 cache copy above, which sits after the last goto fail.
  // ncclGinRegister writes ginSegmentInfos[seg].ginHostWins instead.
  for (int i = 0; i < NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS; i++) {
    mem->ginHostWins[i] = nullptr;
    mem->ginDevWins[i] = nullptr;
  }
  return ret;
}

static ncclResult_t symMemoryRegisterRma(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  if (!ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterRma)) return ncclSuccess;
  NCCLCHECK(ncclRmaProxyConnectOnce(comm));
  // RCCL: inputs are communicator-wide, so every rank takes the same branch and skips registration together.
  // Host segments register with owner fds, which only NCCL_SYM_REUSE_SYSMEM_HANDLES=1 publishes.
  if (mem->maxGlobalNumSegments == 1) {
    NCCLCHECK(ncclRmaProxyRegister(comm, mem->primaryAddr, mem->size, mem->rmaHostWins));
  } else if (rcclDevrRmaRegistersMultiSegment(comm, mem->minGlobalNumSegments, mem->maxGlobalNumSegments) &&
             (!mem->globalHasSysmemSegment || ncclParamSymReuseSysmemHandles())) {
    NCCLCHECK(rcclRmaProxyRegisterMultiSeg(comm, mem->primaryAddr, mem->size, mem->rmaHostWins));
  } else {
    INFO(NCCL_INIT, "Skipping RMA registration for window %p with %d..%d segments per rank", mem->primaryAddr,
         mem->minGlobalNumSegments, mem->maxGlobalNumSegments);
  }
  return ncclSuccess;
}

static void symMemoryUnregister(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  struct ncclDevrState* devr = &comm->devrState;
  if (devr->ginEnabled && mem->ginSegmentInfos != nullptr) {
    for (int segment = 0; segment < mem->numGinSegments; segment++) {
      (void)ncclGinDeregister(comm, mem->ginSegmentInfos[segment].ginHostWins,
                              mem->ginSegmentInfos[segment].ginWinGenerations);
    }
  }
  // rmaHostWins[0] is a reliable witness that register completed (same pattern
  // as windowRegisterNonSym / ncclCommWindowDeregister). Skip if connect/register
  // failed partway so deregister does not walk an unbound rmaCommCount.
  if (devr->rmaProxyEnabled && ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterRma) &&
      mem->rmaHostWins[0] != nullptr) {
    (void)ncclRmaProxyDeregister(comm, mem->rmaHostWins);
  }
}

// RCCL: undo a partial GIN activation; any GIN state on existing memories and windows came from it.
static void symGinActivationRollbackWindows(struct ncclDevrState* devr, cudaStream_t stream) {
  for (int i = 0; i < devr->winSortedCount; i++) {
    struct ncclDevrWindow* win = devr->winSorted[i].win;
    struct ncclWindow_vidmem* winHost;
    if (ncclShadowPoolToHost(&devr->shadows, win->vidmem, &winHost) != ncclSuccess) continue;
    if (winHost->ginMultiSegmentWins == nullptr) continue;
    (void)ncclShadowPoolFree(&devr->shadows, winHost->ginMultiSegmentWins, stream);
    winHost->ginMultiSegmentWins = nullptr;
    winHost->numSegments = 0;
    for (int c = 0; c < NCCL_GIN_MAX_CONNECTIONS; c++) winHost->ginWinsDefaultBackend[c] = nullptr;
    CUDACHECKIGNORE(
      cudaMemcpyAsync(win->vidmem, winHost, sizeof(struct ncclWindow_vidmem), cudaMemcpyHostToDevice, stream));
  }
}

static void symGinActivationRollbackMemories(struct ncclComm* comm) {
  struct ncclDevrState* devr = &comm->devrState;
  for (struct ncclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
    if (mem->ginSegmentInfos == nullptr) continue;
    for (int segment = 0; segment < mem->numGinSegments; segment++) {
      (void)ncclGinDeregister(comm, mem->ginSegmentInfos[segment].ginHostWins,
                              mem->ginSegmentInfos[segment].ginWinGenerations);
    }
    free(mem->ginSegmentInfos);
    mem->ginSegmentInfos = nullptr;
    mem->numGinSegments = 1;
    for (int i = 0; i < NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS; i++) {
      mem->ginHostWins[i] = nullptr;
      mem->ginDevWins[i] = nullptr;
    }
  }
  devr->ginEnabled = false;
}

static void symMemoryUnmapLsaRank(struct ncclDevrState* devr, struct ncclDevrMemory* mem, int rank) {
  uintptr_t base = reinterpret_cast<uintptr_t>(devr->lsaFlatBase);
  uintptr_t addr = base + rank * devr->bigSize + mem->bigOffset;
  for (int idx = 0; idx < mem->lsaNumSegments[rank]; idx++) {
    CUdeviceptr tmpBase = nullptr;
    size_t tmpBaseSize = 0;
    CUCHECKIGNORE(cuMemGetAddressRange(&tmpBase, &tmpBaseSize, reinterpret_cast<CUdeviceptr>(addr)));
    CUCHECKIGNORE(cuMemUnmap(reinterpret_cast<CUdeviceptr>(addr), tmpBaseSize));
    addr = addr + tmpBaseSize;
  }
}

// Unmap LSA-flat slices created by symMemoryMapLsaTeam. Must run before
// ncclSpaceFree so a later obtain can remap the same bigOffset, and so
// ncclDevrFinalize's cuMemAddressFree does not see leftover mappings.
// Without LSA registration only our own rank's slice was mapped.
static void symMemoryUnmapLsaTeam(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  if (comm == nullptr || mem == nullptr || mem->lsaNumSegments == nullptr) return;
  struct ncclDevrState* devr = &comm->devrState;
  if (devr->lsaFlatBase == nullptr) return;
  if (ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterLsa)) {
    for (int r = 0; r < devr->lsaDomainSize; r++) {
      symMemoryUnmapLsaRank(devr, mem, r);
    }
  } else {
    symMemoryUnmapLsaRank(devr, mem, devr->lsaDomainSelf);
  }
}

// On success we take caller's reference on memHandle.
// Due to multicast binds for each pre-exiting team, this function requires
// caller do a world barrier before returning to user.
static ncclResult_t symMemoryObtain(struct ncclComm* comm, CUmemGenericAllocationHandle* memHandles, int numSegments,
                                    void* memAddr, size_t size, int winFlags, struct ncclDevrMemory** outMem,
                                    bool hasSysmemSegment = false) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  int64_t bigOffset = 0;
  struct segmentInfo {
    int numSegments;
    bool hasSysmemSegment;
    int registerMask;
    size_t totalSize;
    int hostCftMode;
    uint64_t candidateRegistryId; // invalidRegistryId if this rank has no compatible registration
    ncclResult_t ownerFdStatus;   // RCCL: re-gathered after the LSA map; see below
    bool hasPosixSegment;         // RCCL: only a POSIX-shared segment can make an MNNVL LSA domain refuse
  };
  struct segmentInfo* globalSegmentInfo = nullptr;
  bool ucBound = false;
  bool counted = winFlags & NCCL_WIN_CFT_COUNTED;

  if (counted && size > (256ULL << 30)) {
    WARN("Window size exceeded limit of 256GB for CFT Counted.");
    return ncclInvalidUsage;
  }

  struct ncclDevrMemory* mem = nullptr;
  constexpr uint64_t invalidRegistryId = UINT64_MAX;
  uint64_t candidateRegistryId = invalidRegistryId;
  uint64_t registryId = invalidRegistryId;
  int maxGlobalNumSegments = 0;
  int minGlobalNumSegments = numSegments;
  bool globalHasSysmemSegment = false;
  bool globalHasPosixSegment = false;

  // Look for an existing registration of the same backing allocation with compatible flags. memHead
  // is head-pushed, so the first match is the most recent one, which is the choice most likely to be
  // shared by the other ranks. This is only a candidate: reuse requires all ranks to agree below.
  for (struct ncclDevrMemory* m = devr->memHead; m != nullptr; m = m->next) {
    if (m->primaryAddr != memAddr || m->size != size || m->numSegments != numSegments || m->winFlags != winFlags) {
      continue;
    }
    // Check if all memHandles that [memAddr, memAddr + size] spans also match
    if (std::equal(m->memHandles, m->memHandles + numSegments, memHandles)) {
      mem = m;
      candidateRegistryId = m->registryId;
      break;
    }
  }

  NCCLCHECKGOTO(ncclCalloc(&globalSegmentInfo, comm->nRanks), ret, fail);

  // We need max segments and global sysmem info to selectively disable some features
  globalSegmentInfo[comm->rank].numSegments = numSegments;
  globalSegmentInfo[comm->rank].hasSysmemSegment = hasSysmemSegment;
  globalSegmentInfo[comm->rank].registerMask = ncclDevrRegisterMaskFromWinFlags(winFlags);
  globalSegmentInfo[comm->rank].totalSize = size;
  globalSegmentInfo[comm->rank].hostCftMode = comm->config.hostCftMode;
  globalSegmentInfo[comm->rank].candidateRegistryId = candidateRegistryId;
  globalSegmentInfo[comm->rank].ownerFdStatus = ncclSuccess;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  if (comm->MNNVL && ncclDevrWinRegEnabled(winFlags, ncclDevrRegisterLsa)) {
    globalSegmentInfo[comm->rank].hasPosixSegment = symHasPosixSegment(memHandles, numSegments);
  }
#endif
  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, globalSegmentInfo, sizeof(*globalSegmentInfo)), ret,
                fail_global_segment_info);
  for (int r = 0; r < comm->nRanks; r++) {
    if (globalSegmentInfo[r].registerMask != globalSegmentInfo[comm->rank].registerMask) {
      WARN("Window registration capabilities disagree between rank %d and rank %d", comm->rank, r);
      ret = ncclInvalidUsage;
      goto fail_global_segment_info;
    }
    if (maxGlobalNumSegments < globalSegmentInfo[r].numSegments) {
      maxGlobalNumSegments = globalSegmentInfo[r].numSegments;
    }
    // RCCL: RMA registration requires the same segment count on every rank.
    minGlobalNumSegments = std::min(minGlobalNumSegments, globalSegmentInfo[r].numSegments);
    if (globalSegmentInfo[r].hasSysmemSegment) globalHasSysmemSegment = true;
    if (globalSegmentInfo[r].hasPosixSegment) globalHasPosixSegment = true;
    // Reuse only if every rank found the same registration. A rank which found none has
    // mem == nullptr already, so its invalidRegistryId only has to veto reuse on the others.
    if (globalSegmentInfo[r].candidateRegistryId != candidateRegistryId) mem = nullptr;
    if (globalSegmentInfo[r].hostCftMode != comm->config.hostCftMode) {
      WARN("Communicator ranks have mismatched hostCftMode configuration.");
      ret = ncclInvalidArgument;
      goto fail_global_segment_info;
    }
  }

  if (mem != nullptr) {
    // The decision is unanimous, so all ranks skip the create path's LSA-team collectives.
    for (int segment = 0; segment < numSegments; segment++) {
      CUCHECKIGNORE(cuMemRelease(memHandles[segment]));
    }
    goto exit;
  }

  // Consumed before any fallible create work so that all ranks taking this branch consume the same
  // id, keeping the counter in lockstep even if a rank fails below.
  registryId = devr->nextRegistryId++;

  // New memory.
  NCCLCHECKGOTO(ncclCalloc(&mem, 1), ret, fail_mem);
  NCCLCHECKGOTO(ncclCalloc(&mem->memHandles, numSegments), ret, fail_mem);
  memcpy(mem->memHandles, memHandles, sizeof(*mem->memHandles) * numSegments);
  mem->registryId = registryId;
  mem->primaryAddr = memAddr;
  mem->size = size;
  mem->winFlags = winFlags;
  mem->hasSysmemSegment = hasSysmemSegment;
  mem->numSegments = numSegments;
  mem->maxGlobalNumSegments = maxGlobalNumSegments;
  mem->minGlobalNumSegments = minGlobalNumSegments;
  mem->globalHasSysmemSegment = globalHasSysmemSegment;

  NCCLCHECKGOTO(ncclCalloc(&mem->segmentSizes, numSegments), ret, fail_mem);
  NCCLCHECKGOTO(ncclDevrPopulateSegmentSizes(mem, numSegments), ret, fail_mem);

  NCCLCHECKGOTO(ncclCalloc(&mem->lsaNumSegments, devr->lsaDomainSize), ret, fail_mem);
  mem->lsaMinSize = size;
  mem->lsaMaxSize = size;
  for (int r = 0; r < devr->lsaDomainSize; r++) {
    int rank = devr->lsaDomainRankList[r];
    mem->lsaNumSegments[r] = globalSegmentInfo[rank].numSegments;
    mem->lsaMinSize = std::min(mem->lsaMinSize, globalSegmentInfo[rank].totalSize);
    mem->lsaMaxSize = std::max(mem->lsaMaxSize, globalSegmentInfo[rank].totalSize);
  }

  // Use the max size across P2P-domain ranks so every mapped rank allocates the
  // same extent at this offset, including for asymmetric windows.
  NCCLCHECKGOTO(ncclSpaceAlloc(&devr->bigSpace, devr->bigSize, mem->lsaMaxSize, devr->granularity, &bigOffset), ret,
                fail_mem);
  mem->bigOffset = bigOffset;

  // Map LSA-accessible unicast addresses into flat VA space.
  NCCLCHECKGOTO(symMemoryMapLsa(comm, mem), ret, fail_mem_space);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // RCCL: owner-fd failures are rank-local and mixed-owner rejects or MNNVL LSA refusals per domain (cross-clique
  // implies MNNVL), so all ranks agree on them; else peers hang in the next collective (team setup, window, GIN).
  if ((globalHasSysmemSegment && ncclParamSymReuseSysmemHandles()) ||
      (comm->MNNVL && globalHasPosixSegment && ncclDevrWinRegEnabled(winFlags, ncclDevrRegisterLsa))) {
    globalSegmentInfo[comm->rank].ownerFdStatus = mem->hostOwnerFdStatus;
    NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, globalSegmentInfo, sizeof(*globalSegmentInfo)), ret,
                  fail_mem_space);
    for (int r = 0; r < comm->nRanks && mem->hostOwnerFdStatus == ncclSuccess; r++) {
      if (globalSegmentInfo[r].ownerFdStatus != ncclSuccess) {
        WARN("Symmetric window: rank %d could not set up its symmetric segments", r);
        mem->hostOwnerFdStatus = globalSegmentInfo[r].ownerFdStatus;
      }
    }
  }
#endif
  NCCLCHECKGOTO(mem->hostOwnerFdStatus, ret, fail_mem_space);

  // If our caller doesn't have a VA then use its LSA flat mapping.
  if (mem->primaryAddr == nullptr) {
    mem->primaryAddr = (char*)devr->lsaFlatBase + devr->lsaDomainSelf * devr->bigSize + mem->bigOffset;
  }
  symMemoryPublishHostOwnerFds(mem); // RCCL: primaryAddr is set, so registration can find the owner fds by VA.

  if (ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterCft) && comm->gpuCftSupport > 0) {
    ncclTeam_t ucTeam = ncclTeamCft(comm), mcTeam = ncclTeamCftMultimem(comm);
    if (comm->config.hostCftMode != ncclHostCftDisable) {
      // Add the UC and MC team to the teamHead list, and create the corresponding LEs.
      // In case of failure, "enable" will report the error, fallback will skip it.
      NOWARN(ret = symTeamObtain(comm, ucTeam, /*multimem=*/false, counted, /*uc=*/true, /*mc=*/false,
                                 /*outTeam=*/nullptr, /*needBarrier=*/nullptr),
             NCCL_INIT);
      if (ret != ncclSuccess && comm->config.hostCftMode == ncclHostCftEnable) {
        WARN("Failed to obtain the UC team");
        goto fail_mem_space_teams;
      }
      ret = ncclSuccess;

      if (comm->nvlsSupport && comm->gpuCftMulticastSupport) {
        NOWARN(ret = symTeamObtain(comm, mcTeam, /*multimem=*/false, counted, /*uc=*/false, /*mc=*/true,
                                   /*outTeam=*/nullptr, /*needBarrier=*/nullptr),
               NCCL_INIT);
        if (ret != ncclSuccess && comm->config.hostCftMode == ncclHostCftEnable) {
          WARN("Failed to obtain the MC team");
          goto fail_mem_space_teams;
        }
        ret = ncclSuccess;
      }
    }
  }

  // Bind new memory with each existing team.
  for (struct ncclDevrTeam* t = devr->teamHead; t != nullptr; t = t->next) {
    NCCLCHECKGOTO(symBindTeamMemory(comm, t, mem), ret, fail_mem_space_teams);
    if (ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterCft) && comm->gpuCftSupport) {
      // Only bind to the UC once, all teams share the same UC LE.
      if (t->ucLeId[counted] != NCCL_LE_ID_INVALID && !ucBound) {
        ncclCftLeId_t le = t->ucLeId[counted] + t->team.rank * t->team.stride;
        NCCLCHECKGOTO(symBindTeamLe(comm, mem, le), ret, fail_mem_space_teams);
        ucBound = true;
      }
      // Each team has a different MC LE, bind to all of them.
      if (t->mcLeId[counted] != NCCL_LE_ID_INVALID) {
        NCCLCHECKGOTO(symBindTeamLe(comm, mem, t->mcLeId[counted]), ret, fail_mem_space_teams);
      }
    }
  }

  // Add to the list of mems before GIN/RMA registration. Plugins such as Anvil SDMA resolve the
  // user VA through ncclDevrGetLsaSelfAddr, which only searches memHead (and the LSA flat range).
  // Registering after ncclDevCommCreate is legal, so the registered mem must be on the list before
  // GIN assignment. Unlink on the failure path.
  mem->next = devr->memHead;
  devr->memHead = mem;

  if (devr->ginEnabled) {
    NCCLCHECKGOTO(symMemoryRegisterGin(comm, mem), ret, fail_mem_space_teams);
  } else {
    // Default to single segment when GIN is not yet enabled.
    // This will be recomputed in ncclDevrCommCreateInternal when GIN is activated.
    mem->numGinSegments = 1;
  }

  // ginEnabled is set in ncclDevrCommCreateInternal, which might not be called for RMA proxy
  // so we introduce rmaProxyEnabled to track if RMA proxy is enabled
  devr->rmaProxyEnabled = ncclRmaProxyEnabled(comm);
  if (devr->rmaProxyEnabled) {
    NCCLCHECKGOTO(symMemoryRegisterRma(comm, mem), ret, fail_mem_space_teams);
  }

exit:
  mem->refCount += 1;
  *outMem = mem;
  free(globalSegmentInfo);
  return ret;

fail_mem_space_teams:
  symMemoryUnregister(comm, mem);
  {
    struct ncclDevrMemory** ptr = &devr->memHead;
    while (*ptr != nullptr && *ptr != mem) ptr = &(*ptr)->next;
    if (*ptr == mem) *ptr = mem->next;
  }
  for (struct ncclDevrTeam* t = devr->teamHead; t != nullptr; t = t->next) {
    symUnbindTeamMemory(comm, t, mem);
    if (ucBound) {
      ncclCftLeId_t baseLe = t->ucLeId[counted];
      ncclCftLeId_t le = baseLe == NCCL_LE_ID_INVALID ? NCCL_LE_ID_INVALID : baseLe + t->team.rank * t->team.stride;
      symUnbindTeamLe(comm, mem, le);
      ucBound = false;
    }
    symUnbindTeamLe(comm, mem, t->mcLeId[counted]);
  }
fail_mem_space:
  symMemoryUnmapLsaTeam(comm, mem);
  ncclSpaceFree(&devr->bigSpace, bigOffset, mem->lsaMaxSize);
fail_mem:
  if (mem != nullptr) {
    symMemoryCloseHostOwnerFds(mem); // RCCL: drop owner fds if mapping the window fails.
    free(mem->ginSegmentInfos);
    free(mem->memHandles);
    free(mem->segmentSizes);
    free(mem->lsaNumSegments);
  }
  free(mem);
fail_global_segment_info:
  free(globalSegmentInfo);
fail:
  return ret;
}

static void symMemoryDestroy(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  if (mem == nullptr) {
    return;
  }
  struct ncclDevrState* devr = &comm->devrState;
  struct ncclDevrMemory** memLink = &devr->memHead;
  while (*memLink != nullptr && *memLink != mem) {
    memLink = &(*memLink)->next;
  }
  // Membership check before any field access. The caller's error-path
  // fallthrough passes mem == nullptr, which already returned above. This
  // guards an explicit second destroy of a stale pointer: do not walk off a
  // drained memHead or repeat unmap/release/free.
  if (*memLink != mem) {
    return;
  }

  symMemoryUnregister(comm, mem);
  bool counted = mem->winFlags & NCCL_WIN_CFT_COUNTED;
  ncclCftLeId leUcSelf =
    devr->le[counted].baseId == NCCL_LE_ID_INVALID ? NCCL_LE_ID_INVALID : devr->le[counted].baseId + devr->cftSelf;
  symUnbindTeamLe(comm, mem, leUcSelf);
  for (struct ncclDevrTeam* t = devr->teamHead; t != nullptr; t = t->next) {
    symUnbindTeamMemory(comm, t, mem);
    symUnbindTeamLe(comm, mem, t->mcLeId[counted]);
  }
  symMemoryUnmapLsaTeam(comm, mem);

  ncclSpaceFree(&devr->bigSpace, mem->bigOffset, mem->lsaMaxSize);
  if (mem->allocTrackedBytes != 0) {
    ncclAllocUntrack(comm->cudaDev, mem->allocTrackedBytes, "symMemoryDestroy");
    mem->allocTrackedBytes = 0;
  }
  for (int segment = 0; segment < mem->numSegments; segment++) {
    CUCHECKIGNORE(cuMemRelease(mem->memHandles[segment]));
  }

  *memLink = mem->next; // Remove from list.

  symMemoryCloseHostOwnerFds(mem); // RCCL: close the owner fds published for this window.
  free(mem->ginSegmentInfos);
  free(mem->lsaNumSegments);
  free(mem->segmentSizes);
  free(mem->memHandles);
  free(mem);
}

// Backing registrations are shared by windows over the same allocation; the last
// reference tears the registration down. ncclDevrFinalize calls symMemoryDestroy
// directly to force-drain registrations regardless of outstanding references.
static void symMemoryDropRef(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  if (mem != nullptr && 0 == --mem->refCount) symMemoryDestroy(comm, mem);
}

static ncclResult_t symWindowTableInitOnce(struct ncclComm* comm, cudaStream_t stream) {
  struct ncclDevrState* devr = &comm->devrState;
  struct ncclDevCommWindowTable* tableDev = devr->windowTable;
  if (tableDev == nullptr) {
    // Create on first need.
    NCCLCHECK(ncclShadowPoolAlloc<ncclDevCommWindowTable>(&devr->shadows, &tableDev, nullptr, stream));
    devr->windowTable = tableDev;
  }
  return ncclSuccess;
}

static ncclResult_t symWindowInitGin(struct ncclDevrState* devr, struct ncclDevrMemory* mem,
                                     struct ncclWindow_vidmem* winDevHost, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  if (!ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterGin)) return ret;
  // Skipped HIP registration sets numGinSegments to 0. A non-zero count with
  // no segment infos is not that state and still goes through allocation.
  if (mem->numGinSegments == 0) {
    winDevHost->numSegments = 0;
    winDevHost->ginMultiSegmentWins = nullptr;
    return ncclSuccess;
  }
  struct ncclSegmentWindow* segmentWindowsDev;
  NCCLCHECK(ncclDevrAllocAndPopulateSegmentWindows(devr, mem, stream, &segmentWindowsDev));
  winDevHost->ginMultiSegmentWins = segmentWindowsDev;
  winDevHost->numSegments = mem->numGinSegments;
  for (int i = 0; i < NCCL_GIN_MAX_CONNECTIONS; i++) {
    winDevHost->ginWinsDefaultBackend[i] = mem->ginDevWins[i];
  }
  return ret;
}

// Initialize metadata for addressing all LSA-capable peers, including peers outside the regular LSA team.
// ncclGetLsaPointer uses lsaFlatBase + lsaTeamRank*stride4G, while ncclGetPeerPointer uses the more general
// world-rank-indexed lsaPeerDelta4G table, whose entries are signed 4-GiB offsets from lsaFlatBase. An invalid entry
// identifies a peer requiring GIN.
static ncclResult_t symLsaPeerDelta4GInitOnce(struct ncclComm* comm, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  int* peerDelta4GDev = nullptr;
  int* peerDelta4GHost = nullptr;
  if (devr->lsaPeerDelta4GDev != nullptr) return ncclSuccess;
  int lsaDomainTeamRank0 = devr->lsaDomainSelf - devr->lsaTeamSelf;
  int stride4G = devr->bigSize >> 32;

  NCCLCHECKGOTO(ncclShadowPoolAlloc(&devr->shadows, sizeof(int) * comm->nRanks, (void**)&peerDelta4GDev,
                                    (void**)&peerDelta4GHost, stream),
                ret, fail);
  for (int r = 0; r < comm->nRanks; r++) peerDelta4GHost[r] = NCCL_LSA_PEER_DELTA4G_INVALID;
  for (int r = 0; r < devr->lsaDomainSize; r++) {
    peerDelta4GHost[devr->lsaDomainRankList[r]] = (r - lsaDomainTeamRank0) * stride4G;
  }
  CUDACHECKGOTO(cudaMemcpyAsync(peerDelta4GDev, peerDelta4GHost, sizeof(int) * comm->nRanks, cudaMemcpyHostToDevice,
                                stream),
                ret, fail);

  devr->lsaPeerDelta4GDev = peerDelta4GDev;
  return ncclSuccess;

fail:
  if (peerDelta4GDev != nullptr) NCCLCHECKIGNORE(ncclShadowPoolFree(&devr->shadows, peerDelta4GDev, stream), ret);
  return ret;
}

// On success we take callers reference on `mem`.
static ncclResult_t symWindowCreate(struct ncclComm* comm, struct ncclDevrMemory* mem, size_t memOffset, void* userPtr,
                                    size_t userSize, int winFlags, void* localReg, struct ncclWindow_vidmem** outWinDev,
                                    struct ncclDevrWindow** outWin, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  uintptr_t userAddr = reinterpret_cast<uintptr_t>(userPtr);
  struct ncclDevrState* devr = &comm->devrState;
  struct ncclDevrWindow* win = nullptr;
  struct ncclWindow_vidmem* winDev = nullptr;
  struct ncclWindow_vidmem* winDevHost = nullptr;
  struct ncclDevCommWindowTable* unpublishedTable = nullptr;
  struct ncclDevCommWindowTable* tableDev = nullptr;
  struct ncclDevCommWindowTable::Entry* stagedEntry = nullptr;
  struct ncclDevCommWindowTable** stagedNext = nullptr;

  if (outWinDev) *outWinDev = nullptr;
  if (outWin) *outWin = nullptr;

  NCCLCHECK(symLsaPeerDelta4GInitOnce(comm, stream));

  win = (struct ncclDevrWindow*)malloc(sizeof(struct ncclDevrWindow));
  if (win == nullptr) {
    ret = ncclSystemError;
    goto fail;
  }
  memset(win, 0, sizeof(*win));
  win->memory = mem;
  win->size = userSize;
  win->bigOffset = mem->bigOffset + memOffset;
  win->winFlags = winFlags;
  win->localRegHandle = localReg;
  if (userPtr == nullptr) {
    // Null means caller has no VA and will use its P2P-domain slot.
    win->userPtr = userPtr = (char*)devr->lsaFlatBase + devr->lsaDomainSelf * devr->bigSize + mem->bigOffset;
    userAddr = reinterpret_cast<uintptr_t>(userPtr);
  } else {
    win->userPtr = userPtr;
  }

  NCCLCHECKGOTO(ncclShadowPoolAlloc(&devr->shadows, &winDev, &winDevHost, stream), ret, fail);
  win->vidmem = winDev;
  // The LSA team's base; no named local here, since the goto fail above may not jump past an initialisation.
  winDevHost->lsaFlatBase =
    (char*)devr->lsaFlatBase + (devr->lsaDomainSelf - devr->lsaTeamSelf) * devr->bigSize + win->bigOffset;
  winDevHost->mcOffset4K = win->bigOffset >> 12;
  winDevHost->stride4G = devr->bigSize >> 32;
  winDevHost->winFlags = winFlags;
  winDevHost->lsaRank = devr->lsaTeamSelf;
  winDevHost->cftFlatRank = devr->cftSelf;
  winDevHost->worldRank = comm->rank;
  winDevHost->lsaPeerDelta4G = devr->lsaPeerDelta4GDev;
  winDevHost->winHost = (void*)win;
  winDevHost->ginOffset4K = memOffset >> 12;
  winDevHost->ucLeIdBase = winFlags & NCCL_WIN_CFT_COUNTED ? devr->le[1].baseId : devr->le[0].baseId;
  if (devr->ginEnabled) {
    NCCLCHECKGOTO(symWindowInitGin(devr, mem, winDevHost, stream), ret, fail);
  }
  CUDACHECKGOTO(cudaMemcpyAsync(winDev, winDevHost, sizeof(struct ncclWindow_vidmem), cudaMemcpyHostToDevice, stream),
                ret, fail);

  NCCLCHECKGOTO(symWindowTableInitOnce(comm, stream), ret, fail); // ensure devr->windowTable exists
  tableDev = devr->windowTable;
  while (true) {
    struct ncclDevCommWindowTable* tableHost;
    NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, tableDev, &tableHost), ret, fail);
    int i = 0;
    while (i < 32 && tableHost->entries[i].window != nullptr) i += 1;
    if (i < 32) {
      // The async copy reads the host shadow, which outlives it; fail: clears the slot if the copy is not queued.
      stagedEntry = &tableHost->entries[i];
      stagedEntry->base = userAddr;
      stagedEntry->size = userSize;
      stagedEntry->window = winDev;
      CUDACHECKGOTO(cudaMemcpyAsync(&tableDev->entries[i], stagedEntry, sizeof(*stagedEntry), cudaMemcpyHostToDevice,
                                    stream),
                    ret, fail);
      stagedEntry = nullptr;
      break;
    }
    if (tableHost->next == nullptr) {
      NCCLCHECKGOTO(ncclShadowPoolAlloc<ncclDevCommWindowTable>(&devr->shadows, &unpublishedTable, nullptr, stream),
                    ret, fail);
      stagedNext = &tableHost->next;
      *stagedNext = unpublishedTable;
      CUDACHECKGOTO(cudaMemcpyAsync(&tableDev->next, stagedNext, sizeof(*stagedNext), cudaMemcpyHostToDevice, stream),
                    ret, fail);
      stagedNext = nullptr;
      unpublishedTable = nullptr;
    }
    tableDev = tableHost->next;
  }

  { // insert into winSorted[]
    int i = listFindSortedLub(&ncclDevrWindowSorted::userAddr, devr->winSorted, devr->winSortedCount, userAddr);
    struct ncclDevrWindowSorted winSort;
    winSort.userAddr = userAddr;
    winSort.size = userSize;
    winSort.win = win;
    listInsert(&devr->winSorted, &devr->winSortedCapacity, &devr->winSortedCount, i, winSort);
  }

  if (outWinDev) *outWinDev = winDev;
  if (outWin) *outWin = win;
  return ncclSuccess;

fail:
  if (stagedEntry != nullptr) *stagedEntry = {};
  if (stagedNext != nullptr) *stagedNext = nullptr;
  if (unpublishedTable != nullptr) {
    NCCLCHECKIGNORE(ncclShadowPoolFree(&devr->shadows, unpublishedTable, stream), ret);
  }
  if (winDevHost != nullptr && winDevHost->ginMultiSegmentWins != nullptr) {
    NCCLCHECKIGNORE(ncclShadowPoolFree(&devr->shadows, winDevHost->ginMultiSegmentWins, stream), ret);
  }
  if (winDev != nullptr) NCCLCHECKIGNORE(ncclShadowPoolFree(&devr->shadows, winDev, stream), ret);
  free(win);
  return ret;
}

static ncclResult_t symWindowDestroy(struct ncclComm* comm, struct ncclWindow_vidmem* winDev, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  struct ncclWindow_vidmem* winDevHost;
  struct ncclDevrWindow* winHost;

  NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, winDev, &winDevHost), ret, fail);
  winHost = (struct ncclDevrWindow*)winDevHost->winHost;

  symMemoryDropRef(comm, winHost->memory);

  {
    struct ncclDevCommWindowTable* tableDev = devr->windowTable;
    while (true) {
      struct ncclDevCommWindowTable* tableHost;
      NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, tableDev, &tableHost), ret, remove_winSorted);
      int i = 0;
      while (i < 32 && tableHost->entries[i].window != winDev) i += 1;
      if (i < 32) {
        memset(&tableHost->entries[i], 0, sizeof(tableHost->entries[i]));
        CUDACHECKGOTO(cudaMemsetAsync(&tableDev->entries[i], 0, sizeof(tableDev->entries[i]), stream), ret,
                      remove_winSorted);
        break;
      }
      if (tableHost->next == nullptr) break; // Error didn't find window in table
      tableDev = tableHost->next;
    }
  }

  if (winDevHost->ginMultiSegmentWins != nullptr) {
    NCCLCHECKGOTO(ncclShadowPoolFree(&devr->shadows, winDevHost->ginMultiSegmentWins, stream), ret, remove_winSorted);
  }

  NCCLCHECKGOTO(ncclShadowPoolFree(&devr->shadows, winDev, stream), ret, remove_winSorted);

remove_winSorted:
  // Every checked call above jumps here, then winHost is freed. Deregister
  // first so those exits still release the registration the caller handed off.
  NCCLCHECKIGNORE(ncclCommDeregister(comm, winHost->localRegHandle), ret);
  {
    uintptr_t userAddr = (uintptr_t)winHost->userPtr;
    int i = listFindSortedLub(&ncclDevrWindowSorted::userAddr, devr->winSorted, devr->winSortedCount, userAddr);
    i -= 1; // least upper bound is just after ours.

    // The same address may be registered by several windows, and their entries are contiguous
    // below the least upper bound, so scan that block for the window being destroyed.
    bool found = false;
    for (; i >= 0; --i) {
      if (devr->winSorted[i].userAddr != userAddr) break;
      if (devr->winSorted[i].win != winHost) continue;

      listRemove(devr->winSorted, &devr->winSortedCount, i);
      found = true;
      break;
    }

    if (!found) {
      WARN("Window %p not found in sorted window list.", winHost);
      if (ret == ncclSuccess) ret = ncclInternalError;
    }
  }
  // Remove the just deallocated window from the table storing the communicator pointer
  {
    std::lock_guard<std::mutex> lock(ncclWindowMapMutex);
    NCCLCHECKIGNORE(ncclIntruAddressMapRemove(&ncclWindowMap, winDev), ret);
  }

  free(winHost);
fail:
  return ret;
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
static void windowCloseIpcPeers(struct ncclComm* comm, struct ncclDevrWindow* win) {
  if (win->ipcPeerPtrsAllocBase == nullptr) return;
  ncclResult_t ignored = ncclSuccess;
  int teamSelf = comm->devrState.lsaTeamSelf;
  for (int r = 0; r < win->ipcPeerCount; r++) {
    if (r == teamSelf) continue;
    void* peerAllocBase = win->ipcPeerPtrsAllocBase[r];
    if (peerAllocBase == nullptr) continue;
    if (win->ipcPeerIsCuMem != nullptr && win->ipcPeerIsCuMem[r]) {
      // Match transport/p2p.cc: cross-process cuMem imports are freed with ncclCudaFree (retain +
      // release). ncclCuMemFreeAddr only unmaps and would leave the imported handle pinned.
      NCCLCHECKIGNORE(ncclCudaFree(peerAllocBase, comm->memManager), ignored);
    } else {
      CUDACHECKIGNORE(cudaIpcCloseMemHandle(peerAllocBase));
    }
  }
}

// RCCL: register a non-sym window. Mirrors upstream sym's two-stage shape:
//   (1) intra-node mapping via cudaIpcOpenMemHandle peer pointers, when
//       lsaTeamSize > 1.
//   (2) inter-node MR via ncclRmaProxyRegister, when hostRmaSupport and not
//       NCCL_RMA_DISABLE. Same call upstream issues from symMemoryRegisterRma.
static ncclResult_t windowRegisterNonSym(struct ncclComm* comm, void* userPtr, size_t userSize, int winFlags,
                                         void* localRegHandle, ncclWindow_t* outWinDev) {
  using ExchangeEntry = ncclDevrNonSymExchangeEntry;

  // Intra-node barrier tag for the non-sym window mapping handshake.
  static constexpr int kNonSymWindowBarrierTag = 0xbeed;

  struct ncclDevrState* devr = &comm->devrState;
  int teamSize = devr->lsaTeamSize;
  int teamSelf = devr->lsaTeamSelf;
  int* teamRankList = devr->lsaTeamRankList;

  bool doIpc = teamSize > 1;
  bool doRma = comm->hostRmaSupport && (teamSize < comm->nRanks) && !ncclParamRMADisable();

  struct ncclDevrWindow* win = nullptr;
  cudaStream_t stream = nullptr;
  struct ncclWindow_vidmem* winDev = nullptr;
  struct ncclWindow_vidmem* winDevHost = nullptr;
  ExchangeEntry* peers = nullptr;
  int openedCount = 0;
  // Held until every peer has imported, which the post-mapping barrier below establishes.
  CUmemGenericAllocationHandle localCuMemHandle = 0;
  bool haveLocalCuMemHandle = false;
  bool exportCuMem = false;

  win = (struct ncclDevrWindow*)malloc(sizeof(struct ncclDevrWindow));
  if (win == nullptr) goto fail;

  memset(win, 0, sizeof(*win));
  win->memory = nullptr;
  win->userPtr = userPtr;
  win->size = userSize;
  win->winFlags = winFlags;
  win->localRegHandle = localRegHandle;

  // Stage 1: intra-node mapping (analog of symMemoryMapLsaTeam).
  if (doIpc) {
    CUdeviceptr allocBase = 0;
    size_t allocSize = 0;
    CUdeviceptr userPtrCu = reinterpret_cast<CUdeviceptr>(userPtr);

    if (CUDA_SUCCESS != cuMemGetAddressRange(&allocBase, &allocSize, userPtrCu)) {
      WARN("windowRegisterNonSym: cuMemGetAddressRange failed for userPtr=%p", userPtr);
      goto fail;
    }
    size_t userOffset = reinterpret_cast<uintptr_t>(userPtr) - reinterpret_cast<uintptr_t>(allocBase);

    peers = (ExchangeEntry*)calloc(teamSize, sizeof(ExchangeEntry));
    if (peers == nullptr) goto fail;

    ExchangeEntry* mine = &peers[teamSelf];
    // Zero both arms. The one this rank does not fill must not be read back as a handle.
    memset(mine, 0, sizeof(*mine));
    // cudaIpcGetMemHandle rejects VMM/cuMem allocations, so probe for cuMem first and fall back to
    // legacy IPC only for real cudaMalloc buffers. cuMem export needs a POSIX fd handle; FABRIC
    // builds can't use this single-descriptor path.
    exportCuMem = false;
    if (ncclCuMemEnable() && ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
        CUPROBE(cuMemRetainAllocationHandle(&localCuMemHandle,
                                          reinterpret_cast<void*>(allocBase))) == CUDA_SUCCESS) {
      haveLocalCuMemHandle = true;
      const size_t retainedSize = allocSize;
      CUdeviceptr rangeBase = 0;
      size_t rangeSize = 0;
      const bool rangeOk =
          ncclCuMemGetAddressRange(userPtrCu, userSize, &rangeBase, &rangeSize, nullptr) == ncclSuccess;
      // rangeOk false means a later segment failed the walk after the retain succeeded: a
      // multi-segment window ExchangeEntry's single handle+size can't describe. Legacy IPC is no
      // fallback either — it would export only the first segment.
      if (!rangeOk || rangeSize > retainedSize) {
        WARN("windowRegisterNonSym: window at %p size=%zu spans multiple VMM segments (rangeOk=%d "
             "range %zu > segment %zu); this path publishes a single allocation handle and cannot "
             "describe it",
             userPtr, userSize, rangeOk ? 1 : 0, rangeSize, retainedSize);
        goto fail;
      }
      exportCuMem = true;
      allocBase = rangeBase;
      allocSize = rangeSize;
      userOffset = reinterpret_cast<uintptr_t>(userPtr) - reinterpret_cast<uintptr_t>(allocBase);
      mine->isCuMem = 1;
      memcpy(&mine->cuMemHandle, &localCuMemHandle, sizeof(mine->cuMemHandle));
    }
    if (!exportCuMem) {
      // RCCL: HIP keeps a failed cuMem probe above as the thread's last error
      if (ncclCuMemEnable() && ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        (void)cudaGetLastError();
      }
      cudaError_t cerr = cudaIpcGetMemHandle(&mine->handle, reinterpret_cast<void*>(allocBase));
      if (cerr != cudaSuccess) {
        WARN("windowRegisterNonSym: cudaIpcGetMemHandle failed: %s", cudaGetErrorString(cerr));
        goto fail;
      }
      mine->isCuMem = 0;
    }
    mine->allocSize = allocSize;
    mine->hostHash = comm->peerInfo[comm->rank].hostHash;
    mine->pidHash = comm->peerInfo[comm->rank].pidHash;
    mine->userOffset = userOffset;
    mine->userSize = userSize;

    if (ncclSuccess !=
        bootstrapIntraNodeAllGather(comm->bootstrap, teamRankList, teamSelf, teamSize, peers, sizeof(ExchangeEntry))) {
      WARN("windowRegisterNonSym: bootstrapIntraNodeAllGather failed");
      goto fail;
    }

    win->ipcPeerPtrs = (void**)calloc(teamSize, sizeof(void*));
    win->ipcPeerPtrsAllocBase = (void**)calloc(teamSize, sizeof(void*));
    win->ipcPeerIsCuMem = (uint8_t*)calloc(teamSize, sizeof(uint8_t));
    if (win->ipcPeerPtrs == nullptr || win->ipcPeerPtrsAllocBase == nullptr || win->ipcPeerIsCuMem == nullptr) {
      goto fail;
    }
    win->ipcPeerCount = teamSize;

    for (int r = 0; r < teamSize; r++) {
      bool sameProc = (peers[r].hostHash == peers[teamSelf].hostHash) && (peers[r].pidHash == peers[teamSelf].pidHash);
      if (r == teamSelf || sameProc) {
        // Same address space: self reuses userPtr; same-PID cross-thread
        // peers stay nullptr (MVP: no cross-thread peer mapping).
        if (r == teamSelf) {
          win->ipcPeerPtrsAllocBase[r] = reinterpret_cast<void*>(allocBase);
          win->ipcPeerPtrs[r] = userPtr;
        } else {
          win->ipcPeerPtrsAllocBase[r] = nullptr;
          win->ipcPeerPtrs[r] = nullptr;
        }
      } else {
        void* peerBase = nullptr;
        // Bound the LOCAL userSize against the peer's remaining allocation (ncclDevrGetLsaRankPtr
        // indexes the peer mapping by the local window size, not the peer's). Written as subtraction
        // so offset + size can't overflow past SIZE_MAX.
        if (peers[r].userOffset > peers[r].allocSize || userSize > peers[r].allocSize - peers[r].userOffset) {
          WARN("windowRegisterNonSym: peer %d userOffset=%zu with local userSize=%zu exceeds allocSize=%zu", r,
               peers[r].userOffset, userSize, peers[r].allocSize);
          goto fail;
        }
        if (peers[r].isCuMem) {
          // Re-decide on this rank's cuMem support. ncclP2pImportShareableBuffer falls through to
          // cudaIpcOpenMemHandle when ncclCuMemEnable() is false, and would then feed 8 bytes of
          // the peer's allocation handle into an 8-byte IPC union member.
          if (!ncclCuMemEnable() || ncclCuMemHandleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
            WARN("windowRegisterNonSym: peer %d exported cuMem but this rank cannot import it "
                 "(cuMemEnable=%d handleType=%d)",
                 r, ncclCuMemEnable() ? 1 : 0, (int)ncclCuMemHandleType);
            goto fail;
          }
          ncclIpcDesc ipcDesc;
          memset(&ipcDesc, 0, sizeof(ipcDesc));
          memcpy(&ipcDesc.cuDesc.data, &peers[r].cuMemHandle, sizeof(peers[r].cuMemHandle));
          // Match transport/net.cc: a resumable import has to be matched at resume against an
          // owner entry, and mem_manager.cc only publishes owners that allocated through
          // ncclP2pAllocateShareableBuffer. The exporter here registered a user buffer it never
          // allocated, so no such entry exists and resume would fail the window. Import as
          // Persist, with no owner, so ncclCommSuspend leaves the mapping alone.
          if (ncclSuccess != ncclP2pImportShareableBuffer(comm, teamRankList[r], peers[r].allocSize, &ipcDesc,
                                                          &peerBase, nullptr, ncclMemPersist)) {
            WARN("windowRegisterNonSym: ncclP2pImportShareableBuffer for teamRank=%d failed", r);
            goto fail;
          }
          win->ipcPeerIsCuMem[r] = 1; // branch taken, not the exporter's flag alone
        } else {
          cudaError_t orErr = cudaIpcOpenMemHandle(&peerBase, peers[r].handle, cudaIpcMemLazyEnablePeerAccess);
          if (orErr != cudaSuccess) {
            WARN("windowRegisterNonSym: cudaIpcOpenMemHandle for "
                 "teamRank=%d failed: %s",
                 r, cudaGetErrorString(orErr));
            goto fail;
          }
        }
        win->ipcPeerPtrsAllocBase[r] = peerBase;
        win->ipcPeerPtrs[r] = (char*)peerBase + peers[r].userOffset;
        openedCount += 1;
      }
    }
  }

  // Stage 2: inter-node MR (analog of symMemoryRegisterRma).
  if (doRma) {
    if (ncclSuccess != ncclRmaProxyConnectOnce(comm)) {
      WARN("windowRegisterNonSym: ncclRmaProxyConnectOnce failed");
      goto fail;
    }
    if (ncclSuccess != ncclRmaProxyRegister(comm, userPtr, userSize, win->rmaHostWins)) {
      WARN("windowRegisterNonSym: ncclRmaProxyRegister failed");
      goto fail;
    }
  }

  // Stage 3: encode the device-side handle as a shadow pool entry so the
  // kernel/CE resolves winHost via ncclShadowPoolToHost
  if (cudaSuccess != cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) {
    WARN("windowRegisterNonSym: cudaStreamCreateWithFlags failed");
    goto fail;
  }

  if (ncclSuccess != ncclShadowPoolAlloc(&devr->shadows, &winDev, &winDevHost, stream)) {
    WARN("windowRegisterNonSym: ncclShadowPoolAlloc failed");
    goto fail;
  }

  win->vidmem = winDev;
  memset(winDevHost, 0, sizeof(*winDevHost));
  winDevHost->lsaRank = teamSelf;
  winDevHost->worldRank = comm->rank;
  winDevHost->winHost = (void*)win;

  if (cudaSuccess != cudaMemcpyAsync(winDev, winDevHost, sizeof(*winDevHost), cudaMemcpyHostToDevice, stream)) {
    WARN("windowRegisterNonSym: cudaMemcpyAsync (window header) failed");
    goto fail;
  }

  {
    uintptr_t userAddr = reinterpret_cast<uintptr_t>(userPtr);
    int idx = listFindSortedLub(&ncclDevrWindowSorted::userAddr, devr->winSorted, devr->winSortedCount, userAddr);
    struct ncclDevrWindowSorted winSort;
    winSort.userAddr = userAddr;
    winSort.size = userSize;
    winSort.win = win;
    listInsert(&devr->winSorted, &devr->winSortedCapacity, &devr->winSortedCount, idx, winSort);
  }

  CUDACHECKIGNORE(cudaStreamSynchronize(stream));
  CUDACHECKIGNORE(cudaStreamDestroy(stream));
  stream = nullptr;

  if (doIpc) {
    // Intra-node sync; sym path uses bootstrapBarrier post-mapping.
    if (ncclSuccess !=
        bootstrapIntraNodeBarrier(comm->bootstrap, teamRankList, teamSelf, teamSize, kNonSymWindowBarrierTag)) {
      WARN("windowRegisterNonSym: bootstrapIntraNodeBarrier failed");
      // Revert listInsert before falling into shared cleanup.
      int i = listFindSortedLub(&ncclDevrWindowSorted::userAddr, devr->winSorted, devr->winSortedCount,
                                reinterpret_cast<uintptr_t>(userPtr));
      i -= 1;
      if (i >= 0) listRemove(devr->winSorted, &devr->winSortedCount, i);
      goto fail;
    }
  }

  if (haveLocalCuMemHandle) {
    CUCHECKIGNORE(cuMemRelease(localCuMemHandle));
    haveLocalCuMemHandle = false;
  }

  INFO(NCCL_INIT,
       "windowRegisterNonSym: backing=%s teamSize=%d nRanks=%d "
       "userPtr=%p size=%zu opened=%d hostRma=%d",
       doIpc ? "IPC" : (doRma ? "PROXY" : "LOCAL"), teamSize, comm->nRanks, userPtr, userSize, openedCount, (int)doRma);

  free(peers);
  *outWinDev = winDev;
  return ncclSuccess;

fail:
  if (win != nullptr) {
    // Undo proxy MR (rmaHostWins[0] is non-null only after register).
    if (win->rmaHostWins[0] != nullptr) {
      (void)ncclRmaProxyDeregister(comm, win->rmaHostWins);
    }

    windowCloseIpcPeers(comm, win);

    // Free the shadow-pool entry if it was allocated
    if (win->vidmem != nullptr) {
      if (stream == nullptr) {
        CUDACHECKIGNORE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      }
      (void)ncclShadowPoolFree(&devr->shadows, win->vidmem, stream);
    }
    free(win->ipcPeerPtrs);
    free(win->ipcPeerPtrsAllocBase);
    free(win->ipcPeerIsCuMem);
    free(win);
  }
  if (haveLocalCuMemHandle) CUCHECKIGNORE(cuMemRelease(localCuMemHandle));
  if (stream != nullptr) {
    CUDACHECKIGNORE(cudaStreamSynchronize(stream));
    CUDACHECKIGNORE(cudaStreamDestroy(stream));
  }
  free(peers);
  // localRegHandle is owned by caller's failure cleanup path.
  *outWinDev = nullptr;
  return ncclSystemError;
}
#endif

ncclResult_t ncclDevrWindowRegisterInGroup(struct ncclComm* comm, void* userPtr, size_t userSize, int winFlags,
                                           ncclWindow_t* outWinDev) {
  ncclResult_t ret = ncclSuccess;
  CUdeviceptr memAddr = 0;
  size_t memSize = 0;
  CUmemGenericAllocationHandle* memHandles = nullptr;
  size_t memOffset;
  struct ncclDevrMemory* mem = nullptr;
  cudaStream_t stream = nullptr;
  void* localRegHandle = nullptr;
  struct ncclDevrWindow* winHost = nullptr;
  int numSegments = 0;
  size_t offset = 0;
  bool hasSysmemSegment = false;
  cudaStreamCaptureMode captureMode = cudaStreamCaptureModeRelaxed;

  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&captureMode));

  if ((winFlags & NCCL_WIN_CFT_COUNTED) && !comm->gpuCftCountedSupport) {
    WARN("User requested COUNTED but the communicator does not support it");
    ret = ncclInvalidArgument;
    goto fail;
  }

  NCCLCHECKGOTO(ncclCommRegister(comm, userPtr, userSize, &localRegHandle), ret, fail);

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // RCCL: when sym VMM is unavailable (no cuMem), route through the non-sym
  // helper which lays out IPC for intra-node and proxy/GIN MR for inter-node
  if (!comm->symmetricSupport) {
    // Host VMM cannot use the non-symmetric IPC fallback; reject it before cudaIpcGetMemHandle.
    NCCLCHECKGOTO(rcclDevrProbeNonSymWindow(comm, userPtr, userSize, winFlags), ret, fail_locReg);
    NCCLCHECKGOTO(windowRegisterNonSym(comm, userPtr, userSize, winFlags, localRegHandle, outWinDev), ret, fail_locReg);
    CUDACHECKIGNORE(cudaThreadExchangeStreamCaptureMode(&captureMode));
    return ncclSuccess;
  }
#endif

  if (winFlags & NCCL_WIN_COLL_SYMMETRIC) {
    // Defer symmetric kernel init until at least one window with that flag exists.
    NCCLCHECKGOTO(ncclSymkInitOnce(comm), ret, fail_locReg);
  }

  // Get underlying cumem base address and number of mapped physical segments that userPtr spans
  NCCLCHECKGOTO(ncclCuMemGetAddressRange(reinterpret_cast<CUdeviceptr>(userPtr), userSize, &memAddr, &memSize,
                                         &numSegments, &hasSysmemSegment),
                ret, fail_locReg);
  NCCLCHECKGOTO(ncclCalloc(&memHandles, numSegments), ret, fail_locReg);

  NCCLCHECKGOTO(ncclDevrCheckRegistrationSupport(userPtr, userSize, comm, hasSysmemSegment, winFlags), ret,
                fail_locReg_memHandle);

  memOffset = reinterpret_cast<uintptr_t>(userPtr) - reinterpret_cast<uintptr_t>(memAddr);
  if (memOffset % NCCL_WIN_REQUIRED_ALIGNMENT != 0) {
    WARN("Window address must be suitably aligned.");
    ret = ncclInvalidArgument;
    goto fail_locReg_memHandle;
  }

  // Retain all handles and validate segment location types
  for (int segment = 0; segment < numSegments; segment++) {
    size_t baseSendSize;
    CUCHECKGOTO(cuMemGetAddressRange(nullptr, &baseSendSize,
                                     reinterpret_cast<CUdeviceptr>(reinterpret_cast<char*>(memAddr) + offset)),
                ret, fail_locReg_memHandle);
    CUCHECKGOTO(cuMemRetainAllocationHandle(&memHandles[segment], (void*)(reinterpret_cast<char*>(memAddr) + offset)),
                ret, fail_locReg_memHandle);
    CUmemAllocationProp prop;
    CUCHECKGOTO(cuMemGetAllocationPropertiesFromHandle(&prop, memHandles[segment]), ret, fail_locReg_memHandle);
    if (!ncclSymIsHostSegment(prop.location.type) && prop.location.type != CU_MEM_LOCATION_TYPE_DEVICE) {
      WARN(
        "Segment %d has unsupported location type %d. Symmetric memory currently only supports "
        "host (CU_MEM_LOCATION_TYPE_HOST_NUMA, or CU_MEM_LOCATION_TYPE_HOST on AMD) and CU_MEM_LOCATION_TYPE_DEVICE.",
        segment, (int)prop.location.type);
      ret = ncclInvalidArgument;
      goto fail_locReg_memHandle;
    }
    offset += baseSendSize;
  }

  // Trade cumem handles for ncclDevrMemory*
  NCCLCHECKGOTO(symMemoryObtain(comm, memHandles, numSegments, (void*)memAddr, memSize, winFlags, &mem,
                                hasSysmemSegment),
                ret, fail_locReg_memHandle);
  memset(memHandles, 0, numSegments * sizeof(*memHandles)); // symMemoryObtain took our reference

  CUDACHECKGOTO(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), ret, fail_locReg_memHandle_mem_stream);

  NCCLCHECKGOTO(symWindowCreate(comm, mem, memOffset, userPtr, userSize, winFlags, localRegHandle, outWinDev, &winHost,
                                stream),
                ret, fail_locReg_memHandle_mem_stream);
  mem = nullptr; // symWindowCreate took our reference
  localRegHandle = nullptr; // window owns the registration; destroy will deregister it

  CUDACHECKGOTO(cudaStreamSynchronize(stream), ret, fail_locReg_memHandle_mem_stream_win);

  // symMemoryObtain and symWindowCreate need a barrier.
  NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xbeef), ret,
                fail_locReg_memHandle_mem_stream_win);

  {
    std::lock_guard<std::mutex> lock(ncclWindowMapMutex);
    winHost->comm = comm;
    winHost->next = nullptr;
    NCCLCHECKGOTO(ncclIntruAddressMapInsert(&ncclWindowMap, *outWinDev, winHost), ret,
                  fail_locReg_memHandle_mem_stream_win);
    INFO(NCCL_ALLOC, "Inserted window %p into address map, ret=%d", *outWinDev, ret);
  }

  CUDACHECKIGNORE(cudaStreamDestroy(stream));
  free(memHandles);
  CUDACHECKIGNORE(cudaThreadExchangeStreamCaptureMode(&captureMode));
  return ret;

fail_locReg_memHandle_mem_stream_win:
  symWindowDestroy(comm, *outWinDev, stream);
  *outWinDev = nullptr;
  CUDACHECKIGNORE(cudaStreamSynchronize(stream));
fail_locReg_memHandle_mem_stream:
  // Stream create jumps here before assigning stream. Destroying a null
  // handle is the same call windowRegisterNonSym skips.
  if (stream != nullptr) {
    CUDACHECKIGNORE(cudaStreamDestroy(stream));
  }
  symMemoryDropRef(comm, mem);
fail_locReg_memHandle:
  for (int idx = 0; idx < numSegments; idx++) {
    if (memHandles[idx] != 0x0ULL) {
      CUCHECKIGNORE(cuMemRelease(memHandles[idx]));
    }
  }
  free(memHandles);
fail_locReg:
  if (localRegHandle != nullptr) ncclCommDeregister(comm, localRegHandle);
fail:
  CUDACHECKIGNORE(cudaThreadExchangeStreamCaptureMode(&captureMode));
  *outWinDev = nullptr;
  return ret;
}

static ncclResult_t deepCopyDevCommRequirements(struct ncclDevCommRequirements const* src,
                                                struct ncclDevCommRequirements** dst) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevResourceRequirements** dstRes;
  struct ncclTeamRequirements** dstTeam;

  NCCLCHECK(ncclCalloc(dst, 1));
  **dst = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;

  // Copy the entire struct now and update linked lists later.  Because of backwards compatibility, the source may
  // actually be smaller than the type would imply.
  memcpy(*dst, src, src->size);
  (*dst)->resourceRequirementsList = nullptr;
  (*dst)->teamRequirementsList = nullptr;
  (*dst)->ginCustomArray = nullptr;

  dstRes = &(*dst)->resourceRequirementsList;
  for (struct ncclDevResourceRequirements* rr = src->resourceRequirementsList; rr != nullptr; rr = rr->next) {
    NCCLCHECKGOTO(ncclCalloc(dstRes, 1), ret, fail);
    memcpy(*dstRes, rr, sizeof(struct ncclDevResourceRequirements));
    (*dstRes)->next = nullptr;
    dstRes = &(*dstRes)->next;
  }

  dstTeam = &(*dst)->teamRequirementsList;
  for (struct ncclTeamRequirements* tr = src->teamRequirementsList; tr != nullptr; tr = tr->next) {
    NCCLCHECKGOTO(ncclCalloc(dstTeam, 1), ret, fail);
    memcpy(*dstTeam, tr, sizeof(struct ncclTeamRequirements));
    (*dstTeam)->next = nullptr;
    dstTeam = &(*dstTeam)->next;
  }

  if ((*dst)->ginCustomArrayCount > 0 && src->ginCustomArray != nullptr) {
    NCCLCHECKGOTO(ncclCalloc(&(*dst)->ginCustomArray, (*dst)->ginCustomArrayCount), ret, fail);
    memcpy((*dst)->ginCustomArray, src->ginCustomArray, (*dst)->ginCustomArrayCount * sizeof(int));
  }

exit:
  return ret;
fail:
  freeDevCommRequirements(*dst);
  *dst = nullptr;
  goto exit;
}

void freeDevCommRequirements(struct ncclDevCommRequirements* reqs) {
  if (reqs) {
    while (reqs->resourceRequirementsList) {
      struct ncclDevResourceRequirements* rr_next = reqs->resourceRequirementsList->next;
      free(reqs->resourceRequirementsList);
      reqs->resourceRequirementsList = rr_next;
    }

    while (reqs->teamRequirementsList) {
      struct ncclTeamRequirements* tr_next = reqs->teamRequirementsList->next;
      free(reqs->teamRequirementsList);
      reqs->teamRequirementsList = tr_next;
    }

    free(reqs->ginCustomArray);
    free(reqs);
  }
}

bool ncclGinResourcesRequested(struct ncclDevCommRequirements const* reqs) {
  bool requestedGinResources = reqs->ginSignalCount > 0 || reqs->ginCounterCount > 0 || reqs->barrierCount > 0 ||
                               reqs->railGinBarrierCount > 0 || reqs->worldGinBarrierCount > 0;

  struct ncclDevResourceRequirements* node = reqs->resourceRequirementsList;
  while (!requestedGinResources && node != nullptr) {
    requestedGinResources = node->ginSignalCount > 0 || node->ginCounterCount > 0;
    node = node->next;
  }

  return requestedGinResources;
}

#if defined(NCCL_OS_LINUX)
#include "nccl_device/gin/gdaki/gin_gdaki_device_host_common.h"
static void ncclDevCommGdakiDump(void* handle) {
  struct ncclGinGdakiGPUContext ctx;
  if (cudaMemcpy(&ctx, handle, sizeof(ctx), cudaMemcpyDeviceToHost) == cudaSuccess) {
    printf("    GDAKI qp %p companion qp %p sink buffer lkey %x\n", ctx.gdqp, ctx.companion_gdqp, ctx.sink_buffer_lkey);
    printf("    GDAKI counters %p rkeys %p lkey %x offset %d\n", ctx.counters_table.buffer, ctx.counters_table.rkeys,
           ctx.counters_table.lkey, ctx.counters_table.offset);
    printf("    GDAKI signals  %p rkeys %p lkey %x offset %d\n", ctx.signals_table.buffer, ctx.signals_table.rkeys,
           ctx.signals_table.lkey, ctx.signals_table.offset);
  }
}

static void ncclDevCommEfaGdaDump(void* handle) {
  printf("    EFA_GDA handle %p\n", handle);
}

#include "nccl_device/gin/proxy/gin_proxy_device_host_common.h"
static void ncclDevCommProxyDump(void* handle) {
  ncclGinProxyGpuCtx_t ctx;
  if (cudaMemcpy(&ctx, handle, sizeof(ctx), cudaMemcpyDeviceToHost) == cudaSuccess) {
    printf("    PROXY nranks %d queue size %d queues %p\n", ctx.nranks, ctx.queueSize, ctx.queues);
    printf("    PROXY pis %p cis %p counters %p signals %p\n", ctx.pis, ctx.cis, ctx.counters, ctx.signals);
  }
}
#elif defined(NCCL_OS_WINDOWS)
static void ncclDevCommGdakiDump(void* handle) {
  printf("    GDAKI handle %p (detailed dump not available on Windows)\n", handle);
}
static void ncclDevCommEfaGdaDump(void* handle) {
  printf("    EFA_GDA handle %p (detailed dump not available on Windows)\n", handle);
}
static void ncclDevCommProxyDump(void* handle) {
  printf("    PROXY handle %p (detailed dump not available on Windows)\n", handle);
}
#endif /* !NCCL_OS_WINDOWS */

void ncclDevCommDump(struct ncclDevComm* devComm) {
  printf("**** Dev Comm Dump %p ****\n", devComm);
  printf(" Rank %d/%d CPC32 %d\n", devComm->rank, devComm->nRanks, devComm->nRanks_rcp32);
  printf(" LSA Rank %d/%d CPC32 %d\n", devComm->lsaRank, devComm->lsaSize, devComm->lsaSize_rcp32);
  printf(" CFT Rank %d/%d, CFT-MM Rank %d/%d\n", devComm->cftRank, devComm->cftSize, devComm->cftMultimemRank,
         devComm->cftMultimemSize);
  printf("\n");
  printf(" GIN\n");
  printf("  Connection stride %d\n", devComm->ginConnectionStride);
  printf("  Context stride %d\n", devComm->ginContextStride);
  printf("  Connections %d\n", devComm->ginConnectionCount);
  for (int c = 0; c < devComm->ginConnectionCount; c++) {
    printf("   [%d] %d %p\n", c, devComm->ginNetDeviceTypes[c], devComm->ginHandles[c]);
    if (devComm->ginNetDeviceTypes[c] == NCCL_GIN_TYPE_GDAKI) ncclDevCommGdakiDump(devComm->ginHandles[c]);
    if (devComm->ginNetDeviceTypes[c] == NCCL_GIN_TYPE_EFA_GDA) ncclDevCommEfaGdaDump(devComm->ginHandles[c]);
    if (devComm->ginNetDeviceTypes[c] == NCCL_GIN_TYPE_PROXY) ncclDevCommProxyDump(devComm->ginHandles[c]);
  }
  printf("  Signals  %d shadows %p\n", devComm->ginSignalCount, devComm->ginSignalShadows);
  printf("  Contexts %d\n", devComm->ginContextCount);
  printf("\n");
  printf(" Abort flag %p\n", devComm->abortFlag);
  printf(" LSA Barriers count %d handle %d\n", devComm->lsaBarrier.nBarriers, devComm->lsaBarrier.bufHandle);
  printf(" Hybrid Barriers count %d LSA handle %d GIN Rail Barrier signal0 %d GIN World Barrier signal0 %d\n",
         devComm->hybridLsaBarrier.nBarriers, devComm->hybridLsaBarrier.bufHandle,
         devComm->hybridRailGinBarrier.signal0, devComm->hybridDenseGinBarrier.signal0);
  printf(" GIN Rail Barrier signal0 %d\n", devComm->railGinBarrier.signal0);
  printf(" GIN World Barrier signal0 %d\n", devComm->worldGinBarrier.signal0);
}

ncclResult_t ncclDevrCommCreateInternal(struct ncclComm* comm, struct ncclDevCommRequirements* reqs,
                                        struct ncclDevComm* outDevComm, bool isInternal, uint32_t deviceCodeVersion) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  struct ncclTeam world = ncclTeamWorld(comm);
  struct ncclTeam lsa = ncclTeamInnerFactor(world, devr->lsaTeamSize);
  bool ginActivated = false;
  bool ginActivationDone = false;
  bool cftUcActivated = false;
  bool hasCountedCftMemory = symHasCountedCftMemory(devr);
  struct ncclDevrTeam* tmLsa;
  ncclTeam_t ucTeam, mcTeam;
  size_t bufSizeTotal;
  int nGinContextsRequested = reqs->ginContextCount;
  int ginSignalTotal = 0, ginCounterTotal = 0;
  struct ncclDevResourceRequirements* resReqsHead = reqs->resourceRequirementsList;
  struct ncclDevResourceRequirements lsaBarReq;
  struct ncclDevResourceRequirements hybridLsaBarrierReq;
  cudaStream_t stream = nullptr;
  struct ncclDevResourceRequirements railGinBarrierReq;
  struct ncclDevResourceRequirements hybridRailGinBarrierReq;
  struct ncclDevResourceRequirements hybridDenseGinBarrierReq;
  int ginStride, denseBarrierCount;
  ncclTeam_t denseGinTeam;
  struct ncclDevResourceRequirements worldGinBarrierReq;
  struct ncclGinBarrierReq ginBarrierReqs[4];
  struct ncclDevResourceRequirements cftBarReq;
  struct ncclDevResourceRequirements cftMcBarReq;
  CUmemGenericAllocationHandle memHandle = 0x0;
  struct ncclDevrMemory* mem = nullptr;
  struct ncclDevrWindow* win = nullptr;
  struct ncclWindow_vidmem* winHost = nullptr;
  size_t ginSignalShadowsOffset = 0;
  size_t ginAnvilNetSignalsOffset = 0;
  int nGinContextsTotal = nGinContextsRequested;
  bool ginDevCommSetupDone = false;
  void* outDevCommPreserve = nullptr;
  struct ncclDevComm outDevCommTmp;
  cudaStreamCaptureMode captureMode = cudaStreamCaptureModeRelaxed;
  struct ncclDevCommCompat* devCompat;
  NCCLCHECK(getNcclVersionCompat(deviceCodeVersion, &devCompat));

  // This function always operates on the current version of the ncclDevResourceRequirements structure, thanks
  // to the deepCopyDevCommRequirements() function, so version checks are not needed.  The data in reqs can also
  // be changed by this function, which is again OK thanks to the fact that it's not a user-supplied structure.
  ncclGinConnectionType_t requestedConnectionType = reqs->ginConnectionType;

  if (reqs->ginForceEnable) {
    INFO(NCCL_INIT, "ginForceEnable set to true, defaulting ginConnectionType to NCCL_GIN_CONNECTION_FULL");
    INFO(NCCL_INIT, "ginForceEnable is being deprecated in favor of explicitly setting ginConnectionType!");
    requestedConnectionType = NCCL_GIN_CONNECTION_FULL;
  }

  bool requestedGinResources = ncclGinResourcesRequested(reqs);
  if (requestedGinResources && requestedConnectionType == NCCL_GIN_CONNECTION_NONE) {
    WARN("User requested GIN resources but did not request GIN to be enabled!");
    return ncclInvalidArgument;
  }

  if (requestedConnectionType != NCCL_GIN_CONNECTION_NONE) {
    if (comm->globalGinSupport == NCCL_GIN_CONNECTION_NONE) {
      WARN("User requested GIN but not all ranks in the communicator support GIN");
      return ncclInvalidArgument;
    }
    if (requestedConnectionType == NCCL_GIN_CONNECTION_FULL) {
      if (comm->globalGinSupport == NCCL_GIN_CONNECTION_RAIL) {
        WARN("User requested GIN connection type NCCL_GIN_CONNECTION_FULL but the communicator supports only "
             "NCCL_GIN_CONNECTION_RAIL");
        return ncclInvalidArgument;
      }
    }
    ginActivated = !devr->ginEnabled;
  }

  if (reqs->worldGinBarrierCount > 0 && requestedConnectionType == NCCL_GIN_CONNECTION_RAIL) {
    WARN("Cannot create worldGinBarrier with NCCL_GIN_CONNECTION_RAIL.");
    return ncclInvalidArgument;
  }

  if (requestedConnectionType == NCCL_GIN_CONNECTION_CUSTOM_STRIDE && reqs->ginCustomStride == 0) {
    WARN("Cannot create DevComm with a GIN rank stride of 0. To disable GIN, set reqs->ginConnectionType to "
         "NCCL_GIN_CONNECTION_NONE.");
    return ncclInvalidUsage;
  }

  if (requestedConnectionType == NCCL_GIN_CONNECTION_CUSTOM_ARRAY) {
    if (reqs->ginCustomArrayCount < 0 || (reqs->ginCustomArrayCount > 0 && reqs->ginCustomArray == nullptr)) {
      WARN(
        "Cannot create DevComm with NCCL_GIN_CONNECTION_CUSTOM_ARRAY and ginCustomArrayCount %d and ginCustomArray %p.",
        reqs->ginCustomArrayCount, reqs->ginCustomArray);
      return ncclInvalidUsage;
    }
    if (reqs->barrierCount > 0 || reqs->railGinBarrierCount > 0 || reqs->worldGinBarrierCount > 0) {
      WARN("Cannot create GIN barriers with NCCL_GIN_CONNECTION_CUSTOM_ARRAY.");
      return ncclInvalidArgument;
    }
  }

  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&captureMode));

  if (ginActivated) {
    NCCLCHECKGOTO(ncclGinConnectOnce(comm), ret, fail);
    // RCCL: upstream latches ginEnabled before connect; keep it here on a sync.
    // A failed connect leaves ginCommCount stale or 0, and a retry must
    // reconnect rather than reach ncclGinDevCommSetup.
    devr->ginEnabled = true;
    // Register all preexisting memories with GIN. Update the windows later when
    // we have a stream.
    for (struct ncclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
      NCCLCHECKGOTO(symMemoryRegisterGin(comm, mem), ret, fail);
    }
  }

  // If we have a copy callback for backwards compatibility, we use a temporary buffer for the devComm and, once we're
  // finished, we let the callback copy the data over.
  if (devCompat && devCompat->devCommCopyNewToOld) {
    outDevCommPreserve = outDevComm;
    outDevComm = &outDevCommTmp;
  }

  memset(outDevComm, 0, sizeof(*outDevComm));
  outDevComm->ucLeId = NCCL_LE_ID_INVALID;
  outDevComm->mcLeId = NCCL_LE_ID_INVALID;
  outDevComm->magic = NCCL_API_MAGIC;
  outDevComm->version = deviceCodeVersion;
  outDevComm->rank = comm->rank;
  outDevComm->nRanks = comm->nRanks;
  outDevComm->nRanks_rcp32 = idivRcp32(comm->nRanks);
  outDevComm->lsaRank = devr->lsaTeamSelf;
  outDevComm->lsaSize = devr->lsaTeamSize;
  outDevComm->lsaSize_rcp32 = idivRcp32(devr->lsaTeamSize);
  if (isInternal) outDevComm->abortFlag = comm->abortFlagDev;

  // needBarrier is ignored, the bootstrapBarrier below will barrier regardless
  NCCLCHECKGOTO(symTeamObtain(comm, lsa, reqs->lsaMultimem, /*counted=*/false, /*uc=*/false, /*mc=*/false, &tmLsa,
                              /*needBarrier=*/nullptr),
                ret, fail);
  outDevComm->lsaMultimem.mcBasePtr = tmLsa->mcPartition.ptr;

  ucTeam = ncclTeamCft(comm);
  mcTeam = ncclTeamCftMultimem(comm);
  outDevComm->cftRank = ucTeam.rank;
  outDevComm->cftSize = ucTeam.nRanks;
  outDevComm->cftMultimemRank = mcTeam.rank;
  outDevComm->cftMultimemSize = mcTeam.nRanks;
  outDevComm->cftMultimemSize_rcp32 = idivRcp32(devr->cftMcSize);

  if (comm->gpuCftSupport && (reqs->cftCaps & NCCL_CFT)) {
    cftUcActivated = devr->le[0].baseId == NCCL_LE_ID_INVALID;
    // needBarrier = nullptr, the bootstrapBarrier below will barrier regardless
    struct ncclDevrTeam* tmCft = nullptr;
    NCCLCHECKGOTO(symTeamObtain(comm, ucTeam, /*multimem=*/false, /*counted=*/false, /*uc=*/true, /*mc=*/false, &tmCft,
                                /*needBarrier=*/nullptr),
                  ret, fail);
    if (tmCft != nullptr) outDevComm->ucLeId = tmCft->ucLeId[0];

    if (hasCountedCftMemory) {
      cftUcActivated |= devr->le[1].baseId == NCCL_LE_ID_INVALID;
      NCCLCHECKGOTO(symTeamObtain(comm, ucTeam, /*multimem=*/false, /*counted=*/true, /*uc=*/true, /*mc=*/false, &tmCft,
                                  /*needBarrier=*/nullptr),
                    ret, fail);
    }
  }

  if (comm->gpuCftSupport && comm->nvlsSupport && (reqs->cftCaps & NCCL_CFT_MULTIMEM)) {
    // needBarrier = nullptr, the bootstrapBarrier below will barrier regardless
    struct ncclDevrTeam* tmCft = nullptr;
    NCCLCHECKGOTO(symTeamObtain(comm, mcTeam, /*multimem=*/false, /*counted=*/false, /*uc=*/false, /*mc=*/true, &tmCft,
                                /*needBarrier=*/nullptr),
                  ret, fail);
    if (tmCft != nullptr) outDevComm->mcLeId = tmCft->mcLeId[0];

    if (hasCountedCftMemory) {
      NCCLCHECKGOTO(symTeamObtain(comm, mcTeam, /*multimem=*/false, /*counted=*/true, /*uc=*/false, /*mc=*/true, &tmCft,
                                  /*needBarrier=*/nullptr),
                    ret, fail);
    }
  }

  {
    struct ncclTeamRequirements* tr = reqs->teamRequirementsList;
    while (tr != nullptr) {
      if (tr->multimem) {
        struct ncclDevrTeam* tm = nullptr;
        // needBarrier is ignored, the bootstrapBarrier below will barrier regardless
        NCCLCHECKGOTO(symTeamObtain(comm, tr->team, tr->multimem, /*counted=*/false, /*uc=*/false, /*mc=*/false, &tm,
                                    /*needBarrier=*/nullptr),
                      ret, fail);
        if (tr->outMultimemHandle != nullptr) tr->outMultimemHandle->mcBasePtr = tm->mcPartition.ptr;
      }
      tr = tr->next;
    }
  }

  resReqsHead = reqs->resourceRequirementsList;

  // Initialize resources for the hybrid barrier
  ncclLsaBarrierCreateRequirement(lsa, reqs->barrierCount, &outDevComm->hybridLsaBarrier, &hybridLsaBarrierReq);
  hybridLsaBarrierReq.next = resReqsHead;
  ncclGinBarrierCreateRequirement(comm, ncclTeamRail(comm), reqs->barrierCount, &outDevComm->hybridRailGinBarrier,
                                  &hybridRailGinBarrierReq);
  hybridRailGinBarrierReq.next = &hybridLsaBarrierReq;

  ginStride = requestedConnectionType == NCCL_GIN_CONNECTION_CUSTOM_STRIDE ? reqs->ginCustomStride : 1;
  denseGinTeam = {comm->nRanks / ginStride, comm->rank / ginStride, ginStride};
  // For RAIL, hybridRailGinBarrier is equivalent to hybridDenseGinBarrier and we don't need to allocate a dense barrier.
  denseBarrierCount = requestedConnectionType == NCCL_GIN_CONNECTION_RAIL ? 0 : reqs->barrierCount;
  ncclGinBarrierCreateRequirement(comm, denseGinTeam, denseBarrierCount, &outDevComm->hybridDenseGinBarrier,
                                  &hybridDenseGinBarrierReq);
  hybridDenseGinBarrierReq.next = &hybridRailGinBarrierReq;
  resReqsHead = &hybridDenseGinBarrierReq;

  ncclLsaBarrierCreateRequirement(lsa, reqs->lsaBarrierCount, &outDevComm->lsaBarrier, &lsaBarReq);
  lsaBarReq.next = resReqsHead;
  resReqsHead = &lsaBarReq;

  ncclGinBarrierCreateRequirement(comm, ncclTeamRail(comm), reqs->railGinBarrierCount, &outDevComm->railGinBarrier,
                                  &railGinBarrierReq);
  railGinBarrierReq.next = resReqsHead;
  resReqsHead = &railGinBarrierReq;

  ncclGinBarrierCreateRequirement(comm, ncclTeamWorld(comm), reqs->worldGinBarrierCount, &outDevComm->worldGinBarrier,
                                  &worldGinBarrierReq);
  worldGinBarrierReq.next = resReqsHead;
  resReqsHead = &worldGinBarrierReq;

  ginBarrierReqs[0] = {&hybridRailGinBarrierReq, ncclTeamRail(comm), reqs->barrierCount};
  ginBarrierReqs[1] = {&hybridDenseGinBarrierReq, denseGinTeam, denseBarrierCount};
  ginBarrierReqs[2] = {&railGinBarrierReq, ncclTeamRail(comm), reqs->railGinBarrierCount};
  ginBarrierReqs[3] = {&worldGinBarrierReq, ncclTeamWorld(comm), reqs->worldGinBarrierCount};

  if (reqs->cftBarrierCount && (reqs->cftCaps & NCCL_CFT)) {
    ncclCftBarrierCreateRequirement(ucTeam, reqs->cftBarrierCount, &outDevComm->cftBarrier, &cftBarReq);
    cftBarReq.next = resReqsHead;
    resReqsHead = &cftBarReq;
  }

  if (reqs->cftBarrierCount && (reqs->cftCaps & NCCL_CFT_MULTIMEM)) {
    ncclCftBarrierCreateRequirement(mcTeam, reqs->cftBarrierCount, &outDevComm->cftMultimemBarrier, &cftMcBarReq);
    cftMcBarReq.next = resReqsHead;
    resReqsHead = &cftMcBarReq;
  }

  {
    struct ncclDevResourceRequirements* rr = resReqsHead;
    bufSizeTotal = 0;
    ginSignalTotal = reqs->ginSignalCount;
    ginCounterTotal = reqs->ginCounterCount;
    while (rr != nullptr) {
      bufSizeTotal = alignUp(bufSizeTotal, std::max<size_t>(128, rr->bufferAlign));
      if (rr->outBufferHandle != nullptr) *rr->outBufferHandle = bufSizeTotal / 128;
      // outGinSignalStart is provisional when GIN is enabled: ncclGinDevCommSetup below re-sizes the barrier
      // requirements for the selected backend, which might shift the start of every subsequent requirement.
      if (rr->outGinSignalStart != nullptr) *rr->outGinSignalStart = ginSignalTotal;
      if (rr->outGinCounterStart != nullptr) *rr->outGinCounterStart = ginCounterTotal;
      bufSizeTotal += rr->bufferSize;
      ginSignalTotal += rr->ginSignalCount;
      ginCounterTotal += rr->ginCounterCount;
      rr = rr->next;
    }
    bufSizeTotal = alignUp(bufSizeTotal, 128);
  }

  if (requestedConnectionType != NCCL_GIN_CONNECTION_NONE) {
    reqs->ginCounterCount = ginCounterTotal;
    NCCLCHECKGOTO(ncclGinDevCommSetup(comm, reqs, resReqsHead, ginBarrierReqs, 4, outDevComm, deviceCodeVersion,
                                      devCompat),
                  ret, fail);
    ginDevCommSetupDone = true;
    // SDMA signal binding is deferred until the resource window is created
    // (see ncclGinAnvilBindResourceWindowSignals call below).
    ginSignalTotal = outDevComm->ginSignalCount;
    // GIN rounds the context count up to a multiple of its connection count, and the device
    // indexes the signal shadows by that rounded count.
    nGinContextsTotal = outDevComm->ginContextCount;
  }

  ginSignalShadowsOffset = bufSizeTotal;
  bufSizeTotal += (size_t)nGinContextsTotal * ginSignalTotal * sizeof(uint64_t); // include signal shadows
  ginAnvilNetSignalsOffset = bufSizeTotal;
  if (devr->ginEnabled && ginSignalTotal > 0) {
    bufSizeTotal += (size_t)nGinContextsTotal * ginSignalTotal * sizeof(uint64_t);
  }
  bufSizeTotal = alignUp(bufSizeTotal, devr->granularity);

  CUDACHECKGOTO(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), ret, fail);
  NCCLCHECKGOTO(symLsaPeerDelta4GInitOnce(comm, stream), ret, fail_stream);

  if (cftUcActivated) {
    for (int i = 0; i < devr->winSortedCount; i++) {
      struct ncclDevrWindow* win = devr->winSorted[i].win;
      if (!ncclDevrWinRegEnabled(win->winFlags, ncclDevrRegisterCft)) continue;
      struct ncclWindow_vidmem* winHost;
      NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, win->vidmem, &winHost), ret, fail_stream);
      bool counted = win->winFlags & NCCL_WIN_CFT_COUNTED;
      winHost->ucLeIdBase = devr->le[counted].baseId;
      CUDACHECKGOTO(cudaMemcpyAsync(win->vidmem, winHost, sizeof(struct ncclWindow_vidmem), cudaMemcpyHostToDevice,
                                    stream),
                    ret, fail_stream);
    }
  }

  if (ginActivated) {
    // Now update the GIN handles in all existing windows. Registration of memories happened above.
    for (int i = 0; i < devr->winSortedCount; i++) {
      struct ncclDevrWindow* win = devr->winSorted[i].win;
      struct ncclWindow_vidmem* winHost;
      NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, win->vidmem, &winHost), ret, fail_stream);
      winHost->ginOffset4K = (win->bigOffset - win->memory->bigOffset) >> 12;
      NCCLCHECKGOTO(symWindowInitGin(devr, win->memory, winHost, stream), ret, fail_stream);
      CUDACHECKGOTO(cudaMemcpyAsync(win->vidmem, winHost, sizeof(struct ncclWindow_vidmem), cudaMemcpyHostToDevice,
                                    stream),
                    ret, fail_stream);
    }
    ginActivationDone = true;
  }

  NCCLCHECKGOTO(symWindowTableInitOnce(comm, stream), ret, fail_stream); // ensure devr->windowTable exists
  outDevComm->windowTable = devr->windowTable;

  if (bufSizeTotal == 0) {
    outDevComm->resourceWindow = nullptr;
    outDevComm->resourceWindow_inlined = {};
  } else {
    CUmemAllocationProp memProp = {};
#if defined(HIP_VMM_UNCACHED_MEMORY)
    memProp.type = hipMemAllocationTypeUncached;
#else
    memProp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
#endif
    memProp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    memProp.requestedHandleType = ncclCuMemHandleType;
    // We have to assume that if GIN is possible it might be requested in the future,
    // even on single node.
    memProp.allocFlags.gpuDirectRDMACapable = comm->ginState.supported ? 1 : 0;
    memProp.location.id = comm->cudaDev;

    CUCHECKGOTO(cuMemCreate(&memHandle, bufSizeTotal, &memProp, 0), ret, fail_stream);
    ncclAllocTrack(comm->cudaDev, bufSizeTotal, "ncclDevrCommCreateInternal");

    NCCLCHECKGOTO(symMemoryObtain(comm, &memHandle, 1, NULL, bufSizeTotal, /*winFlags=*/0, &mem), ret, fail_stream_mem);
    memHandle = 0x0; // Reference given to symMemoryObtain
    // Reuse requires identical handles, so a freshly created handle always yields a new
    // registration, and symMemoryDestroy releases it.
    mem->allocTrackedBytes = bufSizeTotal;

    NCCLCHECKGOTO(symWindowCreate( // Requires world barrier afterward.
                    comm, mem, /*memOffset=*/0, nullptr, bufSizeTotal, /*winFlags=*/0,
                    /*localReg=*/nullptr, &outDevComm->resourceWindow, &win, stream),
                  ret, fail_stream_mem);
    mem = nullptr; // Reference given to symWindowCreate
    NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, win->vidmem, &winHost), ret, fail_stream_mem_win);
    outDevComm->resourceWindow_inlined.lsaFlatBase = winHost->lsaFlatBase;
    outDevComm->resourceWindow_inlined.stride4G = winHost->stride4G;
    outDevComm->resourceWindow_inlined.mcOffset4K = winHost->mcOffset4K;
    outDevComm->ginSignalShadows =
      (uint64_t*)add4G((char*)winHost->lsaFlatBase + ginSignalShadowsOffset, winHost->lsaRank * winHost->stride4G);

    CUDACHECKGOTO(cudaMemsetAsync(win->userPtr, 0, bufSizeTotal, stream), ret, fail_stream_mem_win);
  }

  CUDACHECKGOTO(cudaStreamSynchronize(stream), ret, fail_stream_mem_win);

#ifdef ENABLE_ROCSHMEM_GIN
  // Bind SDMA signal regions after the resource window is created and zeroed.
  // Must use this devComm's own resource window (win->userPtr), not
  // devr->winSorted[0] which may belong to a different devComm (e.g. symk).
  if (devr->ginEnabled && ginSignalTotal > 0 && outDevComm->resourceWindow != nullptr) {
    NCCLCHECKGOTO(ncclGinAnvilBindResourceWindowSignals(comm, win->userPtr, ginAnvilNetSignalsOffset, nGinContextsTotal,
                                                        ginSignalTotal),
                  ret, fail_stream_mem_win);
  }
#endif

  NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xbeef), ret, fail_stream_mem_win);
  CUDACHECKGOTO(cudaStreamDestroy(stream), ret, fail_stream_mem_win);

  // ncclDevCommDump(outDevComm);
  if (outDevCommPreserve) {
    NCCLCHECKGOTO(devCompat->devCommCopyNewToOld(comm, outDevCommPreserve, outDevComm), ret, fail_stream_mem_win);
  }
  CUDACHECKIGNORE(cudaThreadExchangeStreamCaptureMode(&captureMode));
  return ret;

fail_stream_mem_win:
  if (win != nullptr) {
    symWindowDestroy(comm, win->vidmem, stream);
    CUDACHECKIGNORE(cudaStreamSynchronize(stream));
  }
fail_stream_mem:
  if (memHandle != 0x0) {
    CUCHECKIGNORE(cuMemRelease(memHandle));
    ncclAllocUntrack(comm->cudaDev, bufSizeTotal, "ncclDevrCommCreateInternal");
  }
  symMemoryDropRef(comm, mem);
fail_stream:
  if (ginActivated && !ginActivationDone) {
    symGinActivationRollbackWindows(devr, stream);
    // A retry rebuilds these windows on a new stream, which is not ordered after this one.
    CUDACHECKIGNORE(cudaStreamSynchronize(stream));
  }
  CUDACHECKIGNORE(cudaStreamDestroy(stream));
fail:
  // Destroy the GIN contexts this call created. Without this, a failure between
  // ncclGinDevCommSetup and the signal bind leaves them registered with the
  // backend (Anvil keeps them pending), and a retried create binds the stale
  // contexts alongside the new ones.
  if (ginDevCommSetupDone && ncclGinDevCommFree(comm, outDevComm) == ncclSuccess) {
    ncclGinDevCommClearFields(outDevComm);
  }
  // RCCL: a retry skips activation once ginEnabled is set, so roll back a partial one.
  if (ginActivated && !ginActivationDone) symGinActivationRollbackMemories(comm);
  CUDACHECKIGNORE(cudaThreadExchangeStreamCaptureMode(&captureMode));
  return ret;
}

////////////////////////////////////////////////////////////////////////////////

struct ncclDevrRegAsyncJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  void* userPtr;
  size_t userSize;
  int winFlags;
  ncclWindow_t* outWinDev;
};

static void ncclDevrRegAsyncJobFree(void* _job) {
  delete (struct ncclDevrRegAsyncJob*)_job;
}

static ncclResult_t ncclDevrWindowRegisterJob(struct ncclAsyncJob* job_) {
  struct ncclDevrRegAsyncJob* job = (struct ncclDevrRegAsyncJob*)job_;
  ncclResult_t ret = ncclSuccess;

  CUDACHECKGOTO(cudaSetDevice(job->comm->cudaDev), ret, fail);
  if (job->comm->hostRmaSupport && !job->comm->rmaState.rmaCeState.initialized) {
    NCCLCHECKGOTO(ncclRmaCeInit(job->comm), ret, fail);
  }
  NCCLCHECKGOTO(ncclDevrWindowRegisterInGroup(job->comm, job->userPtr, job->userSize, job->winFlags, job->outWinDev),
                ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

struct ncclDevrCommCreateAsyncJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  struct ncclDevCommRequirements* reqs;
  struct ncclDevComm* outDevComm;
  uint32_t deviceCodeVersion;
  bool isInternal;
};

static void ncclDevrCommCreateAsyncJobFree(void* _job) {
  struct ncclDevrCommCreateAsyncJob* job = (struct ncclDevrCommCreateAsyncJob*)_job;
  freeDevCommRequirements(job->reqs);
  delete job;
}

static ncclResult_t ncclDevrCommCreateJob(struct ncclAsyncJob* job_) {
  struct ncclDevrCommCreateAsyncJob* job = (struct ncclDevrCommCreateAsyncJob*)job_;
  ncclResult_t ret = ncclSuccess;

  CUDACHECKGOTO(cudaSetDevice(job->comm->cudaDev), ret, fail);
  NCCLCHECKGOTO(ncclDevrCommCreateInternal(job->comm, job->reqs, job->outDevComm, job->isInternal,
                                           job->deviceCodeVersion),
                ret, fail);

exit:
  freeDevCommRequirements(job->reqs);
  job->reqs = nullptr;
  return ret;
fail:
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommWindowRegister, ncclComm_t comm, void* buff, size_t size, ncclWindow_t* win,
         int winFlags);
ncclResult_t ncclCommWindowRegister_impl(struct ncclComm* comm, void* userPtr, size_t userSize,
                                         struct ncclWindow_vidmem** outWinDev, int winFlags) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(outWinDev, __func__, "win"));
  *outWinDev = nullptr;
  if (userPtr == nullptr || userSize == 0) {
    WARN("%s: invalid pointer %p / size %zu", __func__, userPtr, userSize);
    return ncclInvalidArgument;
  }
  if ((winFlags & NCCL_WIN_COLL_SYMMETRIC) && (winFlags & ncclDevrWinCapRestrictionMask)) {
    WARN("NCCL_WIN_COLL_SYMMETRIC cannot be combined with window capability-restriction flags");
    return ncclInvalidArgument;
  }

  // RCCL: NCCL_WIN_ENABLE=0 opts out of symmetric-window paths, and the
  // non-sym fallback cannot back cuMem/VMM buffers (cudaIpcGetMemHandle rejects
  // them). Decline the registration instead of failing callers that register
  // symmetric buffers unconditionally; their collectives run on unregistered
  // buffers.
  if (!ncclParamWinEnable()) {
    INFO(NCCL_INIT, "%s: NCCL_WIN_ENABLE=0, skipping registration of %p (%zu bytes)", __func__, userPtr, userSize);
    return ncclSuccess;
  }

  if (!comm->symmetricSupport && !comm->hostRmaSupport) {
    return ncclSuccess;
  }

  ncclResult_t ret = ncclSuccess;
  int saveDev;
  struct ncclDevrRegTask* task = nullptr;
  struct ncclRmaCeInitTask* ceTask = nullptr;
  struct ncclDevrRegAsyncJob* regJob = nullptr;

  CUDACHECK(cudaGetDevice(&saveDev));
  NCCLCHECK(ncclGroupStartInternal());

  NCCLCHECKGOTO(ncclCommEnsureReady(comm), ret, fail);
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  NCCLCHECKGOTO(ncclDevrInitOnce(comm), ret, fail);

  if (ncclParamEnqueueRearchEnable()) {
    NEW_NOTHROW_GOTO(regJob, ncclDevrRegAsyncJob, ret, fail);
    regJob->comm = comm;
    regJob->userPtr = userPtr;
    regJob->userSize = userSize;
    regJob->winFlags = winFlags;
    regJob->outWinDev = outWinDev;
    ret = ncclMgmtTaskEnqueue((struct ncclAsyncJob*)regJob, ncclDevrWindowRegisterJob, ncclDevrRegAsyncJobFree, comm);
    regJob = nullptr; // enqueue owns and destroys the job on both success and failure
    NCCLCHECKGOTO(ret, ret, fail);
  } else {
    NCCLCHECKGOTO(ncclCalloc(&task, 1), ret, fail);
    task->userPtr = userPtr;
    task->userSize = userSize;
    task->winFlags = winFlags;
    task->outWinDev = outWinDev;
    ncclIntruQueueEnqueue(&comm->devrState.regTaskQueue, task);
    task = nullptr;
    ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister);

    // Initialize RMA CE alongside the first window registration.
    // RCCL: this mirrors the lazy enqueue in rmaTaskAppend, which fires on the first
    // ncclPutSignal/Signal/WaitSignal. ncclRmaCeInit is collective (signals window +
    // bootstrap barrier), so it cannot be called from this non-collective entry point.
    // RCCL initializes regardless of hostRmaSupport.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const bool ceInitNeeded = true;
#else
    const bool ceInitNeeded = comm->hostRmaSupport;
#endif
    if (ncclDevrWinRegEnabled(winFlags, ncclDevrRegisterRma) && ceInitNeeded &&
        !comm->rmaState.rmaCeState.initialized && ncclIntruQueueEmpty(&comm->rmaCeInitTaskQueue)) {
      NCCLCHECKGOTO(ncclCalloc(&ceTask, 1), ret, fail);
      ceTask->comm = comm;
      ncclIntruQueueEnqueue(&comm->rmaCeInitTaskQueue, ceTask);
      ceTask = nullptr;
      ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister);
    }
  }

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECK(ncclGroupEndInternal());
  CUDACHECKIGNORE(cudaSetDevice(saveDev));
  return ret;
fail:
  ncclDevrRegAsyncJobFree(regJob);
  free(ceTask);
  free(task);
  goto exit;
}

// RCCL: look winDev up in winSorted before any shadow pool lookup, so an unknown handle returns ncclInvalidArgument.
static ncclResult_t findRegisteredWindow(struct ncclDevrState* devr, struct ncclWindow_vidmem* winDev, int* outIdx) {
  for (int i = 0; i < devr->winSortedCount; i++) {
    if (devr->winSorted[i].win->vidmem == winDev) {
      *outIdx = i;
      return ncclSuccess;
    }
  }
  WARN("ncclCommWindowDeregister: window %p is not registered (already deregistered?)", (void*)winDev);
  return ncclInvalidArgument;
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
// RCCL: deregister mirror of windowRegisterNonSym
static ncclResult_t windowDeregisterNonSym(struct ncclComm* comm, struct ncclWindow_vidmem* winDev, bool forceCleanup) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  cudaStream_t stream = nullptr;
  cudaError_t streamErr = cudaSuccess;
  struct ncclDevrWindow* win = nullptr;
  int winIdx = -1;

  NCCLCHECK(findRegisteredWindow(devr, winDev, &winIdx));
  win = devr->winSorted[winIdx].win;

  // Undo stage 2: inter-node proxy MR. rmaHostWins[0] is a reliable witness
  // because ncclRmaProxyRegister fills NCCL_GIN_MAX_CONNECTIONS handles.
  if (win->rmaHostWins[0] != nullptr) {
    ncclResult_t cleanupRet = ncclRmaProxyDeregister(comm, win->rmaHostWins);
    if (cleanupRet != ncclSuccess) {
      if (ret == ncclSuccess) ret = cleanupRet;
      if (!forceCleanup) goto fail;
    }
    memset(win->rmaHostWins, 0, sizeof(win->rmaHostWins)); // a retry must not release them again
  }

  // Undo stage 1: intra-node IPC peer mappings.
  windowCloseIpcPeers(comm, win);
  free(win->ipcPeerPtrs);
  free(win->ipcPeerPtrsAllocBase);
  free(win->ipcPeerIsCuMem);
  win->ipcPeerPtrs = nullptr;
  win->ipcPeerPtrsAllocBase = nullptr;
  win->ipcPeerIsCuMem = nullptr;

  // Undo stage 3: shadow pool entry. Under forceCleanup a failed stream create
  // falls back to the default stream (stream == nullptr) rather than leaking the
  // entry; either way the free has completed before the stream sync returns.
  streamErr = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  if (streamErr != cudaSuccess) {
    stream = nullptr;
    if (ret == ncclSuccess) ret = rcclCudaErrorHandler(streamErr);
    if (!forceCleanup) goto fail;
  }
  {
    ncclResult_t cleanupRet = ncclShadowPoolFree(&devr->shadows, winDev, stream);
    if (cleanupRet != ncclSuccess) {
      if (ret == ncclSuccess) ret = cleanupRet;
      if (!forceCleanup) goto fail_stream;
    }
  }
  CUDACHECKIGNORE(cudaStreamSynchronize(stream));
  if (stream != nullptr) {
    CUDACHECKIGNORE(cudaStreamDestroy(stream));
    stream = nullptr;
  }

  // The handle is dead once its shadow entry is freed, so drop the window even if
  // this fails, as symWindowDestroy does. ncclRegCleanup releases what is left.
  NCCLCHECKIGNORE(ncclCommDeregister(comm, win->localRegHandle), ret);
  listRemove(devr->winSorted, &devr->winSortedCount, winIdx);
  free(win);
  return ret;

fail_stream:
  if (stream != nullptr) {
    CUDACHECKIGNORE(cudaStreamSynchronize(stream));
    CUDACHECKIGNORE(cudaStreamDestroy(stream));
  }
fail:
  return ret;
}
#endif

NCCL_API(ncclResult_t, ncclCommWindowDeregister, ncclComm_t comm, ncclWindow_t win);

ncclResult_t ncclCommWindowDeregister_impl(struct ncclComm* comm, struct ncclWindow_vidmem* winDev) {
  ncclResult_t ret = ncclSuccess;
  int saveDev;
  int winIdx;
  cudaStream_t stream;
  cudaStreamCaptureMode captureMode = cudaStreamCaptureModeRelaxed;

  if (winDev == nullptr) goto exit;

  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&captureMode));
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  if (!comm->symmetricSupport) {
    NCCLCHECKGOTO(windowDeregisterNonSym(comm, winDev), ret, fail);
    goto fail; // shared epilogue, restores the capture mode
  }
#endif
  // RCCL: only checks that winDev is registered; symWindowDestroy looks it up again, so winIdx is unused.
  NCCLCHECKGOTO(findRegisteredWindow(&comm->devrState, winDev, &winIdx), ret, fail);
  CUDACHECKGOTO(cudaGetDevice(&saveDev), ret, fail);
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);
  CUDACHECKGOTO(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), ret, fail_dev);
  NCCLCHECKGOTO(symWindowDestroy(comm, winDev, stream), ret, fail_dev_stream);
fail_dev_stream:
  CUDACHECKIGNORE(cudaStreamSynchronize(stream));
  CUDACHECKIGNORE(cudaStreamDestroy(stream));
fail_dev:
  CUDACHECKIGNORE(cudaSetDevice(saveDev));
fail:
  CUDACHECKIGNORE(cudaThreadExchangeStreamCaptureMode(&captureMode));
exit:
  return ret;
}

ncclResult_t ncclDevrFindWindow(struct ncclComm* comm, void const* userPtr, struct ncclDevrWindow** outWin) {
  struct ncclDevrState* devr = &comm->devrState;
  uintptr_t userAddr = reinterpret_cast<uintptr_t>(userPtr);
  int i = listFindSortedLub(&ncclDevrWindowSorted::userAddr, devr->winSorted, devr->winSortedCount, userAddr);
  if (0 < i && (userAddr - devr->winSorted[i - 1].userAddr < devr->winSorted[i - 1].size)) {
    *outWin = devr->winSorted[i - 1].win;
  } else {
    *outWin = nullptr;
  }
  return ncclSuccess;
}

bool ncclDevrWindowIsMultiSegment(struct ncclDevrWindow* win) {
  return win != NULL && win->memory != NULL && win->memory->maxGlobalNumSegments > 1;
}

bool ncclDevrWindowMissingGinSegments(struct ncclDevrWindow* win) {
  // The HIP skip in symMemoryRegisterGin. Host windows with no memory object,
  // and windows GIN never tried to register, are not this state.
  return win != nullptr && win->memory != nullptr && win->memory->numGinSegments <= 0 &&
         win->memory->maxGlobalNumSegments > 1 && !win->memory->globalHasSysmemSegment;
}

bool ncclDevrWindowHasSysmemSegment(struct ncclDevrWindow* win) {
  return win != NULL && win->memory != NULL && win->memory->globalHasSysmemSegment;
}

// RCCL: peer-window bound for the receive-offset check.
size_t ncclDevrWindowLsaMinSize(struct ncclDevrWindow const* win) {
  if (win == nullptr) return 0;
  return win->memory != nullptr ? win->memory->lsaMinSize : win->size;
}

size_t ncclDevrWindowPeerSafeSize(struct ncclDevrWindow const* win) {
  if (win == nullptr) return 0;
  const size_t allocMin = ncclDevrWindowLsaMinSize(win);
  const size_t memOffset = win->memory == nullptr ? 0 : win->bigOffset - win->memory->bigOffset;
  if (allocMin <= memOffset) return 0;
  return std::min(win->size, allocMin - memOffset);
}

void ncclDevCommCopyLsaData(void* dstRankPtr, void const* srcRankPtr) {
  memcpy(dstRankPtr, srcRankPtr, offsetof(struct ncclDevComm, railGinBarrier) - offsetof(struct ncclDevComm, rank));
}

NCCL_API(ncclResult_t, ncclCommQueryProperties, ncclComm_t, ncclCommProperties_t*);
ncclResult_t ncclCommQueryProperties(ncclComm_t comm, ncclCommProperties_t* props) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(props, __func__, "props"));

  NCCLCHECK(ncclCommEnsureReady(comm));

  if (props->magic != NCCL_API_MAGIC) {
    WARN("Cannot get communicator properties: ncclCommProperties_t argument must be initialized via "
         "NCCL_COMM_PROPERTIES_INITIALIZER");
    return ncclInvalidUsage;
  }

  struct ncclDevCommCompat* devCompat = nullptr;
  NCCLCHECK(getNcclVersionCompat(props->version, &devCompat));

  props->rank = comm->rank;
  props->nRanks = comm->nRanks;
  props->cudaDev = comm->cudaDev;
  props->nvmlDev = comm->nvmlDev;
  props->deviceApiSupport = comm->symmetricSupport;
  // NVLS multicast isn't available across cliques
  props->multimemSupport = comm->nvlsSupport && !comm->p2pCrossClique;

  if (props->version > NCCL_VERSION(2, 29, 3)) {
    props->hostRmaSupport = comm->hostRmaSupport;
    NCCLCHECK(ncclGetGinType(comm, &props->ginType));
    NCCLCHECK(ncclGetRailedGinType(comm, &props->railedGinType));

    props->nLsaTeams = comm->nRanks / computeLsaTeamSize(comm);
  }

  if (props->version >= NCCL_VERSION(2, 31, 0)) {
    props->commHash = comm->commHash;
    props->ginMinStride = (comm->globalGinSupport == NCCL_GIN_CONNECTION_FULL) ? 1 : comm->contiguousRanksPerHost;
    props->ginConnectionType = comm->globalGinSupport;
    memset(props->ginSupport, 0, sizeof(props->ginSupport));
    if (comm->globalGinSupport != NCCL_GIN_CONNECTION_NONE) {
      struct ncclGinState* ginState = &comm->ginState;
      for (int i = 0; !ginState->finalized && i < ginState->numActiveBackends; i++) {
        int t = (int)ginState->backends[i].ginType;
        if (t >= 0 && t < NCCL_GIN_MAX_TYPES) props->ginSupport[t] = true;
      }
    }
    props->devCommRuntimeVersionSize = sizeof(ncclDevComm_t);
  }

  if (devCompat->commPropertiesFilter) {
    NCCLCHECK(devCompat->commPropertiesFilter(comm, props));
  }

  if (props->version >= NCCL_VERSION(2, 32, 0)) {
    props->cftSupport = comm->gpuCftSupport >= 13030;
    props->cftMulticastSupport = comm->gpuCftMulticastSupport;
    props->cftCountedSupport = comm->gpuCftCountedSupport;
  }
  return ncclSuccess;
}

ncclResult_t ncclDevrCommCreateAsync(ncclComm_t comm, struct ncclDevCommRequirements const* reqs,
                                     struct ncclDevComm* outDevComm, bool isInternal, uint32_t deviceCodeVersion) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrCommCreateTask* task = nullptr;
  struct ncclDevrCommCreateAsyncJob* createJob = nullptr;

  // Use compile-time compat for the reqs filter, regardless of device code version.
  struct ncclDevCommCompat* reqsCompat = nullptr;
  NCCLCHECKGOTO(getNcclVersionCompat(reqs->version, &reqsCompat), ret, fail);

  if (ncclParamEnqueueRearchEnable()) {
    NEW_NOTHROW_GOTO(createJob, ncclDevrCommCreateAsyncJob, ret, fail);
    createJob->comm = comm;
    createJob->outDevComm = outDevComm;
    createJob->deviceCodeVersion = deviceCodeVersion;
    createJob->reqs = nullptr;
    createJob->isInternal = isInternal;
    NCCLCHECKGOTO(deepCopyDevCommRequirements(reqs, &createJob->reqs), ret, fail);
    if (reqsCompat && reqsCompat->devCommRequirementsFilter) {
      NCCLCHECKGOTO(reqsCompat->devCommRequirementsFilter(comm, createJob->reqs), ret, fail);
    }
    if (comm->gpuCftSupport == 0 && createJob->reqs->cftCaps != NCCL_CFT_NONE) {
      WARN("User requested CFT capabilities (cftCaps=0x%x), but not all ranks in the communicator support CFT.",
           createJob->reqs->cftCaps);
      ret = ncclInvalidArgument;
      goto fail;
    }
    if (!comm->nvlsSupport && (createJob->reqs->cftCaps & NCCL_CFT_MULTIMEM)) {
      WARN("User requested CFT multicast capability, but NVLS is disabled or unsupported.");
      ret = ncclInvalidArgument;
      goto fail;
    }
    // ncclMgmtTaskEnqueue takes ownership of createJob (enqueues on success, frees on
    // failure), so drop our reference before checking the result to avoid a double free.
    ret =
      ncclMgmtTaskEnqueue((struct ncclAsyncJob*)createJob, ncclDevrCommCreateJob, ncclDevrCommCreateAsyncJobFree, comm);
    createJob = nullptr;
    NCCLCHECKGOTO(ret, ret, fail);
  } else {
    NCCLCHECKGOTO(ncclCalloc(&task, 1), ret, fail);
    // reqs must be deep copied to the task so background threads can safely access it
    NCCLCHECKGOTO(deepCopyDevCommRequirements(reqs, &task->reqs), ret, fail);
    if (reqsCompat && reqsCompat->devCommRequirementsFilter) {
      NCCLCHECKGOTO(reqsCompat->devCommRequirementsFilter(comm, task->reqs), ret, fail);
    }
    if (comm->gpuCftSupport == 0 && task->reqs->cftCaps != NCCL_CFT_NONE) {
      WARN("User requested CFT capabilities (cftCaps=0x%x), but not all ranks in the communicator support CFT.",
           task->reqs->cftCaps);
      ret = ncclInvalidArgument;
      goto fail;
    }
    if (!comm->nvlsSupport && (task->reqs->cftCaps & NCCL_CFT_MULTIMEM)) {
      WARN("User requested CFT multicast capability, but NVLS is disabled or unsupported.");
      ret = ncclInvalidArgument;
      goto fail;
    }
    task->outDevComm = outDevComm;
    task->deviceCodeVersion = deviceCodeVersion;
    task->isInternal = isInternal;
    ncclIntruQueueEnqueue(&comm->devrState.commCreateTaskQueue, task);
  }

exit:
  return ret;
fail:
  if (createJob) {
    freeDevCommRequirements(createJob->reqs);
    delete createJob;
  }
  if (task) {
    freeDevCommRequirements(task->reqs);
    free(task);
  }
  goto exit;
}

NCCL_API(ncclResult_t, ncclDevCommCreate, ncclComm_t comm, ncclDevCommRequirements_t const* reqs,
         ncclDevComm_t* outDevComm);
ncclResult_t ncclDevCommCreate(ncclComm_t comm, struct ncclDevCommRequirements const* reqs,
                               struct ncclDevComm* outDevComm) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(reqs, __func__, "reqs"));
  if (reqs->magic != NCCL_API_MAGIC) {
    WARN("Cannot create device communicator: ncclDevCommRequirements_t argument must be initialized via "
         "NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER");
    return ncclInvalidUsage;
  }

  uint32_t deviceCodeVersion = reqs->version;
  if (ncclParamDevApiJit() == 1 || (reqs->version >= NCCL_VERSION(2, 31, 0) && reqs->useRuntimeVersion)) {
    deviceCodeVersion = NCCL_VERSION_CODE;
  }

  ncclResult_t ret = ncclSuccess;
  int saveDev;

  CUDACHECK(cudaGetDevice(&saveDev));
  NCCLCHECK(ncclGroupStartInternal());

  if (!comm->symmetricSupport) {
    WARN("Communicator does not support symmetric memory!");
    ret = ncclInvalidUsage;
    goto fail;
  }

  NCCLCHECKGOTO(ncclCommEnsureReady(comm), ret, fail);
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  NCCLCHECKGOTO(ncclDevrInitOnce(comm), ret, fail);

  NCCLCHECKGOTO(ncclDevrCommCreateAsync(comm, reqs, outDevComm, /*isInternal=*/false, deviceCodeVersion), ret, fail);

  if (!ncclParamEnqueueRearchEnable()) {
    ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister);
  }

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECKIGNORE(ncclGroupEndInternal(), ret);
  CUDACHECKIGNORE(cudaSetDevice(saveDev));
  return ret;
fail:
  goto exit;
}

NCCL_API(ncclResult_t, ncclDevCommDestroy, ncclComm_t comm, ncclDevComm_t const* devComm);
ncclResult_t ncclDevCommDestroy(struct ncclComm* comm, struct ncclDevComm const* devComm) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(devComm, __func__, "devComm"));
  int saveDev;
  ncclResult_t ret = ncclSuccess;
  struct ncclDevCommCompat* devCompat = nullptr;
  ncclDevComm_t devCommTmp;

  if (devComm->magic == NCCL_API_MAGIC) {
    NCCLCHECK(getNcclVersionCompat(devComm->version, &devCompat));
  } else {
    // Unversioned devComm -- must be v22902 or v22907.  v22902 handles devCommDestroy for both.
    devCompat = &ncclDevCommCompat_v22902;
  }
  if (devCompat->devCommCopyOldToNew) {
    memset(&devCommTmp, 0, sizeof(devCommTmp));
    devCommTmp.magic = NCCL_API_MAGIC;
    devCommTmp.version = NCCL_VERSION_CODE;
    NCCLCHECK(devCompat->devCommCopyOldToNew(comm, &devCommTmp, devComm));
    devComm = &devCommTmp;
  }

  CUDACHECK(cudaGetDevice(&saveDev));
  CUDACHECK(cudaSetDevice(comm->cudaDev)); // This is needed at least for cuMem memory freeing in GDAKI

  if (devComm->resourceWindow != nullptr) {
    NCCLCHECKGOTO(ncclCommWindowDeregister(comm, devComm->resourceWindow), ret, end);
  }
  if (devComm->ginContextCount) {
    NCCLCHECKGOTO(ncclGinDevCommFree(comm, devComm), ret, end);
  }

end:
  CUDACHECKIGNORE(cudaSetDevice(saveDev));
  return ret;
}

NCCL_API(ncclResult_t, ncclWinGetUserPtr, ncclComm_t comm, ncclWindow_t win, void** outUserPtr);
ncclResult_t ncclWinGetUserPtr(struct ncclComm* comm, struct ncclWindow_vidmem* win, void** outUserPtr) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(outUserPtr, __func__, "outUserPtr"));

  if (!comm->symmetricSupport) {
    INFO(NCCL_INIT, "Symmetric registration is not supported in this communicator.");
    *outUserPtr = nullptr;
    return ncclSuccess;
  }

  NCCLCHECK(PtrCheck(win, __func__, "win"));

  struct ncclDevrWindow* winHost = nullptr;
  struct ncclWindow_vidmem* winDevHost = nullptr;
  NCCLCHECK(ncclShadowPoolToHost(&comm->devrState.shadows, win, &winDevHost));

  winHost = (struct ncclDevrWindow*)winDevHost->winHost;
  if (winHost == nullptr) {
    WARN("window has a NULL user pointer");
    return ncclInternalError;
  }

  *outUserPtr = winHost->userPtr;
  return ncclSuccess;
}

ncclResult_t ncclDevrWorldToLsaRank(struct ncclComm* comm, int peerWorldRank, int* peerLsaRank) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  if (!comm->symmetricSupport) {
    struct ncclDevrState* devr = &comm->devrState;
    for (int i = 0; i < devr->lsaTeamSize; i++) {
      if (devr->lsaTeamRankList[i] == peerWorldRank) {
        *peerLsaRank = i;
        return ncclSuccess;
      }
    }
    WARN("ncclDevrWorldToLsaRank: world rank %d is not a member of the CE team", peerWorldRank);
    return ncclInternalError;
  }
#endif
  ncclTeam_t worldTeam = ncclTeamWorld(comm);
  ncclTeam_t lsaTeam = ncclTeamLsa(comm);
  if (!ncclTeamRankIsMember(lsaTeam, worldTeam, peerWorldRank)) {
    WARN("ncclDevrWorldToLsaRank: world rank %d is not a member of the LSA team", peerWorldRank);
    return ncclInternalError;
  }
  *peerLsaRank = ncclTeamRankToTeam(lsaTeam, worldTeam, peerWorldRank);
  return ncclSuccess;
}

// Get the corresponding pointer in another lsa rank's symmetric memory window
ncclResult_t ncclDevrGetLsaRankPtr(struct ncclComm* comm, struct ncclDevrWindow* winHost, size_t offset, int lsaRank,
                                   void** outPtr) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(outPtr, __func__, "outPtr"));

  if (!ncclDevrWinRegEnabled(winHost->winFlags, ncclDevrRegisterLsa)) {
    WARN("LSA pointer access is disabled because the window was not registered for LSA");
    return ncclInvalidUsage;
  }

  struct ncclDevrState* devr = &comm->devrState;

  if (offset >= winHost->size) {
    return ncclInvalidArgument;
  }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // RCCL non-sym: a self-targeted op resolves to the local window base directly.
  if (!comm->symmetricSupport && lsaRank == devr->lsaTeamSelf) {
    *outPtr = (void*)((uintptr_t)winHost->userPtr + offset);
    return ncclSuccess;
  }

  // RCCL: IPC-backed window has per-peer pointer table (cudaIpcOpenMemHandle
  // cannot map into a chosen VA, so flat-VA arithmetic does not apply).
  if (winHost->ipcPeerPtrs != nullptr) {
    if (lsaRank < 0 || lsaRank >= winHost->ipcPeerCount) {
      return ncclInvalidArgument;
    }
    void* peerBase = winHost->ipcPeerPtrs[lsaRank];
    if (peerBase == nullptr) {
      WARN("ncclDevrGetLsaRankPtr: no IPC mapping for lsaRank=%d (same-proc "
           "cross-thread peer?)",
           lsaRank);
      return ncclInternalError;
    }
    *outPtr = (void*)((uintptr_t)peerBase + offset);
    return ncclSuccess;
  }
#endif

  // Validate lsaRank is within bounds
  if (lsaRank < 0 || lsaRank >= devr->lsaTeamSize) {
    return ncclInvalidArgument;
  }

  // Calculate the address with offset for the specified lsa team rank
  int lsaDomainTeamRank0 = devr->lsaDomainSelf - devr->lsaTeamSelf;
  *outPtr = (void*)((uintptr_t)devr->lsaFlatBase + (lsaDomainTeamRank0 + lsaRank) * devr->bigSize + winHost->bigOffset +
                    offset);
  return ncclSuccess;
}

// Get the host RMA-proxy MR handle for a specific physical RMA connection.
// rma_proxy_launch.cc passes this value to ncclRma->iput/iputSignal, whose IB
// backend expects ncclRmaIbProxyMrHandle. The rmaDevWins arrays contain
// device-side GIN handles and are not type-compatible with that interface.
void* ncclDevrGetRmaWin(struct ncclDevrWindow* winHost, int ctx) {
  if (winHost == nullptr) {
    return nullptr;
  }
  if (ctx < 0 || ctx >= NCCL_GIN_MAX_CONNECTIONS) {
    return nullptr;
  }
  // Non-symmetric proxy path stores handles directly on the window struct
  // (memory == nullptr in that case); symmetric path goes through memory.
  if (winHost->memory == nullptr) {
    return winHost->rmaHostWins[ctx];
  }
  return winHost->memory->rmaHostWins[ctx];
}

// Get the byte offset of a window within its backing memory allocation.
size_t ncclDevrGetWinOffset(struct ncclDevrWindow* winHost) {
  if (winHost == nullptr || winHost->memory == nullptr) {
    return 0;
  }
  return winHost->bigOffset - winHost->memory->bigOffset;
}

// Get the multicast address for a given team
ncclResult_t ncclDevrGetLsaTeamPtrMC(struct ncclComm* comm, struct ncclDevrWindow* winHost, size_t offset,
                                     struct ncclTeam lsaTeam, void** outPtr) {
  if (winHost == nullptr || outPtr == nullptr) return ncclInternalError;
  if (!ncclDevrWinRegEnabled(winHost->winFlags, ncclDevrRegisterLsa)) {
    WARN("Multimem pointer access is disabled because the window was not registered for LSA");
    return ncclInvalidUsage;
  }

  if (!comm->nvlsSupport) {
    WARN("Multimem pointer requested but system does not support multimem.");
    return ncclInvalidUsage;
  }

  bool needBarrier = false;
  struct ncclDevrTeam* tm;
  NCCLCHECK(symTeamObtain(comm, lsaTeam, /*multimem=*/true, /*counted=*/false, /*uc=*/false, /*mc=*/false, &tm,
                          &needBarrier));
  if (needBarrier) {
    struct ncclDevrState* devr = &comm->devrState;
    NCCLCHECK(bootstrapIntraNodeBarrier(comm->bootstrap, devr->lsaTeamRankList, devr->lsaTeamSelf, devr->lsaTeamSize,
                                        0xbeef));
  }

  // Return the base multicast address for this team with offset
  *outPtr = (void*)((uintptr_t)tm->mcPartition.ptr + winHost->bigOffset + offset);
  return ncclSuccess;
}

ncclResult_t findCommAndHostWindowFromDeviceWindow(ncclWindow_t devWindow, ncclComm_t* foundComm,
                                                   ncclDevrWindow** hostWindow) {
  struct ncclDevrWindow* winHost = nullptr;
  std::lock_guard<std::mutex> lock(ncclWindowMapMutex);
  NCCLCHECK(ncclIntruAddressMapFind(&ncclWindowMap, devWindow, &winHost));
  if (winHost == nullptr) {
    WARN("Could not find communicator matching window %p (map hbits=%d count=%d)", devWindow, ncclWindowMap.base.hbits,
         ncclWindowMap.base.count);
    return ncclInvalidArgument;
  }

  *foundComm = winHost->comm;
  *hostWindow = winHost;

  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclGetMultimemDevicePointer, ncclWindow_t window, size_t offset, ncclMultimemHandle multimem,
         void** outPtr);
ncclResult_t ncclGetMultimemDevicePointer(ncclWindow_t window, size_t offset, ncclMultimemHandle multimem,
                                          void** outPtr) {
  NCCLCHECK(PtrCheck(window, __func__, "window"));
  NCCLCHECK(PtrCheck(outPtr, __func__, "outPtr"));
  if (multimem.mcBasePtr == nullptr) {
    WARN("MCBasePtr %p needs to be valid.", multimem.mcBasePtr);
    return ncclInvalidArgument;
  }

  ncclComm_t comm = nullptr;
  struct ncclDevrWindow* winHost = nullptr;

  NCCLCHECK(findCommAndHostWindowFromDeviceWindow(window, &comm, &winHost));
  if (!ncclDevrWinRegEnabled(winHost->winFlags, ncclDevrRegisterLsa)) {
    WARN("Multimem pointer access is disabled because the window was not registered for LSA");
    return ncclInvalidUsage;
  }

  if (!comm->nvlsSupport) {
    *outPtr = nullptr;
    return ncclSuccess;
  }
  *outPtr = (void*)((uintptr_t)multimem.mcBasePtr + winHost->bigOffset + offset);
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclGetLsaMultimemDevicePointer, ncclWindow_t window, size_t offset, void** outPtr);
ncclResult_t ncclGetLsaMultimemDevicePointer(ncclWindow_t window, size_t offset, void** outPtr) {
  NCCLCHECK(PtrCheck(window, __func__, "window"));
  NCCLCHECK(PtrCheck(outPtr, __func__, "outPtr"));

  ncclComm_t comm = nullptr;
  struct ncclDevrWindow* winHost = nullptr;

  NCCLCHECK(findCommAndHostWindowFromDeviceWindow(window, &comm, &winHost));

  if (comm->nvlsSupport == 0) {
    *outPtr = nullptr;
    return ncclSuccess;
  }

  NCCLCHECK(ncclDevrGetLsaTeamPtrMC(comm, winHost, offset, ncclTeamLsa(comm), outPtr));
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclGetLsaDevicePointer, ncclWindow_t window, size_t offset, int lsaRank, void** outPtr);
ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t window, size_t offset, int lsaRank, void** outPtr) {
  NCCLCHECK(PtrCheck(window, __func__, "window"));
  NCCLCHECK(PtrCheck(outPtr, __func__, "outPtr"));

  ncclComm_t comm = nullptr;
  struct ncclDevrState* devr;
  struct ncclDevrWindow* winHost = nullptr;

  // Get the host version of the device window
  NCCLCHECK(findCommAndHostWindowFromDeviceWindow(window, &comm, &winHost));

  devr = &comm->devrState;
  if (lsaRank < 0 || lsaRank >= devr->lsaTeamSize) {
    WARN("The provided lsaRank %d is not in the valid lsaTeamSize of [0,%d) for the provided window %p.", lsaRank,
         devr->lsaTeamSize, window);
    return ncclInvalidArgument; // In this case the user should know what the lsa size is.
  }

  NCCLCHECK(ncclDevrGetLsaRankPtr(comm, winHost, offset, lsaRank, outPtr));

  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclGetPeerDevicePointer, ncclWindow_t window, size_t offset, int peer, void** outPtr);
ncclResult_t ncclGetPeerDevicePointer(ncclWindow_t window, size_t offset, int peer, void** outPtr) {
  NCCLCHECK(PtrCheck(window, __func__, "window"));
  NCCLCHECK(PtrCheck(outPtr, __func__, "outPtr"));

  ncclComm_t comm = nullptr;
  struct ncclDevrState* devr;
  struct ncclDevrWindow* winHost = nullptr;

  // Get the host version of the device window
  NCCLCHECK(findCommAndHostWindowFromDeviceWindow(window, &comm, &winHost));
  // Validate peer rank is within bounds
  if (peer < 0 || peer >= comm->nRanks) {
    WARN("peer %d is not within valid range of ranks %d.", peer, comm->nRanks);
    return ncclInvalidArgument;
  }

  devr = &comm->devrState;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // RCCL: a non-symmetric window has no flat-VA peer-delta table (windowRegisterNonSym never builds one), and an
  // IPC-backed window is not mapped at flat-VA offsets at all. Resolve both by LSA team rank through
  // ncclDevrGetLsaRankPtr, which has the self and ipcPeerPtrs[] paths and the LSA-registration check.
  if (!comm->symmetricSupport || winHost->ipcPeerPtrs != nullptr || devr->lsaPeerDelta4GDev == nullptr) {
    int lsaRank = ncclTeamRankToTeam(ncclTeamLsa(comm), ncclTeamWorld(comm), peer);
    if (lsaRank < 0 || lsaRank >= devr->lsaTeamSize) {
      // Return nullptr when peer is not LSA-accessible, as the device side does.
      *outPtr = nullptr;
      return ncclSuccess;
    }
    NCCLCHECK(ncclDevrGetLsaRankPtr(comm, winHost, offset, lsaRank, outPtr));
    return ncclSuccess;
  }
  if (!ncclDevrWinRegEnabled(winHost->winFlags, ncclDevrRegisterLsa)) {
    WARN("LSA pointer access is disabled because the window was not registered for LSA");
    return ncclInvalidUsage;
  }
#endif
  int* peerDelta4GHost;
  NCCLCHECK(ncclShadowPoolToHost(&devr->shadows, devr->lsaPeerDelta4GDev, &peerDelta4GHost));
  if (peerDelta4GHost[peer] == NCCL_LSA_PEER_DELTA4G_INVALID) {
    // Return nullptr when peer is not LSA-accessible.
    *outPtr = nullptr;
    return ncclSuccess;
  }

  if (offset >= winHost->size) return ncclInvalidArgument;
  // peerDelta4G is relative to this rank's LSA team rank 0 (symLsaPeerDelta4GInitOnce), while lsaFlatBase is the
  // start of the whole LSA domain, so start from the team's base as the device-side window does.
  int lsaDomainTeamRank0 = devr->lsaDomainSelf - devr->lsaTeamSelf;
  uintptr_t teamBase = (uintptr_t)devr->lsaFlatBase + (size_t)lsaDomainTeamRank0 * devr->bigSize;
  *outPtr = (void*)(add4G(teamBase + winHost->bigOffset, peerDelta4GHost[peer]) + offset);

  return ncclSuccess;
}

////////////////////////////////////////////////////////////////////////////////

// Find the least index strictly greater than arg.
template <typename Obj, typename Key>
static int listFindSortedLub(Key Obj::* key, Obj* sorted, int count, Key arg) {
  int lo = 0, hi = count;
  while (lo + 16 < hi) {
    int i = (lo + hi) / 2;
    if (sorted[i].*key <= arg) lo = i + 1;
    else hi = i;
  }
  int i = lo;
  while (i < hi && sorted[i].*key <= arg) i++;
  return i;
}

template <typename Obj>
static void listInsert(Obj** list, int* capacity, int* count, int index, Obj val) {
  if (*capacity < *count + 1) {
    *capacity *= 2;
    if (*capacity == 0) *capacity = 16;
    *list = (Obj*)realloc(*list, (*capacity) * sizeof(Obj));
  }
  for (int j = *count; j != index; j--) {
    (*list)[j] = (*list)[j - 1];
  }
  (*list)[index] = val;
  *count += 1;
}

template <typename Obj>
static void listRemove(Obj* list, int* count, int index) {
  for (int i = index; i + 1 < *count; i++) {
    list[i] = list[i + 1];
  }
  *count -= 1;
}

// Get the LSA flat VA for self rank corresponding to a primary (ncclMemAlloc) address.
ncclResult_t ncclDevrGetLsaSelfAddr(struct ncclDevrState* devr, void* addr, void** outAddr) {
  uintptr_t a = reinterpret_cast<uintptr_t>(addr);
  uintptr_t flatBase = reinterpret_cast<uintptr_t>(devr->lsaFlatBase);
  uintptr_t flatEnd = flatBase + (uintptr_t)devr->lsaDomainSize * devr->bigSize;

  // Already in the LSA flat range (resource window case)
  if (a >= flatBase && a < flatEnd) {
    *outAddr = addr;
    return ncclSuccess;
  }

  // Search memHead for a memory whose primaryAddr matches (ncclMemAlloc case)
  for (struct ncclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
    uintptr_t mbase = reinterpret_cast<uintptr_t>(mem->primaryAddr);
    if (a >= mbase && a < mbase + mem->size) {
      size_t off = a - mbase;
      *outAddr = (char*)devr->lsaFlatBase + devr->lsaDomainSelf * devr->bigSize + mem->bigOffset + off;
      return ncclSuccess;
    }
  }

  *outAddr = nullptr;
  return ncclSuccess;
}

ncclResult_t ncclDevrGetGinAnvilMemLayout(struct ncclDevrState* devr, void* addr, uintptr_t* outLsaFlatBase,
                                          uint32_t* outStride4G) {
  if (!devr || !addr || !outLsaFlatBase || !outStride4G) return ncclInvalidArgument;
  if (devr->lsaFlatBase == nullptr || devr->bigSize == 0) return ncclInvalidArgument;

  uintptr_t a = reinterpret_cast<uintptr_t>(addr);
  uintptr_t flatBase = reinterpret_cast<uintptr_t>(devr->lsaFlatBase);

  for (struct ncclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
    uintptr_t mbase = reinterpret_cast<uintptr_t>(mem->primaryAddr);
    if (mbase != 0 && a >= mbase && a < mbase + mem->size) {
      *outLsaFlatBase = flatBase + mem->bigOffset;
      *outStride4G = static_cast<uint32_t>(devr->bigSize >> 32);
      return ncclSuccess;
    }
    uintptr_t localFlat = flatBase + devr->lsaDomainSelf * devr->bigSize + mem->bigOffset;
    if (a >= localFlat && a < localFlat + mem->size) {
      *outLsaFlatBase = flatBase + mem->bigOffset;
      *outStride4G = static_cast<uint32_t>(devr->bigSize >> 32);
      return ncclSuccess;
    }
  }

  return ncclInvalidArgument;
}
