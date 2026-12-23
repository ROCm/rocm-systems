/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/ipc/ipc_init.h"

#include "alloc.h"
#include "archinfo.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/ipc/ipc_mem_handler.h"
#include "bootstrap.h"
#include "param.h"
#include "rccl_arch_thresholds.h"
#include "rccl_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <memory>
#include <vector>

using nccl_dda_detail::DdaIpcBarrierState;
using nccl_dda_detail::ddaMaxNBlocksForScratch;
using nccl_dda_detail::kDdaNranks;

// Banked DDA IPC scratch: unset (-1) follows the arch table (ddaIpcBankedScratch), 0 off, any other non-zero value on.
RCCL_PARAM(DdaIpcBankedScratch, "DDA_IPC_BANKED_SCRATCH", -1);

#define HIP_CALL(cmd) \
  do { \
    hipError_t error = (cmd); \
    if (error != hipSuccess) { \
      std::cerr << "Encountered HIP error (" << hipGetErrorString(error) << ") at line " << __LINE__ << " in file " \
                << __FILE__ << "\n"; \
    } \
  } while (0)

namespace {

// The scratch comes from hipExtMallocWithFlags, so allocTracker is updated here, not by an allocator helper.
void freeDdaIpcScratch(ncclComm* comm, void* scratch, size_t bytes) {
  if (scratch == nullptr || comm == nullptr) return;
  ncclAllocUntrack(comm->cudaDev, bytes, "ncclDdaIpcCommInit");
  CUDACHECKIGNORE(cudaFree(scratch));
}

// Allocates, zeroes and maps the store-only AllReduce's fine-grained push buffer when the push tier is on. Every rank
// ends with it or none does; a rank-local failure only turns the push tier off. Returns an error only when a peer may
// still map this rank's buffer, which then stays allocated.
ncclResult_t ddaIpcPushBufferInit(ncclComm* comm, DdaIpcBarrierState* state) {
  if (!rcclParamDdaEnable() || rcclDdaIpcArPushMinBytes(comm) == 0) {
    return ncclSuccess;
  }
  constexpr size_t bytes = nccl_dda_detail::kDdaIpcPushBufferBytes;
  void* buf = nullptr;
  bool ok = CUDACLEARERROR(hipExtMallocWithFlags(&buf, bytes, hipDeviceMallocFinegrained)) == cudaSuccess;
  cudaStream_t zeroStream = nullptr;
  ok = ok && CUDACLEARERROR(cudaStreamCreateWithFlags(&zeroStream, cudaStreamNonBlocking)) == cudaSuccess;
  ok = ok && CUDACLEARERROR(cudaMemsetAsync(buf, 0, bytes, zeroStream)) == cudaSuccess;
  ok = ok && CUDACLEARERROR(cudaStreamSynchronize(zeroStream)) == cudaSuccess;
  if (zeroStream != nullptr) CUDACHECKIGNORE(cudaStreamDestroy(zeroStream));
  if (buf != nullptr) ncclAllocTrack(comm->cudaDev, bytes, "ddaIpcPushBufferInit");

  // Every rank joins the exchange, even after a local failure, so the bootstrap collectives stay matched.
  auto handler = std::make_unique<ncclIpcMemHandler>(comm->bootstrap, comm->rank, comm->nRanks);
  ok = handler->addSelfDeviceMemPtr(buf) == ncclSuccess && ok;
  ok = handler->exchangeMemPtrs() == ncclSuccess && ok;
  void* peers[kDdaNranks] = {};
  for (int peer = 0; ok && peer < kDdaNranks; ++peer) {
    ok = handler->getPeerDeviceMemPtr(peer, &peers[peer]) == ncclSuccess;
  }
  void* peersDev = nullptr;
  ok = ok && CUDACLEARERROR(cudaMalloc(&peersDev, sizeof(peers))) == cudaSuccess;
  ok = ok && CUDACLEARERROR(cudaMemcpy(peersDev, peers, sizeof(peers), cudaMemcpyHostToDevice)) == cudaSuccess;

  std::vector<int> allOk(kDdaNranks, 0);
  allOk[comm->rank] = ok ? 1 : 0;
  const bool gathered = bootstrapAllGather(comm->bootstrap, allOk.data(), sizeof(int)) == ncclSuccess;
  if (gathered && *std::min_element(allOk.begin(), allOk.end()) == 1) {
    state->pushHandler = std::move(handler);
    state->pushBuf = buf;
    state->pushPeerPtrsDev = peersDev;
    INFO(NCCL_INIT, "ncclDdaIpcCommInit: AllReduce push buffer %zu bytes", bytes);
    return ncclSuccess;
  }

  CUDACHECKIGNORE(cudaFree(peersDev));
  std::vector<int> allClosed(kDdaNranks, 0);
  allClosed[comm->rank] = handler->closePeerMappings() == ncclSuccess ? 1 : 0;
  const bool closed = bootstrapAllGather(comm->bootstrap, allClosed.data(), sizeof(int)) == ncclSuccess &&
                      *std::min_element(allClosed.begin(), allClosed.end()) == 1;
  if (!closed) {
    WARN("DDA IPC push buffer cleanup could not confirm peer mappings closed; retaining it");
    return gathered ? ncclSuccess : ncclSystemError;
  }
  if (buf != nullptr) {
    ncclAllocUntrack(comm->cudaDev, bytes, "ddaIpcPushBufferInit");
    CUDACHECKIGNORE(cudaFree(buf));
  }
  ATTN("DDA IPC push buffer setup failed on a rank; AllReduce push tier disabled");
  return gathered ? ncclSuccess : ncclSystemError;
}

void ddaIpcPushBufferFree(ncclComm* comm, DdaIpcBarrierState* state) {
  CUDACHECKIGNORE(cudaFree(state->pushPeerPtrsDev));
  state->pushPeerPtrsDev = nullptr;
  state->pushHandler.reset();
  if (state->pushBuf != nullptr) {
    ncclAllocUntrack(comm->cudaDev, nccl_dda_detail::kDdaIpcPushBufferBytes, "ddaIpcPushBufferInit");
    CUDACHECKIGNORE(cudaFree(state->pushBuf));
    state->pushBuf = nullptr;
  }
}

bool ddaIpcCommEligible(const ncclComm* comm) {
  if (comm == nullptr) {
    return false;
  }
  const bool ddaArchSupported = rcclDdaIpcArch(comm->archName);
  return comm->nRanks == kDdaNranks && comm->nNodes == 1 && comm->bootstrap != nullptr && !comm->directMode &&
         !comm->MNNVL && ddaArchSupported;
}

} // namespace

ncclResult_t ncclDdaIpcCommInit(ncclComm* comm) {
  // Skip DDA if:
  // - nRanks is not exactly kDdaNranks (currently hardcoded to 8)
  // - multi-node runs
  // - not using 1 process per GPU
  // - MNNVL (fabric-based P2P)
  // - the arch is not one the DDA algorithm actually runs on. The dispatch path
  //   (rcclDdaEnabled() in rccl_wrap.cc) only enables DDA IPC on the arches in
  //   rcclDdaIpcArch() (archinfo.h); on every other arch the algorithm is never
  //   selected, so allocating the IPC scratch/barrier here is not necessary.
  //   Gate init to match dispatch.
  if (!ddaIpcCommEligible(comm)) {
    return ncclSuccess;
  }

  // DDA IPC requires cross-GPU IPC memory mapping (hipIpcOpenMemHandle).
  // comm->isAllCudaP2p is set via ncclTopoCheckP2p which on AMD/HIP returns true
  // whenever ranks share a hostHash, regardless of actual P2P support (paths.cc).
  // Use hipDeviceCanAccessPeer directly — the authoritative runtime check for IPC
  // capability, and the same check used in init.cc for hasPeerAccess.
  for (int i = 0; i < comm->nRanks; i++) {
    for (int j = i + 1; j < comm->nRanks; j++) {
      int canAccess = 0;
      hipError_t err = hipDeviceCanAccessPeer(&canAccess, comm->peerInfo[i].cudaDev, comm->peerInfo[j].cudaDev);
      if (err != hipSuccess || !canAccess) {
        INFO(NCCL_INIT, "ncclDdaIpcCommInit: no P2P between GPU %d and GPU %d, skipping DDA IPC",
             comm->peerInfo[i].cudaDev, comm->peerInfo[j].cudaDev);
        return ncclSuccess;
      }
    }
  }

  size_t bytes = DDA_IPC_BUFFER_SIZE;
  if (bytes == 0) {
    return ncclSuccess;
  }

  void* scratch = nullptr;
#if defined(HIP_UNCACHED_MEMORY)
  HIP_CALL(hipExtMallocWithFlags((void**)&scratch, bytes, hipDeviceMallocUncached));
#else
  HIP_CALL(hipExtMallocWithFlags((void**)&scratch, bytes, hipDeviceMallocFinegrained));
#endif
  if (scratch != nullptr) ncclAllocTrack(comm->cudaDev, bytes, "ncclDdaIpcCommInit");

  auto handler = std::make_unique<ncclIpcMemHandler>(comm->bootstrap, comm->rank, comm->nRanks);
  bool localOk = handler->addSelfDeviceMemPtr(scratch) == ncclSuccess;
  if (handler->exchangeMemPtrs() != ncclSuccess) {
    WARN("ncclDdaIpcCommInit: exchangeMemPtrs failed");
    localOk = false;
  }

  auto cudaOk = [](cudaError_t error, const char* what) {
    if (CUDACLEARERROR(error) != cudaSuccess) {
      WARN("ncclDdaIpcCommInit: %s failed: %s", what, cudaGetErrorString(error));
      return false;
    }
    return true;
  };

  // Device peer table: scratch bases, LL bases, then three bank candidates so the ready vote needs no new upload.
  void* peerDev = nullptr;
  void* hostPtrs[nccl_dda_detail::kDdaIpcPeerTableEntries] = {};
  bool tableOk = localOk && cudaOk(cudaMalloc(&peerDev, sizeof(hostPtrs)), "cudaMalloc(peer table)");
  for (int peer = 0; tableOk && peer < kDdaNranks; ++peer) {
    if (handler->getPeerDeviceMemPtr(peer, &hostPtrs[peer]) != ncclSuccess) {
      WARN("ncclDdaIpcCommInit: getPeerDeviceMemPtr failed");
      tableOk = false;
    } else {
      hostPtrs[kDdaNranks + peer] = static_cast<char*>(hostPtrs[peer]) + (bytes - dda::common::kDdaIpcLLRegionBytes);
      for (int bank = 0; bank < 3; ++bank) {
        hostPtrs[nccl_dda_detail::kDdaIpcStagingBankPeerIndex + bank * kDdaNranks + peer] =
          static_cast<char*>(hostPtrs[peer]) + nccl_dda_detail::ddaIpcStagingBankOffset(bytes, bank);
      }
    }
  }
  tableOk = tableOk && cudaOk(cudaMemcpy(peerDev, hostPtrs, sizeof(hostPtrs), cudaMemcpyHostToDevice),
                              "cudaMemcpy(peer table)");
  if (tableOk && ncclCalloc(&comm->ddaPeerPtrsHost, kDdaNranks) != ncclSuccess) {
    WARN("ncclDdaIpcCommInit: OOM allocating host peer table");
    tableOk = false;
  }
  tableOk =
    tableOk && cudaOk(cudaMemcpy(comm->ddaPeerPtrsHost, hostPtrs, kDdaNranks * sizeof(void*), cudaMemcpyHostToHost),
                      "cudaMemcpy(host peer table)");

  const int nBlocksMax = ddaMaxNBlocksForScratch();
  auto barrierPair = dda::common::IpcGpuBarrier::mallocAndInit(kDdaNranks, nBlocksMax, comm->rank, comm->bootstrap,
                                                               dda::common::DdaKernelParams{comm->abortFlagDev});
  // From here on every rank reaches the ready allgather below, so a local setup failure cannot leave peers on DDA.
  // A rank whose ready allgather fails returns ncclSystemError and fails init; its peers may skip the close gather.
  DdaIpcBarrierState* barrierState = nullptr;
  if (!barrierPair.first || !barrierPair.first->initialized) {
    WARN("ncclDdaIpcCommInit: IpcGpuBarrier::mallocAndInit failed");
  } else if ((barrierState = new (std::nothrow) DdaIpcBarrierState()) == nullptr) {
    WARN("ncclDdaIpcCommInit: OOM allocating DdaIpcBarrierState");
  } else {
    barrierState->resources = std::move(barrierPair.first);
    barrierState->barrierHost = barrierPair.second;
  }

  // Zero fills run on their own non-blocking stream and are synced before the ready gather, so they land before any
  // rank's first DDA kernel on any stream. Syncing the null stream would also consume the app's async errors.
  cudaStream_t zeroStream = nullptr;
  bool zeroed =
    tableOk && cudaOk(cudaStreamCreateWithFlags(&zeroStream, cudaStreamNonBlocking), "zero-fill stream create");
  // Zeroed once, so an LL line never false-matches a first epoch (>= 1); the copy-based paths overwrite per op.
  zeroed = zeroed && cudaOk(cudaMemsetAsync(scratch, 0, bytes, zeroStream), "scratch memset");
  // LL epoch cells (Broadcast, AR/RS LL); optional, a failure only disables those tiers. Zeroed cells make the first
  // flag 1. Sized for the CU-derived cap so no LL grid is limited by the cells.
  const size_t epochLen = nccl_dda_detail::ddaLLEpochCount(
    kDdaNranks, nccl_dda_detail::ddaFabricMaxNBlocksForScratch(comm->cuCount, nullptr));
  uint32_t* epochDev = nullptr;
  const bool wantLL = rcclDdaIpcLLWanted(comm);
  const bool epochOk = wantLL && zeroed && barrierState != nullptr &&
                       cudaOk(cudaMalloc(&epochDev, epochLen * sizeof(uint32_t)), "LL epoch alloc") &&
                       cudaOk(cudaMemsetAsync(epochDev, 0, epochLen * sizeof(uint32_t), zeroStream), "LL epoch memset");
  if (zeroStream != nullptr) {
    zeroed = cudaOk(cudaStreamSynchronize(zeroStream), "zero-fill sync") && zeroed;
    CUDACHECKIGNORE(cudaStreamDestroy(zeroStream));
  }
  if (!zeroed || !epochOk) {
    CUDACHECKIGNORE(cudaFree(epochDev));
    epochDev = nullptr;
  }

  const bool archBanked = comm->archThresholds != nullptr && comm->archThresholds->ddaIpcBankedScratch;
  const bool wantBanked = rcclParamDdaEnable() &&
                          nccl_dda_detail::ddaIpcBankedScratchWanted(rcclParamDdaIpcBankedScratch(), archBanked);

  // Rank-uniform outcome, else ranks pick different backends and hang. 0: no DDA IPC, 1: no LL epoch cells, 2: all.
  int ready = (barrierState == nullptr || !zeroed) ? 0 : (epochDev == nullptr ? 1 : 2);
  bool banked = false;
  std::vector<int> allReady(kDdaNranks, 0);
  allReady[comm->rank] = nccl_dda_detail::ddaIpcReadyWord(ready, wantBanked);  // banks only if every rank wants them
  const ncclResult_t readyResult = bootstrapAllGather(comm->bootstrap, allReady.data(), sizeof(int));
  if (readyResult != ncclSuccess) {
    ready = 0;
  } else {
    nccl_dda_detail::ddaIpcAgreeReadyWords(allReady.data(), kDdaNranks, &ready, &banked);
    if (wantBanked && !banked) {
      WARN("ncclDdaIpcCommInit: a rank turned banked scratch off; DDA IPC runs without banked scratch");
    }
  }
  if (ready < 2 && epochDev != nullptr) {
    CUDACHECKIGNORE(cudaFree(epochDev));
    epochDev = nullptr;
  }
  if (ready == 0) {
    auto* resources = barrierState != nullptr ? barrierState->resources.get() : barrierPair.first.get();
    bool localClosed = true;
    if (resources != nullptr && resources->ipcMemHandler != nullptr) {
      localClosed = resources->ipcMemHandler->closePeerMappings() == ncclSuccess;
    }
    localClosed = (handler->closePeerMappings() == ncclSuccess) && localClosed;
    std::vector<int> allClosed(kDdaNranks, 0);
    allClosed[comm->rank] = localClosed ? 1 : 0;
    const ncclResult_t closeResult = bootstrapAllGather(comm->bootstrap, allClosed.data(), sizeof(int));
    const bool allPeersClosed =
      closeResult == ncclSuccess && *std::min_element(allClosed.begin(), allClosed.end()) == 1;
    if (!allPeersClosed && resources != nullptr && resources->selfMailboxBuf != nullptr) {
      resources->selfMailboxBuf->abandon();
    }
    delete barrierState;
    barrierPair.first.reset();
    free(comm->ddaPeerPtrsHost);
    comm->ddaPeerPtrsHost = nullptr;
    CUDACHECKIGNORE(cudaFree(peerDev));
    handler.reset();
    if (!allPeersClosed) {
      // Scratch and mailbox stay allocated until process exit on purpose: a peer may still map them.
      WARN("DDA IPC cleanup could not confirm peer mappings closed; retaining exported allocations");
      return ncclSystemError;
    }
    freeDdaIpcScratch(comm, scratch, bytes);
    if (readyResult != ncclSuccess) {
      WARN("DDA IPC readiness exchange failed");
      return ncclSystemError;
    }
    ATTN("DDA IPC setup failed on a rank; skipping the DDA IPC path");
    return ncclSuccess;
  }
  if (ready == 1 && wantLL) {
    ATTN("LL epoch cells unavailable on a rank; DDA IPC LL tiers (Broadcast, AR/RS one-shots) disabled");
  }

  barrierState->scratchAllocBytes = bytes;
  void** const peerTable = static_cast<void**>(peerDev);
  const bool llReady = ready >= 2;
  const int bankPeerIndex = nccl_dda_detail::kDdaIpcStagingBankPeerIndex + (llReady ? 0 : kDdaNranks);
  barrierState->stagingBankPeerPtrsDev = banked ? peerTable + bankPeerIndex : nullptr;
  barrierState->stagingBankBytes = banked ? nccl_dda_detail::kDdaIpcStagingBankBytes : 0;

  comm->ddaIpcMemHandler = handler.release();
  comm->ddaScratch = scratch;
  // Simple staging and CE copies stop below the staging banks and the LL region (ddaIpcPayloadBytes).
  comm->ddaScratchBytes = nccl_dda_detail::ddaIpcPayloadBytes(bytes, banked, llReady);
  comm->ddaPeerPtrsDev = peerDev;
  comm->ddaIpcBarrierState = barrierState;
  comm->ddaLLEpochDev = epochDev;
  comm->ddaLLEpochLen = epochDev != nullptr ? (int)epochLen : 0;
  INFO(NCCL_INIT, "ncclDdaIpcCommInit: scratch %zu bytes, IpcGpuBarrier nBlocks=%d banked=%d, peer table on device",
       bytes, nBlocksMax, banked);
  return ddaIpcPushBufferInit(comm, barrierState);
}

ncclResult_t ncclDdaIpcCommClosePeerMappings(ncclComm* comm) {
  if (comm == nullptr) {
    return ncclSuccess;
  }

  auto* barrierState = comm->ddaIpcBarrierState;
  const bool hasBarrierMappings = barrierState != nullptr && barrierState->resources != nullptr &&
                                  barrierState->resources->ipcMemHandler != nullptr;
  const bool hasPushMappings = barrierState != nullptr && barrierState->pushHandler != nullptr;
  if (hasBarrierMappings || hasPushMappings || comm->ddaIpcMemHandler != nullptr) {
    // DDA kernels and CE-scratch copies run on the user stream, which the
    // hostStream/deviceStream syncs in commDestroySync do not cover. With
    // RCCL_ADDON_DONE_EVENT_ORDERING=1 (default), doneEvent is recorded after
    // every addon/CE launch, so waiting on it keeps in-flight work off unmapped
    // peers. With =0 that record is skipped on the rcclAddonLaunch path, so
    // doneEvent may be an older fence: use a device-wide sync instead.
    // Revoked reclaim can call this without cudaSetDevice(comm->cudaDev), so
    // set/restore the device around the sync for multi-GPU processes.
    if (rcclParamAddonDoneEventOrdering() == 0) {
      int savedDev = -1;
      bool savedDevValid = false;
      cudaError_t getErr = cudaGetDevice(&savedDev);
      if (getErr == cudaSuccess) {
        savedDevValid = true;
        if (savedDev != comm->cudaDev) {
          cudaError_t setErr = cudaSetDevice(comm->cudaDev);
          if (setErr != cudaSuccess) {
            WARN("ncclDdaIpcCommClosePeerMappings: setDevice(%d) failed (%s); continuing cleanup",
                 comm->cudaDev, cudaGetErrorString(setErr));
          }
        }
      } else {
        WARN("ncclDdaIpcCommClosePeerMappings: getDevice failed (%s); syncing current device",
             cudaGetErrorString(getErr));
      }
      cudaError_t syncErr = cudaDeviceSynchronize();
      if (syncErr != cudaSuccess) {
        WARN("ncclDdaIpcCommClosePeerMappings: device sync failed (%s); continuing cleanup",
             cudaGetErrorString(syncErr));
      }
      if (savedDevValid && savedDev != comm->cudaDev) {
        cudaError_t restoreErr = cudaSetDevice(savedDev);
        if (restoreErr != cudaSuccess) {
          WARN("ncclDdaIpcCommClosePeerMappings: restore setDevice(%d) failed (%s)", savedDev,
               cudaGetErrorString(restoreErr));
        }
      }
    } else if (comm->doneEvent != nullptr) {
      cudaError_t syncErr = cudaEventSynchronize(comm->doneEvent);
      if (syncErr != cudaSuccess) {
        WARN("ncclDdaIpcCommClosePeerMappings: doneEvent sync failed (%s); continuing cleanup",
             cudaGetErrorString(syncErr));
      }
    }
  }
  if (hasBarrierMappings) {
    ncclResult_t closeResult = barrierState->resources->ipcMemHandler->closePeerMappings();
    if (closeResult != ncclSuccess) {
      WARN("ncclDdaIpcCommClosePeerMappings: barrier peer mapping close failed (%d); continuing cleanup",
           closeResult);
    }
  }
  if (comm->ddaIpcMemHandler != nullptr) {
    ncclResult_t closeResult = comm->ddaIpcMemHandler->closePeerMappings();
    if (closeResult != ncclSuccess) {
      WARN("ncclDdaIpcCommClosePeerMappings: scratch peer mapping close failed (%d); continuing cleanup",
           closeResult);
    }
  }
  if (hasPushMappings) {
    ncclResult_t closeResult = barrierState->pushHandler->closePeerMappings();
    if (closeResult != ncclSuccess) {
      WARN("ncclDdaIpcCommClosePeerMappings: push buffer peer mapping close failed (%d); continuing cleanup",
           closeResult);
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclDdaIpcCommFini(ncclComm* comm) {
  if (comm == nullptr) {
    return ncclSuccess;
  }

  // commFree must remain non-collective. Destroy and abort close mappings in
  // commDestroySync and revoke closes them in commReclaim, before the serial
  // commFree loop; this idempotent call is the local backstop for init-failure
  // and other direct commFree paths.
  ncclResult_t closeResult = ncclSuccess;
  NCCLCHECKIGNORE(ncclDdaIpcCommClosePeerMappings(comm), closeResult);

  size_t scratchAllocBytes = DDA_IPC_BUFFER_SIZE;
  if (comm->ddaIpcBarrierState != nullptr) {
    if (comm->ddaIpcBarrierState->scratchAllocBytes != 0) {
      scratchAllocBytes = comm->ddaIpcBarrierState->scratchAllocBytes;
    }
    ddaIpcPushBufferFree(comm, comm->ddaIpcBarrierState);
    delete comm->ddaIpcBarrierState;
    comm->ddaIpcBarrierState = nullptr;
  }
  CUDACHECKIGNORE(cudaFree(comm->ddaPeerPtrsDev));
  comm->ddaPeerPtrsDev = nullptr;
  free(comm->ddaPeerPtrsHost);
  comm->ddaPeerPtrsHost = nullptr;
  CUDACHECKIGNORE(cudaFree(comm->ddaLLEpochDev));
  comm->ddaLLEpochDev = nullptr;
  comm->ddaLLEpochLen = 0;
  if (comm->ddaIpcMemHandler != nullptr) {
    delete comm->ddaIpcMemHandler;
    comm->ddaIpcMemHandler = nullptr;
  }
  freeDdaIpcScratch(comm, comm->ddaScratch, scratchAllocBytes);
  comm->ddaScratch = nullptr;
  comm->ddaScratchBytes = 0;
  return ncclSuccess;
}
