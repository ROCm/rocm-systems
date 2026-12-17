/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "cost_model.h"
#include "sym_kernels.h"
#include "sym_model/model.h"

#include "comm.h"
#include "core.h"
#include "graph/topo.h"
#include "group.h"

#include <cfloat>
#include <cmath>
#include <algorithm>

NCCL_PARAM(SymCTAs, "SYM_CTAS", 0)

static constexpr float disableTime = 1.e30f;

int ncclSymkModelCtasEnvOverride(enum ncclSymkKernelId kernelId) {
  int hierMaxBlocks = ncclSymkHierMaxBlocksLimit(kernelId);
  int maxBlocks = hierMaxBlocks > 0 ? hierMaxBlocks : ncclSymkMaxBlocks;
  // [RCCL] The flat LSA kernels follow NCCL_SYM_CTAS past ncclSymkMaxBlocks, since ncclSymkInitOnce() sized their
  // per-block barriers and LL slots for ncclSymkLsaRows(). The GIN kernels' inboxes stay sized for ncclSymkMaxBlocks.
  ncclSymkKernelMask flatLsa = ncclSymkLsaKernelMask() & ncclSymkNonGenkKernelMask() & ~ncclSymkGinKernelMask();
  if (hierMaxBlocks == 0 && (flatLsa >> kernelId & 1)) maxBlocks = ncclSymkLsaRows();
  int64_t nUserCTAs = ncclParamSymCTAs();
  if (hierMaxBlocks > 0 && nUserCTAs < 1) nUserCTAs = ncclSymkHierCtas();
  if (nUserCTAs < 1) return 0;
  if (nUserCTAs > maxBlocks) return maxBlocks;
  return static_cast<int>(nUserCTAs);
}

static ncclResult_t queryModel(struct ncclTuningInput_t* input, enum ncclSymkKernelId kernelId, size_t nBytes,
                               float* timeUs, float* selectionTimeUs, int* nBlocks) {
  if (ncclSymkGinKernelMask() >> kernelId & 1) {
    NCCLCHECK(ncclSymkGinModel(input, kernelId, nBytes, timeUs, nBlocks));
    *selectionTimeUs = *timeUs;
  } else {
    NCCLCHECK(ncclSymkLsaModel(input, kernelId, nBytes, timeUs, selectionTimeUs, nBlocks));
  }
  return ncclSuccess;
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
static bool rcclSymkFuncForced(struct ncclComm* comm, ncclFunc_t func) {
  int tuningFunc = ncclTuningFuncIndex(func);
  return tuningFunc >= 0 && comm->tuningContext.forced[tuningFunc];
}

// On gfx950 AllGather's store kernel overtakes LL well before the shared cost model switches, so LL
// gives way wherever the store kernel can run, unless the user forced or narrowed the choice.
static bool rcclSymkAllGatherLLYieldsToST(struct ncclTuningInput_t* const inputs, enum ncclSymkKernelId kernelId,
                                          ncclSymkKernelMask valid_kmask) {
  struct ncclComm* comm = inputs->comm;
  return kernelId == ncclSymkKernelId_AllGather_LL && ncclSymkIsGfx950(comm) &&
         !rcclSymkFuncForced(comm, inputs->func) && (valid_kmask >> ncclSymkKernelId_AllGather_ST & 1) &&
         inputs->tuningMask.test(NCCL_TUNING_SYM_KERNEL_ID_OFFSET + ncclSymkKernelId_AllGather_ST) &&
         (inputs->winRegType == ncclSymSendRegRecvReg || inputs->winRegType == ncclSymSendNonregRecvReg) &&
         ncclSymkGfx950AllGatherPrefersStore(comm->nRanks, inputs->nBytes);
}

struct AllowMask {
  ncclSymkKernelMask bits;
  bool has(int id) const {
    return bits >> id & 1;
  }
};

// On gfx1250 in SPX AllGather's LL gives way to the store kernel as it does on gfx950, from the arch table's
// symkAgStoreMinBusBytes. TmaST stands in for ST in a selection that allows only the TDM store kernel. Partition mode
// orders AllGather in rcclSymkAllGatherYieldsInPartitionMode() instead.
static bool rcclSymkAllGatherLLYieldsToSTGfx1250Spx(struct ncclTuningInput_t* const inputs,
                                                    enum ncclSymkKernelId kernelId, ncclSymkKernelMask valid_kmask) {
  struct ncclComm* comm = inputs->comm;
  if (kernelId != ncclSymkKernelId_AllGather_LL || !ncclSymkIsGfx1250(comm) || comm->hasMloPart ||
      rcclSymkFuncForced(comm, inputs->func) ||
      (inputs->winRegType != ncclSymSendRegRecvReg && inputs->winRegType != ncclSymSendNonregRecvReg)) {
    return false;
  }
  const AllowMask allowed{valid_kmask & rcclSymkMaskFromTuning(inputs->tuningMask)};
  bool hasSt = allowed.has(ncclSymkKernelId_AllGather_ST) || allowed.has(ncclSymkKernelId_AllGather_TmaST);
  return hasSt && ncclSymkGfx1250SpxAllGatherPrefersStore(comm->archThresholds, comm->nRanks, inputs->nBytes);
}

// On an unpartitioned gfx1250 ReduceScatter runs the kernel the arch table's symkRsCtas steps pin, unless the user
// forced the choice or that kernel can't run: LL in a grouped launch, or the load kernel without a registered send.
static bool rcclSymkReduceScatterYieldsToPinGfx1250(struct ncclTuningInput_t* const inputs,
                                                    enum ncclSymkKernelId kernelId, ncclSymkKernelMask valid_kmask) {
  struct ncclComm* comm = inputs->comm;
  if (inputs->func != ncclFuncReduceScatter || rcclSymkFuncForced(comm, inputs->func)) return false;
  int blocks;
  enum ncclSymkKernelId pin = ncclSymkGfx1250RsPin(comm, inputs->nBytes, &blocks);
  if (pin == ncclSymkKernelId_Count) return false;
  const AllowMask allowed{valid_kmask & rcclSymkMaskFromTuning(inputs->tuningMask)};
  bool sendReg = inputs->winRegType == ncclSymSendRegRecvReg || inputs->winRegType == ncclSymSendRegRecvNonreg;
  bool runs = pin == ncclSymkKernelId_ReduceScatter_LL ? inputs->nWorks <= 1 : sendReg;
  return allowed.has(pin) && runs && kernelId != pin;
}

// In gfx1250 partition mode AllGather runs LL, then the store kernel, then the hierarchical kernel, each
// from where it overtakes the one before, unless the user forced the choice. If either of the latter two
// can't run, the other covers its range. Below the store kernel's threshold the cost model picks LL, and
// the next kernel stays in for the launches LL cannot take, such as grouped ones.
static bool rcclSymkAllGatherYieldsInPartitionMode(struct ncclTuningInput_t* const inputs,
                                                   enum ncclSymkKernelId kernelId, ncclSymkKernelMask valid_kmask) {
  constexpr int vecSt = ncclSymkKernelId_AllGather_ST;
  constexpr int tmaSt = ncclSymkKernelId_AllGather_TmaST;
  constexpr int vecHier = ncclSymkKernelId_AllGather_HierLsaST;
  constexpr int tmaHier = ncclSymkKernelId_AllGather_HierLsaTmaST;
  struct ncclComm* comm = inputs->comm;
  if (inputs->func != ncclFuncAllGather || !ncclSymkIsGfx1250(comm) || !comm->hasMloPart ||
      rcclSymkFuncForced(comm, inputs->func) ||
      (inputs->winRegType != ncclSymSendRegRecvReg && inputs->winRegType != ncclSymSendNonregRecvReg)) {
    return false;
  }
  const AllowMask allowed{valid_kmask & rcclSymkMaskFromTuning(inputs->tuningMask)};
  int st = allowed.has(vecSt) ? vecSt : tmaSt;
  int hier = allowed.has(vecHier) ? vecHier : tmaHier;
  bool hasSt = allowed.has(st);
  bool hasHier = allowed.has(hier);
  if (!hasSt && !hasHier) return false;
  int afterLL = hasSt ? st : hier;
  if (hasHier && ncclSymkGfx1250AllGatherPrefersHier(comm->nRanks, inputs->nBytes)) return kernelId != hier;
  if (ncclSymkGfx1250AllGatherPrefersStore(comm->nRanks, inputs->nBytes)) return kernelId != afterLL;
  return kernelId != afterLL && kernelId != ncclSymkKernelId_AllGather_LL;
}

// In gfx1250 partition mode ReduceScatter runs LL, then the hierarchical kernel from where it overtakes LL,
// unless the user forced the choice. Where the preferred kernel can't run, such as LL for a grouped launch
// or the others without a registered send window, the flat load kernel is next: below the crossover it
// beats the hierarchical kernel's fixed cost, and above it LL falls far behind it from 16 MiB. Elsewhere
// the hierarchical kernel can't run at all.
static bool rcclSymkReduceScatterYieldsInPartitionMode(struct ncclTuningInput_t* const inputs,
                                                       enum ncclSymkKernelId kernelId, ncclSymkKernelMask valid_kmask) {
  constexpr int ll = ncclSymkKernelId_ReduceScatter_LL;
  constexpr int ld = ncclSymkKernelId_ReduceScatter_LD;
  constexpr int tmaLd = ncclSymkKernelId_ReduceScatter_TmaLD;
  constexpr int hier = ncclSymkKernelId_ReduceScatter_HierLsaLDST;
  struct ncclComm* comm = inputs->comm;
  if (inputs->func != ncclFuncReduceScatter || !ncclSymkIsGfx1250(comm) || !comm->hasMloPart ||
      comm->tuningContext.forced[inputs->func]) {
    return false;
  }
  const AllowMask allowed{valid_kmask & rcclSymkMaskFromTuning(inputs->tuningMask)};
  // The same conditions ncclTuningSymkModelSim puts on LL (no grouping) and on the rest (a registered send).
  bool sendReg = inputs->winRegType == ncclSymSendRegRecvReg || inputs->winRegType == ncclSymSendRegRecvNonreg;
  bool hierFirst = size_t(comm->nRanks) * inputs->nBytes > ncclSymkGfx1250RsLLMaxBytes;
  // TmaLD stands in for LD where a selection allows only the TDM flat load kernel.
  int load = allowed.has(ld) ? ld : tmaLd;
  for (int k : {hierFirst ? hier : ll, load, hierFirst ? ll : hier}) {
    if (allowed.has(k) && (k == ll ? inputs->nWorks <= 1 : sendReg)) {
      return kernelId != k;
    }
  }
  return false;  // None of the three can run; leave the choice to the cost model.
}

// In gfx1250 partition mode AllReduce runs the hierarchical kernel wherever it can, unless the user forced the
// choice. Only the DPX table opens its window, and below the window's floor the flat kernels keep their range.
static bool rcclSymkAllReduceYieldsInPartitionMode(struct ncclTuningInput_t* const inputs,
                                                   enum ncclSymkKernelId kernelId, ncclSymkKernelMask valid_kmask) {
  constexpr int hier = ncclSymkKernelId_AllReduce_HierLsaLDST;
  struct ncclComm* comm = inputs->comm;
  if (inputs->func != ncclFuncAllReduce || !ncclSymkIsGfx1250(comm) || !comm->hasMloPart ||
      comm->tuningContext.forced[inputs->func] || inputs->winRegType != ncclSymSendRegRecvReg) {
    return false;
  }
  const size_t minBytes = rcclArHierSymMinR2(comm->archThresholds, comm->topo != nullptr && comm->topo->nHosts > 1);
  if (minBytes == 0 || inputs->nBytes < minBytes) return false;
  return (valid_kmask >> hier & 1) && inputs->tuningMask.test(NCCL_TUNING_SYM_KERNEL_ID_OFFSET + hier) &&
         kernelId != hier;
}

static int rcclSymkCalculateWarps(struct ncclTuningInput_t* const inputs, enum ncclSymkKernelId kernelId) {
  struct ncclComm* comm = inputs->comm;
  bool isLL = ncclSymkLLKernelMask() >> kernelId & 1;
  bool isLsa = ncclSymkLsaKernelMask() >> kernelId & 1;
  // GIN RS carves its pipeline roles out of blockDim.x and symCheckTmaLaunch() requires the full launch
  // for Tma, so both keep it. The GIN+LSA AG kernel sizes itself from ncclSymkMaxThreads.
  bool fullWidth = ((ncclSymkGinKernelMask() & ~ncclSymkAGKernelMask()) | ncclSymkTmaKernelMask()) >> kernelId & 1;
  int nThreads = ncclSymkMaxThreads;
  if (fullWidth) {
    nThreads = ncclSymkWarpsPerBlock * comm->WarpSize;
  } else if (ncclSymkIsGfx950(comm) && isLsa) {
    // The width tuning is fitted to the gfx950 LSA kernels.
    nThreads = ncclSymkGfx950BlockThreads(inputs->func, isLL, comm->nRanks, inputs->nBytes);
  } else if (ncclSymkGfx1250Tuned(comm) && isLsa) {
    // LL widths stay within the slot buffer ncclSymkInitOnce() sized for this comm.
    nThreads = ncclSymkGfx1250BlockThreads(comm->archThresholds, inputs->func, isLL, comm->nRanks, inputs->nBytes);
    if (isLL) nThreads = std::min(nThreads, ncclSymkGfx1250LLMaxThreads(comm));
  }
  struct ncclSymkHierTuning tuned;
  if (ncclSymkHierLaunchTuning(comm, kernelId, inputs->nBytes, 0, &tuned) && tuned.threads) nThreads = tuned.threads;
  return std::max(1, nThreads / comm->WarpSize);
}
#endif

ncclResult_t ncclTuningSymkModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning,
                                    struct ncclTuningModelState* /*internal*/) {
  ncclResult_t ret = ncclSuccess;
  tuning->selectionTimeUs = NCCL_TUNING_IGNORE;

  if (tuning->symKernelId == ncclSymkKernelId_Count) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ncclSuccess;
  }

  if (!ncclSymkAvailable(inputs->comm, inputs->func, inputs->devRedOp, inputs->datatype, inputs->count)) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ncclSuccess;
  }

  ncclSymkKernelMask tuning_kmask = 1ull << tuning->symKernelId;
  // [RCCL] Use cached ncclSymkMask() when available; fall back to a direct call for callers
  // that don't pre-populate the cache (e.g. stand-alone unit tests).
  ncclSymkKernelMask valid_kmask = inputs->symkMaskCache != 0
    ? inputs->symkMaskCache
    : ncclSymkMask(inputs->comm, inputs->func, inputs->devRedOp, inputs->datatype,
                   inputs->countMax, inputs->symAligned16B, inputs->ginWindowsUnregistered);
  ncclSymkKernelMask window_optional_kmask = ncclSymkLLKernelMask() | ncclGenkKernelMask();
  // Kernels that don't support grouping -- these are symmetric LL kernels.
  ncclSymkKernelMask ungrouped_kmask = ncclSymkLLKernelMask() & ~ncclGenkKernelMask();
  // Symmetric subset of window_optional_kmask.  These kernels may not be available with multiple GPUs per thread,
  // unless the symk devComm has already been initialized.
  ncclSymkKernelMask window_optional_symk_kmask = ungrouped_kmask;
  // Kernels that don't require symmetric user buffers but that have this capability disabled by default.
  ncclSymkKernelMask nowin_kmask = (ncclParamSymNoWinEnable() ? 0 : ungrouped_kmask);
  if ((tuning_kmask & valid_kmask) == 0) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ncclSuccess;
  }

  // The specialized LL kernels do not support grouping; Flow protocols do.
  // While the specialized LL kernels don't require symmetric windows, we currently disable them by default if neither
  // input nor output is symmetric, to avoid performance regressions in common cases (only until the new symmetric cost
  // model is complete).  They can be enabled via NCCL_SYM_NOWIN_ENABLE=1, with the exception of the case of multiple
  // GPUs per thread if the internal symk devComm is not yet initialized (restriction to be removed when the new enqueue
  // becomes the default).
  bool isOneThreadMultiGpus = (inputs->comm->intraRanks > 1 && !ncclParamSingleProcMemRegEnable());
  if ((inputs->nWorks > 1 && (tuning_kmask & ungrouped_kmask) != 0) ||
      (inputs->winRegType == ncclSymSendNonregRecvNonreg &&
       ((tuning_kmask & nowin_kmask) != 0 || ((tuning_kmask & window_optional_symk_kmask) != 0 &&
                                              isOneThreadMultiGpus && !inputs->comm->symkState.initialized)))) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ncclSuccess;
  }

  if ((inputs->func == ncclFuncAllReduce && inputs->winRegType != ncclSymSendRegRecvReg &&
       (tuning_kmask & window_optional_kmask) == 0) ||
      ((inputs->func == ncclFuncBroadcast || inputs->func == ncclFuncAllGather) &&
       inputs->winRegType != ncclSymSendRegRecvReg && inputs->winRegType != ncclSymSendNonregRecvReg &&
       (tuning_kmask & window_optional_kmask) == 0) ||
      ((inputs->func == ncclFuncReduce || inputs->func == ncclFuncReduceScatter) &&
       inputs->winRegType != ncclSymSendRegRecvReg && inputs->winRegType != ncclSymSendRegRecvNonreg &&
       (tuning_kmask & window_optional_kmask) == 0) ||
      (inputs->func == ncclFuncAllGather && inputs->winRegType != ncclSymSendRegRecvReg && inputs->comm->nNodes > 1 &&
       (tuning_kmask & ncclSymkGinKernelMask()) != 0)) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ncclSuccess;
  }

  if ((tuning_kmask & ncclGenkKernelMask()) != 0) return ncclTuningGenkModelSim(inputs, tuning);

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  if (rcclSymkAllGatherLLYieldsToST(inputs, (enum ncclSymkKernelId)tuning->symKernelId, valid_kmask) ||
      rcclSymkAllGatherLLYieldsToSTGfx1250Spx(inputs, (enum ncclSymkKernelId)tuning->symKernelId, valid_kmask) ||
      rcclSymkReduceScatterYieldsToPinGfx1250(inputs, (enum ncclSymkKernelId)tuning->symKernelId, valid_kmask) ||
      rcclSymkAllGatherYieldsInPartitionMode(inputs, (enum ncclSymkKernelId)tuning->symKernelId, valid_kmask) ||
      rcclSymkReduceScatterYieldsInPartitionMode(inputs, (enum ncclSymkKernelId)tuning->symKernelId, valid_kmask) ||
      rcclSymkAllReduceYieldsInPartitionMode(inputs, (enum ncclSymkKernelId)tuning->symKernelId, valid_kmask)) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ncclSuccess;
  }
#endif

  float kTime = FLT_MAX;
  float kSelectionTime = FLT_MAX;
  int kBlocks = 0;
  NCCLCHECK(queryModel(inputs, (enum ncclSymkKernelId)tuning->symKernelId, inputs->nBytes, &kTime, &kSelectionTime,
                       &kBlocks));
  if (kBlocks <= 0 || !std::isfinite(kTime) || kTime >= disableTime) {
    tuning->valid = 0;
    tuning->timeUs = -1.0f;
    tuning->nChannels = 0;
    return ncclSuccess;
  }

  tuning->timeUs = kTime;
  tuning->selectionTimeUs = kSelectionTime;
  tuning->nChannels = kBlocks;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  tuning->maxChannels = kBlocks;
  tuning->nWarps = tuning->symKernelId == ncclSymkKernelId_AlltoAll_LL ?
                     ncclSymkKernelMaxWarps(ncclSymkKernelId_AlltoAll_LL, inputs->devRedOp, inputs->datatype) :
                     rcclSymkCalculateWarps(inputs, (enum ncclSymkKernelId)tuning->symKernelId);
#else
  tuning->nWarps = tuning->symKernelId == ncclSymkKernelId_AlltoAll_LL ?
                     ncclSymkKernelMaxWarps(ncclSymkKernelId_AlltoAll_LL, inputs->devRedOp, inputs->datatype) :
                     ncclSymkMaxThreads / WARP_SIZE;
#endif
  return ret;
}
