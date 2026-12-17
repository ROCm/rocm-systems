/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "model.h"

#include "comm.h"
#include "core.h"
#include "cudawrap.h" // RUBIN_AND_LATER
#include "device.h" // MAXCHANNELS
#include "rccl_arch_thresholds.h"

#include <algorithm>
#include <cfloat>
#include <cmath>

// RCCL caps a few LSA kernels below ncclSymkMaxBlocks (or, for the hierarchical kernels, above it).
static int maxBlocksLsa(struct ncclComm* comm, enum ncclSymkKernelId kernelId) {
  switch (kernelId) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  case ncclSymkKernelId_AllGather_ST: {
    const rcclArchThresholds* t = comm->archThresholds;
    if (ncclSymkGfx1250Tuned(comm) && t != nullptr && t->symkAgStoreMaxBlocks > 0) {
      return std::min(ncclSymkMaxBlocks, t->symkAgStoreMaxBlocks);
    }
    return ncclSymkIsGfx950(comm) ? std::min(ncclSymkMaxBlocks, 24) : ncclSymkMaxBlocks;
  }
#endif
  case ncclSymkKernelId_AllGather_HierLsaST:
  case ncclSymkKernelId_AllGather_HierLsaTmaST:
  case ncclSymkKernelId_ReduceScatter_HierLsaLDST:
  case ncclSymkKernelId_AllReduce_HierLsaLDST:
    return ncclSymkHierMaxBlocksLimit(kernelId);
  default:
    (void)comm;
    return ncclSymkMaxBlocks;
  }
}

// Kernels that stage tiles through the Tensor Data Mover.
static bool usesTdm(struct ncclComm* comm, enum ncclSymkKernelId kernelId) {
#if defined(__HIP_PLATFORM_AMD__)
  return (ncclSymkTmaKernelMask() >> kernelId & 1) && ncclSymkTmaAvailable(comm);
#else
  (void)comm, (void)kernelId;
  return false;
#endif
}

// base is the search's precomputed base-model setup on AMD, and unused elsewhere.
static ncclResult_t evaluateLsaEstimate(struct ncclTuningInput_t* input, enum ncclSymkKernelId kernelId, size_t nBytes,
                                        int nBlocks, struct ncclSymkLsaEstimate* estimate, bool* modeled,
                                        const struct ncclSymkLsaBaseParams* base) {
  float selectionCostPercent = 0.0250f;
#if defined(__HIP_PLATFORM_AMD__)
  // [RCCL] lsaA2AArchTuningForComm() in lsa_a2a.cc has no AMD tables, so the A2A model never applies and every
  // candidate uses the base model. If AMD tables are added there, call ncclSymkLsaA2AModel here again, with
  // vrReduction false on AMD: AMD compCap values (e.g. gfx1150 = 115) overlap RUBIN_AND_LATER.
  (void)input, (void)kernelId, (void)nBytes;
  ncclSymkLsaBaseEstimate(base, nBlocks, estimate, modeled);
  if (!*modeled) return ncclSuccess;
#else
  (void)base;
  NCCLCHECK(ncclSymkLsaA2AModel(input, kernelId, nBlocks, &estimate->timeUs, modeled));
  if (*modeled) {
    estimate->ctaSelectionTimeUs = estimate->timeUs;
    bool vrReduction = RUBIN_AND_LATER(input->comm->minCompCap) &&
                       (input->func == ncclFuncReduceScatter || input->func == ncclFuncAllReduce);
    selectionCostPercent = vrReduction ? 0.0100f : 0.0200f;
  } else {
    NCCLCHECK(ncclSymkLsaBaseModel(input, kernelId, nBytes, nBlocks, estimate, modeled));
    if (!*modeled) return ncclSuccess;
  }
#endif
  estimate->selectionTimeUs = estimate->timeUs * (1.0f + selectionCostPercent * nBlocks);
  return ncclSuccess;
}

// Select the CTA count with the shared policy using either the A2A or base model.
ncclResult_t ncclSymkLsaModel(struct ncclTuningInput_t* input, enum ncclSymkKernelId kernelId, size_t nBytes,
                              float* timeUs, float* selectionTimeUs, int* nBlocks) {
  struct ncclComm* comm = input->comm;
  int nMaxBlocks = std::min<int>(maxBlocksLsa(comm, kernelId), input->maxCTAs);
  int nMinBlocks = std::min(input->minCTAs, nMaxBlocks);

  *timeUs = FLT_MAX;
  *nBlocks = 0;

  // minCTAs/maxCTAs are resolved (env > per-call > comm) at task-append time.
  // NCCL_SYM_CTAS is an explicit override of the resolved bounds.
  int nUserCTAs = ncclSymkModelCtasEnvOverride(kernelId);
  if (nUserCTAs > 0) nMinBlocks = nMaxBlocks = nUserCTAs;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  int pinBlocks = 0;
  if (input->func == ncclFuncReduceScatter && ncclSymkGfx1250RsPin(comm, nBytes, &pinBlocks) == kernelId) {
    nMinBlocks = nMaxBlocks = std::min<int>(pinBlocks, input->maxCTAs);
  }
#endif

  // Even CTA counts are preferred for optimal performance, except for when CTAs==1.
  if (nMinBlocks != nMaxBlocks) {
    if (nMinBlocks != 1) nMinBlocks = roundUp(nMinBlocks, 2);
    if (nMaxBlocks != 1) nMaxBlocks = roundDown(nMaxBlocks, 2);
  }

  if (ncclSymkTmaKernelMask() >> kernelId & 1) {
    size_t maxWorkBytes = input->countMax * ncclTypeSize(input->datatype);
    if (!ncclSymkTmaDeepEligible(comm, kernelId, maxWorkBytes, nMinBlocks)) {
      const char* symKernelIdEnv = ncclGetEnv("NCCL_SYM_KERNEL");
      if (symKernelIdEnv) {
        INFO(NCCL_TUNING,
             "NCCL_SYM_KERNEL set to %s. At largest grouped work size %zu Bytes, kernel will not exercise TMA paths.",
             symKernelIdEnv, maxWorkBytes);
      } else if (ncclSymkTmaForced(comm)) {
        INFO(NCCL_TUNING,
             "NCCL_SYM_TMA_ENABLE=2 forces %s. At largest grouped work size %zu Bytes, kernel will not exercise TMA "
             "paths.",
             ncclSymkKernelIdToString(kernelId), maxWorkBytes);
      } else {
        return ncclSuccess;
      }
    } else {
      while (nMaxBlocks > nMinBlocks && !ncclSymkTmaDeepEligible(comm, kernelId, maxWorkBytes, nMaxBlocks)) {
        nMaxBlocks -= (nMaxBlocks == 2 ? 1 : 2);
      }
    }
  }

  double withinPeakFactor = 1.025;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  withinPeakFactor = rcclSymkLsaWithinPeakFactor(kernelId);
#endif

  // maxBlocksLsa() lets the hierarchical kernels exceed ncclSymkMaxBlocks, and
  // NCCL_SYM_HIER_CTAS can raise that as far as MAXCHANNELS.
  struct ncclSymkLsaEstimate candidates[MAXCHANNELS + 1];
  const struct ncclSymkLsaBaseParams* base = nullptr;
#if defined(__HIP_PLATFORM_AMD__)
  struct ncclSymkLsaBaseParams baseParams = {};
  ncclSymkLsaBaseParamsFor(input, kernelId, nBytes, &baseParams);
  base = &baseParams;
#endif
  bool modeled = false;
  NCCLCHECK(evaluateLsaEstimate(input, kernelId, nBytes, nMaxBlocks, &candidates[nMaxBlocks], &modeled, base));
  if (!modeled) return ncclSuccess;
  *nBlocks = nMaxBlocks;
  // Evaluate every candidate before choosing the fewest CTAs within withinPeakFactor of the best estimate
  // (2.5% upstream; per-kernel via rcclSymkLsaWithinPeakFactor on AMD).
  double bestCtaSelectionTimeUs = candidates[nMaxBlocks].ctaSelectionTimeUs;
  for (int candidate = nMinBlocks; candidate < nMaxBlocks; candidate += candidate == 1 ? 1 : 2) {
    struct ncclSymkLsaEstimate& candidateEstimate = candidates[candidate];
    NCCLCHECK(evaluateLsaEstimate(input, kernelId, nBytes, candidate, &candidateEstimate, &modeled, base));
    if (!modeled) {
      candidateEstimate.ctaSelectionTimeUs = INFINITY;
      continue;
    }
    bestCtaSelectionTimeUs = std::min(bestCtaSelectionTimeUs, candidateEstimate.ctaSelectionTimeUs);
#if defined(__HIP_PLATFORM_AMD__)
    // [RCCL] Pre-2.32.6 early exit; the full sweep costs ~2 us per collective.
    if (candidateEstimate.ctaSelectionTimeUs <= withinPeakFactor * candidates[nMaxBlocks].ctaSelectionTimeUs) break;
#endif
  }
  for (int candidate = nMinBlocks; candidate < nMaxBlocks; candidate += candidate == 1 ? 1 : 2) {
    if (candidates[candidate].ctaSelectionTimeUs <= withinPeakFactor * bestCtaSelectionTimeUs) {
      *nBlocks = candidate;
      break;
    }
  }
  *timeUs = candidates[*nBlocks].timeUs;
  *selectionTimeUs = candidates[*nBlocks].selectionTimeUs;

  // TDM throughput keeps scaling with resident blocks, so launch it at the widest allowed count.
  if (usesTdm(comm, kernelId)) *nBlocks = nMaxBlocks;
  if (kernelId == ncclSymkKernelId_AllGather_HierLsaST && nUserCTAs == 0) {
    int tuned = std::clamp(ncclSymkAgHierBlocksForSize(comm->nRanks, nBytes), nMinBlocks, nMaxBlocks);
    struct ncclSymkLsaEstimate tunedEstimate;
    bool tunedModeled = false;
    NCCLCHECK(evaluateLsaEstimate(input, kernelId, nBytes, tuned, &tunedEstimate, &tunedModeled, base));
    if (tunedModeled) {
      *timeUs = tunedEstimate.timeUs;
      *selectionTimeUs = tunedEstimate.selectionTimeUs;
    }
    *nBlocks = tuned;
  }
  // Hierarchical kernels size their own launch: the hierarchical ReduceScatter and AllReduce models have no term for
  // their savings, so their width comes from measurement, within the bounds the user or the communicator set. The
  // hierarchical AllGather trims to the blocks its groups can use, even under a user count.
  struct ncclSymkHierTuning hierTuned;
  if (ncclSymkHierLaunchTuning(comm, kernelId, nBytes, *nBlocks, &hierTuned)) {
    if (kernelId == ncclSymkKernelId_AllGather_HierLsaST || kernelId == ncclSymkKernelId_AllGather_HierLsaTmaST) {
      *nBlocks = hierTuned.blocks;
    } else if (nUserCTAs <= 0) {
      *nBlocks = std::min(std::max(hierTuned.blocks, nMinBlocks), nMaxBlocks);
    }
  }
  return ncclSuccess;
}
