/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Declarations for DDA IPC comm setup / teardown (see ipc_init.cu).
 * Safe to include from host C++ (.cc); for implementation details see
 * dda_init_detail.h (CUDA/HIP device-related; use from .cu only).
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "nccl.h"
#include "archinfo.h"

struct ncclComm;

// The communicator-shape half of the DDA IPC comm-init gate: single node, one
// process per GPU, no MNNVL, and an arch the DDA algorithm runs on. The rank
// count is the other half (ncclDdaIpcNranksSupported). This half deliberately
// does not read RCCL_DDA_NRANKS_RELAX, so every rank of a communicator evaluates
// it identically; init.cc's relaxed-ranks consensus check uses it together with
// ncclDdaNranksRelaxConsensusMatters() so that check can only fail init on
// communicators ncclDdaIpcCommInit() could actually run on.
inline bool ncclDdaIpcCommEligibleForAnyRankCount(int nNodes, const void* bootstrap, bool directMode, bool mnnvl,
                                                  const char* archName) {
  const bool ddaArchSupported =
    archName != nullptr && (IsArchMatch(archName, "gfx942") || IsArchMatch(archName, "gfx950"));
  return nNodes == 1 && bootstrap != nullptr && !directMode && !mnnvl && ddaArchSupported;
}

ncclResult_t ncclDdaIpcCommInit(struct ncclComm* comm);
ncclResult_t ncclDdaIpcCommClosePeerMappings(struct ncclComm* comm);
ncclResult_t ncclDdaIpcCommFini(struct ncclComm* comm);
