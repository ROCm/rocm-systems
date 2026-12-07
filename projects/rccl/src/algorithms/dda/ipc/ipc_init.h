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

// The DDA IPC clique size: the participant count the IPC path requires by
// default, and the maximum it admits when RCCL_DDA_NRANKS_RELAX=1. Host-safe
// mirror of the device-side constant (nccl_dda_detail::kDdaNranks, itself
// dda::common::NRANKS in ipc_gpu_barrier.h) so host TUs and headers do not have
// to include the device-detail header for the value. ipc_init.cu static_asserts
// the two stay equal.
inline constexpr int kDdaIpcNranks = 8;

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

// True when RCCL_DDA_NRANKS_RELAX=1 (allow 2..8-rank DDA IPC for every DDA IPC
// collective). Default 0. Read per process: must match on every rank of a comm.
bool ncclDdaNranksRelaxEnabled();

// The participant-count floor every DDA IPC collective's selection gate must
// pass to rcclDdaEnabled(): kDdaIpcNranks normally, 2 when
// RCCL_DDA_NRANKS_RELAX=1. One helper because the floor is the same rule for
// AllReduce / AllGather / ReduceScatter / AllToAll; spelling it out per call
// site invites the literal-8 / kDdaNranks drift this replaces.
inline int ncclDdaIpcMinRanks() {
  return ncclDdaNranksRelaxEnabled() ? 2 : kDdaIpcNranks;
}

// Single source of truth for "is nRanks a supported single-node DDA IPC
// participant count": exactly kDdaNranks always; any 2..kDdaNranks when
// RCCL_DDA_NRANKS_RELAX=1. Shared by the DDA IPC collectives (AllReduce /
// AllGather / ReduceScatter / AllToAll) and by the comm-init gate, which must
// agree with them -- otherwise comm init allocates IPC resources that the
// eligibility gate then refuses. Defined here, not in ipc_init.cu, so host tests
// run this rule and fake only the knob (ncclDdaNranksRelaxEnabled()).
inline bool ncclDdaIpcNranksSupported(int nRanks) {
  if (nRanks == kDdaIpcNranks) {
    return true;
  }
  return ncclDdaNranksRelaxEnabled() && nRanks >= 2 && nRanks <= kDdaIpcNranks;
}

// True when nRanks sits in the range where ncclDdaIpcNranksSupported()'s answer
// actually depends on RCCL_DDA_NRANKS_RELAX: 2..kDdaNranks-1. Outside that range
// (exactly kDdaNranks, or too few/many ranks) the supported/unsupported answer
// is the same whether or not the knob is set, so a per-rank mismatch in the env
// var cannot cause ranks to disagree on whether to enter the DDA IPC path. Comm
// init uses this to decide whether checking RCCL_DDA_NRANKS_RELAX agreement
// across ranks is even relevant for a given communicator. Defined here, not in
// ipc_init.cu, so every caller (and every host test) uses this one body rather
// than a stand-in that can drift from it.
inline bool ncclDdaNranksRelaxConsensusMatters(int nRanks) {
  return nRanks >= 2 && nRanks < kDdaIpcNranks;
}

ncclResult_t ncclDdaIpcCommInit(struct ncclComm* comm);
ncclResult_t ncclDdaIpcCommClosePeerMappings(struct ncclComm* comm);
ncclResult_t ncclDdaIpcCommFini(struct ncclComm* comm);
