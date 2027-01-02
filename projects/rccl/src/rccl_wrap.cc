/*
Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include "rccl_common.h"
#include "bootstrap.h"
#include "comm.h"
#include "graph/topo.h"
#include "enqueue.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include "debug.h"
#include "net.h"
#include "amdsmi_wrap.h"
#include "include/graph.h"
#include "register.h"
#include "info.h"
#include "ce_coll.h"
#include "algorithms/dda/all_reduce/dda_all_reduce.h"
#include "algorithms/direct_a2a/all_reduce/direct_a2a_all_reduce.h"
#include "algorithms/dda/all_gather/dda_all_gather.h"
#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"
#if defined(ENABLE_ROCSHMEM_GIN)
#include "algorithms/gin/gin_all_gather.h"
#include "algorithms/gin/gin_all_reduce.h"
#endif
#include "algorithms/dda/alltoall/dda_alltoall.h"
#include "algorithms/dda/broadcast/dda_broadcast.h"
#include "algorithms/gin/gin_alltoall.h"
#include "group.h"
#include "hier_host.h"
#include "sym_kernels.h"
#include "dev_runtime.h"
#include "strongstream.h"
#include "tuning.h"

// Use this param to experiment pipelining new data types besides bfloat16
// Make sure you generate the device code with the new data type (i.e. in generate.py)
RCCL_PARAM(PipelineAllDTypes, "PIPELINE_ALL_DATA_TYPES", 0);

// Use this to assess impact of pipelining on performance.
// Otherwise, it is automatically set for certain archs, datatypes and reduction collectives
RCCL_PARAM(disableReduceCopyPipelining, "DISABLE_REDUCE_COPY_PIPELINING", 0);
RCCL_PARAM(DirectAllGatherThreshold, "DIRECT_ALLGATHER_THRESHOLD", 75497472);
RCCL_PARAM(DirectReduceScatterThreshold, "DIRECT_REDUCE_SCATTER_THRESHOLD", 8388608);
RCCL_PARAM(DirectReduceScatterDisable, "DIRECT_REDUCE_SCATTER_DISABLE", 0);
constexpr int AinicMaxDirectAGScale = 8;
RCCL_PARAM(DirectAllGatherDisable, "DIRECT_ALLGATHER_DISABLE", -1);
// Smallest AllGather, in total bytes, that may connect the direct AllGather's per-peer P2P mesh on a communicator.
// Negative: the default (rcclDirectAllGatherMinBytes); 0: no floor.
RCCL_PARAM(DirectAllGatherMinBytes, "DIRECT_ALLGATHER_MIN_BYTES", -1);
// -1 = unset: fall back to the per-arch default (see rcclCeAllReduceEnabled).
RCCL_PARAM(CeAllReduce, "CE_ALLREDUCE", -1);
RCCL_PARAM(ThreadsPerBlock, "THREADS_PER_BLOCK", -1);
RCCL_PARAM(UnrollFactor, "UNROLL_FACTOR", -1);
// -1 = auto (enabled on gfx1250, disabled elsewhere); 0 = disabled; 1 = bypass CTAPolicy check.
RCCL_PARAM(ForceCeAllReduce, "FORCE_CE_ALLREDUCE", -1);
// Opt-in. Unlike CE AllReduce these do not follow the per-arch default.
RCCL_PARAM(CeReduceScatter, "CE_REDUCESCATTER", 0);
// -1 = auto (enabled on gfx1250, disabled elsewhere); 0 = disabled; 1 = bypass CTAPolicy check.
RCCL_PARAM(ForceSymmetric,   "FORCE_SYMMETRIC",    0);
RCCL_PARAM(ForceDda,         "FORCE_DDA",          0);           // non-zero: prefer DDA over all other backends
RCCL_PARAM(CeArMaxMsgBytes,    "CE_AR_2SHOT_MAX_BYTES",   -1);  // -1 = use ceArMax from arch table (2-shot)
RCCL_PARAM(CeArStagingBytes,   "CE_AR_STAGING_BYTES",   -1);  // -1 = use NCCL_CE_AR_STAGING_BYTES default
RCCL_PARAM(CeArRegMaxMsgBytes, "CE_AR_REG_MAX_MSG_BYTES", -1); // -1 = use ceArRegMax (registered)
// -1 = use arch table. When set, overrides ceNonRegMax and ceRegMax for all
// collectives except AllReduce (which has its own RCCL_CE_AR_*_MSG_BYTES knobs).
// Applies regardless of registration mode (non-reg and reg paths both use this cap).
RCCL_PARAM(CeCollMaxBytes, "CE_COLL_MAX_BYTES", -1);
// -1 = use arch table. When set, overrides symMaxR2 and symMaxR2Graph for all
// collectives. Applies regardless of graph-mode or registration mode.
RCCL_PARAM(SymKMaxBytes, "SYM_K_MAX_BYTES", -1);
RCCL_PARAM(CeArMinMsgBytes,  "CE_AR_2SHOT_MIN_BYTES",  -1);
RCCL_PARAM(CeCollMinBytes,   "CE_COLL_MIN_BYTES",    -1);
RCCL_PARAM(SymKMinBytes,     "SYM_K_MIN_BYTES",      -1);

// Common DDA protocol-tier knobs, shared by every fabric collective (no
// per-collective variants). For a given collective's size:
//   size <= DdaLLThreshold     -> LL    one-shot (16B lines)
//   size <= DdaLL128Threshold  -> LL128 one-shot (128B lines)
//   otherwise                  -> Simple (flat one-shot / tree two-shot)
// Constraint: DdaLLThreshold <= DdaLL128Threshold <= DdaThreshold. Setting an
// enable flag (or its threshold) to 0 disables that tier and falls through to
// the next, so each protocol can be A/B'd in isolation at runtime.
//
// The three thresholds default to kDdaThresholdUnset (-1) rather than to their
// sizes: 0 is a meaningful setting (disable the tier), so "unset" needs a value
// of its own for the arch tables to be able to supply a default. Read them
// through rcclDda{LL,LL128,Vmm}Threshold(), which resolve unset against this
// comm's arch table and yield 0 (no DDA) for arches that have none.
RCCL_PARAM(DdaEnable, "DDA_ENABLE", 1);
RCCL_PARAM(DdaThreshold, "DDA_THRESHOLD", kDdaThresholdUnset);
RCCL_PARAM(DdaLL, "DDA_LL", 1);
RCCL_PARAM(DdaLLThreshold, "DDA_LL_THRESHOLD", kDdaThresholdUnset);
RCCL_PARAM(DdaLLOneShotThreshold, "DDA_LL_ONESHOT_THRESHOLD", (size_t)(1) * 1024 * 1024); // 1 MiB
RCCL_PARAM(DdaLLTwoShotThreshold, "DDA_LL_TWOSHOT_THRESHOLD", (size_t)(2) * 1024 * 1024); // 2 MiB
RCCL_PARAM(DdaLL128OneShotThreshold, "DDA_LL128_ONESHOT_THRESHOLD", (size_t)(4) * 1024 * 1024); // 4 MiB
RCCL_PARAM(DdaLL128TwoShotThreshold, "DDA_LL128_TWOSHOT_THRESHOLD", (size_t)(64) * 1024 * 1024); // 64 MiB
// Opt in to the LDS-staged LL128 two-shot AllReduce writer on gfx1250 wave32 from 2 MiB shards.
RCCL_PARAM(DdaLL128AsyncWire, "DDA_LL128_ASYNC_WIRE", 0);
// LL128 one-shot and cooperative two-shot AllReduce spread each slice's peer loop over a warp group
// (all_reduce_dda_ll128_peerpar.h); 0 keeps the one-warp-per-slice kernels.
RCCL_PARAM(DdaLL128ArPeerParallel, "DDA_LL128_AR_PEER_PARALLEL", 1);
RCCL_PARAM(DdaLL128, "DDA_LL128", kDdaThresholdUnset);
RCCL_PARAM(DdaLL128Threshold, "DDA_LL128_THRESHOLD", kDdaThresholdUnset);
// 0 (default) leaves the hierarchical fabric AllGather off, and the scratch it needs unrequested. 1 lets the
// selector take it inside the arch table's ddaAgHier window.
RCCL_PARAM(DdaAgHier, "DDA_AG_HIER", 0);
// Broadcast DDA: unset follows the arch table (any Broadcast DDA tier), 0 off, >0 on.
RCCL_PARAM(DdaBc, "DDA_BC", kDdaThresholdUnset);
// When set, bypass the per-arch tuning table entirely and use base-commit
// env-var defaults for all thresholds (DDA, CE, symMaxR2).  Useful for
// isolating arch-table effects without rebuilding.
RCCL_PARAM(IgnoreArchTable, "IGNORE_ARCH_TABLE", 0);
rcclBackendMask_t rcclAllReducePreferredBackends(const ncclComm* comm) {
  if (rcclParamForceSymmetric()) return RCCL_BACKEND_SYMMETRIC;
  if (rcclParamForceDda())       return RCCL_BACKEND_DDA;
  if (comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO)
    return RCCL_BACKEND_CE;
  return RCCL_BACKEND_ALL;
}


static inline ncclResult_t rcclSelectDone(const char* coll, bool query,
                                          const rcclCollDecision* d) {
  if (!query) INFO(NCCL_TUNING, "%s selected: algo=%d proto=%d nMaxChannels=%d",
       coll, d->algo, d->protocol, d->nMaxChannels);
  return ncclSuccess;
}

// Returns true when the user has restricted the algorithm set via NCCL_ALGO.
// When true, CE / DDA / Symmetric dispatch is skipped so getAlgoInfo() reaches
// Ring/Tree exactly as the user requested.  Cached to avoid repeated getenv().
bool rcclNcclAlgoEnvIsSet() {
  static int cached = -1;
  if (cached == -1) cached = (ncclGetEnv("NCCL_ALGO") != nullptr) ? 1 : 0;
  return cached == 1;
}

#ifdef ENABLE_WARP_SPEED
RCCL_PARAM(WarpSpeedCuCount, "WARP_SPEED_CU_COUNT", 0);
RCCL_PARAM(WarpSpeedAutoMode, "WARP_SPEED_AUTO", 1);
RCCL_PARAM(WarpSpeedForceEnable, "WARP_SPEED_FORCE_ENABLE", 0);
RCCL_PARAM(WarpSpeedAGThreshold, "WARP_SPEED_AG_THRESHOLD", 134217728);   // 128 MB for AllGather
RCCL_PARAM(WarpSpeedRSThreshold, "WARP_SPEED_RS_THRESHOLD", 2147483648);  // 2 GB for ReduceScatter
RCCL_PARAM(WarpSpeedARThreshold, "WARP_SPEED_AR_THRESHOLD", 67108864);  // 64 MB for AllReduce
#endif

static inline bool rcclCollSupportsRing(ncclFunc_t func) {
  return (func == ncclFuncAllReduce || func == ncclFuncAllGather || func == ncclFuncReduceScatter ||
          func == ncclFuncBroadcast || func == ncclFuncReduce);
}

int32_t rcclGetProtoForGfx120x(ncclFunc_t collectiveFunc, size_t sizePerRank) {
  int returnVal = NCCL_PROTO_SIMPLE;
  int SingleNodeLLCutoffs[] = {/*ncclFuncBroadcast*/ 1536,
                               /*ncclFuncReduce*/ 8192,
                               /*ncclFuncAllGather*/ 98304,
                               /*ncclFuncReduceScatter*/ 98304,
                               /*ncclFuncAllReduce*/ 16384,
                               /*ncclFuncSendRecv*/ 0,
                               /*ncclFuncSend*/ 0,
                               /*ncclFuncRecv*/ 0};
  if (collectiveFunc < sizeof(SingleNodeLLCutoffs) / sizeof(int)) {
    returnVal = (sizePerRank <= SingleNodeLLCutoffs[collectiveFunc]) ? NCCL_PROTO_LL : NCCL_PROTO_SIMPLE;
  }
  return returnVal;
}

int32_t rcclGetProtoForGfx110x(ncclFunc_t collectiveFunc, size_t sizePerRank) {
  int returnVal = NCCL_PROTO_SIMPLE;
  int SingleNodeLLCutoffs[] = {/*ncclFuncBroadcast*/ 1536,
                               /*ncclFuncReduce*/ 1024,
                               /*ncclFuncAllGather*/ 24756,
                               /*ncclFuncReduceScatter*/ 24756,
                               /*ncclFuncAllReduce*/ 65536,
                               /*ncclFuncSendRecv*/ 0,
                               /*ncclFuncSend*/ 0,
                               /*ncclFuncRecv*/ 0};
  if (collectiveFunc < sizeof(SingleNodeLLCutoffs) / sizeof(int)) {
    returnVal = (sizePerRank <= SingleNodeLLCutoffs[collectiveFunc]) ? NCCL_PROTO_LL : NCCL_PROTO_SIMPLE;
  }
  return returnVal;
}

namespace {
inline const rcclArchThresholds* extAlgoArchTable(const ncclComm* comm);
inline bool rcclSymTdmWindowContains(const rcclArchThresholds* table, ncclFunc_t func, size_t totalBytes,
                                     bool spansTrays, bool graphMode);
}

// True when the user set `name` to a non-empty value.
static bool rcclEnvIsSet(const char* name) {
  const char* v = ncclGetEnv(name);
  return v != nullptr && v[0] != '\0';
}

// The user restricted the protocol set via NCCL_PROTO. Cached like rcclNcclAlgoEnvIsSet().
static bool rcclNcclProtoEnvIsSet() {
  static int cached = -1;
  if (cached == -1) cached = getenv("NCCL_PROTO") != nullptr ? 1 : 0;
  return cached == 1;
}

// The arch table's Ring / Tree crossovers come from single-node (one clique) sweeps,
// so they apply only when nNodes == 1; the rank-scaled ones also need
// rankScaledMinRanks ranks. Null when they do not apply.
static const rcclArchThresholds* rcclRingTreeTable(const struct ncclComm* comm, bool rankScaled) {
  if (comm->nNodes != 1) return nullptr;
  const rcclArchThresholds* t = extAlgoArchTable(comm);
  if (t == nullptr) return nullptr;
  if (rankScaled && (t->rankScaledMinRanks <= 0 || comm->nRanks < t->rankScaledMinRanks)) return nullptr;
  return t;
}

// Null when this comm keeps the tuning model's per-rank broadcast ranges.
// Semantics of the ceilings live on rcclArchThresholds.
static const rcclArchThresholds* rcclBroadcastTotalByteTable(const struct ncclComm* comm) {
  const rcclArchThresholds* t = extAlgoArchTable(comm);
  if (t == nullptr || t->bcRingLL128MaxBytes == 0) return nullptr;
  return t;
}

// x^(halves / 2): whole powers by multiplication, the odd half by one sqrt. IEEE rounds both exactly the same way on
// every rank, so ranks given the same x and halves get the same bits. Unsigned halves: no negative powers.
static double rcclHalfPow(int x, unsigned int halves) {
  double v = 1.0;
  for (unsigned int i = 0; i < halves / 2; ++i) {
    v *= x;
  }
  if (halves % 2 != 0) {
    v *= std::sqrt((double)x);
  }
  return v;
}

// Largest single-node rank count the Broadcast Ring LL ceilings were measured at (SPX nodes, one rank per GPU).
static constexpr int kBcSingleNodeRingLLMaxRanks = 8;

// True if any rank sits on a GPU partition. init.cc leaves mloPart undefined only on an unpartitioned GPU, so this
// also sees partition 0, which comm->hasMloPart skips.
static bool rcclCommHasPartitionRank(const struct ncclComm* comm) {
  for (int i = 0; i < comm->nRanks; ++i) {
    if (comm->peerInfo[i].mloPart != NCCL_TOPO_UNDEF) {
      return true;
    }
  }
  return false;
}

static bool rcclCommHasSharedGpuRank(const struct ncclComm* comm) {
  for (int rank = 1; rank < comm->nRanks; ++rank) {
    for (int peer = 0; peer < rank; ++peer) {
      if (comm->peerInfo[rank].hostHash == comm->peerInfo[peer].hostHash &&
          comm->peerInfo[rank].busId == comm->peerInfo[peer].busId) {
        return true;
      }
    }
  }
  return false;
}

// Single-node Broadcast Ring LL ceiling in total bytes (rcclArchThresholds::bcSingleNodeRingLL*); 0 = tuning model.
// min(base x nChannels^(p / 2) x (nRanks - 1)^(q / 2), cap). Every input is uniform across ranks, so every rank
// computes the same ceiling.
// Measured domain: 2 to 8 ranks on SPX nodes, one rank per GPU, all-pairs XGMI with P2P on. A comm outside it keeps the
// model. NCCL_PROTO remains the explicit protocol override for measurements outside this domain.
static size_t rcclBcSingleNodeRingLLMaxBytes(const struct ncclComm* comm) {
  const rcclArchThresholds* t = rcclRingTreeTable(comm, /*rankScaled=*/false);
  if (t == nullptr || comm->nRanks < 2) {
    return 0;
  }
  if (comm->nRanks > kBcSingleNodeRingLLMaxRanks || !(comm->topo->type & RCCL_TOPO_XGMI_ALL) ||
      ncclParamP2pDisable() || comm->peerInfo == nullptr || rcclCommHasPartitionRank(comm) ||
      rcclCommHasSharedGpuRank(comm)) {
    return 0;
  }
  if (t->bcSingleNodeRingLLBaseBytes == 0 || t->bcSingleNodeRingLLCapBytes == 0) {
    return 0;
  }
  const double formula = (double)t->bcSingleNodeRingLLBaseBytes *
                         rcclHalfPow(comm->nChannels, t->bcSingleNodeRingLLChannelPowHalves) *
                         rcclHalfPow(comm->nRanks - 1, t->bcSingleNodeRingLLHopPowHalves);
  if (formula >= (double)t->bcSingleNodeRingLLCapBytes) {
    return t->bcSingleNodeRingLLCapBytes;
  }
  return (size_t)formula;
}

// ReduceScatter Ring LL128 ceiling per rank for 2- and 4-byte types.
static size_t rcclRsRingLL128MaxPerRank(const rcclArchThresholds* t, int nRanks) {
  if (rcclRsSmallComm(t, nRanks) && t->rsSmallCommRingLL128MaxPerRank != 0) return t->rsSmallCommRingLL128MaxPerRank;
  return t->rsRingLL128MaxPerRank;
}

// Arch-table replacements for the tuning model's LL / LL128 ranges (rank-scaled entries).
static void rcclArchProtoRanges(const struct ncclComm* comm, const struct ncclTaskColl* info, uint64_t& llMax,
                                uint64_t& ll128Min, uint64_t& ll128Max) {
  if (comm->nNodes > 1) {
    const rcclArchThresholds* mn = extAlgoArchTable(comm);
    if (mn == nullptr) return;
    if (info->func == ncclFuncAllGather) {
      ll128Max = std::max<uint64_t>(ll128Max, mn->agRingLL128MaxPerRankMultiNode);
    } else if (info->func == ncclFuncReduceScatter) {
      ll128Max = std::max<uint64_t>(ll128Max, mn->rsRingLL128MaxPerRankMultiNode);
    }
    return;
  }
  const rcclArchThresholds* t = rcclRingTreeTable(comm, /*rankScaled=*/true);
  if (t == nullptr) return;
  const uint64_t nRanks = (uint64_t)comm->nRanks;
  if (info->func == ncclFuncAllReduce && info->algorithm == NCCL_ALGO_TREE && t->arTreeLLMaxPerRank != 0) {
    llMax = std::max<uint64_t>(llMax, nRanks * t->arTreeLLMaxPerRank);
    ll128Min = std::max<uint64_t>(ll128Min, nRanks * t->arTreeLLMaxPerRank);
  } else if (info->func == ncclFuncAllGather && t->agRingLL128MaxPerRank != 0) {
    ll128Max = std::max<uint64_t>(ll128Max, t->agRingLL128MaxPerRank);
  } else if (info->func == ncclFuncReduceScatter && t->rsRingLL128MaxPerRank != 0) {
    // The table's band replaces the model's outright (it is narrower at the bottom).
    ll128Min = t->rsRingLL128MinPerRank;
    ll128Max = (ncclTypeSize(info->datatype) == 1 && t->rsRingLL128MaxPerRank1B != 0)
                 ? t->rsRingLL128MaxPerRank1B
                 : rcclRsRingLL128MaxPerRank(t, comm->nRanks);
  }
}

void rcclUpdateCollectiveAlgorithm(struct ncclComm* comm, size_t nBytes, struct ncclTaskColl* info,
                                   float table[][NCCL_NUM_PROTOCOLS]) {
  // With NCCL_PROTO set, rcclUpdateCollectiveProtocol leaves the protocol alone, so a
  // switch to Tree would keep the protocol picked for Ring.
  if (rcclNcclAlgoEnvIsSet() || rcclNcclProtoEnvIsSet()) return;
  if (info->func != ncclFuncAllReduce || info->algorithm != NCCL_ALGO_RING) return;
  size_t maxPerRank = 0;
  if (comm->nNodes == 1) {
    if (const rcclArchThresholds* t = rcclRingTreeTable(comm, /*rankScaled=*/true)) maxPerRank = t->arTreeMaxPerRank;
  } else if (comm->nRanks == comm->nNodes * 8) {
    if (const rcclArchThresholds* t = extAlgoArchTable(comm)) maxPerRank = t->arTreeMaxPerRankMultiNode;
  }
  if (maxPerRank == 0 || nBytes > (uint64_t)comm->nRanks * maxPerRank) return;
  // rcclUpdateCollectiveProtocol then picks Tree LL, LL128 or Simple (above its LL128 ceiling or with LL128 off),
  // so all three must be on offer.
  if (table[NCCL_ALGO_TREE][NCCL_PROTO_LL] == NCCL_ALGO_PROTO_IGNORE ||
      table[NCCL_ALGO_TREE][NCCL_PROTO_LL128] == NCCL_ALGO_PROTO_IGNORE ||
      table[NCCL_ALGO_TREE][NCCL_PROTO_SIMPLE] == NCCL_ALGO_PROTO_IGNORE)
    return;
  info->algorithm = NCCL_ALGO_TREE;
}

// The remote GDR flush flag tuning was measured on gfx950 with 8 GPUs per node only. comm->ibGdrFlushFlag is the
// same on every rank, so every rank makes the same choice.
static bool rcclRemoteFlushTuned(struct ncclComm* comm) {
  return comm->ibGdrFlushFlag && comm->nRanks == comm->nNodes * 8 &&
         IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950");
}

void rcclUpdateCollectiveProtocol(struct ncclComm* comm, size_t const& nBytes, struct ncclTaskColl* info,
                                  float (*table)[NCCL_NUM_PROTOCOLS]) {
  // Honor user input for protocol choice
  const bool userProtocolInput = rcclNcclProtoEnvIsSet();
  size_t sizePerRank = rcclGetSizePerRank(info->func, nBytes, comm->nRanks);

  // Broadcast on a table with total-byte ceilings (gfx1250 DPX). NCCL_PROTO still wins.
  if (!userProtocolInput && info->func == ncclFuncBroadcast) {
    if (const rcclArchThresholds* t = rcclBroadcastTotalByteTable(comm)) {
      info->protocol = NCCL_PROTO_SIMPLE;
      if (nBytes > 0 && nBytes <= t->bcRingLLMaxBytes) {
        info->protocol = NCCL_PROTO_LL;
      }
#if defined(ENABLE_LL128)
      if (comm->topo->ll128Enabled && nBytes > t->bcRingLLMaxBytes && nBytes <= t->bcRingLL128MaxBytes) {
        info->protocol = NCCL_PROTO_LL128;
      }
#endif
      return;
    }
  }

  if (!userProtocolInput && IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") && comm->nNodes == 1 &&
      (info->func == ncclFuncAllGather) && sizePerRank <= 88448) {
    // Change LL protocol threshold
    info->protocol = NCCL_PROTO_LL;
  } else if (!userProtocolInput && IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") &&
             comm->nNodes == 1 && (info->func == ncclFuncReduceScatter) && sizePerRank <= 1048576) {
#ifdef ENABLE_WARP_SPEED
    if (sizePerRank <= 131072)
#endif
    {
      // Change LL protocol threshold
      info->protocol = NCCL_PROTO_LL;
    }
  } else if (!userProtocolInput && IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942") &&
             comm->nNodes == 1 && (info->func == ncclFuncReduceScatter) && sizePerRank <= 352128) {
    // Change LL protocol threshold
    info->protocol = NCCL_PROTO_LL;
  } else if (!userProtocolInput && IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx120" /*match gfx120x*/)) {
    if (comm->nNodes == 1) {
      info->protocol = rcclGetProtoForGfx120x(info->func, sizePerRank);
    }
    /**
     * Prefer Simple when P2P is off for any pair (NCCL_P2P_DISABLE, or a pair blocked by IPC export or peer access).
     * LL over SHM is correct (prims_ll.h polls the host-memory send head with system scope); Simple was chosen because
     * system-scope LL performs poorly on gfx120x. This is a performance choice, not needed for correctness, and keeps
     * a blocked pair on the protocol that NCCL_P2P_DISABLE=1 already selects.
     */
    bool p2p_disabled = rcclP2pOffSomewhere(comm);
    if (p2p_disabled) {
      info->protocol = NCCL_PROTO_SIMPLE;
    }
  } else if (!userProtocolInput && IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx110" /*match gfx110x*/)) {
    if (comm->nNodes == 1) {
      info->protocol = rcclGetProtoForGfx110x(info->func, sizePerRank);
    }
  } else if (!userProtocolInput &&
             (comm->nNodes >= 2 || IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1250")) &&
             (info->func == ncclFuncReduceScatter || info->func == ncclFuncAllGather ||
              info->func == ncclFuncAllReduce || info->func == ncclFuncBroadcast || info->func == ncclFuncReduce)) {
    auto tunableIndex = rcclGetTunableIndex(info->func);
    auto llMin = comm->minMaxLLRange[tunableIndex][NCCL_PROTO_LL][RCCL_PROTOCOL_MIN_IDX];
    auto llMax = comm->minMaxLLRange[tunableIndex][NCCL_PROTO_LL][RCCL_PROTOCOL_MAX_IDX];

    auto ll128Min = comm->minMaxLLRange[tunableIndex][NCCL_PROTO_LL128][RCCL_PROTOCOL_MIN_IDX];
    auto ll128Max = comm->minMaxLLRange[tunableIndex][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX];

    // Only override model choices if min/max cutoff points are set in the tuning models
    if ((ll128Max != RCCL_LL_LIMITS_UNDEFINED) || (llMax != RCCL_LL_LIMITS_UNDEFINED)) {
      rcclArchProtoRanges(comm, info, llMax, ll128Min, ll128Max);
      // Keep it simple unless otherwise required
      info->protocol = NCCL_PROTO_SIMPLE;
      if (sizePerRank <= llMax && sizePerRank > llMin) {
        info->protocol = NCCL_PROTO_LL;
      }
#if defined(ENABLE_LL128)
      // When LL128 is performant, the next condition overrides the previous LL choice
      if (comm->topo->ll128Enabled) {
        if (info->func == ncclFuncAllReduce) {
          if (comm->nNodes > 2) {
            ll128Max *= 3.8; // Scale max message size for n > 2 since Tree has special behavior at 2 nodes
          }
          // ll128Max += (log2i(comm->nNodes) - 1) * comm->minMaxLLRange[tunableIndex][NCCL_PROTO_LL128][RCCL_PROTOCOL_FACTOR_IDX];
          // Arch-table AllReduce LL128 ceilings (gfx1250: AICOMRCCL-2874/2875).
          if (const rcclArchThresholds* t = rcclRingTreeTable(comm, /*rankScaled=*/false)) {
            if (info->algorithm == NCCL_ALGO_TREE && t->arTreeLL128Unlimited) {
              ll128Max = UINT64_MAX;
            } else if (info->algorithm != NCCL_ALGO_TREE && t->arRingLL128MaxPerRank != 0) {
              ll128Max = std::max<uint64_t>(ll128Max, (uint64_t)comm->nRanks * t->arRingLL128MaxPerRank);
            }
          }
        }
        // With RCCL_IB_GDR_FLUSH_FLAG_TUNE=1 (the scaled collective LL128 buffer, rcclScaleCollLl128BuffSize),
        // ReduceScatter on gfx950 with 8 GPUs per node uses Ring/LL128 up to 7 MiB per rank: it beats Ring/Simple
        // there on 2-16 nodes (+10% at 7 MiB); Ring/Simple wins from 8 MiB. With the default buffer Ring/LL128 needs
        // a second loop there and loses.
        if (info->func == ncclFuncReduceScatter && comm->buffSizes[NCCL_PROTO_LL128] > comm->p2pLl128BuffSize &&
            rcclRemoteFlushTuned(comm))
          ll128Max = std::max<uint64_t>(ll128Max, 7 << 20);
        if (sizePerRank <= ll128Max && sizePerRank > ll128Min) {
          info->protocol = NCCL_PROTO_LL128;
        }
      }
#endif
    } else if (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942") ||
               IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950")) {
      // Warn that model detection for the above listed architectures did not work as expected
      // Add supported archs to this condition as they come
      // Also make sure the tuning_model and model detection are updated for new archs
      static bool failedWarn = false;
      if (!failedWarn) {
        WARN("LL cutoff points not detected for a supported arch %s", comm->topo->nodes[GPU].nodes[0].gpu.gcn);
        failedWarn = true;
      }
    }
  }

  // Single-node Broadcast: Ring Simple becomes Ring LL up to the per-arch ceiling when the cost table offers Ring LL.
  if (!userProtocolInput && info->func == ncclFuncBroadcast && info->algorithm == NCCL_ALGO_RING &&
      info->protocol == NCCL_PROTO_SIMPLE && table != nullptr && table[NCCL_ALGO_RING][NCCL_PROTO_LL] >= 0.0) {
    const size_t llMax = rcclBcSingleNodeRingLLMaxBytes(comm);
    if (nBytes > 0 && nBytes <= llMax) {
      info->protocol = NCCL_PROTO_LL;
    }
  }
}

// RCCL_IB_GDR_FLUSH_FLAG_TUNE=1 turns on the gfx950 multi-node tuning below for communicators that use the remote
// GDR flush flag with 8 GPUs per node on 2-8 or 16 nodes: a 4x collective LL128 buffer, the all_reduce switch
// points and channel count, and reduce_scatter Ring/LL128 up to 7 MiB per rank.
RCCL_PARAM(IbGdrFlushFlagTune, "IB_GDR_FLUSH_FLAG_TUNE", 0);
static constexpr int kRemoteFlushLl128BuffScale = 4;
static constexpr int kRemoteFlushArRingSimpleNchannels = 48;

static bool rcclRemoteFlushTuneNodes(struct ncclComm* comm) {
  return (comm->nNodes >= 2 && comm->nNodes <= 8) || comm->nNodes == 16;
}

// Ring all_reduce moves one LL128 chunk per channel per rank per loop, so data past chunk * nChannels * nRanks
// needs a second loop at full ring latency and loses about a third of its bandwidth. A larger buffer lifts that
// limit; send/recv keeps the default size (comm->p2pLl128BuffSize), since it allocates one buffer per network
// peer and channel and would grow with the node count. Not applied when NCCL_LL128_BUFFSIZE is set.
void rcclScaleCollLl128BuffSize(struct ncclComm* comm) {
  if (rcclParamIbGdrFlushFlagTune() == 0 || !rcclRemoteFlushTuneNodes(comm) || !comm->topo->ll128Enabled ||
      !rcclRemoteFlushTuned(comm))
    return;
  comm->buffSizes[NCCL_PROTO_LL128] = comm->p2pLl128BuffSize * kRemoteFlushLl128BuffScale;
  INFO(NCCL_INIT, "LL128 buffer for collectives %d (x%d), for send/recv %d", comm->buffSizes[NCCL_PROTO_LL128],
       kRemoteFlushLl128BuffScale, comm->p2pLl128BuffSize);
}

// Bytes per node that Ring/LL128 all_reduce moves in one loop.
static size_t rcclRingLl128OneLoopPerNode(struct ncclComm* comm, int nChannels) {
  const size_t chunk =
    (size_t)(comm->buffSizes[NCCL_PROTO_LL128] / NCCL_STEPS) / comm->ll128LineElems * comm->ll128DataElems;
  return chunk * nChannels * (comm->nRanks / comm->nNodes);
}

extern int64_t ncclParamMinNchannels();
extern int64_t ncclParamMaxNchannels();
extern int ncclMaxNchannels();  // connect.cc: NCCL_MAX_NCHANNELS / NCCL_MAX_NRINGS / NCCL_WORK_ARGS_BYTES

// gfx950 multi-node choices with the remote GDR flush flag, 8 GPUs per node, all choices measured.
//
// reduce_scatter (2-8 nodes): from 6 MB per rank, Simple beats LL128 (by 15-30% at 8 MB per rank), so LL128
// stops there instead of at the 8 MB per rank of tuning_model_6; 7 MiB with the scaled LL128 buffer, also on
// 16 nodes, where Ring/Simple wins at 8 MiB per rank.
//
// all_reduce, 2-8 nodes: Ring/LL128 from 16 MB per node (12 with RCCL_IB_GDR_FLUSH_FLAG_TUNE) to 32 MB per node,
// Tree/Simple to 64 MB per node, then Ring/Simple, where the cost model goes from Ring/LL128 straight to
// Ring/Simple a size late. With RCCL_IB_GDR_FLUSH_FLAG_TUNE, Ring/LL128 runs until it would need a second loop
// (24.5 MiB per node with the default buffer, 98 MiB with x4), and Ring/Simple uses 48 channels up to 128 MB per
// node.
// all_reduce, 16 nodes (RCCL_IB_GDR_FLUSH_FLAG_TUNE): Tree/Simple beats Tree/LL128 from 8 MB per node; above 64 MB
// per node the cost model already picks the fastest choice.
//
// Returns the channel count for the choice made, or 0 to keep RCCL's own.
int rcclUpdateRemoteFlushAlgoProto(struct ncclComm* comm, size_t nBytes, struct ncclTaskColl* info,
                                   float (*table)[NCCL_NUM_PROTOCOLS]) {
  static int userInput = -1;
  if (userInput == -1) userInput = (ncclGetEnv("NCCL_ALGO") || ncclGetEnv("NCCL_PROTO")) ? 1 : 0;
  if (userInput || comm->nNodes < 2 || !rcclRemoteFlushTuned(comm)) return 0;
  const bool ll128Scaled = comm->buffSizes[NCCL_PROTO_LL128] > comm->p2pLl128BuffSize;
  if (info->func == ncclFuncReduceScatter) {
    const size_t ll128MaxPerRank = (size_t)(ll128Scaled ? 7 : 6) << 20;
    if ((comm->nNodes <= 8 || (ll128Scaled && comm->nNodes == 16)) && info->protocol == NCCL_PROTO_LL128 &&
        info->algorithm < NCCL_NUM_ALGORITHMS &&
        rcclGetSizePerRank(info->func, nBytes, comm->nRanks) > ll128MaxPerRank &&
        table[info->algorithm][NCCL_PROTO_SIMPLE] >= 0.0)
      info->protocol = NCCL_PROTO_SIMPLE;
    return 0;
  }
  if (info->func != ncclFuncAllReduce) return 0;
  const bool arTune = rcclParamIbGdrFlushFlagTune() != 0;
  if (comm->nNodes > 8 && !(arTune && comm->nNodes == 16)) return 0;
  if (info->algorithm != NCCL_ALGO_RING && info->algorithm != NCCL_ALGO_TREE) return 0;
  const size_t perNode = nBytes / comm->nNodes;
  int algorithm, protocol;
  int nChannels = 0;
  if (comm->nNodes == 16) {
    if (perNode < (8 << 20) || perNode > (64 << 20)) return 0;
    algorithm = NCCL_ALGO_TREE;
    protocol = NCCL_PROTO_SIMPLE;
  } else if (perNode >= (64 << 20)) {
    algorithm = NCCL_ALGO_RING;
    protocol = NCCL_PROTO_SIMPLE;
    // A user channel count (NCCL_MIN/MAX_NCHANNELS) wins.
    if (arTune && perNode < (128 << 20) && ncclParamMaxNchannels() <= 0 && ncclParamMinNchannels() <= 0)
      nChannels = kRemoteFlushArRingSimpleNchannels;
  } else if (perNode < (arTune ? (12 << 20) : (16 << 20))) {
    return 0;
  } else if (arTune ? perNode <= rcclRingLl128OneLoopPerNode(comm, comm->nChannels)
                                     : perNode < (32 << 20)) {
    algorithm = NCCL_ALGO_RING;
    protocol = NCCL_PROTO_LL128;
  } else {
    algorithm = NCCL_ALGO_TREE;
    protocol = NCCL_PROTO_SIMPLE;
  }
  if (table[algorithm][protocol] < 0.0) return 0; // unavailable, including NCCL_ALGO_PROTO_IGNORE
  info->algorithm = algorithm;
  info->protocol = protocol;
  return nChannels > 0 ? nChannels : 0;
}

ncclResult_t rcclGetAlgoProtoIndex(const char* envStr, const char* algoProtoString[], int nEntries, int& result) {
  if (envStr) {
    for (int i = 0; i < nEntries; ++i) {
      if (strcasecmp(envStr, algoProtoString[i]) == 0) {
        result = i;
        return ncclSuccess;
      }
    }
    static bool failedProtoWarn = false;
    if (!failedProtoWarn) {
      WARN("Invalid algo or protocol string passed %s", envStr);
      failedProtoWarn = true;
      return ncclInvalidUsage;
    }
  }
  return ncclInvalidUsage;
}

extern int64_t ncclParamMultiSegmentRegister();
extern int64_t rcclParamForceCe();
RCCL_PARAM(ChannelTuningEnable, "CHANNEL_TUNING_ENABLE", 1);

void rcclUpdateCollectiveChannels(struct ncclComm* comm, size_t nBytes, const struct ncclTaskColl* info, int& nc) {
  if (info->func != ncclFuncReduceScatter || info->algorithm != NCCL_ALGO_RING || info->protocol != NCCL_PROTO_SIMPLE)
    return;
  // A user channel count (NCCL_MIN/MAX_NCHANNELS) wins.
  if (ncclParamMaxNchannels() > 0 || ncclParamMinNchannels() > 0) return;
  const rcclArchThresholds* t = rcclRingTreeTable(comm, /*rankScaled=*/true);
  if (t == nullptr || t->rsRingSimpleCappedChannels <= 0) return;
  const size_t perRank = nBytes / (size_t)comm->nRanks;
  if (perRank > t->rsRingLL128MaxPerRank && perRank <= t->rsRingSimpleCappedMaxPerRank)
    nc = std::min(nc, t->rsRingSimpleCappedChannels);
}

ncclResult_t rcclOverrideChannels(struct ncclComm* comm, ncclFunc_t coll, size_t nBytes, int& nc) {
  if (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1250")) {
    INFO(NCCL_TUNING, "RCCL channel thresholds not applied for gfx1250 (see rcclUpdateCollectiveChannels)");
    return ncclSuccess;
  }
  const bool isGfx_110x_120x = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx110") ||
                               IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx120");
  // Make an exception for gfx110x and gfx120x
  if ((!isGfx_110x_120x && (comm->nNodes < 2)) || !rcclParamChannelTuningEnable()) {
    INFO(NCCL_TUNING, "RCCL Channel Tuning not applied");
    return ncclSuccess;
  }

  if ((comm->nRanks == comm->nNodes) && !rcclIsGfx1151Gfx117x(comm->topo->nodes[GPU].nodes[0].gpu.gcn)) {
    INFO(NCCL_TUNING, "RCCL tuning model channel thresholds not applied for single GPU per node case");
    return ncclSuccess;
  }

  auto tunableIndex = rcclGetTunableIndex(coll);
  if (tunableIndex == RCCL_UNSUPPORTED_TUNABLE) {
    INFO(NCCL_TUNING, "tunableIndex:%i not supported", tunableIndex);
    return ncclSuccess;
  }

  int minCTAs = comm->config.minCTAs;
  int maxCTAs = comm->config.maxCTAs;
  int scalingFactor = 1;
#ifdef ENABLE_WARP_SPEED
  if (comm->topo->warpSpeedEnabled) {
    scalingFactor = comm->warpSpeedChannelMultiplier; // each CU can handle 4 warps
  }
#endif
  int minNChannels = ncclParamMinNchannels();
  int maxNChannels = std::max(comm->nChannels / scalingFactor, static_cast<int>(ncclParamMaxNchannels()));
  size_t bytesPerRank = divUp(nBytes, comm->nRanks);
  const int myRank = comm->rank;

  for (int channelCountIndex = 0; channelCountIndex < RCCL_CHANNELS_TUNABLE_ENTRIES; ++channelCountIndex) {
    size_t minByteThreshold = comm->minMaxChannelThresholds[tunableIndex][channelCountIndex][0];
    size_t maxByteThreshold = comm->minMaxChannelThresholds[tunableIndex][channelCountIndex][1];
    if (myRank == 0) {
      INFO(NCCL_TUNING,
           "nBytes:%lu bytesPerRank:%lu minByteThreshold:%lu maxByteThreshold:%lu  NCCL_MIN_NCHANNELS:%i or "
           "NCCL_MAX_NCHANNELS:%i minCTAs:%i maxCTAs:%i",
           nBytes, bytesPerRank, minByteThreshold, maxByteThreshold, minNChannels, maxNChannels, minCTAs, maxCTAs);
    }
    if (minByteThreshold == CHAN_THRESHOLDS_UNDEFINED || maxByteThreshold == CHAN_THRESHOLDS_UNDEFINED) {
      INFO(NCCL_TUNING, "RCCL tuning model does not define threshold for coll:%i and nbytes:%lu", coll, nBytes);
      break; // Skip undefined thresholds
    }

    if (bytesPerRank > minByteThreshold && bytesPerRank <= maxByteThreshold) {
      int channelCount = comm->minMaxChannelThresholds[tunableIndex][channelCountIndex][2];

      // honor user's min/max channels defined through NCCL_MIN_NCHANNELS and NCCL_MAX_NCHANNELS
      if (channelCount >= minNChannels && channelCount <= maxNChannels && channelCount >= minCTAs &&
          channelCount <= maxCTAs) {
        nc = comm->minMaxChannelThresholds[tunableIndex][channelCountIndex][2];
        if (myRank == 0) {
          INFO(NCCL_TUNING,
               "RCCL tuning model overrides nchannels to %i, channels may be decreased further due to "
               "MinTrafficPerchannel thresholds",
               channelCount);
        }
      } else {
        if (myRank == 0) {
          INFO(NCCL_TUNING,
               "RCCL tuning model cannot override nchannels to %i due to conflicting NCCL_MIN_NCHANNELS:%i or "
               "NCCL_MAX_NCHANNELS:%i minCTAs:%i maxCTAs:%i",
               channelCount, minNChannels, maxNChannels, minCTAs, maxCTAs);
        }
      }

      break;
    }
  }
  return ncclSuccess;
}

ncclResult_t rcclOverrideProtocol(const char* ncclProtoStr[], float table[][NCCL_NUM_PROTOCOLS],
                                  struct ncclTaskColl* info) {
  static const char* protoOverrideEnv = ncclGetEnv("RCCL_OVERRIDE_PROTO");
  static bool validInput = true;
  if (!validInput) return ncclInvalidUsage;

  if (protoOverrideEnv) {
    static int protoVal = NCCL_PROTO_UNDEF;
    if (protoVal == NCCL_PROTO_UNDEF) {
      if (rcclGetAlgoProtoIndex(protoOverrideEnv, ncclProtoStr, NCCL_NUM_PROTOCOLS, protoVal) != ncclSuccess) {
        validInput = false;
        return ncclInvalidUsage;
      }
    }
    if (protoVal > NCCL_PROTO_UNDEF) {
      if (table[info->algorithm][protoVal] == NCCL_ALGO_PROTO_IGNORE) {
        WARN("Failed to force unsupported protocol %s for function %s with datatype %s", protoOverrideEnv,
             ncclFuncToString(info->func), ncclDatatypeToString(info->datatype));
        return ncclInternalError;
      } else {
        info->protocol = protoVal;
      }
    }
  }
  return ncclSuccess;
}

ncclResult_t rcclOverrideAlgorithm(const char* ncclAlgoStr[], float table[][NCCL_NUM_PROTOCOLS],
                                   struct ncclTaskColl* info) {
  static const char* algoOverrideEnv = ncclGetEnv("RCCL_OVERRIDE_ALGO");
  static bool validInput = true;
  if (!validInput) return ncclInvalidUsage;

  if (algoOverrideEnv) {
    static int algoVal = NCCL_ALGO_UNDEF;
    if (algoVal == NCCL_ALGO_UNDEF) {
      if (rcclGetAlgoProtoIndex(algoOverrideEnv, ncclAlgoStr, NCCL_NUM_ALGORITHMS, algoVal) != ncclSuccess) {
        validInput = false;
        return ncclInvalidUsage;
      }
    }
    if (algoVal > NCCL_ALGO_UNDEF) {
      if (table[algoVal][info->protocol] == NCCL_ALGO_PROTO_IGNORE) {
        WARN("Failed to force unsupported algorithm %s for function %s with datatype %s", algoOverrideEnv,
             ncclFuncToString(info->func), ncclDatatypeToString(info->datatype));
        return ncclInternalError;
      } else {
        info->algorithm = algoVal;
      }
    }
  }
  return ncclSuccess;
}

void rcclUpdateThreadThreshold(struct ncclComm* comm, size_t const& nBytes, struct ncclTaskColl* info,
                               int& threadThreshold) {
  // Honor user input for thread thresholds
  static int userChannelControlInput = -2;
  if (userChannelControlInput == -2) {
    const char* inputStr = getenv("NCCL_THREAD_THRESHOLDS");
    if (!inputStr) {
      inputStr = getenv("NCCL_MAX_NCHANNELS");
    }
    if (!inputStr) {
      inputStr = getenv("NCCL_MIN_NCHANNELS");
    }
    userChannelControlInput = !inputStr ? 0 : 1;
  }

  if (!userChannelControlInput && comm->nNodes >= 2 &&
      (info->func == ncclFuncReduceScatter || info->func == ncclFuncAllGather)) {
    auto tunableIndex = rcclGetTunableIndex(info->func);
    auto tunedThreshold = comm->minMaxLLRange[tunableIndex][info->protocol][RCCL_PROTOCOL_THREAD_THRESHOLD_IDX];
    if (tunedThreshold != RCCL_LL_LIMITS_UNDEFINED) {
      threadThreshold = tunedThreshold * comm->nRanks;
    }
  }
}

void rcclSetPipelining(struct ncclComm* comm, size_t const& nBytes, struct ncclTaskColl* info) {
  info->pipeline = 0; // Default to no pipelining
  if (rcclParamdisableReduceCopyPipelining() || IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950")) {
    return;
  }
  const bool dtypeOK = (info->datatype == ncclBfloat16) || rcclParamPipelineAllDTypes();

  if (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942") && dtypeOK) {
    switch (info->func) {
    // For multi-node case, we check if the number of bytes (`nBytes`) satisfies
    // the Bf16 Limit Equation for bf16 all_reduce on MI300:
    // 512MB × 2^(log2[nNodes] - 1), nNodes > 1
    // The above equation is derived from the tuning results of the bf16 all_reduce on MI300.
    case ncclFuncAllReduce:
      if (comm->nNodes == 1 ||
          ((comm->nNodes > 1) && nBytes <= (1ULL << 29 /*512MB*/) * (1ULL << (log2i(comm->nNodes) - 1)))) {
        info->pipeline = 1;
      }
      break;

    case ncclFuncReduceScatter:
    case ncclFuncReduce:
      info->pipeline = 1;
      break;

    default:
      break;
    }
  }
}

extern ncclResult_t getAlgoInfo(struct ncclComm* comm, struct ncclTaskColl* task, int collNetSupport, int nvlsSupport,
                                int numPipeOps, ncclSimInfo_t* simInfo = NULL);
extern int rcclKernelPackedChannels(struct ncclComm* comm, ncclFunc_t func, size_t count, ncclDataType_t datatype,
                                    int protocol, int nMaxChannels);

ncclResult_t rcclHierarchicalAlgoInfo(struct ncclComm* comm, ncclFunc_t coll, uint64_t count, ncclDataType_t dataType,
                                      int* algo, int* protocol, int* maxChannels) {
  const bool isAllGather = (coll == ncclFuncAllGather);
  ncclComm* interComm = comm->hierarchicalInterComm;
  ncclComm* intraComm = comm->hierarchicalIntraComm;
  int nNodes = interComm->nRanks;

  *algo =
    isAllGather ? rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER : rcclAddonAlgos_t::RCCL_HIERARCHICAL_REDUCESCATTER;

  // Inter-node phase. Direct AllGather is only tuned up to 16 nodes.
  size_t interMsgSize = count * ncclTypeSize(dataType) * nNodes;
  bool interDirect = isAllGather ? (nNodes <= 16 && rcclUseAllGatherDirect(interComm, interMsgSize)) :
                                   rcclUseReduceScatterDirect(interComm, interMsgSize);
  if (interDirect) {
    *protocol = NCCL_PROTO_SIMPLE;
    *maxChannels = interComm->p2pnChannels;
  } else {
    struct ncclTaskColl task = {};
    task.func = coll;
    task.count = count;
    task.datatype = dataType;
    NCCLCHECK(getAlgoInfo(interComm, &task, 0, 0, 1));
    *protocol = task.protocol;
    *maxChannels = task.nMaxChannels;
  }

  // Intra-node phase. The hierarchical ReduceScatter never runs Direct intra-node,
  // so only AllGather gets the fast path here.
  int intraProto, intraChan;
  size_t intraCount = count * nNodes;
  size_t intraMsgSize = intraCount * ncclTypeSize(dataType) * intraComm->nRanks;
  if (isAllGather && rcclUseAllGatherDirect(intraComm, intraMsgSize)) {
    intraProto = NCCL_PROTO_SIMPLE;
    intraChan = intraComm->p2pnChannels;
  } else {
    struct ncclTaskColl task = {};
    task.func = coll;
    task.count = intraCount;
    task.datatype = dataType;
    NCCLCHECK(getAlgoInfo(intraComm, &task, 0, 0, 1));
    intraProto = task.protocol;
    intraChan = task.nMaxChannels;
  }

  // For hierarchical algorithm, only the inter-comm protocol/channels are
  // reported in rccl-tests -A output.
  // The intra-comm values are logged below for debugging purposes
  INFO(NCCL_TUNING, "Hierarchical %s inter: proto=%d channels=%d, intra: proto=%d channels=%d", isAllGather ? "AG" : "RS",
       *protocol, *maxChannels, intraProto, intraChan);
  return ncclSuccess;
}

static void rcclAlltoAllFallback(struct ncclComm* comm, struct rcclCollDecision* decision) {
  decision->algo = RCCL_DIRECT_ALLTOALL;
  decision->protocol = NCCL_PROTO_SIMPLE;
  decision->nMaxChannels = comm->p2pnChannels;
}

ncclResult_t rcclGetAlgoInfo(struct ncclComm* comm, ncclFunc_t coll, uint64_t count, ncclDataType_t dataType,
                             int collNetSupport, int nvlsSupport, int numPipeOps, int* algo, int* protocol,
                             int* maxChannels) {
  RCCL_STATIC_EXPOSE_CHECK();
  int nRanks;
  NCCLCHECK(ncclCommCount(comm, &nRanks));
  size_t msgSize = count * ncclTypeSize(dataType) * nRanks;
  if ((coll == ncclFuncAllGather && rcclUseHierarchicalAllGather(comm, msgSize)) ||
      (coll == ncclFuncReduceScatter && rcclUseHierarchicalReduceScatter(comm, msgSize))) {
    return rcclHierarchicalAlgoInfo(comm, coll, count, dataType, algo, protocol, maxChannels);
  }
  if (coll == ncclFuncAllGather && rcclUseAllGatherDirect(comm, msgSize)) {
    *algo = rcclAddonAlgos_t::RCCL_DIRECT_ALLGATHER;
    *protocol = NCCL_PROTO_SIMPLE; // TODO: consider LL for small messages
    *maxChannels = comm->p2pnChannels;
    return ncclSuccess;
  }
  // AlltoAll has no tuned ring/tree kernel: taskAppend() splits it into per-peer
  // Send/Recv over the p2p channels, so report that shape. The backend-aware
  // answer (DDA / CE / pivot for these operands) comes from rcclGetCollImplInfo().
  if (coll == ncclFuncAlltoAll) {
    struct rcclCollDecision decision{};
    rcclAlltoAllFallback(comm, &decision);
    *algo = decision.algo;
    *protocol = decision.protocol;
    *maxChannels = decision.nMaxChannels;
    return ncclSuccess;
  }
  struct ncclTaskColl task = {};
  task.func = coll;
  task.count = count;
  task.datatype = dataType;
  NCCLCHECK(getAlgoInfo(comm, &task, collNetSupport, nvlsSupport, numPipeOps));
  *protocol = task.protocol;
#ifdef ENABLE_WARP_SPEED
  *maxChannels = task.useWarpSpeed ? task.nMaxChannels / task.nWarps : task.nMaxChannels;
  *algo = task.useWarpSpeed ? rcclAddonAlgos_t::RCCL_WARP_SPEED : task.algorithm;
#else
  *maxChannels = task.nMaxChannels;
  *algo = task.algorithm;
#endif
  return ncclSuccess;
}

static ncclResult_t rcclRingFallback(struct ncclComm* comm, const void* sendbuff, void* recvbuff, ncclFunc_t func,
                                     size_t count, ncclDataType_t datatype, bool query,
                                     struct rcclCollDecision* decision, uint32_t* threadsPerBlock);

ncclResult_t rcclGetCollImplInfo(struct ncclComm* comm, ncclFunc_t coll, uint64_t count, ncclDataType_t dataType,
                                 ncclRedOp_t op, const void* sendbuff, void* recvbuff, int graphCapturing, int* algo,
                                 int* protocol, int* maxChannels) {
  RCCL_STATIC_EXPOSE_CHECK();
  if (algo == nullptr || protocol == nullptr || maxChannels == nullptr) return ncclInvalidArgument;

  // AllReduce, AllGather, ReduceScatter, and AlltoAll are wired to the unified
  // decision. They return the actual backend (CE / DDA / symmetric / kernel) for
  // these operands so rccl-tests can label numbers with the implementation that
  // ran. graphCapturing lets the caller declare graph mode, which the
  // (out-of-capture) query cannot detect on its own -- see the header comment.
  if (coll == ncclFuncAllReduce || coll == ncclFuncAllGather || coll == ncclFuncReduceScatter ||
      coll == ncclFuncAlltoAll) {
    struct rcclCollDecision decision;
    const bool capturing = graphCapturing != 0;
    if (coll == ncclFuncAllReduce) {
      NCCLCHECK(rcclSelectAllReduce(comm, sendbuff, recvbuff, (size_t)count, dataType, op, /*stream=*/nullptr,
                                    /*query=*/true, /*graphCapturingHint=*/capturing, &decision));
    } else if (coll == ncclFuncAllGather) {
      NCCLCHECK(rcclSelectAllGather(comm, sendbuff, recvbuff, (size_t)count, dataType, /*stream=*/nullptr,
                                    /*query=*/true, /*graphCapturingHint=*/capturing, &decision));
    } else if (coll == ncclFuncReduceScatter) {
      NCCLCHECK(rcclSelectReduceScatter(comm, sendbuff, recvbuff, (size_t)count, dataType, op, /*query=*/true,
                                        &decision, /*graphCapturingHint=*/capturing));
    } else {
      NCCLCHECK(rcclSelectAlltoAll(comm, sendbuff, recvbuff, (size_t)count, dataType, /*stream=*/nullptr,
                                   /*query=*/true, /*graphCapturingHint=*/capturing, &decision));
    }
    if (rcclCollectiveEnqueueWillPlan(comm) && !rcclEnqueueRunsDecision(coll, decision.algo)) {
      if (coll == ncclFuncAlltoAll) {
        // taskAppend() splits AlltoAll into per-peer Send/Recv over the p2p channels.
        rcclAlltoAllFallback(comm, &decision);
      } else {
        NCCLCHECK(rcclRingFallback(comm, sendbuff, recvbuff, coll, (size_t)count, dataType, /*query=*/true,
                                   &decision, /*threadsPerBlock=*/nullptr));
      }
    }
    *algo = decision.algo;
    *protocol = decision.protocol;
    *maxChannels = decision.nMaxChannels;
    return ncclSuccess;
  }

  // Broadcast uses the same planning gate as the other collectives. Suspended
  // and revoked communicators never plan, so they keep the selector's answer.
  if (coll == ncclFuncBroadcast && !rcclCollectiveEnqueueWillPlan(comm)) {
    struct rcclCollDecision decision;
    NCCLCHECK(rcclSelectBroadcast(comm, (size_t)count, dataType, /*root=*/0, /*query=*/true, &decision));
    if (decision.algo >= NCCL_NUM_ALGORITHMS) {
      *algo = decision.algo;
      *protocol = decision.protocol;
      *maxChannels = decision.nMaxChannels;
      return ncclSuccess;
    }
  }

  // Other collectives: fall back to the size/algo query until they are migrated
  // onto rcclSelectXxx().
  return rcclGetAlgoInfo(comm, coll, count, dataType, /*collNetSupport=*/0, /*nvlsSupport=*/0, /*numPipeOps=*/1, algo,
                         protocol, maxChannels);
}

static int symkHostRedOpToDev(ncclRedOp_t op) {
  switch ((int)op) {
  case ncclSum:
    return (int)ncclDevSum;
  case ncclProd:
    return (int)ncclDevProd;
  case ncclMin:
  case ncclMax:
    return (int)ncclDevMinMax;
  case ncclAvg:
    return (int)ncclDevSumPostDiv;
  default:
    return -1;
  }
}

// Fills (algo, protocol, maxChannels) for the symmetric kernel that would run
// for these operands; returns false if symk is unavailable or no kernel is
// picked. Single source shared by rcclSymKGetInfo and the query-mode symmetric
// reporting in rcclSelectAllReduce/rcclSelectAllGather/rcclSelectReduceScatter.
// algo is RCCL_SYMMETRIC_TDM when the pick is a Tensor Data Mover kernel, else
// RCCL_SYMMETRIC. symAligned16B is ncclSymAligned16B for the operands; rcclSymKGetInfo
// has no buffers and leaves it true.
static bool rcclSymkQuery(struct ncclComm* comm, ncclFunc_t coll, uint64_t count, ncclDataType_t dataType,
                          ncclRedOp_t op, int* algo, int* protocol, int* maxChannels, bool symAligned16B = true) {
  // Symmetric kernels need symmetric-window support (cuMem). Without it the
  // windows are never registered symmetric and symk cannot run, so do not report
  // it -- rcclSymKGetInfo's caller then falls back to the actual backend.
  if (comm == nullptr || !comm->symmetricSupport) return false;
  if (coll != ncclFuncAllReduce && coll != ncclFuncAllGather && coll != ncclFuncReduceScatter) return false;
  int devOp = (coll == ncclFuncAllGather) ? (int)ncclDevSum : symkHostRedOpToDev(op);
  if (devOp < 0) return false;
  if (ncclSymkInitOnce(comm) != ncclSuccess) return false;
  if (!ncclSymkAvailable(comm, coll, devOp, dataType, (size_t)count)) return false;
  // NCCL 2.31 replaced ncclSymkPickKernel() with the tuning cost model; restricting
  // the tuning mask to the symmetric kernels reproduces the old query.
  struct ncclTuningInput_t input = {};
  input.comm = comm;
  input.tuningMask = NCCL_TUNING_MASK_SYM_KERNELS;
  input.func = coll;
  input.redOp = op;
  input.devRedOp = (ncclDevRedOp_t)devOp;
  input.datatype = dataType;
  input.nBytes = (size_t)count * ncclTypeSize(dataType);
  input.count = (size_t)count;
  input.countMax = (size_t)count;
  input.nWorks = 1;
  input.winRegType = ncclSymSendRegRecvReg;
  input.minCTAs = comm->config.minCTAs;
  input.maxCTAs = comm->config.maxCTAs;
  input.CTAPolicy = comm->config.CTAPolicy;
  input.nvlsSupport = comm->nvlsSupport && (ncclNvlsSupported(devOp, dataType) || coll == ncclFuncAllGather);
  input.symAligned16B = symAligned16B;
  struct ncclTuningResult_t bestTuning = NCCL_TUNING_RESULT_INIT;
  if (ncclTuningCompute(&input, &bestTuning) != ncclSuccess) return false;
  ncclSymkKernelId kernelId = (ncclSymkKernelId)bestTuning.symKernelId;
  if (kernelId == ncclSymkKernelId_Count) return false;
  *maxChannels = bestTuning.maxChannels;
  *algo = rcclSymkKernelIdIsTma((int)kernelId) ? (int)rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM
                                                : (int)rcclAddonAlgos_t::RCCL_SYMMETRIC;
  *protocol = rcclSymkKernelIdIsLL((int)kernelId) ? NCCL_PROTO_LL : NCCL_PROTO_SIMPLE;
  return true;
}

ncclResult_t rcclSymKGetInfo(struct ncclComm* comm, ncclFunc_t coll, uint64_t count, ncclDataType_t dataType,
                             ncclRedOp_t op, int* algo, int* protocol, int* maxChannels) {
  RCCL_STATIC_EXPOSE_CHECK();
  if (algo == nullptr || protocol == nullptr || maxChannels == nullptr) return ncclInvalidArgument;
  if (rcclSymkQuery(comm, coll, count, dataType, op, algo, protocol, maxChannels)) {
    // Across trays AllGather symk runs only as a TDM kernel in the TDM window. No graph flag here: use the eager one.
    if (coll != ncclFuncAllGather || !comm->spansTrays) return ncclSuccess;
    const size_t totalBytes = (size_t)comm->nRanks * count * ncclTypeSize(dataType);
    if (*algo == (int)rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM &&
        rcclSymTdmWindowContains(extAlgoArchTable(comm), ncclFuncAllGather, totalBytes, /*spansTrays=*/true,
                                 /*graphMode=*/false)) {
      return ncclSuccess;
    }
  }
  // Symmetric kernel does not apply here (e.g. cuMem disabled -> no symmetric
  // windows, so symk never runs). Report the backend that actually runs instead
  // of failing, so the caller labels its numbers with the real implementation.
  // Buffer pointers are unknown at this ABI, but the selector's gates are
  // buffer-independent for the decision (DDA reads comm state; symmetric/CE
  // window lookups null-safely find nothing), so null operands are safe.
  return rcclGetCollImplInfo(comm, coll, count, dataType, op, /*sendbuff=*/nullptr, /*recvbuff=*/nullptr,
                             /*graphCapturing=*/0, algo, protocol, maxChannels);
}

ncclResult_t rcclGetAlgoName(int algo, const char** algoName) {
  if (algo < 0 || algo >= RCCL_ALGO_COUNT) {
    WARN("Invalid algorithm value: %d", algo);
    return ncclInvalidArgument;
  }
  if (algo >= NCCL_NUM_ALGORITHMS) {
    switch (algo) {
    case rcclAddonAlgos_t::RCCL_DIRECT_ALLGATHER:
      *algoName = "Direct";
      break;
    case rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER:
      *algoName = "Hier";
      break;
    case rcclAddonAlgos_t::RCCL_DIRECT_REDUCESCATTER:
      *algoName = "Direct";
      break;
    case rcclAddonAlgos_t::RCCL_DIRECT_ALLTOALL:
      *algoName = "Direct";
      break;
    case rcclAddonAlgos_t::RCCL_HIERARCHICAL_REDUCESCATTER:
      *algoName = "Hier";
      break;
#ifdef ENABLE_WARP_SPEED
    case rcclAddonAlgos_t::RCCL_WARP_SPEED:
      *algoName = "RING*"; // WarpSpeed (*) uses RING algorithm
      break;
#endif
    case rcclAddonAlgos_t::RCCL_SYMMETRIC:
      *algoName = "SYM";
      break;
    case rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM:
      *algoName = "SymTDM";
      break;
    case rcclAddonAlgos_t::RCCL_CE_2SHOT:
      *algoName = "CE2";
      break;
    case rcclAddonAlgos_t::RCCL_CE_REGISTERED:
      *algoName = "CE";
      break;
    case rcclAddonAlgos_t::RCCL_CE_SCRATCH:
      *algoName = "CE-Scratch";
      break;
    // Fabric variants all report "DDA"; the protocol column distinguishes
    // LL / LL128 / Simple, so the name needn't repeat it.
    case rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL:
    case rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128:
    case rcclAddonAlgos_t::RCCL_DDA_FABRIC_VMM:
      *algoName = "DDA";
      break;
    case rcclAddonAlgos_t::RCCL_DDA_IPC:
      *algoName = "DDA-IPC";
      break;
    case rcclAddonAlgos_t::RCCL_DDA_FABRIC_HIER:
      *algoName = "DDA-Hier";
      break;
    case rcclAddonAlgos_t::RCCL_GIN_SDMA:
      *algoName = "GIN-SDMA";
      break;
    case rcclAddonAlgos_t::RCCL_A2A_PIVOT:
      *algoName = "A2A-Pivot";
      break;
    case rcclAddonAlgos_t::RCCL_A2A_GDA:
      *algoName = "A2A-GDA";
      break;
    case rcclAddonAlgos_t::RCCL_A2A_GIN_SDMA:
      *algoName = "A2A-GIN";
      break;
    case rcclAddonAlgos_t::RCCL_AG_GIN_SDMA:
      *algoName = "AG-GIN";
      break;
    case rcclAddonAlgos_t::RCCL_HOST_HIER_ALLREDUCE:
      *algoName = "HierAR";
      break;
    case rcclAddonAlgos_t::RCCL_DIRECT_A2A:
      *algoName = "DIRECT_A2A";
      break;
    case rcclAddonAlgos_t::RCCL_FP8_WIDEN_REDUCESCATTER:
      *algoName = "Fp8Wide";
      break;
    default:
      WARN("Invalid algorithm value: %d", algo);
      return ncclInvalidArgument;
    }
    return ncclSuccess;
  }
  *algoName = ncclAlgoToString(algo);
  return ncclSuccess;
}

ncclResult_t rcclGetProtocolName(int protocol, const char** protocolName) {
  if (protocol < 0 || protocol >= NCCL_NUM_PROTOCOLS) {
    WARN("Invalid protocol value: %d", protocol);
    return ncclInvalidArgument;
  }
  *protocolName = ncclProtoToString(protocol);
  return ncclSuccess;
}

namespace {
// This comm's arch table, or NULL when the arch has no DDA tuning at all.
// comm->archThresholds is populated at init; the lookup covers comms assembled
// by hand (unit tests) and resolves them like an SPX comm.
inline const rcclArchThresholds* extAlgoArchTable(const ncclComm* comm) {
  if (comm == nullptr) return nullptr;
  if (rcclParamIgnoreArchTable() && !IsArchMatch(comm->archName, "gfx942")
                                 && !IsArchMatch(comm->archName, "gfx950")) return nullptr;
  return comm->archThresholds != nullptr ? comm->archThresholds : rcclGetArchThresholds(comm->archName);
}

// kDdaThresholdUnset means the user left the env var alone; anything else is
// their choice and wins, including 0 to disable that tier.
inline bool ddaThresholdFromEnv(int64_t param, size_t* threshold) {
  if (param == kDdaThresholdUnset) return false;
  *threshold = param > 0 ? (size_t)param : 0;
  return true;
}

// Table entry for `func`. Collectives past AlltoAll have no slot and stay 0.
inline size_t funcThresholdFromTable(const size_t* caps, ncclFunc_t func) {
  return (unsigned)func < RCCL_DDA_FUNC_COUNT ? caps[func] : 0;
}

// R2 symmetric-kernel size cap. Graph capture uses symMaxR2Graph; eager uses
// symMaxR2. kThreshUnlimited (SIZE_MAX) means no suppression; non-zero literal = byte cap.
// Table entries use kThreshUnlimited explicitly -- 0 is not used in these arrays.
inline size_t rcclSymMaxR2CapTab(const rcclArchThresholds* table, ncclFunc_t func, bool graphMode) {
  const int64_t param = rcclParamSymKMaxBytes();
  if (param >= 0) return (size_t)param;
  if (table == nullptr) return SIZE_MAX;
  const size_t* caps = graphMode ? table->symMaxR2Graph : table->symMaxR2;
  return funcThresholdFromTable(caps, func);
}

// AllReduce R2 symk cap, per rcclArchThresholds::arSymMaxR2PerRankElems.
inline size_t rcclArSymMaxR2CapTab(const rcclArchThresholds* table, bool graphMode, int nRanks,
                                   ncclDataType_t datatype) {
  const size_t cap = rcclSymMaxR2CapTab(table, ncclFuncAllReduce, graphMode);
  if (rcclParamSymKMaxBytes() >= 0 || table == nullptr || graphMode || nRanks < 1 ||
      nRanks < table->arSymMaxR2MinRanks) {
    return cap;
  }
  size_t perRankCap = (size_t)nRanks * table->arSymMaxR2PerRankElems * ncclTypeSize(datatype);
  if (table->arSymMaxR2MaxBytes != 0) perRankCap = std::min(perRankCap, table->arSymMaxR2MaxBytes);
  return std::max(cap, perRankCap);
}

// R2 symmetric-kernel lower-bound per collective.  Below this size DDA is
// faster than symk; symk is suppressed so DDA can win.  0 = no suppression.
// nRanks > 0 lets a large comm scale the bound by symMinR2LargeCommPerRank.
inline size_t rcclSymMinR2CapTab(const rcclArchThresholds* table, ncclFunc_t func, int nRanks = 0) {
  const int64_t param = rcclParamSymKMinBytes();
  if (param >= 0) return (size_t)param;
  if (table == nullptr) return 0;
  const size_t perRank = funcThresholdFromTable(table->symMinR2LargeCommPerRank, func);
  if (perRank != 0 && nRanks > 0 && rcclDdaLargeComm(table, nRanks)) {
    return std::min((size_t)nRanks * perRank, table->rankScaledMaxBytes);
  }
  return funcThresholdFromTable(table->symMinR2, func);
}

// symMinR2 for a call the DDA tiers cannot take: the table's symMinR2NoDda entry, else symMinR2.
inline size_t rcclSymMinR2NoDdaCapTab(const rcclArchThresholds* table, ncclFunc_t func) {
  const size_t noDda = table != nullptr ? funcThresholdFromTable(table->symMinR2NoDda, func) : 0;
  if (rcclParamSymKMinBytes() < 0 && noDda != 0) return noDda;
  return rcclSymMinR2CapTab(table, func);
}

// Where the hierarchical LSA AllGather kernel runs, the table's hierarchical window replaces the
// AllGather symk bounds in both eager and graph mode. RCCL_SYM_K_MIN_BYTES / RCCL_SYM_K_MAX_BYTES still win.
inline bool rcclAgHierSymWindow(struct ncclComm* comm, const rcclArchThresholds* table) {
  return table != nullptr && table->agHierSymMinR2 != 0 && ncclSymkHierGroups(comm) > 0;
}
inline size_t rcclAgSymMaxR2Cap(struct ncclComm* comm, const rcclArchThresholds* table, bool graphMode) {
  if (rcclParamSymKMaxBytes() < 0 && rcclAgHierSymWindow(comm, table)) return table->agHierSymMaxR2;
  return rcclSymMaxR2CapTab(table, ncclFuncAllGather, graphMode);
}
inline size_t rcclAgSymMinR2Cap(struct ncclComm* comm, const rcclArchThresholds* table) {
  if (rcclParamSymKMinBytes() < 0 && rcclAgHierSymWindow(comm, table)) return table->agHierSymMinR2;
  return rcclSymMinR2CapTab(table, ncclFuncAllGather);
}

// The same for the hierarchical AllReduce, which is built for fp32 and bf16 only.
inline bool rcclArHierSymWindow(struct ncclComm* comm, const rcclArchThresholds* table, ncclDataType_t datatype) {
  return table != nullptr && table->arHierSymMinR2 != 0 && ncclSymkHierGroups(comm) > 0 &&
         (datatype == ncclFloat32 || datatype == ncclBfloat16);
}
inline size_t rcclArSymMaxR2Cap(struct ncclComm* comm, const rcclArchThresholds* table, ncclDataType_t datatype,
                                bool graphMode) {
  if (rcclParamSymKMaxBytes() < 0 && rcclArHierSymWindow(comm, table, datatype)) return table->arHierSymMaxR2;
  return rcclArSymMaxR2CapTab(table, graphMode, comm != nullptr ? comm->nRanks : 0, datatype);
}
// topo->nHosts, not nNodes: under MNNVL a multi-host comm has nNodes == 1.
inline size_t rcclArSymMinR2Cap(struct ncclComm* comm, const rcclArchThresholds* table, ncclDataType_t datatype) {
  if (rcclParamSymKMinBytes() < 0 && rcclArHierSymWindow(comm, table, datatype)) {
    return rcclArHierSymMinR2(table, comm->topo->nHosts > 1);
  }
  return rcclSymMinR2CapTab(table, ncclFuncAllReduce);
}

// True when totalBytes is in the TDM window. RCCL_SYM_K_MIN_BYTES / RCCL_SYM_K_MAX_BYTES narrow it.
inline bool rcclSymTdmWindowContains(const rcclArchThresholds* table, ncclFunc_t func, size_t totalBytes,
                                     bool spansTrays, bool graphMode) {
  if (table == nullptr) return false;
  size_t windowMin = funcThresholdFromTable(table->symTdmMinR2, func);
  size_t windowMax = funcThresholdFromTable(graphMode ? table->symTdmMaxR2Graph : table->symTdmMaxR2, func);
  if (windowMin == 0 || windowMax == 0) return false;
  const size_t crossTrayMax = funcThresholdFromTable(table->symTdmCrossTrayMaxR2, func);
  if (spansTrays && crossTrayMax != 0) windowMax = std::min(windowMax, crossTrayMax);
  const int64_t userMin = rcclParamSymKMinBytes();
  const int64_t userMax = rcclParamSymKMaxBytes();
  if (userMin >= 0) windowMin = std::max(windowMin, (size_t)userMin);
  if (userMax >= 0) windowMax = std::min(windowMax, (size_t)userMax);
  return totalBytes >= windowMin && totalBytes <= windowMax;
}
} // namespace

inline size_t rcclCeRegMaxTab(const rcclArchThresholds* table, ncclFunc_t func) {
  const int64_t param = (func == ncclFuncAllReduce) ? rcclParamCeArRegMaxMsgBytes() : rcclParamCeCollMaxBytes();
  if (param >= 0) return (size_t)param;
  if (table == nullptr) return kThreshUnlimited;
  return (size_t)func < RCCL_DDA_FUNC_COUNT ? table->ceRegMax[(size_t)func] : 0;
}

// Registered-path CE lower bound. Shares the same env vars and table field as
// rcclCeNonRegMinTab so that RCCL_CE_COLL_MIN_BYTES applies symmetrically.
inline size_t rcclCeRegMinTab(const rcclArchThresholds* table, ncclFunc_t func) {
  const int64_t param = (func == ncclFuncAllReduce) ? rcclParamCeArMinMsgBytes() : rcclParamCeCollMinBytes();
  if (param >= 0) return (size_t)param;
  if (table == nullptr) return 0;
  return (size_t)func < RCCL_DDA_FUNC_COUNT ? table->ceRegMin[(size_t)func] : 0;
}

inline size_t rcclCeNonRegMaxTab(const rcclArchThresholds* table, ncclFunc_t func) {
  const int64_t param = (func == ncclFuncAllReduce) ? rcclParamCeArMaxMsgBytes() : rcclParamCeCollMaxBytes();
  if (param >= 0) return (size_t)param;
  if (table == nullptr)
    return func == ncclFuncAllReduce ? NCCL_CE_AR_TMPBUF_DEFAULT_BYTES : 0;
  return (size_t)func < RCCL_DDA_FUNC_COUNT ? table->ceNonRegMax[(size_t)func] : 0;
}



// CE AllReduce is only tuned on gfx1250, so it is default-on there and stays off
// everywhere else. Without this gate the arch tables for gfx942/gfx950 (which set
// ceNonRegMax[AR] = 256 MiB) would let unregistered 2-shot, and -- via force --
// registered CE, service AllReduce on arches that were never measured for it.
static inline bool rcclCeCollArchDefault(const ncclComm* comm) {
  if (comm == nullptr || !IsArchMatch(comm->archName, "gfx1250")) return false;
  return extAlgoArchTable(comm) != nullptr;
}
inline bool rcclCeAllReduceEnabledDef(bool archDefault) {
  const int64_t param = rcclParamCeAllReduce();
  if (param >= 0) return param != 0;
  return archDefault;
}
bool rcclCeAllReduceEnabled(const ncclComm* comm) {
  return rcclCeAllReduceEnabledDef(rcclCeCollArchDefault(comm));
}

inline bool rcclForceCeAllReduceEnabledDef(bool archDefault) {
  const int64_t param = rcclParamForceCeAllReduce();
  if (param >= 0) return param != 0;
  return archDefault;
}
bool rcclForceCeAllReduceEnabled(const ncclComm* comm) {
  return rcclForceCeAllReduceEnabledDef(rcclCeCollArchDefault(comm));
}


// Whether CE-Scratch is forced for unregistered AllGather / AlltoAll / Gather /
// Scatter. A user-set RCCL_FORCE_CE decides (0 = never, otherwise always). Left
// at its default, the comm-level NCCL_CTA_POLICY_ZERO forces it, and otherwise
// the arch table's forceCeScratch decides.
bool rcclForceCeScratchEnabled(const ncclComm* comm) {
  static const bool envSet = rcclEnvIsSet("RCCL_FORCE_CE");
  const int64_t param = rcclParamForceCe();
  if (param == 0) return false;
  if (envSet) return true;
  if (comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) return true;
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  return table == nullptr || table->forceCeScratch;
}

// Symmetric windows have equal offsets on every rank and a min-size bound, so all ranks agree.
void rcclSetCeAllReduceFastPath(struct ncclComm* comm) {
  for (struct ncclTaskColl* task = ncclIntruQueueHead(&comm->planner.collCeTaskQueue); task != nullptr;
       task = task->next) {
    const size_t totalBytes = task->count * ncclTypeSize(task->datatype);
    task->ceAllReduceFastPath = task->func == ncclFuncAllReduce && task->recvWin != nullptr &&
                                (task->recvWin->winFlags & NCCL_WIN_COLL_SYMMETRIC) &&
                                ncclCeRecvRangeContainedInWindow(task->recvWin, task->recvbuff, totalBytes) != 0;
  }
}

inline bool rcclForceCeCollEnabled(const ncclComm* comm) {
  return rcclCeCollArchDefault(comm);
}

inline size_t rcclCeNonRegMinTab(const rcclArchThresholds* table, ncclFunc_t func) {
  const int64_t param = (func == ncclFuncAllReduce) ? rcclParamCeArMinMsgBytes() : rcclParamCeCollMinBytes();
  if (param >= 0) return (size_t)param;
  if (table == nullptr) return 0;
  return (size_t)func < RCCL_DDA_FUNC_COUNT ? table->ceNonRegMin[(size_t)func] : 0;
}
size_t rcclCeNonRegMax(const struct ncclComm* comm, ncclFunc_t func) {
  return rcclCeNonRegMaxTab(extAlgoArchTable(comm), func);
}
size_t rcclCeAr2ShotMin(const struct ncclComm* comm) {
  return rcclCeNonRegMinTab(extAlgoArchTable(comm), ncclFuncAllReduce);
}
size_t rcclCeArNonRegCap(const ncclComm* comm) {
  const int64_t param = rcclParamCeArMaxMsgBytes();
  if (param >= 0) return (size_t)param;
  // Read comm->archThresholds directly (not extAlgoArchTable) so that
  // RCCL_IGNORE_ARCH_TABLE does not substitute the nullptr-fallback 256 MiB
  // default; only the ZERO-policy override below supplies it.
  const size_t tableMax = (comm->archThresholds != nullptr)
      ? comm->archThresholds->ceNonRegMax[ncclFuncAllReduce] : 0;
  if (tableMax != 0) return tableMax;
  const bool zeroPolicyActive = (comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) != 0;
  return zeroPolicyActive ? NCCL_CE_AR_TMPBUF_DEFAULT_BYTES : 0;
}

// Returns true when the message is within the CE-registered (2-shot) AllGather
// window. Does not check symk eligibility -- callers gate on !symEligible explicitly.
// CE-registered gate: recv buffer registered and message within ceRegMax[AG].
// symMaxR2 arbitration is handled upstream via symEligible in the selectors;
// graphMode is accepted but unused here so enqueue.cc can pass ceCapturing
// without a separate overload.
inline bool rcclAllGatherCeRegisteredWindowTab(const rcclArchThresholds* table, size_t totalBytes,
                                               ncclSymRegType_t winRegType, bool /*graphMode*/) {
  const bool recvReg = (winRegType == ncclSymSendRegRecvReg || winRegType == ncclSymSendNonregRecvReg);
  if (!recvReg) return false;
  const size_t regMax = rcclCeRegMaxTab(table, ncclFuncAllGather);
  const size_t regMin = rcclCeRegMinTab(table, ncclFuncAllGather);
  return rcclWindowFits(totalBytes, regMin, regMax);
}
bool rcclAllGatherCeRegisteredWindow(const ncclComm* comm, size_t totalBytes,
                                            ncclSymRegType_t winRegType, bool graphMode) {
  return rcclAllGatherCeRegisteredWindowTab(extAlgoArchTable(comm), totalBytes, winRegType, graphMode);
}


// True when this arch scales its DDA tier caps by rank count and the comm is big enough.
inline bool rcclDdaRankScaled(const rcclArchThresholds* table, int nRanks) {
  return table != nullptr && table->rankScaledMinRanks > 0 && nRanks >= table->rankScaledMinRanks;
}

// Table cap for one DDA tier: nRanks * the per-rank entry (clipped to
// rankScaledMaxBytes) on rank-scaled comms when that entry is set, else the total.
// A set largeCommPerRank entry replaces the per-rank one where ddaLargeComm* applies.
inline size_t ddaTierCapFromTable(const rcclArchThresholds* table, const size_t* totals, const size_t* perRank,
                                  ncclFunc_t func, int nRanks, const size_t* largeCommPerRank = nullptr) {
  size_t share = funcThresholdFromTable(perRank, func);
  if (largeCommPerRank != nullptr && rcclDdaLargeComm(table, nRanks) &&
      funcThresholdFromTable(largeCommPerRank, func) != 0) {
    share = funcThresholdFromTable(largeCommPerRank, func);
  }
  if (share != 0 && rcclDdaRankScaled(table, nRanks)) {
    return std::min((size_t)nRanks * share, table->rankScaledMaxBytes);
  }
  return funcThresholdFromTable(totals, func);
}

// ddaTierCapFromTable (with its ddaLargeComm* per-rank entries), which ReduceScatter on comms of at least
// largeCommMinRanks ranks runs to largeCommMaxBytes when that is higher. A 0 cap leaves the tier off.
inline size_t ddaTierCapWithRsLargeComm(const rcclArchThresholds* table, const size_t* totals, const size_t* perRank,
                                        const size_t* largeCommPerRank, ncclFunc_t func, int nRanks,
                                        int largeCommMinRanks, size_t largeCommMaxBytes) {
  const size_t cap = ddaTierCapFromTable(table, totals, perRank, func, nRanks, largeCommPerRank);
  const bool largeComm = largeCommMinRanks > 0 && nRanks >= largeCommMinRanks;
  if (func != ncclFuncReduceScatter || !largeComm || cap == 0) return cap;
  return std::max(cap, largeCommMaxBytes);
}

// The table's LL tier cap, with the ReduceScatter large-comm window (ddaRsLLLargeComm*).
inline size_t ddaLLTierCapFromTable(const rcclArchThresholds* table, ncclFunc_t func, int nRanks) {
  return ddaTierCapWithRsLargeComm(table, table->ddaLLMax, table->ddaLLMaxPerRank, table->ddaLargeCommLLMaxPerRank,
                                   func, nRanks, table->ddaRsLLLargeCommMinRanks, table->ddaRsLLLargeCommMaxBytes);
}

inline size_t rcclDdaLLThresholdTab(const rcclArchThresholds* table, ncclFunc_t func, int nRanks) {
  if (!rcclParamDdaLL()) return 0;
  size_t threshold;
  if (ddaThresholdFromEnv(rcclParamDdaLLThreshold(), &threshold)) return threshold;
  if (table == nullptr) return kDdaLLBaseDefault;
  return ddaLLTierCapFromTable(table, func, nRanks);
}
size_t rcclDdaLLThreshold(const ncclComm* comm, ncclFunc_t func) {
  return rcclDdaLLThresholdTab(extAlgoArchTable(comm), func, comm != nullptr ? comm->nRanks : 0);
}

// RCCL_DDA_LL_TWOSHOT_THRESHOLD wins when the user sets it. On rank-scaled comms
// whose table scales the AllReduce LL tier, two-shot runs to that tier's cap;
// otherwise the env var's default applies.
inline size_t rcclDdaLLTwoShotThresholdTab(const rcclArchThresholds* table, int nRanks) {
  static const bool envSet = rcclEnvIsSet("RCCL_DDA_LL_TWOSHOT_THRESHOLD");
  if (!envSet && rcclDdaRankScaled(table, nRanks) &&
      funcThresholdFromTable(table->ddaLLMaxPerRank, ncclFuncAllReduce) != 0) {
    return rcclDdaLLThresholdTab(table, ncclFuncAllReduce, nRanks);
  }
  return (size_t)rcclParamDdaLLTwoShotThreshold();
}
size_t rcclDdaLLTwoShotThreshold(const ncclComm* comm) {
  return rcclDdaLLTwoShotThresholdTab(extAlgoArchTable(comm), comm != nullptr ? comm->nRanks : 0);
}

// RCCL_DDA_LL_ONESHOT_THRESHOLD wins when the user sets it; else ddaLargeCommArLLOneShotMax where
// ddaLargeComm* applies and it is set; else the env var's default.
inline size_t rcclDdaLLOneShotThresholdTab(const rcclArchThresholds* table, int nRanks) {
  static const bool envSet = rcclEnvIsSet("RCCL_DDA_LL_ONESHOT_THRESHOLD");
  if (!envSet && rcclDdaLargeComm(table, nRanks) && table->ddaLargeCommArLLOneShotMax != 0) {
    return table->ddaLargeCommArLLOneShotMax;
  }
  return (size_t)rcclParamDdaLLOneShotThreshold();
}
size_t rcclDdaLLOneShotThreshold(const ncclComm* comm) {
  return rcclDdaLLOneShotThresholdTab(extAlgoArchTable(comm), comm != nullptr ? comm->nRanks : 0);
}

// Registered AllReduce in graph capture stays on fabric DDA up to the table's bound; 0 (or no table) = no re-route.
inline size_t rcclDdaArRegCaptureMaxBytesTab(const rcclArchThresholds* table, int nRanks) {
  if (table == nullptr) {
    return 0;
  }
  return std::max(table->ddaArRegCaptureMinBytes, (size_t)std::max(nRanks, 0) * table->ddaArRegCapturePerRankBytes);
}
size_t rcclDdaArRegCaptureMaxBytes(const ncclComm* comm) {
  return rcclDdaArRegCaptureMaxBytesTab(extAlgoArchTable(comm), comm != nullptr ? comm->nRanks : 0);
}

// Whole per-rank shards in the table's eager band; a 0 bound (or no table) = no re-route.
inline bool rcclDdaArRegEagerShardFitsTab(const rcclArchThresholds* table, int nRanks, size_t bytes) {
  if (table == nullptr || nRanks < 1 || bytes % (size_t)nRanks != 0) {
    return false;
  }
  const size_t shard = bytes / (size_t)nRanks;
  return rcclWindowFits(shard, table->ddaArRegEagerMinShardBytes, table->ddaArRegEagerMaxShardBytes);
}
bool rcclDdaArRegEagerShardFits(const ncclComm* comm, size_t bytes) {
  return rcclDdaArRegEagerShardFitsTab(extAlgoArchTable(comm), comm != nullptr ? comm->nRanks : 0, bytes);
}
size_t rcclArSymMaxR2Cap(const ncclComm* comm, bool graphMode, ncclDataType_t datatype) {
  return rcclArSymMaxR2Cap(const_cast<ncclComm*>(comm), extAlgoArchTable(comm), datatype, graphMode);
}
size_t rcclCeArRegMaxBytes(const ncclComm* comm) {
  return rcclCeRegMaxTab(extAlgoArchTable(comm), ncclFuncAllReduce);
}

// Elements per CE-registered reduce launch: ncclCeAllReduce's chunk for the staging size ncclCeInit resolves.
static size_t rcclCeArRegChunkElems(const ncclComm* comm, size_t count, ncclDataType_t datatype) {
  const size_t initBytes = comm->ceColl.ceArStagingBytes;
  const size_t stagingBytes = initBytes != 0 ? initBytes : ncclCeArStagingBytes(rcclParamCeArStagingBytes());
  const size_t eltSize = ncclTypeSize(datatype);
  const size_t shardBytes = count / (size_t)comm->nRanks * eltSize;
  const size_t slotChunkBytes = ncclCeAllReduceSlotChunkBytes(stagingBytes / (size_t)comm->nRanks);
  return ncclCeAllReduceChunkBytes(shardBytes, slotChunkBytes) / eltSize;
}

// The table's LL128 tier cap, with the ReduceScatter large-comm window (ddaRsLL128LargeComm*).
inline size_t ddaLL128TierCapFromTable(const rcclArchThresholds* table, ncclFunc_t func, int nRanks) {
  return ddaTierCapWithRsLargeComm(table, table->ddaLL128Max, table->ddaLL128MaxPerRank,
                                   table->ddaLargeCommLL128MaxPerRank, func, nRanks,
                                   table->ddaRsLL128LargeCommMinRanks, table->ddaRsLL128LargeCommMaxBytes);
}

// Returns the LL128 size cap for this collective, or 0 if the tier is disabled.
// RCCL_DDA_LL128 three-way logic:
//   kDdaThresholdUnset (-1, default): auto — enabled iff arch table has non-zero
//     ddaLL128Max for func; RCCL_IGNORE_ARCH_TABLE=1 (table=nullptr) → 0 (off).
//   0: explicitly disabled for all collectives.
//   >=1: forced on; uses table value when available, else kDdaLL128BaseDefault.
// Callers check "> 0" to decide enablement, so no separate Active() helper needed.
inline size_t rcclDdaLL128ThresholdTab(const rcclArchThresholds* table, ncclFunc_t func, int nRanks) {
  size_t threshold;
  if (ddaThresholdFromEnv(rcclParamDdaLL128Threshold(), &threshold)) return threshold;
  const int64_t param = rcclParamDdaLL128();
  if (param == 0) return 0;
  if (param == kDdaThresholdUnset) {
    if (table == nullptr) return 0;
    return ddaLL128TierCapFromTable(table, func, nRanks);
  }
  // param > 0: user forced on
  if (table == nullptr) return kDdaLL128BaseDefault;
  return ddaLL128TierCapFromTable(table, func, nRanks);
}
size_t rcclDdaLL128Threshold(const ncclComm* comm, ncclFunc_t func) {
  return rcclDdaLL128ThresholdTab(extAlgoArchTable(comm), func, comm != nullptr ? comm->nRanks : 0);
}

// RCCL_DDA_LL128_TWOSHOT_THRESHOLD wins when the user sets it. When the table
// runs an AllReduce LL128 tier, two-shot runs to that tier's cap (as LL two-shot
// does to the LL tier's); otherwise the env var's default applies.
inline size_t rcclDdaLL128TwoShotThresholdTab(const rcclArchThresholds* table, int nRanks) {
  static const bool envSet = rcclEnvIsSet("RCCL_DDA_LL128_TWOSHOT_THRESHOLD");
  if (!envSet && table != nullptr && funcThresholdFromTable(table->ddaLL128Max, ncclFuncAllReduce) != 0) {
    return rcclDdaLL128ThresholdTab(table, ncclFuncAllReduce, nRanks);
  }
  return (size_t)rcclParamDdaLL128TwoShotThreshold();
}
size_t rcclDdaLL128TwoShotThreshold(const ncclComm* comm) {
  return rcclDdaLL128TwoShotThresholdTab(extAlgoArchTable(comm), comm != nullptr ? comm->nRanks : 0);
}

// One-shot moves (nRanks - 1) x the message per rank against two-shot's ~2x, so with
// the peer-parallel two-shot its crossover falls as nRanks grows; the arch table
// holds it (ddaArLL128OneShotRankBytes).
size_t rcclDdaLL128OneShotThreshold(const ncclComm* comm) {
  static const bool envSet = rcclEnvIsSet("RCCL_DDA_LL128_ONESHOT_THRESHOLD");
  const size_t cap = (size_t)rcclParamDdaLL128OneShotThreshold();
  if (envSet || rcclParamDdaLL128ArPeerParallel() == 0 || comm == nullptr || comm->nRanks < 2) {
    return cap;
  }
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  if (table == nullptr || table->ddaArLL128OneShotRankBytes == 0) {
    return cap;
  }
  return std::min(cap, table->ddaArLL128OneShotRankBytes / (size_t)comm->nRanks);
}

inline size_t rcclDdaVmmThresholdTab(const rcclArchThresholds* table, ncclFunc_t func, int nRanks) {
  size_t threshold;
  if (ddaThresholdFromEnv(rcclParamDdaThreshold(), &threshold)) return threshold;
  if (table == nullptr) return kDdaVmmBaseDefault;
  return ddaTierCapFromTable(table, table->ddaVmmMax, table->ddaVmmMaxPerRank, func, nRanks);
}
size_t rcclDdaVmmThreshold(const ncclComm* comm, ncclFunc_t func) {
  return rcclDdaVmmThresholdTab(extAlgoArchTable(comm), func, comm != nullptr ? comm->nRanks : 0);
}

// AllReduce DDA VMM ahead of the LL tier (see rcclArchThresholds::ddaArVmmFirst*).
// Measured on unregistered buffers only; registered ones keep the tier order and
// the R2 cap. Env thresholds turn it off so RCCL_DDA_*_THRESHOLD keep their meaning.
inline bool rcclDdaArVmmFirstTab(const rcclArchThresholds* table, int nRanks, size_t msgBytes,
                                 ncclSymRegType_t winRegType) {
  if (table == nullptr || table->ddaArVmmFirstMinRanks <= 0 || nRanks < table->ddaArVmmFirstMinRanks) return false;
  if (winRegType != ncclSymSendNonregRecvNonreg) return false;
  size_t unused;
  if (ddaThresholdFromEnv(rcclParamDdaThreshold(), &unused) || ddaThresholdFromEnv(rcclParamDdaLLThreshold(), &unused))
    return false;
  return msgBytes > table->ddaArVmmFirstMinBytes && msgBytes <= (size_t)nRanks * table->ddaArVmmFirstMaxPerRank;
}

int rcclDdaFabricVmmBlocks(const ncclComm* comm) {
  if (comm == nullptr) return 0;
  const int cap = comm->ddaFabricMaxBlocks;
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  if (!rcclDdaRankScaled(table, comm->nRanks) || table->ddaVmmBlockBudget <= 0) return cap;
  const int want =
    std::min(table->ddaVmmMaxBlocks, std::max(table->ddaVmmMinBlocks, table->ddaVmmBlockBudget / comm->nRanks));
  return std::min(cap, want);
}

int rcclDdaFabricAgLL128Threads(const ncclComm* comm, size_t totalBytes) {
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  if (table == nullptr ||
      !rcclWindowFits(totalBytes, table->ddaAgLL128ThreadsMinBytes, table->ddaAgLL128ThreadsMaxBytes)) {
    return 0;
  }
  return table->ddaAgLL128Threads;
}

int rcclDdaFabricNarrowThreads(const ncclComm* comm) {
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  if (table == nullptr || table->ddaNarrowThreads <= 0 || comm->nRanks > table->ddaNarrowMaxRanks) {
    return 0;
  }
  return table->ddaNarrowThreads;
}

int rcclDdaFabricAgLL128Blocks(const ncclComm* comm, size_t totalBytes) {
  if (comm == nullptr) return 0;
  const int cap = comm->ddaFabricMaxBlocks;
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  if (table == nullptr || table->ddaAgLL128MaxBlocks <= 0 ||
      !rcclWindowFits(totalBytes, table->ddaAgLL128MaxBlocksMinBytes, table->ddaAgLL128MaxBlocksMaxBytes)) {
    return cap;
  }
  return std::min(cap, table->ddaAgLL128MaxBlocks);
}

int rcclDdaFabricA2aLL128Threads(const ncclComm* comm, size_t totalBytes) {
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  if (table == nullptr ||
      !rcclWindowFits(totalBytes, table->ddaA2aLL128ThreadsMinBytes, table->ddaA2aLL128ThreadsMaxBytes)) {
    return 0;
  }
  return table->ddaA2aLL128Threads;
}

int rcclDdaFabricA2aLL128Blocks(const ncclComm* comm, size_t totalBytes) {
  if (comm == nullptr) return 0;
  const int cap = comm->ddaFabricMaxBlocks;
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  if (table == nullptr || table->ddaA2aLL128MaxBlocks <= 0 ||
      !rcclWindowFits(totalBytes, table->ddaA2aLL128MaxBlocksMinBytes, table->ddaA2aLL128MaxBlocksMaxBytes)) {
    return cap;
  }
  return std::min(cap, table->ddaA2aLL128MaxBlocks);
}

// The hierarchical AllGather window comes from the table only. Env thresholds turn it off so RCCL_DDA_*_THRESHOLD
// keep their meaning.
static bool rcclDdaAgHierTableOn(const rcclArchThresholds* table) {
  size_t unused;
  return table != nullptr && !ddaThresholdFromEnv(rcclParamDdaThreshold(), &unused) &&
         !ddaThresholdFromEnv(rcclParamDdaLLThreshold(), &unused) &&
         !ddaThresholdFromEnv(rcclParamDdaLL128Threshold(), &unused);
}

static bool rcclDdaFabricAgHierInWindow(const ncclComm* comm, size_t totalBytes) {
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  if (!rcclDdaAgHierTableOn(table)) return false;
  const bool manyNodes = table->ddaAgHierManyNodes > 0 && comm->nNodes >= table->ddaAgHierManyNodes;
  const size_t maxBytes = manyNodes ? table->ddaAgHierManyNodesMaxBytes : table->ddaAgHierMaxBytes;
  const bool largeComm = table->ddaAgHierSmallCommMaxRanks > 0 && comm->nRanks > table->ddaAgHierSmallCommMaxRanks;
  const size_t minBytes = largeComm ? table->ddaAgHierLargeCommMinBytes : table->ddaAgHierMinBytes;
  return rcclWindowFits(totalBytes, minBytes, maxBytes);
}

int rcclDdaFabricBcLL128Threads(const ncclComm* comm) {
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  if (table == nullptr) return 0;
  return (int)table->ddaLL128BcTwoShotThreads;
}
int rcclDdaFabricRsLL128Threads(const ncclComm* comm) {
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  return table != nullptr ? table->ddaRsLL128Threads : 0;
}

size_t rcclDdaFabricRsLL128PeerMaxBytes(const ncclComm* comm) {
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  if (table == nullptr) {
    return 0;
  }
  const size_t nRanks = (size_t)std::max(comm->nRanks, 0);
  const size_t shard = std::max(table->ddaRsLL128PeerMaxShard, nRanks * table->ddaRsLL128PeerMaxShardPerRank);
  return std::min(nRanks * shard, table->ddaRsLL128PeerMaxBytes);
}

const rcclArchThresholds* rcclDdaFabricRsLL128ShapeTable(const ncclComm* comm) {
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  if (table == nullptr || table->rankScaledMinRanks <= 0 || comm->nRanks < table->rankScaledMinRanks) {
    return nullptr;
  }
  return table;
}

size_t rcclDdaIpcArTreeKernelCopyMaxBytes(const ncclComm* comm) {
  const rcclArchThresholds* table = extAlgoArchTable(comm);
  return table != nullptr ? table->ddaArTreeKernelCopyMaxBytes : 0;
}

const rcclArchThresholds* rcclDdaIpcGeomTable(const ncclComm* comm) {
  return extAlgoArchTable(comm);
}

// Widest window any enabled DDA tier can serve for this collective. The entry
// gate only decides whether the per-tier checks run, so a tier tuned off (0)
// must not hide the tiers that are still on: gfx1250 ReduceScatter has
// ddaVmmMax = 0 with non-zero LL/LL128 caps, and ddaLL128Max[AllReduce]
// (256 MiB) sits above ddaVmmMax[AllReduce] (16 MiB). RCCL_DDA_LL /
// RCCL_DDA_LL128 = 0 drop their tier so disabling one cannot widen the gate.
// Each tier still applies its own cap at the call site, including the VMM/IPC
// branch, which checks rcclDdaVmmThreshold() there.
// ddaVmmMaxGraph is also folded in: it is 0 for all collectives except AR
// (256 MiB on gfx1250), so it only widens the gate for graph-mode AR calls
// and is a no-op for all other collectives. The AllGather hierarchical window
// is folded in the same way.
inline size_t rcclDdaEntryThresholdTab(const rcclArchThresholds* table, ncclFunc_t func, int nRanks) {
  size_t cap = rcclDdaVmmThresholdTab(table, func, nRanks);
  cap = std::max(cap, rcclDdaLLThresholdTab(table, func, nRanks));
  cap = std::max(cap, rcclDdaLL128ThresholdTab(table, func, nRanks));
  if (table != nullptr)    cap = std::max(cap, funcThresholdFromTable(table->ddaVmmMaxGraph, func));
  if (func == ncclFuncAllGather && rcclDdaAgHierTableOn(table)) {
    cap = std::max(cap, table->ddaAgHierMaxBytes);
    cap = std::max(cap, table->ddaAgHierManyNodesMaxBytes);
  }
  return cap;
}
size_t rcclDdaEntryThreshold(const ncclComm* comm, ncclFunc_t func) {
  return rcclDdaEntryThresholdTab(extAlgoArchTable(comm), func, comm != nullptr ? comm->nRanks : 0);
}

// Context-aware VMM threshold resolver.  Callers pass the full winRegType so
// the function can apply the correct override without the caller having to
// interpret registration semantics.  Policy: only recv registration shifts the
// DDA VMM cap (send-only registration does not change DDA/CE dispatch).
// When the recv buffer is registered (ncclSymSendNonregRecvReg or
// ncclSymSendRegRecvReg) and the arch table has a non-zero R2 override for
// this collective, that cap wins over the default ddaVmmMax.
// When inside a graph capture (graphMode=true) and the table has a non-zero
// graph-mode override, that cap wins.  Graph-mode is checked first.
// Env var (RCCL_DDA_THRESHOLD) always wins over all context variants.
inline size_t rcclDdaVmmThresholdCtxTab(const rcclArchThresholds* table, ncclFunc_t func,
                                        ncclSymRegType_t winRegType, bool graphMode, int nRanks) {
  size_t threshold;
  if (ddaThresholdFromEnv(rcclParamDdaThreshold(), &threshold)) return threshold;
  if (table == nullptr) return kDdaVmmBaseDefault;
  if (graphMode) {
    size_t graphCap = funcThresholdFromTable(table->ddaVmmMaxGraph, func);
    if (graphCap != 0) return graphCap;
  }
  const bool recvReg = (winRegType == ncclSymSendNonregRecvReg ||
                         winRegType == ncclSymSendRegRecvReg);
  if (recvReg) {
    size_t r2Cap = funcThresholdFromTable(table->ddaVmmMaxR2, func);
    if (r2Cap != 0) return r2Cap;
  }
  return ddaTierCapFromTable(table, table->ddaVmmMax, table->ddaVmmMaxPerRank, func, nRanks);
}

bool rcclDdaEnabled(const ncclComm* comm, size_t totalBytes, size_t threshold,
                    bool query, const char* prefix) {
  // Implicit launch order does not disqualify DDA: rcclAddonLaunch joins the
  // per-device launch order the same way native kernel launches do.
  if (!rcclParamDdaEnable() || ncclGroupDepth != 0) {
    if (!query && prefix) INFO(NCCL_TUNING, "%s DDA disqualified: RCCL_DDA_ENABLE=%d ncclGroupDepth=%d", prefix, (int)rcclParamDdaEnable(), ncclGroupDepth);
    return false;
  }
  if (comm->ddaDisabledAfterAbort) {
    if (!query && prefix) INFO(NCCL_TUNING, "%s DDA disqualified: comm was shrunk with NCCL_SHRINK_ABORT", prefix);
    return false;
  }
  if (IsArchMatch(comm->archName, "gfx1250")) {
    // gfx1250 has no nRanks floor.
  } else if (IsArchMatch(comm->archName, "gfx942") || IsArchMatch(comm->archName, "gfx950")) {
    if (comm->nRanks < 8) return false;
  } else {
    return false;
  }
  const bool ok = rcclWindowFits(totalBytes, 0, threshold);
  if (!ok && !query && prefix)
    INFO(NCCL_TUNING, "%s DDA disqualified: totalBytes=%zu > entryThreshold=%zu",
         prefix, totalBytes, threshold);
  return ok;
}

bool rcclDdaDatatypeSupported(const ncclComm* comm, ncclDataType_t datatype) {
  switch (datatype) {
  case ncclFloat32:
  case ncclFloat16:
  case ncclBfloat16:
    return true;
  case ncclFloat8e4m3:
  case ncclFloat8e5m2:
    return comm != nullptr && IsArchMatch(comm->archName, "gfx1250");
  default:
    return false;
  }
}

bool rcclUseAlltoAllGda(struct ncclComm* comm) {
#ifdef ENABLE_ROCSHMEM
  if (comm->enableRocshmem && comm->nNodes > 1 && (comm->nRanks / comm->nNodes == 8) &&
      comm->rocshmemThreshold <= 1048576) {
    INFO(NCCL_INIT, "Enabling GDA alltoall for RCCL");
    return true;
  }
#endif
  return false;
}

size_t rcclHierarchicalTempBufferSize(int nNodes, bool allGather, bool reduceScatter) {
  size_t agThreshold = 0;
  if (allGather) {
    if (nNodes >= 32) {
      agThreshold = HIERARCHICAL_TEMP_BUFFER_SIZE; // 128MB
    } else if (nNodes >= 16) {
      agThreshold = HIERARCHICAL_TEMP_BUFFER_SIZE / 2; // 64MB
    } else if (nNodes >= 8) {
      agThreshold = HIERARCHICAL_TEMP_BUFFER_SIZE / 4; // 32MB
    }
  }

  size_t rsThreshold = 0;
  if (reduceScatter) {
    if (nNodes >= 16) {
      rsThreshold = HIERARCHICAL_TEMP_BUFFER_SIZE; // 128MB
    } else if (nNodes >= 8) {
      rsThreshold = HIERARCHICAL_TEMP_BUFFER_SIZE / 2; // 64MB
    }
  }

  return std::max(agThreshold, rsThreshold);
}

RCCL_PARAM(HierarchicalAllGather, "HIERARCHICAL_ALLGATHER", 1);

// Per rank, so that fixed-size startup AllGathers (PyTorch DDP gathers one int64)
// stay off the hierarchical path at any job size. 0 removes the floor.
RCCL_PARAM(HierarchicalAllGatherMinBytesPerRank, "HIERARCHICAL_ALLGATHER_MIN_BYTES_PER_RANK", 16);
RCCL_PARAM(HierarchicalLazyInit, "HIERARCHICAL_LAZY_INIT", 0);

// msgSize is the total gathered size.
static bool rcclHierarchicalAllGatherEligible(struct ncclComm* comm, size_t msgSize) {
  if (comm->nNodes < 8) return false;
  if (rcclParamHierarchicalAllGather() != 1) return false;

  const int64_t minBytesPerRank = rcclParamHierarchicalAllGatherMinBytesPerRank();
  if (minBytesPerRank > 0 && comm->nRanks > 0 && msgSize / (size_t)comm->nRanks < (size_t)minBytesPerRank) return false;

  size_t threshold = rcclHierarchicalTempBufferSize(comm->nNodes, /*allGather=*/true, /*reduceScatter=*/false);
  return threshold > 0 && msgSize <= threshold;
}

bool rcclUseHierarchicalAllGather(struct ncclComm* comm, size_t msgSize) {
  return comm->hierarchicalCommsInitialized && rcclHierarchicalAllGatherEligible(comm, msgSize);
}

// Collective: every rank reaches this on the same eligible AllGathers. The splits
// run only once every rank is ready, and the readiness handshake runs only on the
// 1st, 2nd, 4th, 8th... call, so a rank that stays not ready costs its peers
// O(log n) bootstrap AllGathers.
static ncclResult_t rcclLazyInitHierarchicalComms(struct ncclComm* comm, bool capturing) {
  const uint64_t call = ++comm->hierarchicalLazyCalls;
  if ((call & (call - 1)) != 0) return ncclSuccess;

  // Ready means not capturing and holding the temp buffer. Allocating it before the
  // vote keeps a one-rank allocation failure from landing after the peers split.
  bool localReady = !capturing;
  if (localReady && rcclReserveHierarchicalTempBuffer(comm) != ncclSuccess) {
    (void)hipGetLastError();  // tolerated, so keep it out of the application's next error check
    WARN("Hierarchical collectives: cannot allocate the temp buffer yet, deferring sub-communicator setup");
    localReady = false;
  }
  std::vector<uint8_t> ready(comm->nRanks);
  ready[comm->rank] = localReady;
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, ready.data(), sizeof(uint8_t)));
  if (std::find(ready.begin(), ready.end(), 0) != ready.end()) return ncclSuccess;

  const ncclResult_t res = rcclEnsureHierarchicalComms(comm);
  if (res != ncclSuccess) WARN("Hierarchical collectives: sub-communicator setup failed (%s)", ncclGetErrorString(res));
  return res;
}

bool rcclUseAllGatherDirect(struct ncclComm* comm, size_t& msgSize) {
  // Check if user explicitly disabled direct AllGather
  static int userDirectAllGatherInput = rcclParamDirectAllGatherDisable();
  if (userDirectAllGatherInput < 0) {
    // DIRECT ALLGATHER disabled on AINIC by default on scale >8 nodes, and enabled otherwise.
    if (rcclUseAinic() && (comm->nNodes > AinicMaxDirectAGScale)) {
      INFO(NCCL_INIT, "RCCL DIRECT ALLGATHER disabled on AINIC by default for %d+ nodes. ", AinicMaxDirectAGScale);
      return false;
    }
  } else if (userDirectAllGatherInput != 0) {
    INFO(NCCL_INIT, "RCCL DIRECT ALLGATHER has been disabled by environment variable.");
    return false;
  }

  // Check if user explicitly set threshold
  static int userThresholdInput = -2;
  if (userThresholdInput == -2) {
    const char* thresholdStr = getenv("RCCL_DIRECT_ALLGATHER_THRESHOLD");
    userThresholdInput = !thresholdStr ? 0 : 1;
  }

  size_t threshold = rcclParamDirectAllGatherThreshold();

  // Disable Direct AllGather for all architectures when CE-based AllGather is active.
  // CTAPolicy ZERO indicates CE dispatch is enabled; Direct AllGather conflicts with it on
  // single-node topologies regardless of GPU architecture.
  if (!userThresholdInput && comm->nNodes == 1 && comm->symmetricSupport &&
      comm->config.CTAPolicy == NCCL_CTA_POLICY_ZERO) {
    INFO(NCCL_INIT, "RCCL Direct AllGather disabled: CTA policy ZERO, using CE-based AllGather.");
    return false;
  }

  // Only perform auto-selection if user didn't explicitly set the threshold and threshold is not -1
  if (!userThresholdInput && IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") && threshold != -1) {
    if (comm->nNodes == 1) {
      threshold = 8388608;
    } else if (comm->nNodes < 64) {
      threshold = comm->nNodes * 2097152;
    }
  } else if (!userThresholdInput && IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942") && threshold != -1) {
    threshold = 4194304;
  }

  comm->enableCustColl = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") ||
                         IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942");

  int rankMultiple = comm->nRanks % 8;

  // return (comm->enableCustColl && (comm->nNodes > 1) && (msgSize <= threshold) && (threshold != -1))
  if (!(comm->enableCustColl && (msgSize <= threshold) && (threshold != -1) && !rankMultiple)) return false;

  // The first direct AllGather on a communicator connects every rank to every peer on each P2P channel, and those
  // buffers stay until the communicator is destroyed. Below the floor the direct path is not worth that memory, so it
  // is taken only once an earlier direct AllGather on this communicator has connected the mesh. Every rank sees the
  // same AllGather sizes in the same order, so every rank makes the same choice.
  if (msgSize < rcclDirectAllGatherMinBytes(comm) && !comm->directAllGatherConnected) {
    INFO(NCCL_TUNING,
         "RCCL Direct AllGather skipped: msgSize %zu below RCCL_DIRECT_ALLGATHER_MIN_BYTES %zu and the "
         "per-peer connections are not set up yet",
         msgSize, rcclDirectAllGatherMinBytes(comm));
    return false;
  }
  return true;
}

size_t rcclDirectAllGatherMinBytes(const struct ncclComm* comm) {
  (void)comm;
  const int64_t user = rcclParamDirectAllGatherMinBytes();
  return user >= 0 ? (size_t)user : kDirectAllGatherMinBytesDefault;
}

bool rcclUseCeAr2Shot(struct ncclComm* comm, size_t count, ncclDataType_t datatype, ncclRedOp_t op,
                        const void* acc) {
  const bool enabled = rcclCeAllReduceEnabled(comm);
  const bool force = rcclForceCeAllReduceEnabled(comm);
  if (!enabled) {
    // Log once per process, not on every eligibility check (called per AllReduce).
    static bool warnedDisabled = false;
    if (!warnedDisabled) {
      warnedDisabled = true;
      INFO(NCCL_INIT, "CE AllReduce not enabled on %s. Set RCCL_CE_ALLREDUCE=1 to enable.", comm->archName);
    }
    return false;
  }

  // The CE kernels never read the bias buffer, so taking this path for
  // ncclAllReduceWithBias would silently drop the bias from the result.
  if (acc != nullptr) return false;

  // Requires single-node symmetric memory support with CTA_POLICY_ZERO (CE mode).
  if (!comm->symmetricSupport) {
    WARN("Skipping CE AllReduce: symmetric support is not enabled");
    return false;
  }
  if (comm->nNodes != 1) {
    WARN("Skipping CE AllReduce: nNodes is not 1");
    return false;
  }

  // count must divide evenly so every rank owns an equal shard.
  if (count == 0 || count % (size_t)comm->nRanks != 0) {
    WARN("Skipping CE AllReduce: count (%zu) is not divisible by nRanks (%d)", count, comm->nRanks);
    return false;
  }


  if (comm->config.CTAPolicy != NCCL_CTA_POLICY_ZERO && !force) {
    WARN("Skipping CE AllReduce: CTA policy is not ZERO");
    return false;
  }

  // Only standard reduction ops with a simple kernel implementation.
  // ncclAvg (maps to SumPostDiv) and user-defined PreMulSum fall back to ring.
  if (op != ncclSum && op != ncclProd && op != ncclMin && op != ncclMax) {
    WARN("Skipping CE AllReduce: unsupported reduction operation");
    return false;
  }

  // Float8 types require specialised handling not yet implemented for CE AR.
  if (datatype == ncclFloat8e4m3 || datatype == ncclFloat8e5m2) {
    WARN("Skipping CE AllReduce: unsupported datatype: Float8");
    return false;
  }

  // Staged CE still addresses every peer by LSA rank, so it needs the same
  // runtime and topology as registered CE; only the window checks differ.
  if (!ncclCeImplemented(ncclFuncAllReduce, ncclDevSum, datatype)) {
    INFO(NCCL_TUNING, "Skipping CE AllReduce: CE is not supported by this driver");
    return false;
  }
  if (!ncclDevrIsOneLsaTeam(comm)) {
    INFO(NCCL_TUNING, "Skipping CE AllReduce: LSA team does not span the comm");
    return false;
  }

  return true;
}

bool rcclUseCeReduceScatter(struct ncclComm* comm, size_t recvcount, ncclDataType_t datatype, ncclRedOp_t op) {
  // Re-read every call. A function-local static latches the first value and
  // ignores the host-test param seam.
  const int enabled = rcclParamCeReduceScatter();
  if (!enabled) {
    static bool warnedDisabled = false;
    if (!warnedDisabled) {
      warnedDisabled = true;
      INFO(NCCL_INIT, "CE ReduceScatter not enabled. Set RCCL_CE_REDUCESCATTER=1 to enable.");
    }
    return false;
  }

  if (!comm->symmetricSupport) {
    WARN("Skipping CE ReduceScatter: symmetric support is not enabled");
    return false;
  }
  if (comm->nNodes != 1) {
    WARN("Skipping CE ReduceScatter: nNodes is not 1");
    return false;
  }
  if (recvcount == 0) {
    WARN("Skipping CE ReduceScatter: recvcount is 0");
    return false;
  }

  // No upper size cap: CE ReduceScatter pipelines through ceARTmpBuf slots, so
  // large messages are chunked rather than rejected (unlike CE AllReduce 2-shot).
  // Honour the shared non-AR CE floor. ceNonRegMin[ReduceScatter] is 0 in every
  // arch table, so in practice only RCCL_CE_COLL_MIN_BYTES gates this.
  const size_t totalBytes = (size_t)comm->nRanks * recvcount * ncclTypeSize(datatype);
  const size_t minBytes = rcclCeNonRegMinTab(extAlgoArchTable(comm), ncclFuncReduceScatter);
  if (totalBytes < minBytes) {
    INFO(NCCL_TUNING, "Skipping CE ReduceScatter: totalBytes %zu < ceNonRegMin %zu", totalBytes,
         minBytes);
    return false;
  }

  if (comm->config.CTAPolicy != NCCL_CTA_POLICY_ZERO) {
    WARN("Skipping CE ReduceScatter: CTA policy is not ZERO");
    return false;
  }
  const bool opSupported = op == ncclSum || op == ncclProd || op == ncclMin || op == ncclMax ||
                           (op == ncclAvg && datatype == ncclBfloat16);
  if (!opSupported) {
    WARN("Skipping CE ReduceScatter: unsupported reduction operation");
    return false;
  }
  // Grouped CE ReduceScatter is validated for Primus BF16 Avg; keep other ops on
  // ring/symk inside ncclGroupStart/End.
  if (ncclGroupDepth > 0 && !(op == ncclAvg && datatype == ncclBfloat16)) {
    INFO(NCCL_TUNING, "Skipping CE ReduceScatter: grouped path requires BF16 Avg");
    return false;
  }
  if (datatype == ncclFloat8e4m3 || datatype == ncclFloat8e5m2) {
    WARN("Skipping CE ReduceScatter: unsupported datatype: Float8");
    return false;
  }

  // Staged CE addresses every peer by world rank via ncclDevrGetLsaRankPtr, so
  // it needs the same runtime and single-LSA topology as CE AllReduce. Without
  // this, NCCL_LSA_TEAM_SIZE < nRanks maps world ranks into the wrong LSA
  // slots (or returns ncclInvalidArgument) after the reducer has already
  // launched and is spinning on signals nobody writes.
  if (!ncclCeImplemented(ncclFuncReduceScatter, ncclDevSum, datatype)) {
    INFO(NCCL_TUNING, "Skipping CE ReduceScatter: CE is not supported by this driver");
    return false;
  }
  if (!ncclDevrIsOneLsaTeam(comm)) {
    INFO(NCCL_TUNING, "Skipping CE ReduceScatter: LSA team does not span the comm");
    return false;
  }

  return true;
}

void rcclCeAllReduceGraphLatchTick(struct ncclComm* comm, bool ceCapturing) {
  if (ceCapturing) {
    if (!comm->ceColl.graphModeSeen) {
      INFO(NCCL_TUNING, "Disabling CE AllReduce; graph latch set (rank %d): capture detected", comm->rank);
      comm->ceColl.graphModeSeen = true;
    }
    // Stay latched while capturing, even if an unrelated older plan on this
    // comm was just reclaimed: clearing here would wrongly re-enable CE
    // mid-capture.
  } else if (comm->ceColl.graphModeSeen && comm->localPersistentRefs == 0) {
    // Do not proactively drain comm->callbackQueue to freshen this check.
    // localPersistentRefs is reclaimed via a per-rank async callback with no
    // cross-rank sync, but all ranks must reach the same decision for the
    // same call. The ambient once-every-few-group-ends cadence in group.cc
    // gives every rank's reclaim equal time to complete first; checking more
    // eagerly let ranks diverge and deadlock (confirmed experimentally).
    INFO(NCCL_TUNING, "Re-enabling CE AllReduce; graph latch cleared (rank %d): no live captured plans", comm->rank);
    comm->ceColl.graphModeSeen = false;
  }
}

// Sets decision to Ring/Simple and, when query=true, refines proto/channels via
// getAlgoInfo() and rcclKernelPackedChannels(). Used by rcclSelectAllReduce,
// rcclSelectAllGather and rcclSelectReduceScatter for both the NCCL_ALGO env-var
// early-return and the Ring fall-through tail. threadsPerBlock, if set, gets the kernel's block width (query only).
static ncclResult_t rcclRingFallback(struct ncclComm* comm, const void* sendbuff,
                                     void* recvbuff, ncclFunc_t func, size_t count,
                                     ncclDataType_t datatype, bool query,
                                     struct rcclCollDecision* decision, uint32_t* threadsPerBlock = nullptr) {
  decision->algo = NCCL_ALGO_RING;
  decision->protocol = NCCL_PROTO_SIMPLE;
  if (query) {
    struct ncclTaskColl task;
    memset(&task, 0, sizeof(task));
    task.func = func;
    task.sendbuff = sendbuff;
    task.recvbuff = recvbuff;
    task.count = count;
    task.datatype = datatype;
    NCCLCHECK(getAlgoInfo(comm, &task, 0, 0, 1));
    decision->protocol = task.protocol;
    if (threadsPerBlock != nullptr) {
      *threadsPerBlock = (uint32_t)rcclPlanThreadsPerBlock(comm, task.nWarps);
    }
    int packed = rcclKernelPackedChannels(comm, func, count, datatype,
                                         task.protocol, task.nMaxChannels);
#ifdef ENABLE_WARP_SPEED
    decision->nMaxChannels = task.useWarpSpeed ? task.nMaxChannels / task.nWarps : packed;
    decision->algo = task.useWarpSpeed ? rcclAddonAlgos_t::RCCL_WARP_SPEED : task.algorithm;
#else
    decision->nMaxChannels = packed;
    decision->algo = task.algorithm;
#endif
  }
  return ncclSuccess;
}

bool rcclCeArGraphSafe(struct ncclComm* comm) {
  return !comm->ceColl.graphModeSeen;
}

// Single source of truth for AllReduce implementation selection. See the header
// comment on rcclSelectAllReduce(). The priority chain and every gate below are a
// faithful consolidation of what was previously split between ncclAllReduce_impl()
// (GIN-SDMA / symmetric / CE 2-shot / DDA) and taskAppend() (CE registered / kernel); the
// outcome for any given operands is identical.
ncclResult_t rcclSelectAllReduce(struct ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                 ncclDataType_t datatype, ncclRedOp_t op, cudaStream_t stream, bool query,
                                 bool graphCapturingHint, struct rcclCollDecision* decision) {
  memset(decision, 0, sizeof(*decision));
  decision->algo = NCCL_ALGO_RING;
  decision->protocol = NCCL_PROTO_SIMPLE;
  decision->nMaxChannels = 0;

  // CE AllReduce graph state. CE is graph-unsafe, so capture disables it.
  // Probed before the symMaxR2 gate so graph mode can pick symMaxR2Graph.
  //  - Live dispatch (query=false): probe the real stream and tick the graph
  //    latch, exactly as the inline code did.
  //  - Reporting (query=true): the query runs outside capture, so the stream
  //    cannot reveal graph mode; the caller declares it via graphCapturingHint.
  //    Mirror what the latch tick would do under capture (ceArGraphAllowed=false)
  //    so CE 2-shot -- gated on the latch, not on ceCapturing directly -- is also
  //    reported as disabled. The tick mutates comm state, so it is never run here.
  bool ceCapturing;
  if (query) {
    ceCapturing = graphCapturingHint;
  } else {
    struct ncclCudaGraph ceGraph;
    NCCLCHECK(ncclCudaGetCapturingGraph(&ceGraph, stream, comm->config.graphUsageMode));
    ceCapturing = ncclCudaGraphValid(ceGraph);
    rcclCeAllReduceGraphLatchTick(comm, ceCapturing);
  }
  bool ceArGraphAllowed = rcclCeArGraphSafe(comm);
  if (query && ceCapturing) ceArGraphAllowed = false;
  decision->ceCapturing = ceCapturing;
  decision->ceArGraphAllowed = ceArGraphAllowed;
  if (!query && ceCapturing)
    INFO(NCCL_TUNING, "AR CE-2shot/CE-registered disqualified: graph capture active (graphModeSeen=%d ceArGraphAllowed=%d)",
         (int)comm->ceColl.graphModeSeen, (int)rcclCeArGraphSafe(comm));
  const size_t msgBytes = count * ncclTypeSize(datatype);
  if (!rcclNcclAlgoEnvIsSet()) {
  #if defined(ENABLE_ROCSHMEM_GIN)
    // GIN-SDMA scaleup AllReduce. Same gates as the previous early return in
    // ncclAllReduce_impl (group depth 0 + eligibility). Graph-capture-safe: init
    // runs off a private stream in relaxed mode; kernels re-read signal baselines.
    // Must beat CE / DDA / symmetric so rcclGetCollImplInfo names the backend that ran.
    if (ncclGroupDepth == 0 && ncclAllReduceGinSdmaEligible(comm, sendbuff, recvbuff, count, datatype, op)) {
      decision->algo = RCCL_GIN_SDMA;
      decision->nMaxChannels = kGinAllReduceLsaCtas;
      return rcclSelectDone("AR", query, decision);
    }
  #endif

    // Symmetric-window lookup hoisted ahead of the host-hierarchical and symk signals:
    // winRegType is needed for the symMaxR2 gate below, and the lookup is
    // unconditional regardless, so pulling it up eliminates the redundant
    // ncclDevrFindWindow inside isSymmetricKernelRequested when symk turns out to be
    // requested.
    struct ncclDevrWindow* sendWin = nullptr;
    struct ncclDevrWindow* recvWin = nullptr;
    ncclDevrFindWindow(comm, sendbuff, &sendWin);
    ncclDevrFindWindow(comm, recvbuff, &recvWin);

    // Host-hierarchical AllReduce. The first live call splits the comm, which is
    // collective and blocking, so the context gates must agree on every rank.
    // A failed split falls through to the paths below and is not retried.
    if (ncclGroupDepth == 0 && !ceCapturing && !rcclCollectiveMustUseEnqueuePath(comm) &&
        rcclAllReducePreferredBackends(comm) == RCCL_BACKEND_ALL &&
        rcclHostHierAllReduceEligible(comm, count, datatype, op, sendWin != nullptr || recvWin != nullptr) &&
        (query || rcclHostHierEnsure(comm) == ncclSuccess)) {
      decision->algo = RCCL_HOST_HIER_ALLREDUCE;
      return rcclSelectDone("AR", query, decision);
    }

    const bool hasSysmemSegment =
      ncclDevrWindowHasSysmemSegment(sendWin) || ncclDevrWindowHasSysmemSegment(recvWin);
    ncclSymRegType_t winRegType;
    NCCLCHECK(ncclGetSymRegType(sendWin, recvWin, &winRegType));

    const rcclArchThresholds* const archTable = extAlgoArchTable(comm);

    // (1) Symmetric-window kernel eligibility takes priority over CE / DDA.
    // symkRequested is the raw "symk would run for these operands" signal and keeps
    // gating the CE 2-shot and DDA branches below, so registered buffers still reach
    // CE-registered at (5) rather than being claimed by a staging-buffer or fabric path.
    // Exceptions in (4): below symMinR2, a GIN yield, and symkWithdrawn.
    // symMaxR2 / symMaxR2Graph from the arch table only withdraws symk as the final
    // choice once the message exceeds the CE/symk crossover size, letting
    // CE-registered win instead.  kThreshUnlimited means no suppression.
    // recvRegistered is not needed here: isSymmetricKernelRequestedWin requires
    // both windows to carry NCCL_WIN_COLL_SYMMETRIC, so symkRequested=true already
    // implies recv is registered; when symkRequested=false suppression is moot.
    const size_t symMaxR2 = rcclArSymMaxR2Cap(comm, archTable, datatype, ceCapturing);
    const size_t symMinR2 = rcclArSymMinR2Cap(comm, archTable, datatype);
    const bool symSuppressedByMax = msgBytes > symMaxR2;
    const bool symSuppressedByMin = symMinR2 > 0 && msgBytes < symMinR2;
    const bool symkRequested =
      (op == ncclSum) &&
      isSymmetricKernelRequestedWin(comm, ncclFuncAllReduce, (int)ncclDevSum, datatype, count, sendWin, recvWin);
    // symSuppressedByMin: DDA wins below symMinR2[AR]; do not block it with symkRequested.
    const bool symEligible = symkRequested && !symSuppressedByMin && !symSuppressedByMax;
    INFO(NCCL_TUNING,
         "rcclSelectAllReduce: graph=%d symkRequested=%d symSuppressedByMax=%d symEligible=%d symMaxR2=%zu",
         (int)ceCapturing, (int)symkRequested, (int)symSuppressedByMax, (int)symEligible, symMaxR2);
    if (!query && symkRequested && symSuppressedByMin)
      INFO(NCCL_TUNING, "AR symk disqualified: msgBytes=%zu < symMinR2=%zu", msgBytes, symMinR2);
    if (!query && symkRequested && symSuppressedByMax)
      INFO(NCCL_TUNING, "AR symk disqualified: msgBytes=%zu > symMaxR2=%zu", msgBytes, symMaxR2);

    // gfx1151 one-GPU-per-node NET path. Its topology gate is disjoint from CE (nNodes == 1) and DDA, so it
    // returns directly instead of joining the candidate search below. The implicit launch order, which this path
    // cannot take, is rank-local and so decided in CommInit: a rank under it leaves the whole comm without scratch.
    if (!symEligible && (!ceCapturing || comm->directA2aGraph) && ncclGroupDepth == 0 &&
        rcclDirectA2aAllReduceEligible(comm, count, datatype, op)) {
      decision->algo = RCCL_DIRECT_A2A;
      return rcclSelectDone("AR", query, decision);
    }


  // develop's single "will CE AllReduce service this call" gate (collectives.cc
  // ncclAllReduce_impl). force = RCCL_FORCE_CE_ALLREDUCE; symReg probes whether the
  // buffers are CE-registrable symmetric windows (uses ncclDevSum, matching develop).
  const bool ceArArchDefault = rcclCeCollArchDefault(comm);
  const bool force = rcclForceCeAllReduceEnabledDef(ceArArchDefault);
  // 2-shot message-size window: [twoShotMin, twoShotMax], mirroring agCeNonRegWindow
  // for AllGather. Computed here so the bounds are visible in selector-level logs
  // alongside symMaxR2/symMinR2, rather than buried inside rcclUseCeAr2Shot.
  const size_t arTwoShotTabMax = rcclCeNonRegMaxTab(archTable, ncclFuncAllReduce);
  const bool arCeZeroPolicy = (comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) != 0;
  const size_t arTwoShotMax = arTwoShotTabMax;
  const size_t arTwoShotMin = rcclCeNonRegMinTab(archTable, ncclFuncAllReduce);
  const bool twoShotWindow = rcclWindowFits(msgBytes, arTwoShotMin, arTwoShotMax);
  // This call site never carries a bias buffer (ncclAllReduceWithBias_impl bypasses it entirely
  // and goes straight to taskAppend), so /*acc=*/nullptr here is always correct.
  const bool ceAr2ShotEligible = rcclUseCeAr2Shot(comm, count, datatype, op, /*acc=*/nullptr);
  const bool ceAllReduceAllowed = ncclGroupDepth == 0 && ceArGraphAllowed &&
                                  ceAr2ShotEligible && twoShotWindow;
  if (!query)
    INFO(NCCL_TUNING,
         "AR CE-2SHOT symkRequested=%d criteria:ceAllReduceAllowed=%d"
         " twoShotWindow=%d [min=%zu max=%zu] (force=%d)"
         " rcclUseCeAr2Shot=%d ceARTmpBuf!=NULL:%d",
         (int)symkRequested, (int)ceAllReduceAllowed, (int)twoShotWindow,
         arTwoShotMin, arTwoShotMax, (int)force,
         (int)ceAr2ShotEligible, (int)(comm->ceColl.ceARTmpBuf != NULL));
    
    // preferred: soft suggestion from CTAPolicy / force-env vars.
    // RCCL_AR_CAND records each eligible candidate: the first match inside the
    // preferred mask wins (bestPreferred); the first eligible candidate overall
    // is kept as a fallback (bestFallback).  If no preferred candidate exists,
    // RCCL warns and uses bestFallback — it never errors out on a policy mismatch.
    rcclCandSearch cs = { rcclAllReducePreferredBackends(comm), decision, *decision, false /*bestFallbackFound */, false /*bestPreferredFound */ };
    if (!query) INFO(NCCL_TUNING, "AR candidate search: msgBytes=%zu preferred=0x%x CTAPolicy=%d", msgBytes, (unsigned)cs.preferred, (int)comm->config.CTAPolicy);

    // (3) Eager CE 2-shot (staging buffer). Requires !symkRequested and an
    // initialized ceARTmpBuf (first call, before init, falls through to enqueue).
    // Gated on the raw symk signal, not symEligible: symmetric-window operands copy
    // through the user windows via CE-registered, so they must not be diverted into
    // the staging buffer just because symMaxR2 withdrew symk.
    if (!cs.bestPreferredFound && !symkRequested && ceAllReduceAllowed && comm->ceColl.ceARTmpBuf != NULL) {
      rcclCollDecision cand = *decision;
      cand.algo = RCCL_CE_2SHOT;
      cand.nMaxChannels = ncclCeLocalReduceBlocks(datatype, count / comm->nRanks);
      rcclCandSearchRecord(cs, RCCL_BACKEND_CE, cand, twoShotWindow);
      if (!query) INFO(NCCL_TUNING, "AR cand CE-2shot: inWindow=%d preferred=%d fallback=%d", (int)twoShotWindow, (int)cs.bestPreferredFound, (int)cs.bestFallbackFound);
    }

  // CE-registered availability, computed ahead of (4) for its gfx1250 re-route.
  // ceAvailable is the conjunction of the sub-conditions below; split out so the disqualification log can name the blocker.
  // Forced CE on unregistered buffers (!symkRequested, as in (3)) also uses this
  // path before ceARTmpBuf has been initialized (ceStagedUnregistered).
  const bool ceBufferOk          = !ceCapturing && ncclCeAvailable(comm, ncclFuncAllReduce, (int)op, datatype, winRegType, sendWin, recvWin);
  const bool ceAllReduceOpSupported = (op == ncclSum || op == ncclProd || op == ncclMin || op == ncclMax);
  const bool ceCountDivisible    = (count % (size_t)comm->nRanks == 0);
  const bool ceEnabledByArch     = rcclCeAllReduceEnabledDef(ceArArchDefault);
  const bool ceAvailable         = ceArGraphAllowed && ceBufferOk && ceAllReduceOpSupported && ceCountDivisible && ceEnabledByArch;
  // Tuning cap only: registered CE has no staging allocation, so this does not
  // size a buffer. kThreshUnlimited = no upper bound (null table or explicit table entry);
  // env var 0 disables registered CE. Independent of the 2-shot selector
  // (ceNonRegMax/env, 0 = off) and ceARTmpBuf sizing.
  const size_t ceArRegMin = rcclCeRegMinTab(archTable, ncclFuncAllReduce);
  const size_t ceArRegMax = rcclCeRegMaxTab(archTable, ncclFuncAllReduce);
  const bool ceRegInWindow = rcclWindowFits(msgBytes, ceArRegMin, ceArRegMax);
  const bool ceRegEnvCapOk = rcclParamCeArRegMaxMsgBytes() < 0 || ceRegInWindow;
  // ceRegEnabled: not disabled by table (0 = disabled) or env cap; gates entry under both policies.
  const bool ceRegEnabled   = ceArRegMax != 0 && ceRegEnvCapOk;

    // (4) DDA fast paths. Both DDA and CE 2-shot are candidates in the search;
    // rcclCandSearch arbitrates via probe order and the preferred-backend mask.
    // rcclDdaEnabled gates individual DDA sub-paths. Passes the raw symk signal
    // for the same reason as (3): symMaxR2 chooses between symk and CE-registered,
    // except where symkWithdrawn hands the call to DDA.
    //
    // GIN AllReduce is selected first in this function and requires symmetric
    // windows. By default gfx950 claims messages >= 256 MiB. gfx1250 claims
    // [64 MiB, 4 GiB] only when NCCL_GIN_ALLREDUCE_GFX1250_ENABLE=1, so DDA must
    // still be allowed for smaller symmetric AllReduces (otherwise they would
    // hit the symmetric kernel instead of DDA). The yield has no lower bound.
    // Below symMinR2 (8 MiB) DDA already won. From there up to 64 MiB, clearing
    // ddaSymEligible lets DDA LL/LL128 claim the sum. FORCE_ENABLE=1 keeps the
    // original gate because GIN already returned above for those sizes.
    // symSuppressedByMin: DDA wins below symMinR2[AR]; do not block it with symkRequested.
  #if defined(ENABLE_ROCSHMEM_GIN)
    const bool ginYield = ncclAllReduceGinSdmaYieldToDda(comm, sendbuff, recvbuff, count, datatype, op);
  #else
    const bool ginYield = false;
  #endif
    const bool ddaFabricArch1250 = IsArchMatch(comm->archName, "gfx1250");
    const size_t arDdaLL128Max = rcclDdaLL128ThresholdTab(archTable, ncclFuncAllReduce, comm->nRanks);
    // gfx1250: a registered call whose symk symMaxR2 withdrew takes DDA where DDA beats the backend that runs.
    const bool symkWithdrawn =
      ddaFabricArch1250 && symkRequested && !symSuppressedByMin && symSuppressedByMax && !ginYield;
    // In graph capture that backend is Ring (no CE); re-route only where the planner picks Ring (fp8 too).
    // Check-mode, suspended and revoked comms divert to enqueue, which plans Ring itself.
    struct rcclCollDecision ringChoice;
    memset(&ringChoice, 0, sizeof(ringChoice));
    uint32_t ringThreads = 0;
    bool ddaReplacesRing = false;
    if (symkWithdrawn && ceCapturing && msgBytes <= rcclDdaArRegCaptureMaxBytesTab(archTable, comm->nRanks) &&
        !rcclCollectiveMustUseEnqueuePath(comm)) {
      NCCLCHECK(rcclRingFallback(comm, sendbuff, recvbuff, ncclFuncAllReduce, count, datatype, /*query=*/true,
                                 &ringChoice, &ringThreads));
      ddaReplacesRing = ringChoice.algo == NCCL_ALGO_RING;
    }
    // Eager it is CE-registered, which DDA LL128 replaces for the table's eager shards within the LL128 cap.
    // ceAvailable already rejects sysmem windows, and ceRegInWindow implies ceRegEnabled.
    const bool ceRegRuns = ceAvailable && ceRegInWindow;
    // Check-mode, suspended and revoked comms divert to enqueue, which runs CE only for a CE decision.
    const bool ddaReplacesCeReg = symkWithdrawn && !ceCapturing && ceRegRuns && msgBytes <= arDdaLL128Max &&
                                  rcclDdaArRegEagerShardFitsTab(archTable, comm->nRanks, msgBytes) &&
                                  !rcclCollectiveMustUseEnqueuePath(comm);
    const bool ddaSymEligible =
      symkRequested && !symSuppressedByMin && !ginYield && !ddaReplacesRing && !ddaReplacesCeReg;
    const size_t arDdaVmmMax =
      rcclDdaVmmThresholdCtxTab(archTable, ncclFuncAllReduce, winRegType, ceCapturing, comm->nRanks);
    const bool arShouldTakeDda = rcclAllReduceShouldTakeDdaPath(comm, count, datatype, ddaSymEligible, query);
    // A re-routed call launches within the replaced grid: CE's reduce kernel or Ring's kernel.
    rcclDdaLaunchCap ddaCap = {};
    if (arShouldTakeDda && ddaReplacesCeReg) {
      const int ceBlocks = ncclCeLocalReduceBlocks(datatype, rcclCeArRegChunkElems(comm, count, datatype));
      ddaCap.blocks = (uint32_t)std::max(ceBlocks, 1);
      ddaCap.threads = NCCL_CE_REDUCE_THREADS;
    } else if (arShouldTakeDda && ddaReplacesRing) {
      ddaCap.blocks = std::max<uint32_t>(ringChoice.nMaxChannels, 1);
      ddaCap.threads = std::max<uint32_t>(ringThreads, 1);
    }
    if (!cs.bestPreferredFound && arShouldTakeDda && ddaReplacesCeReg) {
      if (ncclAllReduceDdaFabricLL128Eligible(comm, sendbuff, recvbuff, count, datatype, op)) {
        rcclCollDecision cand = *decision;
        cand.algo = RCCL_DDA_FABRIC_LL128;
        cand.protocol = NCCL_PROTO_LL128;
        cand.ddaCap = ddaCap;
        cand.nMaxChannels = ncclAllReduceDdaFabricLL128Blocks(comm, count, datatype, ddaCap);
        rcclCandSearchRecord(cs, RCCL_BACKEND_DDA, cand);
        if (!query) {
          INFO(NCCL_TUNING, "AR cand DDA-LL128(registered eager): inWindow=1 preferred=%d fallback=%d",
               (int)cs.bestPreferredFound, (int)cs.bestFallbackFound);
        }
      }
    } else if (!cs.bestPreferredFound && arShouldTakeDda) {
      if (ddaFabricArch1250) {
        const size_t arDdaLLMax    = rcclDdaLLThresholdTab(archTable, ncclFuncAllReduce, comm->nRanks);
        // Large comms: VMM ahead of LL two-shot for mid sizes (ddaArVmmFirst*).
        // Record via the candidate search rather than returning early so that
        // rcclCandSearch arbitration runs to completion: under CTA_POLICY_ZERO the
        // preferred mask is RCCL_BACKEND_CE, so an early return would silently
        // bypass the preferred/fallback warning when CE 2-shot is not yet ready.
        if (rcclDdaArVmmFirstTab(archTable, comm->nRanks, msgBytes, winRegType) &&
            ncclAllReduceDdaFabricEligible(comm, sendbuff, recvbuff, count, datatype, op)) {
          rcclCollDecision cand = *decision;
          cand.algo = RCCL_DDA_FABRIC_VMM;
          cand.ddaCap = ddaCap;
          cand.nMaxChannels = ncclAllReduceDdaFabricBlocks(comm, count, datatype, ddaCap);
          rcclCandSearchRecord(cs, RCCL_BACKEND_DDA, cand);
          if (!query) INFO(NCCL_TUNING, "AR cand DDA-VMM(fabric-first): inWindow=1 preferred=%d fallback=%d", (int)cs.bestPreferredFound, (int)cs.bestFallbackFound);
        }
        // Small-message fast lane: LL protocol (no GPU barrier).
        if (arDdaLLMax > 0 && ncclAllReduceDdaFabricLLEligible(comm, sendbuff, recvbuff, count, datatype, op)) {
          rcclCollDecision cand = *decision;
          cand.algo = RCCL_DDA_FABRIC_LL; cand.protocol = NCCL_PROTO_LL;
          cand.ddaCap = ddaCap;
          cand.nMaxChannels = ncclAllReduceDdaFabricLLBlocks(comm, count, datatype, ddaCap);
          rcclCandSearchRecord(cs, RCCL_BACKEND_DDA, cand, msgBytes <= arDdaLLMax);
          if (!query) INFO(NCCL_TUNING, "AR cand DDA-LL: inWindow=%d preferred=%d fallback=%d", (int)(msgBytes <= arDdaLLMax), (int)cs.bestPreferredFound, (int)cs.bestFallbackFound);
        }
        // Mid-size fast lane: LL128 protocol (128B lines, no GPU barrier).
        if (!cs.bestPreferredFound && arDdaLL128Max > 0 &&
            ncclAllReduceDdaFabricLL128Eligible(comm, sendbuff, recvbuff, count, datatype, op)) {
          rcclCollDecision cand = *decision;
          cand.algo = RCCL_DDA_FABRIC_LL128; cand.protocol = NCCL_PROTO_LL128;
          cand.ddaCap = ddaCap;
          cand.nMaxChannels = ncclAllReduceDdaFabricLL128Blocks(comm, count, datatype, ddaCap);
          rcclCandSearchRecord(cs, RCCL_BACKEND_DDA, cand, msgBytes <= arDdaLL128Max);
          if (!query) INFO(NCCL_TUNING, "AR cand DDA-LL128: inWindow=%d preferred=%d fallback=%d", (int)(msgBytes <= arDdaLL128Max), (int)cs.bestPreferredFound, (int)cs.bestFallbackFound);
        }
        // The entry gate now admits the widest tier, so VMM re-checks its own cap.
        if (!cs.bestPreferredFound && arDdaVmmMax != 0 &&
            ncclAllReduceDdaFabricEligible(comm, sendbuff, recvbuff, count, datatype, op)) {
          rcclCollDecision cand = *decision;
          cand.algo = RCCL_DDA_FABRIC_VMM;
          cand.ddaCap = ddaCap;
          cand.nMaxChannels = ncclAllReduceDdaFabricBlocks(comm, count, datatype, ddaCap);
          rcclCandSearchRecord(cs, RCCL_BACKEND_DDA, cand, msgBytes <= arDdaVmmMax);
          if (!query) INFO(NCCL_TUNING, "AR cand DDA-VMM(fabric): inWindow=%d preferred=%d fallback=%d", (int)(msgBytes <= arDdaVmmMax), (int)cs.bestPreferredFound, (int)cs.bestFallbackFound);
        }
      } else {
        if (arDdaVmmMax != 0 &&
            ncclAllReduceDdaIpcEligible(comm, sendbuff, recvbuff, count, datatype, op)) {
          rcclCollDecision cand = *decision;
          cand.algo = RCCL_DDA_IPC;
          cand.nMaxChannels = ncclAllReduceDdaIpcBlocks(comm, count, datatype);
          rcclCandSearchRecord(cs, RCCL_BACKEND_DDA, cand, msgBytes <= arDdaVmmMax);
          if (!query) INFO(NCCL_TUNING, "AR cand DDA-IPC: inWindow=%d preferred=%d fallback=%d", (int)(msgBytes <= arDdaVmmMax), (int)cs.bestPreferredFound, (int)cs.bestFallbackFound);
        }
      }
    }

  // (5) Enqueue-bound backends: CE registered (Branch B) vs symmetric vs kernel.
  // Reproduce taskAppend()'s AllReduce CE decision exactly so both agree.
  // CE wins over eligible symk under ZERO because rcclAllReducePreferredBackends returns RCCL_BACKEND_CE,
  // making qualifiesAsPreferred=true regardless of ceRegBeatsSymk. Under DEFAULT (preferred=ALL),
  // ceRegBeatsSymk gates whether CE ranks as preferred or fallback.
  // ceRegBeatsSymk: CE wins over symk within the arch table window; under DEFAULT (preferred=ALL) this
  // gates CE as preferred. Under ZERO (preferred=CE) qualifiesAsPreferred=true regardless of ceRegBeatsSymk.
  const bool ceRegBeatsSymk = !symEligible && ceRegInWindow;
  // ZERO policy arm: window [arTwoShotMin, rcclCeArNonRegCap(comm)], whose cap ignores zero
  // ceNonRegMax table entries (placeholder arches). Explicit RCCL_FORCE_CE_ALLREDUCE=0 suppresses it.
  const bool ceZeroStagedWindow = arCeZeroPolicy &&
      rcclParamForceCeAllReduce() != 0 &&
      rcclWindowFits(msgBytes, arTwoShotMin, rcclCeArNonRegCap(comm));
  // Force arm: RCCL_FORCE_CE_ALLREDUCE=1 without ZERO policy obeys arTwoShotMax;
  // twoShotWindow=false when arTwoShotMax=0 so placeholder arches are blocked here.
  const bool ceForceStagedWindow = force && twoShotWindow;
  const bool ceStagedUnregistered = !symkRequested && ncclGroupDepth == 0 &&
      ceArGraphAllowed && ceAr2ShotEligible &&
      (ceZeroStagedWindow || ceForceStagedWindow);
  if (!cs.bestPreferredFound && !hasSysmemSegment &&
      ((ceAvailable && ceRegEnabled) || ceStagedUnregistered)) {
    rcclCollDecision cand = *decision;
    cand.algo = RCCL_CE_REGISTERED;
    cand.nMaxChannels = ncclCeLocalReduceBlocks(datatype, count / comm->nRanks);
    rcclCandSearchRecord(cs, RCCL_BACKEND_CE, cand, ceRegBeatsSymk);
    if (!query) INFO(NCCL_TUNING, "AR cand CE-registered: inWindow=%d(ceRegBeatsSymk) preferred=%d fallback=%d", (int)ceRegBeatsSymk, (int)cs.bestPreferredFound, (int)cs.bestFallbackFound);
  }
  if (!query && !cs.bestPreferredFound && ((comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) || !symEligible)) INFO(NCCL_TUNING,
       "AR CE-registered disqualified: ceAvailable=%d(graphAllowed=%d bufOk=%d opOk=%d countDiv=%d archEnabled=%d)"
       " ceRegInWindow=%d hasSysmem=%d CTAPolicy=%d force=%d",
       (int)ceAvailable, (int)ceArGraphAllowed, (int)ceBufferOk, (int)ceAllReduceOpSupported,
       (int)ceCountDivisible, (int)ceEnabledByArch,
       (int)ceRegInWindow, (int)hasSysmemSegment, (int)comm->config.CTAPolicy, (int)force);

  if (!cs.bestPreferredFound && symkRequested) {
    const bool symInWindow = !symSuppressedByMin && !symSuppressedByMax;
    // Reporting only: fill the symk protocol/channels that will actually run.
    // Live path: collTaskAppend tags the task (symkExtract=1) so
    // ncclMakeSymmetricTaskList honors this choice instead of re-deriving it.
    rcclCollDecision cand = *decision;
    cand.algo = (int)rcclAddonAlgos_t::RCCL_SYMMETRIC;
    bool symkRecordable = true;
    if (query) {
      int a, p, ch;
      symkRecordable = rcclSymkQuery(comm, ncclFuncAllReduce, count, datatype, op, &a, &p, &ch,
                                     ncclSymAligned16B(ncclFuncAllReduce, comm->rank, sendbuff, recvbuff,
                                                       sendWin, recvWin, count * ncclTypeSize(datatype)));
      if (symkRecordable) { cand.algo = a; cand.protocol = p; cand.nMaxChannels = ch; }
    }
    if (symkRecordable)
      rcclCandSearchRecord(cs, RCCL_BACKEND_SYMMETRIC, cand, symInWindow);
    if (!query && symkRecordable) INFO(NCCL_TUNING, "AR cand symk: inWindow=%d preferred=%d fallback=%d", (int)symInWindow, (int)cs.bestPreferredFound, (int)cs.bestFallbackFound);
    // symk query failed — fall through to next candidate
  }

  if (!cs.bestPreferredFound && cs.preferred != RCCL_BACKEND_ALL) {
    ATTN("preferred backend (mask=0x%x) unavailable, falling back",
         (unsigned)cs.preferred);
  }
  if (!cs.bestPreferredFound && cs.bestFallbackFound) *decision = cs.bestFallback;
  if (cs.bestPreferredFound || cs.bestFallbackFound) {
    if (!query) INFO(NCCL_TUNING, "AR selected algo=%d proto=%d nMaxChannels=%d (preferred=%s fallback=%s)",
         decision->algo, decision->protocol, decision->nMaxChannels,
         cs.bestPreferredFound ? "yes" : "no", cs.bestFallbackFound ? "yes" : "no");
    return ncclSuccess;
  }

  // (6) Standard ring/tree/pat kernel. Fill algo/protocol/channels for reporting
  // (query mode); on the live path taskAppend() recomputes these downstream, so
  // skip the getAlgoInfo() cost there and leave a valid non-CE placeholder.
  }
  return rcclRingFallback(comm, sendbuff, recvbuff, ncclFuncAllReduce, count, datatype, query, decision);
}

enum class AgDdaFabricTier { None, LL, LL128 };

// The fabric LL/LL128 tier AllGather DDA dispatch runs at msgSize; shared with the symk withdrawal gate.
static AgDdaFabricTier rcclAgDdaFabricTier(struct ncclComm* comm, const rcclArchThresholds* archTable,
                                           const void* sendbuff, void* recvbuff, size_t sendcount,
                                           ncclDataType_t datatype, size_t msgSize) {
  const size_t llMax    = rcclDdaLLThresholdTab(archTable, ncclFuncAllGather, comm->nRanks);
  const size_t ll128Max = rcclDdaLL128ThresholdTab(archTable, ncclFuncAllGather, comm->nRanks);
  if (llMax > 0 && msgSize <= llMax && ncclAllGatherDdaFabricLLEligible(comm, sendbuff, recvbuff, sendcount, datatype))
    return AgDdaFabricTier::LL;
  if (ll128Max > 0 && msgSize <= ll128Max &&
      ncclAllGatherDdaFabricLL128Eligible(comm, sendbuff, recvbuff, sendcount, datatype))
    return AgDdaFabricTier::LL128;
  return AgDdaFabricTier::None;
}

// See the header comment on rcclSelectAllGather(). Faithful consolidation of
// ncclAllGather_impl() (DDA) and rcclSelectAllGatherAlgo() (hierarchical / direct
// / ring); the outcome for any given operands is identical.
ncclResult_t rcclSelectAllGather(struct ncclComm* comm, const void* sendbuff, void* recvbuff, size_t sendcount,
                                 ncclDataType_t datatype, cudaStream_t stream, bool query, bool graphCapturingHint,
                                 struct rcclCollDecision* decision) {
  memset(decision, 0, sizeof(*decision));
  decision->algo = NCCL_ALGO_RING;
  decision->protocol = NCCL_PROTO_SIMPLE;
  decision->nMaxChannels = 0;

  const size_t typeSize = ncclTypeSize(datatype);
  const size_t totalBytes = (size_t)comm->nRanks * sendcount * typeSize;
  size_t msgSize = totalBytes;

  // Graph capture probe hoisted so symMaxR2 can pick symMaxR2Graph vs
  // symMaxR2 depending on whether a capture is active. Mirrors AllReduce.
  // Tick the latch on the live path so a capture containing only AG (and no
  // AR) still sets graphModeSeen, preventing CE AR from firing on a later
  // eager AllReduce that shares this comm (ce_coll.h:93).
  bool ceCapturing;
  if (query) {
    ceCapturing = graphCapturingHint;
  } else {
    struct ncclCudaGraph ceGraph;
    NCCLCHECK(ncclCudaGetCapturingGraph(&ceGraph, stream, comm->config.graphUsageMode));
    ceCapturing = ncclCudaGraphValid(ceGraph);
    rcclCeAllReduceGraphLatchTick(comm, ceCapturing);
  }
  decision->ceCapturing = ceCapturing;

  if (!rcclNcclAlgoEnvIsSet()) {
    // Window registration type is needed for both symSuppressedByMax and CE
    // branch gates below; hoist the lookup here so it is computed once.
    struct ncclDevrWindow* sendWin = nullptr;
    struct ncclDevrWindow* recvWin = nullptr;
    ncclDevrFindWindow(comm, sendbuff, &sendWin);
    ncclDevrFindWindow(comm, recvbuff, &recvWin);
    ncclSymRegType_t winRegType;
    NCCLCHECK(ncclGetSymRegType(sendWin, recvWin, &winRegType));
    const rcclArchThresholds* const archTable = extAlgoArchTable(comm);
    // GIN allgather owns both symmetric windows and runs before the symmetric
    // kernel/CE/DDA alternatives, matching the GIN AllReduce selection order.
#if defined(ENABLE_ROCSHMEM_GIN)
    if (ncclAllGatherGinSdmaEligible(comm, sendbuff, recvbuff, sendcount, datatype)) {
      decision->algo = RCCL_AG_GIN_SDMA;
      decision->nMaxChannels = ncclAllGatherGinSdmaCtaCount(comm->nRanks, sendcount * typeSize);
      return rcclSelectDone("AG", query, decision);
    }
#endif
    // (1) DDA fast paths. Symmetric-registered buffers defer to the symmetric
    // kernel (extracted downstream), so DDA is gated on !symEligible, as before.
    const bool agSymkRequested =
      isSymmetricKernelRequestedWin(comm, ncclFuncAllGather, (int)ncclDevSum, datatype, sendcount, sendWin, recvWin);
    // symMaxR2[AG] withdraws symk above a size threshold so CE-registered can win
    // (mirrors the AllReduce symSuppressedByMax pattern).
    // symMinR2[AG] withdraws symk below a size threshold so DDA wins small messages
    // for R2 buffers, mirroring the AllReduce and ReduceScatter treatment.
    // agRecvRegistered dropped: isSymmetricKernelRequestedWin requires both windows
    // to carry NCCL_WIN_COLL_SYMMETRIC, so agSymkRequested=true implies recv registered.
    const size_t agSymMaxR2  = rcclAgSymMaxR2Cap(comm, archTable, ceCapturing);
    const size_t agSymMinR2  = rcclAgSymMinR2Cap(comm, archTable);
    // The TDM window admits symk when the model picks a TDM kernel. Across trays it is the only way in.
    bool agTdmWindowAdmitsSymk = false;
    if (agSymkRequested &&
        rcclSymTdmWindowContains(archTable, ncclFuncAllGather, totalBytes, comm->spansTrays, ceCapturing)) {
      int symkAlgo, symkProto, symkChannels;
      agTdmWindowAdmitsSymk =
        rcclSymkQuery(comm, ncclFuncAllGather, sendcount, datatype, ncclSum, &symkAlgo, &symkProto, &symkChannels,
                      ncclSymAligned16B(ncclFuncAllGather, comm->rank, sendbuff, recvbuff, sendWin, recvWin,
                                        sendcount * typeSize)) &&
        symkAlgo == (int)rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM;
    }
    decision->symkTdmOnly = agTdmWindowAdmitsSymk;
    const bool agSymSuppressedByMin =
      agSymkRequested && !agTdmWindowAdmitsSymk && agSymMinR2 > 0 && totalBytes < agSymMinR2;
    const bool agSymSuppressedBySize = agSymkRequested && !agTdmWindowAdmitsSymk && totalBytes > agSymMaxR2;
    const bool agSymSuppressedAcrossTrays = agSymkRequested && !agTdmWindowAdmitsSymk && comm->spansTrays;
    // Withdraw symk below agSymMinR2WhenDda only where a DDA tier runs, so types DDA can't take keep symk.
    // Explicit RCCL_SYM_K_* params win.
    const size_t agSymMinR2WhenDda = archTable != nullptr ? archTable->agSymMinR2WhenDda : 0;
    bool agDdaTierRuns = false;
    if (agSymkRequested && !agTdmWindowAdmitsSymk && !agSymSuppressedByMin && !agSymSuppressedBySize &&
        agSymMinR2WhenDda > 0 && totalBytes < agSymMinR2WhenDda && rcclParamSymKMinBytes() < 0 &&
        rcclParamSymKMaxBytes() < 0 && IsArchMatch(comm->archName, "gfx1250") &&
        rcclDdaEnabled(comm, totalBytes, rcclDdaEntryThresholdTab(archTable, ncclFuncAllGather, comm->nRanks),
                       /*query=*/true, /*prefix=*/nullptr)) {
      agDdaTierRuns = rcclAgDdaFabricTier(comm, archTable, sendbuff, recvbuff, sendcount, datatype, msgSize) !=
                      AgDdaFabricTier::None;
    }
    const bool agSymSuppressedByDda = agDdaTierRuns;
    const bool symEligible = agSymkRequested && !agSymSuppressedByMin && !agSymSuppressedBySize &&
                             !agSymSuppressedAcrossTrays && !agSymSuppressedByDda;
    if (!query && agTdmWindowAdmitsSymk) {
      INFO(NCCL_TUNING, "AG symk admitted by the TDM window: totalBytes=%zu", totalBytes);
    }
    if (!query && agSymSuppressedByDda) {
      INFO(NCCL_TUNING, "AG symk disqualified: a DDA tier runs below agSymMinR2WhenDda=%zu, totalBytes=%zu",
           agSymMinR2WhenDda, totalBytes);
    }
    if (!query && agSymSuppressedByMin) {
      INFO(NCCL_TUNING, "AG symk disqualified: totalBytes=%zu < agSymMinR2=%zu", totalBytes, agSymMinR2);
    }
    if (!query && agSymSuppressedBySize) {
      INFO(NCCL_TUNING, "AG symk disqualified: totalBytes=%zu > agSymMaxR2=%zu", totalBytes, agSymMaxR2);
    }
    if (!query && agSymSuppressedAcrossTrays && !agSymSuppressedByMin && !agSymSuppressedBySize) {
      INFO(NCCL_TUNING, "AG symk disqualified: cross-tray comm outside the TDM window, totalBytes=%zu", totalBytes);
    }
    // symEligible gates DDA below; the symk report itself is deferred until after
    // the CE-registered check so it loses to CE exactly as dispatch does
    // (taskAppend appends the CE task before ncclMakeSymmetricTaskList runs, so
    // symk never reclaims it), mirroring rcclSelectAllReduce.
    const size_t agDdaVmmMax =
      rcclDdaVmmThresholdCtxTab(archTable, ncclFuncAllGather, winRegType, ceCapturing, comm->nRanks);
    const size_t agDdaEntryMax = rcclDdaEntryThresholdTab(archTable, ncclFuncAllGather, comm->nRanks);
    if (!symEligible && rcclDdaEnabled(comm, totalBytes, agDdaEntryMax, query, "AG")) {
      const bool agFabricArch   = IsArchMatch(comm->archName, "gfx1250");
      if (agFabricArch) {
        // Hierarchical tier (only the DPX table opens its window). Unregistered buffers only: every chunk goes
        // through the peers' scratch.
        if (winRegType == ncclSymSendNonregRecvNonreg && rcclDdaFabricAgHierInWindow(comm, totalBytes) &&
            ncclAllGatherDdaFabricHierEligible(comm, sendbuff, recvbuff, sendcount, datatype)) {
          decision->algo = RCCL_DDA_FABRIC_HIER;
          decision->protocol = NCCL_PROTO_SIMPLE;
          decision->nMaxChannels = ncclAllGatherDdaFabricHierBlocks(comm, sendcount, datatype);
          return rcclSelectDone("AG", query, decision);
        }
        const AgDdaFabricTier agDdaTier =
          rcclAgDdaFabricTier(comm, archTable, sendbuff, recvbuff, sendcount, datatype, msgSize);
        if (agDdaTier == AgDdaFabricTier::LL) {
          decision->algo = RCCL_DDA_FABRIC_LL;
          decision->protocol = NCCL_PROTO_LL;
          decision->nMaxChannels = ncclAllGatherDdaFabricLLBlocks(comm, sendcount, datatype);
          return rcclSelectDone("AG", query, decision);
        }
        if (agDdaTier == AgDdaFabricTier::LL128) {
          decision->algo = RCCL_DDA_FABRIC_LL128;
          decision->protocol = NCCL_PROTO_LL128;
          decision->nMaxChannels = ncclAllGatherDdaFabricLL128Blocks(comm, sendcount, datatype);
          return rcclSelectDone("AG", query, decision);
        }
        // The entry gate now admits the widest tier, so VMM re-checks its own cap.
        if (agDdaVmmMax != 0 && totalBytes <= agDdaVmmMax &&
            ncclAllGatherDdaFabricEligible(comm, sendbuff, recvbuff, sendcount, datatype)) {
          decision->algo = RCCL_DDA_FABRIC_VMM;
          decision->nMaxChannels = ncclAllGatherDdaFabricBlocks(comm, sendcount, datatype);
          return rcclSelectDone("AG", query, decision);
        }
      } else if (agDdaVmmMax != 0 && totalBytes <= agDdaVmmMax &&
                 ncclAllGatherDdaIpcEligible(comm, sendbuff, recvbuff, sendcount, datatype)) {
        decision->algo = RCCL_DDA_IPC;
        decision->nMaxChannels = ncclAllGatherDdaIpcBlocks(comm, sendcount, datatype);
        return rcclSelectDone("AG", query, decision);
      }
    }

    if (!query && symEligible) INFO(NCCL_TUNING, "AG DDA disqualified: symk eligible");
    // (2) Hierarchical AllGather. Live dispatch requires being outside a group
    // (rcclSelectAllGatherAlgo); the reporting query always runs outside a group, so
    // the same gate reproduces rcclGetAlgoInfo's group-agnostic reporting. Only live
    // dispatch builds sub-communicators that RCCL_HIERARCHICAL_LAZY_INIT deferred.
    if (!query && !symEligible && ncclGroupDepth == 0 && comm->hierarchicalEligible && !comm->hierarchicalCommsInitialized &&
        rcclHierarchicalAllGatherEligible(comm, msgSize)) {
      NCCLCHECK(rcclLazyInitHierarchicalComms(comm, ceCapturing));
    }
    if (!symEligible && ncclGroupDepth == 0 && rcclUseHierarchicalAllGather(comm, msgSize)) {
      decision->algo = RCCL_HIERARCHICAL_ALLGATHER;
      if (query) {
        // -A reports the inter-comm proto/channels; intra values are logged only.
        ncclComm* interComm = comm->hierarchicalInterComm;
        ncclComm* intraComm = comm->hierarchicalIntraComm;
        int nNodes = interComm->nRanks;
        size_t interMsgSize = sendcount * typeSize * nNodes;
        if (nNodes <= 16 && rcclUseAllGatherDirect(interComm, interMsgSize)) {
          decision->protocol = NCCL_PROTO_SIMPLE;
          decision->nMaxChannels = interComm->p2pnChannels;
        } else {
          // Zero-initialized: getAlgoInfo now reads task.algMask/forceAlgSelection.
          struct ncclTaskColl task = {};
          task.func = ncclFuncAllGather;
          task.count = sendcount;
          task.datatype = datatype;
          NCCLCHECK(getAlgoInfo(interComm, &task, 0, 0, 1));
          decision->protocol = task.protocol;
          decision->nMaxChannels = task.nMaxChannels;
        }
        int intraProto, intraChan;
        size_t intraCount = sendcount * nNodes;
        size_t intraMsgSize = intraCount * typeSize * intraComm->nRanks;
        if (rcclUseAllGatherDirect(intraComm, intraMsgSize)) {
          intraProto = NCCL_PROTO_SIMPLE;
          intraChan = intraComm->p2pnChannels;
        } else {
          // Zero-initialized: getAlgoInfo now reads task.algMask/forceAlgSelection.
          struct ncclTaskColl task = {};
          task.func = ncclFuncAllGather;
          task.count = intraCount;
          task.datatype = datatype;
          NCCLCHECK(getAlgoInfo(intraComm, &task, 0, 0, 1));
          intraProto = task.protocol;
          intraChan = task.nMaxChannels;
        }
        INFO(NCCL_TUNING, "Hierarchical AG inter: proto=%d channels=%u, intra: proto=%d channels=%d", decision->protocol,
             decision->nMaxChannels, intraProto, intraChan);
      }
      return ncclSuccess;
    }

    // (3) CE AllGather. Outranks Direct, matching taskAppend's CE-before-useDirect
    // order. Live and query share these gates; taskAppend honors the decision.
    {
      const bool hasSysmemSegment = ncclDevrWindowHasSysmemSegment(sendWin) || ncclDevrWindowHasSysmemSegment(recvWin);
      // Branch #2: CE via DDA scratch (unregistered windows).
      // Fires either via RCCL_FORCE_CE or automatically when totalBytes falls in the
      // [ceNonRegMin, ceNonRegMax] window from the arch table.  The scratch buffer
      // must be large enough to hold the receive (ddaScratchBytes >= totalBytes).
      const bool ceScratch =
        !ceCapturing && ncclCeScratchAvailable(comm, ncclFuncAllGather, (int)ncclSum, datatype, winRegType);
      const size_t agCeNonRegMax = rcclCeNonRegMaxTab(archTable, ncclFuncAllGather);
      const size_t agCeNonRegMin = rcclCeNonRegMinTab(archTable, ncclFuncAllGather);
      const bool agCeNonRegWindow = rcclWindowFits(totalBytes, agCeNonRegMin, agCeNonRegMax);
      if (rcclForceCeScratchEnabled(comm) && ceScratch &&
          winRegType == ncclSymSendNonregRecvNonreg &&
          !hasSysmemSegment &&
          comm->ddaScratch != nullptr && totalBytes <= (size_t)comm->ddaScratchBytes &&
          ((comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) || agCeNonRegWindow)) {
        decision->algo = RCCL_CE_SCRATCH;
        return rcclSelectDone("AG", query, decision);
      }
      if (!query) INFO(NCCL_TUNING, "AG CE-scratch disqualified: ceScratch=%d hasSysmem=%d ddaScratch=%p totalBytes=%zu ddaScratchBytes=%zu forceCeScratch=%d agCeNonRegWindow=%d",
           (int)ceScratch, (int)hasSysmemSegment, comm->ddaScratch, totalBytes, (size_t)comm->ddaScratchBytes, (int)rcclForceCeScratchEnabled(comm), (int)agCeNonRegWindow);
      // Branch #3: CE via registered symmetric windows. Taken when symk is not
      // eligible and the size is within ceRegMax, or when CTAPolicy=ZERO forces
      // CE for every size.
      const bool ceAvailable =
        !ceCapturing && ncclCeAvailable(comm, ncclFuncAllGather, (int)ncclSum, datatype, winRegType, sendWin, recvWin);
      if (ceAvailable && !hasSysmemSegment &&
          ((comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) ||
           (!symEligible && rcclAllGatherCeRegisteredWindowTab(archTable, totalBytes, winRegType, ceCapturing)))) {
        decision->algo = RCCL_CE_REGISTERED;
        return rcclSelectDone("AG", query, decision);
      }
      if (!query) INFO(NCCL_TUNING, "AG CE-registered disqualified: ceAvailable=%d hasSysmem=%d symEligible=%d ceRegWindow=%d",
           (int)ceAvailable, (int)hasSysmemSegment, (int)symEligible,
           (int)rcclAllGatherCeRegisteredWindowTab(archTable, totalBytes, winRegType, ceCapturing));
      // Branch #3.5: Hierarchical CE (multi-node, both buffers registered).
      // ceCollTaskAppend routes to ncclHierCeAllGather via ncclHierCeDispatch(comm),
      // so RCCL_CE_REGISTERED is correct here — same as rcclSelectAlltoAll Branch #5.
      // It uses none of the hierarchical AllGather sub-communicators, which need not
      // exist on this comm, so it is reported like the other CE branches.
      const bool hierCeAvailable =
        !ceCapturing && ncclHierCeAvailable(comm, ncclFuncAllGather, (int)ncclSum, datatype, winRegType, sendWin, recvWin);
      if (hierCeAvailable && !hasSysmemSegment &&
          (comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO)) {
        decision->algo = RCCL_CE_REGISTERED;
        return rcclSelectDone("AG", query, decision);
      }
      // taskAppend's SYM_CE_THRESHOLD fallback is gated on !allGatherDecided.
      // User AllGather always sets decisionValid before enqueue, so that arm
      // never runs. Copying it here would take a symk-eligible AllGather and
      // would ignore ceRegMax. Branch #3 above is the CE decision.
    }

    // (4) Symmetric kernel. Live path dispatches symk via the downstream extraction.
    // Placed after CE so CE-registered wins for sizes above the symk/CE crossover
    // (symSuppressedBySize), mirroring rcclSelectAllReduce and rcclSelectReduceScatter.
    if (symEligible) {
      if (!query) {
        decision->algo = RCCL_SYMMETRIC;
        return rcclSelectDone("AG", query, decision);
      }
      int a, p, ch;
      if (rcclSymkQuery(comm, ncclFuncAllGather, sendcount, datatype, ncclSum, &a, &p, &ch,
                        ncclSymAligned16B(ncclFuncAllGather, comm->rank, sendbuff, recvbuff, sendWin, recvWin,
                                          sendcount * ncclTypeSize(datatype)))) {
        decision->algo = a;
        decision->protocol = p;
        decision->nMaxChannels = ch;
        return rcclSelectDone("AG", query, decision);
      }
      // symk query failed — fall through to next candidate
    }

  }

  // (5) Direct AllGather (per-peer Send/Recv).
  if (rcclUseAllGatherDirect(comm, msgSize)) {
    decision->algo = RCCL_DIRECT_ALLGATHER;
    decision->protocol = NCCL_PROTO_SIMPLE;
    decision->nMaxChannels = comm->p2pnChannels;
    return rcclSelectDone("AG", query, decision);
  }

  return rcclRingFallback(comm, sendbuff, recvbuff, ncclFuncAllGather, sendcount, datatype, query, decision);
}

// Broadcast DDA gate: RCCL_DDA_BC when set, else whether the table has a Broadcast DDA tier (LL, LL128 or the
// IPC Simple cap), so a global DDA threshold set for another collective does not turn Broadcast on.
static bool rcclDdaBcEnabled(const rcclArchThresholds* table, int nRanks) {
  const int64_t param = rcclParamDdaBc();
  if (param != kDdaThresholdUnset) return param > 0;
  return table != nullptr &&
         (ddaTierCapFromTable(table, table->ddaLLMax, table->ddaLLMaxPerRank, ncclFuncBroadcast, nRanks) != 0 ||
          ddaTierCapFromTable(table, table->ddaLL128Max, table->ddaLL128MaxPerRank, ncclFuncBroadcast, nRanks) != 0 ||
          ddaTierCapFromTable(table, table->ddaVmmMax, table->ddaVmmMaxPerRank, ncclFuncBroadcast, nRanks) != 0);
}

ncclResult_t rcclSelectBroadcast(struct ncclComm* comm, size_t count, ncclDataType_t datatype, int root, bool query,
                                 struct rcclCollDecision* decision) {
  if (comm == nullptr) return ncclInvalidArgument;
  memset(decision, 0, sizeof(*decision));
  decision->algo = NCCL_ALGO_RING;
  decision->protocol = NCCL_PROTO_SIMPLE;
  decision->nMaxChannels = 0;

  if (rcclNcclAlgoEnvIsSet()) return ncclSuccess;
  // DDA skips ArgsCheck; let the enqueue path report a bad root.
  if (!query && (root < 0 || root >= comm->nRanks)) return ncclSuccess;

  const size_t bytes = count * ncclTypeSize(datatype);
  const rcclArchThresholds* const archTable = extAlgoArchTable(comm);
  if (!rcclDdaBcEnabled(archTable, comm->nRanks)) return ncclSuccess;
  const size_t entryMax = rcclDdaEntryThresholdTab(archTable, ncclFuncBroadcast, comm->nRanks);
  if (!rcclDdaEnabled(comm, bytes, entryMax, query, "BC")) return ncclSuccess;
  // Gate on the DDA handler, not on the arch: fabric runs LL and LL128, single-node IPC the Simple one-shot.
  if (comm->ddaFabricMemHandler == nullptr) {
    if (comm->ddaIpcMemHandler != nullptr &&
        bytes <= rcclDdaVmmThresholdTab(archTable, ncclFuncBroadcast, comm->nRanks) &&
        ncclBroadcastDdaIpcEligible(comm, count, datatype)) {
      decision->algo = RCCL_DDA_IPC;
      decision->nMaxChannels = ncclBroadcastDdaIpcBlocks(comm, count, datatype);
      return rcclSelectDone("BC", query, decision);
    }
    return ncclSuccess;
  }

  const size_t llMax = rcclDdaLLThresholdTab(archTable, ncclFuncBroadcast, comm->nRanks);
  const size_t ll128Max = rcclDdaLL128ThresholdTab(archTable, ncclFuncBroadcast, comm->nRanks);
  if (llMax > 0 && bytes <= llMax && ncclBroadcastDdaFabricLLEligible(comm, count, datatype)) {
    decision->algo = RCCL_DDA_FABRIC_LL;
    decision->protocol = NCCL_PROTO_LL;
    decision->nMaxChannels = ncclBroadcastDdaFabricLLBlocks(comm, count, datatype);
    return rcclSelectDone("BC", query, decision);
  }
  if (ll128Max > 0 && bytes <= ll128Max && ncclBroadcastDdaFabricLL128Eligible(comm, count, datatype)) {
    decision->algo = RCCL_DDA_FABRIC_LL128;
    decision->protocol = NCCL_PROTO_LL128;
    decision->nMaxChannels = ncclBroadcastDdaFabricLL128Blocks(comm, count, datatype);
    return rcclSelectDone("BC", query, decision);
  }
  return ncclSuccess;
}

// fp8 Sum/Avg ReduceScatter that would run on the fp8 ring is reduced in float at or above this many ranks (0, the
// default, disables). Opt-in because the exact result moves 2-4x the network bytes of the fp8 ring (AICOMRCCL-4020;
// see rcclFp8WidenedReduceScatter in collectives.cc). Read once at init and agreed across ranks
// (rcclAgreeFp8RsWiden); the selector uses comm->fp8RsWidenMinRanks.
RCCL_PARAM(Fp8RsWidenMinRanks, "FP8_RS_WIDEN_MIN_RANKS", 0);
// Upper bound on the persistent float scratch of the widened ReduceScatter, in MiB; larger messages run in column
// chunks. Agreed across ranks at init like the threshold above (comm->fp8RsWidenScratchMax).
RCCL_PARAM(Fp8RsWidenScratchMb, "FP8_RS_WIDEN_SCRATCH_MB", 64);

// See the header comment. Consolidates the backend picking formerly inlined in
// ncclReduceScatter_impl(); the outcome for any given operands is identical.
ncclResult_t rcclSelectReduceScatter(struct ncclComm* comm, const void* sendbuff, void* recvbuff, size_t recvcount,
                                     ncclDataType_t datatype, ncclRedOp_t op, bool query,
                                     struct rcclCollDecision* decision, bool graphCapturingHint) {
  memset(decision, 0, sizeof(*decision));
  decision->algo = NCCL_ALGO_RING;
  decision->protocol = NCCL_PROTO_SIMPLE;
  decision->nMaxChannels = 0;

  const size_t typeSize = ncclTypeSize(datatype);
  const size_t totalBytes = (size_t)comm->nRanks * recvcount * typeSize;

  // fp8 widening (rcclFp8WidenedReduceScatter) replaces only the ring fallback below. Outside a group only, since
  // the widen/narrow kernels must bracket the float collective, and only when every rank is blocking, since a
  // non-blocking comm can defer the float collective. The threshold and allRanksBlocking are agreed at init, so all
  // ranks decide alike; ncclGroupDepth is the caller's, so ranks must also agree on grouping, as for the
  // hierarchical and Direct paths.
  const bool fp8Widen = (datatype == ncclFloat8e4m3 || datatype == ncclFloat8e5m2) &&
                        (op == ncclSum || op == ncclAvg) && ncclGroupDepth == 0 && comm->allRanksBlocking &&
                        recvcount != 0 && comm->fp8RsWidenMinRanks > 0 && comm->nRanks >= comm->fp8RsWidenMinRanks;

  if (!rcclNcclAlgoEnvIsSet()) {
    // (1) Symmetric eligibility (sum/avg). Reported last but gates DDA / hierarchical / Direct here.
    // symMinR2: below this threshold DDA beats symk for R2 buffers -- suppress symk so DDA wins.
    // Window lookup hoisted above isSymmetricKernelRequested to avoid the
    // redundant ncclDevrFindWindow pair inside that call.
    struct ncclDevrWindow* rsSendWin = nullptr;
    struct ncclDevrWindow* rsRecvWin = nullptr;
    ncclDevrFindWindow(comm, sendbuff, &rsSendWin);
    ncclDevrFindWindow(comm, recvbuff, &rsRecvWin);
    ncclSymRegType_t rsWinRegType;
    NCCLCHECK(ncclGetSymRegType(rsSendWin, rsRecvWin, &rsWinRegType));
    const rcclArchThresholds* const archTable = extAlgoArchTable(comm);
    // gfx942/gfx950 resolve one table for every partition, so match the arch too.
    const bool rsDpxTable = archTable != nullptr && IsArchMatch(comm->archName, "gfx1250") &&
                            archTable == rcclGetArchThresholds(comm->archName, RCCL_TUNING_PARTITION_DPX);
    // gfx1250 DPX: symk fp8 Sum runs at 2-40% of the DDA / ring paths from 2M to 4G on 8-32 ranks. fp8 Avg keeps
    // symk: its ring path pre-scales in fp8.
    // An explicit RCCL_SYM_K_MIN_BYTES / RCCL_SYM_K_MAX_BYTES window is the user's choice and wins.
    const bool rsSymkFp8Excluded = rsDpxTable && op == ncclSum &&
                                   (datatype == ncclFloat8e4m3 || datatype == ncclFloat8e5m2) &&
                                   rcclParamSymKMinBytes() < 0 && rcclParamSymKMaxBytes() < 0;
    const bool symkRequested =
      !rsSymkFp8Excluded && (op == ncclSum || op == ncclAvg) &&
      isSymmetricKernelRequestedWin(comm, ncclFuncReduceScatter, (op == ncclAvg) ? (int)ncclDevSumPostDiv : (int)ncclDevSum,
                                    datatype, recvcount, rsSendWin, rsRecvWin);
    // The DDA tiers take ungrouped ncclSum of a supported type and 16-byte shards, on comms with DDA fabric (not
    // split children); other calls compare symk against Ring (symMinR2NoDda).
    const bool rsDdaCanTake = op == ncclSum && ncclGroupDepth == 0 && rcclParamDdaEnable() &&
                              !comm->ddaDisabledAfterAbort && comm->ddaFabricMemHandler != nullptr &&
                              rcclDdaDatatypeSupported(comm, datatype) &&
                              (recvcount * ncclTypeSize(datatype)) % 16 == 0;
    const size_t rsSymMinR2 = rsDdaCanTake ? rcclSymMinR2CapTab(archTable, ncclFuncReduceScatter, comm->nRanks)
                                           : rcclSymMinR2NoDdaCapTab(archTable, ncclFuncReduceScatter);
    const bool symSuppressedByMin = symkRequested && rsSymMinR2 > 0 && totalBytes < rsSymMinR2;
    // rsRecvRegistered dropped: isSymmetricKernelRequestedWin requires both windows
    // to carry NCCL_WIN_COLL_SYMMETRIC, so symkRequested=true implies recv registered.
    const size_t rsSymMaxR2 = rcclSymMaxR2CapTab(archTable, ncclFuncReduceScatter, /*graphMode=*/false);
    const bool symSuppressedByMax = symkRequested && totalBytes > rsSymMaxR2;
    const bool symEligible = symkRequested && !symSuppressedByMin && !symSuppressedByMax;
    if (!query && symkRequested && symSuppressedByMin)
      INFO(NCCL_TUNING, "RS symk disqualified: totalBytes=%zu < rsSymMinR2=%zu", totalBytes, rsSymMinR2);
    if (!query && symkRequested && symSuppressedByMax)
      INFO(NCCL_TUNING, "RS symk disqualified: totalBytes=%zu > rsSymMaxR2=%zu", totalBytes, rsSymMaxR2);

    // CE ReduceScatter shares the AllReduce graph latch. Live dispatch ticks the
    // latch in ncclReduceScatter_impl before this call. The query path cannot
    // see the stream, so graphCapturingHint supplies capture.
    bool ceArGraphAllowed = rcclCeArGraphSafe(comm);
    if (query && graphCapturingHint) ceArGraphAllowed = false;
    decision->ceArGraphAllowed = ceArGraphAllowed;
    const bool hasSysmemSegment =
      ncclDevrWindowHasSysmemSegment(rsSendWin) || ncclDevrWindowHasSysmemSegment(rsRecvWin);
    // CE ReduceScatter always stages through ceARTmpBuf, so user-buffer symmetric
    // registration is not required (unlike CE AllReduce's registered-window path).
    // Eager 2-shot requires ncclGroupDepth == 0; CE_REGISTERED stays available
    // inside a group so Primus-style ncclGroupStart/End batches can still queue CE.
    const bool ceReduceScatterEligible =
      ceArGraphAllowed && rcclUseCeReduceScatter(comm, recvcount, datatype, op);
    const bool ceReduceScatterEagerAllowed = ncclGroupDepth == 0 && ceReduceScatterEligible;
    // Preserve tuned symk precedence on the early arms; the late CE arm below can
    // still win when both CE and symk are eligible.
    if (!symEligible && ceReduceScatterEagerAllowed && comm->ceColl.ceARTmpBuf != NULL) {
      decision->algo = RCCL_CE_2SHOT;
      decision->nMaxChannels = ncclCeLocalReduceBlocks(datatype, recvcount);
      return ncclSuccess;
    }
    // ceReduceScatterEligible does not look at ceARTmpBuf. The buffer is allocated
    // by the CE launch, which the eager CE early-return never reaches. Hand this
    // call to enqueue so CE init runs and ncclLaunchCeColl allocates staging.
    // Otherwise DDA is suppressed below and the call stays on the ring kernel.
    // Also covers grouped calls (eagerAllowed is false) that must stay queued.
    if (!symEligible && ceReduceScatterEligible && comm->ceColl.ceARTmpBuf == NULL) {
      decision->algo = RCCL_CE_REGISTERED;
      decision->nMaxChannels = ncclCeLocalReduceBlocks(datatype, recvcount);
      return ncclSuccess;
    }

    // (2) DDA fast paths. Symmetric wins when buffers are registered (-R 2); DDA
    // enters only when symk is unavailable. LL and LL128 have Blocks helpers, so the other tiers report 0.
    const size_t rsDdaVmmMax =
      rcclDdaVmmThresholdCtxTab(archTable, ncclFuncReduceScatter, rsWinRegType, /*graphMode=*/false, comm->nRanks);
    const size_t rsDdaEntryMax = rcclDdaEntryThresholdTab(archTable, ncclFuncReduceScatter, comm->nRanks);
    if (!symEligible && rcclDdaEnabled(comm, totalBytes, rsDdaEntryMax, query, "RS")) {
      const bool ddaFabricArch   = IsArchMatch(comm->archName, "gfx1250");
      if (ddaFabricArch) {
        const size_t rsDdaLLMax    = rcclDdaLLThresholdTab(archTable, ncclFuncReduceScatter, comm->nRanks);
        const size_t rsDdaLL128Max = rcclDdaLL128ThresholdTab(archTable, ncclFuncReduceScatter, comm->nRanks);
        if (totalBytes <= rsDdaLLMax && rsDdaLLMax > 0 &&
            ncclReduceScatterDdaFabricLLEligible(comm, sendbuff, recvbuff, recvcount, datatype, op)) {
          decision->algo = RCCL_DDA_FABRIC_LL;
          decision->protocol = NCCL_PROTO_LL;
          decision->nMaxChannels = ncclReduceScatterDdaFabricLLBlocks(comm, recvcount, datatype);
          return rcclSelectDone("RS", query, decision);
        }
        if (rsDdaLL128Max > 0 && totalBytes <= rsDdaLL128Max &&
            ncclReduceScatterDdaFabricLL128Eligible(comm, sendbuff, recvbuff, recvcount, datatype, op)) {
          decision->algo = RCCL_DDA_FABRIC_LL128;
          decision->protocol = NCCL_PROTO_LL128;
          decision->nMaxChannels = ncclReduceScatterDdaFabricLL128Blocks(comm, recvcount, datatype);
          return rcclSelectDone("RS", query, decision);
        }
        // The entry gate now admits the widest tier, so VMM re-checks its own cap.
        // On gfx1250 SPX this tier runs only on rank-scaled comms (ddaVmmMaxPerRank[RS]); the
        // DPX table's ddaVmmMax total sits under the LL128 tier from 8 ranks; there VMM runs only if LL128 declines.
        if (rsDdaVmmMax != 0 && totalBytes <= rsDdaVmmMax &&
            ncclReduceScatterDdaFabricEligible(comm, sendbuff, recvbuff, recvcount, datatype, op)) {
          decision->algo = RCCL_DDA_FABRIC_VMM;
          return rcclSelectDone("RS", query, decision);
        }
      } else if (rsDdaVmmMax != 0 && totalBytes <= rsDdaVmmMax &&
                 ncclReduceScatterDdaIpcEligible(comm, sendbuff, recvbuff, recvcount, datatype, op)) {
        decision->algo = RCCL_DDA_IPC;
        return rcclSelectDone("RS", query, decision);
      }
    }

    if (!query && symEligible) INFO(NCCL_TUNING, "RS DDA disqualified: symk eligible");
    // (3) Hierarchical ReduceScatter (multi-node, sum only). Live dispatch requires
    // being outside a group; the reporting query always runs outside a group, so the
    // same gate reproduces rcclGetAlgoInfo's group-agnostic reporting.
    if (!symEligible && ncclGroupDepth == 0 && op == ncclSum && rcclUseHierarchicalReduceScatter(comm, totalBytes)) {
      decision->algo = RCCL_HIERARCHICAL_REDUCESCATTER;
      if (query) {
        int a, p, ch;
        NCCLCHECK(rcclHierarchicalAlgoInfo(comm, ncclFuncReduceScatter, recvcount, datatype, &a, &p, &ch));
        decision->protocol = p;
        decision->nMaxChannels = ch;
      }
      return rcclSelectDone("RS", query, decision);
    }

    // (4) Direct ReduceScatter (per-peer Send/Recv, native kernel finishes the reduce).
    // That reduce runs with PreOpSrcs=0 / postOp=false, an unscaled sum, so ncclAvg and
    // user-defined PreMulSum (op >= ncclNumOps) fall through to the ring kernel instead.
    size_t directMsgSize = totalBytes;
    if (!symEligible && ncclGroupDepth == 0 && op < ncclAvg && rcclUseReduceScatterDirect(comm, directMsgSize)) {
      decision->algo = RCCL_DIRECT_REDUCESCATTER;
      decision->protocol = NCCL_PROTO_SIMPLE;
      decision->nMaxChannels = comm->p2pnChannels;
      return rcclSelectDone("RS", query, decision);
    }

    // (5) CE ReduceScatter via enqueue when an earlier CE arm did not return
    // (e.g. symEligible skipped the eager arms, or the call is inside a group
    // with staging already allocated). Reuse ceReduceScatterEligible so this
    // arm keeps the same gates as rcclUseCeReduceScatter (nNodes==1,
    // symmetricSupport, recvcount, op incl. Avg+bf16, datatype, CTA ZERO)
    // instead of rebuilding a weaker subset. CE intentionally has priority
    // over symk when both are eligible; symk remains the fallback when CE is not.
    if (ceReduceScatterEligible && !hasSysmemSegment) {
      decision->algo = RCCL_CE_REGISTERED;
      decision->nMaxChannels = ncclCeLocalReduceBlocks(datatype, recvcount);
      return ncclSuccess;
    }

    // (6) Symmetric kernel. Live path dispatches symk via the downstream extraction.
    if (symEligible) {
      if (!query) {
        decision->algo = RCCL_SYMMETRIC;
        return rcclSelectDone("RS", query, decision);
      }
      int a, p, ch;
      if (rcclSymkQuery(comm, ncclFuncReduceScatter, recvcount, datatype, op, &a, &p, &ch,
                        ncclSymAligned16B(ncclFuncReduceScatter, comm->rank, sendbuff, recvbuff, rsSendWin,
                                          rsRecvWin, recvcount * ncclTypeSize(datatype)))) {
        decision->algo = a;
        decision->protocol = p;
        decision->nMaxChannels = ch;
        return rcclSelectDone("RS", query, decision);
      }
      // symk query failed — fall through to next candidate
    }
  }

  // Every other backend declined, so this would run the fp8 ring (or PAT). Opted in, it is summed in float instead;
  // NCCL_ALGO then only picks the algorithm of the flat path's float ReduceScatter (see collectives.cc).
  if (fp8Widen) {
    decision->algo = RCCL_FP8_WIDEN_REDUCESCATTER;
    return rcclSelectDone("RS", query, decision);
  }

  // (6) Standard ring/pat kernel. Only the query needs algo/proto/channels filled;
  // the live path recomputes these in taskAppend().
  return rcclRingFallback(comm, sendbuff, recvbuff, ncclFuncReduceScatter, recvcount, datatype, query, decision);
}

// gfx1250 fabric AllToAll: LL up to rcclDdaLLThreshold total bytes, then LL128 up to ddaLL128Max. Neither
// eligibility check reads the buffer pointers, so every rank picks the same kernel. Returns true if it
// set `decision`.
static bool rcclSelectAlltoAllFabric(struct ncclComm* comm, const rcclArchThresholds* table,
                                    const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                    bool query, struct rcclCollDecision* decision) {
  // Check mode / suspended / revoked comm: ncclAlltoAll_impl diverts to ncclEnqueueCheck, which
  // cannot run these paths. Decide as that path will.
  if (rcclCollectiveMustUseEnqueuePath(comm)) return false;
  const size_t perPeer = count * ncclTypeSize(datatype);
  const size_t totalBytes = perPeer * comm->nRanks;

  const size_t llMax = rcclDdaLLThresholdTab(table, ncclFuncAlltoAll, comm->nRanks);
  if (llMax > 0 && totalBytes <= llMax && ncclAllToAllDdaFabricLLEligible(comm, sendbuff, recvbuff, count, datatype)) {
    decision->algo = RCCL_DDA_FABRIC_LL;
    decision->protocol = NCCL_PROTO_LL;
    decision->nMaxChannels = ncclAllToAllDdaFabricLLBlocks(comm, count, datatype);
    return true;
  }

  const size_t ll128Max = rcclDdaLL128ThresholdTab(table, ncclFuncAlltoAll, comm->nRanks);
  if (ll128Max > 0 && totalBytes <= ll128Max &&
      ncclAllToAllDdaFabricLL128Eligible(comm, sendbuff, recvbuff, count, datatype)) {
    decision->algo = RCCL_DDA_FABRIC_LL128;
    decision->protocol = NCCL_PROTO_LL128;
    decision->nMaxChannels = ncclAllToAllDdaFabricLL128Blocks(comm, count, datatype);
    return true;
  }

  if (!query)
    INFO(NCCL_TUNING, "A2A fabric paths: none eligible (perPeer=%zu total=%zu)", perPeer, totalBytes);
  return false;
}

// Single source of truth for AlltoAll implementation selection. Runs the full
// priority chain (Pivot -> GDA -> DDA LL/LL128/VMM/IPC -> CE registered ->
// HierCE -> CE scratch -> Direct p2p) and returns the decision.
//   query=false : live dispatch path (ncclAlltoAll_impl). ceCapturing is probed
//                 from `stream`; graphCapturingHint is ignored.
//   query=true  : side-effect-free reporting for rcclGetCollImplInfo. The stream
//                 is not probed; graphCapturingHint supplies capture so CE is
//                 reported as skipped.
ncclResult_t rcclSelectAlltoAll(struct ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                ncclDataType_t datatype, cudaStream_t stream, bool query, bool graphCapturingHint,
                                struct rcclCollDecision* decision) {
  memset(decision, 0, sizeof(*decision));
  decision->algo = NCCL_ALGO_RING;
  decision->protocol = NCCL_PROTO_SIMPLE;
  decision->nMaxChannels = 0;

  const size_t typeSize = ncclTypeSize(datatype);
  const size_t rankOffset = count * typeSize;           // bytes per peer
  const size_t totalBytes = comm->nRanks * rankOffset;  // total message bytes

  // (1) Pivot: large, cache-line-aligned messages on pivot-enabled comms.
  const size_t rankAlign = rankOffset & ((~rankOffset) + 1);
  if (comm->topo->pivotA2AEnabled && comm->nChannels >= comm->topo->pivotA2ANumBiRings * 2 &&
      rankOffset >= 744 * 1024 && rankAlign != 4 && rcclParamAlltoAllPivotEnable()) {
    decision->algo = RCCL_A2A_PIVOT;
    // Pivot is a ring kernel over the collective channels, not p2p Send/Recv, so
    // ask the tuner the way the live path does: taskAppend() rewrites the task to
    // a per-peer byte count on ncclInt8 before getAlgoInfo() sees it. The kernel
    // is only specialized for RING/SIMPLE, so the protocol default stands.
    if (query) {
      struct ncclTaskColl task;
      memset(&task, 0, sizeof(task));
      task.func = ncclFuncAlltoAllPivot;
      task.sendbuff = sendbuff;
      task.recvbuff = recvbuff;
      task.count = rankOffset;
      task.datatype = ncclInt8;
      NCCLCHECK(getAlgoInfo(comm, &task, /*collNetSupport=*/0, /*nvlsSupport=*/0, /*numPipeOps=*/1));
      decision->nMaxChannels = rcclKernelPackedChannels(comm, ncclFuncAlltoAllPivot, rankOffset, ncclInt8,
                                                        decision->protocol, task.nMaxChannels);
    }
    return rcclSelectDone("A2A", query, decision);
  }

  // (2) GDA (RocSHMEM) path.
#ifdef ENABLE_ROCSHMEM
  {
    size_t msgSize = totalBytes;
    if (rcclUseAlltoAllGda(comm) && msgSize <= comm->rocshmemThreshold) {
      decision->algo = RCCL_A2A_GDA;
      decision->nMaxChannels = 1;  // getAlgoInfo() pins the GDA kernels to one channel
      return rcclSelectDone("A2A", query, decision);
    }
  }
#endif

  // GIN LSA/SDMA is checked before DDA so an eligible call takes this path even
  // below the DDA threshold (parity or better on small sizes).
#if defined(ENABLE_ROCSHMEM_GIN)
  if (ncclAllToAllGinSdmaEligible(comm, sendbuff, recvbuff, count, datatype)) {
    decision->algo = RCCL_A2A_GIN_SDMA;
    return rcclSelectDone("A2A", query, decision);
  }
#endif

  // Hoist window lookup for symSuppressedByMax (needed before DDA and CE gates).
  struct ncclDevrWindow* a2aSendWin = nullptr;
  struct ncclDevrWindow* a2aRecvWin = nullptr;
  ncclDevrFindWindow(comm, sendbuff, &a2aSendWin);
  ncclDevrFindWindow(comm, recvbuff, &a2aRecvWin);
  ncclSymRegType_t a2aWinRegType;
  NCCLCHECK(ncclGetSymRegType(a2aSendWin, a2aRecvWin, &a2aWinRegType));
  const rcclArchThresholds* const archTable = extAlgoArchTable(comm);
  // symMaxR2[A2A] withdraws symk above threshold so CE-registered can win.
  // a2aRecvRegistered dropped: isSymmetricKernelRequestedWin requires both windows
  // to carry NCCL_WIN_COLL_SYMMETRIC, so a2aSymkRequested=true implies recv registered.
  const bool a2aSymkRequested =
    isSymmetricKernelRequestedWin(comm, ncclFuncAlltoAll, (int)ncclDevSum, datatype, count, a2aSendWin, a2aRecvWin);
  const size_t a2aSymMaxR2 = rcclSymMaxR2CapTab(archTable, ncclFuncAlltoAll, /*graphMode=*/false);
  const bool a2aSymSuppressedBySize = a2aSymkRequested && totalBytes > a2aSymMaxR2;
  const bool a2aSymEligible = a2aSymkRequested && !a2aSymSuppressedBySize;
  if (!query && a2aSymkRequested && a2aSymSuppressedBySize)
    INFO(NCCL_TUNING, "A2A symk disqualified: totalBytes=%zu > a2aSymMaxR2=%zu", totalBytes, a2aSymMaxR2);

  // (3) gfx1250 fabric paths (rcclSelectAlltoAllFabric: LL, LL128).
  // In place, gfx1250 AllToAll takes no DDA fabric tier (LL, LL128 or VMM); it falls through to
  // Direct per-peer Send/Recv. The buffer-less query (rcclSymKGetInfo) passes null for both
  // buffers, which is unknown, not in place. Each rank decides from its own buffers, so all ranks
  // must agree on in place; mixing in place and out of place in one call is not supported.
  const bool a2aFabricArch = IsArchMatch(comm->archName, "gfx1250");
  const bool a2aFabricInPlace = a2aFabricArch && sendbuff != nullptr && sendbuff == recvbuff;
  if (!query && a2aFabricInPlace) INFO(NCCL_TUNING, "A2A DDA fabric disqualified: in place");
  if (!a2aSymEligible && a2aFabricArch && !a2aFabricInPlace &&
      rcclDdaEnabled(comm, totalBytes, totalBytes, query, "A2A fabric")) {
    if (rcclSelectAlltoAllFabric(comm, archTable, sendbuff, recvbuff, count, datatype, query, decision))
      return rcclSelectDone("A2A", query, decision);
  }

  // (3b) DDA VMM (gfx1250 fabric) / DDA IPC (other archs).
  // Symmetric-registered buffers defer to the symmetric kernel; DDA gated on !a2aSymEligible.
  const size_t a2aDdaMax    = rcclDdaVmmThresholdTab(archTable, ncclFuncAlltoAll, comm->nRanks);
  const size_t a2aDdaEntryMax = rcclDdaEntryThresholdTab(archTable, ncclFuncAlltoAll, comm->nRanks);
  if (!a2aSymEligible && rcclDdaEnabled(comm, totalBytes, a2aDdaEntryMax, query, "A2A")) {
    if (a2aFabricArch) {
      // The entry gate now admits the widest tier, so VMM re-checks its own cap.
      if (!a2aFabricInPlace && a2aDdaMax != 0 && totalBytes <= a2aDdaMax &&
          ncclAllToAllDdaFabricEligible(comm, sendbuff, recvbuff, count, datatype)) {
        decision->algo = RCCL_DDA_FABRIC_VMM;
        decision->nMaxChannels = ncclAllToAllDdaFabricBlocks(comm, count, datatype);
        return rcclSelectDone("A2A", query, decision);
      }
    } else if (a2aDdaMax != 0 && totalBytes <= a2aDdaMax &&
               ncclAllToAllDdaIpcEligible(comm, sendbuff, recvbuff, count, datatype)) {
      decision->algo = RCCL_DDA_IPC;
      decision->nMaxChannels = ncclAllToAllDdaIpcBlocks(comm, count, datatype);
      return rcclSelectDone("A2A", query, decision);
    }
  }

  if (!query && a2aSymEligible) INFO(NCCL_TUNING, "A2A DDA disqualified: symk eligible");
  // CE is graph-unsafe. Live probes the stream; reporting uses graphCapturingHint.
  // taskAppend honors this decision, so capture must be recorded here rather than
  // re-probed at enqueue.
  // Tick the latch on the live path so a capture containing only A2A (and no
  // AR) still sets graphModeSeen, preventing CE AR from firing on a later
  // eager AllReduce that shares this comm (ce_coll.h:93).
  bool ceCapturing;
  if (query) {
    ceCapturing = graphCapturingHint;
  } else {
    struct ncclCudaGraph ceGraph;
    NCCLCHECK(ncclCudaGetCapturingGraph(&ceGraph, stream, comm->config.graphUsageMode));
    ceCapturing = ncclCudaGraphValid(ceGraph);
    rcclCeAllReduceGraphLatchTick(comm, ceCapturing);
  }
  decision->ceCapturing = ceCapturing;

  // (4) CE registered: single-node, symmetric-registered buffers, CTA_POLICY_ZERO.
  // Live returns RCCL_CE_REGISTERED / RCCL_CE_SCRATCH and enqueues; taskAppend
  // dispatches from that algo (mirroring rcclSelectAllGather).
  // Hoisted above the ceCapturing gate so both Branch (4) and HierCE (5) see it;
  // ncclCeAvailable does not check sysmem segments itself (ce_coll.cc:301).
  const bool a2aHasSysmem = ncclDevrWindowHasSysmemSegment(a2aSendWin) ||
                             ncclDevrWindowHasSysmemSegment(a2aRecvWin);
  if (!ceCapturing) {
    // Probe real window registration on both paths so the reported decision and
    // the dispatched one cannot disagree. The lookups are null-safe, so the
    // buffer-less ABI (rcclSymKGetInfo) simply sees unregistered buffers.
    const size_t a2aCeRegMax = rcclCeRegMaxTab(archTable, ncclFuncAlltoAll);
    const size_t a2aCeRegMin = rcclCeRegMinTab(archTable, ncclFuncAlltoAll);
    const bool a2aCeRegWindow = rcclWindowFits(totalBytes, a2aCeRegMin, a2aCeRegMax);
    if (!a2aHasSysmem &&
        ((comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) || a2aCeRegWindow) &&
        ncclCeAvailable(comm, ncclFuncAlltoAll, ncclDevSum, datatype, a2aWinRegType, a2aSendWin, a2aRecvWin)) {
      decision->algo = RCCL_CE_REGISTERED;
      return rcclSelectDone("A2A", query, decision);
    }
    if (!query) INFO(NCCL_TUNING, "A2A CE-registered disqualified: CTAPolicy=%d hasSysmem=%d ceRegWindow=%d ceAvailable=%d",
         (int)comm->config.CTAPolicy, (int)a2aHasSysmem, (int)a2aCeRegWindow,
         (int)ncclCeAvailable(comm, ncclFuncAlltoAll, ncclDevSum, datatype, a2aWinRegType, a2aSendWin, a2aRecvWin));

    // (5) Hierarchical CE: multi-node, non-LSA-spanning.
    // Require CTA_POLICY_ZERO and no sysmem segment, and report it like the other
    // CE branches, matching the AllGather twin.
    if ((comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) && !a2aHasSysmem &&
        ncclHierCeAvailable(comm, ncclFuncAlltoAll, ncclDevSum, datatype, a2aWinRegType, a2aSendWin, a2aRecvWin)) {
      decision->algo = RCCL_CE_REGISTERED;  // reports as CE; hier dispatch in taskAppend
      return rcclSelectDone("A2A", query, decision);
    }

    // (6) CE scratch: unregistered buffers, RCCL_FORCE_CE, recv fits in DDA scratch.
    // Guard a2aWinRegType to reject registered recv windows (they must not be routed through
    // ddaScratch; that would clobber the user recv buffer).  Mirrors AllGather Branch #2 at
    // line ~1643 and the taskAppend funnel guard at enqueue.cc:3978.
    // CTAPolicy_ZERO bypasses the size window; RCCL_FORCE_CE=0 disables CE-scratch entirely.
    const size_t a2aCeNonRegMax = rcclCeNonRegMaxTab(archTable, ncclFuncAlltoAll);
    const size_t a2aCeNonRegMin = rcclCeNonRegMinTab(archTable, ncclFuncAlltoAll);
    const bool a2aCeNonRegWindow = rcclWindowFits(totalBytes, a2aCeNonRegMin, a2aCeNonRegMax);
    if (rcclForceCeScratchEnabled(comm) && !a2aHasSysmem &&
        comm->ddaScratch != nullptr && totalBytes <= comm->ddaScratchBytes &&
        ((comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) || a2aCeNonRegWindow) &&
        ncclCeScratchAvailable(comm, ncclFuncAlltoAll, ncclDevSum, datatype, a2aWinRegType)) {
      decision->algo = RCCL_CE_SCRATCH;
      return rcclSelectDone("A2A", query, decision);
    }
  }

  // (7) Direct (p2p) fallback. AllToAll has no collective kernel: taskAppend()
  // decomposes it into one Send and one Recv task per peer, which run Simple
  // over the p2p channels -- the same shape rcclSelectAllGather reports as
  // Direct, so it is named that way rather than Ring. The ring/tree tuning model
  // has no AllToAll entry, so querying it would only invent an algorithm this
  // collective never runs.
  rcclAlltoAllFallback(comm, decision);
  return rcclSelectDone("A2A", query, decision);
}

bool rcclUseReduceScatterDirect(struct ncclComm* comm, size_t& msgSize) {
  // Direct ReduceScatter is supported for MI350 (gfx950):
  // Only if PXN is enabled
  // - 2 nodes: enable for 128KiB .. 2MiB
  // - 4 nodes: enable up to 4MiB
  // - 8 and 16 nodes: enable up to 8MiB
  // rawTaskAppend does not lower useDirect, so under NCCL_ENQUEUE_REARCH_ENABLE nothing would stage tempBuff.
  if (ncclParamEnqueueRearchEnable()) return false;
  static int userDirectReduceScatterInput = rcclParamDirectReduceScatterDisable();
  if (userDirectReduceScatterInput != 0) {
    INFO(NCCL_INIT, "RCCL DIRECT REDUCE-SCATTER has been disabled by environment variable.");
    return false;
  }
  const bool archGfx950 = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950");
  if (!archGfx950) return false;

  // Check if PXN is disabled - Direct Reduce Scatter requires PXN to be enabled
  if (ncclPxnDisable(comm) != 0) {
    INFO(NCCL_INIT, "RCCL DIRECT REDUCE-SCATTER disabled due to PXN being disabled.");
    return false;
  }

  int64_t thresholdParam = rcclParamDirectReduceScatterThreshold();
  // enqueue.cc gives the device a direct limit of 0 for a negative threshold, so the kernel would run its
  // ring body on a plan built without proxy ops. Never select Direct then.
  if (thresholdParam < 0) {
    INFO(NCCL_INIT, "RCCL DIRECT REDUCE-SCATTER disabled: negative threshold %ld", (long)thresholdParam);
    return false;
  }
  // Set threshold to 8MiB hard limit
  // NOTE: If the DirectReduceScatterThreshold / hard-limit is increased, ensure TEMP_BUFF_SIZE (init.cc)
  // is increased accordingly -> TEMP_BUFF_SIZE >= 2 * (max enabled msgSize) for headroom.
  size_t threshold = std::min((size_t)thresholdParam, (size_t)8388608);
  INFO(NCCL_INIT, "RCCL DIRECT REDUCE-SCATTER threshold set to: %zu", threshold);

  if (msgSize > threshold) return false;
  // for 2 nodes, enable if msgSize is in 128KiB .. 2MiB range
  if (comm->nNodes == 2) return (msgSize >= (size_t)131072) && (msgSize <= (size_t)2097152);
  // for 4 nodes, enable if msgSize is up to 4MiB
  if (comm->nNodes == 4) return (msgSize <= (size_t)4194304);
  if (comm->nNodes == 8 || comm->nNodes == 16) return true;
  return false;
}

RCCL_PARAM(HierarchicalReduceScatter, "HIERARCHICAL_REDUCE_SCATTER", 0);

// Per rank, as for AllGather. 0 removes the floor.
RCCL_PARAM(HierarchicalReduceScatterMinBytesPerRank, "HIERARCHICAL_REDUCE_SCATTER_MIN_BYTES_PER_RANK", 16);

bool rcclUseHierarchicalReduceScatter(struct ncclComm* comm, size_t msgSize) {
  if (comm->nNodes < 8 || rcclParamHierarchicalReduceScatter() != 1 || !comm->hierarchicalCommsInitialized) {
    return false;
  }

  // msgSize is the total size.
  const int64_t minBytesPerRank = rcclParamHierarchicalReduceScatterMinBytesPerRank();
  if (minBytesPerRank > 0 && comm->nRanks > 0 && msgSize / (size_t)comm->nRanks < (size_t)minBytesPerRank) return false;

  size_t threshold = rcclHierarchicalTempBufferSize(comm->nNodes, /*allGather=*/false, /*reduceScatter=*/true);
  return threshold > 0 && msgSize <= threshold;
}

void rcclSetPxn(struct ncclComm* comm, int& rcclPxnDisable) {
  if (comm->pxnDisable != RCCL_VALUE_UNSET) {
    rcclPxnDisable = comm->pxnDisable;
    return;
  }
  const char* inputStr = getenv("NCCL_PXN_DISABLE");
  const bool archGfx942 = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942");
  const bool archGfx950 = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950");
  const bool archGfx1250 = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1250");
  comm->enableCustColl = (archGfx942 || archGfx950) && (inputStr && !atoi(inputStr));

  // gfx1250: keep PXN off unless NCCL_PXN_DISABLE explicitly asks for it.
  if (archGfx1250 && !inputStr) {
    INFO(NCCL_INIT, "RCCL PXN disabled by default on gfx1250");
    rcclPxnDisable = comm->pxnDisable = 1;
    return;
  }

  if ((!archGfx942 && !archGfx950) || inputStr) {
    rcclPxnDisable = comm->pxnDisable = RCCL_VALUE_INVALID;
    return;
  }
  const int ranksThreshold = (archGfx942) ? 64 : 32;
  int pxnDisable = (comm->nRanks >= ranksThreshold) ? 0 : 1;
  INFO(NCCL_INIT, "RCCL PXN set as %s (nRanks=%d threshold=%d)", !pxnDisable ? "enabled" : "disabled", comm->nRanks,
       ranksThreshold);
  comm->enableCustColl = !pxnDisable;
  rcclPxnDisable = comm->pxnDisable = pxnDisable;
}

void rcclSetP2pNetChunkSize(struct ncclComm* comm, int& rcclP2pNetChunkSize) {
  if (comm->p2pNetChunkSize != RCCL_VALUE_UNSET) {
    rcclP2pNetChunkSize = comm->p2pNetChunkSize;
    return;
  }
  const char* inputStr = getenv("NCCL_P2P_NET_CHUNKSIZE");
  const bool archGfx942 = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942");
  const bool archGfx950 = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950");
  if ((!archGfx942 && !archGfx950) || inputStr) {
    rcclP2pNetChunkSize = comm->p2pNetChunkSize = RCCL_VALUE_INVALID;
    return;
  }

  int p2pNetChunkSize = RCCL_VALUE_UNSET;
  if (archGfx942) p2pNetChunkSize = (comm->nRanks >= 64) ? (1 << 19) : (1 << 17);
  else if (archGfx950)
    p2pNetChunkSize = (comm->nRanks >= 32) ? (1 << 19) : (comm->nRanks >= 16 ? (1 << 18) : (1 << 17));
  else
    WARN("RCCL P2P attempt to set P2P net chunk size for unsupported arch: %s",
         comm->topo->nodes[GPU].nodes[0].gpu.gcn);
  INFO(NCCL_INIT, "RCCL P2P net chunk size default set to: %d (nRanks=%d)", p2pNetChunkSize, comm->nRanks);
  comm->p2pNetChunkSize = p2pNetChunkSize;
  rcclP2pNetChunkSize = p2pNetChunkSize;
}

// Usable means generated AND compiled for this arch; the Generated flag alone lets gfx1250-only unrolls trap.
enum ncclUnrollAvailability {
  ncclUnrollUsable,
  ncclUnrollNotGenerated,
  ncclUnrollWrongArch,
};

// Check arch first: an unroll pinned to another arch is usually also ungenerated, and the arch is the real cause.
static ncclUnrollAvailability unrollAvailability(int unroll, char const* archName) {
  char const* requiredArch = ncclDevFuncUnrollArch[unroll];
  if (requiredArch != nullptr && !IsArchMatch(archName, requiredArch)) return ncclUnrollWrongArch;
  if (!ncclDevFuncUnrollGenerated[unroll]) return ncclUnrollNotGenerated;
  return ncclUnrollUsable;
}

ncclResult_t rcclNetRegSegmentCount(struct ncclComm* comm, struct ncclReg* regRecord, int* numSegments) {
  if (regRecord->rcclNet.nSegments != 0) {
    *numSegments = regRecord->rcclNet.nSegments;
    return ncclSuccess;
  }
  // endAddr is page-rounded but hipMalloc reports its unrounded size; stop inside the last page.
  const size_t walkSize = regRecord->endAddr - regRecord->begAddr - comm->regCache.pageSize + 1;
  CUdeviceptr base = 0;
  size_t baseSize = 0;
  NCCLCHECK(ncclCuMemGetAddressRange((CUdeviceptr)regRecord->begAddr, walkSize, &base, &baseSize, numSegments));
  regRecord->rcclNet.nSegments = *numSegments;
  return ncclSuccess;
}

ncclResult_t rcclNetGraphRegSegmentCount(struct ncclComm* comm, struct ncclReg* regRecord, int* numSegments) {
  if (regRecord == NULL) return ncclSuccess;
  ncclResult_t ret = rcclNetRegSegmentCount(comm, regRecord, numSegments);
  if (ret != ncclSuccess || (*numSegments > 1 && !ncclParamMultiSegmentRegister())) {
    (void)ncclCommGraphDeregister(comm, regRecord);
  }
  return ret;
}

void rcclNetRegCommit(struct ncclComm* comm, struct ncclReg* regRecord, int numSegments) {
  // Reached only when every peer registered; a later-peer failure leaves allPeers unset.
  if (!regRecord->rcclNet.allPeers) {
    INFO(NCCL_REG, "rank %d - NET register regSize %ld numSegments %d", comm->rank,
         (long)(regRecord->endAddr - regRecord->begAddr), numSegments);
  }
  regRecord->rcclNet.allPeers = true;
}
#ifdef ENABLE_WARP_SPEED
void rcclSetWarpSpeedCUs(struct ncclComm* comm, int algo, int threadsPerBlock, int& rcclWarpSpeedChannels) {
  static int userChannelControlInput = RCCL_VALUE_UNSET;
  int warpsPerBlock = threadsPerBlock / comm->WarpSize;
  // only adjust channels for RING algorithm
  if (algo != NCCL_ALGO_RING) {
    return;
  }
  if (userChannelControlInput == RCCL_VALUE_UNSET) {
    const char* inputStr = getenv("NCCL_THREAD_THRESHOLDS");
    if (!inputStr) {
      inputStr = getenv("NCCL_MAX_NCHANNELS");
    }
    if (!inputStr) {
      inputStr = getenv("NCCL_MIN_NCHANNELS");
    }
    userChannelControlInput = !inputStr ? 0 : 1;
  }
  if (comm->topo->warpSpeedEnabled) {
    if (!userChannelControlInput) {
      if (rcclParamWarpSpeedCuCount() != 0) {
        rcclWarpSpeedChannels = rcclParamWarpSpeedCuCount() * warpsPerBlock;
        INFO(NCCL_INIT, "RCCL Warp CU count set to user defined %ld resulting in %d channels",
             (long)rcclParamWarpSpeedCuCount(), rcclWarpSpeedChannels);
        return;
      }
    }
    // reuse the existing channel tuning logic if possible
    rcclWarpSpeedChannels = std::min(MAXCHANNELS, rcclWarpSpeedChannels * warpsPerBlock);
    INFO(NCCL_INIT, "RCCL Warp Speed Channels set to %d. Warps per block is set to %d", rcclWarpSpeedChannels,
         warpsPerBlock);
  }
}

bool rcclWarpSpeedSupported(struct ncclComm* comm, struct ncclKernelPlan* plan,
                            struct ncclTaskColl* collHead, int nCollTasks) {
  if (!comm->topo->warpSpeedEnabled || plan->isSymColl) {
    return false;
  }

  // WarpSpeed is not supported currently for the following cases:
  // 1. if any work batch in the plan contains P2P work
  // 2. if the plan contains AllGatherV-fused work; that kernel
  //    does not implement WarpSpeed's warp-level channel distribution
  // 3. or any collective task is not using RING algorithm
  bool hasP2p = !ncclIntruQueueEmpty(&plan->p2pTaskQueue);
  bool hasBcast = !ncclIntruQueueEmpty(&plan->bcastTaskQueue);
  while (collHead != nullptr && nCollTasks != 0) {
    if (collHead->algorithm != NCCL_ALGO_RING || !collHead->useWarpSpeed) return false;
    collHead = collHead->next;
    if (nCollTasks > 0) nCollTasks--;
  }
  return !hasP2p && !hasBcast && nCollTasks <= 0;
}

bool rcclIsAboveWarpSpeedThreshold(struct ncclComm* comm, struct ncclTaskColl* info, size_t nBytes) {
  // single node, full subscription thresholds for AllGather and ReduceScatter
  if (info->func == ncclFuncAllReduce && nBytes >= rcclParamWarpSpeedARThreshold()) {
    return true;
  } else if (info->func == ncclFuncAllGather && nBytes >= rcclParamWarpSpeedAGThreshold()) {
    return true;
  } else if (info->func == ncclFuncReduceScatter && nBytes >= rcclParamWarpSpeedRSThreshold()) {
    return true;
  }
  INFO(NCCL_TUNING, "RCCL WarpSpeed not enabled for %s at %zu bytes as it below the warpSpeed threshold",
       ncclFuncToString(info->func), nBytes);
  return false;
}

bool rcclCanUseWarpSpeedAuto(struct ncclComm* comm, int nNodes) {
  return IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") && (nNodes == 1) &&
         (rcclParamWarpSpeedAutoMode() != 0) && comm->cuCount > 128; // Only use in SPX mode, 256 CU on gfx950
}

bool rcclWarpSpeedChannelCountSupported(struct ncclComm* comm) {
  return comm->nChannels <= (MAXCHANNELS) / 2;
}

ncclResult_t validChannelsForWarpSpeed(struct ncclComm* comm, struct ncclTaskColl* info) {
  if (info->useWarpSpeed && !rcclWarpSpeedChannelCountSupported(comm)) {
    WARN("WarpSpeed does not support more than %d channels. Current number of channels is %d. To avoid hang, run with "
         "RCCL_WARP_SPEED_AUTO=0",
         MAXCHANNELS / 2, comm->nChannels);
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

// Switch to a preferred unroll only if usable here; keeping the validated one beats trapping on an empty table.
static void rcclPreferUnrollFactor(struct ncclComm* comm, int unroll) {
  if (unrollAvailability(unroll, comm->archName) != ncclUnrollUsable) {
    INFO(NCCL_TUNING, "Keeping RCCL unroll factor %d: preferred %d is not usable on arch %s",
         (1 << comm->unroll), (1 << unroll), comm->archName);
    return;
  }
  comm->unroll = unroll;
}

ncclResult_t rcclSetWarpSpeedAuto(struct ncclComm* comm, struct ncclTaskColl* info, size_t nBytes) {
  info->useWarpSpeed = false;
  static bool unrollFactorSet = getenv("RCCL_UNROLL_FACTOR") != nullptr;
  if (!comm->topo->warpSpeedEnabled) return ncclSuccess;
  commSetUnrollFactor(comm); // TODO: reset unroll factor per task rather than per comm
  if (!rcclCollSupportsRing(info->func)) return ncclSuccess;
  if (rcclParamWarpSpeedForceEnable() > 0) { // Manual performance mode
    if (info->algorithm != NCCL_ALGO_RING) {
      INFO(NCCL_TUNING,
           "Overriding %s algorithm with RING for nccl%s at %zu bytes as WarpSpeed is requested and only supports RING",
           ncclAlgoToString(info->algorithm), ncclFuncToString(info->func), nBytes);
      info->algorithm = NCCL_ALGO_RING; // Force Ring when WarpSpeed is enabled in manual mode as it only supports Ring
    }
    // TODO: Remove unroll update when all collectives are optimized
    if (!unrollFactorSet) rcclPreferUnrollFactor(comm, NCCL_UNROLL_2);
    info->useWarpSpeed = true;
  } else if (rcclCanUseWarpSpeedAuto(comm, comm->nNodes)) { // Auto performance mode
    // No early return based on the algorithm at the start of the function
    // to allow unroll factor to be reverted to default.
    // This can be changed once per-task unroll factor setting is implemented.
    if (info->algorithm != NCCL_ALGO_RING) {
      return ncclSuccess; // If Ring is not selected, assume it is suboptimal and return
    }
    if (info->func == ncclFuncAllReduce || info->func == ncclFuncAllGather || info->func == ncclFuncReduceScatter) {
      // allReduce now benefits from unroll factor of 2 in all modes due to changing its slicing strategy
      // TODO: Remove unroll update when all collectives are optimized
      if (!unrollFactorSet) rcclPreferUnrollFactor(comm, NCCL_UNROLL_2);
    }
    if (rcclIsAboveWarpSpeedThreshold(comm, info, nBytes)) {
      // Skip WarpSpeed when the comm exceeds its channel limit (e.g. RCCL_ENABLE_INTRANET=1 drives
      // nChannels to MAXCHANNELS) instead of failing. Force-enable still errors below.
      if (!rcclWarpSpeedChannelCountSupported(comm)) {
        if (comm->rank == 0)
          INFO(NCCL_TUNING, "RCCL WarpSpeed auto-disabled: %d channels exceeds max %d supported", comm->nChannels,
               MAXCHANNELS / 2);
      } else {
        info->nWarps = 4;
        info->useWarpSpeed = true;
      }
    }
  }
  NCCLCHECK(validChannelsForWarpSpeed(comm, info));
  return ncclSuccess;
}

int rcclGetMaxWarpsPerBlock(struct ncclComm* comm) {
  int warpsPerBlock;
  if (comm->nNodes == 1) {
    warpsPerBlock = RCCL_SINGLE_NODE_MAX_NTHREADS /
                    comm->WarpSize; // For single node, we use half the number of threads for perf reasons.
  } else {
    warpsPerBlock = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") ?
                      RCCL_GFX950_MAX_NTHREADS / comm->WarpSize :
                      RCCL_DEFAULT_MAX_NTHREADS / comm->WarpSize;
  }
  return warpsPerBlock;
}

// Compute the bandwidth channel count (nc) when WarpSpeed is enabled, scaling the
// base channel count by the per-block warp multiplier.
int rcclWarpSpeedComputeNChannels(struct ncclComm* comm, int nc, int channelMultiplier, int maxChannels,
                                  int adjustedMaxNchannels, bool userUpdatedMaxChannels) {
  const bool singleNode = comm->nNodes == 1;
  const bool isGfx950 = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950");
  int maxNchannels;
  // If user didn't override, use requested channels; otherwise keep capped max.
  if (!userUpdatedMaxChannels) {
    maxNchannels = nc * comm->nChannels * channelMultiplier;
    nc = singleNode ? maxNchannels : std::min(maxNchannels, maxChannels);
  } else {
    nc = maxNchannels = std::min(adjustedMaxNchannels * channelMultiplier, MAXCHANNELS);
  }

  if (!userUpdatedMaxChannels && isGfx950 && singleNode && comm->nRanks == 8) {
    // For gfx950 single-node, use half the channels since they are doubled on a single node
    // Remove when all collectives have been optimized
    nc /= 2;
  }
  INFO(NCCL_TUNING, "WarpSpeed enabled: warpSpeedChannelMultiplier %d, maxNchannels %d, nc %d", channelMultiplier,
       maxNchannels, nc);
  return nc;
}

// Adjust the per-collective channel count (nc) for WarpSpeed during algo/channel
// tuning. No-op when WarpSpeed is disabled.
int rcclWarpSpeedAdjustChannels(struct ncclComm* comm, struct ncclTaskColl* info, int nc) {
  if (comm->topo->warpSpeedEnabled) {
    nc /= comm->warpSpeedChannelMultiplier;
    // Temporary check as we reduce CU usage for all collectives
    // TODO: Remove this condition after optimizing all collectives
    if (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") && comm->nNodes == 1 && comm->nRanks == 8 &&
        info->func != ncclFuncAllReduce && info->func != ncclFuncAllGather && info->func != ncclFuncReduceScatter &&
        ncclMaxNchannels() == MAXCHANNELS) {  // undo the halving only where rcclWarpSpeedComputeNChannels did it
      nc *= 2;
    }
  }
  return nc;
}
#endif

void rcclGetMaxNthreads(struct ncclComm* comm, int maxNthreads[]) {
  if (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950")) {
    maxNthreads[NCCL_PROTO_SIMPLE] = maxNthreads[NCCL_PROTO_LL128] = RCCL_GFX950_MAX_NTHREADS;
  } else {
    maxNthreads[NCCL_PROTO_SIMPLE] = maxNthreads[NCCL_PROTO_LL128] = RCCL_DEFAULT_MAX_NTHREADS;
  }
  maxNthreads[NCCL_PROTO_LL] = RCCL_LL_MAX_NTHREADS;
}

void rcclOptThreadBlockSize(struct ncclComm* comm, struct ncclTaskColl* info, size_t nBytes, int& nThreads) {
  static int maxNthreads[NCCL_NUM_PROTOCOLS] = {0};
  if (maxNthreads[NCCL_PROTO_SIMPLE] == 0) rcclGetMaxNthreads(comm, maxNthreads);
  if (rcclParamThreadsPerBlock() != -1) {
    nThreads = rcclParamThreadsPerBlock();
    if (nThreads % comm->WarpSize != 0) {
      nThreads = ((nThreads / comm->WarpSize) + 1) * comm->WarpSize;
      INFO(NCCL_INIT, "RCCL Threads per block adjusted to %d to be multiple of warp size %d", nThreads, comm->WarpSize);
    }
    if (nThreads > maxNthreads[NCCL_PROTO_SIMPLE]) {
      nThreads = maxNthreads[NCCL_PROTO_SIMPLE];
      INFO(NCCL_INIT, "RCCL Threads per block reduced to %d to match max threads", nThreads);
    } else if (nThreads < 3 * comm->WarpSize) {
      nThreads = 3 * comm->WarpSize; // min requirement for tree
      INFO(NCCL_INIT, "RCCL Threads per block increased to %d to be at least one warp", nThreads);
    }
    return;
  }
  // gfx1250 DPX: cap the block at 192. A lower NCCL_NTHREADS / NCCL_LL128_NTHREADS,
  // already in nThreads, still wins. PAT is excluded: its maxThreads entry is
  // unset on HIP, and the kernel's compute thread is NCCL_MAX_NTHREADS-1, so a
  // short block leaves the workers spinning. SPX stays on the 256 path below.
  // RCCL_THREADS_PER_BLOCK is handled above. Channel selection still uses maxThreads.
  if (info->algorithm != NCCL_ALGO_PAT && comm->archName && IsArchMatch(comm->archName, "gfx1250") &&
      comm->archThresholds != nullptr &&
      comm->archThresholds == rcclGetArchThresholds(comm->archName, RCCL_TUNING_PARTITION_DPX)) {
    nThreads = std::min(nThreads, RCCL_GFX1250_DEFAULT_NTHREADS);
    return;
  }
  if (info->algorithm == NCCL_ALGO_TREE) nThreads = maxNthreads[NCCL_PROTO_SIMPLE]; // Tree now uses all threads always.
  if (info->algorithm == NCCL_ALGO_PAT) nThreads = maxNthreads[NCCL_PROTO_SIMPLE];
  if (comm->nNodes == 1)
    nThreads = RCCL_SINGLE_NODE_MAX_NTHREADS; // For single node, we use half the number of threads for perf reasons.
  // The following should be already set correctly by getNthreads
  // but need to override the changes for TREE and PAT in the previous lines
  else if (info->protocol == NCCL_PROTO_LL) nThreads = maxNthreads[NCCL_PROTO_LL];
  // ReduceScatter small count optimization
  if (info->func == ncclFuncReduceScatter && divUp(nBytes, comm->nRanks) <= 524288)
    nThreads = maxNthreads[NCCL_PROTO_LL];
}

void rcclSetDefaultBuffSizes(struct ncclComm* comm, int defaultBuffSizes[]) {
  static int maxNthreads[NCCL_NUM_PROTOCOLS] = {0};
  if (maxNthreads[NCCL_PROTO_SIMPLE] == 0) rcclGetMaxNthreads(comm, maxNthreads);
  defaultBuffSizes[NCCL_PROTO_LL] =
    NCCL_LL_LINES_PER_THREAD * maxNthreads[NCCL_PROTO_LL] * NCCL_STEPS * sizeof(union ncclLLFifoLine);
  defaultBuffSizes[NCCL_PROTO_LL128] =
    rcclLL128ElemsPerThreadFromArch(comm->archName) * maxNthreads[NCCL_PROTO_LL128] * NCCL_STEPS * sizeof(uint64_t);
  defaultBuffSizes[NCCL_PROTO_SIMPLE] = (1 << 22); /* 4MiB */
}

ncclResult_t rcclFuncMaxSendRecvCount(ncclFunc_t func, int nRanks, size_t count, size_t& maxCount) {
  RCCL_STATIC_EXPOSE_CHECK();
  maxCount = ncclFuncMaxSendRecvCount(func, nRanks, count);
  return ncclSuccess;
}

ncclResult_t commSetUnrollFactor(struct ncclComm* comm) {
  if (rcclParamUnrollFactor() != -1) {
    comm->unroll = rcclParamUnrollFactor(); //-1 to map to 0 based indexing
    if (comm->unroll < NCCL_UNROLL_1 || comm->unroll >= NCCL_NUM_UNROLLS) {
      WARN("Invalid RCCL_UNROLL_FACTOR %d specified. Valid values are 0 to %d corresponding to unroll factors of 1, 2, "
           "4, 8, 16, and 32 respectively.",
           comm->unroll, NCCL_NUM_UNROLLS - 1);
      return ncclInvalidArgument;
    }
    switch (unrollAvailability(comm->unroll, comm->archName)) {
    case ncclUnrollNotGenerated:
      WARN("RCCL_UNROLL_FACTOR %d (unroll %d) was not generated by this build for arch %s; its device function "
           "table is empty and dispatching to it would crash. "
           "Rebuild with install.sh --all_unrolls (-DBUILD_ALL_UNROLLS=ON), or select one this build generated.",
           comm->unroll, (1 << comm->unroll), comm->archName);
      return ncclInvalidArgument;
    case ncclUnrollWrongArch:
      WARN("RCCL_UNROLL_FACTOR %d (unroll %d) is compiled for %s only, so its device function table is empty on "
           "arch %s and dispatching to it would crash. "
           "Select a different unroll factor.",
           comm->unroll, (1 << comm->unroll), ncclDevFuncUnrollArch[comm->unroll], comm->archName);
      return ncclInvalidArgument;
    case ncclUnrollUsable:
      break;
    }
    INFO(NCCL_INIT, "RCCL Unroll Factor (user set): %d", (1 << comm->unroll));
    return ncclSuccess;
  }
  if (IsArchMatch(comm->archName, "gfx950")) {
    if (comm->nNodes == 1) comm->unroll = NCCL_UNROLL_1;
    else comm->unroll = NCCL_UNROLL_2;
  } else if (IsArchMatch(comm->archName, "gfx908") || ((IsArchMatch(comm->archName, "gfx942") && comm->cuCount > 80)))
    comm->unroll = NCCL_UNROLL_2;
  else if (IsArchMatch(comm->archName, "gfx1250")) comm->unroll = NCCL_UNROLL_32;
  else comm->unroll = NCCL_UNROLL_4;

  // Fall back to the highest usable unroll if the default was not built or is pinned to another arch.
  if (unrollAvailability(comm->unroll, comm->archName) != ncclUnrollUsable) {
    int fallback = -1;
    for (int u = NCCL_NUM_UNROLLS - 1; u >= NCCL_UNROLL_1; u--) {
      if (unrollAvailability(u, comm->archName) == ncclUnrollUsable) {
        fallback = u;
        break;
      }
    }
    if (fallback < 0) {
      WARN("No unroll-factor device function tables are usable on arch %s.", comm->archName);
      return ncclInvalidUsage;
    }
    WARN("Default RCCL unroll factor %d is not usable on arch %s; falling back to %d. Set RCCL_UNROLL_FACTOR to "
         "override.",
         (1 << comm->unroll), comm->archName, (1 << fallback));
    comm->unroll = fallback;
  }

  INFO(NCCL_INIT, "RCCL Unroll Factor (pre-set): %d", (1 << comm->unroll));
  return ncclSuccess;
}

RCCL_PARAM(P2pChannelShiftSize, "P2P_SHIFT_SIZE", -1);
ncclResult_t rcclCommSetP2pShiftSize(struct ncclComm* comm) {
  int nP2pChannels = comm->p2pnChannels;
  int nChannelsLog2 = countOneBits(nP2pChannels - 1);
  int shiftSize = rcclParamP2pChannelShiftSize();

  // Use bit-reversal for default/invalid shiftSize (device uses shiftSize==-1 for that path).
  // A shift is only valid if it leaves a distinct channel for every part of a peer: the device
  // recovers the part from the channel id, masked with (nP2pChannels >> shiftSize) - 1.
  if (shiftSize < 0 || shiftSize >= nChannelsLog2 || (nP2pChannels >> shiftSize) < comm->p2pnChannelsPerPeer) {
    // The device reads the shift only past 2 nodes (ncclP2pChannelForPart).
    if (shiftSize >= 0 && shiftSize < nChannelsLog2 && comm->nNodes > 2) {
      INFO(NCCL_INIT, "RCCL_P2P_SHIFT_SIZE=%d leaves %d channels for %d parts per peer; using bit reversal",
           shiftSize, nP2pChannels >> shiftSize, comm->p2pnChannelsPerPeer);
    }
    comm->p2pChannelShiftSize = -1;
  } else {
    comm->p2pChannelShiftSize = shiftSize;
  }
  return ncclSuccess;
}

int getFirmwareVersion() {
  uint64_t fw_version = 0;
  ncclResult_t res = amd_smi_getFirmwareVersion(0, &fw_version);
  if (res != ncclSuccess) {
    return -1;
  }
  return fw_version;
}

bool validHsaScratchEnvSetting(const char* hsaScratchEnv, int hipRuntimeVersion, int firmwareVersion,
                               char const* archName) {
  bool hsaScratchEnvSet = (hsaScratchEnv && strcmp(hsaScratchEnv, "1") == 0);
  if (hsaScratchEnvSet) {
    return true;
  }
  if (IsArchMatch(archName, "gfx950")) {
    return (hipRuntimeVersion >= 60443484 && firmwareVersion >= 24);
  }
  if (IsArchMatch(archName, "gfx942")) {
    return (hipRuntimeVersion >= 60443484 && firmwareVersion >= 177);
  }
  return true;
}

// Should match get_arch_guard() in generate.py
bool rcclIsArchSupportedForFunc(struct ncclTaskColl* info, const char* archName) {
  bool supported = true;

  if (info->protocol == NCCL_PROTO_LL128) {
#if defined(ENABLE_LL128)
    if (info->acc)
      supported =
        (IsArchMatch(archName, "gfx942") || IsArchMatch(archName, "gfx950") || IsArchMatch(archName, "gfx1250"));
    else
      supported = (IsArchMatch(archName, "gfx942") || IsArchMatch(archName, "gfx950") ||
                   IsArchMatch(archName, "gfx90a") || IsArchMatch(archName, "gfx1250"));
#else
    supported = false;
#endif
  } else if (info->acc) {
    supported =
      (IsArchMatch(archName, "gfx942") || IsArchMatch(archName, "gfx950") || IsArchMatch(archName, "gfx1250"));
  }

  return supported;
}
