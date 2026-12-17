/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RCCL_ARCH_THRESHOLDS_H_
#define RCCL_ARCH_THRESHOLDS_H_

// Per-architecture DDA/CE/Ring dispatch threshold tables.
// Extracted from graph.h to isolate RCCL-specific dispatch logic from
// NVIDIA-originated graph infrastructure, reducing merge-conflict surface.

#include "nccl_common.h"  // ncclFunc_t, ncclFuncAlltoAll
#include <stddef.h>       // size_t, SIZE_MAX

// DDA arrays are indexed by ncclFunc_t through AlltoAll (ncclFuncAlltoAll == 8).
// All collectives compare total message bytes against the table values.
// 0 disables that tier for that collective. No parallel built-in defaults:
// an unset env var uses this table, and an arch with no table gets 0.
enum { RCCL_DDA_FUNC_COUNT = ncclFuncAlltoAll + 1 };

// One DDA IPC Simple launch rule: calls of up to maxBytes total bytes launch blocks x threads; blocks 0 keeps the
// default grid. A list ends at the first maxBytes of 0.
struct rcclDdaIpcGeomRule {
  size_t maxBytes;
  unsigned blocks;
  unsigned threads;
};
enum { RCCL_DDA_IPC_GEOM_RULES = 6 };

// One step of a symmetric kernel's block width: from minBytes up to the next step, blocks launch threads wide. Steps
// ascend in minBytes, and a list ends at the first threads of 0.
struct rcclSymkWidthStep {
  size_t minBytes;
  int threads;
};
enum { RCCL_SYMK_WIDTH_STEPS = 4 };

// One step of a symmetric collective's kernel pick: from minBytes up to the next step it runs LL (ll) or the
// load/store kernel at blocks CTAs, and the cost model picks where blocks is 0. Steps ascend in minBytes, and a list
// ends at the first minBytes of 0.
struct rcclSymkCtaStep {
  size_t minBytes;
  bool ll;
  int blocks;
};
enum { RCCL_SYMK_CTA_STEPS = 5 };

// Sentinel for symMaxR2/symMaxR2Graph: no upper-bound suppression (keep symk at all sizes).
// Use this instead of 0 in symMaxR2 arrays -- 0 in a DDA array means disabled, which is
// inconsistent with the no-suppression meaning needed for symMaxR2 unused/uncapped slots.
static constexpr size_t kThreshUnlimited = SIZE_MAX;

// Returns true when totalBytes falls within the [minBytes, maxBytes] window.
// maxBytes == 0 means disabled (returns false for any size).
// maxBytes == kThreshUnlimited (SIZE_MAX) means no upper bound.
// Warns once (via WARN) if minBytes > maxBytes with maxBytes != 0.
bool rcclWindowFits(size_t totalBytes, size_t minBytes, size_t maxBytes);

struct rcclArchThresholds {
  // DDA tier upper bounds, per collective.  gfx1250 uses fabric LL/LL128/VMM;
  // gfx942/gfx950 use ddaVmmMax as the DDA-IPC cap (LL/LL128 unused, stay 0).
  // All arrays are indexed by ncclFunc_t; 0 disables that tier for that coll.
  // All collectives compare total message bytes against the table values.
  size_t ddaLLMax[RCCL_DDA_FUNC_COUNT];     // DDA LL tier:    0 .. ddaLLMax[func]
  size_t ddaLL128Max[RCCL_DDA_FUNC_COUNT];  // DDA LL128 tier: ddaLLMax[func]+1 .. ddaLL128Max[func]
  size_t ddaVmmMax[RCCL_DDA_FUNC_COUNT];    // DDA VMM/IPC cap: ddaLL128Max[func]+1 .. ddaVmmMax[func]

  // R2 variant: DDA VMM cap when recv buffer is registered (winRegType !=
  // ncclSymSendNonregRecvNonreg). Selectors still require !symEligible (AR:
  // !symkRequested) before DDA; registered sum/avg windows never reach this
  // cap. It only shortens DDA when recv is registered and DDA is still
  // eligible (e.g. a non-sum RS). 0 means "use ddaVmmMax".
  size_t ddaVmmMaxR2[RCCL_DDA_FUNC_COUNT];

  // Graph-mode variant: DDA VMM cap to use when the comm is inside a graph
  // capture (graphCapturingHint=true).  CE AllReduce is blocked during graph
  // captures, so DDA can fill the full window that CE would normally absorb.
  // 0 means "use ddaVmmMax" (no graph-specific override).
  size_t ddaVmmMaxGraph[RCCL_DDA_FUNC_COUNT];

  // CE non-registered (scratch) window per collective, total bytes.
  // CE-Scratch fires when ceNonRegMin[func] <= totalBytes <= ceNonRegMax[func].
  // ceNonRegMin[func] = 0 means no lower bound (fires immediately above DDA exit).
  // ceNonRegMax[func] = 0 means CE-Scratch / CE 2-shot disabled for that collective.
  // AllReduce 2-shot: this is a selector cap only. ceARTmpBuf is sized from the
  // staging bytes (RCCL_CE_AR_STAGING_BYTES), not from this entry; messages
  // larger than a staging slot are pipelined.
  size_t ceNonRegMin[RCCL_DDA_FUNC_COUNT];
  size_t ceNonRegMax[RCCL_DDA_FUNC_COUNT];

  // CE registered-window lower bound per collective, total bytes.
  // CE-registered fires when ceRegMin[func] <= totalBytes <= ceRegMax[func].
  // 0 means no lower bound. Independent of ceNonRegMin (the non-registered / scratch path).
  size_t ceRegMin[RCCL_DDA_FUNC_COUNT];

  // CE registered-window upper bound per collective, total bytes.
  // For AllReduce: registered CE copies through user symmetric windows (tuning cap only).
  // For AllGather: upper bound for CE-registered (R=2).
  size_t ceRegMax[RCCL_DDA_FUNC_COUNT];

  // Symmetric kernel upper-bound per collective when recv buffer is registered (R2).
  // Above this size CE is faster than symk; setting this withdraws symk as the final
  // choice in rcclSelectAllReduce so CE-registered can win. It does not unblock the
  // CE 2-shot or DDA branches, which stay gated on whether symk was requested at all,
  // except on gfx1250, where a withdrawn symk hands some registered AllReduce to fabric DDA.
  // kThreshUnlimited means no suppression (symk may win at any size for that collective).
  // Unused collectives default to kThreshUnlimited.
  size_t symMaxR2[RCCL_DDA_FUNC_COUNT];
  // Graph-mode variant of symMaxR2 (graphCapturingHint / stream capture). CE is
  // graph-unsafe, so graph mode typically wants no suppression (keep symk).
  // kThreshUnlimited means no suppression, same convention as symMaxR2 -- not "inherit eager".
  size_t symMaxR2Graph[RCCL_DDA_FUNC_COUNT];
  // Symmetric kernel lower-bound per collective when recv buffer is registered (R2).
  // Below this size DDA is faster than symk; setting this suppresses symk so DDA
  // can win in that sub-range while symk still wins above it.
  // 0 means no suppression (symk may win at any size for that collective).
  size_t symMinR2[RCCL_DDA_FUNC_COUNT];
  // AllGather only. R2 sizes, total bytes, where symk runs if the cost model picks a TDM kernel,
  // whatever symMinR2 / symMaxR2 say. symTdmMaxR2Graph applies under graph capture. 0 = no window, and no
  // cross-tray AllGather rules.
  size_t symTdmMinR2[RCCL_DDA_FUNC_COUNT];
  size_t symTdmMaxR2[RCCL_DDA_FUNC_COUNT];
  size_t symTdmMaxR2Graph[RCCL_DDA_FUNC_COUNT];
  // Upper edge across UALink trays; it only lowers the window. 0 = no cap.
  size_t symTdmCrossTrayMaxR2[RCCL_DDA_FUNC_COUNT];
  // AllGather only, R2 total bytes. On a comm where the hierarchical LSA AllGather kernel can run,
  // these replace symMinR2 / symMaxR2 / symMaxR2Graph for AllGather. 0 = no hierarchical window.
  size_t agHierSymMinR2;
  size_t agHierSymMaxR2;
  // The same for the hierarchical AllReduce. MultiNode applies when nHosts > 1; 0 = same as arHierSymMinR2.
  size_t arHierSymMinR2;
  size_t arHierSymMinR2MultiNode;
  size_t arHierSymMaxR2;
  // AllReduce only, eager R2, in elements per rank: symk runs up to
  // max(symMaxR2[AllReduce], min(nRanks x this x the type size, arSymMaxR2MaxBytes)) on comms of at least
  // arSymMaxR2MinRanks ranks, since the symk / Ring crossover grows with the comm and follows the element count.
  // 0 = symMaxR2 alone. Graph capture keeps symMaxR2Graph, and RCCL_SYM_K_MAX_BYTES still wins over both.
  size_t arSymMaxR2PerRankElems;
  // Smallest comm the arSymMaxR2PerRankElems cap applies to; smaller comms keep symMaxR2. 0 = every comm.
  int arSymMaxR2MinRanks;
  // Ceiling on the arSymMaxR2PerRankElems cap. 0 = none.
  size_t arSymMaxR2MaxBytes;
  // Flat LSA symmetric kernels on gfx1250 in SPX and DPX (ncclSymkGfx1250Tuned); CPX and other archs ignore these.
  // Block widths of the LL and the load/store kernels per collective, in bus bytes for AllGather and ReduceScatter and
  // message bytes for AllReduce. Below the first step, or with no steps, blocks keep ncclSymkMaxThreads.
  rcclSymkWidthStep symkLLWidth[RCCL_DDA_FUNC_COUNT][RCCL_SYMK_WIDTH_STEPS];
  rcclSymkWidthStep symkVecWidth[RCCL_DDA_FUNC_COUNT][RCCL_SYMK_WIDTH_STEPS];
  // LL blocks wider than ncclSymkMaxThreads only on LSA teams of at most this many ranks, since the shared LL slot
  // buffer is sized for the ranks times the widest LL block. 0 = never.
  int symkLLWideMaxRanks;
  // On an unpartitioned GPU AllGather's LL gives way to the store kernel from this many bus bytes; partition mode
  // keeps its own order. 0 = never.
  size_t symkAgStoreMinBusBytes;
  // Most blocks the AllGather store kernel launches. 0 = ncclSymkMaxBlocks.
  int symkAgStoreMaxBlocks;
  // ReduceScatter's flat kernel and CTAs by bus bytes on an unpartitioned GPU; partition mode keeps its own order.
  // Below the first step the cost model picks. NCCL_SYM_CTAS turns the steps off, and a forced kernel wins.
  rcclSymkCtaStep symkRsCtas[RCCL_SYMK_CTA_STEPS];

  // Rank-scaled tier caps, bytes per rank. On a comm of at least
  // rankScaledMinRanks ranks, a non-zero entry replaces the matching
  // ddaLLMax / ddaLL128Max / ddaVmmMax total with nRanks * entry, clipped to
  // rankScaledMaxBytes (which must not exceed the largest total above: fabric
  // scratch is sized from the totals). Smaller comms, and entries of 0, keep the
  // totals. The RCCL_DDA_*_THRESHOLD env vars still win over both.
  size_t ddaLLMaxPerRank[RCCL_DDA_FUNC_COUNT];
  size_t ddaLL128MaxPerRank[RCCL_DDA_FUNC_COUNT];
  size_t ddaVmmMaxPerRank[RCCL_DDA_FUNC_COUNT];
  int rankScaledMinRanks;     // 0 = no rank scaling
  size_t rankScaledMaxBytes;

  // AllReduce only: on comms of at least ddaArVmmFirstMinRanks ranks, DDA VMM
  // takes unregistered messages in (ddaArVmmFirstMinBytes, nRanks *
  // ddaArVmmFirstMaxPerRank] ahead of the LL tier, provided the VMM path is
  // eligible. 0 ranks = off.
  int ddaArVmmFirstMinRanks;
  size_t ddaArVmmFirstMinBytes;
  size_t ddaArVmmFirstMaxPerRank;

  // AllReduce only: with the peer-parallel LL128 kernels (RCCL_DDA_LL128_AR_PEER_PARALLEL) the LL128 one-shot runs
  // to min(RCCL_DDA_LL128_ONESHOT_THRESHOLD's default, this / nRanks), since it moves (nRanks - 1) x the message per
  // rank. 0 = that default at every rank count.
  size_t ddaArLL128OneShotRankBytes;

  // AllReduce only: registered sum calls symkWithdrawn hands to DDA (rccl_wrap.cc). 0 turns that re-route off.
  size_t ddaArRegCaptureMinBytes;      // graph capture: DDA instead of Ring up to max(this, nRanks x the next)
  size_t ddaArRegCapturePerRankBytes;  // per-rank part of the capture bound
  size_t ddaArRegEagerMinShardBytes;   // eager: DDA LL128 instead of CE-registered from this per-rank shard
  size_t ddaArRegEagerMaxShardBytes;   // up to this per-rank shard

  // On comms of at most ddaNarrowMaxRanks ranks the DDA LL AllReduce one-shot launches ddaNarrowThreads-wide blocks
  // instead of 512. 0 threads = off.
  int ddaNarrowThreads;
  int ddaNarrowMaxRanks;

  // On comms of ddaLargeCommMinRanks to ddaLargeCommMaxRanks ranks (at least rankScaledMinRanks), a non-zero entry
  // replaces ddaLLMaxPerRank / ddaLL128MaxPerRank (still clipped to rankScaledMaxBytes), and the DDA LL AllReduce
  // one-shot tier runs to ddaLargeCommArLLOneShotMax when set; RCCL_DDA_LL_ONESHOT_THRESHOLD, when set, wins.
  // 0 ranks = off.
  int ddaLargeCommMinRanks;
  int ddaLargeCommMaxRanks;
  size_t ddaLargeCommLLMaxPerRank[RCCL_DDA_FUNC_COUNT];
  size_t ddaLargeCommLL128MaxPerRank[RCCL_DDA_FUNC_COUNT];
  size_t ddaLargeCommArLLOneShotMax;

  // DDA VMM (AllReduce / ReduceScatter) launches min(init block cap,
  // clamp(ddaVmmBlockBudget / nRanks, ddaVmmMinBlocks, ddaVmmMaxBlocks)) blocks
  // on comms of at least rankScaledMinRanks ranks. Budget 0 = the init block cap.
  int ddaVmmBlockBudget;
  int ddaVmmMinBlocks;
  int ddaVmmMaxBlocks;

  // DDA LL128 AllGather block size and block cap, each applied to totals inside its inclusive
  // byte window. 0 keeps 512 threads and the init block cap.
  int ddaAgLL128Threads;
  size_t ddaAgLL128ThreadsMinBytes;
  size_t ddaAgLL128ThreadsMaxBytes;
  int ddaAgLL128MaxBlocks;
  size_t ddaAgLL128MaxBlocksMinBytes;
  size_t ddaAgLL128MaxBlocksMaxBytes;

  // DDA LL128 AllToAll block size and block cap, as the AllGather pair above. 0 keeps 256 threads
  // and the init block cap.
  int ddaA2aLL128Threads;
  size_t ddaA2aLL128ThreadsMinBytes;
  size_t ddaA2aLL128ThreadsMaxBytes;
  int ddaA2aLL128MaxBlocks;
  size_t ddaA2aLL128MaxBlocksMinBytes;
  size_t ddaA2aLL128MaxBlocksMaxBytes;
  // DDA LL128 two-shot Broadcast: threads per block (0 = use kDdaLL128BcDefaultThreads).
  // The two-shot variant benefits from fewer threads (better occupancy at large messages).
  unsigned ddaLL128BcTwoShotThreads;

  // DDA LL128 ReduceScatter batched kernel block size at every size. 0 keeps 512 threads.
  int ddaRsLL128Threads;
  // DDA LL128 ReduceScatter takes its peer-parallel kernel while the shard is at most max(ddaRsLL128PeerMaxShard,
  // nRanks x ddaRsLL128PeerMaxShardPerRank) and the message at most ddaRsLL128PeerMaxBytes. Zeros keep batched.
  size_t ddaRsLL128PeerMaxShard;
  size_t ddaRsLL128PeerMaxShardPerRank;
  size_t ddaRsLL128PeerMaxBytes;
  // On comms of at least ddaRsLL128LargeCommMinRanks ranks an enabled DDA LL128 ReduceScatter tier runs to
  // ddaRsLL128LargeCommMaxBytes when that is above its rank-scaled cap. 0 leaves the tier cap alone.
  int ddaRsLL128LargeCommMinRanks;
  size_t ddaRsLL128LargeCommMaxBytes;
  // On comms of at least ddaRsLLLargeCommMinRanks ranks an enabled DDA LL ReduceScatter tier runs to
  // ddaRsLLLargeCommMaxBytes when that is above its cap. 0 leaves the tier cap alone.
  int ddaRsLLLargeCommMinRanks;
  size_t ddaRsLLLargeCommMaxBytes;

  // Ring / Tree crossovers that replace the tuning model's ranges on single-node
  // comms (nNodes == 1). Sizes are per rank as rcclGetSizePerRank() reports them
  // (AllReduce: the whole message, hence nRanks x the entry). 0 = keep the
  // model's range. The two AllReduce LL128 entries apply at any rank count, the
  // rest from rankScaledMinRanks ranks.
  size_t arRingLL128MaxPerRank;   // Ring AllReduce LL128 up to nRanks x this
  bool arTreeLL128Unlimited;      // Tree AllReduce keeps LL128 at every size
  size_t arTreeMaxPerRank;        // AllReduce runs Tree instead of Ring up to nRanks x this,
  size_t arTreeLLMaxPerRank;      // with LL up to nRanks x this and LL128 above
  size_t agRingLL128MaxPerRank;   // AllGather Ring LL128 up to this per rank
  size_t rsRingLL128MinPerRank;   // ReduceScatter Ring LL128 above this per rank,
  size_t rsRingLL128MaxPerRank;   // up to this (2- and 4-byte types)
  size_t rsRingLL128MaxPerRank1B; // or this (1-byte types)
  size_t rsRingSimpleCappedMaxPerRank;  // Ring Simple ReduceScatter above the LL128 band,
  int rsRingSimpleCappedChannels;       // up to this per rank, runs on at most this many channels

  // ReduceScatter on rank-scaled comms of at most rsSmallCommMaxRanks ranks: a non-zero entry replaces
  // rsRingLL128MaxPerRank (2- and 4-byte types). 0 ranks = off.
  int rsSmallCommMaxRanks;
  size_t rsSmallCommRingLL128MaxPerRank;

  // DDA ReduceScatter LL128 batched kernel from rankScaledMinRanks ranks: shards up to this per rank start at
  // 128-thread blocks, widening to ddaRsLL128Threads once the grid is full. 0 = ddaRsLL128Threads.
  size_t rsDdaLL128NarrowMaxPerRank;
  // Past that window the same kernel packs more slices per block, up to a 512-thread block's worth, while that adds
  // no pass through the slice loop. false = a slice a warp.
  bool rsDdaLL128PackSlices;

  // Multi-node (nNodes > 1) Ring LL128 ceilings, used when above the tuning model's. 0 = the model's range.
  // Single-node comms never read them.
  size_t agRingLL128MaxPerRankMultiNode;  // AllGather Ring LL128 up to this per rank
  size_t rsRingLL128MaxPerRankMultiNode;  // ReduceScatter Ring LL128 up to this per rank (all types)

  // Multi-node (nNodes > 1) AllReduce with 8 ranks per node runs Tree instead of Ring up to nRanks x this;
  // rcclUpdateCollectiveProtocol then picks the Tree protocol. 0 = keep the cost model's choice.
  size_t arTreeMaxPerRankMultiNode;

  // Force CE-Scratch for unregistered AllGather / AlltoAll / Gather / Scatter
  // whenever the receive fits ddaScratch, on top of the ceNonRegMin/Max window.
  // NCCL_CTA_POLICY_ZERO forces it on every arch (it is the one zero-CU path for
  // unregistered buffers). RCCL_FORCE_CE=0 turns it off everywhere. A null table forces it.
  bool forceCeScratch;

  // Broadcast Ring ceilings in total message bytes, not per rank, at any node
  // count. LL while 0 < nBytes <= bcRingLLMaxBytes; LL128 while that is
  // exceeded and nBytes <= bcRingLL128MaxBytes; Simple above that. 0 keeps the
  // tuning model's per-rank ranges. gfx1250 DPX sets both; other tables leave them 0.
  size_t bcRingLLMaxBytes;
  size_t bcRingLL128MaxBytes;

  // Single-node Broadcast Ring LL ceiling, in total bytes:
  //   min(bcSingleNodeRingLLBaseBytes x nChannels^(p / 2) x (nRanks - 1)^(q / 2), bcSingleNodeRingLLCapBytes),
  // p = bcSingleNodeRingLLChannelPowHalves, q = bcSingleNodeRingLLHopPowHalves, nChannels = comm->nChannels.
  // The LL / Simple crossover grows with the ring's channel count and hop count, at a rate that differs per arch,
  // up to a total size past which LL loses; the cap holds it there. Exponents are in halves (2 = linear,
  // 3 = power 1.5, 4 = square, never negative) so the odd half is one sqrt, which IEEE rounds the same on every rank.
  // When the protocol chosen so far is Ring Simple and 0 < nBytes <= the ceiling, the protocol becomes LL.
  // Base or cap 0 = tuning model. Fitted on 2 to 8 ranks (SPX, one rank per GPU, all-pairs XGMI, P2P on); other
  // comms keep the model.
  // Tables with bcRingLL128MaxBytes != 0 (gfx1250 DPX) use those ceilings instead.
  // NCCL_PROTO overrides the protocol for explicit LL or Simple measurement sweeps.
  size_t bcSingleNodeRingLLBaseBytes;
  unsigned int bcSingleNodeRingLLChannelPowHalves;
  unsigned int bcSingleNodeRingLLHopPowHalves;
  size_t bcSingleNodeRingLLCapBytes;

  // DDA IPC: in-kernel staged calls alternate between two scratch banks and skip the trailing barrier.
  // RCCL_DDA_IPC_BANKED_SCRATCH overrides it.
  bool ddaIpcBankedScratch;
  // DDA IPC Simple launch rules per collective, in ascending maxBytes; the first that covers the total bytes wins.
  rcclDdaIpcGeomRule ddaIpcGeom[RCCL_DDA_FUNC_COUNT][RCCL_DDA_IPC_GEOM_RULES];
  // DDA IPC AllReduce tree: largest message whose kernel copies sendbuff into scratch.
  // 0 always copies before the launch.
  size_t ddaArTreeKernelCopyMaxBytes;
};

// Compute-partition mode a gfx1250 comm is tuned for (RCCL_TUNING_PARTITION_MODE). It picks
// the table only; other archs have one table for every mode.
enum rcclTuningPartition {
  RCCL_TUNING_PARTITION_SPX = 0,
  RCCL_TUNING_PARTITION_DPX = 1,
};

// True when the rsSmallComm* entries apply to an nRanks comm.
inline bool rcclRsSmallComm(const rcclArchThresholds* t, int nRanks) {
  return t != nullptr && t->rsSmallCommMaxRanks > 0 && t->rankScaledMinRanks > 0 &&
         nRanks >= t->rankScaledMinRanks && nRanks <= t->rsSmallCommMaxRanks;
}

// True when the ddaLargeComm* entries apply to an nRanks comm.
inline bool rcclDdaLargeComm(const rcclArchThresholds* t, int nRanks) {
  return t != nullptr && t->ddaLargeCommMinRanks > 0 && t->rankScaledMinRanks > 0 &&
         nRanks >= t->rankScaledMinRanks && nRanks >= t->ddaLargeCommMinRanks && nRanks <= t->ddaLargeCommMaxRanks;
}

// Smallest AllReduce the hierarchical kernel takes over from the flat symmetric kernels, or 0 where the table
// has no such window.
inline size_t rcclArHierSymMinR2(const rcclArchThresholds* t, bool multiHost) {
  if (t == nullptr) return 0;
  return multiHost && t->arHierSymMinR2MultiNode != 0 ? t->arHierSymMinR2MultiNode : t->arHierSymMinR2;
}

// The block width a symkLLWidth / symkVecWidth list gives bytes, or fallback below its first step.
inline int rcclSymkWidthFor(const rcclSymkWidthStep (&steps)[RCCL_SYMK_WIDTH_STEPS], size_t bytes, int fallback) {
  int threads = fallback;
  for (const rcclSymkWidthStep& step : steps) {
    if (step.threads == 0 || bytes < step.minBytes) {
      break;
    }
    threads = step.threads;
  }
  return threads;
}

// The step of a symkRsCtas list that pins bytes, or null below its first step and where the cost model picks.
inline const rcclSymkCtaStep* rcclSymkCtaStepFor(const rcclSymkCtaStep (&steps)[RCCL_SYMK_CTA_STEPS], size_t bytes) {
  const rcclSymkCtaStep* pin = nullptr;
  for (const rcclSymkCtaStep& step : steps) {
    if (step.minBytes == 0 || bytes < step.minBytes) {
      break;
    }
    pin = &step;
  }
  return pin != nullptr && pin->blocks > 0 ? pin : nullptr;
}

// The ddaIpcGeom rule of func for totalBytes, or null when the default grid applies.
inline const rcclDdaIpcGeomRule* rcclDdaIpcGeomRuleFor(const rcclArchThresholds* t, ncclFunc_t func,
                                                       size_t totalBytes) {
  if (t == nullptr || func < 0 || func >= RCCL_DDA_FUNC_COUNT) {
    return nullptr;
  }
  for (const rcclDdaIpcGeomRule& rule : t->ddaIpcGeom[func]) {
    if (rule.maxBytes == 0) {
      break;
    }
    if (totalBytes <= rule.maxBytes) {
      return rule.blocks > 0 ? &rule : nullptr;
    }
  }
  return nullptr;
}

const rcclArchThresholds* rcclGetArchThresholds(const char* gcn,
                                                rcclTuningPartition partition = RCCL_TUNING_PARTITION_SPX);

#endif  // RCCL_ARCH_THRESHOLDS_H_
