/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the LL-protocol DDA fabric all-reduce.
 * All-reduce analogue of dda_all_gather_fabric_ll.cu; reuses the codepath-
 * agnostic ddaAllReduceFlatLL kernel from all_reduce_dda_ll.h.
 *
 * Carries both LL all-reduce tiers: the one-shot kernel above and the two-shot
 * kernel from all_reduce_dda_ll_twoshot.h, which transports one shard per rank
 * instead of the whole message, plus the LL128 one-shot tier from
 * all_reduce_dda_ll128.h. They share a scratch layout and epoch counter, so
 * keeping the launchers in one translation unit also keeps the invariants that
 * tie them (the static_assert below) next to the code it constrains. LL128
 * LL128 one-shot and two-shot are gated by RCCL_DDA_LL128 (not RCCL_DDA_LL); the two protocols are independently controlled.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/all_reduce/dda_all_reduce.h"

#include "algorithms/dda/all_reduce/all_reduce_dda_ll.h"
#include "algorithms/dda/all_reduce/all_reduce_dda_ll_spread.h"
#include "algorithms/dda/all_reduce/all_reduce_dda_ll_twoshot.h"
#include "algorithms/dda/all_reduce/all_reduce_dda_ll128.h"
#include "algorithms/dda/all_reduce/all_reduce_dda_ll128_twoshot.h"
#include "algorithms/dda/all_reduce/all_reduce_dda_ll128_peerpar.h"
#include "archinfo.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h" // dda::common::kDdaMaxNranks
#include "param.h"
#include "rccl_common.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

RCCL_PARAM_DECLARE(DdaLL);
RCCL_PARAM_DECLARE(DdaLL128OneShotThreshold);
RCCL_PARAM_DECLARE(DdaLL128AsyncWire);
RCCL_PARAM_DECLARE(DdaLL128ArPeerParallel);
RCCL_PARAM_DECLARE(DdaLLArPeerParallel);

namespace {

using dda::common::ddaLLArSlotPkts;
using dda::common::ddaLLArTwoShotSlotPkts;

using dda::common::ddaBankSize;
using dda::common::ddaLL128ArSlotWords;
using dda::common::ddaLL128ArTwoShotSlotWords;
using dda::common::ddaLL128Slices;
using dda::common::kDdaLL128Warp;
using dda::common::kDdaLL128WireWordsPerSlice;

// Block width of each tier when uncapped. The LL one-shot runs ddaNarrowThreads instead when the arch table sets it;
// the spread two-shot keeps its own kDdaLLSpreadThreads.
constexpr unsigned kDdaArLLOneShotThreads = 512;
constexpr unsigned kDdaArLLTwoShotThreads = 1024;
constexpr unsigned kDdaArLL128Threads = 512;

static inline unsigned ddaArLLOneShotThreads(const ncclComm* comm) {
  const int narrow = rcclDdaFabricNarrowThreads(comm);
  return narrow > 0 ? (unsigned)narrow : kDdaArLLOneShotThreads;
}

// Single source of the LL and LL128 launch geometry: a 1-D grid over `units` of work, `unitThreads` threads each,
// in blocks of `threads`, capped low (LL serves small messages where latency, not occupancy, dominates). `cap` lowers
// the blocks and the threads (dda::common::ddaCapThreads); {0, 0} keeps the tier's.
static inline std::pair<dim3, dim3> ddaArFabricLLGrid(const ncclComm* comm, size_t units, unsigned threads,
                                                      unsigned unitThreads, rcclDdaLaunchCap cap) {
  threads = dda::common::ddaCapThreads(threads, cap.threads);
  const size_t nBlocksMax = dda::common::ddaCapBlocks((size_t)std::max(comm->ddaFabricMaxBlocks, 1), cap.blocks);
  const size_t unitsPerBlock = threads / unitThreads;
  const size_t blocks = std::min((units + unitsPerBlock - 1) / unitsPerBlock, nBlocksMax);
  return std::make_pair(dim3((unsigned)std::max<size_t>(blocks, 1)), dim3(threads));
}

// Per-tier geometry for `bytes` of message, shared by each launcher and the *Blocks reporters.
// LL one-shot: 8-byte packets of the whole message, one thread each.
static inline std::pair<dim3, dim3> ddaArLLOneShotGeom(const ncclComm* comm, size_t bytes, rcclDdaLaunchCap cap) {
  return ddaArFabricLLGrid(comm, bytes >> 3, ddaArLLOneShotThreads(comm), 1, cap);
}

// LL two-shot: 8-byte packets of one shard, one thread each.
static inline std::pair<dim3, dim3> ddaArLLTwoShotGeom(const ncclComm* comm, size_t bytes, rcclDdaLaunchCap cap) {
  return ddaArFabricLLGrid(comm, (bytes >> 3) / (size_t)std::max(comm->nRanks, 1), kDdaArLLTwoShotThreads, 1, cap);
}

static_assert(kDdaArLL128Threads <= (unsigned)dda::common::kDdaLL128ArPeerMaxThreads,
              "the peer-parallel LL128 kernels size their LDS for at most kDdaLL128ArPeerMaxThreads");

// Threads that carry one LL128 slice: a warp, or a group of up to one warp per rank when peer-parallel.
static inline unsigned ddaArLL128SliceThreads(const ncclComm* comm, bool peerPar, rcclDdaLaunchCap cap) {
  if (!peerPar) {
    return kDdaLL128Warp;
  }
  const unsigned warps = dda::common::ddaCapThreads(kDdaArLL128Threads, cap.threads) / kDdaLL128Warp;
  return (unsigned)dda::common::ddaLL128ArPeerWarps(comm->nRanks, (int)warps) * kDdaLL128Warp;
}

// Block width of an LL128 launch over `slices`. Peer-parallel blocks start at one warp group (one slice) each, so the
// slices spread over the most CUs and a barrier waits on one slice only; a block takes more groups, doubling up to
// kDdaArLL128Threads, only while the group-per-block grid would pass the block cap.
static inline unsigned ddaArLL128Threads(const ncclComm* comm, size_t slices, bool peerPar, rcclDdaLaunchCap cap) {
  if (!peerPar) {
    return kDdaArLL128Threads;
  }
  const unsigned maxThreads = dda::common::ddaCapThreads(kDdaArLL128Threads, cap.threads);
  const unsigned groupThreads = ddaArLL128SliceThreads(comm, peerPar, cap);
  const size_t nBlocksMax = dda::common::ddaCapBlocks((size_t)std::max(comm->ddaFabricMaxBlocks, 1), cap.blocks);
  unsigned threads = groupThreads;
  while (threads * 2 <= maxThreads) {
    const size_t groups = threads / groupThreads;
    if ((slices + groups - 1) / groups <= nBlocksMax) {
      break;
    }
    threads *= 2;
  }
  return threads;
}

static_assert(dda::common::kDdaLLSpreadMaxRanks >= dda::common::kDdaMaxNranks, "spread peer table too small");

// LL spread two-shot: 8-byte packets of the whole message, one thread each, in kDdaLLSpreadThreads-wide blocks.
static inline std::pair<dim3, dim3> ddaArLLSpreadGeom(const ncclComm* comm, size_t bytes, rcclDdaLaunchCap cap) {
  return ddaArFabricLLGrid(comm, bytes >> 3, dda::common::kDdaLLSpreadThreads, 1, cap);
}

// One-shot wire per block from which the spread two-shot's extra fabric hop costs less than the block's store backlog.
constexpr size_t kDdaLLSpreadMinBlockWireBytes = 96 * 1024;

// One-shot wire beyond the two-shot's, 2 (n - 1)(n - 2) / n x bytes, from which the GPU's egress favours the spread.
constexpr size_t kDdaLLSpreadMinSavedWireBytes = 4 * 1024 * 1024;

// Whether the spread two-shot beats the LL one-shot for a message of `bytes` on nRanks ranks. The block wire is that
// of the oneShotThreads-wide one-shot block the spread replaces.
static bool ddaLLArSpreadWins(size_t bytes, int nRanks, unsigned oneShotThreads) {
  const size_t n = (size_t)nRanks;
  const size_t nPk = bytes >> 3;
  const size_t blockPkts = std::min<size_t>(nPk, oneShotThreads);
  const size_t blockWire = blockPkts * sizeof(dda::common::LLPacket16) * (n - 1);
  const size_t savedWire = 2 * (n - 1) * (n - 2) * bytes / n;
  return blockWire >= kDdaLLSpreadMinBlockWireBytes || savedWire >= kDdaLLSpreadMinSavedWireBytes;
}

// LL one-shot messages that run as the spread two-shot on its grid of `threads`-wide blocks (ddaArLLSpreadGeom): the
// blocks are full width, a shard fits the two-shot slot and the spread wins.
static bool ddaLLArSpreadSelected(ncclComm* comm, size_t bytes, unsigned threads) {
  const int nRanks = comm->nRanks;
  if (nRanks < 2) {
    return false;
  }
  // The rule is tuned on full kDdaLLSpreadThreads blocks; a cap that narrows them keeps the one-shot.
  if (threads != (unsigned)dda::common::kDdaLLSpreadThreads) {
    return false;
  }
  if (dda::common::ddaLLSpreadShardPkts(bytes >> 3, nRanks) >
      ddaLLArTwoShotSlotPkts(ddaBankSize(comm->ddaScratchBytes), nRanks)) {
    return false;
  }
  return ddaLLArSpreadWins(bytes, nRanks, ddaArLLOneShotThreads(comm));
}

// Geometry of the LL one-shot tier, shared by its launcher and ncclAllReduceDdaFabricLLBlocks: the spread two-shot's
// when ddaLLArSpreadSelected picks it (*spread = true), else the one-shot's.
static std::pair<dim3, dim3> ddaArLLOneShotTierGeom(ncclComm* comm, size_t bytes, rcclDdaLaunchCap cap, bool* spread) {
  const auto spreadGeom = ddaArLLSpreadGeom(comm, bytes, cap);
  *spread = ddaLLArSpreadSelected(comm, bytes, spreadGeom.second.x);
  return *spread ? spreadGeom : ddaArLLOneShotGeom(comm, bytes, cap);
}

// The LL tier's own picks (ddaArLLOneShotTierPick) are tuned for gfx1250 wave32 and run on uncapped calls only.
static bool ddaArLLGfx1250Uncapped(const ncclComm* comm, rcclDdaLaunchCap cap) {
  return cap.blocks == 0 && cap.threads == 0 && comm->archName != nullptr && IsArchMatch(comm->archName, "gfx1250") &&
         comm->WarpSize == kDdaLL128Warp;
}

// The default CTA policy; EFFICIENCY and ZERO ask for fewer CUs.
static bool ddaArLLMoreCtasPolicy(const ncclComm* comm) {
  return (comm->config.CTAPolicy & (NCCL_CTA_POLICY_EFFICIENCY | NCCL_CTA_POLICY_ZERO)) == 0;
}

// Blocks the LL tier's own picks may use: comm->ddaFabricMaxBlocks, within the LL epoch cells.
static size_t ddaArLLPickMaxBlocks(const ncclComm* comm) {
  size_t blocks = (size_t)std::max(comm->ddaFabricMaxBlocks, 1);
  if (comm->ddaLLEpochLen > 0) {
    blocks = std::min(blocks, (size_t)comm->ddaLLEpochLen);
  }
  return blocks;
}

// Kernels of the LL one-shot tier: the rule's one-shot and spread, and the picks of ddaArLLOneShotTierPick.
enum class DdaArLLShot { kOneShot, kSpread, kPeerPar, kLL128PeerPar, kLL128PeerParTwoShot };

// An LL one-shot tier launch. teamBlocks are the blocks that fold; with `split` the sender columns follow them.
struct DdaArLLTierLaunch {
  DdaArLLShot shot;
  dim3 grid;
  dim3 block;
  int teamBlocks;
  bool split;
};

// Whether a pick's grid may replace the rule's launch: more blocks only under the default CTA policy. CTAPolicy is
// communicator config, the same on every rank, so every rank picks alike.
static bool ddaArLLPickGridOk(const ncclComm* comm, const dim3& grid, const DdaArLLTierLaunch& rule) {
  return ddaArLLMoreCtasPolicy(comm) || grid.x <= rule.grid.x;
}

// LL peer-parallel one-shot: messages up to two LL128 slices of data, where LL128 lines carry as much wire as LL.
constexpr size_t kDdaArLLPeerParMaxBytes = 2 * 1024;
// Wire of the LL one-shot's single block from which its threads' serial peer loops bound the call.
constexpr size_t kDdaArLLPeerParMinBlockWire = 32 * 1024;
// Its grid (ddaArLLPeerParGeom): a block per two peers plus one per kDdaArLLPeerParBlockWire of wire, raised so a block
// holds at most kDdaArLLPeerParBlockItems (peer, packet) items in one LDS pass. Where ddaArLLPickMaxBlocks cannot hold
// that, the rule's launch runs.
constexpr size_t kDdaArLLPeerParBlockWire = 64 * 1024;
constexpr size_t kDdaArLLPeerParBlockItems = 256;

// LL peer-parallel one-shot grid (ddaAllReduceFlatLLPeerPar): threads cover a block's items in whole granules.
static std::pair<dim3, dim3> ddaArLLPeerParGeom(const ncclComm* comm, size_t bytes) {
  constexpr size_t kGranule = dda::common::kDdaThreadGranule;
  const size_t peers = (size_t)std::max(comm->nRanks - 1, 1);
  const size_t pkts = std::max<size_t>(bytes >> 3, 1);
  const size_t wire = peers * sizeof(dda::common::LLPacket16) * pkts;
  size_t blocks = (peers + 1) / 2 + (wire + kDdaArLLPeerParBlockWire - 1) / kDdaArLLPeerParBlockWire;
  const size_t passPkts = dda::common::ddaLLSpreadPassPkts(comm->nRanks);
  blocks = std::max(blocks, (pkts + passPkts - 1) / passPkts);
  const size_t blockPkts = std::max<size_t>(kDdaArLLPeerParBlockItems / peers, 1);
  blocks = std::max(blocks, (pkts + blockPkts - 1) / blockPkts);
  blocks = std::max<size_t>(std::min({blocks, pkts, ddaArLLPickMaxBlocks(comm)}), 1);
  const size_t items = peers * ((pkts + blocks - 1) / blocks);
  const size_t threads = std::min<size_t>((items + kGranule - 1) / kGranule * kGranule, kDdaArLLOneShotThreads);
  return std::make_pair(dim3((unsigned)blocks), dim3((unsigned)threads));
}

static_assert(kDdaArLLOneShotThreads <= (unsigned)dda::common::kDdaLLSpreadThreads,
              "ddaArLLPeerParGeom blocks must fit ddaAllReduceFlatLLPeerPar's __launch_bounds__");

// LL128 peer-parallel kernels in the LL tier: fold rounds of a slice group, at most. Past it the poll rounds cost what
// the extra CUs save.
constexpr size_t kDdaArLL128PeerParMaxRankRounds = 2;
// One-shot egress, (nRanks - 1) x bytes, up to which the LL128 peer-parallel one-shot takes a message, and from which
// it replaces the rule's one-shot: there its 1920 B a 2 KiB line (LL: 8 B a 16 B line) pays for its sync.
constexpr size_t kDdaArLL128PeerParMaxEgress = 4 * 1024 * 1024;
constexpr size_t kDdaArLL128PeerParMinEgress = 832 * 1024;
// Shard (bytes / nRanks) from which the one-shot leaves the spread rule's messages to the spread, which does as well.
constexpr size_t kDdaArLL128PeerParMaxSpreadShard = 16 * 1024;
// Smallest shard the LL128 peer-parallel two-shot takes past kDdaArLL128PeerParMaxEgress; below it the spread wins.
constexpr size_t kDdaArLL128PeerParTwoShotMinShard = 128 * 1024;

// The LL128 tiers' kernel choice and grid (defined with their launchers below); the LL tier's LL128 picks reuse both.
static bool ddaArLL128PeerPar(const ncclComm* comm, size_t bytes, bool oneShot, rcclDdaLaunchCap cap);
static std::pair<dim3, dim3> ddaArLL128Geom(const ncclComm* comm, size_t bytes, bool oneShot, rcclDdaLaunchCap cap);

// The LL128 tiers' peer-parallel grid (ddaArLL128Geom) of an uncapped `bytes` one-shot or two-shot, within
// ddaArLLPickMaxBlocks; the kernels stride the rest.
static std::pair<dim3, dim3> ddaArLL128PeerParGeom(const ncclComm* comm, size_t bytes, bool oneShot) {
  auto geom = ddaArLL128Geom(comm, bytes, oneShot, {});
  geom.first.x = (unsigned)std::min<size_t>(geom.first.x, ddaArLLPickMaxBlocks(comm));
  return geom;
}

// LL128 peer-parallel one-shot launch: the split send where it fits ddaArLLPickMaxBlocks, a sender column per peer
// after the team blocks, each tall enough that a sender warp pushes at most one slice. In place and out of place alike.
static DdaArLLTierLaunch ddaArLL128PeerParOneShotLaunch(const ncclComm* comm, size_t bytes) {
  const size_t slices = ddaLL128Slices(bytes);
  const auto geom = ddaArLL128PeerParGeom(comm, bytes, /*oneShot=*/true);
  DdaArLLTierLaunch launch{DdaArLLShot::kLL128PeerPar, geom.first, geom.second, (int)geom.first.x, false};
  const size_t cols = (size_t)std::max(comm->nRanks - 1, 1);
  const size_t warps = std::max<size_t>(geom.second.x / kDdaLL128Warp, 1);
  const size_t height = std::max<size_t>((slices + warps - 1) / warps, 1);
  const size_t total = (size_t)geom.first.x + cols * height;
  if (total <= ddaArLLPickMaxBlocks(comm)) {
    launch.split = true;
    launch.grid.x = (unsigned)total;
  }
  return launch;
}

// The LL one-shot tier's launch of a `bytes` message: the rule's one-shot or spread (ddaArLLOneShotTierGeom), except
// where ddaArLLGfx1250Uncapped, which picks by bytes, one-shot wire, egress and fold rounds:
//  1. the LL peer-parallel one-shot up to kDdaArLLPeerParMaxBytes once the one-shot block's wire, (nRanks - 1) x 16 B x
//     packets, reaches kDdaArLLPeerParMinBlockWire, where its grid holds at most kDdaArLLPeerParBlockItems items a
//     block. RCCL_DDA_LL_AR_PEER_PARALLEL=0 keeps the rule's launch;
//  2. while the AllReduce LL128 tier is on, a slice group folds in at most kDdaArLL128PeerParMaxRankRounds rounds and
//     ddaArLL128PeerPar allows the peer-parallel kernel:
//     a. the LL128 peer-parallel one-shot up to kDdaArLL128PeerParMaxEgress, where the spread rule on full-width blocks
//        picks the spread on shards below kDdaArLL128PeerParMaxSpreadShard, or the rule runs the one-shot from
//        kDdaArLL128PeerParMinEgress; past one fold round only with the split send;
//     b. past that egress, the LL128 peer-parallel two-shot on whole 16 B shards of kDdaArLL128PeerParTwoShotMinShard;
//  3. else the rule's launch.
// Under the EFFICIENCY or ZERO CTA policy a pick runs only on at most the rule's blocks (ddaArLLPickGridOk).
// Every rank must take the same kernel family, as LL and LL128 slots and flags differ, so the pick keys only on
// comm-wide facts, never on this rank's buffers: in place takes the out-of-place launch, and any alignment launches.
// Every grid stays within ddaArLLPickMaxBlocks.
static DdaArLLTierLaunch ddaArLLOneShotTierPick(ncclComm* comm, size_t bytes, rcclDdaLaunchCap cap) {
  bool spread = false;
  const auto geom = ddaArLLOneShotTierGeom(comm, bytes, cap, &spread);
  const DdaArLLTierLaunch rule{spread ? DdaArLLShot::kSpread : DdaArLLShot::kOneShot, geom.first, geom.second,
                               (int)geom.first.x, false};
  if (!ddaArLLGfx1250Uncapped(comm, cap) || comm->nRanks < 2) {
    return rule;
  }
  const size_t peers = (size_t)comm->nRanks - 1;
  const size_t blockPkts = std::min<size_t>(bytes >> 3, kDdaArLLOneShotThreads);
  const size_t blockWire = peers * sizeof(dda::common::LLPacket16) * blockPkts;
  if (bytes <= kDdaArLLPeerParMaxBytes && blockWire >= kDdaArLLPeerParMinBlockWire) {
    if (rcclParamDdaLLArPeerParallel() == 0) {
      return rule;
    }
    const auto peerPar = ddaArLLPeerParGeom(comm, bytes);
    const size_t pkts = std::max<size_t>(bytes >> 3, 1);
    if (peers * ((pkts + peerPar.first.x - 1) / peerPar.first.x) <= kDdaArLLPeerParBlockItems &&
        ddaArLLPickGridOk(comm, peerPar.first, rule)) {
      return {DdaArLLShot::kPeerPar, peerPar.first, peerPar.second, (int)peerPar.first.x, false};
    }
  }
  const size_t n = (size_t)comm->nRanks;
  const size_t groupWarps = ddaArLL128SliceThreads(comm, /*peerPar=*/true, {}) / kDdaLL128Warp;
  if (rcclDdaLL128Threshold(comm, ncclFuncAllReduce) == 0 || bytes % 16 != 0 ||
      (n + groupWarps - 1) / groupWarps > kDdaArLL128PeerParMaxRankRounds || comm->ddaLLEpochDev == nullptr ||
      comm->ddaLLEpochLen < 1) {
    return rule;
  }
  const size_t bankSize = ddaBankSize(comm->ddaScratchBytes);
  const size_t egress = peers * bytes;
  const size_t shard = bytes / n;
  if (egress <= kDdaArLL128PeerParMaxEgress) {
    const bool narrowSpread = shard < kDdaArLL128PeerParMaxSpreadShard &&
                              ddaLLArSpreadWins(bytes, comm->nRanks, dda::common::kDdaLLSpreadThreads);
    const bool fits =
      ddaLL128Slices(bytes) * (size_t)kDdaLL128WireWordsPerSlice <= ddaLL128ArSlotWords(bankSize, comm->nRanks);
    if (!fits || !(narrowSpread || (!spread && egress >= kDdaArLL128PeerParMinEgress)) ||
        !ddaArLL128PeerPar(comm, bytes, /*oneShot=*/true, cap)) {
      return rule;
    }
    const DdaArLLTierLaunch launch = ddaArLL128PeerParOneShotLaunch(comm, bytes);
    if (!launch.split && n > groupWarps) {
      return rule;
    }
    if (!ddaArLLPickGridOk(comm, launch.grid, rule)) {
      return rule;
    }
    return launch;
  }
  if (bytes % n != 0 || shard % 16 != 0 || shard < kDdaArLL128PeerParTwoShotMinShard ||
      ddaLL128Slices(shard) * (size_t)kDdaLL128WireWordsPerSlice > ddaLL128ArTwoShotSlotWords(bankSize, comm->nRanks) ||
      !ddaArLL128PeerPar(comm, bytes, /*oneShot=*/false, cap)) {
    return rule;
  }
  const auto twoShot = ddaArLL128PeerParGeom(comm, bytes, /*oneShot=*/false);
  if (!ddaArLLPickGridOk(comm, twoShot.first, rule)) {
    return rule;
  }
  return {DdaArLLShot::kLL128PeerParTwoShot, twoShot.first, twoShot.second, (int)twoShot.first.x, false};
}

// The LDS-staged writers need gfx1250's async LDS stores (ASYNC_COPY_SUPPORTED) and one LL128 warp per wave.
static bool ddaArLL128StagedWireOk(const ncclComm* comm) {
  return comm->archName != nullptr && IsArchMatch(comm->archName, "gfx1250") && comm->WarpSize == kDdaLL128Warp;
}

// Calls pick(std::integral_constant<int, N>{}): NRANKS_CT 4/8 unroll the peer loops, 0 is the runtime fallback.
template <typename Pick>
static auto ddaArPickRanksCt(int nRanks, Pick pick) {
  switch (nRanks) {
  case 4:
    return pick(std::integral_constant<int, 4>{});
  case 8:
    return pick(std::integral_constant<int, 8>{});
  default:
    return pick(std::integral_constant<int, 0>{});
  }
}

// Signature of the LL128 one-shot and two-shot kernels.
template <typename T>
using DdaArLL128Kernel = void (*)(T* const*, T*, const T*, size_t, int, int, uint32_t*, int, size_t, size_t,
                                  dda::common::DdaKernelParams);

// Launches an LL128 pick of ddaArLLOneShotTierPick on the LL128 tiers' slots and the shared LL epoch, with a wire slice
// of LDS a warp. Buffers not both 16 B aligned take the kAligned=false instance (runtime ranks only, as such calls are
// rare), whose wire is the aligned instance's.
template <typename T>
static ncclResult_t ddaArLLTierLL128Launch(const DdaArLLTierLaunch& launch, const void* sendbuff, void* recvbuff,
                                           size_t count, ncclComm* comm, cudaStream_t stream) {
  const int nRanks = comm->nRanks;
  const size_t bytes = count * sizeof(T);
  const bool twoShot = launch.shot == DdaArLLShot::kLL128PeerParTwoShot;
  const size_t payload = twoShot ? bytes / (size_t)nRanks : bytes;
  const size_t slices = ddaLL128Slices(payload);
  const size_t bankSize = ddaBankSize(comm->ddaScratchBytes);
  const size_t lds = dda::common::ddaLL128ArPeerLdsBytes(launch.block.x);
  T** peers = reinterpret_cast<T**>(comm->ddaPeerPtrsDev);
  T* out = static_cast<T*>(recvbuff);
  const T* in = static_cast<const T*>(sendbuff);
  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const bool aligned16 =
    reinterpret_cast<uintptr_t>(sendbuff) % 16 == 0 && reinterpret_cast<uintptr_t>(recvbuff) % 16 == 0;
  INFO(NCCL_COLL,
       "DDA fabric AllReduce LL128 peer-parallel %s in the LL tier: nRanks=%d bytes=%zu slices=%zu grid=%u block=%u "
       "split=%d teamBlocks=%d lds=%zu aligned=%d",
       twoShot ? "two-shot" : "one-shot", nRanks, bytes, slices, launch.grid.x, launch.block.x, (int)launch.split,
       launch.teamBlocks, lds, (int)aligned16);
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  if (launch.split) {
    using SplitKernel = void (*)(T* const*, T*, const T*, size_t, int, int, uint32_t*, int, size_t, size_t,
                                 dda::common::DdaKernelParams, int);
    const SplitKernel kernel = !aligned16 ? &dda::common::ddaAllReduceFlatLL128PeerParSplitSend<T, 0, false>
                                          : ddaArPickRanksCt(nRanks, [](auto n) -> SplitKernel {
                                              constexpr int kN = decltype(n)::value;
                                              return &dda::common::ddaAllReduceFlatLL128PeerParSplitSend<T, kN>;
                                            });
    hipExtLaunchKernelGGL(kernel, launch.grid, launch.block, lds, stream, /*startEvent=*/nullptr, stopEvent,
                          /*flags=*/0, peers, out, in, payload, comm->rank, nRanks, comm->ddaLLEpochDev,
                          comm->ddaLLEpochLen, slices, bankSize, params, launch.teamBlocks);
  } else {
    const DdaArLL128Kernel<T> unaligned = twoShot ? &dda::common::ddaAllReduceTwoShotLL128PeerPar<T, 0, false>
                                                  : &dda::common::ddaAllReduceFlatLL128PeerPar<T, 0, false>;
    const DdaArLL128Kernel<T> kernel =
      !aligned16 ? unaligned : ddaArPickRanksCt(nRanks, [twoShot](auto n) -> DdaArLL128Kernel<T> {
        constexpr int kN = decltype(n)::value;
        return twoShot ? &dda::common::ddaAllReduceTwoShotLL128PeerPar<T, kN>
                       : &dda::common::ddaAllReduceFlatLL128PeerPar<T, kN>;
      });
    hipExtLaunchKernelGGL(kernel, launch.grid, launch.block, lds, stream, /*startEvent=*/nullptr, stopEvent,
                          /*flags=*/0, peers, out, in, payload, comm->rank, nRanks, comm->ddaLLEpochDev,
                          comm->ddaLLEpochLen, slices, bankSize, params);
  }
  CUDACHECK(cudaGetLastError());
  return ncclSuccess;
}

template <typename T>
static ncclResult_t ncclAllReduceDdaFabricLLTyped(const void* sendbuff, void* recvbuff, size_t count, ncclComm* comm,
                                                  cudaStream_t stream, rcclDdaLaunchCap cap) {
  const int nRanks = comm->nRanks;
  const size_t bytes = count * sizeof(T);
  const size_t nPk = bytes >> 3; // 8 payload bytes per packet (for logging)

  T** peers = reinterpret_cast<T**>(comm->ddaPeerPtrsDev);
  // Shared epoch counter (same as AG/RS) so bank = flag & 1 is consistent
  // across all LL operation types and cannot alias scratch banks.
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;
  const size_t bankSize = ddaBankSize(comm->ddaScratchBytes);

  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const DdaArLLTierLaunch launch = ddaArLLOneShotTierPick(comm, bytes, cap);
  if (launch.shot == DdaArLLShot::kLL128PeerPar || launch.shot == DdaArLLShot::kLL128PeerParTwoShot) {
    return ddaArLLTierLL128Launch<T>(launch, sendbuff, recvbuff, count, comm, stream);
  }
  const dim3 grid = launch.grid;
  const dim3 block = launch.block;
  if (launch.shot == DdaArLLShot::kPeerPar) {
    INFO(NCCL_COLL, "DDA fabric AllReduce LL peer-parallel one-shot: nRanks=%d bytes=%zu nPk=%zu grid=%u block=%u",
         nRanks, bytes, nPk, grid.x, block.x);
    const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
    hipExtLaunchKernelGGL((dda::common::ddaAllReduceFlatLLPeerPar<T>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff),
                          count, comm->rank, nRanks, epochDev, epochLen, bankSize, params);
    CUDACHECK(cudaGetLastError());
    return ncclSuccess;
  }
  if (launch.shot == DdaArLLShot::kSpread) {
    INFO(NCCL_COLL, "DDA fabric AllReduce LL spread two-shot: nRanks=%d bytes=%zu nPk=%zu grid=%u block=%u", nRanks,
         bytes, nPk, grid.x, block.x);
    const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
    switch (nRanks) {
    case 4:
      hipExtLaunchKernelGGL((dda::common::ddaAllReduceSpreadTwoShotLL<T, 4>), grid, block, 0, stream,
                            /*startEvent=*/nullptr, stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff),
                            static_cast<const T*>(sendbuff), count, comm->rank, nRanks, epochDev, epochLen, bankSize,
                            params);
      break;
    case 8:
      hipExtLaunchKernelGGL((dda::common::ddaAllReduceSpreadTwoShotLL<T, 8>), grid, block, 0, stream,
                            /*startEvent=*/nullptr, stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff),
                            static_cast<const T*>(sendbuff), count, comm->rank, nRanks, epochDev, epochLen, bankSize,
                            params);
      break;
    default:
      hipExtLaunchKernelGGL((dda::common::ddaAllReduceSpreadTwoShotLL<T, 0>), grid, block, 0, stream,
                            /*startEvent=*/nullptr, stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff),
                            static_cast<const T*>(sendbuff), count, comm->rank, nRanks, epochDev, epochLen, bankSize,
                            params);
      break;
    }
    CUDACHECK(cudaGetLastError());
    return ncclSuccess;
  }

  INFO(NCCL_COLL, "DDA fabric AllReduce LL: nRanks=%d bytes=%zu nPk=%zu grid=%u block=%u", nRanks, bytes, nPk, grid.x,
       block.x);

  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  // NRANKS_CT 4/8: unrolled reduce loop; 0: runtime fallback (up to
  // kDdaMaxNranks).
  switch (nRanks) {
  case 4:
    hipExtLaunchKernelGGL((dda::common::ddaAllReduceFlatLL<T, 4>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff),
                          count, comm->rank, nRanks, epochDev, epochLen, bankSize, params);
    break;
  case 8:
    hipExtLaunchKernelGGL((dda::common::ddaAllReduceFlatLL<T, 8>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff),
                          count, comm->rank, nRanks, epochDev, epochLen, bankSize, params);
    break;
  default:
    hipExtLaunchKernelGGL((dda::common::ddaAllReduceFlatLL<T, 0>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff),
                          count, comm->rank, nRanks, epochDev, epochLen, bankSize, params);
    break;
  }

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

// Smallest per-rank shard whose LL128 two-shot takes the staged writer: enough slices per warp to pay off.
constexpr size_t kDdaArLL128AsyncMinShardBytes = 2 * 1024 * 1024;

// Writer of an LL128 two-shot launch: staged from kDdaArLL128AsyncMinShardBytes where ddaArLL128StagedWireOk.
// Opt-in with RCCL_DDA_LL128_ASYNC_WIRE=1; at 0 (default) every launch takes the cooperative writer and no dynamic LDS.
static int ddaArLL128Wire(const ncclComm* comm, size_t bytes) {
  if (rcclParamDdaLL128AsyncWire() == 0) {
    return dda::common::kDdaLL128WireCoop;
  }
  const size_t shard = bytes / (size_t)std::max(comm->nRanks, 1);
  return ddaArLL128StagedWireOk(comm) && shard >= kDdaArLL128AsyncMinShardBytes ? dda::common::kDdaLL128WireAsync
                                                                                  : dda::common::kDdaLL128WireCoop;
}

// Dynamic LDS of an LL128 launch: the peer-parallel fold's slice per warp, or the staged writer's two windows per warp.
static size_t ddaArLL128SharedBytes(int wire, bool peerPar, unsigned threads) {
  if (peerPar) {
    return dda::common::ddaLL128ArPeerLdsBytes(threads);
  }
  return wire == dda::common::kDdaLL128WireCoop ? 0 : dda::common::ddaLL128StageBytes(threads);
}

// Whether `cap` bounds the launch: a call DDA takes over from another backend (rccl_wrap.cc).
static inline bool ddaArCapped(rcclDdaLaunchCap cap) {
  return cap.blocks != 0 || cap.threads != 0;
}

// Whether an LL128 launch takes the peer-parallel kernel: the one-shot always, the two-shot with the cooperative
// writer only (the staged writer keeps its kernel). A capped launch keeps the one-warp kernels, which the table bounds
// of the calls DDA takes over were measured with. The launchers and ncclAllReduceDdaFabricLL128Blocks all ask here.
static bool ddaArLL128PeerPar(const ncclComm* comm, size_t bytes, bool oneShot, rcclDdaLaunchCap cap) {
  return rcclParamDdaLL128ArPeerParallel() != 0 && !ddaArCapped(cap) &&
         (oneShot || ddaArLL128Wire(comm, bytes) == dda::common::kDdaLL128WireCoop);
}

// LL128 grid and block: slices of the whole message (one-shot) or of one shard (two-shot), in blocks sized for the
// kernel ddaArLL128PeerPar picks.
static std::pair<dim3, dim3> ddaArLL128Geom(const ncclComm* comm, size_t bytes, bool oneShot, rcclDdaLaunchCap cap) {
  const bool peerPar = ddaArLL128PeerPar(comm, bytes, oneShot, cap);
  const size_t slices = ddaLL128Slices(oneShot ? bytes : bytes / (size_t)std::max(comm->nRanks, 1));
  return ddaArFabricLLGrid(comm, slices, ddaArLL128Threads(comm, slices, peerPar, cap),
                           ddaArLL128SliceThreads(comm, peerPar, cap), cap);
}

template <typename T>
static DdaArLL128Kernel<T> ddaArLL128OneShotKernel(int nRanks) {
  return ddaArPickRanksCt(nRanks, [](auto n) -> DdaArLL128Kernel<T> {
    constexpr int kN = decltype(n)::value;
    return &dda::common::ddaAllReduceFlatLL128<T, kN>;
  });
}

template <typename T>
static DdaArLL128Kernel<T> ddaArLL128OneShotPeerParKernel(int nRanks) {
  return ddaArPickRanksCt(nRanks, [](auto n) -> DdaArLL128Kernel<T> {
    constexpr int kN = decltype(n)::value;
    return &dda::common::ddaAllReduceFlatLL128PeerPar<T, kN>;
  });
}

template <typename T>
static DdaArLL128Kernel<T> ddaArLL128TwoShotKernel(int nRanks, int wire, bool peerPar) {
  return ddaArPickRanksCt(nRanks, [wire, peerPar](auto n) -> DdaArLL128Kernel<T> {
    constexpr int kN = decltype(n)::value;
    if (peerPar) {
      return &dda::common::ddaAllReduceTwoShotLL128PeerPar<T, kN>;
    }
    return wire == dda::common::kDdaLL128WireAsync
             ? &dda::common::ddaAllReduceTwoShotLL128<T, kN, dda::common::kDdaLL128WireAsync>
             : &dda::common::ddaAllReduceTwoShotLL128<T, kN, dda::common::kDdaLL128WireCoop>;
  });
}

// One warp carries one slice, so the grid is sized in slices rather than in
// packets: blocks = ceil(slices / warpsPerBlock), capped by the grid budget. A
// message with more slices than the capped grid has warps just means each warp
// takes several passes through the slice loop.
template <typename T>
static ncclResult_t ncclAllReduceDdaFabricLL128OneShotTyped(const void* sendbuff, void* recvbuff, size_t count,
                                                            ncclComm* comm, cudaStream_t stream, rcclDdaLaunchCap cap) {
  const int nRanks = comm->nRanks;
  const size_t bytes = count * sizeof(T);
  const size_t slices = ddaLL128Slices(bytes);
  const size_t bankSize = ddaBankSize(comm->ddaScratchBytes);

  const bool peerPar = ddaArLL128PeerPar(comm, bytes, /*oneShot=*/true, cap);
  const auto geom = ddaArLL128Geom(comm, bytes, /*oneShot=*/true, cap);
  const dim3 grid = geom.first;
  const dim3 block = geom.second;

  T** peers = reinterpret_cast<T**>(comm->ddaPeerPtrsDev);
  // Same epoch counter and banks as the LL tiers. An LL128 poll needs both halves of a flag word to hold this call's
  // epoch, so it skips a line any earlier call left there, LL or LL128.
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;

  INFO(NCCL_COLL,
       "DDA fabric AllReduce LL128 one-shot: nRanks=%d bytes=%zu slices=%zu grid=%u block=%u peerPar=%d "
       "(bankSize=%zu)",
       nRanks, bytes, slices, grid.x, block.x, (int)peerPar, bankSize);

  const size_t lds = ddaArLL128SharedBytes(dda::common::kDdaLL128WireCoop, peerPar, block.x);
  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  const DdaArLL128Kernel<T> kernel =
    peerPar ? ddaArLL128OneShotPeerParKernel<T>(nRanks) : ddaArLL128OneShotKernel<T>(nRanks);
  hipExtLaunchKernelGGL(kernel, grid, block, lds, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0, peers,
                        static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff), bytes, comm->rank, nRanks,
                        epochDev, epochLen, slices, bankSize, params);

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

// The LL128 two-shot kernel transports one shard per rank, so the grid is sized
// on the shard's slices rather than the whole message's.
template <typename T>
static ncclResult_t ncclAllReduceDdaFabricLL128TwoShotTyped(const void* sendbuff, void* recvbuff, size_t count,
                                                            ncclComm* comm, cudaStream_t stream, rcclDdaLaunchCap cap) {
  const int nRanks = comm->nRanks;
  const size_t bytes = count * sizeof(T);
  const size_t shardBytes = bytes / (size_t)nRanks;
  const size_t slices = ddaLL128Slices(shardBytes);
  const size_t bankSize = ddaBankSize(comm->ddaScratchBytes);

  const int wire = ddaArLL128Wire(comm, bytes);
  const bool peerPar = ddaArLL128PeerPar(comm, bytes, /*oneShot=*/false, cap);
  const auto geom = ddaArLL128Geom(comm, bytes, /*oneShot=*/false, cap);
  const dim3 grid = geom.first;
  const dim3 block = geom.second;

  T** peers = reinterpret_cast<T**>(comm->ddaPeerPtrsDev);
  // Same epoch counter every other LL/LL128 tier uses.
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;

  const size_t lds = ddaArLL128SharedBytes(wire, peerPar, block.x);

  INFO(NCCL_COLL,
       "DDA fabric AllReduce LL128 two-shot: nRanks=%d bytes=%zu shardBytes=%zu slices=%zu grid=%u block=%u wire=%d "
       "lds=%zu peerPar=%d (bankSize=%zu)",
       nRanks, bytes, shardBytes, slices, grid.x, block.x, wire, lds, (int)peerPar, bankSize);

  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  hipExtLaunchKernelGGL(ddaArLL128TwoShotKernel<T>(nRanks, wire, peerPar), grid, block, lds, stream,
                        /*startEvent=*/nullptr, stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff),
                        static_cast<const T*>(sendbuff), shardBytes, comm->rank, nRanks, epochDev, epochLen, slices,
                        bankSize, params);

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

// Every phase of the two-shot kernel loops over one shard, with the peer fan-out
// inside it, so the grid covers count/nRanks packets rather than the whole
// message; sizing it on the message would only add blocks whose gtid starts past
// the loop bound.
template <typename T>
static ncclResult_t ncclAllReduceDdaFabricLLTwoShotTyped(const void* sendbuff, void* recvbuff, size_t count,
                                                         ncclComm* comm, cudaStream_t stream, rcclDdaLaunchCap cap) {
  const int nRanks = comm->nRanks;
  const size_t bytes = count * sizeof(T);
  const size_t nPk = (bytes >> 3 ) / (size_t)nRanks; // 8 payload bytes per packet

  const auto geom = ddaArLLTwoShotGeom(comm, bytes, cap);
  const dim3 grid = geom.first;
  const dim3 block = geom.second;

  T** peers = reinterpret_cast<T**>(comm->ddaPeerPtrsDev);
  // Same epoch counter and banks as the other LL and LL128 tiers. An LL poll reads words 1 and 3 of a line as its
  // flags: a line an earlier LL call left holds an older epoch there, but one an LL128 call left may hold payload,
  // so it passes only if both words happen to equal this call's epoch (data-dependent and rare).
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;
  const size_t bankSize = ddaBankSize(comm->ddaScratchBytes);

  INFO(NCCL_COLL, "DDA fabric AllReduce LL two-shot: nRanks=%d bytes=%zu nPk=%zu grid=%u block=%u", nRanks, bytes, nPk,
       grid.x, block.x);

  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  // NRANKS_CT 4/8: unrolled reduce loop; 0: runtime fallback (up to
  // kDdaMaxNranks).
  switch (nRanks) {
  case 4:
    hipExtLaunchKernelGGL((dda::common::ddaAllReduceTwoShotLL<T, 4>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff),
                          count, comm->rank, nRanks, epochDev, epochLen, bankSize, params);
    break;
  case 8:
    hipExtLaunchKernelGGL((dda::common::ddaAllReduceTwoShotLL<T, 8>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff),
                          count, comm->rank, nRanks, epochDev, epochLen, bankSize, params);
    break;
  default:
    hipExtLaunchKernelGGL((dda::common::ddaAllReduceTwoShotLL<T, 0>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff),
                          count, comm->rank, nRanks, epochDev, epochLen, bankSize, params);
    break;
  }

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

} // namespace

// Shape/resource eligibility for the one-shot variant, independent of whether
// the tier is switched on for this size.
bool ddaLLArOneShotEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                            ncclDataType_t datatype, ncclRedOp_t op) {
  (void)sendbuff;
  (void)recvbuff;
  if (count * ncclTypeSize(datatype) > rcclDdaLLOneShotThreshold(comm)) {
      return false;
  }

  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  // Fabric path: requires the fabric handler + scratch + peer table.
  if (comm->ddaFabricMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  if (comm->nRanks < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (count == 0) {
    return false;
  }
  if (op != ncclSum) {
    return false;
  }
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return false;
  }

  const size_t bytes = count * ncclTypeSize(datatype);

  if (bytes % 16 != 0) {
    return false;
  }
  // One packet carries 8B of payload, so the whole message has to fit the slot
  // the bank gives each rank. A bank too small for one packet per rank takes the
  // tier out entirely.
  if ((bytes >> 3) > ddaLLArSlotPkts(ddaBankSize(comm->ddaScratchBytes), comm->nRanks)) {
    return false;
  }

  return true;
}

// Shape/resource eligibility for the two-shot variant.
bool ddaLLArTwoShotEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                            ncclDataType_t datatype, ncclRedOp_t op) {
  (void)sendbuff;
  (void)recvbuff;
  if (count * ncclTypeSize(datatype) > rcclDdaLLTwoShotThreshold(comm)) {
      return false;
  }

  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  // Fabric path: requires the fabric handler + scratch + peer table.
  if (comm->ddaFabricMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  if (comm->nRanks < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (count == 0) {
    return false;
  }
  if (op != ncclSum) {
    return false;
  }
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return false;
  }

  const size_t bytes = count * ncclTypeSize(datatype);

  if (bytes % (size_t)comm->nRanks != 0) {
    return false;
  }

  const size_t bytesPerRank = bytes / (size_t)comm->nRanks;

  if (bytesPerRank % 16 != 0) {
    return false;
  }

  // A two-shot slot is half the one-shot's because a bank carries two staging
  // areas, so only the shard has to fit that halved slot.
  if ((bytesPerRank >> 3) > ddaLLArTwoShotSlotPkts(ddaBankSize(comm->ddaScratchBytes), comm->nRanks)) {
    return false;
  }

  return true;
}

// Shape/resource eligibility for the LL128 one-shot variant of a launch under `cap`.
static bool ddaLL128ArOneShotEligibleCapped(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                            ncclDataType_t datatype, ncclRedOp_t op, rcclDdaLaunchCap cap) {
  // Past the rank-scaled crossover the two-shot is faster, but only on a message it
  // splits into whole shards; anything else stays here up to the unscaled cap
  // rather than leaving DDA. A capped launch keeps the unscaled cap, as it keeps the
  // one-warp kernels (ddaArLL128PeerPar).
  const size_t msgBytes = count * ncclTypeSize(datatype);
  const size_t unscaledCap = (size_t)rcclParamDdaLL128OneShotThreshold();
  if (msgBytes > (ddaArCapped(cap) ? unscaledCap : rcclDdaLL128OneShotThreshold(comm)) &&
      (msgBytes > unscaledCap || ddaLL128ArTwoShotEligible(comm, sendbuff, recvbuff, count, datatype, op))) {
    return false;
  }

  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  if (comm->ddaFabricMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  if (comm->ddaLLEpochDev == nullptr || comm->ddaLLEpochLen < 1) {
    return false;
  }
  if (comm->nRanks < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (count == 0) {
    return false;
  }
  if (op != ncclSum) {
    return false;
  }
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return false;
  }

  const size_t bytes = count * ncclTypeSize(datatype);

  // The LL128 line format packs 16B-aligned data with no chunk straddling a
  // line, so a partial 16B chunk has nowhere to go, and the 16B wire accesses
  // need both user buffers aligned to match.
  if (bytes % 16 != 0) {
    return false;
  }
  if ((reinterpret_cast<uintptr_t>(sendbuff) % 16) != 0 || (reinterpret_cast<uintptr_t>(recvbuff) % 16) != 0) {
    return false;
  }
  // can the bank hold the data in the slot
  const size_t slotWords = ddaLL128ArSlotWords(ddaBankSize(comm->ddaScratchBytes), comm->nRanks);
  if (ddaLL128Slices(bytes) * (size_t)kDdaLL128WireWordsPerSlice > slotWords) {
    return false;
  }

  return true;
}

bool ddaLL128ArOneShotEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                               ncclDataType_t datatype, ncclRedOp_t op) {
  return ddaLL128ArOneShotEligibleCapped(comm, sendbuff, recvbuff, count, datatype, op, {});
}

// Shape/resource eligibility for the LL128 two-shot variant.
bool ddaLL128ArTwoShotEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                               ncclDataType_t datatype, ncclRedOp_t op) {
  if (count * ncclTypeSize(datatype) > rcclDdaLL128TwoShotThreshold(comm)) {
    return false;
  }

  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  if (comm->ddaFabricMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  if (comm->ddaLLEpochDev == nullptr || comm->ddaLLEpochLen < 1) {
    return false;
  }
  if (comm->nRanks < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (count == 0) {
    return false;
  }
  if (op != ncclSum) {
    return false;
  }
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return false;
  }

  const size_t bytes = count * ncclTypeSize(datatype);

  // Every rank owns exactly one shard, and the LL128 line format packs 16B-aligned
  // data with no chunk straddling a line, so the shard itself must be a whole
  // number of 16B chunks.
  if (bytes % (size_t)comm->nRanks != 0) {
    return false;
  }

  const size_t shardBytes = bytes / (size_t)comm->nRanks;

  if (shardBytes % 16 != 0) {
    return false;
  }
  if ((reinterpret_cast<uintptr_t>(sendbuff) % 16) != 0 || (reinterpret_cast<uintptr_t>(recvbuff) % 16) != 0) {
    return false;
  }

  // A two-shot slot is half the one-shot's because a bank carries two staging
  // areas, so the shard has to fit the slices that halved stride holds.
  const size_t slotWords = ddaLL128ArTwoShotSlotWords(ddaBankSize(comm->ddaScratchBytes), comm->nRanks);
  if (ddaLL128Slices(shardBytes) * (size_t)kDdaLL128WireWordsPerSlice > slotWords) {
    return false;
  }

  return true;
}

// Tier selection: enabled, within this tier's threshold, and shape-eligible.
// Tested cheapest-first, so a message that qualifies for several takes the
// earliest; a run hands sizes over to a later tier by lowering the earlier
// tier's threshold and raising the later one's.
// Inside the LL one-shot tier, ddaLLArSpreadSelected moves large-wire messages to the spread two-shot.
bool ncclAllReduceDdaFabricLLEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                      ncclDataType_t datatype, ncclRedOp_t op) {
  return ddaLLArOneShotEligible(comm, sendbuff, recvbuff, count, datatype, op) ||
         ddaLLArTwoShotEligible(comm, sendbuff, recvbuff, count, datatype, op);
}

bool ncclAllReduceDdaFabricLL128Eligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                         ncclDataType_t datatype, ncclRedOp_t op) {
  return ddaLL128ArOneShotEligible(comm, sendbuff, recvbuff, count, datatype, op) ||
         ddaLL128ArTwoShotEligible(comm, sendbuff, recvbuff, count, datatype, op);
}

ncclResult_t ncclAllReduceDdaFabricLL(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                      ncclRedOp_t op, ncclComm* comm, cudaStream_t stream, rcclDdaLaunchCap cap) {
  const size_t bytes = count * ncclTypeSize(datatype);

  if (ddaLLArOneShotEligible(comm, sendbuff, recvbuff, count, datatype, op)) {
    INFO(NCCL_COLL, "AllReduce: taking DDA fabric LL one-shot path: nRanks=%d nNodes=%d count=%zu datatype=%d bytes=%zu",
         comm->nRanks, comm->nNodes, count, (int)datatype, bytes);
    (void)op;
    switch (datatype) {
    case ncclFloat32:
      return ncclAllReduceDdaFabricLLTyped<float>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclFloat16:
      return ncclAllReduceDdaFabricLLTyped<half>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclBfloat16:
      return ncclAllReduceDdaFabricLLTyped<bf16>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclFloat8e4m3:
      return ncclAllReduceDdaFabricLLTyped<dda::common::fp8e4m3>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclFloat8e5m2:
      return ncclAllReduceDdaFabricLLTyped<dda::common::fp8e5m2>(sendbuff, recvbuff, count, comm, stream, cap);
    default:
      return ncclInvalidArgument;
    }
  }

  if (ddaLLArTwoShotEligible(comm, sendbuff, recvbuff, count, datatype, op)) {
    INFO(NCCL_COLL, "AllReduce: taking DDA fabric LL two-shot path: nRanks=%d nNodes=%d count=%zu datatype=%d bytes=%zu",
         comm->nRanks, comm->nNodes, count, (int)datatype, bytes);
    switch (datatype) {
    case ncclFloat32:
      return ncclAllReduceDdaFabricLLTwoShotTyped<float>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclFloat16:
      return ncclAllReduceDdaFabricLLTwoShotTyped<half>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclBfloat16:
      return ncclAllReduceDdaFabricLLTwoShotTyped<bf16>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclFloat8e4m3:
      return ncclAllReduceDdaFabricLLTwoShotTyped<dda::common::fp8e4m3>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclFloat8e5m2:
      return ncclAllReduceDdaFabricLLTwoShotTyped<dda::common::fp8e5m2>(sendbuff, recvbuff, count, comm, stream, cap);
    default:
      return ncclInvalidArgument;
    }
  }

  // Callers gate on ncclAllReduceDdaFabricLLEligible, which is the disjunction of
  // the two selectors above, so neither matching means the caller skipped it.
  WARN("ncclAllReduceDdaFabricLL called for a message no LL tier claims: count=%zu datatype=%d bytes=%zu", count,
       (int)datatype, bytes);
  return ncclInternalError;
}

ncclResult_t ncclAllReduceDdaFabricLL128(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                         ncclRedOp_t op, ncclComm* comm, cudaStream_t stream, rcclDdaLaunchCap cap) {
  const size_t bytes = count * ncclTypeSize(datatype);

  if (ddaLL128ArOneShotEligibleCapped(comm, sendbuff, recvbuff, count, datatype, op, cap)) {
    INFO(NCCL_COLL,
         "AllReduce: taking DDA fabric LL128 one-shot path: nRanks=%d nNodes=%d count=%zu datatype=%d bytes=%zu",
         comm->nRanks, comm->nNodes, count, (int)datatype, bytes);
    switch (datatype) {
    case ncclFloat32:
      return ncclAllReduceDdaFabricLL128OneShotTyped<float>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclFloat16:
      return ncclAllReduceDdaFabricLL128OneShotTyped<half>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclBfloat16:
      return ncclAllReduceDdaFabricLL128OneShotTyped<bf16>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclFloat8e4m3:
      return ncclAllReduceDdaFabricLL128OneShotTyped<dda::common::fp8e4m3>(sendbuff, recvbuff, count, comm, stream,
                                                                           cap);
    case ncclFloat8e5m2:
      return ncclAllReduceDdaFabricLL128OneShotTyped<dda::common::fp8e5m2>(sendbuff, recvbuff, count, comm, stream,
                                                                           cap);
    default:
      return ncclInvalidArgument;
    }
  }

  if (ddaLL128ArTwoShotEligible(comm, sendbuff, recvbuff, count, datatype, op)) {
    INFO(NCCL_COLL,
         "AllReduce: taking DDA fabric LL128 two-shot path: nRanks=%d nNodes=%d count=%zu datatype=%d bytes=%zu",
         comm->nRanks, comm->nNodes, count, (int)datatype, bytes);
    switch (datatype) {
    case ncclFloat32:
      return ncclAllReduceDdaFabricLL128TwoShotTyped<float>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclFloat16:
      return ncclAllReduceDdaFabricLL128TwoShotTyped<half>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclBfloat16:
      return ncclAllReduceDdaFabricLL128TwoShotTyped<bf16>(sendbuff, recvbuff, count, comm, stream, cap);
    case ncclFloat8e4m3:
      return ncclAllReduceDdaFabricLL128TwoShotTyped<dda::common::fp8e4m3>(sendbuff, recvbuff, count, comm, stream,
                                                                           cap);
    case ncclFloat8e5m2:
      return ncclAllReduceDdaFabricLL128TwoShotTyped<dda::common::fp8e5m2>(sendbuff, recvbuff, count, comm, stream,
                                                                           cap);
    default:
      return ncclInvalidArgument;
    }
  }

  WARN("ncclAllReduceDdaFabricLL128 called for a message no LL128 tier claims: count=%zu datatype=%d bytes=%zu", count,
       (int)datatype, bytes);
  return ncclInternalError;
}

// Reports the grid of the tier ncclAllReduceDdaFabricLL launches: the one-shot tier's pick (ddaArLLOneShotTierPick)
// when eligible, else two-shot.
uint32_t ncclAllReduceDdaFabricLLBlocks(ncclComm* comm, const void* /*sendbuff*/, const void* /*recvbuff*/,
                                        size_t count, ncclDataType_t datatype, rcclDdaLaunchCap cap) {
  const size_t bytes = count * ncclTypeSize(datatype);
  const bool oneShot = ddaLLArOneShotEligible(comm, nullptr, nullptr, count, datatype, ncclSum);
  if (!oneShot) {
    const dim3 grid = ddaArLLTwoShotGeom(comm, bytes, cap).first;
    return grid.x * grid.y;
  }
  const dim3 grid = ddaArLLOneShotTierPick(comm, bytes, cap).grid;
  return grid.x * grid.y;
}

// Reports the grid of the tier ncclAllReduceDdaFabricLL128 launches: one-shot when eligible, else two-shot.
uint32_t ncclAllReduceDdaFabricLL128Blocks(ncclComm* comm, size_t count, ncclDataType_t datatype,
                                           rcclDdaLaunchCap cap) {
  const size_t bytes = count * ncclTypeSize(datatype);
  const bool oneShot = ddaLL128ArOneShotEligibleCapped(comm, nullptr, nullptr, count, datatype, ncclSum, cap);
  const dim3 grid = ddaArLL128Geom(comm, bytes, oneShot, cap).first;
  return grid.x * grid.y;
}
