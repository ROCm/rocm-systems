/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef _GIN_ANVIL_REACH_H_
#define _GIN_ANVIL_REACH_H_

// Cross-host rank cap: an 18-host, 72-GPU pod. It has to fit the dirty mask, one bit per peer at one
// SDMA channel (NCCL_GIN_ANVIL_SDMA_DIRTY_BITS); restated for builds without that header,
// gin_plugin_anvil_sdma.cc asserts it fits.
constexpr int kGinAnvilMaxRanks = 72;

// Rank cap outside a fabric pod: Anvil SDMA has not run wider than this on one host (for example
// gfx942 or gfx950 in CPX mode), so a wider communicator fails registration.
constexpr int kGinAnvilSingleHostMaxRanks = 16;

// Which peers the Anvil SDMA GIN backend can serve: see src/gin/README.md.
enum class GinAnvilSdmaReach : int {
  None = 0,       // some peer is beyond this GPU's SDMA engines
  Host = 1,       // every peer is on this host
  FabricPod = 2,  // peers span hosts, all fabric-mapped in one pod
};

// Where a pod is possible, so ncclGinSetDefaultBackend runs the pod vote: every
// input is shared by all ranks, so every rank gets the same answer. crossNic:
// every rank's GIN connection can reach every other rank
// (NCCL_GIN_CONNECTION_FULL). A RAIL connection (NCCL_CROSS_NIC=0) strides its
// peers by the ranks per host, while Anvil's signal table maps GIN peers to
// consecutive LSA slots.
inline bool ginAnvilFabricPodVotePredicate(int nHosts, int nRanks, bool crossNic) {
  return nHosts > 1 && crossNic && nRanks <= kGinAnvilMaxRanks;
}

// fabricPod: comm's peers are fabric-mapped (ginAnvilFabricMemCapable), and for
// the agreed reach, every rank opted in to the pod.
inline GinAnvilSdmaReach ginAnvilSdmaReachPredicate(int nHosts, int nRanks, bool fabricPod, bool crossNic) {
  if (nHosts <= 1) return GinAnvilSdmaReach::Host;
  return fabricPod && ginAnvilFabricPodVotePredicate(nHosts, nRanks, crossNic) ? GinAnvilSdmaReach::FabricPod
                                                                               : GinAnvilSdmaReach::None;
}

// Why the agreed reach is None on a multi-host communicator, for the log line.
// fabricCapable is ginAnvilFabricMemCapable and crossNic ginAnvilCrossNic.
inline const char* ginAnvilSdmaNoReachReason(bool fabricCapable, bool crossNic, int nRanks) {
  if (!fabricCapable) return "SDMA crosses hosts only inside one fabric pod (MNNVL, a single clique, cuMem)";
  if (!crossNic) return "GIN is rail-connected (NCCL_CROSS_NIC=0), and Anvil SDMA signals across hosts only "
                        "over a full connection";
  if (nRanks > kGinAnvilMaxRanks) return "the communicator has more ranks than an Anvil SDMA context can flush";
  return "crossing hosts needs every rank in the fabric pod with RCCL_GIN_ANVIL_FABRIC_POD=1 and "
         "RCCL_GIN_ANVIL_FABRIC_MEM=1";
}

struct ncclComm;

// Readers of comm state, defined in src/gin/gin_anvil_reach.cc.

// True when every rank reports cross-NIC support, so GIN connects FULL rather
// than RAIL (ginConnectionType in init.cc). Every rank of comm gets the same
// answer.
bool ginAnvilCrossNic(struct ncclComm* comm);

// Reach of comm by topology alone, as if every rank opted in to the pod. Ranks
// can disagree on FabricPod, since it reads this rank's comm->MNNVL; gate a
// collective on ginAnvilFabricPodVotePredicate instead.
GinAnvilSdmaReach ginAnvilSdmaReachCapable(struct ncclComm* comm);

// This rank's pod opt-in: ginAnvilSdmaReachCapable is FabricPod, and both
// RCCL_GIN_ANVIL_FABRIC_POD=1 and RCCL_GIN_ANVIL_FABRIC_MEM=1 are set. The
// opt-ins can differ between ranks, so ncclGinSetDefaultBackend agrees on it.
bool ginAnvilUseFabricPod(struct ncclComm* comm);

// True when comm could register Anvil SDMA windows through exported fabric VMM
// handles: MI450 with MNNVL, one clique covering comm, and cuMem on every rank.
// cuMem is agreed at init, but comm->MNNVL also follows this rank's
// NCCL_MNNVL_ENABLE and NCCL_P2P_LEVEL, so ranks can disagree: use the result
// only as this rank's vote.
bool ginAnvilFabricMemCapable(struct ncclComm* comm);

// ginAnvilFabricMemCapable plus this rank's RCCL_GIN_ANVIL_FABRIC_MEM=1 opt-in.
// The opt-in can differ between ranks, so the plugin agrees on it at connect.
bool ginAnvilUseFabricMem(struct ncclComm* comm);

// True when comm spans more than one host. MNNVL folds a fabric pod to
// nNodes == 1, so the host-API GIN SDMA AllToAll, AllGather and AllReduce check
// this too: they are measured on one host only, and in a pod they are slower
// than the regular algorithms on 4P16G and below 32 MB.
bool ginAnvilCommSpansHosts(struct ncclComm* comm);

#endif  // _GIN_ANVIL_REACH_H_
