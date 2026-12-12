/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// P2p channel policy: rcclP2pTaskParts, rcclP2pPolicyChannels, calcP2pChannelCount,
// rcclEffectiveP2pBatchEnable and rcclP2pBatchEligible.
// Included into enqueue-test.cc's translation unit; see README.md.

// ===========================================================================
// rcclP2pTaskParts and rcclP2pPolicyChannels
//
// Multi-node AINIC Scatter and AlltoAll take the most power-of-two parts whose
// nRanks - 1 flows fit p2pnChannels, at most p2pnChannelsPerPeer; everything else
// takes p2pnChannelsPerPeer. Both ends of a pair must get the same answer, so it
// may depend only on comm-wide fields.
// ===========================================================================

namespace {
std::unique_ptr<ncclComm> P2pPartsComm(int nNodes, int nRanks, int p2pnChannels, int perPeer) {
  std::unique_ptr<ncclComm> comm{new ncclComm{}};
  comm->nNodes = nNodes;
  comm->nRanks = nRanks;
  comm->p2pnChannels = p2pnChannels;
  comm->p2pnChannelsPerPeer = perPeer;
  comm->config.nChannelsPerNetPeer = NCCL_CONFIG_UNDEF_INT;
  return comm;
}
}  // namespace

TEST_F(EnqueueMicrotest, P2pTaskParts_AinicScatterAndAlltoAllTakeThePartsWhoseFlowsFitThePool) {
  g_rcclUseAinicValue = true;
  struct Case {
    int nNodes, nRanks, p2pnChannels, perPeer, limitedParts;
  };
  // 8 GPUs per node with the MI355X pools, the pool boundary (16 peers x 2 parts fill 32 channels,
  // 17 peers do not), power-of-two rounding (64 / 19 = 3) and the one-part floor (64 / 127 = 0).
  for (Case k : {Case{2, 16, 32, 2, 2}, Case{3, 24, 64, 4, 2}, Case{4, 32, 32, 2, 1}, Case{8, 64, 64, 2, 1},
                 Case{2, 17, 32, 2, 2}, Case{2, 18, 32, 2, 1}, Case{3, 20, 64, 8, 2}, Case{16, 128, 64, 2, 1}}) {
    auto comm = P2pPartsComm(k.nNodes, k.nRanks, k.p2pnChannels, k.perPeer);
    for (ncclFunc_t f : {ncclFuncScatter, ncclFuncAlltoAll}) {
      EXPECT_EQ(k.limitedParts, rcclP2pTaskParts(comm.get(), f, /*peer=*/0))
        << "collAPI=" << int(f) << ", " << k.nRanks << " ranks, " << k.p2pnChannels << " channels";
    }
    for (ncclFunc_t f : {ncclFuncSendRecv, ncclFuncSend, ncclFuncRecv, ncclFuncGather, ncclFuncAlltoAllv}) {
      EXPECT_EQ(k.perPeer, rcclP2pTaskParts(comm.get(), f, /*peer=*/0)) << "collAPI=" << int(f);
    }
  }
}

TEST_F(EnqueueMicrotest, P2pTaskParts_ScatterAndAlltoAllKeepPerPeerOutsideMultiNodeAinicOrWithAUserCount) {
  for (ncclFunc_t f : {ncclFuncScatter, ncclFuncAlltoAll}) {
    auto comm = P2pPartsComm(/*nNodes=*/4, /*nRanks=*/32, /*p2pnChannels=*/32, /*perPeer=*/2);
    g_rcclUseAinicValue = false;
    EXPECT_EQ(2, rcclP2pTaskParts(comm.get(), f, /*peer=*/0)) << "collAPI=" << int(f) << ", not AINIC";
    g_rcclUseAinicValue = true;
    comm->config.nChannelsPerNetPeer = 2;
    EXPECT_EQ(2, rcclP2pTaskParts(comm.get(), f, /*peer=*/0))
      << "collAPI=" << int(f) << ", NCCL_NCHANNELS_PER_NET_PEER set";
    comm->config.nChannelsPerNetPeer = NCCL_CONFIG_UNDEF_INT;
    comm->nNodes = 1;
    EXPECT_EQ(2, rcclP2pTaskParts(comm.get(), f, /*peer=*/0)) << "collAPI=" << int(f) << ", single node";
  }
}

TEST_F(EnqueueMicrotest, P2pPolicyChannels_ScatterAndAlltoAllBelowPerPeerReturnTheirParts) {
  // Returns before the arch policy table, so comm->topo is never read.
  g_rcclUseAinicValue = true;
  auto comm = P2pPartsComm(/*nNodes=*/4, /*nRanks=*/32, /*p2pnChannels=*/32, /*perPeer=*/2);
  for (ncclFunc_t f : {ncclFuncScatter, ncclFuncAlltoAll}) {
    ncclTaskP2p task{};
    task.collAPI = f;
    EXPECT_EQ(1, rcclP2pPolicyChannels(comm.get(), &task)) << "collAPI=" << int(f);
  }
  EXPECT_EQ(-1, rcclP2pPolicyChannels(comm.get(), nullptr));
}

TEST_F(EnqueueMicrotest, P2pReservationChannels_P2pNetPreservesAinicScatterAndAlltoAllLimit) {
  g_rcclUseAinicValue = true;
  auto comm = P2pPartsComm(/*nNodes=*/4, /*nRanks=*/32, /*p2pnChannels=*/32, /*perPeer=*/2);
  comm->p2pNet = 1;
  for (ncclFunc_t f : {ncclFuncScatter, ncclFuncAlltoAll}) {
    ncclTaskP2p task{};
    task.collAPI = f;
    task.root = 1;
    task.bytes = 64 << 20;

    EXPECT_EQ(1, rcclP2pReservationChannels(comm.get(), /*recv=*/nullptr, &task)) << "collAPI=" << int(f);
  }
}

// gfx942 remote alltoall cap (enqueue.cc). Returns 2 when the stored
// p2pnChannelsPerPeer is still above 2. paths.cc has already fitted that
// count to p2pMaxPeers, so this function does not fit again. The peer in
// this table is on the other node. A same-node peer, every other collective,
// arch, node count, a user-set nChannelsPerNetPeer, and RCCL_SATURATE_P2P_NCHANNELS
// fall through. gfx110 alltoall still reaches its own table entry.
TEST_F(EnqueueMicrotest, P2pPolicyChannels_Gfx942MultiNodeAlltoallCapsAboveTwoFittedChannels) {
  struct Case {
    const char* name;
    int nNodes, nRanks, channels, perPeer;
    const char* gcn;
    ncclFunc_t coll;
    bool userSet;
    int user;
    int expect;
  };
  const Case cases[] = {
    {"2x8 alltoall", 2, 16, 64, 4, "gfx942", ncclFuncAlltoAll, false, 0, 2},
    // A larger job whose stored count paths.cc left above 2 is capped too.
    // The old nRanks loop returned -1 here (4*24 > 64 halved to 2).
    {"3-node stored count still 4", 3, 24, 64, 4, "gfx942", ncclFuncAlltoAll, false, 0, 2},
    {"non-pow2 per peer", 2, 16, 64, 6, "gfx942", ncclFuncAlltoAll, false, 0, 2},
    // IsArchMatch is a prefix compare, so a stepping suffix still matches.
    {"gfx942 stepping", 2, 16, 64, 4, "gfx942:xnack-", ncclFuncAlltoAll, false, 0, 2},
    {"stored count 2", 4, 32, 64, 2, "gfx942", ncclFuncAlltoAll, false, 0, -1},
    {"stored count 1", 8, 64, 64, 1, "gfx942", ncclFuncAlltoAll, false, 0, -1},
    {"single node", 1, 8, 64, 4, "gfx942", ncclFuncAlltoAll, false, 0, -1},
    {"gfx950", 2, 16, 64, 4, "gfx950", ncclFuncAlltoAll, false, 0, -1},
    // Misses gfx942, then the gfx110 table returns 1. Single node must too:
    // the new gate is not allowed to swallow that entry.
    {"gfx110 multi-node", 2, 16, 64, 4, "gfx1100", ncclFuncAlltoAll, false, 0, 1},
    {"gfx110 single-node", 1, 8, 64, 4, "gfx1100", ncclFuncAlltoAll, false, 0, 1},
    {"send", 2, 16, 64, 4, "gfx942", ncclFuncSend, false, 0, -1},
    {"recv", 2, 16, 64, 4, "gfx942", ncclFuncRecv, false, 0, -1},
    {"sendrecv", 2, 16, 64, 4, "gfx942", ncclFuncSendRecv, false, 0, -1},
    {"gather", 2, 16, 64, 4, "gfx942", ncclFuncGather, false, 0, -1},
    {"alltoallv", 2, 16, 64, 4, "gfx942", ncclFuncAlltoAllv, false, 0, -1},
    // Either explicit count skips the cap, including one equal to the cap.
    {"user count 4", 2, 16, 64, 4, "gfx942", ncclFuncAlltoAll, true, 4, -1},
    {"user count 2", 2, 16, 64, 4, "gfx942", ncclFuncAlltoAll, true, 2, -1},
  };

  for (const Case& k : cases) {
    auto topo = std::unique_ptr<ncclTopoSystem>(new ncclTopoSystem{});
    auto comm = P2pPartsComm(k.nNodes, k.nRanks, k.channels, k.perPeer);
    comm->topo = topo.get();
    topo->nodes[GPU].count = 1;
    std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn,
                  sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "%s", k.gcn);
    if (k.userSet) comm->config.nChannelsPerNetPeer = k.user;
    int rankNode[2] = {0, 1};
    comm->node = 0;
    comm->rankToNode = rankNode;
    ncclTaskP2p task{};
    task.collAPI = k.coll;
    task.root = 1;
    EXPECT_EQ(k.expect, rcclP2pPolicyChannels(comm.get(), &task)) << k.name;
  }

  // task->root is the peer. Both ends see the other node, so both cap; a peer
  // on this node does not.
  auto topo = std::unique_ptr<ncclTopoSystem>(new ncclTopoSystem{});
  auto comm = P2pPartsComm(/*nNodes=*/2, /*nRanks=*/16, /*p2pnChannels=*/64, /*perPeer=*/4);
  comm->topo = topo.get();
  topo->nodes[GPU].count = 1;
  std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "gfx942");
  int rankNode[2] = {0, 1};
  comm->rankToNode = rankNode;
  ncclTaskP2p task{};
  task.collAPI = ncclFuncAlltoAll;
  comm->node = 0;
  task.root = 1;
  EXPECT_EQ(2, rcclP2pPolicyChannels(comm.get(), &task)) << "node 0 to node 1";
  comm->node = 1;
  task.root = 0;
  EXPECT_EQ(2, rcclP2pPolicyChannels(comm.get(), &task)) << "node 1 to node 0";
  comm->node = 0;
  task.root = 0;
  EXPECT_EQ(-1, rcclP2pPolicyChannels(comm.get(), &task)) << "same-node peer";

  // maxP2pPeers below nRanks must not grow a second fit. The stored count is the input.
  comm->p2pMaxPeers = 2;
  comm->nRanks = 16;
  comm->node = 0;
  task.root = 1;
  EXPECT_EQ(2, rcclP2pPolicyChannels(comm.get(), &task)) << "p2pMaxPeers below nRanks";
}

TEST_F(EnqueueMicrotest, P2pPolicyChannels_P2pDisableStillCapsRemoteGfx942Alltoall) {
  g_loadParam = [](const char* env, int64_t deft) {
    return std::strcmp(env, "P2P_DISABLE") == 0 ? int64_t(1) : deft;
  };
  auto topo = std::unique_ptr<ncclTopoSystem>(new ncclTopoSystem{});
  auto comm = P2pPartsComm(/*nNodes=*/2, /*nRanks=*/16, /*p2pnChannels=*/64, /*perPeer=*/4);
  comm->topo = topo.get();
  topo->nodes[GPU].count = 1;
  std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "gfx942");
  int rankNode[2] = {0, 1};
  comm->node = 0;
  comm->rankToNode = rankNode;
  ncclTaskP2p task{};
  task.collAPI = ncclFuncAlltoAll;
  task.root = 1;
  EXPECT_EQ(2, rcclP2pPolicyChannels(comm.get(), &task)) << "remote peer, P2P disabled";
  task.root = 0;
  EXPECT_EQ(-1, rcclP2pPolicyChannels(comm.get(), &task)) << "same-node peer, P2P disabled";
  std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "gfx1100");
  task.root = 1;
  EXPECT_EQ(-1, rcclP2pPolicyChannels(comm.get(), &task)) << "gfx110 stays below the disable return";
}

// P2P blocked between every pair (IPC mode, no peer access) takes the NCCL_P2P_DISABLE return; blocked
// between some pairs only does not.
TEST_F(EnqueueMicrotest, P2pPolicyChannels_P2pAllBlockedTakesTheDisableReturn) {
  auto topo = std::unique_ptr<ncclTopoSystem>(new ncclTopoSystem{});
  auto comm = P2pPartsComm(/*nNodes=*/2, /*nRanks=*/16, /*p2pnChannels=*/64, /*perPeer=*/4);
  comm->topo = topo.get();
  topo->nodes[GPU].count = 1;
  std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "gfx1100");
  int rankNode[2] = {0, 1};
  comm->node = 0;
  comm->rankToNode = rankNode;
  ncclTaskP2p task{};
  task.collAPI = ncclFuncAlltoAll;
  task.root = 1;
  EXPECT_EQ(1, rcclP2pPolicyChannels(comm.get(), &task)) << "gfx110 alltoall policy, P2P on";
  comm->p2pBlocked = true;
  EXPECT_EQ(1, rcclP2pPolicyChannels(comm.get(), &task)) << "P2P blocked between some pairs only";
  comm->p2pAllBlocked = true;
  EXPECT_EQ(-1, rcclP2pPolicyChannels(comm.get(), &task)) << "P2P blocked between every pair";
}

TEST_F(EnqueueMicrotest, P2pPolicyChannels_SaturateP2pSkipsTheGfx942Cap) {
  auto topo = std::unique_ptr<ncclTopoSystem>(new ncclTopoSystem{});
  auto comm = P2pPartsComm(/*nNodes=*/2, /*nRanks=*/16, /*p2pnChannels=*/64, /*perPeer=*/4);
  comm->topo = topo.get();
  topo->nodes[GPU].count = 1;
  std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "gfx942");
  int rankNode[2] = {0, 1};
  comm->node = 0;
  comm->rankToNode = rankNode;
  ncclTaskP2p task{};
  task.collAPI = ncclFuncAlltoAll;
  task.root = 1;

  // paths.cc turns saturation on for every value other than 0 and UNSET (-2),
  // including -1. A <= 0 gate caps -1 and still passes a test that only sets 1 and 0.
  for (int64_t on : {int64_t(1), int64_t(-1)}) {
    g_loadParam = [on](const char* env, int64_t deft) {
      return std::strcmp(env, "RCCL_SATURATE_P2P_NCHANNELS") == 0 ? on : deft;
    };
    EXPECT_EQ(-1, rcclP2pPolicyChannels(comm.get(), &task)) << "saturate " << on;
  }
  for (int64_t off : {int64_t(0), int64_t(RCCL_VALUE_UNSET)}) {
    g_loadParam = [off](const char* env, int64_t deft) {
      return std::strcmp(env, "RCCL_SATURATE_P2P_NCHANNELS") == 0 ? off : deft;
    };
    EXPECT_EQ(2, rcclP2pPolicyChannels(comm.get(), &task)) << "saturate " << off;
  }
}

// ===========================================================================
// calcP2pChannelCount (enqueue.cc:1550)
//
// DEAD CODE: repo-wide grep finds exactly one occurrence -- its own definition.
// Nothing calls it. Tested anyway to pin current behaviour, because the
// alternative is deleting it, and that is a maintainer's call not a test's.
// Reported in the PR body rather than silently covered.
// ===========================================================================

TEST_F(EnqueueMicrotest, CalcP2pChannelCount_FitsAtMinChannels_NoDoubling) {
  // size <= maxSize immediately, so the loop never runs.
  EXPECT_EQ(1, calcP2pChannelCount(/*total=*/1024, /*min=*/1, /*max=*/8,
                                   /*minSize=*/0, /*maxSize=*/4096));
}

TEST_F(EnqueueMicrotest, CalcP2pChannelCount_DoublesUntilUnderMaxSize) {
  // total/1 = 8192 > 2048 -> 2 (4096) -> 4 (2048) stops: 2048 > 2048 is false.
  EXPECT_EQ(4, calcP2pChannelCount(/*total=*/8192, /*min=*/1, /*max=*/8,
                                   /*minSize=*/0, /*maxSize=*/2048));
}

TEST_F(EnqueueMicrotest, CalcP2pChannelCount_StopsAtHalfMaxChannels) {
  // The guard is `nChannels <= maxChannels/2`, so with max=8 the last legal
  // doubling is 4->8. Even a still-too-large size cannot push past 8.
  EXPECT_EQ(8, calcP2pChannelCount(/*total=*/1 << 20, /*min=*/1, /*max=*/8,
                                   /*minSize=*/0, /*maxSize=*/1));
}

TEST_F(EnqueueMicrotest, CalcP2pChannelCount_MinSizeFloorsInitialSizeOnly) {
  // LATENT INCONSISTENCY (enqueue.cc:1551 vs :1555): the initial size is
  // max(minSize, divUp(total,min)) but the in-loop recompute drops the minSize
  // floor. Here minSize alone forces entry to the loop even though the true
  // per-channel size is already tiny; the first recompute then falls below
  // maxSize and stops. Pins that asymmetry.
  EXPECT_EQ(2, calcP2pChannelCount(/*total=*/16, /*min=*/1, /*max=*/8,
                                   /*minSize=*/4096, /*maxSize=*/2048));
}

// ===========================================================================
// rcclEffectiveP2pBatchEnable (enqueue.cc:1169)
// Four arms gating P2P batching for the whole file. The user override is
// checked FIRST, so it must win over both the node count and the arch.
// ===========================================================================

namespace {

// Forces batching on; with thresholdSet false the threshold lookup falls back
// to its parameter default.
void SetBatchEnableAndThreshold(int64_t threshold, bool thresholdSet = true) {
  g_loadParam = [threshold, thresholdSet](const char* env, int64_t deft) {
    if (std::strcmp(env, "RCCL_P2P_BATCH_ENABLE") == 0) return int64_t(1);
    if (thresholdSet && std::strcmp(env, "RCCL_P2P_BATCH_THRESHOLD") == 0) return threshold;
    return deft;
  };
}
}  // namespace

TEST_F(EnqueueMicrotest, EffectiveP2pBatchEnable_UserOverrideWinsOverEverything) {
  // userInput >= 0 returns immediately -- single node and a non-gfx950 arch,
  // both of which would otherwise force 0.
  BatchComm bc(/*nNodes=*/1, "gfx942");
  SetBatchParam(1);
  EXPECT_EQ(1, rcclEffectiveP2pBatchEnable(bc.get()));
  SetBatchParam(0);
  EXPECT_EQ(0, rcclEffectiveP2pBatchEnable(bc.get()));
  SetBatchParam(7);
  EXPECT_EQ(7, rcclEffectiveP2pBatchEnable(bc.get())) << "returned verbatim, not clamped";
}

TEST_F(EnqueueMicrotest, EffectiveP2pBatchEnable_SingleNode_IsDisabled) {
  // With the override off (-1), nNodes <= 1 short-circuits to 0 before the arch
  // check -- so even gfx950 gives 0 here.
  BatchComm bc(/*nNodes=*/1, "gfx950");
  SetBatchParam(-1);
  EXPECT_EQ(0, rcclEffectiveP2pBatchEnable(bc.get()));
}

TEST_F(EnqueueMicrotest, EffectiveP2pBatchEnable_MultiNodeGfx950_IsEnabled) {
  // The real gfx950 arm. IsArchMatch comes from the archinfo.cc oracle, so this
  // is production's own matching, not a fake's.
  BatchComm bc(/*nNodes=*/2, "gfx950");
  SetBatchParam(-1);
  EXPECT_EQ(1, rcclEffectiveP2pBatchEnable(bc.get()));
}

TEST_F(EnqueueMicrotest, EffectiveP2pBatchEnable_Gfx950WithAinic_IsDisabled) {
  // The `!rcclUseAinic()` conjunct -- the reason g_rcclUseAinicValue is a seam in
  // fakes/transport_stubs.cc rather than the fail-loud stub it used to be.
  // Without it the flag stays false in every test and dropping the conjunct
  // survives. Differential with MultiNodeGfx950_IsEnabled, which is identical
  // but for the AINIC flag.
  BatchComm bc(/*nNodes=*/2, "gfx950");
  SetBatchParam(-1);
  g_rcclUseAinicValue = true;
  EXPECT_EQ(0, rcclEffectiveP2pBatchEnable(bc.get()))
      << "gfx950 with AINIC must not enable p2p batching";
}

TEST_F(EnqueueMicrotest, EffectiveP2pBatchEnable_MultiNodeOtherArch_IsDisabled) {
  // Differential against the test above: same node count, different arch.
  for (const char* gcn : {"gfx942", "gfx90a", "gfx1100"}) {
    BatchComm bc(/*nNodes=*/2, gcn);
    SetBatchParam(-1);
    EXPECT_EQ(0, rcclEffectiveP2pBatchEnable(bc.get())) << "gcn=" << gcn;
  }
}

TEST_F(EnqueueMicrotest, P2pBatchEligible_Gfx942FourNode_ThresholdDefaultVersusSet) {
  // Reaches the enqueue wrapper, which the channel.h tests do not. gfx942 leaves
  // batching off unless RCCL_P2P_BATCH_ENABLE is set, so both cases force it on.
  constexpr ssize_t perPeer = 128 * 1024;
  BatchComm bc(/*nNodes=*/4, "gfx942");

  SetBatchEnableAndThreshold(/*threshold=*/-1, /*thresholdSet=*/false);
  EXPECT_TRUE(rcclP2pBatchEligible(bc.get(), perPeer, perPeer));

  SetBatchEnableAndThreshold(/*threshold=*/-1);
  EXPECT_TRUE(rcclP2pBatchEligible(bc.get(), perPeer, perPeer));

  SetBatchEnableAndThreshold(/*threshold=*/64 * 1024);
  EXPECT_FALSE(rcclP2pBatchEligible(bc.get(), perPeer, perPeer));

  SetBatchEnableAndThreshold(/*threshold=*/perPeer);
  EXPECT_TRUE(rcclP2pBatchEligible(bc.get(), perPeer, perPeer));
}

TEST_F(EnqueueMicrotest, P2pBatchEligible_Gfx950_UnsetThresholdFollowsNodeCount) {
  // 128 KiB is above the 64 KiB arch default. Multi-node gfx950 turns batching
  // on with the threshold left unset. BatchComm leaves nRanks at 0, so passing
  // that instead of nNodes would fuse the 16-node case.
  constexpr ssize_t perPeer = 128 * 1024;
  BatchComm at16(/*nNodes=*/16, "gfx950");
  EXPECT_FALSE(rcclP2pBatchEligible(at16.get(), perPeer, perPeer));
  BatchComm at15(/*nNodes=*/15, "gfx950");
  EXPECT_TRUE(rcclP2pBatchEligible(at15.get(), perPeer, perPeer));
}

TEST_F(EnqueueMicrotest, P2pBatchEligible_Gfx942_UnsetThresholdStopsFusingMultiMiB) {
  // Unset threshold on gfx942: fuse up to 1 MiB per peer, not above.
  SetBatchParam(1);
  for (int nNodes : {1, 2, 3, 4, 8, 16}) {
    BatchComm bc(nNodes, "gfx942");
    for (ssize_t perPeer : {ssize_t(128) << 10, ssize_t(512) << 10, ssize_t(1) << 20}) {
      EXPECT_TRUE(rcclP2pBatchEligible(bc.get(), perPeer, perPeer))
          << "nNodes=" << nNodes << " perPeer=" << perPeer;
    }
    for (ssize_t perPeer : {(ssize_t(1) << 20) + 1, ssize_t(8) << 20, ssize_t(32) << 20}) {
      EXPECT_FALSE(rcclP2pBatchEligible(bc.get(), perPeer, perPeer))
          << "nNodes=" << nNodes << " perPeer=" << perPeer;
    }
  }
}

TEST_F(EnqueueMicrotest, P2pBatchEligible_Gfx942EightNode_ExplicitThresholdStillWins) {
  constexpr ssize_t perPeer = ssize_t(8) << 20;
  BatchComm bc(/*nNodes=*/8, "gfx942");
  SetBatchEnableAndThreshold(perPeer);
  EXPECT_TRUE(rcclP2pBatchEligible(bc.get(), perPeer, perPeer));
  SetBatchEnableAndThreshold(64 * 1024);
  EXPECT_FALSE(rcclP2pBatchEligible(bc.get(), 128 * 1024, 128 * 1024));
}

TEST_F(EnqueueMicrotest, P2pBatchEligible_UnsetThresholdOtherArchsKeepNodeScopedCutoff) {
  // gfx950 keeps 64 KiB at 16+ nodes and no cutoff below that.
  constexpr ssize_t perPeer = ssize_t(8) << 20;
  SetBatchParam(1);
  BatchComm gfx950At8(/*nNodes=*/8, "gfx950");
  EXPECT_TRUE(rcclP2pBatchEligible(gfx950At8.get(), perPeer, perPeer));
  BatchComm gfx950At16(/*nNodes=*/16, "gfx950");
  EXPECT_FALSE(rcclP2pBatchEligible(gfx950At16.get(), 128 * 1024, 128 * 1024));
  EXPECT_TRUE(rcclP2pBatchEligible(gfx950At16.get(), 64 * 1024, 64 * 1024));
  BatchComm gfx1250At8(/*nNodes=*/8, "gfx1250");
  EXPECT_TRUE(rcclP2pBatchEligible(gfx1250At8.get(), perPeer, perPeer));
}

// ===========================================================================
// computeP2pChannels / computeP2pChunkSize / p2pPayloadPerChunk (enqueue.cc:1476, :1495, :1507)
//
// addP2pToPlan plans channels twice: once from the SIMPLE connector step to pick
// a protocol, and again from the legacy-LL FIFO step once LL wins. Both calls go
// through computeP2pChannels, so the step size is the only thing that separates
// the two plans. The addP2pToPlan tests in p2p-add-to-plan.inc hold nChannelsMax
// at 1 to isolate the protocol decision, which leaves these three pure helpers
// -- and the step-size dependence that makes the second plan worth doing -- with
// no coverage of their own.
// ===========================================================================

// A larger step size means fewer, fatter parts. The same message therefore gets a different channel
// count under SIMPLE (connector step) than under legacy LL (buffSizes[LL] / NCCL_STEPS), which is
// what the second planning pass exists for.
TEST_F(EnqueueMicrotest, ComputeP2pChannels_StepSizeAloneChangesThePlan) {
  constexpr ssize_t kBytes = 1 << 20;
  // 1 MiB step: maxPartSize is 32 MiB, so one channel already fits.
  EXPECT_EQ(1, computeP2pChannels(kBytes, /*min=*/1, /*max=*/8, /*stepSize=*/1 << 20, /*nNodes=*/1));
  // 16 KiB LL step: maxPartSize is 512 KiB, so the message needs two.
  EXPECT_EQ(2, computeP2pChannels(kBytes, /*min=*/1, /*max=*/8, /*stepSize=*/16 << 10, /*nNodes=*/1));
}

// -1 is the no-op encoding addP2pToPlan uses for a direction with no task; 0 bytes still needs one
// channel so the proxy emits its single empty step.
TEST_F(EnqueueMicrotest, ComputeP2pChannels_NoOpAndEmptyTransfersBypassThePlan) {
  EXPECT_EQ(0, computeP2pChannels(/*bytes=*/-1, /*min=*/4, /*max=*/8, /*stepSize=*/1024, /*nNodes=*/1));
  EXPECT_EQ(1, computeP2pChannels(/*bytes=*/0, /*min=*/4, /*max=*/8, /*stepSize=*/1024, /*nNodes=*/1));
}

// minPartSize floors the part, so a small message takes fewer channels than nChannelsMin asks for.
// Multi-node floors four times higher (stepSize/2 against stepSize/8), so it strips more.
TEST_F(EnqueueMicrotest, ComputeP2pChannels_MinPartSizeCapsSmallTransfersAndIsNodeCountDependent) {
  EXPECT_EQ(2, computeP2pChannels(/*bytes=*/256, /*min=*/8, /*max=*/8, /*stepSize=*/1024, /*nNodes=*/1));
  EXPECT_EQ(1, computeP2pChannels(/*bytes=*/256, /*min=*/8, /*max=*/8, /*stepSize=*/1024, /*nNodes=*/2));
}

// The doubling guard is `nChannels <= nChannelsMax / 2`, so the last legal step lands exactly on
// nChannelsMax and a part still over maxPartSize cannot push past it.
TEST_F(EnqueueMicrotest, ComputeP2pChannels_DoublingStopsAtTheChannelCap) {
  EXPECT_EQ(8, computeP2pChannels(/*bytes=*/1 << 20, /*min=*/1, /*max=*/8, /*stepSize=*/1024, /*nNodes=*/1));
  EXPECT_EQ(4, computeP2pChannels(/*bytes=*/1 << 20, /*min=*/1, /*max=*/4, /*stepSize=*/1024, /*nNodes=*/1));
  // Multi-node caps maxPartSize at stepSize instead of stepSize * 32, so the same step size doubles
  // on a payload that needs no doubling at all on one node.
  EXPECT_EQ(4, computeP2pChannels(/*bytes=*/4096, /*min=*/1, /*max=*/8, /*stepSize=*/1024, /*nNodes=*/2));
  EXPECT_EQ(1, computeP2pChannels(/*bytes=*/4096, /*min=*/1, /*max=*/8, /*stepSize=*/1024, /*nNodes=*/1));
  // And the multi-node minimum part is stepSize / 2, so a sub-part payload still takes one channel
  // however high nChannelsMin is.
  EXPECT_EQ(1, computeP2pChannels(/*bytes=*/512, /*min=*/8, /*max=*/8, /*stepSize=*/1024, /*nNodes=*/2));
}

// NCCL_CHUNK_SIZE is taken verbatim, except on a CE connector whose step buffer is sized
// independently of it -- there it is clamped down to the step.
TEST_F(EnqueueMicrotest, ComputeP2pChunkSize_UserChunkIsClampedOnlyOnACopyEngine) {
  constexpr int kStep = 4096;
  EXPECT_EQ(8192, computeP2pChunkSize(kStep, NCCL_PROTO_SIMPLE, /*bytes=*/1 << 20, /*network=*/false,
                                      /*copyEngine=*/false, /*paramChunkSize=*/8192));
  EXPECT_EQ(kStep, computeP2pChunkSize(kStep, NCCL_PROTO_SIMPLE, /*bytes=*/1 << 20, /*network=*/false,
                                       /*copyEngine=*/true, /*paramChunkSize=*/8192));
  EXPECT_EQ(1024, computeP2pChunkSize(kStep, NCCL_PROTO_SIMPLE, /*bytes=*/1 << 20, /*network=*/false,
                                      /*copyEngine=*/true, /*paramChunkSize=*/1024));
}

// Only a network connector shrinks the chunk, and the quartering arm is SIMPLE-only: the same
// sub-step message on legacy LL takes the halving arm instead.
TEST_F(EnqueueMicrotest, ComputeP2pChunkSize_NetworkShrinkIsSizeAndProtocolDependent) {
  constexpr int kStep = 4096;
  auto chunk = [](int protocol, ssize_t bytes, bool network) {
    return computeP2pChunkSize(kStep, protocol, bytes, network, /*copyEngine=*/false, /*paramChunkSize=*/0);
  };
  EXPECT_EQ(kStep, chunk(NCCL_PROTO_SIMPLE, 1, /*network=*/false));
  EXPECT_EQ(kStep / 4, chunk(NCCL_PROTO_SIMPLE, kStep - 1, /*network=*/true));
  EXPECT_EQ(kStep / 2, chunk(NCCL_PROTO_SIMPLE, kStep, /*network=*/true));
  EXPECT_EQ(kStep / 2, chunk(NCCL_PROTO_SIMPLE, 8 * kStep - 1, /*network=*/true));
  EXPECT_EQ(kStep, chunk(NCCL_PROTO_SIMPLE, 8 * kStep, /*network=*/true));
  EXPECT_EQ(kStep / 2, chunk(NCCL_PROTO_LL, kStep - 1, /*network=*/true));
}

// Legacy LL spends half the wire on flag words; LL128's line/data ratio is applied by the caller,
// so this helper must leave both LL128 and SIMPLE alone.
TEST_F(EnqueueMicrotest, P2pPayloadPerChunk_OnlyLegacyLlHalvesTheWire) {
  EXPECT_EQ(2048, p2pPayloadPerChunk(4096, NCCL_PROTO_LL));
  EXPECT_EQ(4096, p2pPayloadPerChunk(4096, NCCL_PROTO_SIMPLE));
  EXPECT_EQ(4096, p2pPayloadPerChunk(4096, NCCL_PROTO_LL128));
}

// RCCL diverges from upstream NCCL here, which uses 16384. A sync that quietly restores the upstream
// default would widen legacy-LL P2P fourfold with no other code change to review.
TEST_F(EnqueueMicrotest, P2pLlThresholdDefaultIsRcclsFourKiBNotUpstreams16KiB) {
  int64_t seen = -1;
  g_loadParam = [&seen](const char* env, int64_t deft) {
    if (std::strcmp(env, "P2P_LL_THRESHOLD") == 0) seen = deft;
    return deft;
  };
  EXPECT_EQ(4096, ncclParamP2pLLThreshold());
  EXPECT_EQ(4096, seen) << "the compile-time default the param was declared with";
}
