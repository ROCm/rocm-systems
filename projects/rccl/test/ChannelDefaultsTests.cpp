/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-side tests for the per-architecture P2P channel defaults resolved by
// ncclTopoComputeP2pChannels (src/graph/paths.cc):
//
//   gfx942 / gfx950 -> 4 * CHANNEL_LIMIT (64)
//   gfx1250         -> MAXCHANNELS
//
// and that setting NCCL_MAX_P2P_NCHANNELS is what moves the bound off that default.
//
// No GPU is required. comm->nChannels is set to MAXCHANNELS so the trailing
// initChannel() loop over [nChannels, p2pnChannels) never executes, which is the only
// part of the function that touches the device.

#include <gtest/gtest.h>
#include <rccl/rccl.h>

#include <memory>
#include <set>

#include "comm.h"
#include "channel.h"
#include "common/MockComm.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "device.h"
#include "graph.h"
#include "graph/topo.h"

namespace RcclUnitTesting
{
namespace
{

constexpr int kDefaultCollChannels = MAXCHANNELS;   // pool the P2P side inherits
constexpr int kInputChannelsPerPeer = 8;            // as set by ncclTopoComputeP2pChannelsPerPeer
constexpr int kNonGfx1250Default = 4 * CHANNEL_LIMIT;

struct ResolvedChannels
{
    int p2pnChannels;
    int p2pnChannelsPerPeer;
};

// Drive the production function with a mock comm and return what it resolved.
//
// topo->nRanks is what the arch-gated branches match on. Multi-node cases set it to the
// total rank count, which the gfx950 caps key off. Single-node cases leave it at 0 by
// default, which deliberately suppresses the per-peer doubling
// (`nodes[GPU].count == topo->nRanks`) so p2pnChannelsPerPeer passes through as
// kInputChannelsPerPeer and the saturate expectations stay easy to derive. Pass
// allRanksLocal to exercise the doubling instead.
//
// maxP2pPeers is the saturate divisor, seeded to nRanks by CreateMockComm. It has to be a
// parameter because this helper deletes the comm before returning.
ResolvedChannels ResolveP2pChannels(const char* arch, int nRanks, int collChannels = kDefaultCollChannels,
                                    int nNodes = 1, bool allRanksLocal = false,
                                    int maxP2pPeers = 0 /* 0 = leave at the nRanks default */)
{
    // Heap, not stack: ncclTopoSystem is ~13 MiB and the default stack is 8 MB.
    ncclComm_t comm      = nullptr;
    auto       topo      = std::make_unique<ncclTopoSystem>();
    auto       gpu       = std::make_unique<ncclTopoNode>();
    auto       sharedRes = std::make_unique<ncclSharedResources>();

    CreateMockComm(comm, *topo, *gpu, arch, nRanks);
    AttachMockSharedRes(comm, *sharedRes);
    if (nNodes > 1) SetMockNodes(comm, nNodes, nRanks);
    // Match nodes[GPU].count, which CreateMockComm sets to 1, so the doubling branch fires.
    else if (allRanksLocal) SetMockNodes(comm, 1, comm->topo->nodes[GPU].count);
    comm->nChannels           = collChannels;
    comm->p2pnChannelsPerPeer = kInputChannelsPerPeer;
    if (maxP2pPeers) comm->p2pMaxPeers = maxP2pPeers;

    EXPECT_EQ(ncclTopoComputeP2pChannels(comm), ncclSuccess);
    ResolvedChannels resolved{comm->p2pnChannels, comm->p2pnChannelsPerPeer};

    CleanupMockComm(comm);
    return resolved;
}

TEST(P2pBatchEligibility, AppliesThresholdToExplicitEnable)
{
    constexpr ssize_t threshold = 64 * 1024;

    EXPECT_TRUE(rcclP2pBatchEligible(/*enabled=*/1, threshold, threshold, threshold));
    EXPECT_FALSE(rcclP2pBatchEligible(/*enabled=*/1, threshold + 1, threshold + 1, threshold));
    EXPECT_FALSE(rcclP2pBatchEligible(/*enabled=*/1, threshold, threshold / 2, threshold));
    EXPECT_FALSE(rcclP2pBatchEligible(/*enabled=*/0, threshold, threshold, threshold));
}

TEST(P2pBatchEligibility, ArchDefaultCutoffOnGfx942AndGfx950At16Nodes)
{
    constexpr ssize_t perPeer = 128 * 1024;
    constexpr ssize_t aboveGfx942Cutoff = (ssize_t(1) << 20) + 1;

    auto eligible = [](const char* arch, int nNodes, ssize_t bytes) {
        const ssize_t cutoff = rcclP2pBatchCutoff(arch, nNodes, bytes, bytes, /*threshold=*/-1);
        return rcclP2pBatchEligible(/*enabled=*/1, bytes, bytes, cutoff);
    };

    EXPECT_TRUE(eligible("gfx942", 4, perPeer));
    EXPECT_TRUE(eligible("gfx942", 16, perPeer));
    EXPECT_TRUE(eligible("gfx942", 4, ssize_t(1) << 20));
    EXPECT_FALSE(eligible("gfx942", 4, aboveGfx942Cutoff));
    EXPECT_FALSE(eligible("gfx942", 16, aboveGfx942Cutoff));
    EXPECT_TRUE(eligible("gfx950", 15, perPeer));
    EXPECT_TRUE(eligible("gfx950", 15, aboveGfx942Cutoff));
    EXPECT_FALSE(eligible("gfx950", 16, perPeer));
    EXPECT_TRUE(eligible("gfx1250", 16, perPeer));
    EXPECT_TRUE(eligible("gfx1250", 16, aboveGfx942Cutoff));

    const ssize_t unequal = rcclP2pBatchCutoff("gfx942", 4, perPeer, perPeer / 2, /*threshold=*/-1);
    EXPECT_FALSE(rcclP2pBatchEligible(/*enabled=*/1, perPeer, perPeer / 2, unequal));
}

TEST(P2pBatchEligibility, ExplicitThresholdOverridesArchFallback)
{
    constexpr ssize_t perPeer = 128 * 1024;

    auto eligible = [](const char* arch, int nNodes, ssize_t threshold) {
        const ssize_t cutoff = rcclP2pBatchCutoff(arch, nNodes, perPeer, perPeer, threshold);
        return rcclP2pBatchEligible(/*enabled=*/1, perPeer, perPeer, cutoff);
    };

    EXPECT_FALSE(eligible("gfx942", 4, 64 * 1024));
    EXPECT_TRUE(eligible("gfx942", 4, -1));
    EXPECT_TRUE(eligible("gfx942", 4, perPeer));
    EXPECT_FALSE(eligible("gfx942", 16, 32 * 1024));

    EXPECT_TRUE(eligible("gfx950", 16, perPeer));
    EXPECT_FALSE(eligible("gfx950", 16, -1));
    EXPECT_FALSE(eligible("gfx950", 16, 32 * 1024));

    EXPECT_TRUE(eligible("gfx1250", 16, perPeer));
    EXPECT_FALSE(eligible("gfx942", 4, 0));
    EXPECT_TRUE(eligible("gfx942", 4, -5));

    const ssize_t unequal = rcclP2pBatchCutoff("gfx942", 4, perPeer, perPeer / 2, perPeer);
    EXPECT_FALSE(rcclP2pBatchEligible(/*enabled=*/1, perPeer, perPeer / 2, unequal));
    const ssize_t open = rcclP2pBatchCutoff("gfx942", 4, perPeer, perPeer, perPeer);
    EXPECT_FALSE(rcclP2pBatchEligible(/*enabled=*/0, perPeer, perPeer, open));
}

// Channel map must follow the comm-level planner flag, not per-send size eligibility.
TEST(P2pChannelBase, IndependentOfSizeEligibility)
{
    constexpr int nNodes        = 16;
    constexpr int maxLocalRanks = 8;
    constexpr int nRanks        = nNodes * maxLocalRanks;
    constexpr int p2pRound      = 5;

    ncclComm_t comm = nullptr;
    auto       topo = std::make_unique<ncclTopoSystem>();
    auto       gpu  = std::make_unique<ncclTopoNode>();
    CreateMockComm(comm, *topo, *gpu, "gfx950", nRanks);
    SetMockNodes(comm, nNodes, nRanks);
    comm->maxLocalRanks = maxLocalRanks;

    const uint8_t batched   = ncclP2pChannelBaseForRound(comm, p2pRound, /*p2pBatchEnable=*/1);
    const uint8_t unbatched = ncclP2pChannelBaseForRound(comm, p2pRound, /*p2pBatchEnable=*/0);
    EXPECT_NE(batched, unbatched);
    EXPECT_EQ(batched, ncclP2pChannelBaseForRound(comm, p2pRound, 1));
    EXPECT_EQ(unbatched, ncclP2pChannelBaseForRound(comm, p2pRound, 0));

    CleanupMockComm(comm);
}

// Unbatched rounds run one after another, so a ring's send round (1) and recv round (3) must
// not share channels when each peer gets half the pool.
TEST(P2pChannelBase, UnbatchedRingRoundsDisjoint)
{
    constexpr int maxLocalRanks = 4;
    constexpr int pool          = 64;
    constexpr int perPeer       = pool / 2;
    for (int nNodes : {2, 4}) {
        const int  nRanks = nNodes * maxLocalRanks;
        ncclComm_t comm   = nullptr;
        auto       topo   = std::make_unique<ncclTopoSystem>();
        auto       gpu    = std::make_unique<ncclTopoNode>();
        CreateMockComm(comm, *topo, *gpu, "gfx1250", nRanks);
        SetMockNodes(comm, nNodes, nRanks);
        comm->maxLocalRanks       = maxLocalRanks;
        comm->p2pnChannels        = pool;
        comm->p2pnChannelsPerPeer = perPeer;

        std::set<int> sendChannels;
        const uint8_t sendBase = ncclP2pChannelBaseForRound(comm, 1, /*p2pBatchEnable=*/0);
        const uint8_t recvBase = ncclP2pChannelBaseForRound(comm, 3, /*p2pBatchEnable=*/0);
        for (int part = 0; part < perPeer; part++)
            sendChannels.insert(ncclP2pChannelForPart(pool, sendBase, part, perPeer, nNodes, -1));
        int shared = 0;
        for (int part = 0; part < perPeer; part++)
            shared += sendChannels.count(ncclP2pChannelForPart(pool, recvBase, part, perPeer, nNodes, -1));
        EXPECT_EQ(shared, 0) << "nNodes " << nNodes;
        CleanupMockComm(comm);
    }
}

// Below half the pool every unbatched round keeps base = round.
TEST(P2pChannelBase, UnbatchedSmallPerPeerKeepsRoundBase)
{
    constexpr int nNodes        = 4;
    constexpr int maxLocalRanks = 8;
    constexpr int nRanks        = nNodes * maxLocalRanks;
    constexpr int pool          = 32;

    ncclComm_t comm = nullptr;
    auto       topo = std::make_unique<ncclTopoSystem>();
    auto       gpu  = std::make_unique<ncclTopoNode>();
    CreateMockComm(comm, *topo, *gpu, "gfx950", nRanks);
    SetMockNodes(comm, nNodes, nRanks);
    comm->maxLocalRanks = maxLocalRanks;
    comm->p2pnChannels  = pool;

    for (int perPeer : {2, 4, pool / 4}) {
        comm->p2pnChannelsPerPeer = perPeer;
        for (int round = 0; round < nRanks; round++)
            EXPECT_EQ(ncclP2pChannelBaseForRound(comm, round, /*p2pBatchEnable=*/0), round)
                << "perPeer " << perPeer << " round " << round;
    }
    CleanupMockComm(comm);
}

// ncclP2pChannelToPart cannot recover part indices >= nP2pChannels, so a per-peer count
// above the pool silently aliases parts onto each other (see paths.cc). Every case must
// hold this.
void ExpectPoolInvariant(const ResolvedChannels& r)
{
    EXPECT_LE(r.p2pnChannelsPerPeer, r.p2pnChannels)
        << "p2pnChannelsPerPeer " << r.p2pnChannelsPerPeer << " exceeds pool " << r.p2pnChannels;
}

} // namespace

// ---------------------------------------------------------------------------
// Defaults with nothing set in the environment.
// ---------------------------------------------------------------------------

TEST(ChannelDefaults, Gfx942_DefaultsTo64)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx942", /*nRanks=*/8);
    EXPECT_EQ(r.p2pnChannels, kNonGfx1250Default);
    ExpectPoolInvariant(r);
}

TEST(ChannelDefaults, Gfx950_DefaultsTo64)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx950", /*nRanks=*/8);
    EXPECT_EQ(r.p2pnChannels, kNonGfx1250Default);
    ExpectPoolInvariant(r);
}

TEST(ChannelDefaults, Gfx1250_DefaultsToMaxChannels)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx1250", /*nRanks=*/8);
    EXPECT_EQ(r.p2pnChannels, (int)MAXCHANNELS);
    ExpectPoolInvariant(r);
}

// The pool never exceeds the collective channel count it is drawn from, whatever the
// per-arch default allows.
TEST(ChannelDefaults, Gfx1250_PoolFollowsCollectiveChannels)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx1250", /*nRanks=*/8, /*collChannels=*/32);
    EXPECT_EQ(r.p2pnChannels, 32);
    ExpectPoolInvariant(r);
}

// ---------------------------------------------------------------------------
// Saturate resolution. Unset means on for gfx1250 and off elsewhere.
// ---------------------------------------------------------------------------

TEST(ChannelDefaults, Gfx1250_SaturateOnByDefault)
{
    // pow2Down(pool / nRanks), tiling the pool without wrapping. Computed rather than
    // hardcoded: MAXCHANNELS is 512 in an ENABLE_WARP_SPEED build and 256 otherwise.
    const ResolvedChannels r = ResolveP2pChannels("gfx1250", /*nRanks=*/8);
    EXPECT_EQ(r.p2pnChannelsPerPeer, pow2Down(r.p2pnChannels / 8));
    EXPECT_GT(r.p2pnChannelsPerPeer, kInputChannelsPerPeer) << "saturate should raise the per-peer count";
    ExpectPoolInvariant(r);
}

// nRanks=4 so the two paths differ: saturate on would give pow2Down(64/4) = 16, saturate
// off leaves the input 8. At nRanks=8 both are 8 and the case cannot fail.
TEST(ChannelDefaults, Gfx950_SaturateOffByDefault)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx950", /*nRanks=*/4);
    EXPECT_EQ(r.p2pnChannelsPerPeer, kInputChannelsPerPeer);
    ExpectPoolInvariant(r);
}

// Single-node per-peer doubling, gated on nodes[GPU].count == topo->nRanks and on the arch.
// gfx950 because saturate is off there by default and would otherwise overwrite the result.
TEST(ChannelDefaults, Gfx950_SingleNodeDoublesPerPeer)
{
    const ResolvedChannels r =
      ResolveP2pChannels("gfx950", /*nRanks=*/8, kDefaultCollChannels, /*nNodes=*/1, /*allRanksLocal=*/true);
    EXPECT_EQ(r.p2pnChannelsPerPeer, kInputChannelsPerPeer * 2) << "pow2Up(8) * 2";
    ExpectPoolInvariant(r);
}

// The doubling is arch-gated, so an otherwise identical gfx90a job does not get it.
TEST(ChannelDefaults, Gfx90a_SingleNodeDoesNotDoublePerPeer)
{
    const ResolvedChannels r =
      ResolveP2pChannels("gfx90a", /*nRanks=*/8, kDefaultCollChannels, /*nNodes=*/1, /*allRanksLocal=*/true);
    EXPECT_EQ(r.p2pnChannelsPerPeer, kInputChannelsPerPeer);
    ExpectPoolInvariant(r);
}

// Multi-node gfx950 caps. Dead code until the NCCL_MAX_P2P_NCHANNELS opt-in was fixed,
// since they are gated on upper == defaultMax.
TEST(ChannelDefaults, Gfx950_TwoNode16Ranks_CapsTo32)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx950", /*nRanks=*/16, /*collChannels=*/64, /*nNodes=*/2);
    EXPECT_EQ(r.p2pnChannels, 32);
    ExpectPoolInvariant(r);
}

TEST(ChannelDefaults, Gfx950_TwoNodeHalfSubscribed_CapsTo16)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx950", /*nRanks=*/8, /*collChannels=*/64, /*nNodes=*/2);
    EXPECT_EQ(r.p2pnChannels, 16);
    ExpectPoolInvariant(r);
}

// The caps are gfx950-only, so an otherwise identical gfx942 job keeps the full 64.
TEST(ChannelDefaults, Gfx942_TwoNode16Ranks_NotCapped)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx942", /*nRanks=*/16, /*collChannels=*/64, /*nNodes=*/2);
    EXPECT_EQ(r.p2pnChannels, kNonGfx1250Default);
    ExpectPoolInvariant(r);
}

// ---------------------------------------------------------------------------
// Requested values. NCCL_PARAM caches per process, so each of these runs in its own
// process via the isolated runner.
// ---------------------------------------------------------------------------

TEST(ChannelDefaults, Gfx950_RequestedAbove64IsHonored)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "ChannelDefaults_Gfx950_RequestedAbove64",
        []()
        {
            const ResolvedChannels r = ResolveP2pChannels("gfx950", /*nRanks=*/8);
            EXPECT_EQ(r.p2pnChannels, 128);
            ExpectPoolInvariant(r);
        },
        {{"NCCL_MAX_P2P_NCHANNELS", "128"}});
}

TEST(ChannelDefaults, Gfx950_RequestedBelow64IsHonored)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "ChannelDefaults_Gfx950_RequestedBelow64",
        []()
        {
            const ResolvedChannels r = ResolveP2pChannels("gfx950", /*nRanks=*/8);
            EXPECT_EQ(r.p2pnChannels, 32);
            ExpectPoolInvariant(r);
        },
        {{"NCCL_MAX_P2P_NCHANNELS", "32"}});
}

// Single-node doubling raises p2pnChannelsPerPeer; a user max of 1 must still win.
TEST(ChannelDefaults, Gfx1250_Requested1CapsDoubling)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "ChannelDefaults_Gfx1250_Requested1",
        []()
        {
            const ResolvedChannels r =
              ResolveP2pChannels("gfx1250", /*nRanks=*/4, kDefaultCollChannels, /*nNodes=*/1,
                                 /*allRanksLocal=*/true);
            EXPECT_EQ(r.p2pnChannels, 1);
            EXPECT_EQ(r.p2pnChannelsPerPeer, 1);
            ExpectPoolInvariant(r);
        },
        {{"NCCL_MAX_P2P_NCHANNELS", "1"}});
}

TEST(ChannelDefaults, Gfx1250_RequestedOverridesArchDefault)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "ChannelDefaults_Gfx1250_Requested32",
        []()
        {
            const ResolvedChannels r = ResolveP2pChannels("gfx1250", /*nRanks=*/8);
            EXPECT_EQ(r.p2pnChannels, 32);
            // Saturate is still on, so the per-peer count tiles the smaller pool.
            EXPECT_EQ(r.p2pnChannelsPerPeer, 4);
            ExpectPoolInvariant(r);
        },
        {{"NCCL_MAX_P2P_NCHANNELS", "32"}});
}

// Below the arch default, a non-pow2 request takes the existing pow2Up rounding: 48 -> 64.
TEST(ChannelDefaults, Gfx1250_RequestedNonPow2RoundsUp)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "ChannelDefaults_Gfx1250_Requested48",
        []()
        {
            const ResolvedChannels r = ResolveP2pChannels("gfx1250", /*nRanks=*/8);
            EXPECT_EQ(r.p2pnChannels, 64);
            EXPECT_EQ(r.p2pnChannels & (r.p2pnChannels - 1), 0) << "pool must be a power of two";
            ExpectPoolInvariant(r);
        },
        {{"NCCL_MAX_P2P_NCHANNELS", "48"}});
}

TEST(ChannelDefaults, Gfx1250_SaturateCanBeDisabled)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "ChannelDefaults_Gfx1250_SaturateOff",
        []()
        {
            const ResolvedChannels r = ResolveP2pChannels("gfx1250", /*nRanks=*/8);
            EXPECT_EQ(r.p2pnChannels, (int)MAXCHANNELS);
            EXPECT_EQ(r.p2pnChannelsPerPeer, kInputChannelsPerPeer);
            ExpectPoolInvariant(r);
        },
        {{"RCCL_SATURATE_P2P_NCHANNELS", "0"}});
}

TEST(ChannelDefaults, Gfx950_SaturateCanBeEnabled)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "ChannelDefaults_Gfx950_SaturateOn",
        []()
        {
            // pow2Down(64 / 4 ranks) = 16, distinct from the unsaturated input of 8.
            const ResolvedChannels r = ResolveP2pChannels("gfx950", /*nRanks=*/4);
            EXPECT_EQ(r.p2pnChannels, kNonGfx1250Default);
            EXPECT_EQ(r.p2pnChannelsPerPeer, 16);
            ExpectPoolInvariant(r);
        },
        {{"RCCL_SATURATE_P2P_NCHANNELS", "1"}});
}

// ---------------------------------------------------------------------------
// maxP2pPeers as the saturate divisor: the pool is split among declared peers,
// not among every rank.
// ---------------------------------------------------------------------------

TEST(ChannelDefaults, Gfx1250_SaturateDividesByMaxP2pPeers)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx1250", /*nRanks=*/8, kDefaultCollChannels,
                                                  /*nNodes=*/1, /*allRanksLocal=*/false, /*maxP2pPeers=*/2);
    EXPECT_EQ(r.p2pnChannelsPerPeer, pow2Down(r.p2pnChannels / 2));
    EXPECT_GT(r.p2pnChannelsPerPeer, pow2Down(r.p2pnChannels / 8)) << "must not divide by nRanks";
    ExpectPoolInvariant(r);
}

// Anchor: the unset path resolves maxP2pPeers to nRanks, so it must match the legacy result.
TEST(ChannelDefaults, Gfx1250_MaxP2pPeersEqualsNRanks_MatchesLegacy)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx1250", /*nRanks=*/8, kDefaultCollChannels,
                                                  /*nNodes=*/1, /*allRanksLocal=*/false, /*maxP2pPeers=*/8);
    EXPECT_EQ(r.p2pnChannelsPerPeer, pow2Down(r.p2pnChannels / 8));
    ExpectPoolInvariant(r);
}

// One peer takes the whole pool. The pool invariant still has to hold at the extreme.
TEST(ChannelDefaults, Gfx1250_MaxP2pPeersOne_TakesWholePoolPerPeer)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx1250", /*nRanks=*/8, kDefaultCollChannels,
                                                  /*nNodes=*/1, /*allRanksLocal=*/false, /*maxP2pPeers=*/1);
    EXPECT_EQ(r.p2pnChannelsPerPeer, r.p2pnChannels);
    ExpectPoolInvariant(r);
}

// The divisor is not a gfx1250 special case: it applies wherever saturate is on.
TEST(ChannelDefaults, Gfx950_SaturateOnWithMaxP2pPeers)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "ChannelDefaults_Gfx950_SaturateOnMaxP2pPeers4",
        []()
        {
            // pow2Down(64 / 4 peers) = 16; the nRanks divisor would give 8.
            const ResolvedChannels r = ResolveP2pChannels("gfx950", /*nRanks=*/8, kDefaultCollChannels,
                                                          /*nNodes=*/1, /*allRanksLocal=*/false,
                                                          /*maxP2pPeers=*/4);
            EXPECT_EQ(r.p2pnChannels, kNonGfx1250Default);
            EXPECT_EQ(r.p2pnChannelsPerPeer, 16);
            ExpectPoolInvariant(r);
        },
        {{"RCCL_SATURATE_P2P_NCHANNELS", "1"}});
}

// Negative control: with saturate off, maxP2pPeers must not leak into the per-peer count.
TEST(ChannelDefaults, Gfx950_SaturateOff_MaxP2pPeersIgnored)
{
    const ResolvedChannels r = ResolveP2pChannels("gfx950", /*nRanks=*/4, kDefaultCollChannels,
                                                  /*nNodes=*/1, /*allRanksLocal=*/false, /*maxP2pPeers=*/1);
    EXPECT_EQ(r.p2pnChannelsPerPeer, kInputChannelsPerPeer);
    ExpectPoolInvariant(r);
}

TEST(ChannelDefaults, Gfx1250_CopyEngineDoesNotChangeCommunicatorChannels)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "ChannelDefaults_Gfx1250_CopyEngineKeepsChannels",
        []()
        {
            const ResolvedChannels r = ResolveP2pChannels("gfx1250", /*nRanks=*/8);
            EXPECT_EQ(r.p2pnChannels, (int)MAXCHANNELS);
            EXPECT_EQ(r.p2pnChannelsPerPeer, pow2Down(r.p2pnChannels / 8));
            ExpectPoolInvariant(r);
        },
        {{"NCCL_P2P_USE_CUDA_MEMCPY", "1"}});
}

} // namespace RcclUnitTesting
