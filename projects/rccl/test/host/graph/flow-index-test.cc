/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host side of NCCL 2.32.6 "Flow: distinguish FIFO slots, slices and peer indices". connect.cc records a Flow
// connection index for every tree edge (device.h); genk_runtime.cc copies them into ncclGenkTree, and the genk
// kernels use index - ncclFlowTreeIndexChild0 as their per-part connection (all_reduce.cuh). Index 0 is the
// symmetric ring. Both ends of an edge must use the same index, or they alias each other's persistent Flow state.

#include <gtest/gtest.h>

#include <memory>
#include <set>
#include <type_traits>
#include <vector>

#include "fakes/graph_fakes.h"
#include "fakes/param_redirect.h"

#include CONNECT_CC_PATH

#include "TopoScene.h"

static_assert(ncclFlowTreeIndexChild0 == 1 && ncclFlowTreeIndexChild1 == 2 && ncclFlowTreeIndexIntra == 3,
              "index 0 is the ring; tree edges follow it");
static_assert(ncclFlowTreeIndexCount == 1 + NCCL_MAX_TREE_ARITY, "one ring index plus one per down slot");
static_assert(std::is_same<decltype(ncclTree::downIndices), int[NCCL_MAX_TREE_ARITY]>::value, "");
static_assert(std::is_same<decltype(ncclGenkTree::downGinIndices), int[2]>::value, "");
static_assert(std::is_same<decltype(ncclGenkTree::upIndex), decltype(ncclGenkTree::downLsaIndex)>::value, "");
// sym_kernels.h: genk tree processors have MaxPeers = ncclGenkTreeConnectionsPerPart and subtract Child0.
static_assert(ncclGenkTreeConnectionsPerPart == ncclFlowTreeIndexCount - ncclFlowTreeIndexChild0, "");
static_assert(ncclGenkTreeConnectionsPerPart <= NCCL_FLOW_MAX_PEERS, "");
static_assert(ncclGenkTreeConnections == ncclGenkTreeParts * ncclGenkTreeConnectionsPerPart, "");
// Slices divide the ncclFlowFifoSlots slots; a Ring Simple FIFO holds two chunks of ncclGenkRingSlicesPerChunk.
static_assert(ncclGenkRingSimpleFifoSlices == 4 && ncclGenkRingSimpleFifoSlices == 2 * ncclGenkRingSlicesPerChunk &&
              ncclFlowFifoSlots % ncclGenkRingSimpleFifoSlices == 0, "");
static_assert(ncclGenkRingLLFifoSlices == ncclFlowFifoSlots && ncclGenkRingLL128FifoSlices == ncclFlowFifoSlots &&
              ncclGenkTreeFifoSlices == ncclFlowFifoSlots, "LL, LL128 and Tree slices are one slot each");
// Buffers are sized per physical slot: stepSize = channelSize / (ncclFlowFifoSlots * nParts * MaxPeers).
constexpr size_t StepSize(size_t channelSize, int nParts, int maxPeers) {
  return channelSize % ((size_t)ncclFlowFifoSlots * nParts * maxPeers) != 0
           ? 0
           : channelSize / ((size_t)ncclFlowFifoSlots * nParts * maxPeers);
}
constexpr int kTP = ncclGenkTreeParts, kTC = ncclGenkTreeConnectionsPerPart;
static_assert(StepSize(ncclGenkRingSimpleChannelSize, 1, 1) * (ncclFlowFifoSlots / ncclGenkRingSimpleFifoSlices) *
                  ncclGenkRingSlicesPerChunk == (2 << 20), "a Ring Simple chunk is two 1 MiB slices of two slots");
static_assert(StepSize(ncclGenkTreeSimpleChannelSize, kTP, kTC) == ncclGenkTreeSimpleSliceBytes, "");
static_assert(StepSize(ncclGenkRingLLChannelWireBytes, 1, 1) == 2 * ncclGenkRingLLChunkPayloadBytes, "");
static_assert(StepSize(ncclGenkTreeLLChannelWireBytes, kTP, kTC) == 2 * ncclGenkTreeLLChunkPayloadBytes, "");
static_assert(StepSize(ncclGenkRingLL128ChannelWireBytes, 1, 1) == ncclGenkLL128SlotSize, "");
static_assert(StepSize(ncclGenkTreeLL128ChannelWireBytes, kTP, kTC) == ncclGenkLL128SlotSize, "");
static_assert(ncclGenkLL128SlotSize % NCCL_LL128_LINESIZE == 0, "");

namespace {
using namespace topo_scene;
using Trees = std::vector<std::vector<ncclTree>>; // [rank][channel], as each rank's connect step left it

// Each down edge is matched by the child's up edge with the same index, and vice versa; a rank never gives two
// children one index; only `allowed` indices appear. Returns the number of edges.
int ExpectReciprocal(const Trees& trees, const std::set<int>& allowed) {
  int ups = 0, downs = 0;
  for (int r = 0; r < (int)trees.size(); r++) {
    for (int c = 0; c < (int)trees[r].size(); c++) {
      const ncclTree& t = trees[r][c];
      std::set<int> used;
      ups += t.up != -1;
      for (int x = 0; x < NCCL_MAX_TREE_ARITY; x++) {
        int const d = t.down[x];
        if (d == -1) continue;
        downs++;
        EXPECT_TRUE(allowed.count(t.downIndices[x]) && used.insert(t.downIndices[x]).second) << r << "/" << c;
        EXPECT_EQ(r, trees[d][c].up) << "rank " << r << " channel " << c << " child " << d;
        EXPECT_EQ(t.downIndices[x], trees[d][c].upIndex) << "rank " << r << " channel " << c << " child " << d;
      }
    }
  }
  EXPECT_EQ(ups, downs);
  return downs;
}

class FlowTreeIndexMicrotest : public ::testing::Test {
 protected:
  std::unique_ptr<ncclComm> comm_ = std::make_unique<ncclComm>();
  std::unique_ptr<ncclSharedResources> shared_ = std::make_unique<ncclSharedResources>();
  std::unique_ptr<ncclTopoGraph[]> graphStore_{new ncclTopoGraph[NCCL_NUM_ALGORITHMS]()};
  ncclTopoGraph* graphs_[NCCL_NUM_ALGORITHMS];
  SystemPtr system_;
  std::vector<int> rankToNode_, rankToLocalRank_;

  void SetUp() override {
    ResetGraphFakes();
    for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) graphs_[a] = &graphStore_[a];
    comm_->sharedRes = shared_.get();
    shared_->owner = comm_.get();
    comm_->config.maxCTAs = MAXCHANNELS;
    comm_->config.minCTAs = 1;
  }
  void TearDown() override { ResetGraphFakes(); }

  void Use(int nGpus, int nNodes) {
    system_ = BuildWithPaths(XgmiSystem(nGpus));
    comm_->topo = system_.get();
    comm_->nRanks = nGpus * nNodes;
    comm_->nNodes = nNodes;
    comm_->localRanks = comm_->maxLocalRanks = nGpus;
    rankToNode_.resize(comm_->nRanks);
    rankToLocalRank_.resize(comm_->nRanks);
    for (int r = 0; r < comm_->nRanks; r++) {
      rankToNode_[r] = r / nGpus;
      rankToLocalRank_[r] = r % nGpus;
    }
    comm_->rankToNode = rankToNode_.data();
    comm_->rankToLocalRank = rankToLocalRank_.data();
  }

  // Runs connect as every rank in turn, from cleared trees.
  template <typename Connect>
  Trees EveryRank(int nChannels, Connect connect) {
    Trees trees(comm_->nRanks);
    for (int r = 0; r < comm_->nRanks; r++) {
      comm_->rank = r;
      comm_->node = rankToNode_[r];
      for (int c = 0; c < nChannels; c++) {
        ncclTree& t = comm_->channels[c].tree;
        t.up = t.upIndex = -1;
        for (int i = 0; i < NCCL_MAX_TREE_ARITY; i++) t.down[i] = t.downIndices[i] = -1;
      }
      EXPECT_EQ(ncclSuccess, connect()) << "rank " << r;
      for (int c = 0; c < nChannels; c++) trees[r].push_back(comm_->channels[c].tree);
    }
    return trees;
  }

  // Node n's ranks are 2n and 2n+1. Even channels lead with 2n (parent and child1) and odd ones with 2n+1.
  void NodeRoles(int nNodes, int nChannels) {
    parent_.clear(), child0_.clear(), child1_.clear();
    for (int c = 0; c < nChannels; c++) {
      for (int n = 0; n < nNodes; n++) {
        parent_.push_back(2 * n + c % 2);
        child0_.push_back(2 * n + 1 - c % 2);
        child1_.push_back(2 * n + c % 2);
      }
    }
  }
  std::vector<int> parent_, child0_, child1_;
};

// connectTrees puts the two binary trees on channels 0 and 1. [RCCL] connectRailOptimizedTrees builds four trees on
// channels 0-3 and swaps channel pairs on odd-parity nodes; the indices must follow the edges.
TEST_F(FlowTreeIndexMicrotest, ConnectTrees_BothEndsOfEveryInterNodeEdgeAgreeOnTheChildIndex) {
  for (bool rail : {false, true}) {
    for (int compact : {0, 1}) {
      for (int nNodes : {4, 7}) {
        g_params["TREE_COMPACT"] = compact;
        Use(2, nNodes);
        int const nTrees = rail ? 4 : 2;
        comm_->nChannels = rail ? 4 : 1;
        NodeRoles(nNodes, comm_->nChannels);
        Trees trees = EveryRank(nTrees, [&] {
          return rail ? connectRailOptimizedTrees(comm_.get(), parent_.data(), child0_.data(), child1_.data())
                      : connectTrees(comm_.get(), parent_.data(), child0_.data(), child1_.data(),
                                     nullptr, /*maxChannels=*/64);
        });
        EXPECT_EQ(nTrees * (nNodes - 1), ExpectReciprocal(trees, {ncclFlowTreeIndexChild0, ncclFlowTreeIndexChild1}))
            << "rail " << rail << " nNodes " << nNodes << " compact " << compact;
      }
    }
  }
}

TEST_F(FlowTreeIndexMicrotest, Preset_IntraNodeChainUsesTheIntraIndexAtBothEnds) {
  Use(4, 1);
  comm_->nChannels = 2;
  const std::vector<std::vector<int>> rows[] = {{{0, 1, 2, 3}, {3, 2, 1, 0}}, {{0, 1, 2, 3}, {2, 1, 0, 3}},
                                                {{1, 0, 2, 3}, {0, 1, 2, 3}}};
  const int algos[] = {NCCL_ALGO_RING, NCCL_ALGO_TREE, NCCL_ALGO_COLLNET_CHAIN};
  for (int a = 0; a < 3; a++) {
    graphs_[algos[a]]->nChannels = 2;
    for (int c = 0; c < 2; c++) {
      for (int i = 0; i < 4; i++) graphs_[algos[a]]->intra[c * 4 + i] = rows[a][c][i];
    }
  }
  Trees trees = EveryRank(2, [&] {
    ncclTopoRanks ranks = {};
    return ncclTopoPreset(comm_.get(), graphs_, &ranks);
  });
  EXPECT_EQ(2 * 3, ExpectReciprocal(trees, {ncclFlowTreeIndexIntra}));
}

}  // namespace
