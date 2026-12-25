/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/graph/connect.cc: per-rank presets from the search graphs, and the
// cross-node ring, tree, CollNet and NVLS wiring done in ncclTopoPostset. The ConnectMicrotest cases run
// ncclTopoPreset and ncclTopoPostset back to back over every rank of one node.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "ScopedHook.h"
#include "fakes/graph_fakes.h"
#include "fakes/param_redirect.h"

#include "alloc.h"

// Postset's scratch arrays, tracked from ncclCalloc to free so a test can see what an error path leaves behind.
// While g_failCallocIn names a function, every ncclCalloc it makes fails; null means none does.
static std::set<void*> g_postsetLive;
static int g_postsetAllocs = 0;
static const char* g_failCallocIn = nullptr;
template <typename T>
static ncclResult_t MicroCalloc(T** ptr, size_t nelem, const char* file, int line, const char* fn) {
  if (g_failCallocIn != nullptr && std::strcmp(fn, g_failCallocIn) == 0) return ncclSystemError;
  ncclResult_t res = ncclCallocDebug(ptr, nelem, file, line, fn, true);
  if (res == ncclSuccess && std::strcmp(fn, "ncclTopoPostset") == 0) {
    g_postsetLive.insert(*ptr);
    g_postsetAllocs++;
  }
  return res;
}
static void MicroFree(void* p) {
  g_postsetLive.erase(p);
  std::free(p);
}
#undef ncclCalloc
#define ncclCalloc(ptr, nelem) MicroCalloc(ptr, nelem, __FILE__, __LINE__, __func__)
#define free(p) MicroFree(p)

#include CONNECT_CC_PATH

#undef free

// The real ring generator, for the ConnectMicrotest cases; graph_fakes.cc owns the global generateRings.
namespace real_graph_gen {
#include RCCL_GRAPH_GEN_CC_PATH
}  // namespace real_graph_gen

#include "TopoScene.h"

using namespace topo_scene;

namespace {

class GraphConnectMicrotest : public ::testing::Test {
 protected:
  std::unique_ptr<ncclComm> comm_ = std::make_unique<ncclComm>();
  std::unique_ptr<ncclSharedResources> shared_ = std::make_unique<ncclSharedResources>();
  std::unique_ptr<ncclTopoGraph[]> graphStore_{new ncclTopoGraph[NCCL_NUM_ALGORITHMS]()};
  ncclTopoGraph* graphs_[NCCL_NUM_ALGORITHMS];
  SystemPtr system_;
  std::vector<ncclPeerInfo> peers_;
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

  // nNodes nodes of nGpus each, ranks node-major; the topology is one node's GPUs.
  void Use(int nGpus, int nNodes = 1, int rank = 0, const std::string& gcn = "gfx942") {
    system_ = BuildWithPaths(XgmiSystem(nGpus, 1, false, gcn));
    comm_->topo = system_.get();
    comm_->rank = rank;
    comm_->nRanks = nGpus * nNodes;
    comm_->nNodes = nNodes;
    comm_->node = rank / nGpus;
    comm_->localRanks = comm_->maxLocalRanks = nGpus;
    peers_.assign(comm_->nRanks, {});
    for (auto& peer : peers_) peer.fabricInfo.clusterUuid[0] = 1;
    comm_->peerInfo = peers_.data();
    rankToNode_.resize(comm_->nRanks);
    rankToLocalRank_.resize(comm_->nRanks);
    for (int r = 0; r < comm_->nRanks; r++) {
      rankToNode_[r] = r / nGpus;
      rankToLocalRank_[r] = r % nGpus;
    }
    comm_->rankToNode = rankToNode_.data();
    comm_->rankToLocalRank = rankToLocalRank_.data();
  }

  void Intra(int algo, const std::vector<std::vector<int>>& channels) {
    ncclTopoGraph* graph = graphs_[algo];
    graph->nChannels = channels.size();
    for (size_t c = 0; c < channels.size(); c++) {
      for (size_t i = 0; i < channels[c].size(); i++) graph->intra[c * channels[c].size() + i] = channels[c][i];
    }
  }

  ncclTopoRanks Preset(ncclResult_t expect = ncclSuccess) {
    ncclTopoRanks ranks = {};
    EXPECT_EQ(expect, ncclTopoPreset(comm_.get(), graphs_, &ranks));
    return ranks;
  }

  // What ncclTopoPreset leaves in every channel before the rings and trees are connected.
  void ResetChannels() {
    for (int c = 0; c < MAXCHANNELS; c++) {
      ncclChannel* channel = comm_->channels + c;
      channel->ring.prev = channel->ring.next = channel->tree.up = channel->collnetChain.up = -1;
      for (int i = 0; i < NCCL_MAX_TREE_ARITY; i++) channel->tree.down[i] = channel->collnetChain.down[i] = -1;
    }
  }

  // Presets of every rank with node n's ranks in order on even channels and reversed on odd ones. The tree and
  // CollNet chain graphs of this rank's node get the same rows, as ncclTopoPreset would have used.
  std::vector<ncclTopoRanks> AllRanks(int nGpus, int nNodes, int nChannels) {
    int myBase = comm_->rank / nGpus * nGpus;
    // The searched ring and tree graphs hold the preset channels; NCCL 2.32.6 ncclTopoPostset divides by them to
    // get nCtasPerChannel. Keep a count a test set explicitly.
    for (int algo : {NCCL_ALGO_RING, NCCL_ALGO_TREE}) {
      if (graphs_[algo]->nChannels == 0) graphs_[algo]->nChannels = nChannels;
    }
    for (int algo : {NCCL_ALGO_TREE, NCCL_ALGO_COLLNET_CHAIN}) {
      for (int c = 0; c < nChannels; c++) {
        for (int i = 0; i < nGpus; i++) graphs_[algo]->intra[c * nGpus + i] = myBase + (c % 2 ? nGpus - 1 - i : i);
      }
    }
    std::vector<ncclTopoRanks> all(nGpus * nNodes);
    for (int r = 0; r < nGpus * nNodes; r++) {
      ncclTopoRanks& t = all[r];
      t.nChannels = nChannels;
      t.mnnvlEnabled = comm_->MNNVL;
      t.crossCliqueEnabled = comm_->MNNVL && ncclParamMNNVLCrossClique();
      for (int c = 0; c < MAXCHANNELS; c++) {
        t.ringNext[c] = t.ringPrev[c] = t.ringSend[c] = t.ringRecv[c] = -1;
        t.treeToParent[c] = t.treeToChild0[c] = t.treeToChild1[c] = -1;
      }
      int base = r / nGpus * nGpus;
      for (int c = 0; c < nChannels; c++) {
        std::vector<int> order;
        for (int i = 0; i < nGpus; i++) order.push_back(base + (c % 2 ? nGpus - 1 - i : i));
        int i = 0;
        while (order[i] != r) i++;
        t.ringRecv[c] = order[0];
        t.ringSend[c] = order[nGpus - 1];
        t.ringPrev[c] = i == 0 ? -1 : order[i - 1];
        t.ringNext[c] = i == nGpus - 1 ? -1 : order[i + 1];
        t.treeToParent[c] = order[0];
        t.treeToChild0[c] = order[nGpus > 1 ? 1 : 0];
        t.treeToChild1[c] = order[0];
      }
    }
    return all;
  }

  ncclResult_t Postset(std::vector<ncclTopoRanks>& all, int nc, std::vector<int>& rings, ncclComm* parent = nullptr) {
    std::vector<ncclTopoRanks*> ptrs;
    for (ncclTopoRanks& t : all) ptrs.push_back(&t);
    std::vector<int> firstRanks;
    for (int n = 0; n < comm_->nNodes; n++) firstRanks.push_back(n * comm_->nRanks / comm_->nNodes);
    rings.assign(MAXCHANNELS * comm_->nRanks, -1);
    return ncclTopoPostset(comm_.get(), firstRanks.data(), nullptr, ptrs.data(), rings.data(), graphs_, parent, nc);
  }

  std::vector<int> Ring(const std::vector<int>& rings, int c) {
    return std::vector<int>(rings.begin() + c * comm_->nRanks, rings.begin() + (c + 1) * comm_->nRanks);
  }
};

// --- ncclTopoPreset

TEST_F(GraphConnectMicrotest, Preset_RingTreeAndChainNeighboursFromTheIntraOrder) {
  Use(4, 1, 1);
  comm_->nChannels = 2;
  Intra(NCCL_ALGO_RING, {{0, 1, 2, 3}, {3, 2, 1, 0}});
  Intra(NCCL_ALGO_TREE, {{0, 1, 2, 3}, {2, 1, 0, 3}});
  graphs_[NCCL_ALGO_TREE]->pattern = NCCL_TOPO_PATTERN_BALANCED_TREE;
  Intra(NCCL_ALGO_COLLNET_CHAIN, {{1, 0, 2, 3}, {0, 1, 2, 3}});
  graphs_[NCCL_ALGO_RING]->crossNic = 2;

  ncclTopoRanks t = Preset();

  EXPECT_EQ(2, t.crossNicRing);
  EXPECT_EQ(2, t.nChannels);
  EXPECT_EQ(std::vector<int>({0, 3, 0, 2}),
            std::vector<int>({t.ringRecv[0], t.ringSend[0], t.ringPrev[0], t.ringNext[0]}));
  EXPECT_EQ(std::vector<int>({3, 0, 2, 0}),
            std::vector<int>({t.ringRecv[1], t.ringSend[1], t.ringPrev[1], t.ringNext[1]}));
  EXPECT_EQ(-1, t.ringNext[2]);
  EXPECT_EQ(std::vector<int>({0, 1, 0}), std::vector<int>({t.treeToParent[0], t.treeToChild0[0], t.treeToChild1[0]}));
  EXPECT_EQ(std::vector<int>({2, 1, 2}), std::vector<int>({t.treeToParent[1], t.treeToChild0[1], t.treeToChild1[1]}));
  ncclChannel* ch = comm_->channels;
  EXPECT_EQ(0, ch[0].tree.up);
  EXPECT_EQ(2, ch[0].tree.down[0]);
  EXPECT_EQ(2, ch[1].tree.up);
  EXPECT_EQ(0, ch[1].tree.down[0]);
  EXPECT_EQ(4, ch[0].collnetChain.up);  // first in the chain: up is the network
  EXPECT_EQ(0, ch[0].collnetChain.down[0]);
  EXPECT_EQ(0, ch[1].collnetChain.up);
  EXPECT_EQ(2, ch[2].tree.down[0]);  // channels 2-3 duplicate 0-1
  EXPECT_EQ(0, ch[3].collnetChain.up);
  EXPECT_EQ(-1, ch[4].tree.up);
  EXPECT_EQ(-1, ch[4].collnetDirect.heads[0]);
}

TEST_F(GraphConnectMicrotest, Preset_EndsOfTheOrderHaveNoIntraNeighbour) {
  Use(3, 1, 0);
  comm_->nChannels = 1;
  Intra(NCCL_ALGO_RING, {{0, 1, 2}});
  Intra(NCCL_ALGO_TREE, {{0, 1, 2}});
  Intra(NCCL_ALGO_COLLNET_CHAIN, {{2, 1, 0}});

  ncclTopoRanks t = Preset();

  EXPECT_EQ(-1, t.ringPrev[0]);
  EXPECT_EQ(1, t.ringNext[0]);
  EXPECT_EQ(-1, comm_->channels[0].tree.up);
  EXPECT_EQ(-1, comm_->channels[0].collnetChain.down[0]);
  comm_->rank = 2;
  t = Preset();
  EXPECT_EQ(-1, t.ringNext[0]);
  EXPECT_EQ(-1, comm_->channels[0].tree.down[0]);
}

TEST_F(GraphConnectMicrotest, Preset_TreePatternPicksTheChildRanks) {
  Use(3, 1, 0);
  comm_->nChannels = 1;
  Intra(NCCL_ALGO_RING, {{0, 1, 2}});
  Intra(NCCL_ALGO_TREE, {{2, 0, 1}});
  struct Case {
    int pattern, child0, child1;
  } cases[] = {
    {NCCL_TOPO_PATTERN_TREE, 2, 2}, {NCCL_TOPO_PATTERN_SPLIT_TREE, 0, 0}, {NCCL_TOPO_PATTERN_BALANCED_TREE, 0, 2}
  };

  for (const Case& c : cases) {
    graphs_[NCCL_ALGO_TREE]->pattern = c.pattern;
    ncclTopoRanks t = Preset();
    EXPECT_EQ(2, t.treeToParent[0]) << c.pattern;
    EXPECT_EQ(c.child0, t.treeToChild0[0]) << c.pattern;
    EXPECT_EQ(c.child1, t.treeToChild1[0]) << c.pattern;
  }
}

TEST_F(GraphConnectMicrotest, Preset_NvlsHeadsAreTheDistinctFirstRanks) {
  Use(2, 1, 0);
  comm_->nChannels = 1;
  Intra(NCCL_ALGO_RING, {{0, 1}});
  Intra(NCCL_ALGO_TREE, {{0, 1}});
  Intra(NCCL_ALGO_NVLS, {{0, 1}, {1, 0}, {0, 1}});

  ncclTopoRanks t = Preset();

  ASSERT_EQ(2, t.nvlsHeadNum);
  EXPECT_EQ(0, t.nvlsHeads[0]);
  EXPECT_EQ(1, t.nvlsHeads[1]);
  EXPECT_EQ(-1, t.nvlsHeads[2]);
  EXPECT_EQ(1, comm_->nvlsHeads[1]);
}

TEST_F(GraphConnectMicrotest, Preset_RejectsIncompleteInputs) {
  Use(2, 1, 0);
  comm_->nChannels = 1;
  Intra(NCCL_ALGO_RING, {{0, 1}});
  Intra(NCCL_ALGO_TREE, {{0, 1}});
  ncclTopoRanks t;

  EXPECT_EQ(ncclInvalidArgument, ncclTopoPreset(nullptr, graphs_, &t));
  EXPECT_EQ(ncclInvalidArgument, ncclTopoPreset(comm_.get(), graphs_, nullptr));
  comm_->topo = nullptr;
  Preset(ncclInternalError);
  EXPECT_TRUE(Logged("TopoPreset: Communicator state is incomplete"));
  comm_->topo = system_.get();

  for (int n : {0, MAXCHANNELS + 1}) {
    comm_->nChannels = n;
    Preset(ncclInvalidUsage);
  }
  EXPECT_TRUE(Logged("TopoPreset: invalid nChannels=0 should be [1,"));
  comm_->nChannels = 2;
  Preset(ncclInternalError);
  EXPECT_TRUE(Logged("graph channel count smaller than comm->nChannels"));
  Intra(NCCL_ALGO_RING, {{0, 1}, {1, 0}});
  Preset(ncclInternalError);  // the tree graph is still short
  Intra(NCCL_ALGO_RING, {{0, 1}});
  comm_->nChannels = 1;

  graphs_[NCCL_ALGO_TREE] = nullptr;
  Preset(ncclInternalError);
  EXPECT_TRUE(Logged("Required topology graphs (Ring/Tree) are missing"));
  graphs_[NCCL_ALGO_TREE] = &graphStore_[NCCL_ALGO_TREE];
  graphs_[NCCL_ALGO_RING] = nullptr;
  Preset(ncclInternalError);
  graphs_[NCCL_ALGO_RING] = &graphStore_[NCCL_ALGO_RING];

  comm_->rank = 5;
  Preset(ncclInternalError);
  EXPECT_TRUE(Logged("Local rank 5 not found in intra-node graph"));
  comm_->rank = 0;

  system_->nodes[GPU].count = 0;
  Preset(ncclInternalError);
  system_->nodes[GPU].count = 2;
  EXPECT_TRUE(Logged("TopoPreset: invalid localRanks=0"));
}

TEST_F(GraphConnectMicrotest, Preset_IntraGraphGenPermutesChannelZerosRing) {
  Use(4, 1, 0);
  comm_->nChannels = 2;
  Intra(NCCL_ALGO_RING, {{0, 1, 2, 3}, {3, 3, 3, 3}});
  Intra(NCCL_ALGO_TREE, {{0, 1, 2, 3}, {0, 1, 2, 3}});
  g_params["RCCL_INTRA_GRAPH_GEN"] = 1;
  ScopedHook generateRings(g_generateRings, [](int n, uint32_t nChannels, int* order) {
    const int orders[2][4] = {{0, 1, 2, 3}, {2, 0, 3, 1}};
    for (uint32_t c = 0; c < nChannels; c++) {
      for (int i = 0; i < n; i++) order[c * n + i] = orders[c][i];
    }
    return ncclSuccess;
  });

  ncclTopoRanks t = Preset();

  EXPECT_EQ(std::vector<int>({2, 0, 3, 1}),
            std::vector<int>(graphs_[NCCL_ALGO_RING]->intra + 4, graphs_[NCCL_ALGO_RING]->intra + 8));
  EXPECT_EQ(2, t.ringRecv[1]);
  EXPECT_EQ(2, t.ringPrev[1]);
  EXPECT_EQ(3, t.ringNext[1]);
  EXPECT_EQ(-1, t.ringPrev[0]);  // channel 0 stays open at the node ends
}

TEST_F(GraphConnectMicrotest, Preset_InterGraphGenClosesEachRingAtItsCut) {
  Use(4, 1, 0);
  comm_->nChannels = 1;
  Intra(NCCL_ALGO_RING, {{0, 1, 2, 3}});
  Intra(NCCL_ALGO_TREE, {{0, 1, 2, 3}});
  g_params["RCCL_INTRA_GRAPH_GEN"] = 1;
  g_params["RCCL_INTER_GRAPH_GEN"] = 1;
  ScopedHook findRingCutIndices(g_findRingCutIndices, [](int nChannels, int, const int*, int* cut) {
    for (int c = 0; c < nChannels; c++) cut[c] = 1;
  });

  ncclTopoRanks t = Preset();

  EXPECT_EQ(2, t.ringRecv[0]);  // the ring leaves after index 1 and comes back in at index 2
  EXPECT_EQ(1, t.ringSend[0]);
  EXPECT_EQ(3, t.ringPrev[0]);  // wraps inside the node
  EXPECT_EQ(1, t.ringNext[0]);
}

TEST_F(GraphConnectMicrotest, Preset_Gfx11And12KeepOneRingOrderUnlessP2pIsOff) {
  for (const char* gcn : {"gfx1100", "gfx1201"}) {
    Use(4, 1, 0, gcn);
    comm_->nChannels = 2;
    Intra(NCCL_ALGO_RING, {{0, 1, 2, 3}, {3, 3, 3, 3}});
    Intra(NCCL_ALGO_TREE, {{0, 1, 2, 3}, {0, 1, 2, 3}});
    g_params["RCCL_INTRA_GRAPH_GEN"] = 1;
    g_generateRings = [](int n, uint32_t nChannels, int* order) {
      for (uint32_t c = 0; c < nChannels; c++) {
        for (int i = 0; i < n; i++) order[c * n + i] = (i + c) % n;
      }
      return ncclSuccess;
    };

    Preset();
    EXPECT_EQ(std::vector<int>({0, 1, 2, 3}),
              std::vector<int>(graphs_[NCCL_ALGO_RING]->intra + 4, graphs_[NCCL_ALGO_RING]->intra + 8))
      << gcn;

    g_params.erase("RCCL_INTRA_GRAPH_GEN");
    g_params["P2P_DISABLE"] = 1;  // P2P off turns graph generation on, with diverse rings
    Intra(NCCL_ALGO_RING, {{0, 1, 2, 3}, {3, 3, 3, 3}});
    Preset();
    EXPECT_EQ(std::vector<int>({1, 2, 3, 0}),
              std::vector<int>(graphs_[NCCL_ALGO_RING]->intra + 4, graphs_[NCCL_ALGO_RING]->intra + 8))
      << gcn;
    g_params.clear();

    comm_->p2pBlocked = true;  // P2P off for some pairs only: no graph generation, the rings stay as computed
    Intra(NCCL_ALGO_RING, {{0, 1, 2, 3}, {3, 3, 3, 3}});
    Preset();
    EXPECT_EQ(std::vector<int>({3, 3, 3, 3}),
              std::vector<int>(graphs_[NCCL_ALGO_RING]->intra + 4, graphs_[NCCL_ALGO_RING]->intra + 8))
      << gcn;

    comm_->p2pAllBlocked = true;  // P2P off everywhere because of the IPC mode or peer access: the same graphs
    Intra(NCCL_ALGO_RING, {{0, 1, 2, 3}, {3, 3, 3, 3}});
    Preset();
    EXPECT_EQ(std::vector<int>({1, 2, 3, 0}),
              std::vector<int>(graphs_[NCCL_ALGO_RING]->intra + 4, graphs_[NCCL_ALGO_RING]->intra + 8))
      << gcn;
    comm_->p2pBlocked = comm_->p2pAllBlocked = false;
  }
}

TEST_F(GraphConnectMicrotest, Preset_GraphGenFailureIsReturned) {
  Use(2, 1, 0);
  comm_->nChannels = 1;
  Intra(NCCL_ALGO_RING, {{0, 1}});
  Intra(NCCL_ALGO_TREE, {{0, 1}});
  g_params["RCCL_INTRA_GRAPH_GEN"] = 1;
  ScopedHook generateRings(g_generateRings, [](int, uint32_t, int*) { return ncclInternalError; });

  Preset(ncclInternalError);
}

TEST_F(GraphConnectMicrotest, Preset_OverHalfTheChannelsAreNotDuplicated) {
  Use(2, 1, 0);
  int n = MAXCHANNELS / 2 + 1;
  comm_->nChannels = n;
  std::vector<std::vector<int>> rings(n, std::vector<int>({1, 0}));
  Intra(NCCL_ALGO_RING, rings);
  Intra(NCCL_ALGO_TREE, rings);

  Preset();

  EXPECT_EQ(1, comm_->channels[0].tree.up);
  EXPECT_EQ(1, comm_->channels[n - 1].tree.up);
  EXPECT_EQ(-1, comm_->channels[n].tree.up);  // a copy would run past MAXCHANNELS
}

// --- Tree strings

TEST_F(GraphConnectMicrotest, IsRankHere_FindsWholeNumbersInTheRange) {
  const char* s = "(0(1)(23))";
  int len = strlen(s);

  EXPECT_TRUE(isRankHere(s, 0, len, 23));
  EXPECT_TRUE(isRankHere(s, 0, len, 1));
  EXPECT_FALSE(isRankHere(s, 0, len, 2));  // only part of 23
  EXPECT_FALSE(isRankHere(s, 0, len, 3));
  EXPECT_FALSE(isRankHere(s, 4, len, 1));
  EXPECT_FALSE(isRankHere(s, 3, 3, 1));
  EXPECT_FALSE(isRankHere(s, -1, len, 0));
  EXPECT_FALSE(isRankHere(s, 0, -1, 0));
}

struct TreeLinks {
  int up, down0, down1, down2;
  bool operator==(const TreeLinks& o) const {
    return up == o.up && down0 == o.down0 && down1 == o.down1 && down2 == o.down2;
  }
};

std::ostream& operator<<(std::ostream& os, const TreeLinks& t) {
  return os << t.up << "/" << t.down0 << "/" << t.down1 << "/" << t.down2;
}

class GraphConnectTreeBaseMicrotest : public GraphConnectMicrotest {
 protected:
  GraphPtr tree_{static_cast<ncclTopoGraph*>(calloc(1, sizeof(ncclTopoGraph)))};

  void SetTrees(const std::vector<const char*>& trees) {
    for (size_t i = 0; i < trees.size(); i++) strcpy(tree_->treeBase[i], trees[i]);
  }

  TreeLinks Links(int rank, int c = 0) {
    comm_->rank = rank;
    EXPECT_EQ(ncclSuccess, ncclTreeBasePostset(comm_.get(), tree_.get()));
    ncclTree& t = comm_->channels[c].tree;
    return {t.up, t.down[0], t.down[1], t.down[2]};
  }
};

TEST_F(GraphConnectTreeBaseMicrotest, TreeBasePostset_ReadsParentsAndChildren) {
  comm_->nChannels = 1;
  SetTrees({"(0(1(3))(2(4)(5)))"});

  EXPECT_EQ((TreeLinks{-1, 1, 2, -1}), Links(0));
  EXPECT_EQ((TreeLinks{0, 3, -1, -1}), Links(1));
  EXPECT_EQ((TreeLinks{0, 4, 5, -1}), Links(2));
  EXPECT_EQ((TreeLinks{1, -1, -1, -1}), Links(3));
  EXPECT_EQ((TreeLinks{2, -1, -1, -1}), Links(5));
}

TEST_F(GraphConnectTreeBaseMicrotest, TreeBasePostset_MultiDigitRanksAndThreeChildren) {
  comm_->nChannels = 1;
  SetTrees({"(10(11)(12(15))(13))"});

  EXPECT_EQ((TreeLinks{-1, 11, 12, 13}), Links(10));
  EXPECT_EQ((TreeLinks{10, 15, -1, -1}), Links(12));
  EXPECT_EQ((TreeLinks{12, -1, -1, -1}), Links(15));
}

TEST_F(GraphConnectTreeBaseMicrotest, TreeBasePostset_ChannelsCycleThroughTheTrees) {
  comm_->nChannels = 3;
  SetTrees({"(0(1))", "(1(0))"});

  Links(0);

  EXPECT_EQ(-1, comm_->channels[0].tree.up);
  EXPECT_EQ(1, comm_->channels[1].tree.up);
  EXPECT_EQ(-1, comm_->channels[2].tree.up);
  EXPECT_EQ(1, comm_->channels[2].tree.down[0]);
}

TEST_F(GraphConnectTreeBaseMicrotest, TreeBasePostset_NoTreesLeavesTheChannelsAlone) {
  comm_->nChannels = 1;
  comm_->channels[0].tree.up = 7;

  Links(0);

  EXPECT_EQ(7, comm_->channels[0].tree.up);
}

// --- Rings and trees across nodes

TEST_F(GraphConnectMicrotest, ConnectRings_EachNodesExitFeedsTheNextNodesEntry) {
  Use(2, 3, 1);
  comm_->nChannels = 1;
  std::vector<int> recv = {0, 2, 4}, send = {1, 3, 5}, prev(6, -1), next(6, -1);

  ASSERT_EQ(ncclSuccess, connectRings(comm_.get(), recv.data(), send.data(), prev.data(), next.data()));

  EXPECT_EQ(std::vector<int>({5, -1, 1, -1, 3, -1}), prev);
  EXPECT_EQ(std::vector<int>({-1, 2, -1, 4, -1, 0}), next);
  EXPECT_FALSE(Logged("[RINGS]"));
  comm_->rank = 0;
  ASSERT_EQ(ncclSuccess, connectRings(comm_.get(), recv.data(), send.data(), prev.data(), next.data()));
  EXPECT_TRUE(Logged("[RINGS]      00"));
  EXPECT_TRUE(Logged("[RINGS]  00->01"));
}

TEST_F(GraphConnectMicrotest, ConnectRingsLoadBalanced_FollowsTheGeneratedNodeOrder) {
  Use(2, 3, 1);
  comm_->nChannels = 2;
  ScopedHook generateRings(g_generateRings, [](int n, uint32_t nChannels, int* order) {
    const int orders[2][3] = {{0, 1, 2}, {0, 2, 1}};
    for (uint32_t c = 0; c < nChannels; c++) {
      for (int i = 0; i < n; i++) order[c * n + i] = orders[c][i];
    }
    return ncclSuccess;
  });
  std::vector<int> recv = {0, 2, 4, 0, 2, 4}, send = {1, 3, 5, 1, 3, 5}, prev(12, -1), next(12, -1);

  ASSERT_EQ(ncclSuccess, connectRingsLoadBalanced(comm_.get(), recv.data(), send.data(), prev.data(), next.data()));

  EXPECT_EQ(2, next[1]);
  EXPECT_EQ(5, prev[0]);
  EXPECT_EQ(4, next[6 + 1]);  // channel 1 goes node 0 -> 2 -> 1
  EXPECT_EQ(5, prev[6 + 2]);
  EXPECT_EQ(0, next[6 + 3]);

  ScopedHook generateRings2(g_generateRings, [](int, uint32_t, int*) { return ncclInternalError; });
  EXPECT_EQ(ncclInternalError,
            connectRingsLoadBalanced(comm_.get(), recv.data(), send.data(), prev.data(), next.data()));
  comm_->nNodes = 0;
  EXPECT_EQ(ncclInvalidArgument,
            connectRingsLoadBalanced(comm_.get(), recv.data(), send.data(), prev.data(), next.data()));
}

// Node n's ranks are 2n (parent side, child1) and 2n+1 (child0) on every channel.
struct NodeTrees {
  std::vector<int> parent, child0, child1;
  NodeTrees(int nNodes, int nChannels) {
    for (int c = 0; c < nChannels; c++) {
      for (int n = 0; n < nNodes; n++) {
        parent.push_back(2 * n);
        child0.push_back(2 * n + 1);
        child1.push_back(2 * n);
      }
    }
  }
};

TEST_F(GraphConnectMicrotest, ConnectTrees_LinksNodesAlongBothBinaryTrees) {
  Use(2, 4, 4);  // node 2
  comm_->nChannels = 1;
  ResetChannels();
  NodeTrees t(4, 2);

  ASSERT_EQ(ncclSuccess, connectTrees(comm_.get(), t.parent.data(), t.child0.data(), t.child1.data(),
                                      nullptr, /*maxChannels=*/64));

  ncclTree& first = comm_->channels[0].tree;
  ncclTree& second = comm_->channels[1].tree;
  EXPECT_EQ(0, first.up);  // node 2 is node 0's second child
  EXPECT_EQ(6, first.down[0]);  // node 3 hangs off node 2
  EXPECT_EQ(-1, first.down[1]);
  EXPECT_EQ(3, second.up);  // mirrored: node 2 is node 1's first child
  EXPECT_EQ(3, first.depth);

  comm_->rank = 5;
  ResetChannels();
  ASSERT_EQ(ncclSuccess, connectTrees(comm_.get(), t.parent.data(), t.child0.data(), t.child1.data(),
                                      nullptr, /*maxChannels=*/64));
  EXPECT_EQ(-1, comm_->channels[0].tree.up);
  EXPECT_EQ(2, comm_->channels[0].tree.down[0]);  // node 1 is node 2's first child
  EXPECT_TRUE(Logged("Tree 0 : -1 -> 5 -> 2/-1/-1"));
}

TEST_F(GraphConnectMicrotest, ConnectTrees_TreeCompactUsesTheCompactDoubleTree) {
  Use(2, 4, 4);  // node 2
  comm_->nChannels = 1;
  ResetChannels();
  g_params["TREE_COMPACT"] = 1;
  NodeTrees t(4, 2);

  ASSERT_EQ(ncclSuccess, connectTrees(comm_.get(), t.parent.data(), t.child0.data(), t.child1.data(),
                                      nullptr, /*maxChannels=*/64));

  EXPECT_EQ(3, comm_->channels[0].tree.up);  // first child of node 1, a leaf
  EXPECT_EQ(-1, comm_->channels[0].tree.down[0]);
  EXPECT_EQ(6, comm_->channels[1].tree.up);  // second tree: under node 3, above node 0
  EXPECT_EQ(0, comm_->channels[1].tree.down[0]);
  EXPECT_TRUE(Logged("Using compact tree: nNodes=4, node=2"));
}

TEST_F(GraphConnectMicrotest, ConnectTrees_OverTheChannelLimitTheSecondHalfHasItsOwnRanks) {
  Use(2, 4, 4, "gfx90a");
  comm_->nChannels = 2 * CHANNEL_LIMIT;
  ResetChannels();
  NodeTrees t(4, 2 * CHANNEL_LIMIT);
  for (int n = 0; n < 4; n++) {
    t.child0[CHANNEL_LIMIT * 4 + n] = t.child1[CHANNEL_LIMIT * 4 + n] = t.parent[CHANNEL_LIMIT * 4 + n] = 2 * n;
  }

  ASSERT_EQ(ncclSuccess, connectTrees(comm_.get(), t.parent.data(), t.child0.data(), t.child1.data(),
                                      nullptr, /*maxChannels=*/2 * CHANNEL_LIMIT));

  EXPECT_EQ(0, comm_->channels[0].tree.up);
  EXPECT_EQ(6, comm_->channels[0].tree.down[0]);
  EXPECT_EQ(2, comm_->channels[CHANNEL_LIMIT].tree.up);  // second tree, read from the second half's ranks
  EXPECT_EQ(-1, comm_->channels[CHANNEL_LIMIT].tree.down[0]);
  EXPECT_EQ(3, comm_->channels[CHANNEL_LIMIT].tree.depth);

  comm_->rank = 5;
  ResetChannels();
  ASSERT_EQ(ncclSuccess, connectTrees(comm_.get(), t.parent.data(), t.child0.data(), t.child1.data(),
                                      nullptr, /*maxChannels=*/2 * CHANNEL_LIMIT));
  EXPECT_EQ(2, comm_->channels[0].tree.down[0]);  // node 1 is node 2's first child
  EXPECT_EQ(-1, comm_->channels[CHANNEL_LIMIT].tree.up);
}

TEST_F(GraphConnectMicrotest, PostsetMaxChannels_RespectsArchitectureAndTransport) {
  auto limit = [&](bool mnnvl = false) { return postsetMaxChannels(comm_.get(), mnnvl, false); };
  Use(4, 2, 0, "gfx1250");
  comm_->topo->nodes[GPU].nodes[0].gpu.cu = 192;
  EXPECT_EQ(192, limit(true));
  EXPECT_EQ(64, limit());

  Use(4, 1, 0, "gfx1250");
  comm_->topo->nodes[GPU].nodes[0].gpu.cu = 192;
  EXPECT_EQ(192, limit());

  for (const char* gcn : {"gfx942", "gfx950"}) {
    Use(4, 2, 0, gcn);
    EXPECT_EQ(64, limit()) << gcn;
  }
  Use(4, 2, 0, "gfx90a");
  EXPECT_EQ(2 * CHANNEL_LIMIT, limit());
}

TEST_F(GraphConnectMicrotest, SetTreeDown_AFourthChildIsAnError) {
  ncclTree tree = {};
  int ranks[4] = {10, 11, 12, 13};
  tree.down[0] = tree.down[1] = tree.down[2] = -1;

  // NCCL 2.32.6: each down edge also records its stable Flow connection index.
  const int connIdx[3] = {ncclFlowTreeIndexChild0, ncclFlowTreeIndexChild1, ncclFlowTreeIndexIntra};
  for (int d = 0; d < 3; d++) ASSERT_EQ(ncclSuccess, setTreeDown(&tree, ranks, d, connIdx[d]));
  EXPECT_EQ(ncclSuccess, setTreeDown(&tree, ranks, -1, ncclFlowTreeIndexChild0));
  EXPECT_EQ(ncclInternalError, setTreeDown(&tree, ranks, 3, ncclFlowTreeIndexChild0));

  EXPECT_EQ(12, tree.down[2]);
  for (int d = 0; d < 3; d++) EXPECT_EQ(connIdx[d], tree.downIndices[d]) << "slot " << d;
  EXPECT_TRUE(Logged("tree already has 3 children (10 11 12)"));
}

TEST_F(GraphConnectMicrotest, GetTreeNodeParity_FlipsOnFirstChildren) {
  EXPECT_EQ(-1, getTreeNodeParity(0, 4, -1, false));
  EXPECT_EQ(0, getTreeNodeParity(0, 4, 0, false));  // the first tree's root
  EXPECT_EQ(1, getTreeNodeParity(1, 4, 3, false));  // the second tree's root
  EXPECT_EQ(0, getTreeNodeParity(0, 4, 2, false));  // second child of the root
  EXPECT_EQ(1, getTreeNodeParity(0, 4, 1, false));  // first child of node 2
  EXPECT_EQ(0, getTreeNodeParity(0, 4, 3, false));
}

// Compact tree on 4 nodes: 0 -> 1 -> {2, 3}, so node 1 is the root's second child and node 2 a first child.
TEST_F(GraphConnectMicrotest, GetTreeNodeParity_CompactTreeFollowsTheRemappedShape) {
  EXPECT_EQ(-1, getTreeNodeParity(0, 4, -1, true));
  EXPECT_EQ(0, getTreeNodeParity(0, 4, 0, true));
  EXPECT_EQ(0, getTreeNodeParity(0, 4, 1, true));
  EXPECT_EQ(1, getTreeNodeParity(0, 4, 2, true));
  EXPECT_EQ(0, getTreeNodeParity(0, 4, 3, true));
  EXPECT_EQ(1, getTreeNodeParity(1, 4, 3, true));  // the second tree's root
}

TEST_F(GraphConnectMicrotest, ConnectRailOptimizedTrees_SwapsChannelPairsOnOddParityNodes) {
  Use(2, 2, 2);  // node 1
  comm_->nChannels = 4;
  ResetChannels();
  // Complementary pairs: even channels lead with 2n, odd ones with 2n+1.
  std::vector<int> parent, child0, child1;
  for (int c = 0; c < 4; c++) {
    for (int n = 0; n < 2; n++) {
      parent.push_back(c % 2 ? 2 * n + 1 : 2 * n);
      child0.push_back(c % 2 ? 2 * n : 2 * n + 1);
      child1.push_back(c % 2 ? 2 * n + 1 : 2 * n);
    }
  }
  ncclTopoGraph& tree = comm_->graphs[NCCL_ALGO_TREE];
  for (int c = 0; c < 4; c++) {
    tree.inter[2 * c] = 100 + c;
    for (int g = 0; g < 2; g++) tree.intra[c * 2 + g] = 10 * c + g;
  }

  ASSERT_EQ(ncclSuccess, connectRailOptimizedTrees(comm_.get(), parent.data(), child0.data(), child1.data()));

  EXPECT_EQ(0, comm_->channels[0].tree.up);  // up-tree: node 1 under node 0, no swap
  EXPECT_EQ(-1, comm_->channels[1].tree.up);
  EXPECT_EQ(0, comm_->channels[3].tree.down[0]);  // down-tree: node 1 is the root and swaps channels 2 and 3
  EXPECT_EQ(103, tree.inter[4]);
  EXPECT_EQ(102, tree.inter[6]);
  EXPECT_EQ(30, tree.intra[4]);
  EXPECT_EQ(2, comm_->channels[0].tree.depth);
  EXPECT_TRUE(Logged("Building rail-optimized trees for 2 nodes"));
}

TEST_F(GraphConnectMicrotest, ConnectRailOptimizedTrees_ChildRanksFollowTheChildNodesParity) {
  Use(2, 4, 5);  // node 2's second rank
  comm_->nChannels = 4;
  ResetChannels();
  std::vector<int> parent, child0, child1;
  for (int c = 0; c < 4; c++) {
    for (int n = 0; n < 4; n++) {
      parent.push_back(c % 2 ? 2 * n + 1 : 2 * n);
      child0.push_back(c % 2 ? 2 * n : 2 * n + 1);
      child1.push_back(c % 2 ? 2 * n + 1 : 2 * n);
    }
  }

  ASSERT_EQ(ncclSuccess, connectRailOptimizedTrees(comm_.get(), parent.data(), child0.data(), child1.data()));

  EXPECT_EQ(3, comm_->channels[0].tree.down[0]);  // node 1 has odd parity: its parent rank on channel 1
  EXPECT_EQ(1, comm_->channels[1].tree.up);
  EXPECT_EQ(7, comm_->channels[1].tree.down[0]);
  EXPECT_EQ(3, comm_->channels[3].tree.up);  // down-tree: node 2 under node 1
  EXPECT_EQ(3, comm_->channels[0].tree.depth);
}

// Compact tree on 4 nodes, node 2: first tree under node 1 with no children; second tree under node 3 with
// children 1 (first) and 0 (second). Parities: first tree 0/0/1/0, second tree 1/0/1/1 for nodes 0-3.
TEST_F(GraphConnectMicrotest, ConnectRailOptimizedTrees_TreeCompactUsesTheCompactParities) {
  Use(2, 4, 5);  // node 2's second rank
  comm_->nChannels = 4;
  ResetChannels();
  g_params["TREE_COMPACT"] = 1;
  std::vector<int> parent, child0, child1;
  for (int c = 0; c < 4; c++) {
    for (int n = 0; n < 4; n++) {
      parent.push_back(c % 2 ? 2 * n + 1 : 2 * n);
      child0.push_back(c % 2 ? 2 * n : 2 * n + 1);
      child1.push_back(c % 2 ? 2 * n + 1 : 2 * n);
    }
  }

  ASSERT_EQ(ncclSuccess, connectRailOptimizedTrees(comm_.get(), parent.data(), child0.data(), child1.data()));

  EXPECT_EQ(3, comm_->channels[0].tree.up);
  EXPECT_EQ(-1, comm_->channels[1].tree.up);
  EXPECT_EQ(7, comm_->channels[2].tree.up);
  EXPECT_EQ(1, comm_->channels[2].tree.down[0]);
  EXPECT_EQ(3, comm_->channels[3].tree.down[0]);
  EXPECT_TRUE(Logged("Using compact tree (rail-optimized): nNodes=4, node=2"));
}

// --- CollNet and NVLS

TEST_F(GraphConnectMicrotest, ConnectCollNet_HeadsSendDownAndEveryoneSendsToTheOtherHeads) {
  Use(4, 2, 2);
  comm_->nChannels = 1;
  Intra(NCCL_ALGO_COLLNET_DIRECT, {{0, 1, 2, 3}, {2, 3, 0, 1}, {0, 2, 1, 3}});

  ASSERT_EQ(ncclSuccess, connectCollNet(comm_.get(), graphs_[NCCL_ALGO_COLLNET_DIRECT]));

  ncclDirect& head = comm_->channels[0].collnetDirect;
  EXPECT_EQ(1, head.headRank);
  EXPECT_EQ(8, head.out);
  EXPECT_EQ(std::vector<int>({3, 0, 1}), std::vector<int>(head.down, head.down + 3));
  EXPECT_EQ(0, head.up[0]);
  EXPECT_EQ(std::vector<int>({2, 0}), std::vector<int>(head.heads, head.heads + 2));
  EXPECT_EQ(2, head.nHeads);
  EXPECT_EQ(0, head.shift);
  EXPECT_EQ(2, head.depth);

  comm_->rank = 1;
  comm_->channels[0].collnetDirect.headRank = -1;
  ASSERT_EQ(ncclSuccess, connectCollNet(comm_.get(), graphs_[NCCL_ALGO_COLLNET_DIRECT]));
  ncclDirect& leaf = comm_->channels[0].collnetDirect;
  EXPECT_EQ(-1, leaf.headRank);
  EXPECT_EQ(std::vector<int>({0, 2}), std::vector<int>(leaf.up, leaf.up + 2));
  EXPECT_EQ(std::vector<int>({0, 2}), std::vector<int>(leaf.heads, leaf.heads + 2));
  EXPECT_EQ(1, leaf.shift);
}

TEST_F(GraphConnectMicrotest, ConnectCollNet_LoneHeadHasDepthOne) {
  Use(1, 1, 0);
  comm_->nChannels = 1;
  comm_->channels[0].collnetDirect.headRank = -1;
  Intra(NCCL_ALGO_COLLNET_DIRECT, {{0}});

  ASSERT_EQ(ncclSuccess, connectCollNet(comm_.get(), graphs_[NCCL_ALGO_COLLNET_DIRECT]));

  EXPECT_EQ(1, comm_->channels[0].collnetDirect.depth);
}

TEST_F(GraphConnectMicrotest, ConnectNvls_SingleNodeHeadsAndNoTree) {
  Use(2, 1, 1);
  comm_->nvlsChannels = 2;
  comm_->config.collnetEnable = 1;
  int heads[2] = {0, 1};

  ASSERT_EQ(ncclSuccess, connectNvls(comm_.get(), heads, 2));

  ncclNvls& nvls = comm_->channels[1].nvls;
  EXPECT_EQ(2, nvls.nHeads);
  EXPECT_EQ(3, nvls.up[0]);
  EXPECT_EQ(4, nvls.up[1]);
  EXPECT_EQ(-1, nvls.up[2]);
  EXPECT_EQ(4, nvls.down);  // head 1
  EXPECT_EQ(1, nvls.headRank);
  EXPECT_EQ(2, nvls.out);
  EXPECT_EQ(-1, nvls.treeUp);

  ASSERT_EQ(ncclSuccess, connectNvls(comm_.get(), heads, 0));
  EXPECT_EQ(0, comm_->nvlsChannels);
}

TEST_F(GraphConnectMicrotest, ConnectNvls_MultiNodeTreesFollowTheHeadsOnEachNode) {
  Use(2, 4, 4);  // node 2
  comm_->nvlsChannels = 2;
  int heads[2 * 4] = {0, 2, 4, 6, 1, 3, 5, 7};  // head h on node n

  ASSERT_EQ(ncclSuccess, connectNvls(comm_.get(), heads, 2));

  ncclNvls& c0 = comm_->channels[0].nvls;
  ncclNvls& c1 = comm_->channels[1].nvls;
  EXPECT_EQ(0, c0.headRank);
  EXPECT_EQ(-1, c0.out);
  EXPECT_EQ(0, c0.treeUp);  // first tree: node 2's parent is node 0
  EXPECT_EQ(c0.down, c0.treeDown[0]);
  EXPECT_EQ(2, c0.treeDown[1]);  // node 1
  EXPECT_EQ(6, c0.treeDown[2]);  // node 3
  EXPECT_EQ(2, c1.treeUp);  // second tree: node 2's parent is node 1
  EXPECT_EQ(-1, c1.treeDown[1]);

  comm_->rank = 0;
  comm_->node = 0;
  ASSERT_EQ(ncclSuccess, connectNvls(comm_.get(), heads, 2));
  EXPECT_TRUE(Logged("NVLS Head  0:  0  2  4  6"));
}

TEST_F(GraphConnectMicrotest, ConnectNvls_TreeCompactFollowsTheCompactDoubleTree) {
  Use(2, 4, 4);  // node 2
  comm_->nvlsChannels = 2;
  g_params["TREE_COMPACT"] = 1;
  int heads[2 * 4] = {0, 2, 4, 6, 1, 3, 5, 7};

  ASSERT_EQ(ncclSuccess, connectNvls(comm_.get(), heads, 2));

  ncclNvls& c0 = comm_->channels[0].nvls;
  ncclNvls& c1 = comm_->channels[1].nvls;
  EXPECT_EQ(2, c0.treeUp);  // first tree: node 2 is a leaf under node 1
  EXPECT_EQ(-1, c0.treeDown[1]);
  EXPECT_EQ(6, c1.treeUp);  // second tree: under node 3, above nodes 1 and 0
  EXPECT_EQ(2, c1.treeDown[1]);
  EXPECT_EQ(0, c1.treeDown[2]);
}

// --- Channel counts

TEST_F(GraphConnectMicrotest, MinNchannels_NewNameWinsAndTheRangeIsClamped) {
  EXPECT_EQ(2, ncclMinNchannels());
  g_params["MIN_NRINGS"] = 5;
  EXPECT_EQ(5, ncclMinNchannels());
  g_params["MIN_NCHANNELS"] = 7;
  EXPECT_EQ(7, ncclMinNchannels());
  g_params["MIN_NCHANNELS"] = MAXCHANNELS + 1;
  EXPECT_EQ(MAXCHANNELS, ncclMinNchannels());
  g_params["MIN_NCHANNELS"] = -3;
  EXPECT_EQ(0, ncclMinNchannels());
}

TEST_F(GraphConnectMicrotest, MaxNchannels_NewNameWinsAndTheWorkArgsBoundIt) {
  EXPECT_EQ(MAXCHANNELS, ncclMaxNchannels());
  g_params["MAX_NRINGS"] = 9;
  EXPECT_EQ(9, ncclMaxNchannels());
  g_params["MAX_NCHANNELS"] = 11;
  EXPECT_EQ(11, ncclMaxNchannels());
  g_params["MAX_NCHANNELS"] = MAXCHANNELS * 2;
  EXPECT_EQ(MAXCHANNELS, ncclMaxNchannels());
  g_params["MAX_NCHANNELS"] = 0;
  EXPECT_EQ(1, ncclMaxNchannels());
  g_params.erase("MAX_NCHANNELS");
  g_params.erase("MAX_NRINGS");
  g_params["WORK_ARGS_BYTES"] = sizeof(ncclDevKernelArgs) + 3 * sizeof(ncclDevWorkBatch);
  EXPECT_EQ(3, ncclMaxNchannels());
}

TEST_F(GraphConnectMicrotest, CopyChannels_RepeatsTheFirstChannels) {
  Use(2, 1, 0);
  std::vector<int> prev(2 * 6, -1), next(2 * 6, -1);
  for (int c = 0; c < 2; c++) {
    prev[2 * c] = 10 + c;
    next[2 * c] = 20 + c;
    comm_->channels[c].ring.prev = 30 + c;
  }

  EXPECT_EQ(5, copyChannels(comm_.get(), 2, 5, prev.data(), next.data()));

  EXPECT_EQ(10, prev[2 * 2]);
  EXPECT_EQ(21, next[2 * 3]);
  EXPECT_EQ(10, prev[2 * 4]);  // channel 4 copies channel 2, itself a copy of 0
  EXPECT_EQ(31, comm_->channels[3].ring.prev);
  EXPECT_EQ(-1, prev[2 * 5]);
}

TEST_F(GraphConnectMicrotest, RepairMissingChannels_FillsEmptyChannelsFromChannelZero) {
  std::vector<ncclTopoRanks> all(1);
  ncclTopoRanks& t = all[0];
  for (int c = 0; c < 3; c++) {
    t.ringNext[c] = t.ringPrev[c] = t.ringSend[c] = t.ringRecv[c] = -1;
    t.treeToParent[c] = t.treeToChild0[c] = t.treeToChild1[c] = -1;
  }
  t.ringNext[0] = 1, t.ringPrev[0] = 2, t.ringSend[0] = 3, t.ringRecv[0] = 4;
  t.treeToParent[0] = 5, t.treeToChild0[0] = 6, t.treeToChild1[0] = 7;
  t.ringNext[2] = 9;  // half set: left alone
  t.treeToChild0[2] = 8;
  ncclTopoRanks* ptr = &t;

  ASSERT_EQ(ncclSuccess, repairMissingChannels(&ptr, 1, 3));

  EXPECT_EQ(std::vector<int>({1, 2, 3, 4}),
            std::vector<int>({t.ringNext[1], t.ringPrev[1], t.ringSend[1], t.ringRecv[1]}));
  EXPECT_EQ(std::vector<int>({5, 6, 7}), std::vector<int>({t.treeToParent[1], t.treeToChild0[1], t.treeToChild1[1]}));
  EXPECT_EQ(-1, t.ringPrev[2]);
  EXPECT_EQ(-1, t.treeToParent[2]);
  EXPECT_TRUE(Logged("ring graph copied from  channel 0 to 1"));
}

TEST_F(GraphConnectMicrotest, ReconcileGrowChannels_TakesTheMinimumOverRanks) {
  Use(2, 2, 1);
  ScopedHook bootstrapAllGather(g_bootstrapAllGather, [](void*, void* data, int size) {
    int* v = static_cast<int*>(data);
    v[0] = 9, v[2] = 3, v[3] = 12;
    EXPECT_EQ(sizeof(int), (size_t)size);
    return ncclSuccess;
  });
  int value = 8;

  ASSERT_EQ(ncclSuccess, ncclTopoReconcileGrowChannels(comm_.get(), &value));
  EXPECT_EQ(3, value);

  ScopedHook bootstrapAllGather2(g_bootstrapAllGather, [](void* , void* data, int) {
    static_cast<int*>(data)[0] = 1;
    return ncclSystemError;
  });
  value = 8;
  EXPECT_EQ(ncclSystemError, ncclTopoReconcileGrowChannels(comm_.get(), &value));
  EXPECT_EQ(8, value);  // left alone on failure
}

// --- ncclTopoPostset

class GraphConnectPostsetMicrotest : public GraphConnectMicrotest {
 protected:
  std::vector<int> rings_;

  void Use(int nGpus, int nNodes, int rank, const std::string& gcn = "gfx942") {
    GraphConnectMicrotest::Use(nGpus, nNodes, rank, gcn);
    ResetChannels();
  }

  // Runs Postset on node 0 of a 2-node communicator (it holds every link to node 1); returns the final channel count
  // and lists the channels without a link to the other node.
  int CheckTreeReach(const char* gcn, bool mnnvl, int searched, std::vector<int>& unreached,
                     bool split = false, bool crossClique = false) {
    constexpr int kGpus = 4;
    int total = 0;
    std::vector<bool> reaches;
    for (int rank = 0; rank < kGpus; rank++) {
      Use(kGpus, 2, rank, gcn);
      comm_->nChannels = searched;
      comm_->MNNVL = mnnvl ? 1 : 0;
      g_params["MNNVL_CROSS_CLIQUE"] = crossClique;
      comm_->p2pCrossClique = crossClique;
      if (split) {
        for (int r = 0; r < comm_->nRanks; ++r) peers_[r].fabricInfo.cliqueId = rankToNode_[r];
      }
      std::vector<ncclTopoRanks> all = AllRanks(kGpus, 2, searched);
      EXPECT_EQ(ncclSuccess, Postset(all, 1, rings_));
      if (rank == 0) {
        total = comm_->nChannels;
        reaches.assign(total, false);
      }
      EXPECT_EQ(total, comm_->nChannels);
      for (int c = 0; c < total; c++) {
        const ncclTree& tree = comm_->channels[c].tree;
        if (tree.up >= kGpus) reaches[c] = true;
        for (int d = 0; d < NCCL_MAX_TREE_ARITY; d++) {
          if (tree.down[d] >= kGpus) reaches[c] = true;
        }
      }
    }
    unreached.clear();
    for (int c = 0; c < total; c++) {
      if (!reaches[c]) unreached.push_back(c);
    }
    return total;
  }
};

TEST_F(GraphConnectPostsetMicrotest, Postset_SingleNodeClosesTheRingsAndDoublesTheChannels) {
  Use(4, 1, 0);
  comm_->nChannels = 2;
  std::vector<ncclTopoRanks> all = AllRanks(4, 1, 2);

  ASSERT_EQ(ncclSuccess, Postset(all, 2, rings_));

  EXPECT_EQ(4, comm_->nChannels);
  EXPECT_EQ(4, comm_->collChannels);
  EXPECT_EQ(std::vector<int>({0, 1, 2, 3}), Ring(rings_, 0));
  EXPECT_EQ(std::vector<int>({0, 3, 2, 1}), Ring(rings_, 1));
  EXPECT_EQ(Ring(rings_, 1), Ring(rings_, 3));
  EXPECT_EQ(3, comm_->channels[0].ring.prev);
  EXPECT_EQ(1, comm_->channels[0].ring.next);
  EXPECT_EQ(3, comm_->channels[3].ring.next);
  EXPECT_EQ(3, comm_->channels[0].tree.depth);
  // NCCL 2.32.6: 4 compute channels over 2 search channels, and the symmetric-kernel channel split.
  EXPECT_EQ(2, graphs_[NCCL_ALGO_RING]->nCtasPerChannel);
  EXPECT_EQ(2, graphs_[NCCL_ALGO_TREE]->nCtasPerChannel);
  EXPECT_EQ(2, comm_->symkState.genkComm.nRingChannels);  // the rings of the doubled half are copies
  EXPECT_EQ(4, comm_->symkState.genkComm.nTreeChannels);  // the second tree is distinct
  EXPECT_EQ(2, comm_->symkState.genkComm.nTreeSearchChannels);
}

TEST_F(GraphConnectPostsetMicrotest, Postset_BandwidthChannelCountRepeatsTheRings) {
  Use(4, 1, 0);
  comm_->nChannels = 2;
  std::vector<ncclTopoRanks> all = AllRanks(4, 1, 2);

  ASSERT_EQ(ncclSuccess, Postset(all, 8, rings_));

  EXPECT_EQ(16, comm_->nChannels);
  EXPECT_EQ(Ring(rings_, 1), Ring(rings_, 15));
  EXPECT_EQ(1, comm_->channels[13].ring.prev);
}

TEST_F(GraphConnectPostsetMicrotest, Postset_MaxCtasAndUserMaxCapTheCount) {
  Use(4, 1, 0);
  comm_->nChannels = 2;
  comm_->config.maxCTAs = 3;
  std::vector<ncclTopoRanks> all = AllRanks(4, 1, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 8, rings_));
  EXPECT_EQ(3, comm_->nChannels);

  Use(4, 1, 0);
  comm_->nChannels = 2;
  comm_->config.maxCTAs = MAXCHANNELS;
  g_params["MAX_NCHANNELS"] = 6;
  all = AllRanks(4, 1, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 8, rings_));
  EXPECT_EQ(6, comm_->nChannels);
}

TEST_F(GraphConnectPostsetMicrotest, Postset_UserMinIsIgnoredWhenOutOfRange) {
  Use(4, 1, 0);
  comm_->nChannels = 2;
  g_params["MIN_NCHANNELS"] = 100;
  std::vector<ncclTopoRanks> all = AllRanks(4, 1, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));
  EXPECT_EQ(4, comm_->nChannels);
  EXPECT_TRUE(Logged("NCCL_MIN_NCHANNELS set by environment is ignored due to less than 8 GPUs"));

  Use(4, 1, 0, "gfx90a");  // older GPUs stop at 2*CHANNEL_LIMIT
  comm_->nChannels = 2;
  g_params["MIN_NCHANNELS"] = 40;
  all = AllRanks(4, 1, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));
  EXPECT_EQ(4, comm_->nChannels);
  EXPECT_TRUE(Logged("ignored due to greater than max allowed 32 channels"));

  Use(4, 1, 0);
  comm_->nChannels = 2;
  g_params["MIN_NCHANNELS"] = 10;
  all = AllRanks(4, 1, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));
  EXPECT_EQ(10, comm_->nChannels);

  g_logs.clear();
  Use(4, 1, 0, "gfx1250");  // high counts work with fewer than 8 GPUs there
  comm_->nChannels = 2;
  g_params["MIN_NCHANNELS"] = 100;
  all = AllRanks(4, 1, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));
  EXPECT_EQ(100, comm_->nChannels);
  EXPECT_FALSE(Logged("ignored due to less than 8 GPUs"));
}

TEST_F(GraphConnectPostsetMicrotest, Postset_OverHalfTheMaxIsNotDoubled) {
  Use(4, 1, 0, "gfx90a");
  comm_->nChannels = 20;
  std::vector<ncclTopoRanks> all = AllRanks(4, 1, 20);

  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));

  EXPECT_EQ(20, comm_->nChannels);
}

TEST_F(GraphConnectPostsetMicrotest, Postset_MultiNodeJoinsTheNodesAndCapsAt64) {
  Use(2, 2, 0);
  comm_->nChannels = 2;
  std::vector<ncclTopoRanks> all = AllRanks(2, 2, 2);

  ASSERT_EQ(ncclSuccess, Postset(all, 100, rings_));

  EXPECT_EQ(std::vector<int>({0, 1, 2, 3}), Ring(rings_, 0));
  EXPECT_EQ(std::vector<int>({0, 3, 2, 1}), Ring(rings_, 1));  // reversed inside each node
  EXPECT_EQ(64, comm_->nChannels);
  EXPECT_EQ(-1, comm_->channels[0].tree.up);  // node 0 roots the first tree
  EXPECT_EQ(1, comm_->channels[0].tree.down[0]);  // its intra-node chain first, then node 1
  EXPECT_EQ(2, comm_->channels[0].tree.down[1]);
  EXPECT_EQ(2, comm_->channels[2].tree.up);  // and hangs off node 1 in the second
}

// develop's ConnectMicrotest.PresetPostset_* check the rings and trees of the repeated channels.
TEST_F(GraphConnectPostsetMicrotest, Postset_MoreChannelsThanPresetAlsoRepeatTheChainLinks) {
  Use(4, 1, 1);
  comm_->nChannels = 4;
  std::vector<ncclTopoRanks> all = AllRanks(4, 1, 2);

  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));

  EXPECT_EQ(4, all[0].nChannels);
  ncclChannel* ch = comm_->channels;
  EXPECT_EQ(0, ch[6].collnetChain.up);  // the doubled half copies the chain links
  EXPECT_EQ(2, ch[6].collnetChain.down[0]);
  comm_->rank = 0;
  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));
}

TEST_F(GraphConnectPostsetMicrotest, Postset_ChainHeadsGoUpToTheNetwork) {
  Use(2, 1, 0);
  comm_->nChannels = 1;
  std::vector<ncclTopoRanks> all = AllRanks(2, 1, 1);

  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));

  EXPECT_EQ(2, comm_->channels[0].collnetChain.up);
  EXPECT_EQ(1, comm_->channels[0].collnetChain.down[0]);
  EXPECT_EQ(-1, comm_->channels[0].tree.up);

  Use(2, 1, 1);
  comm_->nChannels = 1;
  all = AllRanks(2, 1, 1);
  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));
  EXPECT_EQ(-1, comm_->channels[0].tree.down[0]);  // the tail has no child
  EXPECT_EQ(-1, comm_->channels[0].collnetChain.down[0]);
}

// develop's ConnectMicrotestReject covers a peer with no preset channels.
TEST_F(GraphConnectPostsetMicrotest, Postset_PeerWithTooManyPresetChannelsIsAnError) {
  Use(2, 1, 0);
  comm_->nChannels = 1;
  std::vector<ncclTopoRanks> all = AllRanks(2, 1, 1);
  all[1].nChannels = MAXCHANNELS + 1;

  EXPECT_EQ(ncclInternalError, Postset(all, 1, rings_));

  EXPECT_TRUE(Logged(("rank 1 reported " + std::to_string(MAXCHANNELS + 1) + " preset channels").c_str()));
}

TEST_F(GraphConnectPostsetMicrotest, Postset_CrossNicRingsSwapChannelPairsOnOddNodes) {
  Use(2, 2, 0);
  comm_->nChannels = 2;
  std::vector<ncclTopoRanks> all = AllRanks(2, 2, 2);
  for (ncclTopoRanks& t : all) t.crossNicRing = 2;

  ASSERT_EQ(ncclSuccess, Postset(all, 2, rings_));

  EXPECT_EQ(std::vector<int>({0, 1, 3, 2}), Ring(rings_, 0));  // node 1 runs its channel-1 order
  EXPECT_EQ(std::vector<int>({0, 2, 3, 1}), Ring(rings_, 1));
}

TEST_F(GraphConnectPostsetMicrotest, Postset_Gfx1151AndInterGraphGenUseLoadBalancedRings) {
  struct Case {
    const char* gcn;
    bool interGen;
  };
  for (Case k : {Case{"gfx1151", false}, Case{"gfx1170", false}, Case{"gfx1171", false}, Case{"gfx942", true}}) {
    const bool interGen = k.interGen;
    Use(1, 3, 0, k.gcn);
    comm_->nChannels = 2;
    if (interGen) g_params["RCCL_INTER_GRAPH_GEN"] = 1;
    g_generateRings = [](int n, uint32_t nChannels, int* order) {
      for (uint32_t c = 0; c < nChannels; c++) {
        for (int i = 0; i < n; i++) order[c * n + i] = c % 2 ? n - 1 - i : i;
      }
      return ncclSuccess;
    };
    std::vector<ncclTopoRanks> all = AllRanks(1, 3, 2);

    ASSERT_EQ(ncclSuccess, Postset(all, 2, rings_));

    EXPECT_EQ(std::vector<int>({0, 2, 1}), Ring(rings_, 1)) << k.gcn;
    g_params.clear();
  }
}

// ConnectRailOptimizedTrees_* check the trees themselves; this checks Postset picks them only when asked.
TEST_F(GraphConnectPostsetMicrotest, Postset_RailOptimizedTreesOnlyWhenTheTopologyAsks) {
  Use(2, 2, 2);
  comm_->nChannels = 4;
  std::vector<ncclTopoRanks> all = AllRanks(2, 2, 4);
  ASSERT_EQ(ncclSuccess, Postset(all, 4, rings_));
  EXPECT_FALSE(Logged("Building rail-optimized trees"));

  Use(2, 2, 2);
  comm_->nChannels = 4;
  system_->useRailOptimizedTrees = true;
  all = AllRanks(2, 2, 4);
  ASSERT_EQ(ncclSuccess, Postset(all, 4, rings_));

  EXPECT_TRUE(Logged("Building rail-optimized trees for 2 nodes"));
}

TEST_F(GraphConnectPostsetMicrotest, Postset_OutputTreesPrintsGraphvizEdges) {
  Use(2, 2, 0);
  comm_->nChannels = 2;
  g_params["RCCL_OUTPUT_TREES"] = 1;
  std::vector<ncclTopoRanks> all = AllRanks(2, 2, 2);
  for (int c = 0; c < 4; c++) graphs_[NCCL_ALGO_TREE]->inter[2 * c + 1] = 7;
  comm_->channels[0].tree.down[0] = 1;  // the intra-node chain from ncclTopoPreset

  ASSERT_EQ(ncclSuccess, Postset(all, 2, rings_));

  EXPECT_TRUE(Logged("[TREE] 0.0 [style=filled, fillcolor=red]"));
  EXPECT_TRUE(Logged("[TREE] 0.0->0.1 [style=solid,width=10,color=black,label=\"\"]"));
  EXPECT_TRUE(Logged("[TREE] 0.0->0.2 [style=dashed,width=10,color=red,label=\"N7\"]"));
}

TEST_F(GraphConnectPostsetMicrotest, Postset_GrowCommAgreesOnTheSmallestCount) {
  Use(2, 1, 0);
  comm_->nChannels = 2;
  comm_->isGrow = true;
  ScopedHook bootstrapAllGather(g_bootstrapAllGather, [](void*, void* data, int) {
    static_cast<int*>(data)[1] = 3;
    return ncclSuccess;
  });
  std::vector<ncclTopoRanks> all = AllRanks(2, 1, 2);

  ASSERT_EQ(ncclSuccess, Postset(all, 2, rings_));

  EXPECT_EQ(3, comm_->nChannels);
  EXPECT_EQ(3, comm_->collChannels);

  Use(2, 1, 0);
  comm_->nChannels = 2;
  ScopedHook bootstrapAllGather2(g_bootstrapAllGather, [](void*, void*, int) { return ncclSystemError; });
  all = AllRanks(2, 1, 2);
  EXPECT_EQ(ncclSystemError, Postset(all, 2, rings_));
}

TEST_F(GraphConnectPostsetMicrotest, Postset_CollNetAddsHalfAgainAndConnectsTheHeads) {
  Use(2, 2, 0);
  comm_->nChannels = 2;
  comm_->config.collnetEnable = 1;
  graphs_[NCCL_ALGO_COLLNET_CHAIN]->bwIntra = 20;
  graphs_[NCCL_ALGO_COLLNET_CHAIN]->bwInter = 10;
  Intra(NCCL_ALGO_COLLNET_DIRECT, {{0, 1}});
  std::vector<ncclTopoRanks> all = AllRanks(2, 2, 2);

  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));

  EXPECT_EQ(6, comm_->nChannels);  // 4, plus half
  EXPECT_EQ(2, comm_->channels[5].collnetChain.depth);
  EXPECT_EQ(0, comm_->channels[0].collnetDirect.headRank);

  Use(2, 2, 0);
  comm_->nChannels = 2;
  comm_->maxLocalRanks = NCCL_MAX_DIRECT_ARITY + 2;
  graphs_[NCCL_ALGO_COLLNET_CHAIN]->bwIntra = 5;
  comm_->channels[0].collnetDirect.headRank = -7;
  all = AllRanks(2, 2, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));
  EXPECT_EQ(4, comm_->nChannels);
  EXPECT_EQ(-7, comm_->channels[0].collnetDirect.headRank);  // too many local ranks for CollNet Direct
}

TEST_F(GraphConnectPostsetMicrotest, Postset_FastIntraNodeAndUnpackNetsDoubleTheChannels) {
  Use(2, 2, 0);
  comm_->nChannels = 2;
  comm_->minCompCap = 90;
  graphs_[NCCL_ALGO_RING]->bwIntra = 50;
  std::vector<ncclTopoRanks> all = AllRanks(2, 2, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));
  EXPECT_EQ(8, comm_->nChannels);

  Use(2, 2, 0);
  comm_->nChannels = 2;
  comm_->minCompCap = 0;
  comm_->netDeviceType = NCCL_NET_DEVICE_UNPACK;
  all = AllRanks(2, 2, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));
  EXPECT_EQ(8, comm_->nChannels);
  Use(2, 2, 0);
  comm_->nChannels = 2;
  g_params["UNPACK_DOUBLE_NCHANNELS"] = 0;
  all = AllRanks(2, 2, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 1, rings_));
  EXPECT_EQ(4, comm_->nChannels);
}

TEST_F(GraphConnectPostsetMicrotest, Postset_ChildCommStaysWithinItsParentsChannels) {
  Use(2, 1, 0);
  comm_->nChannels = 2;
  auto parentOwner = std::make_unique<ncclComm>();
  shared_->owner = parentOwner.get();
  shared_->tpNChannels = 3;
  std::vector<ncclTopoRanks> all = AllRanks(2, 1, 2);

  ASSERT_EQ(ncclSuccess, Postset(all, 8, rings_));

  EXPECT_EQ(3, comm_->nChannels);
}

TEST_F(GraphConnectPostsetMicrotest, Postset_SharedNvlsParentCapsTheChannels) {
  Use(2, 1, 0);
  comm_->nChannels = 2;
  auto parent = std::make_unique<ncclComm>();
  ncclSharedResources parentShared = {};
  parentShared.tpNChannels = 15;
  parent->sharedRes = &parentShared;
  parent->nvlsSupport = 1;
  parent->shareResources = true;
  std::vector<ncclTopoRanks> all = AllRanks(2, 1, 2);

  ASSERT_EQ(ncclSuccess, Postset(all, 8, rings_, parent.get()));

  EXPECT_EQ(15, comm_->nChannels);  // 16 before the cap
  EXPECT_EQ(15, comm_->collChannels);
}

TEST_F(GraphConnectPostsetMicrotest, Postset_Gfx950MultiNodeHonoursTheUserMax) {
  Use(2, 2, 0, "gfx950");
  comm_->nChannels = 2;
  g_params["MAX_NCHANNELS"] = 100;
  std::vector<ncclTopoRanks> all = AllRanks(2, 2, 2);

  ASSERT_EQ(ncclSuccess, Postset(all, 100, rings_));

  EXPECT_EQ(100, comm_->nChannels);  // past the usual 64 multi-node cap
  EXPECT_TRUE(Logged("RCCL MaxChannels is capped to: 100"));
}

TEST_F(GraphConnectPostsetMicrotest, Postset_The64CapSkipsGfx1250SingleNodeAndMnnvl) {
  Use(2, 1, 0, "gfx1250");
  comm_->nChannels = 2;
  graphs_[NCCL_ALGO_RING]->nIntraChannels = 1;
  std::vector<ncclTopoRanks> all = AllRanks(2, 1, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 100, rings_));
  EXPECT_EQ(200, comm_->nChannels);

  Use(2, 1, 0);
  comm_->nChannels = 2;
  all = AllRanks(2, 1, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 100, rings_));
  EXPECT_EQ(64, comm_->nChannels);  // intra-net rings keep the cap elsewhere

  Use(2, 1, 0, "gfx942");
  comm_->nChannels = 2;
  comm_->MNNVL = 1;
  graphs_[NCCL_ALGO_RING]->nIntraChannels = 1;
  all = AllRanks(2, 1, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 100, rings_));
  EXPECT_EQ(200, comm_->nChannels);

  Use(2, 2, 0);
  comm_->nChannels = 2;
  comm_->MNNVL = 1;
  all = AllRanks(2, 2, 2);
  ASSERT_EQ(ncclSuccess, Postset(all, 100, rings_));
  EXPECT_EQ(200, comm_->nChannels);
}

TEST_F(GraphConnectPostsetMicrotest, Postset_SplitCliquesKeepNetChannelLimits) {
  std::vector<int> unreached;
  // With 34 search channels NET splits the trees. Cross-clique P2P doubles them instead.
  EXPECT_EQ(34, CheckTreeReach("gfx1250", true, 34, unreached, /*split=*/true));
  EXPECT_TRUE(unreached.empty());
  EXPECT_EQ(68, CheckTreeReach("gfx1250", true, 34, unreached, /*split=*/true, /*crossClique=*/true));
  EXPECT_TRUE(unreached.empty());

  g_params["MAX_NCHANNELS"] = 100;
  EXPECT_EQ(68, CheckTreeReach("gfx1250", true, 34, unreached, /*split=*/true));
  EXPECT_TRUE(unreached.empty());
}

TEST_F(GraphConnectPostsetMicrotest, Postset_CrossCliqueOptInAgreesAcrossFabricDomains) {
  g_params["MNNVL_CROSS_CLIQUE"] = 1;
  for (bool shared : {false, true}) {
    for (int rank = 0; rank < 6; ++rank) {
      Use(2, 3, rank, "gfx1250");
      comm_->MNNVL = 1;
      comm_->nChannels = 2;
      // Only the first two nodes can share a fabric. The third always has one local clique.
      comm_->p2pCrossClique = shared && rank < 4;
      for (int r = 0; r < 6; ++r) {
        auto& fabric = peers_[r].fabricInfo;
        fabric.cliqueId = rankToNode_[r];
        fabric.clusterUuid[0] = shared && r < 4 ? 1 : rankToNode_[r] + 1;
      }
      auto all = AllRanks(2, 3, 2);
      ASSERT_EQ(ncclSuccess, Postset(all, 96, rings_));
      EXPECT_EQ(shared ? 192 : 64, comm_->nChannels) << rank;
    }
  }
}

TEST_F(GraphConnectPostsetMicrotest, Postset_AgreesOnFabricLimitsBeforeConnectingTrees) {
  // Three nodes, one GPU per node, each in its own clique. Only the last rank's policy varies.
  for (auto [singleton, optIn, expected] : {std::tuple{true, true, 64}, {false, false, 64}, {false, true, 192}}) {
    auto useRank = [&](int rank) {
      Use(1, 3, rank, "gfx1250");
      comm_->MNNVL = !(singleton && rank == 2);
      g_params["MNNVL_CROSS_CLIQUE"] = rank != 2 || optIn;
      comm_->nChannels = 2;
      if (singleton) peers_[2].fabricInfo.clusterUuid[0] = 2;
      for (int r = 0; r < 3; ++r) peers_[r].fabricInfo.cliqueId = r;
      for (int algo : {NCCL_ALGO_RING, NCCL_ALGO_TREE, NCCL_ALGO_COLLNET_CHAIN}) Intra(algo, {{rank}, {rank}});
    };
    std::vector<ncclTopoRanks> all;
    for (int rank = 0; rank < 3; ++rank) {
      useRank(rank);
      all.push_back(Preset());
    }
    for (int rank = 0; rank < 3; ++rank) {
      useRank(rank);
      auto gathered = all;
      ASSERT_EQ(ncclSuccess, Postset(gathered, 96, rings_));
      EXPECT_EQ(expected, comm_->nChannels) << "rank=" << rank << " singleton=" << singleton << " optIn=" << optIn;
    }
  }
}

TEST_F(GraphConnectPostsetMicrotest, Postset_OddChannelSplitKeepsEveryTreeConnected) {
  std::vector<int> unreached;
  g_params["MIN_NCHANNELS"] = 1;
  for (int searched : {1, 3, 5}) {
    // A single channel must carry the first tree. Larger odd counts must keep the last channel linked.
    g_params["MAX_NCHANNELS"] = searched == 1 ? 1 : searched + 1;
    EXPECT_EQ(searched, CheckTreeReach("gfx950", false, searched, unreached));
    EXPECT_TRUE(unreached.empty()) << "searched=" << searched << " unlinked=" << ::testing::PrintToString(unreached);
  }
}

TEST_F(GraphConnectPostsetMicrotest, Postset_RaisedChannelLimitKeepsEveryTreeConnected) {
  g_params["MAX_NCHANNELS"] = 100;
  std::vector<int> unreached;
  for (const char* gcn : {"gfx942", "gfx950", "gfx1250"}) {
    EXPECT_EQ(80, CheckTreeReach(gcn, false, 40, unreached)) << gcn;
    EXPECT_TRUE(unreached.empty()) << gcn;
  }
  EXPECT_EQ(100, CheckTreeReach("gfx950", false, 50, unreached));
  EXPECT_TRUE(unreached.empty());
  EXPECT_EQ(52, CheckTreeReach("gfx950", false, 52, unreached));
  EXPECT_TRUE(unreached.empty());
}

TEST_F(GraphConnectPostsetMicrotest, Postset_PerNodeCliqueIdsCap192ChannelsAt64) {
  for (int rank : {0, 4}) {
    Use(4, 2, rank, "gfx1250");
    comm_->MNNVL = 1;
    comm_->nChannels = 2;
    for (int r = 0; r < comm_->nRanks; ++r) peers_[r].fabricInfo.cliqueId = rankToNode_[r];
    auto all = AllRanks(4, 2, 2);
    ASSERT_EQ(ncclSuccess, Postset(all, 96, rings_));
    EXPECT_EQ(64, comm_->nChannels);
  }
}

TEST_F(GraphConnectPostsetMicrotest, Postset_OnlyMatchingFabricAndCliqueLiftTheCap) {
  for (bool shared : {false, true}) {
    Use(2, 2, 0, "gfx1250");
    comm_->MNNVL = 1;
    comm_->nChannels = 2;
    // Rank 0 has no remote peers in its clique. Only ranks 1 and 3 can share one.
    for (int r = 0; r < 4; ++r) peers_[r].fabricInfo.cliqueId = r;
    peers_[3].fabricInfo.cliqueId = 1;
    peers_[3].fabricInfo.clusterUuid[0] = shared ? 1 : 2;
    auto all = AllRanks(2, 2, 2);
    ASSERT_EQ(ncclSuccess, Postset(all, 96, rings_));
    EXPECT_EQ(shared ? 192 : 64, comm_->nChannels);
  }
}

// gfx1250 over MNNVL doubles past 32, so every doubled tree channel must still reach the other clique.
TEST_F(GraphConnectPostsetMicrotest, Postset_Gfx1250MnnvlEveryTreeChannelReachesTheOtherClique) {
  // 130 is over half the max (128 with the fixture's 304 CUs): not doubled, split in two halves.
  for (int searched : {16, 32, 33, 46, 96, 130}) {
    SCOPED_TRACE("searched channels " + std::to_string(searched));
    std::vector<int> unreached;
    const int total = CheckTreeReach("gfx1250", /*mnnvl=*/true, searched, unreached);
    EXPECT_EQ(searched <= 128 ? 2 * searched : searched, total);
    EXPECT_TRUE(unreached.empty()) << "first channel without a link to the other clique: " << unreached.front();
  }
}

// The split of other architectures and of gfx1250 over NET is unchanged: halve above the fixed limit.
TEST_F(GraphConnectPostsetMicrotest, Postset_TreeSplitOfOtherSetupsIsUnchanged) {
  for (const char* gcn : {"gfx942", "gfx950"}) {
    SCOPED_TRACE(gcn);
    std::vector<int> unreached;
    // 34 is over 2 * CHANNEL_LIMIT: halved, and the 64-channel cap keeps Postset from doubling it.
    EXPECT_EQ(34, CheckTreeReach(gcn, /*mnnvl=*/false, 34, unreached));
    EXPECT_TRUE(unreached.empty());
    // 16 is doubled.
    EXPECT_EQ(32, CheckTreeReach(gcn, /*mnnvl=*/false, 16, unreached));
    EXPECT_TRUE(unreached.empty());
  }
  std::vector<int> unreached;
  EXPECT_EQ(34, CheckTreeReach("gfx1250", /*mnnvl=*/false, 34, unreached));  // NET keeps the 64 cap
  EXPECT_TRUE(unreached.empty());
}

TEST_F(GraphConnectPostsetMicrotest, Postset_BrokenRingsAreReported) {
  Use(3, 1, 0);
  comm_->nChannels = 1;
  std::vector<ncclTopoRanks> all = AllRanks(3, 1, 1);
  all[1].ringNext[0] = 5;  // past the ranks

  EXPECT_EQ(ncclInternalError, Postset(all, 1, rings_));
}

// --- ncclTopoPreset then ncclTopoPostset on every rank of one node

constexpr int kRanks = 4;
constexpr int kStale = 77;

// One single-node communicator plus the graphs Preset() and Postset() read.
class ConnectScene {
 public:
  ConnectScene(const char* arch, int ringChannels, int treeChannels)
      : comm_(new ncclComm{}), topo_(new ncclTopoSystem{}), shared_(new ncclSharedResources{}) {
    comm_->nRanks = kRanks;
    comm_->nNodes = 1;
    comm_->node = 0;
    comm_->localRanks = kRanks;
    comm_->rankToNode = rankToNode_;
    comm_->rankToLocalRank = rankToLocalRank_;
    comm_->topo = topo_.get();
    comm_->sharedRes = shared_.get();
    shared_->owner = comm_.get();
    comm_->config.minCTAs = 1;
    comm_->config.maxCTAs = MAXCHANNELS;
    topo_->nodes[GPU].count = kRanks;
    std::snprintf(topo_->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo_->nodes[GPU].nodes[0].gpu.gcn), "%s", arch);

    for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
      graphStore_.emplace_back(new ncclTopoGraph{});
      graphs_[a] = graphStore_.back().get();
      graphs_[a]->id = a;
      std::fill_n(graphs_[a]->intra, MAXCHANNELS * NCCL_TOPO_MAX_NODES, -1);
    }
    fillChain(graphs_[NCCL_ALGO_RING], ringChannels, /*rotate=*/false);
    fillChain(graphs_[NCCL_ALGO_TREE], treeChannels, /*rotate=*/true);
    fillChain(graphs_[NCCL_ALGO_COLLNET_CHAIN], treeChannels, /*rotate=*/true);
    graphs_[NCCL_ALGO_RING]->pattern = NCCL_TOPO_PATTERN_RING;
    graphs_[NCCL_ALGO_TREE]->pattern = NCCL_TOPO_PATTERN_BALANCED_TREE;
  }

  ncclComm* comm() { return comm_.get(); }
  ncclTopoRanks& topoRanks(int rank) { return topoRanks_[rank]; }

  // Preset() on every rank with comm->nChannels = presetChannels, ending with `rank` so the channel poisoning it
  // does matches the rank Postset() then runs as. Preset() permutes the ring rows in place, so each rank starts from
  // the same rows, as it would in its own process.
  ncclResult_t presetAllRanks(int rank, int presetChannels) {
    int* ringIntra = graphs_[NCCL_ALGO_RING]->intra;
    const std::vector<int> ringRows(ringIntra, ringIntra + MAXCHANNELS * NCCL_TOPO_MAX_NODES);
    for (int i = 1; i <= kRanks; i++) {
      const int r = (rank + i) % kRanks;
      comm_->rank = r;
      comm_->nChannels = presetChannels;
      ncclResult_t res = ncclTopoPreset(comm_.get(), graphs_, &topoRanks_[r]);
      std::copy(ringRows.begin(), ringRows.end(), ringIntra);
      if (res != ncclSuccess) return res;
    }
    return ncclSuccess;
  }

  // What init.cc does between AllGather3 and Postset(): settle the final count, then call Postset(). The links
  // Postset() hands out are overwritten first, so a channel it leaves alone shows up as kStale.
  ncclResult_t postset(int nChannels) {
    for (int c = 0; c < MAXCHANNELS; c++) {
      ncclChannel& ch = comm_->channels[c];
      ch.ring.prev = ch.ring.next = kStale;
      ch.tree.up = ch.tree.down[0] = kStale;
      ch.tree.upIndex = ch.tree.downIndices[0] = kStale;
      ch.collnetChain.up = ch.collnetChain.down[0] = kStale;
    }
    comm_->nChannels = nChannels;
    struct ncclTopoRanks* all[kRanks];
    for (int r = 0; r < kRanks; r++) all[r] = &topoRanks_[r];
    int firstRanks[1] = {0};
    int treePatterns[1] = {graphs_[NCCL_ALGO_TREE]->pattern};
    std::vector<int> rings(kRanks * MAXCHANNELS);
    return ncclTopoPostset(comm_.get(), firstRanks, treePatterns, all, rings.data(), graphs_, nullptr, /*nc=*/1);
  }

 private:
  // Row c is 0..kRanks-1, rotated left by c when `rotate` is set so every row gives a rank different neighbors.
  static void fillChain(ncclTopoGraph* g, int nChannels, bool rotate) {
    g->nChannels = nChannels;
    for (int c = 0; c < nChannels; c++) {
      for (int i = 0; i < kRanks; i++) g->intra[c * kRanks + i] = rotate ? (i + c) % kRanks : i;
    }
  }

  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclTopoSystem> topo_;
  std::unique_ptr<ncclSharedResources> shared_;
  std::vector<std::unique_ptr<ncclTopoGraph>> graphStore_;
  ncclTopoGraph* graphs_[NCCL_NUM_ALGORITHMS];
  ncclTopoRanks topoRanks_[kRanks];
  int rankToNode_[kRanks] = {0, 0, 0, 0};
  int rankToLocalRank_[kRanks] = {0, 1, 2, 3};
};

class ConnectMicrotest : public ::testing::TestWithParam<int> {
 protected:
  void SetUp() override {
    ResetGraphFakes();
    g_generateRings = real_graph_gen::generateRings;
    g_findRingCutIndices = real_graph_gen::findRingCutIndices;
  }
  void TearDown() override { ResetGraphFakes(); }

  // Channel c of the final count takes its intra-node links from preset row (c % finalChannels) % presetChannels.
  // The tree and CollNet rows are rotated, so any other row gives this rank different neighbors.
  static void ExpectIntraLinks(const ncclComm* comm, int rank, int presetChannels, int finalChannels) {
    const int prev = (rank + kRanks - 1) % kRanks;
    const int next = (rank + 1) % kRanks;
    for (int c = 0; c < comm->nChannels; c++) {
      const int row = (c % finalChannels) % presetChannels;
      const int pos = (rank - row + kRanks) % kRanks;
      const ncclChannel& ch = comm->channels[c];
      EXPECT_EQ(pos == 0 ? -1 : prev, ch.tree.up) << "rank " << rank << " channel " << c;
      EXPECT_EQ(pos == 0 ? -1 : ncclFlowTreeIndexIntra, ch.tree.upIndex) << "rank " << rank << " channel " << c;
      EXPECT_EQ(pos == kRanks - 1 ? -1 : next, ch.tree.down[0]) << "rank " << rank << " channel " << c;
      EXPECT_EQ(pos == kRanks - 1 ? -1 : ncclFlowTreeIndexIntra, ch.tree.downIndices[0])
          << "rank " << rank << " channel " << c;
      EXPECT_EQ(pos == 0 ? kRanks : prev, ch.collnetChain.up) << "rank " << rank << " channel " << c;
      EXPECT_EQ(pos == kRanks - 1 ? -1 : next, ch.collnetChain.down[0]) << "rank " << rank << " channel " << c;
    }
  }
};

// The Navi SHM shape: graph generation forces many rings while the tree search finds fewer channels, so Preset()
// fills 3 channels and the count grows to 6 after AllGather3. Postset() then doubles 6 to 12 on gfx1201, so the
// duplicate half is live as well. Every live channel must carry the links of the preset row it maps onto.
TEST_P(ConnectMicrotest, PresetPostset_ChannelCountGrowsPastPreset_EveryChannelHasTheIntraNodeTree) {
  const int rank = GetParam();
  const int kRingChannels = 6;
  const int kTreeChannels = 3;
  g_params["P2P_DISABLE"] = 1;
  ConnectScene scene("gfx1201", kRingChannels, kTreeChannels);
  ASSERT_EQ(ncclSuccess, scene.presetAllRanks(rank, kTreeChannels));
  ASSERT_EQ(ncclSuccess, scene.postset(kRingChannels));

  ncclComm* comm = scene.comm();
  ASSERT_EQ(2 * kRingChannels, comm->nChannels);
  ExpectIntraLinks(comm, rank, kTreeChannels, kRingChannels);
  for (int c = 0; c < kTreeChannels; c++) {
    EXPECT_NE(-1, comm->channels[c].ring.prev) << "rank " << rank << " channel " << c;
    EXPECT_NE(kStale, comm->channels[c].ring.prev) << "rank " << rank << " channel " << c;
  }
  for (int c = kTreeChannels; c < comm->nChannels; c++) {
    const int src = (c % kRingChannels) % kTreeChannels;
    EXPECT_EQ(comm->channels[src].ring.prev, comm->channels[c].ring.prev) << "rank " << rank << " channel " << c;
    EXPECT_EQ(comm->channels[src].ring.next, comm->channels[c].ring.next) << "rank " << rank << " channel " << c;
  }
}

// No growth: the count Preset() saw is the final one, and the duplicate half mirrors the first.
TEST_P(ConnectMicrotest, PresetPostset_ChannelCountUnchanged_DuplicatesMirrorTheFirstHalf) {
  const int rank = GetParam();
  const int kChannels = 2;
  ConnectScene scene("gfx1201", kChannels, kChannels);
  ASSERT_EQ(ncclSuccess, scene.presetAllRanks(rank, kChannels));
  ASSERT_EQ(ncclSuccess, scene.postset(kChannels));

  ncclComm* comm = scene.comm();
  ASSERT_EQ(2 * kChannels, comm->nChannels);
  ExpectIntraLinks(comm, rank, kChannels, kChannels);
}

// A peer reporting fewer channels shrinks the count below what Preset() filled; the surviving channels keep their
// rows and their duplicates mirror them, rather than picking up preset rows 2 and 3.
TEST_P(ConnectMicrotest, PresetPostset_ChannelCountShrinksBelowPreset_EveryChannelHasTheIntraNodeTree) {
  const int rank = GetParam();
  const int kPresetChannels = 4;
  const int kFinalChannels = 2;
  ConnectScene scene("gfx1201", kPresetChannels, kPresetChannels);
  ASSERT_EQ(ncclSuccess, scene.presetAllRanks(rank, kPresetChannels));
  ASSERT_EQ(ncclSuccess, scene.postset(kFinalChannels));

  ncclComm* comm = scene.comm();
  ASSERT_EQ(2 * kFinalChannels, comm->nChannels);
  ExpectIntraLinks(comm, rank, kPresetChannels, kFinalChannels);
}

INSTANTIATE_TEST_SUITE_P(EveryRank, ConnectMicrotest, ::testing::Range(0, kRanks));

// Postset() refuses a peer whose topoRanks Preset() never filled instead of building channels from poison.
TEST(ConnectMicrotestReject, PresetPostset_PeerWithoutPresetChannels_IsRejected) {
  ConnectScene scene("gfx1201", 2, 2);
  ASSERT_EQ(ncclSuccess, scene.presetAllRanks(0, 2));
  scene.topoRanks(2).nChannels = 0;
  EXPECT_EQ(ncclInternalError, scene.postset(2));
}

// gfx1151 routes Postset() through connectRingsLoadBalanced; failing its allocation must still free the scratch.
TEST(ConnectMicrotestReject, PresetPostset_LoadBalancedRingsFail_FreesEveryScratchArray) {
  ConnectScene scene("gfx1151", 2, 2);
  ASSERT_EQ(ncclSuccess, scene.presetAllRanks(0, 2));
  g_postsetLive.clear();
  g_postsetAllocs = 0;
  g_failCallocIn = "connectRingsLoadBalanced";
  const ncclResult_t res = scene.postset(2);
  g_failCallocIn = nullptr;
  EXPECT_EQ(ncclSystemError, res);
  EXPECT_EQ(8, g_postsetAllocs) << "Postset should have allocated all eight scratch arrays before failing";
  EXPECT_EQ(0u, g_postsetLive.size()) << "Postset scratch arrays leaked on the error path";
  g_postsetLive.clear();
}

}  // namespace
