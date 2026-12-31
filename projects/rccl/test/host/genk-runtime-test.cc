/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// ncclGenkInitTreeTopology (src/genk_runtime.cc) splits every tree channel into LSA and GIN peers for the general
// kernels. Each peer must keep the Flow connection index connect.cc gave its edge (NCCL 2.32.6, "Flow: distinguish
// FIFO slots, slices and peer indices"): the kernels select FIFO and connection state by index, never by rank or by
// the peer's position in ncclTree::down.

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ScopedHook.h"
#include "alloc.h"
#include "comm.h"
#include "fakes/nccl_fakes.h"
#include "sym_kernels.h"

namespace {
// The genk tables are uploaded to device memory; here they stay in host memory the test reads back.
std::vector<std::pair<void*, size_t>> g_genkAllocs;

template <typename T>
ncclResult_t MicroCudaCalloc(T** ptr, size_t nelem) {
  *ptr = static_cast<T*>(std::calloc(nelem ? nelem : 1, sizeof(T)));
  if (*ptr == nullptr) return ncclSystemError;
  g_genkAllocs.emplace_back(*ptr, nelem);
  return ncclSuccess;
}
template <typename T>
ncclResult_t MicroHostCalloc(T** ptr, size_t nelem) {
  return MicroCudaCalloc(ptr, nelem);
}
template <typename T>
ncclResult_t MicroCudaMemcpy(T* dst, T* src, size_t nelem) {
  std::memcpy(dst, src, nelem * sizeof(T));
  return ncclSuccess;
}
void MicroPushCudaFree(struct ncclComm*, void*) {}
ncclResult_t MicroUnfakedDevr(struct ncclComm*, ...) {
  ADD_FAILURE() << "genk devComm creation is not faked";
  return ncclInternalError;
}
}  // namespace

#undef ncclCudaCalloc
#undef ncclCalloc
#define ncclCudaCalloc(ptr, nelem, ...) MicroCudaCalloc(ptr, nelem)
#define ncclCalloc(ptr, nelem) MicroHostCalloc(ptr, nelem)
#define ncclCudaMemcpy MicroCudaMemcpy
#define ncclCommPushCudaFree MicroPushCudaFree
#define ncclDevrInitOnce MicroUnfakedDevr
#define ncclDevrCommCreateAsync MicroUnfakedDevr
#define ncclDevrCommCreateInternal MicroUnfakedDevr
#include GENK_RUNTIME_CC_PATH
#undef ncclDevrCommCreateInternal
#undef ncclDevrCommCreateAsync
#undef ncclDevrInitOnce
#undef ncclCommPushCudaFree
#undef ncclCudaMemcpy
#undef ncclCalloc
#undef ncclCudaCalloc

namespace {

constexpr int kChild0 = ncclFlowTreeIndexChild0, kChild1 = ncclFlowTreeIndexChild1, kIntra = ncclFlowTreeIndexIntra;

struct Edge {
  int peer, index;
};

class FlowGenkTreeIndexMicrotest : public ::testing::Test {
 protected:
  std::unique_ptr<ncclComm> comm_ = std::make_unique<ncclComm>();
  // Ranks 0-3 share node 0 with this rank (1); ranks 4-7 are on node 1.
  std::vector<int> rankToNode_{0, 0, 0, 0, 1, 1, 1, 1};

  void SetUp() override {
    ResetNcclFakes();
    comm_->nRanks = 8;
    comm_->rank = 1;
    comm_->node = 0;
    comm_->nNodes = 2;
    comm_->rankToNode = rankToNode_.data();
    for (int c = 0; c < MAXCHANNELS; c++) Link(c, {-1, -1}, {});
  }
  void TearDown() override {
    for (auto& alloc : g_genkAllocs) std::free(alloc.first);
    g_genkAllocs.clear();
    ResetNcclFakes();
  }

  void Link(int c, Edge up, std::vector<Edge> down) {
    ncclTree& tree = comm_->channels[c].tree;
    tree.up = up.peer;
    tree.upIndex = up.index;
    for (int x = 0; x < NCCL_MAX_TREE_ARITY; x++) {
      tree.down[x] = x < (int)down.size() ? down[x].peer : -1;
      tree.downIndices[x] = x < (int)down.size() ? down[x].index : -1;
    }
  }

  const ncclGenkTree& Genk(int c) const { return comm_->symkState.genkComm.trees[c]; }
};

// Child indices are deliberately out of down-slot order (a compacted tree), and no rank equals its index.
TEST_F(FlowGenkTreeIndexMicrotest, InitTreeTopology_EachPeerKeepsItsEdgesFlowIndex) {
  comm_->symkState.genkComm.nTreeChannels = 3;
  Link(0, {2, kIntra}, {{0, kIntra}, {5, kChild1}, {4, kChild0}});
  Link(1, {6, kChild0}, {{-1, -1}, {3, kIntra}, {7, kChild1}});
  Link(2, {-1, kChild1}, {{-1, kChild0}, {-1, kChild1}, {-1, kIntra}});  // stale indices on unlinked edges
  Link(3, {7, kChild1}, {{5, kChild0}});                                 // beyond nTreeChannels

  ASSERT_EQ(ncclSuccess, ncclGenkInitTreeTopology(comm_.get()));
  ASSERT_EQ(1u, g_genkAllocs.size());
  EXPECT_EQ(comm_->symkState.genkComm.trees, g_genkAllocs[0].first);
  EXPECT_EQ(3u, g_genkAllocs[0].second);

  const ncclGenkTree& t0 = Genk(0);
  EXPECT_EQ(2, t0.upLsa);
  EXPECT_EQ(-1, t0.upGin);
  EXPECT_EQ(kIntra, t0.upIndex);
  EXPECT_EQ(0, t0.downLsa);
  EXPECT_EQ(kIntra, t0.downLsaIndex);
  EXPECT_EQ(5, t0.downGin[0]);
  EXPECT_EQ(kChild1, t0.downGinIndices[0]);
  EXPECT_EQ(4, t0.downGin[1]);
  EXPECT_EQ(kChild0, t0.downGinIndices[1]);

  const ncclGenkTree& t1 = Genk(1);
  EXPECT_EQ(-1, t1.upLsa);
  EXPECT_EQ(6, t1.upGin);
  EXPECT_EQ(kChild0, t1.upIndex);
  EXPECT_EQ(3, t1.downLsa);
  EXPECT_EQ(kIntra, t1.downLsaIndex);
  EXPECT_EQ(7, t1.downGin[0]);
  EXPECT_EQ(kChild1, t1.downGinIndices[0]);
  EXPECT_EQ(-1, t1.downGin[1]);
  EXPECT_EQ(-1, t1.downGinIndices[1]);

  const ncclGenkTree& t2 = Genk(2);
  for (int v : {t2.upLsa, t2.upGin, t2.upIndex, t2.downLsa, t2.downLsaIndex, t2.downGin[0], t2.downGin[1],
                t2.downGinIndices[0], t2.downGinIndices[1]}) {
    EXPECT_EQ(-1, v);
  }
}

// One LSA connection index per part is available to the tree kernels, and two GIN ones.
TEST_F(FlowGenkTreeIndexMicrotest, InitTreeTopology_RejectsChildrenBeyondTheGenkConnections) {
  const struct {
    std::vector<Edge> down;
    const char* warning;
  } cases[] = {{{{2, kIntra}, {3, kChild0}}, "more than one LSA child"},
               {{{4, kChild0}, {5, kChild1}, {6, kIntra}}, "more than two GIN children"}};
  for (const auto& k : cases) {
    std::string warnings;
    ScopedHook debugLog(g_ncclDebugLog, [&](ncclDebugLogLevel level, unsigned long, const char*, int, const char* msg) {
      if (level == NCCL_LOG_WARN) warnings += msg;
    });
    comm_->symkState.genkComm.nTreeChannels = 2;
    comm_->symkState.genkComm.trees = nullptr;
    Link(0, {-1, -1}, {});
    Link(1, {-1, -1}, k.down);
    EXPECT_EQ(ncclInternalError, ncclGenkInitTreeTopology(comm_.get())) << k.warning;
    EXPECT_NE(std::string::npos, warnings.find(k.warning)) << warnings;
    EXPECT_NE(std::string::npos, warnings.find("channel 1")) << warnings;
    EXPECT_TRUE(g_genkAllocs.empty()) << k.warning;
  }
}

}  // namespace
