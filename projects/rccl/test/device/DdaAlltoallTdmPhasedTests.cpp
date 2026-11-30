/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// One-GPU tests for the peer-phased peer-major TDM AllToAll push (ddaAllToAllFabricTdmPushPeerPhased, behind
// RCCL_DDA_A2A_TDM_PEERS_IN_FLIGHT). Every simulated rank owns its scratch, flag buffer, send and receive buffers on
// GPU 0; one dispatch runs all ranks (blockIdx.y = rank) through ddaA2ATdmPushPeerPhasedBody, so they are co-resident
// and push to each other's scratch. After every call the receive buffers must equal a host AllToAll bit for bit (the
// default kernel's contract), nothing past the receive buffers or the slots may change, and the flag buffers must hold
// what the host derives: per push block the launch's epoch in the slot of every phase's source rank, then the last
// piece of each phase (q * pieces + nPieces - 1) in the slot of that phase's peer (a piece wins where both land in one
// slot), toggle flags 0 and epoch cells at the next epoch. Held blocks and a held rank check that no push overtakes
// an entry and no drain overtakes a piece. The host raises the abort flag after a watchdog, so a lost post fails a test
// instead of hanging it.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "DeviceTestBase.hpp"
#include "algorithms/dda/alltoall/alltoall_dda_fabric_tdm_phased.h"
#include "tdm/tdmCopy.h"

namespace RcclUnitTesting {

namespace {

using dda::common::DdaKernelParams;
using dda::common::FabricGpuBarrier;
using FlagType = FabricGpuBarrier::FlagType;

constexpr int kTile = dda::common::kDdaA2ATdmTileBytes;
constexpr int kUnroll = dda::common::kDdaA2ATdmWindowBytes / kTile;
constexpr int kWave = dda::common::kDdaA2ATdmWave;
constexpr auto kWatchdog = std::chrono::seconds(10);
// How long a held block waits before the host releases it: ample time for every other block to run ahead.
constexpr auto kHoldTime = std::chrono::milliseconds(100);
constexpr uint8_t kCanary = 0xC5;
constexpr uint32_t kCanaryWord = 0xC5C5C5C5u;
// Canary bytes after every scratch and receive buffer.
constexpr size_t kTailBytes = 3 * kTile;

// FabricGpuBarrier's layout (test/host/algorithms/dda/fabric/FabricGpuBarrierState.h); a barrier is built from it the
// way FabricGpuBarrier::mallocAndInit would, without the fabric handle exchange one GPU does not need.
struct BarrierImage {
  int nBlocks;
  int selfRank;
  int nRanks;
  FlagType** peerFlags;
  DdaKernelParams params;
  bool aborted;
  bool useEpoch;
};
static_assert(sizeof(BarrierImage) == sizeof(FabricGpuBarrier), "FabricGpuBarrier layout changed");
static_assert(std::is_trivially_copyable<FabricGpuBarrier>::value, "FabricGpuBarrier is no longer a plain value");

struct RankArgs {
  uint8_t* recv;
  const uint8_t* send;
  FabricGpuBarrier barrier;
};

// Block `block` of rank `rank` waits for *go before it enters the body. rank < 0: no hold. block < 0 holds the whole
// rank: its block 0 waits for *go, counts in *violations every word of the first scanWords of its scratch that is no
// longer the canary (no peer may write there before the rank posts its entries), then sets *release for its other
// blocks.
struct Hold {
  int rank;
  int block;
  const uint32_t* go;
  size_t scanWords;
  uint32_t* release;
  unsigned* violations;
};

// All ranks in one dispatch: rank blockIdx.y runs the peer-phased body over its blockIdx.x.
__global__ void __launch_bounds__(dda::common::kDdaA2ATdmMaxWarpsPerBlock* kWave)
phasedAllRanks(uint8_t* const* scratch, const RankArgs* ranks, size_t bytesPerRank, int nRanks, int blocksPerPeer,
               unsigned pieces, unsigned drain, int groups, Hold hold) {
#if TDM_SUPPORTED
  const int rank = static_cast<int>(blockIdx.y);
  const bool wholeRank = rank == hold.rank && hold.block < 0;
  if (wholeRank && blockIdx.x != 0) {
    if (threadIdx.x == 0) {
      while (__scoped_atomic_load_n(hold.release, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) == 0) {
        __builtin_amdgcn_s_sleep(8);
      }
    }
    __syncthreads();
  } else if (rank == hold.rank && (wholeRank || static_cast<int>(blockIdx.x) == hold.block)) {
    if (threadIdx.x == 0) {
      while (__scoped_atomic_load_n(hold.go, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) == 0) {
        __builtin_amdgcn_s_sleep(8);
      }
    }
    __syncthreads();
    if (wholeRank) {
      const uint32_t* mine = reinterpret_cast<const uint32_t*>(scratch[rank]);
      unsigned bad = 0;
      for (size_t i = threadIdx.x; i < hold.scanWords; i += blockDim.x) {
        bad += __scoped_atomic_load_n(mine + i, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) != kCanaryWord;
      }
      if (bad != 0) {
        __scoped_atomic_fetch_add(hold.violations, bad, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        __scoped_atomic_store_n(hold.release, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
      }
    }
  }
  const RankArgs& a = ranks[rank];
  FabricGpuBarrier barrier = a.barrier;
  dda::common::ddaA2ATdmPushPeerPhasedBody<kTile, kUnroll>(scratch, a.recv, a.send, bytesPerRank, rank, nRanks,
                                                            blocksPerPeer, pieces, drain, groups, barrier);
#else
  (void)scratch;
  (void)ranks;
  (void)bytesPerRank;
  (void)nRanks;
  (void)blocksPerPeer;
  (void)pieces;
  (void)drain;
  (void)groups;
  (void)hold;
  __builtin_trap();
#endif
}

// Send byte i of rank r in call `call`.
uint8_t sendByte(int rank, size_t i, int call) {
  uint64_t x = (static_cast<uint64_t>(rank) * 0x9E3779B97F4A7C15ull) ^ (i * 0xBF58476D1CE4E5B9ull) ^
               (static_cast<uint64_t>(call + 1) * 0x94D049BB133111EBull);
  x ^= x >> 29;
  return static_cast<uint8_t>(x ^ (x >> 17));
}

// Host-mapped flag the device polls: the abort flag standing in for comm->abortFlagDev, or a hold's go flag.
class AbortFlag {
public:
  AbortFlag() {
    HIP_EXPECT(hipHostMalloc(reinterpret_cast<void**>(&host_), sizeof(uint32_t),
                             hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable));
    if (host_ != nullptr) {
      *host_ = 0;
    }
  }
  ~AbortFlag() {
    if (host_ != nullptr) {
      HIP_EXPECT(hipHostFree(host_));
    }
  }
  AbortFlag(const AbortFlag&) = delete;
  AbortFlag& operator=(const AbortFlag&) = delete;

  const uint32_t* dev() const {
    void* dev = nullptr;
    HIP_EXPECT(hipHostGetDevicePointer(&dev, host_, 0));
    return static_cast<const uint32_t*>(dev);
  }
  DdaKernelParams params() const { return DdaKernelParams{dev()}; }
  void raise() {
    if (host_ != nullptr) {
      __atomic_store_n(host_, 1u, __ATOMIC_SEQ_CST);
    }
  }

private:
  uint32_t* host_ = nullptr;
};

// Waits for the stream, raising the abort flag after `limit`; returns true if it had to. Never abandons a running
// kernel: its buffers are freed only after it returns.
bool waitOrAbort(hipStream_t stream, AbortFlag& abort, std::chrono::milliseconds limit) {
  const auto start = std::chrono::steady_clock::now();
  bool fired = false;
  while (hipStreamQuery(stream) == hipErrorNotReady) {
    if (!fired && std::chrono::steady_clock::now() - start > limit) {
      abort.raise();
      fired = true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  HIP_EXPECT(hipStreamSynchronize(stream));
  return fired;
}

struct PhasedShape {
  int nRanks;
  int blocksPerPeer;
  unsigned drain;  // Drain blocks per other source, 1..blocksPerPeer (the peer-phased kernel needs drain blocks).
  int warps;       // Waves per block.
};

class DdaAlltoallTdmPhased : public DeviceTestBase {
protected:
  void SetUp() override {
    DeviceTestBase::SetUp();
    if (!isGfx1250() || !tdm::IsTdmCopySupported(0)) {
      GTEST_SKIP() << "the TDM AllToAll push runs on gfx1250 with the TDM toolchain only";
    }
  }

  void TearDown() override {
    if (stream_ != nullptr) {
      HIP_EXPECT(hipStreamDestroy(stream_));
    }
    for (void* p : allocations_) {
      HIP_EXPECT(hipFree(p));
    }
  }

  void* deviceAlloc(size_t bytes, int fill) {
    void* p = nullptr;
    HIP_EXPECT(hipMalloc(&p, bytes));
    if (p != nullptr) {
      allocations_.push_back(p);
      HIP_EXPECT(hipMemset(p, fill, bytes));
    }
    return p;
  }

  int PushBlocks() const { return shape_.nRanks * shape_.blocksPerPeer; }

  // Buffers of every rank for chunks of up to maxBytesPerRank, and zeroed flag buffers of the production size for the
  // grid (toggle flags, epoch flags, epoch cells).
  void Build(const PhasedShape& s, size_t maxBytesPerRank) {
    ASSERT_GT(s.drain, 0u);
    ASSERT_LE(s.drain, static_cast<unsigned>(s.blocksPerPeer));
    shape_ = s;
    grid_ = static_cast<unsigned>(PushBlocks()) + s.drain * (s.nRanks - 1);
    maxBytes_ = maxBytesPerRank;
    flagWords_ = (2 * static_cast<size_t>(s.nRanks) + 1) * grid_;
    HIP_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
    HIP_CHECK(hipFuncSetAttribute(reinterpret_cast<const void*>(phasedAllRanks),
                                  hipFuncAttributeMaxDynamicSharedMemorySize,
                                  s.warps * dda::common::kDdaA2ATdmWindowBytes));
    std::vector<uint8_t*> scratch(s.nRanks);
    for (int r = 0; r < s.nRanks; ++r) {
      scratch[r] = static_cast<uint8_t*>(deviceAlloc(ScratchBytes(), kCanary));
      flags_.push_back(static_cast<FlagType*>(deviceAlloc(flagWords_ * sizeof(FlagType), 0)));
      send_.push_back(static_cast<uint8_t*>(deviceAlloc(maxBytes_ * s.nRanks, 0)));
      recv_.push_back(static_cast<uint8_t*>(deviceAlloc(RecvBytes(), kCanary)));
    }
    scratchHost_ = scratch;
    expFlags_.assign(s.nRanks, std::vector<FlagType>(flagWords_, 0));
    scratchTable_ = static_cast<uint8_t**>(deviceAlloc(s.nRanks * sizeof(uint8_t*), 0));
    HIP_CHECK(hipMemcpy(scratchTable_, scratch.data(), s.nRanks * sizeof(uint8_t*), hipMemcpyHostToDevice));
    auto** flagTable = static_cast<FlagType**>(deviceAlloc(s.nRanks * sizeof(FlagType*), 0));
    HIP_CHECK(hipMemcpy(flagTable, flags_.data(), s.nRanks * sizeof(FlagType*), hipMemcpyHostToDevice));
    std::vector<RankArgs> args(s.nRanks);
    for (int r = 0; r < s.nRanks; ++r) {
      const BarrierImage image{static_cast<int>(grid_), r, s.nRanks, flagTable, abort_.params(), false, true};
      std::memcpy(&args[r].barrier, &image, sizeof(image));
      // The layout check: the image's flag lands where FabricGpuBarrier keeps it.
      ASSERT_TRUE(args[r].barrier.epochFlags());
      args[r].recv = recv_[r];
      args[r].send = send_[r];
    }
    ranks_ = static_cast<RankArgs*>(deviceAlloc(s.nRanks * sizeof(RankArgs), 0));
    HIP_CHECK(hipMemcpy(ranks_, args.data(), s.nRanks * sizeof(RankArgs), hipMemcpyHostToDevice));
  }

  size_t ScratchBytes() const { return maxBytes_ * shape_.nRanks + kTailBytes; }
  size_t RecvBytes() const { return maxBytes_ * shape_.nRanks + kTailBytes; }

  // The piece count of an identity whose offset has `ids` blocks, as the kernel derives it.
  size_t Pieces(size_t bytesPerRank, unsigned pieces, int ids) const {
    const size_t nTiles = (bytesPerRank + kTile - 1) / kTile;
    const size_t stride = static_cast<size_t>(ids) * shape_.warps * kUnroll;
    const size_t nRounds = (nTiles + stride - 1) / stride;
    const size_t perPiece = (nRounds + pieces - 1) / pieces;
    return (nRounds + perPiece - 1) / perPiece;
  }

  void Upload(size_t bytesPerRank, int call) {
    for (int r = 0; r < shape_.nRanks; ++r) {
      std::vector<uint8_t> h(bytesPerRank * shape_.nRanks);
      for (size_t i = 0; i < h.size(); ++i) {
        h[i] = sendByte(r, i, call);
      }
      HIP_CHECK(hipMemcpy(send_[r], h.data(), h.size(), hipMemcpyHostToDevice));
    }
  }

  // ranks < nRanks dispatches only the first `ranks` simulated ranks (the others never start).
  void Launch(size_t bytesPerRank, unsigned pieces, int groups, int ranks = 0,
              Hold hold = Hold{-1, -1, nullptr, 0, nullptr, nullptr}) {
    hipLaunchKernelGGL(phasedAllRanks, dim3(grid_, ranks > 0 ? ranks : shape_.nRanks), dim3(shape_.warps * kWave),
                       shape_.warps * dda::common::kDdaA2ATdmWindowBytes, stream_, scratchTable_, ranks_,
                       bytesPerRank, shape_.nRanks, shape_.blocksPerPeer, pieces, shape_.drain, groups, hold);
    HIP_CHECK(hipGetLastError());
  }

  // Epoch of the next launch, as epochBegin reads it: 1 on zeroed cells, then epoch + maxPhases * pieces + 2 per
  // launch. Also advances the expected flags by what one call of bytesPerRank posts; slots this call does not post to
  // keep the earlier calls' values.
  void Advance(size_t bytesPerRank, unsigned pieces, int groups) {
    using dda::common::ddaA2ATdmPhaseGroup;
    using dda::common::ddaA2ATdmPhaseOffset;
    using dda::common::ddaA2ATdmPhases;
    const int n = shape_.nRanks;
    const int bpp = shape_.blocksPerPeer;
    const int b = static_cast<int>(grid_);
    const FlagType span = static_cast<FlagType>(ddaA2ATdmPhases(n, groups, 0)) * pieces;
    epoch_ = next_;
    next_ = epoch_ + span + 2;
    auto epochIdx = [&](int rank, int block) {
      return static_cast<size_t>(n) * b + static_cast<size_t>(block) * n + static_cast<size_t>(rank);
    };
    for (int s = 0; s < n; ++s) {
      for (int blk = 0; blk < bpp; ++blk) {
        expFlags_[s][epochIdx(s, blk)] = epoch_ + 2 + static_cast<FlagType>(Pieces(bytesPerRank, pieces, bpp) - 1);
      }
      for (int blk = bpp; blk < PushBlocks(); ++blk) {
        const int g = ddaA2ATdmPhaseGroup(n, groups, (blk - bpp) / bpp);
        const int phases = ddaA2ATdmPhases(n, groups, g);
        const FlagType last = static_cast<FlagType>(Pieces(bytesPerRank, pieces, phases * bpp) - 1);
        // The entries first, then the pieces: where both land in one slot the piece is the final value.
        for (int q = 0; q < phases; ++q) {
          expFlags_[(s - ddaA2ATdmPhaseOffset(groups, g, q) + n) % n][epochIdx(s, blk)] = epoch_;
        }
        for (int q = 0; q < phases; ++q) {
          expFlags_[(s + ddaA2ATdmPhaseOffset(groups, g, q)) % n][epochIdx(s, blk)] =
              epoch_ + 2 + static_cast<FlagType>(q) * pieces + last;
        }
      }
      for (int e = 0; e < b; ++e) {
        expFlags_[s][2 * static_cast<size_t>(n) * b + e] = epoch_ + span + 1;
      }
    }
  }

  // Receive buffers equal the host AllToAll of call `call`; canaries after them and after the slots are intact; flags
  // equal the host model.
  void Check(size_t bytesPerRank, int call) {
    const int n = shape_.nRanks;
    for (int r = 0; r < n; ++r) {
      std::vector<uint8_t> recv(RecvBytes());
      HIP_CHECK(hipMemcpy(recv.data(), recv_[r], recv.size(), hipMemcpyDeviceToHost));
      size_t wrong = 0;
      size_t firstWrong = SIZE_MAX;
      for (int s = 0; s < n; ++s) {
        for (size_t i = 0; i < bytesPerRank; ++i) {
          if (recv[s * bytesPerRank + i] != sendByte(s, static_cast<size_t>(r) * bytesPerRank + i, call)) {
            firstWrong = std::min(firstWrong, s * bytesPerRank + i);
            ++wrong;
          }
        }
      }
      EXPECT_EQ(wrong, 0u) << "rank " << r << " call " << call << " first wrong byte " << firstWrong;
      size_t tailHits = 0;
      for (size_t i = maxBytes_ * n; i < recv.size(); ++i) {
        tailHits += recv[i] != kCanary;
      }
      EXPECT_EQ(tailHits, 0u) << "rank " << r << " wrote past its receive buffer";
      std::vector<uint8_t> scratch(ScratchBytes());
      HIP_CHECK(hipMemcpy(scratch.data(), scratchHost_[r], scratch.size(), hipMemcpyDeviceToHost));
      size_t outside = 0;
      for (size_t i = maxBytes_ * n; i < scratch.size(); ++i) {
        outside += scratch[i] != kCanary;
      }
      EXPECT_EQ(outside, 0u) << "rank " << r << ": a push left the slots";

      std::vector<FlagType> flags(flagWords_);
      HIP_CHECK(hipMemcpy(flags.data(), flags_[r], flags.size() * sizeof(FlagType), hipMemcpyDeviceToHost));
      size_t flagDiffs = 0;
      size_t firstFlagDiff = SIZE_MAX;
      for (size_t i = 0; i < flagWords_; ++i) {
        if (flags[i] != expFlags_[r][i]) {
          firstFlagDiff = std::min(firstFlagDiff, i);
          ++flagDiffs;
        }
      }
      EXPECT_EQ(flagDiffs, 0u) << "rank " << r << " flag words differ from the model, first at " << firstFlagDiff
                               << " (toggle flags end at 0, epoch flags hold entries and last pieces per phase)";
      // Independent of the model: no word may reach the next launch's epoch, or that launch could pass a wait early.
      size_t tooHigh = 0;
      for (FlagType f : flags) {
        tooHigh += static_cast<int32_t>(f - next_) >= 0;
      }
      EXPECT_EQ(tooHigh, 0u) << "rank " << r << ": a flag word reached the next launch's epoch " << next_;
    }
  }

  // One call: upload, launch, wait (aborting after kWatchdog), check.
  void RunOnce(size_t bytesPerRank, unsigned pieces, int groups, int call) {
    Upload(bytesPerRank, call);
    if (HasFatalFailure()) {
      return;
    }
    Advance(bytesPerRank, pieces, groups);
    if (HasFatalFailure()) {
      return;
    }
    Launch(bytesPerRank, pieces, groups);
    if (HasFatalFailure()) {
      return;
    }
    ASSERT_FALSE(waitOrAbort(stream_, abort_, kWatchdog)) << "peer-phased push stuck, call " << call;
    Check(bytesPerRank, call);
  }

  PhasedShape shape_{};
  unsigned grid_ = 0;
  size_t maxBytes_ = 0;
  size_t flagWords_ = 0;
  FlagType epoch_ = 0;
  FlagType next_ = 1;
  hipStream_t stream_ = nullptr;
  AbortFlag abort_;
  std::vector<void*> allocations_;
  std::vector<uint8_t*> send_, recv_, scratchHost_;
  std::vector<FlagType*> flags_;
  std::vector<std::vector<FlagType>> expFlags_;
  uint8_t** scratchTable_ = nullptr;
  RankArgs* ranks_ = nullptr;
};

// 1 MiB + 48 B per peer: 129 tiles, a partial last tile.
constexpr size_t kChunk = (1 << 20) + 48;

// Four ranks, two groups: group 0 pushes offsets 1 then 3, group 1 offset 2. Offset 2 sends its entry and its pieces to
// one rank and slot (2k = n), and offset 1's entry shares a slot with offset 3's pieces (1 + 3 = n): entries go first.
TEST_F(DdaAlltoallTdmPhased, FourRanksTwoGroupsEntriesAndPiecesShareSlots) {
  Build({/*nRanks=*/4, /*blocksPerPeer=*/2, /*drain=*/2, /*warps=*/2}, kChunk);
  ASSERT_FALSE(HasFatalFailure());
  RunOnce(kChunk, 3, /*groups=*/2, 0);
}

// Three and four ranks with the default (nRanks - 1) / 2 = 1 group: at three ranks every entry shares a slot with the
// other phase's pieces (offsets 1 and 2 sum to nRanks).
TEST_F(DdaAlltoallTdmPhased, ThreeRanksDefaultOneGroup) {
  Build({3, 2, 1, 2}, kChunk);
  ASSERT_FALSE(HasFatalFailure());
  RunOnce(kChunk, 3, 1, 0);
}

TEST_F(DdaAlltoallTdmPhased, FourRanksDefaultOneGroup) {
  Build({4, 2, 2, 2}, kChunk);
  ASSERT_FALSE(HasFatalFailure());
  RunOnce(kChunk, 2, 1, 0);
}

// Five ranks, one group: one destination at a time (four phases per block), one drain block for two slices.
TEST_F(DdaAlltoallTdmPhased, FiveRanksOneGroupPushesOnePeerAtATime) {
  Build({5, 2, 1, 2}, kChunk);
  ASSERT_FALSE(HasFatalFailure());
  RunOnce(kChunk, 3, 1, 0);
}

// Six ranks, two groups of three and two phases: unequal groups get blocks in proportion to their phases.
TEST_F(DdaAlltoallTdmPhased, SixRanksUnevenGroups) {
  Build({6, 1, 1, 4}, kChunk);
  ASSERT_FALSE(HasFatalFailure());
  RunOnce(kChunk, 4, 2, 0);
}

// Seventeen ranks on one-wave blocks with 8 (the default (nRanks - 1) / 2), 3 and 15 groups on the same flags: the
// slots of a block change peers between calls, and every call must still see only its own epoch.
TEST_F(DdaAlltoallTdmPhased, SeventeenRanksOneWaveBlocks) {
  Build({17, 1, 1, 1}, 8 * 1024 + 16);
  ASSERT_FALSE(HasFatalFailure());
  const int groups[] = {8, 3, 15};
  for (int call = 0; call < 3; ++call) {
    SCOPED_TRACE("groups " + std::to_string(groups[call]));
    RunOnce(call == 1 ? 4 * 1024 : 8 * 1024 + 16, call == 1 ? 2 : 1, groups[call], call);
    if (HasFatalFailure()) {
      return;
    }
  }
}

// Repeated calls of different sizes, piece counts and groups on the same flags: each call's epoch span is larger than
// any value the previous call posted.
TEST_F(DdaAlltoallTdmPhased, RepeatedCallsOfDifferentSizesPiecesAndGroups) {
  const size_t sizes[] = {kChunk, 160 << 10, (3 << 20) + 16, 16, kChunk};
  const unsigned pieces[] = {1, 2, 3, 1, 32};
  const int groups[] = {1, 2, 3, 2, 1};
  Build({5, 2, 2, 4}, sizes[2]);
  ASSERT_FALSE(HasFatalFailure());
  for (int call = 0; call < 5; ++call) {
    SCOPED_TRACE("call " + std::to_string(call));
    RunOnce(sizes[call], pieces[call], groups[call], call);
    if (HasFatalFailure()) {
      return;
    }
  }
}

// One capture, three replays with fresh send data: each replay reads its epoch from the cells the last one advanced.
TEST_F(DdaAlltoallTdmPhased, FourRanksGraphReplays) {
  Build({4, 2, 1, 2}, kChunk);
  ASSERT_FALSE(HasFatalFailure());
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed));
  Launch(kChunk, 2, 2);
  HIP_CHECK(hipStreamEndCapture(stream_, &graph));
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  for (int replay = 0; replay < 3; ++replay) {
    Upload(kChunk, replay);
    Advance(kChunk, 2, 2);
    HIP_CHECK(hipGraphLaunch(exec, stream_));
    const bool stuck = waitOrAbort(stream_, abort_, kWatchdog);
    EXPECT_FALSE(stuck) << "replay " << replay << " stuck";
    if (stuck) {
      break;
    }
    Check(kChunk, replay);
  }
  HIP_EXPECT(hipGraphExecDestroy(exec));
  HIP_EXPECT(hipGraphDestroy(graph));
}

// Rank 1's first push block of group 0 is held at launch: its peers' pushes into rank 1 wait for its entries, the drain
// blocks of its peers wait for its pieces of both phases, and the call still ends with every byte in place.
TEST_F(DdaAlltoallTdmPhased, HeldPushBlockDelaysOnlyItsWork) {
  Build({5, 2, 1, 2}, kChunk);
  ASSERT_FALSE(HasFatalFailure());
  AbortFlag go;
  const int heldBlock = shape_.blocksPerPeer;  // group 0, identity 0
  Upload(kChunk, 0);
  Advance(kChunk, 3, 2);
  Launch(kChunk, 3, 2, 0, Hold{1, heldBlock, go.dev(), 0, nullptr, nullptr});
  std::this_thread::sleep_for(kHoldTime);
  go.raise();
  ASSERT_FALSE(waitOrAbort(stream_, abort_, kWatchdog)) << "peer-phased push stuck after the hold";
  Check(kChunk, 0);
}

// Every block of rank 2 is held: no peer may push into rank 2's scratch before its blocks post their entries, so the
// scratch is still all canary when its block 0 is released. The call must still finish and check.
TEST_F(DdaAlltoallTdmPhased, NoPushLandsBeforeTheLateRanksEntry) {
  Build({5, 2, 1, 2}, kChunk);
  ASSERT_FALSE(HasFatalFailure());
  auto* counters = static_cast<uint32_t*>(deviceAlloc(2 * sizeof(uint32_t), 0));
  ASSERT_NE(counters, nullptr);
  AbortFlag go;
  Upload(kChunk, 0);
  Advance(kChunk, 2, 2);
  const size_t scanWords = kChunk * shape_.nRanks / sizeof(uint32_t);
  Launch(kChunk, 2, 2, 0, Hold{2, -1, go.dev(), scanWords, counters, counters + 1});
  std::this_thread::sleep_for(kHoldTime);
  go.raise();
  ASSERT_FALSE(waitOrAbort(stream_, abort_, kWatchdog)) << "peer-phased push stuck after the hold";
  Check(kChunk, 0);
  uint32_t violations = ~0u;
  HIP_EXPECT(hipMemcpy(&violations, counters + 1, sizeof(violations), hipMemcpyDeviceToHost));
  EXPECT_EQ(violations, 0u) << "a push landed in the late rank's scratch before its entry";
}

// A rank that never starts: the others wait for its entries, pieces and exit flags until the abort flag rises, then
// end instead of hanging.
TEST_F(DdaAlltoallTdmPhased, MissingRankEndsOnAbort) {
  Build({5, 1, 1, 2}, kChunk);
  ASSERT_FALSE(HasFatalFailure());
  Upload(kChunk, 0);
  Launch(kChunk, 1, 2, /*ranks=*/4);
  EXPECT_TRUE(waitOrAbort(stream_, abort_, std::chrono::milliseconds(500)))
      << "the launch finished without rank 4's entries";
}

} // namespace

} // namespace RcclUnitTesting
