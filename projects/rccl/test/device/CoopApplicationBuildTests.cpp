/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Device tests for nccl_device/coop.h as an application compiles it: RCCL's own
// -DROCM_VERSION is not visible there, so the warp-sync gate comes from HIP.
#undef ROCM_VERSION

#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <cstdio>
#include <string>
#include <vector>

#include "DeviceTestBase.hpp"

#include "nccl_device/coop.h"

static_assert(NCCL_COOP_HAS_WARP_SYNC == (HIP_VERSION_MAJOR >= 7),
              "coop.h must take the warp-sync gate from HIP when ROCM_VERSION is undefined");

namespace RcclUnitTesting {
namespace {

constexpr int kWaves = 4;
// Wave 1 publishes this late, so a block barrier that releases early is seen by thread 0.
// wall_clock64() ticks: clock64() is a 20-bit counter on gfx11 and can wrap inside the loop.
constexpr long long kPublishDelayTicks = 200000;

struct CoopThreadCase {
  __device__ static bool participates(int lane) { return lane == 0; }
  __device__ static void sync() { ncclCoopThread().sync(); }
};

struct CoopWarpCase {
  __device__ static bool participates(int) { return true; }
  __device__ static void sync() { ncclCoopWarp().sync(); }
};

struct CoopLanesCase {
  __device__ static bool participates(int lane) { return lane < 2; }
  __device__ static void sync() { ncclCoopLanes(0x3).sync(); }
};

// Only wave 1 runs the sub-warp coop sync. If that sync is a block-wide
// __syncthreads(), it pairs with the block barrier the other waves reach, and
// thread 0 sums the slots before wave 1 has published its own.
template <typename Case>
__global__ void kernelCoopSyncInOneWave(int* out) {
  __shared__ int slots[kWaves];
  const int wave = threadIdx.x / warpSize;
  const int lane = threadIdx.x % warpSize;
  if (threadIdx.x < kWaves) slots[threadIdx.x] = 0;
  __syncthreads();
  if (wave == 1 && Case::participates(lane)) Case::sync();
  if (lane == 0) {
    if (wave == 1) {
      const long long start = wall_clock64();
      while (wall_clock64() - start < kPublishDelayTicks) {
      }
    }
    slots[wave] = 1;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int sum = 0;
    for (int w = 0; w < kWaves; ++w) sum += slots[w];
    *out = sum;
  }
}

class CoopApplicationBuildTest : public DeviceTestBase {
protected:
  int warpSize_ = 0;

  void SetUp() override {
    DeviceTestBase::SetUp();
    hipDeviceProp_t prop{};
    ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
    warpSize_ = prop.warpSize;
    ASSERT_TRUE(warpSize_ == 32 || warpSize_ == 64) << warpSize_;
  }

  template <typename Case>
  void runCase() {
    if (HIP_VERSION_MAJOR < 7) {
      GTEST_SKIP() << "HIP < 7 has no __syncwarp; coop sync is block-wide by design";
    }
    DeviceBuffer<int> out(1);
    ASSERT_NO_FATAL_FAILURE(out.zero());
    kernelCoopSyncInOneWave<Case><<<1, kWaves * warpSize_>>>(out.ptr);
    ASSERT_NO_FATAL_FAILURE(syncAndCheck());
    EXPECT_EQ(out.download(), kWaves);
  }
};

TEST_F(CoopApplicationBuildTest, CoopThreadSyncIsNotBlockBarrier) {
  runCase<CoopThreadCase>();
}

TEST_F(CoopApplicationBuildTest, CoopWarpSyncIsNotBlockBarrier) {
  runCase<CoopWarpCase>();
}

TEST_F(CoopApplicationBuildTest, CoopLanesSyncIsNotBlockBarrier) {
  runCase<CoopLanesCase>();
}

// ---------------------------------------------------------------------------
// Rank, size and lane-mask queries on every coop kind, as an application
// kernel makes them. Results are per thread; the host derives the expected
// values from the device's wave size, so the same checks run on wave32 and
// wave64 parts.
// ---------------------------------------------------------------------------

using Mask = unsigned long long;
static_assert(sizeof(ncclCoopMask_t) == sizeof(Mask), "AMD coop masks are 64-bit");

constexpr int kAbsent = -1;  // Written by threads that are not in the coop.

// The lanes a wave of this size has; ncclCoopLanes drops the rest.
Mask laneWindow(int warpSize) {
  return warpSize == 64 ? ~Mask(0) : (Mask(1) << warpSize) - 1;
}

int popcount(Mask m) {
  return __builtin_popcountll(m);
}

// Lane of the rank-th (0-based) set bit of m, or -1.
int nthLane(Mask m, int rank) {
  for (int lane = 0; lane < 64; ++lane) {
    if (((m >> lane) & 1) && rank-- == 0) return lane;
  }
  return -1;
}

std::string hexMask(Mask m) {
  char buf[32];
  snprintf(buf, sizeof(buf), "0x%llx", m);
  return buf;
}

struct LanesResult {
  int rank;
  int size;
  int numThreads;
  Mask mask;
};

__global__ void kernelCoopLanes(Mask m, LanesResult* out) {
  const int lane = threadIdx.x % warpSize;
  LanesResult r{kAbsent, kAbsent, kAbsent, 0};
  if ((m >> lane) & 1) {
    const ncclCoopLanes coop(m);
    r = {coop.thread_rank(), coop.size(), coop.num_threads(), ncclCoopGetLaneMask(coop)};
  }
  out[threadIdx.x] = r;
}

// One row per coop kind, in this order.
enum TraitKind { kThread, kTile16, kWarp, kLanes1, kWarpSpan, kCta, kTraitKinds };

struct TraitRow {
  int isThread;
  int withinWarp;
  Mask laneMask;
};

template <typename Coop>
__device__ TraitRow traitsOf(Coop coop) {
  return {ncclCoopIsThread(coop), ncclCoopWithinWarp(coop), ncclCoopGetLaneMask(coop)};
}

__global__ void kernelCoopTraits(TraitRow* rows, int* ctaThreads) {
  TraitRow* r = rows + threadIdx.x * kTraitKinds;
  r[kThread] = traitsOf(ncclCoopThread());
  r[kTile16] = traitsOf(ncclCoopTile<16>());
  r[kWarp] = traitsOf(ncclCoopWarp());
  r[kLanes1] = traitsOf(ncclCoopLanes(1));
  r[kWarpSpan] = traitsOf(ncclCoopWarpSpan(0, 2, 0));
  r[kCta] = traitsOf(ncclCoopCta());
  ctaThreads[threadIdx.x] = ncclCoopCta().num_threads();
}

// divergent: only lanes with lane % 3 == 0 write, from inside the branch.
__global__ void kernelCoopCoalesced(Mask* divergent, Mask* lanes, Mask* other) {
  const int lane = threadIdx.x % warpSize;
  if (lane % 3 == 0) divergent[threadIdx.x] = ncclCoopCoalesced().lmask;
  lanes[threadIdx.x] = ncclCoopCoalesced(ncclCoopLanes(0xF0)).lmask;
  other[threadIdx.x] = ncclCoopGetLaneMask(ncclCoopCoalesced(ncclCoopCta()));
}

struct BcastRow {
  int warp;
  int lanes;
  int warpSpan;
  int cta;
};

constexpr int kBcastValueBase = 1000;  // Thread t contributes kBcastValueBase + t.

__global__ void kernelCoopBcast(Mask lanesMask, int lanesRoot, BcastRow* out) {
  ncclCoopNamedBarrierInit();
  const int tid = threadIdx.x;
  const int lane = tid % warpSize;
  const int v = kBcastValueBase + tid;
  BcastRow r{kAbsent, kAbsent, kAbsent, kAbsent};
  r.warp = ncclCoopBcast(ncclCoopWarp(), v, 7);
  if ((lanesMask >> lane) & 1) r.lanes = ncclCoopBcast(ncclCoopLanes(lanesMask), v, lanesRoot);
  if (tid < 2 * warpSize) r.warpSpan = ncclCoopBcast(ncclCoopWarpSpan(0, 2, 0), v, 3);
  r.cta = ncclCoopBcast(ncclCoopCta(), v, 5);
  out[tid] = r;
}

enum AnyKind { kAnyCta, kAnyWarp, kAnyTile16, kAnyLanes5, kAnyWarpSpan, kAnyKinds };

struct AnyRow {
  int rank;
  int size;
  int numThreads;
};

__device__ AnyRow queryThroughAny(ncclCoopAny coop, bool doSync) {
  const AnyRow r{coop.thread_rank(), coop.size(), coop.num_threads()};
  if (doSync) coop.sync();
  return r;
}

__global__ void kernelCoopAny(AnyRow* out) {
  // Kernel-owned barrier slots, as the bitcode binding passes them: the span's
  // sync() is reached through the vtable.
  __shared__ ncclCoopNamedBarrierSlot slots[ncclCoopNamedBarrierSlots];
  ncclCoopNamedBarrierInit(slots);
  const int tid = threadIdx.x;
  const int lane = tid % warpSize;
  AnyRow* r = out + tid * kAnyKinds;
  for (int k = 0; k < kAnyKinds; ++k) r[k] = {kAbsent, kAbsent, kAbsent};
  r[kAnyCta] = queryThroughAny(ncclCoopCta(), true);
  r[kAnyWarp] = queryThroughAny(ncclCoopWarp(), true);
  r[kAnyTile16] = queryThroughAny(ncclCoopTile<16>(), true);
  // Without warp sync, Lanes::sync() is __syncthreads(), which a lane subset must not call.
  if (lane == 0 || lane == 2) r[kAnyLanes5] = queryThroughAny(ncclCoopLanes(0x5), NCCL_COOP_HAS_WARP_SYNC);
  if (tid < 2 * warpSize) r[kAnyWarpSpan] = queryThroughAny(ncclCoopWarpSpan(0, 2, 1, slots), true);
}

// Each lane in the mask reports its rank among the mask's lanes. The full and
// upper-lane masks are the wave64 cases: lanes 32-63 must count lanes 32 up to
// themselves, not stop at lane 31.
TEST_F(CoopApplicationBuildTest, CoopLanesRankSizeAndMask) {
  constexpr int kThreads = 64;
  const Mask window = laneWindow(warpSize_);
  for (const Mask m : {Mask(0x5), Mask(0xFFFFFFFFu), ~Mask(0), Mask(0x0000F0000000000Full)}) {
    SCOPED_TRACE("mask=" + hexMask(m));
    DeviceBuffer<LanesResult> out(kThreads);
    kernelCoopLanes<<<1, kThreads>>>(m, out.ptr);
    ASSERT_NO_FATAL_FAILURE(syncAndCheck());
    const std::vector<LanesResult> got = out.copyTo();
    const Mask eff = m & window;
    for (int t = 0; t < kThreads; ++t) {
      const int lane = t % warpSize_;
      if (!((eff >> lane) & 1)) {
        EXPECT_EQ(got[t].rank, kAbsent) << "t=" << t;
        continue;
      }
      EXPECT_EQ(got[t].rank, popcount(eff & ((Mask(1) << lane) - 1))) << "t=" << t;
      EXPECT_EQ(got[t].size, popcount(eff)) << "t=" << t;
      EXPECT_EQ(got[t].numThreads, popcount(eff)) << "t=" << t;
      EXPECT_EQ(got[t].mask, eff) << "t=" << t;
    }
  }
}

TEST_F(CoopApplicationBuildTest, CoopTraitsAtRuntime) {
  constexpr int kThreads = 128;
  DeviceBuffer<TraitRow> rows(kThreads * kTraitKinds);
  DeviceBuffer<int> ctaThreads(kThreads);
  kernelCoopTraits<<<1, kThreads>>>(rows.ptr, ctaThreads.ptr);
  ASSERT_NO_FATAL_FAILURE(syncAndCheck());
  const std::vector<TraitRow> got = rows.copyTo();
  const std::vector<int> cta = ctaThreads.copyTo();
  const Mask full = ~Mask(0);
  for (int t = 0; t < kThreads; ++t) {
    const int lane = t % warpSize_;
    const TraitRow want[kTraitKinds] = {
      {1, 1, Mask(1) << lane},                       // kThread
      {0, 1, Mask(0xFFFF) << (lane & ~15)},          // kTile16
      {0, 1, laneWindow(warpSize_)},                 // kWarp
      {0, 1, Mask(1)},                               // kLanes1
      {0, 0, full},                                  // kWarpSpan
      {0, 0, full},                                  // kCta
    };
    for (int k = 0; k < kTraitKinds; ++k) {
      const TraitRow& g = got[t * kTraitKinds + k];
      EXPECT_EQ(g.isThread, want[k].isThread) << "t=" << t << " kind=" << k;
      EXPECT_EQ(g.withinWarp, want[k].withinWarp) << "t=" << t << " kind=" << k;
      EXPECT_EQ(g.laneMask, want[k].laneMask) << "t=" << t << " kind=" << k;
    }
    EXPECT_EQ(cta[t], kThreads) << "t=" << t;
  }
}

TEST_F(CoopApplicationBuildTest, CoopCoalescedUnderDivergence) {
  constexpr int kThreads = 64;
  DeviceBuffer<Mask> divergent(kThreads), lanes(kThreads), other(kThreads);
  ASSERT_NO_FATAL_FAILURE(divergent.zero());
  kernelCoopCoalesced<<<1, kThreads>>>(divergent.ptr, lanes.ptr, other.ptr);
  ASSERT_NO_FATAL_FAILURE(syncAndCheck());
  Mask every3rd = 0;
  for (int lane = 0; lane < warpSize_; lane += 3) every3rd |= Mask(1) << lane;
  const std::vector<Mask> gotDivergent = divergent.copyTo();
  const std::vector<Mask> gotLanes = lanes.copyTo();
  const std::vector<Mask> gotOther = other.copyTo();
  for (int t = 0; t < kThreads; ++t) {
    const int lane = t % warpSize_;
    EXPECT_EQ(gotDivergent[t], lane % 3 == 0 ? every3rd : Mask(0)) << "t=" << t;
    EXPECT_EQ(gotLanes[t], Mask(0xF0)) << "t=" << t;
    EXPECT_EQ(gotOther[t], laneWindow(warpSize_)) << "t=" << t;
  }
}

// Every participant gets the root's value. Lanes roots are ranks within the
// mask; the masks with lanes past 31 are the wave64 cases and are skipped on
// wave32 parts, where those lanes do not exist.
TEST_F(CoopApplicationBuildTest, CoopBcastAllKinds) {
  constexpr int kThreads = 128;
  struct LanesCase {
    Mask mask;
    int root;
  };
  const LanesCase cases[] = {
    {0xFF00, 2},                              // lanes 8-15, root lane 10
    {(Mask(1) << 40) | (Mask(1) << 4), 1},    // lanes 4 and 40, root lane 40
    {Mask(0xFF) << 40, 0},                    // lanes 40-47, root lane 40
  };
  for (const LanesCase& c : cases) {
    const Mask eff = c.mask & laneWindow(warpSize_);
    if (eff != c.mask) continue;
    SCOPED_TRACE("lanes mask=" + hexMask(c.mask) + " root=" + std::to_string(c.root));
    DeviceBuffer<BcastRow> out(kThreads);
    kernelCoopBcast<<<1, kThreads>>>(c.mask, c.root, out.ptr);
    ASSERT_NO_FATAL_FAILURE(syncAndCheck());
    const std::vector<BcastRow> got = out.copyTo();
    const int lanesRootLane = nthLane(eff, c.root);
    ASSERT_GE(lanesRootLane, 0);
    for (int t = 0; t < kThreads; ++t) {
      const int lane = t % warpSize_;
      const int waveBase = t - lane;
      EXPECT_EQ(got[t].warp, kBcastValueBase + waveBase + 7) << "t=" << t;
      EXPECT_EQ(got[t].lanes, (eff >> lane) & 1 ? kBcastValueBase + waveBase + lanesRootLane : kAbsent)
        << "t=" << t;
      EXPECT_EQ(got[t].warpSpan, t < 2 * warpSize_ ? kBcastValueBase + 3 : kAbsent) << "t=" << t;
      EXPECT_EQ(got[t].cta, kBcastValueBase + 5) << "t=" << t;
    }
  }
}

// ncclCoopAny forwards rank, size and sync to the coop it was built from.
TEST_F(CoopApplicationBuildTest, CoopAnyErasesEveryKind) {
  constexpr int kThreads = 128;
  DeviceBuffer<AnyRow> out(kThreads * kAnyKinds);
  kernelCoopAny<<<1, kThreads>>>(out.ptr);
  ASSERT_NO_FATAL_FAILURE(syncAndCheck());
  const std::vector<AnyRow> got = out.copyTo();
  const AnyRow absent{kAbsent, kAbsent, kAbsent};
  for (int t = 0; t < kThreads; ++t) {
    const int lane = t % warpSize_;
    const AnyRow want[kAnyKinds] = {
      {t, kThreads, kThreads},                                                // kAnyCta
      {lane, warpSize_, warpSize_},                                           // kAnyWarp
      {lane % 16, 16, 16},                                                    // kAnyTile16
      lane == 0 ? AnyRow{0, 2, 2} : lane == 2 ? AnyRow{1, 2, 2} : absent,     // kAnyLanes5
      t < 2 * warpSize_ ? AnyRow{t, 2 * warpSize_, 2 * warpSize_} : absent,   // kAnyWarpSpan
    };
    for (int k = 0; k < kAnyKinds; ++k) {
      const AnyRow& g = got[t * kAnyKinds + k];
      EXPECT_EQ(g.rank, want[k].rank) << "t=" << t << " kind=" << k;
      EXPECT_EQ(g.size, want[k].size) << "t=" << t << " kind=" << k;
      EXPECT_EQ(g.numThreads, want[k].numThreads) << "t=" << t << " kind=" << k;
    }
  }
}

} // namespace
} // namespace RcclUnitTesting
