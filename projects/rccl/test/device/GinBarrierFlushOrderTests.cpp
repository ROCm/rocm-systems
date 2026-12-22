/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Single-GPU ncclGinBarrierSession checks over stub leaves on a borrowed backend slot, for the per-peer barrier and
// the signal-efficient phase barrier: no thread may signal a peer while another CTA thread is still flushing (NCCL
// 2.32.6 "GIN barrier bugfix: add coop sync between flush and signal"), and every (context, peer) flush, signal and
// wait happens exactly once, on the right signal slot.

#ifdef __CLANG_RDC__
#error "GinBarrierFlushOrderTests.cpp must stay non-RDC: its stub specializations would ODR-merge with other TUs"
#endif

// Compile only the borrowed backend slot, whose leaves are stubbed below; skip gin_device_api.h since the real
// backend headers are not needed. The NCCL_GIN_GPI_ENABLE #undef/#define only forces that dispatch case on.
#undef NCCL_GIN_PROXY_ENABLE
#define NCCL_GIN_PROXY_ENABLE 0
#undef NCCL_GIN_GDAKI_ENABLE
#define NCCL_GIN_GDAKI_ENABLE 0
#undef NCCL_GIN_ROCSHMEM_GDA_ENABLE
#define NCCL_GIN_ROCSHMEM_GDA_ENABLE 0
#undef NCCL_GIN_ANVIL_SDMA_ENABLE
#define NCCL_GIN_ANVIL_SDMA_ENABLE 0
#undef NCCL_GIN_EFA_GDA_ENABLE
#define NCCL_GIN_EFA_GDA_ENABLE 0
#undef NCCL_GIN_GPI_ENABLE
#define NCCL_GIN_GPI_ENABLE 1
#define _NCCL_GIN_DEVICE_API_H_

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "DeviceTestBase.hpp"
#include "nccl_device/coop.h"
#include "nccl_device/gin/gin_device_common.h"
#include "nccl_device/gin/gin_device_host_common.h"

// GPI is not compiled under HIP, so its dispatch slot is only borrowed as a mock: no GPI behaviour is exercised.
constexpr auto kMockBackend = NCCL_NET_DEVICE_GIN_GPI;

namespace RcclUnitTesting {
namespace {

// Every barrier wait reads this word, so every signal reads as already arrived and no mutant can hang a wait.
constexpr uint64_t kArrivedSignal = uint64_t{1} << 20;

// Hit grids are indexed [contextId * kMaxPeers + peer or signal id].
constexpr int kMaxCtx = 16;
constexpr int kMaxPeers = 256;
constexpr int kGridSize = kMaxCtx * kMaxPeers;

// ctx.handle points here. The (context 0, peer 0) flush is held back; thread 0 owns it in every shape.
struct BarrierRecord {
  unsigned int flushesDone;
  unsigned int expectedFlushes;
  unsigned int signals;
  unsigned int earlySignals;   // Signals posted while flushesDone < expectedFlushes.
  unsigned int strongSignals;  // Signals posted as strong.
  unsigned int earlyReturns;   // Threads that left the barrier while flushesDone < expectedFlushes.
  unsigned int strongSignal;   // SupportsStrongSignal reply.
  unsigned int phaseBarrier;   // Nonzero: BarrierOptions asks for the signal-efficient phase barrier (syncPhase).
  unsigned int expectedSignalId[kMaxCtx];
  unsigned int badSignals;     // Signals with a wrong type, id, op or op argument.
  unsigned int offGrid;        // Flushes, signals or waits outside the hit grids.
  uint64_t slowFlushTicks;
  uint64_t signalWord;
  unsigned int flushHits[kGridSize];   // [ctx][peer] FlushAsync calls.
  unsigned int signalHits[kGridSize];  // [ctx][peer] signals.
  unsigned int waitHits[kGridSize];    // [ctx][signal id] waits.
};

NCCL_DEVICE_INLINE void hit(BarrierRecord* rec, unsigned int* grid, int ctx, int index) {
  if (0 <= ctx && ctx < kMaxCtx && 0 <= index && index < kMaxPeers) {
    atomicAdd(&grid[ctx * kMaxPeers + index], 1u);
  } else {
    atomicAdd(&rec->offGrid, 1u);
  }
}

NCCL_DEVICE_INLINE void finishFlush(BarrierRecord* rec, bool slow) {
  if (slow) {
    const uint64_t t0 = wall_clock64();
    while (wall_clock64() - t0 < rec->slowFlushTicks) {
      __builtin_amdgcn_s_sleep(8);
    }
  }
  atomicAdd(&rec->flushesDone, 1u);
}

NCCL_DEVICE_INLINE bool flushesPending(BarrierRecord* rec) {
  return atomicAdd(&rec->flushesDone, 0u) < rec->expectedFlushes;
}

}  // namespace
}  // namespace RcclUnitTesting

using RcclUnitTesting::BarrierRecord;

template <>
struct ncclGinApi_FlushAsync<kMockBackend> {
  // The request remembers whether this is the slow (context 0, peer 0) flush for the Wait stub.
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, int peer, ncclGinRequest_t* outRequest, bool,
                                      ncclGinDescriptorSmem*, uint32_t) {
    BarrierRecord* rec = static_cast<BarrierRecord*>(ctx.handle);
    RcclUnitTesting::hit(rec, rec->flushHits, ctx.contextId, peer);
    *outRequest = ncclGinRequest_t{};
    outRequest->opaque[0] = (ctx.contextId == 0 && peer == 0) ? 1 : 0;
  }
};
template <>
struct ncclGinApi_Wait<kMockBackend> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinRequest_t& request, bool, ncclGinDescriptorSmem*,
                                      cuda::memory_order, uint32_t*) {
    RcclUnitTesting::finishFlush(static_cast<BarrierRecord*>(ctx.handle), request.opaque[0] != 0);
  }
};
template <>
struct ncclGinApi_Flush<kMockBackend> {
  // The one-context fence: the whole CTA calls in, thread 0 completes the single, slow flush.
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop, bool, ncclGinDescriptorSmem*, cuda::memory_order,
                                      uint32_t*) {
    if (threadIdx.x == 0) {
      RcclUnitTesting::finishFlush(static_cast<BarrierRecord*>(ctx.handle), true);
    }
  }
};
template <>
struct ncclGinApi_Put<kMockBackend> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop, int peer, bool, ncclGinWindow_t, size_t, ncclGinWindow_t,
                                      size_t, size_t, ncclGinSignalDescriptor signal, ncclGinSignalOp_t op,
                                      uint64_t opArg, bool, ncclGinCounter_t, bool, ncclGinDescriptorSmem*,
                                      cuda::thread_scope, cuda::thread_scope, uint32_t = ncclGinOptFlagsDefault) {
    BarrierRecord* rec = static_cast<BarrierRecord*>(ctx.handle);
    atomicAdd(&rec->signals, 1u);
    RcclUnitTesting::hit(rec, rec->signalHits, ctx.contextId, peer);
    if (static_cast<unsigned int>(ctx.contextId) >= RcclUnitTesting::kMaxCtx ||
        signal.type != NCCL_GIN_SIGNAL_TYPE_INDEXED ||
        signal.indexedSignal.signalId != rec->expectedSignalId[ctx.contextId] || op != ncclGinSignalInc || opArg != 1) {
      atomicAdd(&rec->badSignals, 1u);
    }
    if (signal.isStrong) {
      atomicAdd(&rec->strongSignals, 1u);
    }
    if (RcclUnitTesting::flushesPending(rec)) {
      atomicAdd(&rec->earlySignals, 1u);
    }
  }
};
template <>
struct ncclGinApi_GetSignalPtr<kMockBackend> {
  // Only the barrier's waitSignal calls reach here, once per wait.
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx ctx, uint32_t signal) {
    BarrierRecord* rec = static_cast<BarrierRecord*>(ctx.handle);
    RcclUnitTesting::hit(rec, rec->waitHits, ctx.contextId, static_cast<int>(signal));
    return {&rec->signalWord, 0};
  }
};
template <>
struct ncclGinApi_SupportsStrongSignal<kMockBackend> {
  // Weak by default, so the Put fence must flush before signalling.
  NCCL_DEVICE_INLINE static bool call(ncclGinCtx ctx) {
    return static_cast<BarrierRecord*>(ctx.handle)->strongSignal != 0;
  }
};
template <>
struct ncclGinApi_BarrierOptions<kMockBackend> {
  NCCL_DEVICE_INLINE static ncclGinBarrierOptions_t call(ncclGinCtx ctx) {
    return static_cast<BarrierRecord*>(ctx.handle)->phaseBarrier ? NCCL_GIN_BARRIER_SIGNAL_EFFICIENT :
                                                                   NCCL_GIN_BARRIER_DEFAULT;
  }
};

#include "nccl_device/impl/core__funcs.h"
#include "nccl_device/impl/gin__funcs.h"
#include "nccl_device/impl/gin_barrier__funcs.h"

namespace RcclUnitTesting {
namespace {

constexpr int kThreads = 256;
// A block narrower than every loop, so each one must stride rather than run a single item per thread.
constexpr int kNarrowThreads = 2;
// How long the (context 0, peer 0) flush is held back, so the other wavefronts reach the signal loop first.
constexpr uint64_t kSlowFlushMs = 20;

template <bool kAllContexts>
__global__ void kernelBarrier(ncclDevComm comm, ncclGinFenceLevel fence, BarrierRecord* rec) {
  ncclGinBarrierHandle handle{};
  if (kAllContexts) {
    ncclGinBarrierSession<ncclCoopCta> bar(ncclCoopCta{}, ncclGinAllContexts(comm), ncclTeamWorld(comm), handle, 0);
    bar.sync(ncclCoopCta{}, cuda::memory_order_relaxed, fence);
  } else {
    ncclGinBarrierSession<ncclCoopCta> bar(ncclCoopCta{}, ncclGin(comm, 0), ncclTeamWorld(comm), handle, 0);
    bar.sync(ncclCoopCta{}, cuda::memory_order_relaxed, fence);
  }
  if (flushesPending(rec)) {
    atomicAdd(&rec->earlyReturns, 1u);
  }
}

// (contexts x peers, calling rank): items == threads, items > threads, items < threads.
struct Shape {
  int nCtx;
  int nRanks;
  int rank;
};
constexpr Shape kShapes[] = {{16, 16, 0}, {3, 100, 37}, {2, 8, 5}};

struct BarrierRun {
  bool allContexts = true;
  int nRanks = 16;
  int nCtx = 16;
  int rank = 0;
  int threads = kThreads;
  ncclGinFenceLevel fence = ncclGinFenceLevel::Put;
  bool phaseBarrier = false;
  bool strongSignal = false;
  int startPhase = 0;  // Initial phase of context 0.

  // Adjacent contexts start out of phase so using context 0's slot for every signal fails.
  int phaseFor(int ctx) const {
    return phaseBarrier ? (startPhase + ctx) % 2 : 0;
  }
};

std::string describe(const BarrierRun& cfg) {
  std::ostringstream os;
  os << (cfg.phaseBarrier ? "phase" : "per-peer") << (cfg.allContexts ? " all-contexts " : " one-context ")
     << cfg.nCtx << "x" << cfg.nRanks << " rank=" << cfg.rank << " threads=" << cfg.threads
     << " fence=" << static_cast<int>(cfg.fence) << " strong=" << cfg.strongSignal << " startPhase=" << cfg.startPhase;
  return os.str();
}

// Compares a [ctx][index] hit grid, naming the first few cells that differ.
testing::AssertionResult sameGrid(const char* what, const unsigned int* got, const std::vector<unsigned int>& want) {
  int bad = 0;
  std::ostringstream os;
  for (int i = 0; i < kGridSize; i++) {
    if (got[i] != want[i]) {
      if (bad < 4) {
        os << " [ctx " << i / kMaxPeers << ", " << i % kMaxPeers << "]=" << got[i] << " want " << want[i];
      }
      bad++;
    }
  }
  if (bad == 0) {
    return testing::AssertionSuccess();
  }
  return testing::AssertionFailure() << what << ": " << bad << " cells differ:" << os.str();
}

class GinBarrierFlushOrderTest : public DeviceTestBase {
protected:
  struct Result {
    BarrierRecord rec;
    std::vector<uint64_t> shadows;
  };

  static bool hasPut(const BarrierRun& cfg) { return cfg.fence & ncclGinFenceLevel::Put; }
  static bool hasGet(const BarrierRun& cfg) { return cfg.fence & ncclGinFenceLevel::Get; }
  static int contexts(const BarrierRun& cfg) { return cfg.allContexts ? cfg.nCtx : 1; }
  // Signals each context sends, and the arrivals the barrier waits for: self is included only on Put.
  static int peerSignals(const BarrierRun& cfg) { return hasPut(cfg) ? cfg.nRanks : cfg.nRanks - 1; }
  static unsigned int signalCount(const BarrierRun& cfg) {
    return static_cast<unsigned int>(contexts(cfg) * peerSignals(cfg));
  }
  // Flushes per fenceFlush call; the Put one is skipped on a strong-signal backend.
  static unsigned int flushesPerFence(const BarrierRun& cfg) {
    return cfg.allContexts ? static_cast<unsigned int>(cfg.nCtx * cfg.nRanks) : 1u;
  }
  static unsigned int flushCount(const BarrierRun& cfg) {
    const unsigned int fences = (hasPut(cfg) && !cfg.strongSignal ? 1u : 0u) + (hasGet(cfg) ? 1u : 0u);
    return fences * flushesPerFence(cfg);
  }

  Result run(const BarrierRun& cfg) {
    Result res{};
    int wallClockKhz = 0;
    EXPECT_EQ(hipDeviceGetAttribute(&wallClockKhz, hipDeviceAttributeWallClockRate, 0), hipSuccess);
    EXPECT_GT(wallClockKhz, 0);
    const size_t nShadows = static_cast<size_t>(cfg.nCtx) * cfg.nRanks;
    std::vector<uint64_t> shadows(nShadows, 0);
    for (int ctx = 0; ctx < cfg.nCtx; ctx++) {
      shadows[static_cast<size_t>(ctx) * cfg.nRanks] = static_cast<uint64_t>(cfg.phaseFor(ctx)) << ncclGinBarrierPhaseBit;
    }
    DeviceBuffer<BarrierRecord> rec(1);
    DeviceBuffer<uint64_t> dShadows(nShadows);
    DeviceBuffer<uint32_t> abortFlag(1);
    abortFlag.zero();
    dShadows.copyFrom(shadows);
    std::vector<BarrierRecord> init(1);
    init[0].expectedFlushes = flushCount(cfg);
    init[0].strongSignal = cfg.strongSignal ? 1u : 0u;
    init[0].phaseBarrier = cfg.phaseBarrier ? 1u : 0u;
    for (int ctx = 0; ctx < kMaxCtx; ctx++) {
      init[0].expectedSignalId[ctx] = cfg.phaseBarrier ? cfg.phaseFor(ctx) : cfg.rank;
    }
    init[0].slowFlushTicks = kSlowFlushMs * static_cast<uint64_t>(wallClockKhz);
    init[0].signalWord = kArrivedSignal;
    rec.copyFrom(init);
    ncclDevComm comm{};
    comm.rank = cfg.rank;
    comm.nRanks = cfg.nRanks;
    comm.ginConnectionCount = 1;
    comm.ginConnectionStride = 1;
    comm.ginNetDeviceTypes[0] = kMockBackend;
    comm.ginHandles[0] = rec.ptr;
    comm.ginSignalCount = cfg.nRanks;
    comm.ginSignalShadows = dShadows.ptr;
    comm.ginContextCount = cfg.nCtx;
    comm.abortFlag = abortFlag.ptr;
    if (cfg.allContexts) {
      kernelBarrier<true><<<1, cfg.threads>>>(comm, cfg.fence, rec.ptr);
    } else {
      kernelBarrier<false><<<1, cfg.threads>>>(comm, cfg.fence, rec.ptr);
    }
    syncAndCheck();
    res.rec = rec.copyTo()[0];
    res.shadows = dShadows.copyTo();
    return res;
  }

  // One CTA-wide barrier through the one-context fence: a single flush, one signal per peer.
  static BarrierRun oneContext() {
    BarrierRun cfg;
    cfg.allContexts = false;
    cfg.nRanks = kThreads;
    cfg.nCtx = 1;
    return cfg;
  }

  static BarrierRun shaped(const Shape& s, ncclGinFenceLevel fence, bool phaseBarrier) {
    BarrierRun cfg;
    cfg.nCtx = s.nCtx;
    cfg.nRanks = s.nRanks;
    cfg.rank = s.rank;
    cfg.fence = fence;
    cfg.phaseBarrier = phaseBarrier;
    return cfg;
  }

  // Put fence: every signal follows every flush, and the barrier returns only after them.
  void expectPutOrdering(const BarrierRecord& r, const BarrierRun& cfg) {
    EXPECT_EQ(r.flushesDone, flushCount(cfg));
    EXPECT_EQ(r.signals, signalCount(cfg));
    EXPECT_EQ(r.earlySignals, 0u) << "threads signalled peers while thread 0 was still flushing";
    EXPECT_EQ(r.strongSignals, 0u) << "a weak-signal backend must not be sent strong barrier signals";
    EXPECT_EQ(r.earlyReturns, 0u);
  }

  // Get fence: the flush follows the signals so peers need not wait for it, and still completes before return.
  void expectGetOrdering(const BarrierRecord& r, const BarrierRun& cfg) {
    EXPECT_EQ(r.flushesDone, flushCount(cfg));
    EXPECT_EQ(r.signals, signalCount(cfg));
    EXPECT_EQ(r.earlySignals, signalCount(cfg)) << "the Get fence flushed before signalling peers";
    EXPECT_EQ(r.earlyReturns, 0u) << "threads left the barrier while thread 0 was still flushing";
  }

  // Each (context, peer) flush and signal exactly once, self signalled only on Put, each wait on its own slot, and
  // the shadows left as the next barrier expects them.
  void expectRouting(const Result& res, const BarrierRun& cfg) {
    const BarrierRecord& r = res.rec;
    const int nCtx = contexts(cfg);
    const unsigned int flushesPerPair = cfg.allContexts ? flushCount(cfg) / flushesPerFence(cfg) : 0u;
    std::vector<unsigned int> flushes(kGridSize, 0);
    std::vector<unsigned int> signals(kGridSize, 0);
    std::vector<unsigned int> waits(kGridSize, 0);
    std::vector<uint64_t> shadows(res.shadows.size(), 0);
    for (int ctx = 0; ctx < cfg.nCtx; ctx++) {
      shadows[static_cast<size_t>(ctx) * cfg.nRanks] = static_cast<uint64_t>(cfg.phaseFor(ctx)) << ncclGinBarrierPhaseBit;
    }
    for (int ctx = 0; ctx < nCtx; ctx++) {
      uint64_t* shadow = &shadows[static_cast<size_t>(ctx) * cfg.nRanks];
      for (int peer = 0; peer < cfg.nRanks; peer++) {
        const int cell = ctx * kMaxPeers + peer;
        flushes[cell] = flushesPerPair;
        if (peer != cfg.rank || hasPut(cfg)) {
          signals[cell] = 1;
          if (!cfg.phaseBarrier) {
            waits[cell] = 1;
            shadow[peer] = 1;
          }
        }
      }
      if (cfg.phaseBarrier) {
        const int phase = cfg.phaseFor(ctx);
        waits[ctx * kMaxPeers + phase] = 1;
        if (phase == 0) {
          shadow[0] = (uint64_t{1} << ncclGinBarrierPhaseBit) | static_cast<uint64_t>(peerSignals(cfg));
        } else {
          shadow[0] = 0;
          shadow[1] = static_cast<uint64_t>(peerSignals(cfg));
        }
      }
    }
    EXPECT_TRUE(sameGrid("flushes", r.flushHits, flushes));
    EXPECT_TRUE(sameGrid("signals", r.signalHits, signals));
    EXPECT_TRUE(sameGrid("waits", r.waitHits, waits));
    EXPECT_EQ(r.badSignals, 0u) << "signals with a wrong slot or op";
    EXPECT_EQ(r.offGrid, 0u);
    EXPECT_EQ(res.shadows, shadows) << "signal shadows left wrong for the next barrier";
  }
};

// The all-contexts fence flushes (ctx, peer) pairs one per thread; its coop.sync must hold every signal until all
// of them, including thread 0's slow one, have completed.
TEST_F(GinBarrierFlushOrderTest, AllContextsPutFenceSignalsOnlyAfterEveryFlush) {
  for (const Shape& s : kShapes) {
    const BarrierRun cfg = shaped(s, ncclGinFenceLevel::Put, false);
    SCOPED_TRACE(describe(cfg));
    const Result res = run(cfg);
    ASSERT_FALSE(HasFatalFailure());
    expectPutOrdering(res.rec, cfg);
    expectRouting(res, cfg);
  }
}

// Control: the one-context fence goes through ncclGin::flush, whose own coop.sync orders it; same stubs and spread.
TEST_F(GinBarrierFlushOrderTest, ControlOneContextPutFenceSignalsOnlyAfterFlush) {
  const BarrierRun cfg = oneContext();
  const Result res = run(cfg);
  ASSERT_FALSE(HasFatalFailure());
  expectPutOrdering(res.rec, cfg);
  expectRouting(res, cfg);
}

// The phase barrier (syncPhase) has its own fenceFlush; its all-contexts loop needs the same coop.sync.
TEST_F(GinBarrierFlushOrderTest, PhaseBarrierAllContextsPutFenceSignalsOnlyAfterEveryFlush) {
  for (const Shape& s : kShapes) {
    for (const int startPhase : {0, 1}) {
      BarrierRun cfg = shaped(s, ncclGinFenceLevel::Put, true);
      cfg.startPhase = startPhase;
      SCOPED_TRACE(describe(cfg));
      const Result res = run(cfg);
      ASSERT_FALSE(HasFatalFailure());
      expectPutOrdering(res.rec, cfg);
      expectRouting(res, cfg);
    }
  }
}

TEST_F(GinBarrierFlushOrderTest, PhaseBarrierOneContextPutFenceSignalsOnlyAfterFlush) {
  for (const int startPhase : {0, 1}) {
    BarrierRun cfg = oneContext();
    cfg.phaseBarrier = true;
    cfg.startPhase = startPhase;
    SCOPED_TRACE(describe(cfg));
    const Result res = run(cfg);
    ASSERT_FALSE(HasFatalFailure());
    expectPutOrdering(res.rec, cfg);
    expectRouting(res, cfg);
  }
}

// Get only: every context signals every peer but self (no Put), then every (ctx, peer) pair is flushed.
TEST_F(GinBarrierFlushOrderTest, AllContextsGetFenceFlushesAfterSignalsAndBeforeReturn) {
  for (const Shape& s : kShapes) {
    const BarrierRun cfg = shaped(s, ncclGinFenceLevel::Get, false);
    SCOPED_TRACE(describe(cfg));
    const Result res = run(cfg);
    ASSERT_FALSE(HasFatalFailure());
    expectGetOrdering(res.rec, cfg);
    expectRouting(res, cfg);
  }
}

TEST_F(GinBarrierFlushOrderTest, PhaseBarrierAllContextsGetFenceFlushesAfterSignalsAndBeforeReturn) {
  for (const Shape& s : kShapes) {
    const BarrierRun cfg = shaped(s, ncclGinFenceLevel::Get, true);
    SCOPED_TRACE(describe(cfg));
    const Result res = run(cfg);
    ASSERT_FALSE(HasFatalFailure());
    expectGetOrdering(res.rec, cfg);
    expectRouting(res, cfg);
  }
}

TEST_F(GinBarrierFlushOrderTest, OneContextGetFenceFlushesAfterSignalsAndBeforeReturn) {
  for (const bool phaseBarrier : {false, true}) {
    BarrierRun cfg = oneContext();
    cfg.fence = ncclGinFenceLevel::Get;
    cfg.phaseBarrier = phaseBarrier;
    SCOPED_TRACE(describe(cfg));
    const Result res = run(cfg);
    ASSERT_FALSE(HasFatalFailure());
    expectGetOrdering(res.rec, cfg);
    expectRouting(res, cfg);
  }
}

// No fence, the shape every internal RCCL GIN barrier uses: no flush at all, and no signal to self.
TEST_F(GinBarrierFlushOrderTest, NoFenceNeitherFlushesNorSignalsSelf) {
  for (const bool phaseBarrier : {false, true}) {
    for (const bool allContexts : {true, false}) {
      BarrierRun cfg = allContexts ? shaped(kShapes[1], ncclGinFenceLevel::None, phaseBarrier) : oneContext();
      cfg.fence = ncclGinFenceLevel::None;
      cfg.phaseBarrier = phaseBarrier;
      SCOPED_TRACE(describe(cfg));
      const Result res = run(cfg);
      ASSERT_FALSE(HasFatalFailure());
      EXPECT_EQ(res.rec.flushesDone, 0u);
      EXPECT_EQ(res.rec.signals, signalCount(cfg));
      EXPECT_EQ(res.rec.strongSignals, 0u);
      expectRouting(res, cfg);
    }
  }
}

// A strong-signal backend orders earlier Puts through the signal itself: the Put fence skips the flush and must
// send every barrier signal strong.
TEST_F(GinBarrierFlushOrderTest, StrongSignalPutFenceSkipsFlushAndSignalsStrong) {
  BarrierRun cfg;
  cfg.strongSignal = true;
  const Result res = run(cfg);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(res.rec.flushesDone, 0u);
  EXPECT_EQ(res.rec.signals, signalCount(cfg));
  EXPECT_EQ(res.rec.strongSignals, signalCount(cfg));
  expectRouting(res, cfg);
}

// Only the Put fence relies on strong signals; Get and None stay weak on a strong-signal backend.
TEST_F(GinBarrierFlushOrderTest, StrongSignalGetAndNoFenceSignalWeak) {
  for (const ncclGinFenceLevel fence : {ncclGinFenceLevel::Get, ncclGinFenceLevel::None}) {
    BarrierRun cfg;
    cfg.fence = fence;
    cfg.strongSignal = true;
    SCOPED_TRACE(describe(cfg));
    const Result res = run(cfg);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(res.rec.flushesDone, flushCount(cfg));
    EXPECT_EQ(res.rec.signals, signalCount(cfg));
    EXPECT_EQ(res.rec.strongSignals, 0u) << "only the Put fence needs strong barrier signals";
    expectRouting(res, cfg);
  }
}

// A block narrower than the contexts and the peers: every flush, signal, wait and shadow loop must stride.
TEST_F(GinBarrierFlushOrderTest, NarrowBlockStridesOverEveryPair) {
  for (const bool phaseBarrier : {false, true}) {
    for (const bool allContexts : {true, false}) {
      BarrierRun cfg = shaped(kShapes[1], ncclGinFenceLevel::Put, phaseBarrier);
      cfg.allContexts = allContexts;
      cfg.threads = kNarrowThreads;
      SCOPED_TRACE(describe(cfg));
      const Result res = run(cfg);
      ASSERT_FALSE(HasFatalFailure());
      expectPutOrdering(res.rec, cfg);
      expectRouting(res, cfg);
    }
  }
}

}  // namespace
}  // namespace RcclUnitTesting
