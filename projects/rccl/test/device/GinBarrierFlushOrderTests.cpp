/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Single-GPU ncclGinBarrierSession fence ordering over stub leaves on a borrowed backend slot: no thread may signal
// a peer while another CTA thread is still flushing (NCCL 2.32.6 "GIN barrier bugfix: add coop sync between flush
// and signal"), on both the per-peer barrier and the signal-efficient phase barrier.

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

#include "DeviceTestBase.hpp"

#include "nccl_device/coop.h"
#include "nccl_device/gin/gin_device_common.h"
#include "nccl_device/gin/gin_device_host_common.h"

// GPI is not compiled under HIP, so its dispatch slot is only borrowed as a mock: no GPI behaviour is exercised.
constexpr auto kMockBackend = NCCL_NET_DEVICE_GIN_GPI;

namespace RcclUnitTesting {
namespace {

// Every barrier signal reads as already arrived, for both the per-peer and the phase barrier's arrival counts.
constexpr uint64_t kArrivedSignal = uint64_t(1) << 20;

// ctx.handle points here. Thread 0's flush is held back so the other wavefronts reach the signal loop first.
struct BarrierRecord {
  unsigned int flushesDone;
  unsigned int expectedFlushes;
  unsigned int signals;
  unsigned int earlySignals;   // Signals posted while flushesDone < expectedFlushes.
  unsigned int strongSignals;  // Signals posted as strong.
  unsigned int earlyReturns;   // Threads that left the barrier while flushesDone < expectedFlushes.
  unsigned int strongSignal;   // SupportsStrongSignal reply.
  unsigned int phaseBarrier;   // Nonzero: BarrierOptions asks for the signal-efficient phase barrier (syncPhase).
  uint64_t signalWord;
};

NCCL_DEVICE_INLINE void finishFlush(BarrierRecord* rec) {
  if (threadIdx.x == 0) {
    uint64_t t0 = wall_clock64();
    while (wall_clock64() - t0 < 2000000) {
      __builtin_amdgcn_s_sleep(8);  // ~20 ms at the 100 MHz wall clock.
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
  NCCL_DEVICE_INLINE static void call(ncclGinCtx, uint32_t, ncclGinRequest_t* outRequest, bool, ncclGinDescriptorSmem*,
                                      uint32_t) {
    *outRequest = ncclGinRequest_t{};
  }
};
template <>
struct ncclGinApi_Wait<kMockBackend> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinRequest_t&, bool, ncclGinDescriptorSmem*,
                                      cuda::memory_order, uint32_t*) {
    RcclUnitTesting::finishFlush(static_cast<BarrierRecord*>(ctx.handle));
  }
};
template <>
struct ncclGinApi_Flush<kMockBackend> {
  // The one-context fence: the whole CTA calls in, thread 0 completes the single flush.
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop, bool, ncclGinDescriptorSmem*, cuda::memory_order,
                                      uint32_t*) {
    if (threadIdx.x == 0) {
      RcclUnitTesting::finishFlush(static_cast<BarrierRecord*>(ctx.handle));
    }
  }
};
template <>
struct ncclGinApi_Put<kMockBackend> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop, int, bool, ncclGinWindow_t, size_t, ncclGinWindow_t,
                                      size_t, size_t, ncclGinSignalDescriptor signal, ncclGinSignalOp_t, uint64_t, bool,
                                      ncclGinCounter_t, bool, ncclGinDescriptorSmem*, cuda::thread_scope,
                                      cuda::thread_scope, uint32_t = ncclGinOptFlagsDefault) {
    BarrierRecord* rec = static_cast<BarrierRecord*>(ctx.handle);
    atomicAdd(&rec->signals, 1u);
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
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx ctx, uint32_t) {
    return {&static_cast<BarrierRecord*>(ctx.handle)->signalWord, 0};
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

struct BarrierRun {
  bool allContexts = true;
  int nRanks = 16;
  int nCtx = 16;
  unsigned int expectedFlushes = kThreads;
  ncclGinFenceLevel fence = ncclGinFenceLevel::Put;
  bool phaseBarrier = false;
  bool strongSignal = false;
};

class GinBarrierFlushOrderTest : public DeviceTestBase {
protected:
  // nCtx contexts x nRanks peers: the all-contexts fence gives one (ctx, peer) flush and signal to each thread.
  BarrierRecord run(const BarrierRun& cfg) {
    DeviceBuffer<BarrierRecord> rec(1);
    DeviceBuffer<uint64_t> shadows(cfg.nCtx * cfg.nRanks);
    DeviceBuffer<uint32_t> abortFlag(1);
    rec.zero();
    shadows.zero();
    abortFlag.zero();
    BarrierRecord init{};
    init.expectedFlushes = cfg.expectedFlushes;
    init.strongSignal = cfg.strongSignal ? 1u : 0u;
    init.phaseBarrier = cfg.phaseBarrier ? 1u : 0u;
    init.signalWord = kArrivedSignal;
    rec.upload(init);
    ncclDevComm comm{};
    comm.rank = 0;
    comm.nRanks = cfg.nRanks;
    comm.ginConnectionCount = 1;
    comm.ginConnectionStride = 1;
    comm.ginNetDeviceTypes[0] = kMockBackend;
    comm.ginHandles[0] = rec.ptr;
    comm.ginSignalCount = cfg.nRanks;
    comm.ginSignalShadows = shadows.ptr;
    comm.ginContextCount = cfg.nCtx;
    comm.abortFlag = abortFlag.ptr;
    if (cfg.allContexts) {
      kernelBarrier<true><<<1, kThreads>>>(comm, cfg.fence, rec.ptr);
    } else {
      kernelBarrier<false><<<1, kThreads>>>(comm, cfg.fence, rec.ptr);
    }
    syncAndCheck();
    return rec.copyTo()[0];
  }

  // One CTA-wide barrier through the one-context fence: a single flush, one signal per peer.
  static BarrierRun oneContext() {
    BarrierRun cfg;
    cfg.allContexts = false;
    cfg.nRanks = kThreads;
    cfg.nCtx = 1;
    cfg.expectedFlushes = 1;
    return cfg;
  }

  // Put fence: every signal follows every flush, and the barrier returns only after them.
  void expectPutOrdering(const BarrierRecord& r, unsigned int flushes, unsigned int signals) {
    EXPECT_EQ(r.flushesDone, flushes);
    EXPECT_EQ(r.signals, signals);
    EXPECT_EQ(r.earlySignals, 0u) << "threads signalled peers while thread 0 was still flushing";
    EXPECT_EQ(r.strongSignals, 0u) << "a weak-signal backend must not be sent strong barrier signals";
    EXPECT_EQ(r.earlyReturns, 0u);
  }

  // Get fence: the flush follows the signals so peers need not wait for it, and still completes before return.
  void expectGetOrdering(const BarrierRecord& r, unsigned int flushes, unsigned int signals) {
    EXPECT_EQ(r.flushesDone, flushes);
    EXPECT_EQ(r.signals, signals);
    EXPECT_EQ(r.earlySignals, signals) << "the Get fence flushed before signalling peers";
    EXPECT_EQ(r.earlyReturns, 0u) << "threads left the barrier while thread 0 was still flushing";
  }
};

// The all-contexts fence flushes (ctx, peer) pairs one per thread; its coop.sync must hold every signal until all
// of them, including thread 0's slow one, have completed.
TEST_F(GinBarrierFlushOrderTest, AllContextsPutFenceSignalsOnlyAfterEveryFlush) {
  const BarrierRecord r = run(BarrierRun{});
  ASSERT_FALSE(HasFatalFailure());
  expectPutOrdering(r, kThreads, kThreads);
}

// Control: the one-context fence goes through ncclGin::flush, whose own coop.sync orders it; same stubs and spread.
TEST_F(GinBarrierFlushOrderTest, ControlOneContextPutFenceSignalsOnlyAfterFlush) {
  const BarrierRecord r = run(oneContext());
  ASSERT_FALSE(HasFatalFailure());
  expectPutOrdering(r, 1u, kThreads);
}

// The phase barrier (syncPhase) has its own fenceFlush; its all-contexts loop needs the same coop.sync.
TEST_F(GinBarrierFlushOrderTest, PhaseBarrierAllContextsPutFenceSignalsOnlyAfterEveryFlush) {
  BarrierRun cfg;
  cfg.phaseBarrier = true;
  const BarrierRecord r = run(cfg);
  ASSERT_FALSE(HasFatalFailure());
  expectPutOrdering(r, kThreads, kThreads);
}

TEST_F(GinBarrierFlushOrderTest, PhaseBarrierOneContextPutFenceSignalsOnlyAfterFlush) {
  BarrierRun cfg = oneContext();
  cfg.phaseBarrier = true;
  const BarrierRecord r = run(cfg);
  ASSERT_FALSE(HasFatalFailure());
  expectPutOrdering(r, 1u, kThreads);
}

// Get only: 16 contexts x 15 peers signal (self is skipped without Put), then 256 (ctx, peer) flushes.
TEST_F(GinBarrierFlushOrderTest, AllContextsGetFenceFlushesAfterSignalsAndBeforeReturn) {
  BarrierRun cfg;
  cfg.fence = ncclGinFenceLevel::Get;
  const BarrierRecord r = run(cfg);
  ASSERT_FALSE(HasFatalFailure());
  expectGetOrdering(r, kThreads, 16u * 15u);
}

TEST_F(GinBarrierFlushOrderTest, PhaseBarrierAllContextsGetFenceFlushesAfterSignalsAndBeforeReturn) {
  BarrierRun cfg;
  cfg.fence = ncclGinFenceLevel::Get;
  cfg.phaseBarrier = true;
  const BarrierRecord r = run(cfg);
  ASSERT_FALSE(HasFatalFailure());
  expectGetOrdering(r, kThreads, 16u * 15u);
}

TEST_F(GinBarrierFlushOrderTest, OneContextGetFenceFlushesAfterSignalsAndBeforeReturn) {
  BarrierRun cfg = oneContext();
  cfg.fence = ncclGinFenceLevel::Get;
  const BarrierRecord r = run(cfg);
  ASSERT_FALSE(HasFatalFailure());
  expectGetOrdering(r, 1u, kThreads - 1);
}

// No fence, the shape every internal RCCL GIN barrier uses: no flush at all, and no signal to self.
TEST_F(GinBarrierFlushOrderTest, NoFenceNeitherFlushesNorSignalsSelf) {
  for (const bool allContexts : {true, false}) {
    BarrierRun cfg = allContexts ? BarrierRun{} : oneContext();
    cfg.fence = ncclGinFenceLevel::None;
    const BarrierRecord r = run(cfg);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(r.flushesDone, 0u) << "allContexts=" << allContexts;
    EXPECT_EQ(r.signals, static_cast<unsigned int>(cfg.nCtx * (cfg.nRanks - 1))) << "allContexts=" << allContexts;
  }
}

// A strong-signal backend orders earlier Puts through the signal itself: the Put fence skips the flush and must
// send every barrier signal strong.
TEST_F(GinBarrierFlushOrderTest, StrongSignalPutFenceSkipsFlushAndSignalsStrong) {
  BarrierRun cfg;
  cfg.strongSignal = true;
  cfg.expectedFlushes = 0;
  const BarrierRecord r = run(cfg);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(r.flushesDone, 0u);
  EXPECT_EQ(r.signals, static_cast<unsigned int>(kThreads));
  EXPECT_EQ(r.strongSignals, static_cast<unsigned int>(kThreads));
}

}  // namespace
}  // namespace RcclUnitTesting
