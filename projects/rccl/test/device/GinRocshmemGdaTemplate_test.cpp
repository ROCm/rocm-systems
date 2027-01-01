/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Suite G: GIN rocSHMEM-GDA device template coverage (Put/PutValue/Flush/
// FlushAsync/Wait/Signal/Counter, timeouts + edge paths), the GDA analog of Suite H
// (GinAnvilSdmaTemplate_test.cpp). AllToAll drives these ncclGinApi_* template
// specializations, so this suite unit-tests the GDA AllToAll device path
// without a live network.
//
// rocshmem::QueuePair is declared as a type alias for some QueuePair type by
// the rocSHMEM-GDA header gda/queue_pair_provider.hpp. rocshmem::QueuePairMock
// provides a mock QueuePair type that conforms to rocshmem::QueuePairInterface.
// By defining GDA_QUEUEPAIR_MOCK prior to including queue_pair_provider.hpp,
// rocshmem::QueuePair is aliased to rocshmem::QueuePairMock. The definition of
// the rocshmem::QueuePairMock mock QueuePair object type mirrors how Suite H
// shadows the SDMA engine with test/device/sdma/anvil_device.hpp.
// projects/rccl/test/CMakeLists.txt defines GDA_QUEUEPAIR_MOCK for targets
// rccl-UnitTestsFixtures, rccl-UnitTestsGinAnvilPlugin and
// rccl-UnitTestsGinRocshmemGdaPlugin

#include "DeviceTestBase.hpp"

#include "nccl_device/coop.h"
#include "nccl_device/gin/gin_device_host_common.h"
#include "nccl_device/gin/gin_device_common.h"
#include "nccl_device/gin/rocshmem_gda/gin_rocshmem_device_host_common_gda.h"
#include "nccl_device/gin/rocshmem_gda/gda/queue_pair_provider.hpp"

#if NCCL_GIN_ROCSHMEM_GDA_ENABLE
// Count invocations of the Put/PutValue system-scope fence seam (gin_device_common.h).
// Override must precede gin_rocshmem_gda.h so the templates expand our counter.
__device__ unsigned long long g_gdaStubThreadfenceCount = 0;
// Inline puts already posted when the last fence ran; nonzero means the fence came after the put.
__device__ unsigned long long g_gdaInlinePutsAtFence = 0;
#undef NCCL_GIN_THREADFENCE_SYSTEM
#define NCCL_GIN_THREADFENCE_SYSTEM() \
  (g_gdaInlinePutsAtFence = rocshmem::QueuePairMock::rma_inline_count, atomicAdd(&g_gdaStubThreadfenceCount, 1ULL))
#include "nccl_device/gin/rocshmem_gda/gin_rocshmem_gda.h"
#endif

#include <cstdint>
#include <cstring>
#include <vector>

#if NCCL_GIN_ROCSHMEM_GDA_ENABLE

namespace RcclUnitTesting
{

class GinRocshmemGdaTemplateTest : public DeviceTestBase {};

struct GdaHarness {
  ncclGinRocshmemGdaGPUContext ctx;
  ncclGinRocshmemGdaMemHandle dstMh;
  ncclGinRocshmemGdaMemHandle srcMh;
};

// Bundles all device-side arrays a GDA context/mem-handle points at, and wires
// them into a single uploaded GdaHarness. Peer 1 is the (self-mapped) target:
// its remote_vas entry points back at the local dst buffer and its signal
// remote-address points back at the local signals array, so a self put/signal
// is observable from the host. Each peer gets its own mock QP.
//
// nContexts > 1 mirrors createContext striping: one contiguous signals/counters
// span, shared QPs, and per-context signal_raddrs slices offset by
// contextId * kNSignals. dContexts holds the GPU-context array; host.ctx is
// always contexts[0] so existing single-context kernels keep working.
//
// writeOnly mirrors createContext with RCCL_GIN_GDA_WRITE_ONLY: each context's
// stripe holds kNSignals * kNRanks slots (see slot()), and each context gets
// this rank's per-(peer, signal) totals, per-peer locks and per-signal reset sums.
class GdaEnv {
public:
  static constexpr int kNRanks = 2;
  static constexpr int kPeer = 1;
  static constexpr uint32_t kNSignals = 4;
  static constexpr uint32_t kNCounters = 2;

  int nContexts;
  bool writeOnly;
  int rank = 0;  // this rank in every context; set before build()
  DeviceBuffer<rocshmem::QueuePair> qp;
  DeviceBuffer<rocshmem::QueuePair*> qps;
  DeviceBuffer<uint64_t> signals;
  DeviceBuffer<uint64_t> counters;
  DeviceBuffer<uint32_t> signalRkeys;
  DeviceBuffer<uintptr_t> signalRaddrs;
  DeviceBuffer<uintptr_t> dstRemoteVas;
  DeviceBuffer<uint32_t> dstRkeys;
  DeviceBuffer<uint8_t> dst;
  DeviceBuffer<uint8_t> src;
  DeviceBuffer<ncclGinRocshmemGdaGPUContext> dContexts;
  DeviceBuffer<GdaHarness> dHarness;
  DeviceBuffer<uint64_t> signalSent;
  DeviceBuffer<uint32_t> signalLocks;
  DeviceBuffer<uint64_t> signalBase;
  GdaHarness host{};

  // Write-only layout: the slot `sender` writes for signal `id` of context `c`.
  static size_t slot(int c, uint32_t id, int sender) {
    return (static_cast<size_t>(c) * kNSignals + id) * kNRanks + static_cast<size_t>(sender);
  }

  explicit GdaEnv(size_t bytes, int nContexts_ = 1, bool writeOnly_ = false)
      : nContexts(nContexts_),
        writeOnly(writeOnly_),
        qp(kNRanks),
        qps(kNRanks),
        signals(static_cast<size_t>(kNSignals) * (writeOnly_ ? kNRanks : 1) * static_cast<size_t>(nContexts_)),
        counters(static_cast<size_t>(kNCounters) * static_cast<size_t>(nContexts_)),
        // One peer-rkey array for the whole signal MR (mirrors createContext).
        signalRkeys(kNRanks),
        signalRaddrs(static_cast<size_t>(kNRanks) * static_cast<size_t>(nContexts_)),
        dstRemoteVas(kNRanks),
        dstRkeys(kNRanks),
        dst(bytes ? bytes : 1),
        src(bytes ? bytes : 1),
        dContexts(nContexts_),
        dHarness(1),
        signalSent(static_cast<size_t>(kNRanks) * kNSignals * static_cast<size_t>(nContexts_)),
        signalLocks(static_cast<size_t>(kNRanks) * static_cast<size_t>(nContexts_)),
        signalBase(static_cast<size_t>(kNSignals) * static_cast<size_t>(nContexts_)) {}

  void build() {
    const size_t stripe = static_cast<size_t>(kNSignals) * (writeOnly ? kNRanks : 1);
    qp.zero();
    std::vector<rocshmem::QueuePair*> qpRow(kNRanks);
    for (int i = 0; i < kNRanks; ++i) qpRow[i] = qp.ptr + i;
    qps.copyFrom(qpRow.data(), kNRanks);

    signals.zero();
    counters.zero();
    signalRkeys.zero();
    dstRkeys.zero();
    signalSent.zero();
    signalLocks.zero();
    signalBase.zero();

    std::vector<uintptr_t> sraddr(static_cast<size_t>(kNRanks) * static_cast<size_t>(nContexts), 0);
    for (int c = 0; c < nContexts; ++c) {
      sraddr[static_cast<size_t>(c) * kNRanks + kPeer] =
          reinterpret_cast<uintptr_t>(signals.ptr + static_cast<size_t>(c) * stripe);
    }
    signalRaddrs.copyFrom(sraddr);

    std::vector<uintptr_t> rvas(kNRanks, 0);
    rvas[kPeer] = reinterpret_cast<uintptr_t>(dst.ptr);  // "remote" dst maps to local dst
    dstRemoteVas.copyFrom(rvas.data(), kNRanks);

    std::vector<ncclGinRocshmemGdaGPUContext> hostCtxs(static_cast<size_t>(nContexts));
    for (int c = 0; c < nContexts; ++c) {
      hostCtxs[static_cast<size_t>(c)] = {};
      hostCtxs[static_cast<size_t>(c)].qps = qps.ptr;
      hostCtxs[static_cast<size_t>(c)].signals = signals.ptr + static_cast<size_t>(c) * stripe;
      hostCtxs[static_cast<size_t>(c)].counters = counters.ptr + static_cast<size_t>(c) * kNCounters;
      hostCtxs[static_cast<size_t>(c)].signal_rkeys = signalRkeys.ptr;
      hostCtxs[static_cast<size_t>(c)].signal_raddrs = signalRaddrs.ptr + static_cast<size_t>(c) * kNRanks;
      hostCtxs[static_cast<size_t>(c)].nSignals = kNSignals;
      hostCtxs[static_cast<size_t>(c)].nCounters = kNCounters;
      hostCtxs[static_cast<size_t>(c)].nRanks = kNRanks;
      hostCtxs[static_cast<size_t>(c)].rank = rank;
      if (writeOnly) {
        hostCtxs[static_cast<size_t>(c)].writeOnly = 1;
        hostCtxs[static_cast<size_t>(c)].signalSent = signalSent.ptr + static_cast<size_t>(c) * kNRanks * kNSignals;
        hostCtxs[static_cast<size_t>(c)].signalLocks = signalLocks.ptr + static_cast<size_t>(c) * kNRanks;
        hostCtxs[static_cast<size_t>(c)].signalBase = signalBase.ptr + static_cast<size_t>(c) * kNSignals;
      }
    }
    dContexts.copyFrom(hostCtxs.data(), static_cast<size_t>(nContexts));

    std::memset(&host, 0, sizeof(host));
    host.ctx = hostCtxs[0];

    host.dstMh.local_va = reinterpret_cast<uintptr_t>(dst.ptr);
    host.dstMh.remote_vas = dstRemoteVas.ptr;
    host.dstMh.lkey = 0;
    host.dstMh.rkeys = dstRkeys.ptr;

    host.srcMh.local_va = reinterpret_cast<uintptr_t>(src.ptr);
    host.srcMh.remote_vas = nullptr;
    host.srcMh.lkey = 0;
    host.srcMh.rkeys = nullptr;

    dHarness.upload(host);
  }
};

static void resetQuietCount() {
  size_t z = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(rocshmem::QueuePairMock::quiet_count), &z, sizeof(z)));
}

static size_t readQuietCount() {
  size_t q = 0;
  HIP_EXPECT(hipMemcpyFromSymbol(&q, HIP_SYMBOL(rocshmem::QueuePairMock::quiet_count), sizeof(q)));
  return q;
}

static void resetPutNbiCount() {
  size_t z = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(rocshmem::QueuePairMock::rma_count), &z, sizeof(z)));
}

static size_t readPutNbiCount() {
  size_t n = 0;
  HIP_EXPECT(hipMemcpyFromSymbol(&n, HIP_SYMBOL(rocshmem::QueuePairMock::rma_count), sizeof(n)));
  return n;
}

static void resetPutValCount() {
  size_t z = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(rocshmem::QueuePairMock::rma_inline_count), &z, sizeof(z)));
}

static size_t readPutValCount() {
  size_t v = 0;
  HIP_EXPECT(hipMemcpyFromSymbol(&v, HIP_SYMBOL(rocshmem::QueuePairMock::rma_inline_count), sizeof(v)));
  return v;
}

static void resetSignalCount() {
  size_t z = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(rocshmem::QueuePairMock::amo_count), &z, sizeof(z)));
}

static size_t readSignalCount() {
  size_t s = 0;
  HIP_EXPECT(hipMemcpyFromSymbol(&s, HIP_SYMBOL(rocshmem::QueuePairMock::amo_count), sizeof(s)));
  return s;
}

// Posts (RMA + AMO) the mock saw with the SQ lock engaged (PostOpt ThreadSafe).
// THREAD resource-sharing elides the lock, so this is 0 in THREAD mode and > 0 in
// GPU/CTA mode -- the assertion that proves the mode actually reached the QP.
static void resetThreadSafePostCount() {
  size_t z = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(rocshmem::QueuePairMock::thread_safe_post_count), &z, sizeof(z)));
}

static size_t readThreadSafePostCount() {
  size_t c = 0;
  HIP_EXPECT(hipMemcpyFromSymbol(&c, HIP_SYMBOL(rocshmem::QueuePairMock::thread_safe_post_count), sizeof(c)));
  return c;
}

static void resetThreadfenceCount() {
  size_t z = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_gdaStubThreadfenceCount), &z, sizeof(z)));
}

static size_t readThreadfenceCount() {
  size_t c = 0;
  HIP_EXPECT(hipMemcpyFromSymbol(&c, HIP_SYMBOL(g_gdaStubThreadfenceCount), sizeof(c)));
  return c;
}

static void resetInlinePutsAtFence() {
  unsigned long long z = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_gdaInlinePutsAtFence), &z, sizeof(z)));
}

static unsigned long long readInlinePutsAtFence() {
  unsigned long long n = 0;
  HIP_EXPECT(hipMemcpyFromSymbol(&n, HIP_SYMBOL(g_gdaInlinePutsAtFence), sizeof(n)));
  return n;
}

// G1: Put with data (no signal) copies src -> peer's remote buffer.
__global__ void kernelPutData(GdaHarness* h, size_t bytes) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, bytes, sig, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, Put_DataLandsAtRemote) {
  constexpr int kN = 64;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0xA0 + i);
  GdaEnv env(kN);
  env.src.copyFrom(pat);
  env.dst.zero();
  env.build();
  kernelPutData<<<1, 1>>>(env.dHarness.ptr, kN);
  syncAndCheck();
  auto got = env.dst.copyTo();
  for (int i = 0; i < kN; ++i) EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
}

// G2: zero-byte Put skips the RDMA write but still delivers the signal.
__global__ void kernelPutZeroBytes(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 0;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 0, sig, ncclGinSignalAdd, 5, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, Put_ZeroByteSkipsDataStillSignals) {
  constexpr int kN = 32;
  GdaEnv env(kN);
  std::vector<uint8_t> src(kN, 0x5A);
  env.src.copyFrom(src);
  env.dst.zero();
  env.build();
  resetPutNbiCount();
  resetSignalCount();
  kernelPutZeroBytes<<<1, 1>>>(env.dHarness.ptr);
  syncAndCheck();
  EXPECT_EQ(readPutNbiCount(), 0ULL);  // production skips put_nbi when bytes==0
  EXPECT_EQ(readSignalCount(), 1ULL);  // signal still dispatched
  auto got = env.dst.copyTo();
  for (int i = 0; i < kN; ++i) EXPECT_EQ(got[static_cast<size_t>(i)], 0u);  // data write skipped
  auto sigs = env.signals.copyTo();
  EXPECT_EQ(sigs[0], 5ULL);  // signal still delivered
}

// G3: indexed SignalAdd delivers the given argument to the peer signal word.
__global__ void kernelPutSignalAdd(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 1;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 32, sig, ncclGinSignalAdd, 7, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, Put_SignalAddDeliversArg) {
  GdaEnv env(32);
  env.src.zero();
  env.build();
  resetSignalCount();
  kernelPutSignalAdd<<<1, 1>>>(env.dHarness.ptr);
  syncAndCheck();
  EXPECT_EQ(readSignalCount(), 1ULL);  // signal dispatched
  auto sigs = env.signals.copyTo();
  EXPECT_EQ(sigs[1], 7ULL);
  EXPECT_EQ(sigs[0], 0ULL);
}

// G4: SignalInc normalizes any signalOpArg to +1.
__global__ void kernelPutSignalInc(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 0;
  // Pass a large arg to prove Inc normalizes to 1.
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 16, sig, ncclGinSignalInc, 99, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, Put_SignalIncNormalizesToOne) {
  GdaEnv env(16);
  env.src.zero();
  env.build();
  kernelPutSignalInc<<<1, 1>>>(env.dHarness.ptr);
  syncAndCheck();
  auto sigs = env.signals.copyTo();
  EXPECT_EQ(sigs[0], 1ULL);
}

// G5: Put with counter (no signal) quiets the QP then bumps the counter.
__global__ void kernelPutCounter(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 32, sig, ncclGinSignalInc, 0, true, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, Put_CounterQuietPath) {
  constexpr int kN = 32;
  std::vector<uint8_t> pat(kN, 0x3C);
  GdaEnv env(kN);
  env.src.copyFrom(pat);
  env.dst.zero();
  env.build();
  resetQuietCount();
  kernelPutCounter<<<1, 1>>>(env.dHarness.ptr);
  syncAndCheck();
  auto ctr = env.counters.copyTo();
  EXPECT_EQ(ctr[0], 1ULL);
  EXPECT_GE(readQuietCount(), 1ULL);  // counter path quiets the QP
  auto got = env.dst.copyTo();
  for (int i = 0; i < kN; ++i) EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
}

// G6: Put with both signal and counter delivers the signal and bumps counter.
__global__ void kernelPutSignalCounter(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 0;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 32, sig, ncclGinSignalAdd, 3, true, 1,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, Put_SignalAndCounter) {
  GdaEnv env(32);
  env.src.zero();
  env.build();
  kernelPutSignalCounter<<<1, 1>>>(env.dHarness.ptr);
  syncAndCheck();
  auto sigs = env.signals.copyTo();
  auto ctr = env.counters.copyTo();
  EXPECT_EQ(sigs[0], 3ULL);
  EXPECT_EQ(ctr[1], 1ULL);
}

// G7: required=system, given=block -> HIP guard fires (given < required) and put completes.
__global__ void kernelPutScopeFence(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 8, sig, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_block);
}

TEST_F(GinRocshmemGdaTemplateTest, Put_WeakerGivenScopeFencesAndPuts) {
  constexpr int kN = 8;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0x11 * (i + 1));
  GdaEnv env(kN);
  env.src.copyFrom(pat);
  env.dst.zero();
  env.build();
  resetThreadfenceCount();
  kernelPutScopeFence<<<1, 1>>>(env.dHarness.ptr);
  syncAndCheck();
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
  auto got = env.dst.copyTo();
  for (int i = 0; i < kN; ++i) EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
}

// G7b: required=given=system -> guard does not fire (given < required is false) and put completes.
TEST_F(GinRocshmemGdaTemplateTest, Put_EqualScopeTakesNoFence) {
  constexpr int kN = 8;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0x22 + i);
  GdaEnv env(kN);
  env.src.copyFrom(pat);
  env.dst.zero();
  env.build();
  resetThreadfenceCount();
  kernelPutData<<<1, 1>>>(env.dHarness.ptr, kN);
  syncAndCheck();
  EXPECT_EQ(readThreadfenceCount(), 0ULL);
  auto got = env.dst.copyTo();
  for (int i = 0; i < kN; ++i) EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
}

// G8: PutValue inlines the scalar (lkey=0 WQE) and fences first only when required=system and given < required.
__global__ void kernelPutValueScoped(GdaHarness* h, uint64_t val, cuda::thread_scope required,
                                     cuda::thread_scope given) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0, val, sig,
      ncclGinSignalInc, 0, false, nullptr, required, given);
}

TEST_F(GinRocshmemGdaTemplateTest, PutValue_FencesOnlyForWeakerGivenAtSystemScope) {
  struct ScopeCase {
    cuda::thread_scope required;
    cuda::thread_scope given;
    size_t fences;
  };
  const ScopeCase cases[] = {
      {cuda::thread_scope_system, cuda::thread_scope_thread, 1},
      {cuda::thread_scope_system, cuda::thread_scope_block, 1},
      {cuda::thread_scope_system, cuda::thread_scope_device, 1},
      {cuda::thread_scope_system, cuda::thread_scope_system, 0},
      {cuda::thread_scope_device, cuda::thread_scope_block, 0},  // weaker given, but required is not system
  };
  uint64_t val = 0xC0FFEE0000000000ULL;
  for (const ScopeCase& c : cases) {
    SCOPED_TRACE(::testing::Message() << "required=" << c.required << " given=" << c.given);
    ++val;
    GdaEnv env(sizeof(uint64_t));
    env.dst.zero();
    env.build();
    resetThreadfenceCount();
    resetInlinePutsAtFence();
    resetPutValCount();
    resetSignalCount();
    kernelPutValueScoped<<<1, 1>>>(env.dHarness.ptr, val, c.required, c.given);
    syncAndCheck();
    EXPECT_EQ(readThreadfenceCount(), c.fences);
    if (c.fences != 0) {
      EXPECT_EQ(readInlinePutsAtFence(), 0ULL) << "the fence must precede the inline put";
    }
    EXPECT_EQ(readPutValCount(), 1ULL);
    EXPECT_EQ(readSignalCount(), 0ULL) << "no signal descriptor, so no AMO";
    auto got = env.dst.copyTo();
    uint64_t observed = 0;
    std::memcpy(&observed, got.data(), sizeof(observed));
    EXPECT_EQ(observed, val);
  }
}

// G9: PutValue with signal delivers both the scalar and the signal.
__global__ void kernelPutValueSignal(GdaHarness* h, uint32_t val) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 2;
  ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0, val, sig,
      ncclGinSignalAdd, 4, false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, PutValue_WithSignal) {
  GdaEnv env(sizeof(uint32_t));
  env.dst.zero();
  env.build();
  resetPutValCount();
  resetSignalCount();
  const uint32_t kVal = 0x12345678u;
  kernelPutValueSignal<<<1, 1>>>(env.dHarness.ptr, kVal);
  syncAndCheck();
  EXPECT_EQ(readPutValCount(), 1ULL);  // put inlined
  EXPECT_EQ(readSignalCount(), 1ULL);  // signal dispatched
  auto got = env.dst.copyTo();
  uint32_t observed = 0;
  std::memcpy(&observed, got.data(), sizeof(observed));
  EXPECT_EQ(observed, kVal);
  auto sigs = env.signals.copyTo();
  EXPECT_EQ(sigs[2], 4ULL);
}

// G10: Flush quiets every peer QP (one quiet per rank for a single-thread coop).
__global__ void kernelFlush(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, ncclCoopThread{}, false, nullptr,
                                                           cuda::memory_order_seq_cst, nullptr);
}

TEST_F(GinRocshmemGdaTemplateTest, Flush_QuietsAllPeers) {
  GdaEnv env(1);
  env.build();
  resetQuietCount();
  kernelFlush<<<1, 1>>>(env.dHarness.ptr);
  syncAndCheck();
  EXPECT_EQ(readQuietCount(), static_cast<size_t>(GdaEnv::kNRanks));
}

// G11: GetSignalPtr/ResetSignal and GetCounterPtr/ResetCounter round-trip.
__global__ void kernelGetReset(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ncclGinOffsetPtr sigOff = ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, 0);
  if (sigOff.ptr) sigOff.ptr[0] = 55;
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = 0;
  ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, desc);

  ncclGinOffsetPtr ctrOff = ncclGinApi_GetCounterPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, 0);
  if (ctrOff.ptr) ctrOff.ptr[0] = 77;
  ncclGinApi_ResetCounter<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, 0);
}

TEST_F(GinRocshmemGdaTemplateTest, GetReset_SignalAndCounter) {
  GdaEnv env(1);
  env.build();
  kernelGetReset<<<1, 1>>>(env.dHarness.ptr);
  syncAndCheck();
  auto sigs = env.signals.copyTo();
  auto ctr = env.counters.copyTo();
  EXPECT_EQ(sigs[0], 0ULL);  // set to 55 then reset
  EXPECT_EQ(ctr[0], 0ULL);   // set to 77 then reset
}

// G12: ResetSignal with a NONE descriptor is a no-op.
__global__ void kernelResetSignalNone(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ncclGinOffsetPtr sigOff = ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, 0);
  if (sigOff.ptr) sigOff.ptr[0] = 42;
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, desc);
}

TEST_F(GinRocshmemGdaTemplateTest, ResetSignal_NoneIsNoOp) {
  GdaEnv env(1);
  env.build();
  kernelResetSignalNone<<<1, 1>>>(env.dHarness.ptr);
  syncAndCheck();
  auto sigs = env.signals.copyTo();
  EXPECT_EQ(sigs[0], 42ULL);  // untouched by NONE reset
}

// G13: GDA device dispatch selects the GPU context indexed by ncclGinCtx::contextId
// (AICOMRCCL-2339), instead of always using array element zero.
__global__ void kernelGdaSignalContextSelection(ncclGinRocshmemGdaGPUContext* contexts) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = contexts;

  ginCtx.contextId = 0;
  ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, 0).ptr[0] = 11;
  ncclGinApi_GetCounterPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, 0).ptr[0] = 101;

  ginCtx.contextId = 1;
  ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclGinSignalDescriptor{NCCL_GIN_SIGNAL_TYPE_INDEXED, {.indexedSignal = {.signalId = 0}}});
  ncclGinApi_ResetCounter<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, 0);
  // Write a sibling cell so ResetCounter's clear of index 0 stays observable.
  ncclGinApi_GetCounterPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, 1).ptr[0] = 202;
}

TEST_F(GinRocshmemGdaTemplateTest, SignalApis_SelectLogicalContext) {
  GdaEnv env(/*bytes=*/1, /*nContexts=*/2);
  env.build();

  // Non-zero sentinels so a 0 after ResetSignal/ResetCounter only holds if the
  // write actually reached the context-1 stripe (zero-initialized cells would
  // pass both before and after the de-aliasing fix).
  std::vector<uint64_t> sigInit(env.signals.count, 0);
  sigInit[0] = 7ULL;
  sigInit[GdaEnv::kNSignals] = 7ULL;
  env.signals.copyFrom(sigInit);
  std::vector<uint64_t> ctrInit(env.counters.count, 0);
  ctrInit[0] = 7ULL;
  ctrInit[GdaEnv::kNCounters] = 7ULL;
  env.counters.copyFrom(ctrInit);

  kernelGdaSignalContextSelection<<<1, 1>>>(env.dContexts.ptr);
  syncAndCheck();
  auto signals = env.signals.copyTo();
  auto counters = env.counters.copyTo();
  EXPECT_EQ(signals[0], 11ULL) << "ResetSignal must not clear context 0 when invoked on contextId=1";
  EXPECT_EQ(signals[GdaEnv::kNSignals], 0ULL)
      << "ResetSignal on contextId=1 must clear context 1 signal cell";
  EXPECT_EQ(counters[0], 101ULL);
  EXPECT_EQ(counters[GdaEnv::kNCounters], 0ULL)
      << "ResetCounter on contextId=1 must clear context 1 counter index 0";
  EXPECT_EQ(counters[GdaEnv::kNCounters + 1], 202ULL)
      << "GetCounterPtr on contextId=1 must address the context-1 stripe";
}

// G14: Put with an indexed signal must resolve signal_raddrs from the GPU
// context selected by contextId, so context 1's atomic lands in the second
// stripe rather than aliasing context 0.
__global__ void kernelPutSignalSelectContext(GdaHarness* h, ncclGinRocshmemGdaGPUContext* contexts,
                                             int contextId) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = contexts;
  ginCtx.contextId = contextId;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 0;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 0, sig, ncclGinSignalAdd, 5, false, 0, false,
      nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, Put_SelectLogicalContextSignalStripe) {
  GdaEnv env(/*bytes=*/1, /*nContexts=*/2);
  env.build();
  resetSignalCount();
  kernelPutSignalSelectContext<<<1, 1>>>(env.dHarness.ptr, env.dContexts.ptr, /*contextId=*/1);
  syncAndCheck();
  EXPECT_EQ(readSignalCount(), 1ULL);
  auto sigs = env.signals.copyTo();
  EXPECT_EQ(sigs[0], 0ULL) << "contextId=1 Put must not write the context-0 signal stripe";
  EXPECT_EQ(sigs[GdaEnv::kNSignals], 5ULL)
      << "contextId=1 Put must deliver the signal into the context-1 stripe";
}

// G15: PutValue has its own signal_raddrs resolution path; cover contextId=1
// the same way G14 covers Put.
__global__ void kernelPutValueSignalSelectContext(GdaHarness* h, ncclGinRocshmemGdaGPUContext* contexts,
                                                  int contextId, uint32_t val) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = contexts;
  ginCtx.contextId = contextId;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 0;
  ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0, val, sig, ncclGinSignalAdd, 5,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, PutValue_SelectLogicalContextSignalStripe) {
  GdaEnv env(/*bytes=*/sizeof(uint32_t), /*nContexts=*/2);
  env.dst.zero();
  env.build();
  resetPutValCount();
  resetSignalCount();
  const uint32_t kVal = 0xA5A5A5A5u;
  kernelPutValueSignalSelectContext<<<1, 1>>>(env.dHarness.ptr, env.dContexts.ptr, /*contextId=*/1, kVal);
  syncAndCheck();
  EXPECT_EQ(readPutValCount(), 1ULL);
  EXPECT_EQ(readSignalCount(), 1ULL);
  auto got = env.dst.copyTo();
  uint32_t observed = 0;
  std::memcpy(&observed, got.data(), sizeof(observed));
  EXPECT_EQ(observed, kVal);
  auto sigs = env.signals.copyTo();
  EXPECT_EQ(sigs[0], 0ULL) << "contextId=1 PutValue must not write the context-0 signal stripe";
  EXPECT_EQ(sigs[GdaEnv::kNSignals], 5ULL)
      << "contextId=1 PutValue must deliver the signal into the context-1 stripe";
}

// G16: VA signals (AICOMRCCL-3180) target a cell in the dst window, never the indexed signal buffer.
constexpr size_t kVaSignalOff = 256;
constexpr size_t kVaWindowBytes = kVaSignalOff + sizeof(uint64_t);

__global__ void kernelPutVaSignal(GdaHarness* h, bool putValue, uint64_t val) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_VA;
  sig.vaSignal.signalWindow = reinterpret_cast<ncclGinWindow_t>(&h->dstMh);
  sig.vaSignal.signalOffset = kVaSignalOff;
  if (putValue) {
    ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
        ginCtx, ncclCoopThread{}, 1, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0, val, sig, ncclGinSignalAdd, 9,
        false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
  } else {
    ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
        ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
        reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, sizeof(uint64_t), sig, ncclGinSignalAdd, 9, false, 0, false,
        nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
  }
}

static uint64_t readU64At(const DeviceBuffer<uint8_t>& buf, size_t off) {
  auto got = buf.copyTo();
  uint64_t v = 0;
  std::memcpy(&v, got.data() + off, sizeof(v));
  return v;
}

TEST_F(GinRocshmemGdaTemplateTest, VaSignal_PutSignalsWindowCell) {
  const uint64_t kVal = 0x1122334455667788ULL;
  for (const bool putValue : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "putValue=" << putValue);
    GdaEnv env(kVaWindowBytes);
    std::vector<uint8_t> src(kVaWindowBytes, 0);
    std::memcpy(src.data(), &kVal, sizeof(kVal));
    env.src.copyFrom(src);
    env.dst.zero();
    env.build();
    resetSignalCount();
    kernelPutVaSignal<<<1, 1>>>(env.dHarness.ptr, putValue, kVal);
    syncAndCheck();
    EXPECT_EQ(readSignalCount(), 1ULL);
    EXPECT_EQ(readU64At(env.dst, 0), kVal) << "payload must still land at the destination offset";
    EXPECT_EQ(readU64At(env.dst, kVaSignalOff), 9ULL) << "the VA cell must take the signal";
    EXPECT_EQ(env.signals.copyTo(), std::vector<uint64_t>(GdaEnv::kNSignals, 0))
        << "a VA signal must not touch the indexed signal buffer";
  }
}

// G17: ResetSignal clears a VA signal's cell through the window's local VA.
__global__ void kernelResetVaSignal(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_VA;
  sig.vaSignal.signalWindow = reinterpret_cast<ncclGinWindow_t>(&h->dstMh);
  sig.vaSignal.signalOffset = kVaSignalOff;
  ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, sig);
}

TEST_F(GinRocshmemGdaTemplateTest, ResetSignal_VaClearsWindowCell) {
  GdaEnv env(kVaWindowBytes);
  std::vector<uint8_t> dst(kVaWindowBytes, 0);
  const uint64_t armed = 5;
  std::memcpy(dst.data() + kVaSignalOff, &armed, sizeof(armed));
  env.dst.copyFrom(dst);
  env.build();
  env.signals.copyFrom(std::vector<uint64_t>(GdaEnv::kNSignals, 7));
  kernelResetVaSignal<<<1, 1>>>(env.dHarness.ptr);
  syncAndCheck();
  EXPECT_EQ(readU64At(env.dst, kVaSignalOff), 0ULL);
  EXPECT_EQ(env.signals.copyTo(), std::vector<uint64_t>(GdaEnv::kNSignals, 7))
      << "a VA reset must not clear indexed signals";
}

using nccl::gin::rocshmem_gda::ncclGinRocshmemGdaRequest;

constexpr uint64_t kShortBudget = 1000;
constexpr uint64_t kLongBudget = 1ULL << 34;
constexpr size_t kNeverDrains = ~size_t{0};

static void setQueue(GdaEnv& env, int peer, size_t busyPolls, size_t pendingWqes) {
  rocshmem::QueuePair* qp = env.qp.ptr + peer;
  HIP_CHECK(hipMemcpy(&qp->busy_polls, &busyPolls, sizeof(busyPolls), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(&qp->pending_wqes, &pendingWqes, sizeof(pendingWqes), hipMemcpyHostToDevice));
}

static size_t readPolls(const GdaEnv& env, int peer) {
  size_t polls = 0;
  HIP_EXPECT(hipMemcpy(&polls, &env.qp.ptr[peer].polls, sizeof(polls), hipMemcpyDeviceToHost));
  return polls;
}

static ncclGinRequest_t makeRequest(int peer) {
  ncclGinRocshmemGdaRequest req{/*target=*/0, peer};
  ncclGinRequest_t raw{};
  std::memcpy(&raw, &req, sizeof(req));
  return raw;
}

static ncclGinRocshmemGdaRequest readRequest(DeviceBuffer<ncclGinRequest_t>& d_req) {
  ncclGinRequest_t raw = d_req.download();
  ncclGinRocshmemGdaRequest req;
  std::memcpy(&req, &raw, sizeof(req));
  return req;
}

// G18: FlushAsync records the peer and its queue target and posts no quiet.
__global__ void kernelFlushAsync(GdaHarness* h, ncclGinRequest_t* req, int peer) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinApi_FlushAsync<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, peer, req, false, nullptr, 0);
}

TEST_F(GinRocshmemGdaTemplateTest, FlushAsync_RecordsQueueTargetWithoutQuiet) {
  GdaEnv env(1);
  env.build();
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.zero();
  kernelPutData<<<1, 1>>>(env.dHarness.ptr, 1);
  syncAndCheck();
  resetQuietCount();
  kernelFlushAsync<<<1, 1>>>(env.dHarness.ptr, d_req.ptr, GdaEnv::kPeer);
  syncAndCheck();
  ncclGinRocshmemGdaRequest req = readRequest(d_req);
  EXPECT_EQ(req.peer, GdaEnv::kPeer);
  EXPECT_EQ(req.target, 1ULL);
  EXPECT_EQ(readQuietCount(), 0ULL);
}

// G19: Wait polls only the QP of the recorded peer.
__global__ void kernelWait(GdaHarness* h, ncclGinRequest_t* req) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinApi_Wait<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, *req, false, nullptr, cuda::memory_order_acq_rel,
                                                          nullptr);
}

TEST_F(GinRocshmemGdaTemplateTest, Wait_PollsRecordedPeer) {
  GdaEnv env(1);
  env.build();
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.upload(makeRequest(GdaEnv::kPeer));
  kernelWait<<<1, 1>>>(env.dHarness.ptr, d_req.ptr);
  syncAndCheck();
  EXPECT_EQ(readPolls(env, GdaEnv::kPeer), 1u);
  EXPECT_EQ(readPolls(env, 0), 0u);
}

// G20-G24: timed Flush and Wait poll the queue until it reaches the target, the budget runs out, or abort is set.
__global__ void kernelFlushTimeout(GdaHarness* h, uint32_t* abortFlag, uint64_t timeoutCycles, ncclResult_t* result) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  *result = ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, false, nullptr, cuda::memory_order_seq_cst, abortFlag, timeoutCycles);
}

__global__ void kernelWaitTimeout(GdaHarness* h, ncclGinRequest_t* req, uint32_t* abortFlag, uint64_t timeoutCycles,
                                  ncclResult_t* result) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  *result = ncclGinApi_Wait<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, *req, false, nullptr, cuda::memory_order_acq_rel, abortFlag, timeoutCycles);
}

TEST_F(GinRocshmemGdaTemplateTest, FlushTimeout_DrainedQueueNeedsNoBudget) {
  GdaEnv env(1);
  env.build();
  DeviceBuffer<ncclResult_t> d_result(1);
  d_result.upload(ncclInternalError);
  kernelFlushTimeout<<<1, 1>>>(env.dHarness.ptr, nullptr, /*timeoutCycles=*/0, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclSuccess);
  EXPECT_EQ(readPolls(env, 0), 1u);
  EXPECT_EQ(readPolls(env, GdaEnv::kPeer), 1u);
}

TEST_F(GinRocshmemGdaTemplateTest, FlushTimeout_BusyQueueTimesOut) {
  GdaEnv env(1);
  env.build();
  DeviceBuffer<ncclResult_t> d_result(1);
  d_result.upload(ncclInternalError);
  setQueue(env, GdaEnv::kPeer, kNeverDrains, /*pendingWqes=*/0);
  kernelFlushTimeout<<<1, 1>>>(env.dHarness.ptr, nullptr, kShortBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclTimeout);
  EXPECT_EQ(readPolls(env, 0), 1u);
}

TEST_F(GinRocshmemGdaTemplateTest, WaitTimeout_PollsUntilDrained) {
  GdaEnv env(1);
  env.build();
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.upload(makeRequest(GdaEnv::kPeer));
  DeviceBuffer<ncclResult_t> d_result(1);
  d_result.upload(ncclInternalError);
  setQueue(env, GdaEnv::kPeer, /*busyPolls=*/3, /*pendingWqes=*/0);
  kernelWaitTimeout<<<1, 1>>>(env.dHarness.ptr, d_req.ptr, nullptr, kLongBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclSuccess);
  EXPECT_EQ(readPolls(env, GdaEnv::kPeer), 4u);
  EXPECT_EQ(readPolls(env, 0), 0u);
}

TEST_F(GinRocshmemGdaTemplateTest, WaitTimeout_BusyQueueTimesOut) {
  GdaEnv env(1);
  env.build();
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.upload(makeRequest(GdaEnv::kPeer));
  DeviceBuffer<ncclResult_t> d_result(1);
  d_result.upload(ncclInternalError);
  setQueue(env, GdaEnv::kPeer, kNeverDrains, /*pendingWqes=*/0);
  kernelWaitTimeout<<<1, 1>>>(env.dHarness.ptr, d_req.ptr, nullptr, kShortBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclTimeout);
}

TEST_F(GinRocshmemGdaTemplateTest, WaitTimeout_AbortReturnsSuccess) {
  GdaEnv env(1);
  env.build();
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.upload(makeRequest(GdaEnv::kPeer));
  DeviceBuffer<ncclResult_t> d_result(1);
  d_result.upload(ncclInternalError);
  DeviceBuffer<uint32_t> d_abort(1);
  uint32_t aborted = 1;
  d_abort.copyFrom(&aborted, 1);
  setQueue(env, GdaEnv::kPeer, kNeverDrains, /*pendingWqes=*/0);
  kernelWaitTimeout<<<1, 1>>>(env.dHarness.ptr, d_req.ptr, d_abort.ptr, kLongBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclSuccess);
}

// G25: Wait covers the WQEs posted before FlushAsync, not the ones posted after it.
__device__ void putOneByte(ncclGinCtx ginCtx, GdaHarness* h) {
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, GdaEnv::kPeer, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 1, sig, ncclGinSignalInc, 0, false, 0, false, nullptr,
      cuda::thread_scope_system, cuda::thread_scope_system);
}

__global__ void kernelPutFlushAsyncPutWait(GdaHarness* h, uint64_t timeoutCycles, ncclResult_t* result) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinRequest_t req;
  putOneByte(ginCtx, h);
  ncclGinApi_FlushAsync<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, GdaEnv::kPeer, &req, false, nullptr, 0);
  putOneByte(ginCtx, h);
  *result = ncclGinApi_Wait<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, req, false, nullptr, cuda::memory_order_acq_rel, nullptr, timeoutCycles);
}

TEST_F(GinRocshmemGdaTemplateTest, WaitTimeout_CoversOnlyWqesBeforeFlushAsync) {
  GdaEnv env(1);
  env.build();
  DeviceBuffer<ncclResult_t> d_result(1);

  d_result.upload(ncclInternalError);
  setQueue(env, GdaEnv::kPeer, /*busyPolls=*/0, /*pendingWqes=*/1);
  kernelPutFlushAsyncPutWait<<<1, 1>>>(env.dHarness.ptr, kShortBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclSuccess);

  d_result.upload(ncclInternalError);
  setQueue(env, GdaEnv::kPeer, /*busyPolls=*/0, /*pendingWqes=*/2);
  kernelPutFlushAsyncPutWait<<<1, 1>>>(env.dHarness.ptr, kShortBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclTimeout);
}

// G26: blocking Flush and Wait return once abort is set, even if the queue never drains.
__global__ void kernelBlockingFlushWait(GdaHarness* h, ncclGinRequest_t* req, uint32_t* abortFlag) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, ncclCoopThread{}, false, nullptr,
                                                           cuda::memory_order_seq_cst, abortFlag);
  ncclGinApi_Wait<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, *req, false, nullptr, cuda::memory_order_acq_rel,
                                                          abortFlag);
}

TEST_F(GinRocshmemGdaTemplateTest, Blocking_ReturnsOnAbort) {
  GdaEnv env(1);
  env.build();
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.upload(makeRequest(GdaEnv::kPeer));
  DeviceBuffer<uint32_t> d_abort(1);
  uint32_t aborted = 1;
  d_abort.copyFrom(&aborted, 1);
  setQueue(env, 0, kNeverDrains, /*pendingWqes=*/0);
  setQueue(env, GdaEnv::kPeer, kNeverDrains, /*pendingWqes=*/0);
  kernelBlockingFlushWait<<<1, 1>>>(env.dHarness.ptr, d_req.ptr, d_abort.ptr);
  syncAndCheck();
  EXPECT_GT(readPolls(env, 0), 0u);
  EXPECT_GT(readPolls(env, GdaEnv::kPeer), readPolls(env, 0));
}

// G27: THREAD resource-sharing mode drives callImpl<false> (SQ lock elided).
// The mock QueuePair ignores ThreadSafe, so THREAD must be behavior-identical to
// the default GPU mode: same data lands, same signal delivered. These three cases
// mirror G1/G3/G9 with resourceSharingMode = THREAD to exercise the otherwise
// unreached unlocked post path in ncclGinApi_Put/PutValue::call.
__global__ void kernelPutDataThread(GdaHarness* h, size_t bytes) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ginCtx.resourceSharingMode = NCCL_GIN_RESOURCE_SHARING_THREAD;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, bytes, sig, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, Put_ThreadModeDataLandsAtRemote) {
  constexpr int kN = 64;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0xA0 + i);
  GdaEnv env(kN);
  env.src.copyFrom(pat);
  env.dst.zero();
  env.build();
  resetThreadSafePostCount();
  kernelPutDataThread<<<1, 1>>>(env.dHarness.ptr, kN);
  syncAndCheck();
  auto got = env.dst.copyTo();
  for (int i = 0; i < kN; ++i) EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
  EXPECT_EQ(readThreadSafePostCount(), 0ULL);  // THREAD elides the SQ lock -> callImpl<false>
}

__global__ void kernelPutSignalAddThread(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ginCtx.resourceSharingMode = NCCL_GIN_RESOURCE_SHARING_THREAD;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 1;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 32, sig, ncclGinSignalAdd, 7, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, Put_ThreadModeSignalAddDeliversArg) {
  GdaEnv env(32);
  env.src.zero();
  env.build();
  resetSignalCount();
  resetThreadSafePostCount();
  kernelPutSignalAddThread<<<1, 1>>>(env.dHarness.ptr);
  syncAndCheck();
  EXPECT_EQ(readSignalCount(), 1ULL);  // signal dispatched, same as GPU mode
  auto sigs = env.signals.copyTo();
  EXPECT_EQ(sigs[1], 7ULL);
  EXPECT_EQ(sigs[0], 0ULL);
  EXPECT_EQ(readThreadSafePostCount(), 0ULL);  // THREAD elides the lock on put + signal
}

__global__ void kernelPutValueSignalThread(GdaHarness* h, uint32_t val) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ginCtx.resourceSharingMode = NCCL_GIN_RESOURCE_SHARING_THREAD;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 2;
  ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0, val, sig,
      ncclGinSignalAdd, 4, false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, PutValue_ThreadModeWithSignal) {
  GdaEnv env(sizeof(uint32_t));
  env.dst.zero();
  env.build();
  resetPutValCount();
  resetSignalCount();
  resetThreadSafePostCount();
  const uint32_t kVal = 0x12345678u;
  kernelPutValueSignalThread<<<1, 1>>>(env.dHarness.ptr, kVal);
  syncAndCheck();
  EXPECT_EQ(readPutValCount(), 1ULL);  // put inlined, same as GPU mode
  EXPECT_EQ(readSignalCount(), 1ULL);  // signal dispatched
  auto got = env.dst.copyTo();
  uint32_t observed = 0;
  std::memcpy(&observed, got.data(), sizeof(observed));
  EXPECT_EQ(observed, kVal);
  auto sigs = env.signals.copyTo();
  EXPECT_EQ(sigs[2], 4ULL);
  EXPECT_EQ(readThreadSafePostCount(), 0ULL);  // THREAD elides the lock on PutValue + signal
}

// G28: the CTA and (explicit) GPU sharing modes both route to callImpl<true>
// (locked), like the zero-initialized default. Prove each enum value initializes
// and dispatches to a correct, data-equivalent put -- the whole mode dimension
// (GPU default / explicit GPU / CTA / THREAD) is then covered.
__global__ void kernelPutDataMode(GdaHarness* h, size_t bytes, uint8_t mode) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ginCtx.resourceSharingMode = mode;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, bytes, sig, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

// Self-contained (does its own device sync, so it is not tied to the fixture's
// syncAndCheck member): launch a mode-tagged put and assert the data lands.
static auto expectModeDataLands = [](uint8_t mode) {
  constexpr int kN = 64;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0xA0 + i);
  GdaEnv env(kN);
  env.src.copyFrom(pat);
  env.dst.zero();
  env.build();
  resetThreadSafePostCount();
  kernelPutDataMode<<<1, 1>>>(env.dHarness.ptr, kN, mode);
  ASSERT_EQ(hipGetLastError(), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
  auto got = env.dst.copyTo();
  for (int i = 0; i < kN; ++i) EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
  // One <<<1,1>>> put, single-lane coop -> num_pe_group_lanes == 1 on the locked path.
  EXPECT_EQ(readThreadSafePostCount(), 1ULL);  // GPU/CTA keep the SQ lock -> callImpl<true>
};

TEST_F(GinRocshmemGdaTemplateTest, Put_GpuModeDataLandsAtRemote) {
  expectModeDataLands(NCCL_GIN_RESOURCE_SHARING_GPU);
}

TEST_F(GinRocshmemGdaTemplateTest, Put_CtaModeDataLandsAtRemote) {
  expectModeDataLands(NCCL_GIN_RESOURCE_SHARING_CTA);
}

// G29: write-only signals (RCCL_GIN_GDA_WRITE_ONLY). Put and PutValue post no
// atomic: they RDMA-write this rank's running total for (peer, signal) into this
// rank's slot of the signal on the peer. GPU sharing takes the per-peer lock,
// THREAD does not; both must lay the total out the same way.
constexpr int kWoContext = 1;
constexpr uint32_t kWoSignal = 2;

__global__ void kernelWriteOnlySignals(GdaHarness* h, ncclGinRocshmemGdaGPUContext* contexts, uint8_t mode,
                                       bool putValue) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = contexts;
  ginCtx.contextId = kWoContext;
  ginCtx.nRanks = 2;
  ginCtx.resourceSharingMode = mode;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = kWoSignal;
  // Add 5, then Inc (99 normalizes to 1): the slot ends at the running total, 6.
  const ncclGinSignalOp_t ops[] = {ncclGinSignalAdd, ncclGinSignalInc};
  const uint64_t args[] = {5, 99};
  for (int i = 0; i < 2; ++i) {
    if (putValue) {
      ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
          ginCtx, ncclCoopThread{}, 1, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0, 0xC0DE0000u + i, sig,
          ops[i], args[i], false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
    } else {
      ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
          ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
          reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 32, sig, ops[i], args[i], false, 0, false, nullptr,
          cuda::thread_scope_system, cuda::thread_scope_system);
    }
  }
}

TEST_F(GinRocshmemGdaTemplateTest, WriteOnly_PutsWriteSenderTotalIntoItsSlot) {
  // Rank 0 and rank 1 both signal peer 1 (whose signals map back at the local stripes), so the slot must follow
  // the sender's rank, not the peer and not slot 0.
  for (const int rank : {0, 1}) {
    for (const uint8_t mode : {static_cast<uint8_t>(NCCL_GIN_RESOURCE_SHARING_GPU),
                               static_cast<uint8_t>(NCCL_GIN_RESOURCE_SHARING_THREAD)}) {
      for (const bool putValue : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "rank=" << rank << " mode=" << static_cast<int>(mode)
                                          << " putValue=" << putValue);
        GdaEnv env(32, /*nContexts=*/2, /*writeOnly=*/true);
        env.rank = rank;
        env.src.zero();
        env.build();
        resetSignalCount();
        kernelWriteOnlySignals<<<1, 1>>>(env.dHarness.ptr, env.dContexts.ptr, mode, putValue);
        syncAndCheck();
        EXPECT_EQ(readSignalCount(), 0ULL) << "a write-only signal must not post an RDMA atomic";

        std::vector<uint64_t> wantSlots(env.signals.count, 0);
        wantSlots[GdaEnv::slot(kWoContext, kWoSignal, /*sender=*/rank)] = 6;
        EXPECT_EQ(env.signals.copyTo(), wantSlots)
            << "only this rank's slot of the signal, in the context-1 stripe, takes the total";
        std::vector<uint64_t> wantSent(env.signalSent.count, 0);
        wantSent[(static_cast<size_t>(kWoContext) * GdaEnv::kNRanks + GdaEnv::kPeer) * GdaEnv::kNSignals +
                 kWoSignal] = 6;
        EXPECT_EQ(env.signalSent.copyTo(), wantSent) << "the running total is kept per context, peer and signal";
        EXPECT_EQ(env.signalLocks.copyTo(), std::vector<uint32_t>(env.signalLocks.count, 0))
            << "every per-peer lock must be released";
      }
    }
  }
}

// G30: with write-only signals a read adds up the signal's slots (GetSignalPtr
// strides by kNRanks), and a reset records that sum as the offset instead of
// zeroing slots that the senders keep counting from.
__global__ void kernelWriteOnlyReadAndReset(ncclGinRocshmemGdaGPUContext* contexts, uint64_t* out) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = contexts;
  ginCtx.contextId = kWoContext;
  ncclGinOffsetPtr sig = ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, kWoSignal);
  out[0] = ncclGinApi_LoadSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, sig, cuda::memory_order_acquire);
  out[1] = sig.offset;
  ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclGinSignalDescriptor{NCCL_GIN_SIGNAL_TYPE_INDEXED, {.indexedSignal = {.signalId = kWoSignal}}});
  sig = ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, kWoSignal);
  out[2] = ncclGinApi_LoadSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, sig, cuda::memory_order_relaxed);
  out[3] = sig.offset;
  ginCtx.contextId = 0;
  out[4] = ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ginCtx, kWoSignal).offset;
}

TEST_F(GinRocshmemGdaTemplateTest, WriteOnly_ReadSumsSlotsAndResetRecordsOffset) {
  GdaEnv env(1, /*nContexts=*/2, /*writeOnly=*/true);
  env.build();
  // The signal under test sums to 7; its neighbours and the same signal in context 0 hold other values, so a
  // wrong stride or stripe reads a different sum.
  std::vector<uint64_t> slots(env.signals.count, 0);
  slots[GdaEnv::slot(kWoContext, kWoSignal, 0)] = 3;
  slots[GdaEnv::slot(kWoContext, kWoSignal, 1)] = 4;
  slots[GdaEnv::slot(kWoContext, kWoSignal - 1, 0)] = 100;
  slots[GdaEnv::slot(kWoContext, kWoSignal - 1, 1)] = 100;
  slots[GdaEnv::slot(kWoContext, kWoSignal + 1, 0)] = 1000;
  slots[GdaEnv::slot(0, kWoSignal, 0)] = 50;
  slots[GdaEnv::slot(0, kWoSignal, 1)] = 50;
  env.signals.copyFrom(slots);

  DeviceBuffer<uint64_t> out(5);
  out.zero();
  kernelWriteOnlyReadAndReset<<<1, 1>>>(env.dContexts.ptr, out.ptr);
  syncAndCheck();
  const auto got = out.copyTo();
  EXPECT_EQ(got[0], 7ULL) << "a read adds up the signal's slots";
  EXPECT_EQ(got[1], 0ULL) << "no offset before the first reset";
  EXPECT_EQ(got[2], 7ULL) << "a reset leaves the slots counting";
  EXPECT_EQ(got[3], 7ULL) << "a reset records the sum as the offset";
  EXPECT_EQ(got[4], 0ULL) << "a reset on context 1 must not move context 0's offset";
  EXPECT_EQ(env.signals.copyTo(), slots) << "a reset must not write any slot";
  std::vector<uint64_t> wantBase(env.signalBase.count, 0);
  wantBase[static_cast<size_t>(kWoContext) * GdaEnv::kNSignals + kWoSignal] = 7;
  EXPECT_EQ(env.signalBase.copyTo(), wantBase);
}

// G31: many lanes and wavefronts signalling one peer at once under GPU sharing.
// Each total is taken and posted under the per-peer lock; a lost update leaves
// the total or the slot short.
constexpr int kWoBlocks = 4;
constexpr int kWoThreads = 256;

__global__ void kernelWriteOnlyConcurrentInc(GdaHarness* h) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ginCtx.resourceSharingMode = NCCL_GIN_RESOURCE_SHARING_GPU;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = threadIdx.x % GdaEnv::kNSignals;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(
      ginCtx, ncclCoopThread{}, 1, /*hasWins=*/false, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 0, sig, ncclGinSignalInc, 0, false, 0, false, nullptr,
      cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinRocshmemGdaTemplateTest, WriteOnly_ConcurrentSignalsKeepEveryIncrement) {
  GdaEnv env(1, /*nContexts=*/1, /*writeOnly=*/true);
  env.build();
  kernelWriteOnlyConcurrentInc<<<kWoBlocks, kWoThreads>>>(env.dHarness.ptr);
  syncAndCheck();
  constexpr uint64_t kPerSignal = kWoBlocks * kWoThreads / GdaEnv::kNSignals;
  const auto slots = env.signals.copyTo();
  const auto sent = env.signalSent.copyTo();
  for (uint32_t id = 0; id < GdaEnv::kNSignals; ++id) {
    SCOPED_TRACE(::testing::Message() << "signal=" << id);
    EXPECT_EQ(slots[GdaEnv::slot(0, id, 0)], kPerSignal) << "the last total written must count every increment";
    EXPECT_EQ(slots[GdaEnv::slot(0, id, 1)], 0ULL);
    EXPECT_EQ(sent[static_cast<size_t>(GdaEnv::kPeer) * GdaEnv::kNSignals + id], kPerSignal);
  }
  EXPECT_EQ(env.signalLocks.copyTo(), std::vector<uint32_t>(env.signalLocks.count, 0));
}

}  // namespace RcclUnitTesting

#endif  // NCCL_GIN_ROCSHMEM_GDA_ENABLE
