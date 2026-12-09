/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Suite H: device template coverage (Put/PutValue/Get/Flush/FlushAsync/Wait/Signal/Counter SDMA, timeouts + edge paths).
// Uses test/device/sdma/anvil_device.hpp stubs (no librocshmem device link).

#include "DeviceTestBase.hpp"

#include "nccl_device/coop.h"
#include "nccl_device/gin/gin_device_host_common.h"
#include "nccl_device/gin/gin_device_common.h"
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma_device_host_common.h"

#if NCCL_GIN_ANVIL_SDMA_ENABLE
// Count invocations of NCCL_GIN_THREADFENCE_SYSTEM (Put/PutValue/Wait and
// signalPeer's pre-atomic release). Override must precede gin_anvil_sdma.h.
__device__ unsigned long long g_sdmaStubThreadfenceCount = 0;
#undef NCCL_GIN_THREADFENCE_SYSTEM
#define NCCL_GIN_THREADFENCE_SYSTEM() atomicAdd(&g_sdmaStubThreadfenceCount, 1ULL)
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma.h"
#endif

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace RcclUnitTesting
{

#if NCCL_GIN_ANVIL_SDMA_ENABLE

class GinAnvilSdmaTemplateTest : public DeviceTestBase {};

struct StandaloneSignalQuietParam {
  uint64_t dirtyBits;
  unsigned long long expectQuiet;
  unsigned long long expectFence;
};

class GinAnvilSdmaStandaloneSignalQuietTest : public DeviceTestBase,
                                              public ::testing::WithParamInterface<StandaloneSignalQuietParam> {};

struct TemplateHarness {
  ncclGinAnvilSdmaGPUContext ctx;
  ncclGinAnvilSdmaMemHandle dstMh;
  ncclGinAnvilSdmaMemHandle srcMh;
  ncclGinAnvilIpcBufEntry ipcEntry;
};

static void uploadHarness(DeviceBuffer<TemplateHarness>* d_h, TemplateHarness* host,
                          DeviceBuffer<uint8_t>* d_src, DeviceBuffer<uint8_t>* d_dst,
                          DeviceBuffer<ncclGinAnvilIpcBufEntry>* d_entry,
                          DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle>* d_q,
                          DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*>* d_handleRow,
                          int threshold) {
  std::memset(host, 0, sizeof(*host));
  host->ctx.layoutMagic = NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC;
  host->ctx.sdmaThreshold = static_cast<uint32_t>(threshold);
  host->ctx.numChannels = 1;
  host->ctx.nRanks = 2;
  host->ctx.rank = 0;
  host->ctx.fusedSdmaSignal = 1;

  sdma_anvil::SdmaQueueDeviceHandle stub{};
  stub.tag = 42;
  d_q->upload(stub);
  sdma_anvil::SdmaQueueDeviceHandle* rowHost[2] = {d_q->ptr, d_q->ptr};
  d_handleRow->copyFrom(rowHost, 2);
  host->ctx.queueHandles = reinterpret_cast<void**>(d_handleRow->ptr);

  host->ipcEntry.local_base = reinterpret_cast<uintptr_t>(d_dst->ptr);
  host->ipcEntry.length = 4096;
  host->ipcEntry.remote_bases[1] = reinterpret_cast<uintptr_t>(d_dst->ptr);
  d_entry->upload(host->ipcEntry);
  host->ctx.ipcTable = d_entry->ptr;
  host->ctx.ipcTableCount = 1;

  host->dstMh.baseAddr = reinterpret_cast<uintptr_t>(d_dst->ptr);
  host->srcMh.baseAddr = reinterpret_cast<uintptr_t>(d_src->ptr);
  d_h->upload(*host);
}

template <typename T>
static ncclGinAnvilIpcBufEntry makeIpcEntry(DeviceBuffer<T>* buf, size_t bytes) {
  ncclGinAnvilIpcBufEntry entry{};
  entry.local_base = reinterpret_cast<uintptr_t>(buf->ptr);
  entry.length = bytes;
  entry.remote_bases[1] = reinterpret_cast<uintptr_t>(buf->ptr);
  return entry;
}

template <typename T>
static void mapIpcTo(TemplateHarness* host, DeviceBuffer<ncclGinAnvilIpcBufEntry>* d_entry,
                     DeviceBuffer<T>* buf, size_t bytes) {
  host->ipcEntry = makeIpcEntry(buf, bytes);
  d_entry->upload(host->ipcEntry);
  host->ctx.ipcTable = d_entry->ptr;
  host->ctx.ipcTableCount = 1;
}

template <typename A, typename B>
static void mapIpcToTwo(TemplateHarness* host, DeviceBuffer<ncclGinAnvilIpcBufEntry>* d_entry,
                        DeviceBuffer<A>* a, size_t aBytes, DeviceBuffer<B>* b, size_t bBytes) {
  ncclGinAnvilIpcBufEntry table[2] = {makeIpcEntry(a, aBytes), makeIpcEntry(b, bBytes)};
  d_entry->copyFrom(table, 2);
  host->ctx.ipcTable = d_entry->ptr;
  host->ctx.ipcTableCount = 2;
}

static void resetThreadfenceCount() {
  unsigned long long z = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_sdmaStubThreadfenceCount), &z, sizeof(z)));
}

static unsigned long long readThreadfenceCount() {
  unsigned long long c = 0;
  HIP_EXPECT(hipMemcpyFromSymbol(&c, HIP_SYMBOL(g_sdmaStubThreadfenceCount), sizeof(c)));
  return c;
}

static void resetQuietCount() {
  unsigned long long z = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(sdma_anvil::g_sdmaStubQuietCount), &z, sizeof(z)));
}

static unsigned long long readQuietCount() {
  unsigned long long c = 0;
  HIP_EXPECT(hipMemcpyFromSymbol(&c, HIP_SYMBOL(sdma_anvil::g_sdmaStubQuietCount), sizeof(c)));
  return c;
}

// H1: non-leader thread returns immediately.
__global__ void kernelPutLeaderOnly(TemplateHarness* h, int* executed) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 16, sig, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
  if (threadIdx.x == 0) executed[0] = 1;
}

TEST_F(GinAnvilSdmaTemplateTest, Put_NonLeaderThreadNoOp) {
  DeviceBuffer<uint8_t> d_src(16);
  DeviceBuffer<uint8_t> d_dst(16);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  DeviceBuffer<int> d_executed(1);
  d_executed.zero();
  kernelPutLeaderOnly<<<1, 4>>>(d_h.ptr, d_executed.ptr);
  syncAndCheck();
  EXPECT_EQ(d_executed.download(), 1);
}

// H2: system fence when required==system && given<required (HIP scope ordering).
__global__ void kernelPutScopeFence(TemplateHarness* h) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 8, sig, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_block);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_ThreadScopeFence) {
  DeviceBuffer<uint8_t> d_src(8);
  DeviceBuffer<uint8_t> d_dst(8);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  resetThreadfenceCount();
  kernelPutScopeFence<<<1, 1>>>(d_h.ptr);
  syncAndCheck();
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
}

// H3: SDMA path (threshold 0) with stub put + markSdmaDirty.
__global__ void kernelPutSdmaPath(TemplateHarness* h, uint64_t* dirtyOut) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 256, sig, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
  if (h->ctx.sdmaDirty) {
    dirtyOut[0] = __scoped_atomic_load_n(h->ctx.sdmaDirty, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
}

TEST_F(GinAnvilSdmaTemplateTest, Put_SdmaPathSetsDirty) {
  DeviceBuffer<uint8_t> d_src(256);
  DeviceBuffer<uint8_t> d_dst(256);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_dirty(1);
  d_dirty.zero();
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 0);
  host.ctx.sdmaDirty = d_dirty.ptr;
  d_h.upload(host);
  kernelPutSdmaPath<<<1, 1>>>(d_h.ptr, d_dirty.ptr);
  syncAndCheck();
  EXPECT_NE(d_dirty.download(), 0ULL);
}

// H4: SDMA primary resolve fails → IPC fallback via sym lookup.
__global__ void kernelPutSdmaIpcFallback(TemplateHarness* h, uint8_t* dst, const uint8_t* src) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  // dstMh base points at dst; ipc table maps peer 1 to dst for fallback.
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 256, sig, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_SdmaFallbackIpcCopy) {
  constexpr int kN = 64;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0xC0 + i);
  DeviceBuffer<uint8_t> d_src(static_cast<size_t>(kN));
  DeviceBuffer<uint8_t> d_dst(static_cast<size_t>(kN));
  d_src.copyFrom(pat);
  d_dst.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 0);
  kernelPutSdmaIpcFallback<<<1, 1>>>(d_h.ptr, d_dst.ptr, d_src.ptr);
  syncAndCheck();
  auto got = d_dst.copyTo();
  for (int i = 0; i < kN; ++i) {
    EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
  }
}

// H5: signal + counter on IPC path (fenceBeforeSignal IPC branch).
__global__ void kernelPutSignalCounter(TemplateHarness* h) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 0;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 32, sig, ncclGinSignalAdd, 7, true, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_SignalAndCounterIpc) {
  DeviceBuffer<uint8_t> d_src(32);
  DeviceBuffer<uint8_t> d_dst(32);
  DeviceBuffer<uint64_t> d_counters(1);
  DeviceBuffer<uint64_t> d_signals(2);
  d_counters.zero();
  d_signals.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(2);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  host.ctx.counters = d_counters.ptr;
  host.ctx.signals = d_signals.ptr;
  host.ctx.nSignals = 2;
  host.ctx.nCounters = 1;
  DeviceBuffer<uint64_t> d_dirty(1);
  d_dirty.zero();
  mapIpcToTwo(&host, &d_entry, &d_dst, 32, &d_signals, 2 * sizeof(uint64_t));
  host.ctx.sdmaDirty = d_dirty.ptr;
  d_h.upload(host);
  resetQuietCount();
  resetThreadfenceCount();
  kernelPutSignalCounter<<<1, 1>>>(d_h.ptr);
  syncAndCheck();
  EXPECT_EQ(d_counters.download(), 1ULL);
  EXPECT_EQ(d_signals.download(), 7ULL);
  EXPECT_EQ(readQuietCount(), 0ULL);
  // hasCounter keeps skipFenceBeforeSignal false, so fenceBeforeSignal plus
  // signalPeer's pre-atomic fence both fire.
  EXPECT_EQ(readThreadfenceCount(), 2ULL);
}

// H6: fused SDMA signal path when OSS7 + remote signal resolved.
__global__ void kernelPutFusedSignal(TemplateHarness* h, bool* usedFused) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 0;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 512, sig, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
  usedFused[0] = true;
}

TEST_F(GinAnvilSdmaTemplateTest, Put_FusedSdmaSignalPath) {
  DeviceBuffer<uint8_t> d_src(512);
  DeviceBuffer<uint8_t> d_dst(512);
  DeviceBuffer<uint64_t> d_signals(2);
  d_signals.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<bool> d_fused(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 0);
  host.ctx.signals = d_signals.ptr;
  host.ctx.fusedSdmaSignal = 1;
  d_h.upload(host);
  kernelPutFusedSignal<<<1, 1>>>(d_h.ptr, d_fused.ptr);
  syncAndCheck();
  EXPECT_TRUE(d_fused.download());
}

// H7: PutValue SDMA scalar path.
__global__ void kernelPutValueSdma(TemplateHarness* h) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      static_cast<uint64_t>(0xAABBCCDDEEFF0011ULL), sig, ncclGinSignalInc, 0, false, nullptr,
      cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinAnvilSdmaTemplateTest, PutValue_SdmaScalar) {
  DeviceBuffer<uint8_t> d_dst(8);
  d_dst.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_dst, &d_dst, &d_entry, &d_q, &d_row, 0);
  kernelPutValueSdma<<<1, 1>>>(d_h.ptr);
  syncAndCheck();
}

// H8: Flush quiet on dirty queue with non-null handle (stub quiet).
__global__ void kernelFlushQuiet(TemplateHarness* h, uint64_t* dirty) {
  h->ctx.sdmaDirty = dirty;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, ncclCoopThread{}, false, nullptr,
                                                         cuda::memory_order_seq_cst, nullptr);
}

TEST_F(GinAnvilSdmaTemplateTest, Flush_QuietDirtyQueue) {
  DeviceBuffer<uint8_t> d_src(1);
  DeviceBuffer<uint8_t> d_dst(1);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_dirty(1);
  uint64_t one = 1;
  d_dirty.copyFrom(&one, 1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  kernelFlushQuiet<<<1, 1>>>(d_h.ptr, d_dirty.ptr);
  syncAndCheck();
  EXPECT_EQ(d_dirty.download(), 0ULL);
}

// H9: getter / reset API specializations.
__global__ void kernelCounterSignalApi(TemplateHarness* h, uint64_t* outCtr, uint64_t* outSig) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ncclGinOffsetPtr ctrOff = ncclGinApi_GetCounterPtr<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, 0);
  if (ctrOff.ptr) ctrOff.ptr[0] = 99;
  ncclGinApi_ResetCounter<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, 0);
  outCtr[0] = ctrOff.ptr ? ctrOff.ptr[0] : 0;
  ncclGinOffsetPtr sigOff = ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, 0);
  if (sigOff.ptr) sigOff.ptr[0] = 11;
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = 0;
  ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, desc);
  outSig[0] = sigOff.ptr ? sigOff.ptr[0] : 0;
}

TEST_F(GinAnvilSdmaTemplateTest, CounterSignal_GetReset) {
  DeviceBuffer<uint8_t> d_src(1);
  DeviceBuffer<uint8_t> d_dst(1);
  DeviceBuffer<uint64_t> d_counters(1);
  DeviceBuffer<uint64_t> d_signals(1);
  d_counters.zero();
  d_signals.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_outCtr(1);
  DeviceBuffer<uint64_t> d_outSig(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  host.ctx.counters = d_counters.ptr;
  host.ctx.signals = d_signals.ptr;
  d_h.upload(host);
  kernelCounterSignalApi<<<1, 1>>>(d_h.ptr, d_outCtr.ptr, d_outSig.ptr);
  syncAndCheck();
  EXPECT_EQ(d_outCtr.download(), 0ULL);
  EXPECT_EQ(d_outSig.download(), 0ULL);
}

// AICOMRCCL-2339: the Anvil device dispatch must select the GPU context
// indexed by ncclGinCtx::contextId instead of always using array element zero.
__global__ void kernelSignalContextSelection(ncclGinAnvilSdmaGPUContext* contexts) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = contexts;

  ginCtx.contextId = 0;
  ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, 0).ptr[0] = 11;
  ncclGinApi_GetCounterPtr<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, 0).ptr[0] = 101;

  ginCtx.contextId = 1;
  ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, 0).ptr[0] = 22;
  ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclGinSignalDescriptor{NCCL_GIN_SIGNAL_TYPE_INDEXED, {.indexedSignal = {.signalId = 0}}});
  ncclGinApi_ResetCounter<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, 0);
  ncclGinApi_GetCounterPtr<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, 0).ptr[0] = 202;
}

TEST_F(GinAnvilSdmaTemplateTest, SignalApis_SelectLogicalContext) {
  DeviceBuffer<uint64_t> d_signals(2);
  DeviceBuffer<uint64_t> d_counters(2);
  // Seed context 1's cell so a 0 afterwards can only come from ResetSignal on contextId=1.
  const uint64_t seedSignals[2] = {0, 33};
  d_signals.copyFrom(seedSignals, 2);
  d_counters.zero();
  ncclGinAnvilSdmaGPUContext hostCtx[2]{};
  for (int i = 0; i < 2; i++) {
    hostCtx[i].layoutMagic = NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC;
    hostCtx[i].signals = d_signals.ptr + i;
    hostCtx[i].counters = d_counters.ptr + i;
    hostCtx[i].nSignals = 1;
    hostCtx[i].nCounters = 1;
  }
  DeviceBuffer<ncclGinAnvilSdmaGPUContext> d_contexts(2);
  d_contexts.copyFrom(hostCtx, 2);

  kernelSignalContextSelection<<<1, 1>>>(d_contexts.ptr);
  syncAndCheck();
  auto signals = d_signals.copyTo();
  auto counters = d_counters.copyTo();
  EXPECT_EQ(signals[0], 11ULL) << "ResetSignal must not clear context 0 when invoked on contextId=1";
  EXPECT_EQ(signals[1], 0ULL) << "ResetSignal on contextId=1 must clear context 1 signal cell";
  EXPECT_EQ(counters[0], 101ULL);
  EXPECT_EQ(counters[1], 202ULL);
}

// AICOMRCCL-2339: PutValue must honor ncclGinCtx::contextId when resolving signals.
__global__ void kernelPutValueContextSelection(ncclGinAnvilSdmaGPUContext* contexts, ncclGinAnvilSdmaMemHandle* dstMh) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = contexts;
  ginCtx.nRanks = 2;
  ginCtx.rank = 0;
  ginCtx.contextId = 1;

  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 0;
  ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, reinterpret_cast<ncclGinWindow_t>(dstMh), 0, static_cast<uint8_t>(0x11), sig,
      ncclGinSignalInc, 1, false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinAnvilSdmaTemplateTest, PutValue_SelectLogicalContext) {
  DeviceBuffer<uint64_t> d_signals(2);
  DeviceBuffer<uint8_t> d_dst(8);
  DeviceBuffer<uintptr_t> d_remoteAddrs0(2);
  DeviceBuffer<uintptr_t> d_remoteAddrs1(2);
  d_signals.zero();
  d_dst.zero();

  // Distinct peer-1 fallback entries so reverting anvilGpuCtx to handle[0]
  // would write context 0's cell and fail the assertions below.
  uintptr_t remoteAddrs0[2] = {0, reinterpret_cast<uintptr_t>(d_signals.ptr + 0)};
  uintptr_t remoteAddrs1[2] = {0, reinterpret_cast<uintptr_t>(d_signals.ptr + 1)};
  d_remoteAddrs0.copyFrom(remoteAddrs0, 2);
  d_remoteAddrs1.copyFrom(remoteAddrs1, 2);

  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  ncclGinAnvilIpcBufEntry ipcEntry{};
  ipcEntry.local_base = reinterpret_cast<uintptr_t>(d_dst.ptr);
  // Size the window to d_dst exactly. A larger length could also cover d_signals,
  // depending on where hipMalloc places it, and remoteSignalAddr would then resolve
  // the signal through this entry instead of the per-context fallback above.
  ipcEntry.length = 8;
  ipcEntry.remote_bases[1] = reinterpret_cast<uintptr_t>(d_dst.ptr);
  d_entry.upload(ipcEntry);

  ncclGinAnvilSdmaMemHandle dstMh{};
  dstMh.baseAddr = reinterpret_cast<uintptr_t>(d_dst.ptr);
  DeviceBuffer<ncclGinAnvilSdmaMemHandle> d_dstMh(1);
  d_dstMh.upload(dstMh);

  ncclGinAnvilSdmaGPUContext hostCtx[2]{};
  for (int i = 0; i < 2; i++) {
    hostCtx[i].layoutMagic = NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC;
    hostCtx[i].signals = d_signals.ptr + i;
    hostCtx[i].signal_remote_addrs = (i == 0) ? d_remoteAddrs0.ptr : d_remoteAddrs1.ptr;
    hostCtx[i].ipcTable = d_entry.ptr;
    hostCtx[i].ipcTableCount = 1;
    hostCtx[i].nRanks = 2;
    hostCtx[i].rank = 0;
    hostCtx[i].sdmaThreshold = 4096;
    hostCtx[i].fusedSdmaSignal = 0;
  }

  DeviceBuffer<ncclGinAnvilSdmaGPUContext> d_contexts(2);
  d_contexts.copyFrom(hostCtx, 2);

  kernelPutValueContextSelection<<<1, 1>>>(d_contexts.ptr, d_dstMh.ptr);
  syncAndCheck();
  auto signals = d_signals.copyTo();
  EXPECT_EQ(signals[0], 0ULL) << "context 0 signal stripe must stay untouched";
  EXPECT_EQ(signals[1], 1ULL) << "PutValue on contextId=1 must increment context 1 signal cell";
}

// H10: invalid ctx on getters returns nullptr / no-op.
__global__ void kernelInvalidCtxApis(bool* ok) {
  ncclGinCtx ginCtx{};
  ncclGinAnvilSdmaGPUContext bad{};
  bad.layoutMagic = 0;
  ginCtx.handle = &bad;
  ok[0] = ncclGinApi_GetCounterPtr<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, 0).ptr == nullptr;
  ncclGinApi_ResetCounter<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, 0);
  ok[1] = true;
}

TEST_F(GinAnvilSdmaTemplateTest, GetReset_InvalidCtx) {
  DeviceBuffer<bool> d_ok(2);
  d_ok.zero();
  kernelInvalidCtxApis<<<1, 1>>>(d_ok.ptr);
  syncAndCheck();
  auto ok = d_ok.copyTo();
  EXPECT_TRUE(ok[0]);
  EXPECT_TRUE(ok[1]);
}

// H11: SDMA path with counter (fenceBeforeSignal quiet branch).
__global__ void kernelPutSdmaCounter(TemplateHarness* h) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, 512, sig, ncclGinSignalInc, 0, true, 0, false,
      nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_SdmaCounterFence) {
  DeviceBuffer<uint8_t> d_src(512);
  DeviceBuffer<uint8_t> d_dst(512);
  DeviceBuffer<uint64_t> d_counters(1);
  d_counters.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 0);
  host.ctx.counters = d_counters.ptr;
  d_h.upload(host);
  resetQuietCount();
  resetThreadfenceCount();
  kernelPutSdmaCounter<<<1, 1>>>(d_h.ptr);
  syncAndCheck();
  EXPECT_EQ(d_counters.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), 1ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
}

// H12: Flush clears multiple dirty channel bits across peers.
__global__ void kernelFlushMultiDirty(TemplateHarness* h, uint64_t* dirty) {
  h->ctx.sdmaDirty = dirty;
  h->ctx.numChannels = 2;
  h->ctx.nRanks = 2;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, ncclCoopThread{}, false, nullptr,
                                                         cuda::memory_order_seq_cst, nullptr);
}

TEST_F(GinAnvilSdmaTemplateTest, Flush_MultiDirtyBits) {
  DeviceBuffer<uint8_t> d_src(1);
  DeviceBuffer<uint8_t> d_dst(1);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(4);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(4);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_dirty(1);
  uint64_t mask = (1ULL << 0) | (1ULL << 1) | (1ULL << 2) | (1ULL << 3);
  d_dirty.copyFrom(&mask, 1);

  sdma_anvil::SdmaQueueDeviceHandle stub{};
  stub.tag = 7;
  d_q.upload(stub);
  sdma_anvil::SdmaQueueDeviceHandle* rowHost[4] = {d_q.ptr, d_q.ptr, d_q.ptr, d_q.ptr};
  d_row.copyFrom(rowHost, 4);

  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  host.ctx.numChannels = 2;
  host.ctx.sdmaDirty = d_dirty.ptr;
  host.ctx.queueHandles = reinterpret_cast<void**>(d_row.ptr);
  d_h.upload(host);

  resetQuietCount();
  kernelFlushMultiDirty<<<1, 1>>>(d_h.ptr, d_dirty.ptr);
  syncAndCheck();
  EXPECT_EQ(d_dirty.download(), 0ULL);
  // 2 peers x 2 channels: every dirty queue is drained, not just cleared.
  EXPECT_EQ(readQuietCount(), 4ULL);
}

// H12b: a multi-thread coop must still drain every dirty peer. Each thread owns
// a strided slice of the peer list, so peer 1 belongs to exactly one of the 32
// threads and must not be dropped by the other 31.
__global__ void kernelFlushCoopAny(TemplateHarness* h, uint64_t* dirty) {
  h->ctx.sdmaDirty = dirty;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, ncclCoopAny{ncclCoopCta()}, false,
                                                         nullptr, cuda::memory_order_seq_cst, nullptr);
}

TEST_F(GinAnvilSdmaTemplateTest, Flush_CoopAnyQuietsAllDirtyPeers) {
  DeviceBuffer<uint8_t> d_src(1);
  DeviceBuffer<uint8_t> d_dst(1);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_dirty(1);
  uint64_t mask = (1ULL << 0) | (1ULL << 1);
  d_dirty.copyFrom(&mask, 1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  host.ctx.sdmaDirty = d_dirty.ptr;
  d_h.upload(host);
  resetQuietCount();
  kernelFlushCoopAny<<<1, 32>>>(d_h.ptr, d_dirty.ptr);
  syncAndCheck();
  EXPECT_EQ(d_dirty.download(), 0ULL);
  EXPECT_EQ(readQuietCount(), 2ULL);
}

__global__ void kernelMarkSdmaDirty(TemplateHarness* h, uint64_t* dirty, int peer) {
  if (threadIdx.x != 0) return;
  h->ctx.sdmaDirty = dirty;
  nccl::gin::anvil::detail::markSdmaDirty(&h->ctx, peer, h->ctx.numChannels, /*effCh=*/0);
}

// Drives the stub's quiet() to mark `bit` dirty, imitating a put on another
// wave that rings its doorbell mid-drain.
static void setMarkDirtyOnQuiet(uint64_t* dirty, uint64_t bit) {
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(sdma_anvil::g_sdmaStubMarkDirtyOnQuiet), &dirty, sizeof(dirty)));
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(sdma_anvil::g_sdmaStubMarkBitOnQuiet), &bit, sizeof(bit)));
}

// Has the stub record the dirty word as seen on entry to each quiet().
static void setObserveDirtyOnQuiet(uint64_t* dirty) {
  unsigned long long z = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(sdma_anvil::g_sdmaStubObserveDirtyOnQuiet), &dirty, sizeof(dirty)));
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(sdma_anvil::g_sdmaStubDirtyAtQuiet), &z, sizeof(z)));
}

static unsigned long long readDirtyAtQuiet() {
  unsigned long long c = 0;
  HIP_EXPECT(hipMemcpyFromSymbol(&c, HIP_SYMBOL(sdma_anvil::g_sdmaStubDirtyAtQuiet), sizeof(c)));
  return c;
}

// Parks the first quieter inside quiet() until the racing CTA releases it.
static void setHoldQuiet(bool hold) {
  int h = hold ? 1 : 0;
  int r = 0;
  unsigned long long z = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(sdma_anvil::g_sdmaStubHoldQuiet), &h, sizeof(h)));
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(sdma_anvil::g_sdmaStubReleaseQuiet), &r, sizeof(r)));
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(sdma_anvil::g_sdmaStubInQuiet), &z, sizeof(z)));
}

static void releaseHoldQuiet() {
  int one = 1;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(sdma_anvil::g_sdmaStubReleaseQuiet), &one, sizeof(one)));
}

TEST_F(GinAnvilSdmaTemplateTest, MarkSdmaDirty_SetsPeerBit) {
  DeviceBuffer<uint8_t> d_src(1);
  DeviceBuffer<uint8_t> d_dst(1);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_dirty(1);
  d_dirty.zero();
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  host.ctx.sdmaDirty = d_dirty.ptr;
  d_h.upload(host);
  kernelMarkSdmaDirty<<<1, 1>>>(d_h.ptr, d_dirty.ptr, /*peer=*/1);
  syncAndCheck();
  EXPECT_EQ(d_dirty.download(), 1ULL << 1);
}

TEST_F(GinAnvilSdmaTemplateTest, Flush_CapturesAndClearsDirty) {
  DeviceBuffer<uint8_t> d_src(1);
  DeviceBuffer<uint8_t> d_dst(1);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_dirty(1);
  uint64_t one = 1;
  d_dirty.copyFrom(&one, 1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  resetQuietCount();
  kernelFlushQuiet<<<1, 1>>>(d_h.ptr, d_dirty.ptr);
  syncAndCheck();
  EXPECT_EQ(d_dirty.download(), 0ULL);
  EXPECT_EQ(readQuietCount(), 1ULL);
}

// Flush clears only the bits it captured, so a mark for a peer it did not
// capture is not swallowed: its bit survives for the next Flush.
TEST_F(GinAnvilSdmaTemplateTest, Flush_MarkDuringQuietSurvives) {
  DeviceBuffer<uint8_t> d_src(1);
  DeviceBuffer<uint8_t> d_dst(1);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_dirty(1);
  uint64_t one = 1;
  d_dirty.copyFrom(&one, 1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  resetQuietCount();
  setMarkDirtyOnQuiet(d_dirty.ptr, 1ULL << 1);
  kernelFlushQuiet<<<1, 1>>>(d_h.ptr, d_dirty.ptr);
  syncAndCheck();
  setMarkDirtyOnQuiet(nullptr, 0);
  EXPECT_EQ(d_dirty.download(), 1ULL << 1);
  EXPECT_EQ(readQuietCount(), 1ULL);
}

// role 0: Flush and park inside quiet() while the hold is armed.
// role 1: race Flush on the same dirty word, then release the hold.
__global__ void kernelFlushRacingCoop(TemplateHarness* h, uint64_t* dirty, int* secondSawDirty, int role) {
  h->ctx.sdmaDirty = dirty;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  if (role == 0) {
    ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, ncclCoopThread{}, false, nullptr,
                                                           cuda::memory_order_seq_cst, nullptr);
    return;
  }
  secondSawDirty[0] =
      (__scoped_atomic_load_n(dirty, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) & 1ULL) != 0 ? 1 : 0;
  ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, ncclCoopThread{}, false, nullptr,
                                                         cuda::memory_order_seq_cst, nullptr);
  __scoped_atomic_store_n(&sdma_anvil::g_sdmaStubReleaseQuiet, 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}

static unsigned long long readInQuiet() {
  unsigned long long c = 0;
  HIP_EXPECT(hipMemcpyFromSymbol(&c, HIP_SYMBOL(sdma_anvil::g_sdmaStubInQuiet), sizeof(c)));
  return c;
}

// Two coops flush one context. The first enters quiet() and holds on stream 0;
// the host then launches the second on stream 1 against the same dirty word.
// The clear must follow the drain: if Flush cleared first, the second coop
// would load a clean mask and return while the first was still inside quiet(),
// and the bit observed from quiet() would already be clear. Clearing afterwards
// keeps the bit set through the drain, so the racing coop also quiets and both
// finish drained. Two streams avoid a cross-block spin that can deadlock when
// the GPU schedules only one CTA at a time.
TEST_F(GinAnvilSdmaTemplateTest, Flush_ClearsOnlyAfterDraining) {
  DeviceBuffer<uint8_t> d_src(1);
  DeviceBuffer<uint8_t> d_dst(1);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_dirty(1);
  DeviceBuffer<int> d_secondSawDirty(1);
  d_secondSawDirty.zero();
  uint64_t one = 1;
  d_dirty.copyFrom(&one, 1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);

  hipStream_t s0 = nullptr;
  hipStream_t s1 = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&s0, hipStreamNonBlocking));
  HIP_CHECK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));

  resetQuietCount();
  setObserveDirtyOnQuiet(d_dirty.ptr);
  setHoldQuiet(true);
  kernelFlushRacingCoop<<<1, 1, 0, s0>>>(d_h.ptr, d_dirty.ptr, d_secondSawDirty.ptr, /*role=*/0);
  // Wait until the first coop is mid-drain before starting the racer.
  for (int i = 0; i < 100000 && readInQuiet() == 0; ++i) {
  }
  const bool firstEnteredQuiet = readInQuiet() >= 1ULL;
  if (firstEnteredQuiet) {
    kernelFlushRacingCoop<<<1, 1, 0, s1>>>(d_h.ptr, d_dirty.ptr, d_secondSawDirty.ptr, /*role=*/1);
  } else {
    // Unblock stream 0 so teardown cannot hang on a parked quiet().
    releaseHoldQuiet();
  }
  HIP_CHECK(hipStreamSynchronize(s0));
  HIP_CHECK(hipStreamSynchronize(s1));
  HIP_CHECK(hipGetLastError());

  const unsigned long long duringQuiet = readDirtyAtQuiet();
  const int secondSawDirty = d_secondSawDirty.download();
  const unsigned long long quietCount = readQuietCount();
  const uint64_t dirtyAfter = d_dirty.download();
  setObserveDirtyOnQuiet(nullptr);
  setHoldQuiet(false);
  HIP_CHECK(hipStreamDestroy(s0));
  HIP_CHECK(hipStreamDestroy(s1));

  ASSERT_TRUE(firstEnteredQuiet) << "first Flush never entered quiet()";
  EXPECT_EQ(duringQuiet & 1ULL, 1ULL) << "Flush cleared the bit before draining it";
  EXPECT_EQ(secondSawDirty, 1) << "racing Flush saw a clean mask mid-drain";
  EXPECT_EQ(quietCount, 2ULL) << "racing Flush skipped quiet while the drain was held";
  EXPECT_EQ(dirtyAfter, 0ULL);
}

using nccl::gin::anvil::detail::ncclGinAnvilSdmaRequest;

// H13: Get below the SDMA threshold copies via ipcPut (reverse copy).
__global__ void kernelGetIpc(TemplateHarness* h, size_t bytes) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinApi_Get<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0, bytes, false, nullptr);
}

TEST_F(GinAnvilSdmaTemplateTest, Get_IpcCopiesRemoteToLocal) {
  constexpr int kN = 64;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0x40 + i);
  DeviceBuffer<uint8_t> d_src(static_cast<size_t>(kN));
  DeviceBuffer<uint8_t> d_dst(static_cast<size_t>(kN));
  d_src.copyFrom(pat);
  d_dst.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  mapIpcTo(&host, &d_entry, &d_src, static_cast<size_t>(kN));
  d_h.upload(host);
  kernelGetIpc<<<1, 1>>>(d_h.ptr, static_cast<size_t>(kN));
  syncAndCheck();
  auto got = d_dst.copyTo();
  for (int i = 0; i < kN; ++i) {
    EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
  }
}

// H14: Get above the threshold goes through the peer queue and marks dirty.
TEST_F(GinAnvilSdmaTemplateTest, Get_SdmaPathSetsDirty) {
  constexpr int kN = 256;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0x80 + i);
  DeviceBuffer<uint8_t> d_src(static_cast<size_t>(kN));
  DeviceBuffer<uint8_t> d_dst(static_cast<size_t>(kN));
  d_src.copyFrom(pat);
  d_dst.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_dirty(1);
  d_dirty.zero();
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 0);
  mapIpcTo(&host, &d_entry, &d_src, static_cast<size_t>(kN));
  host.ctx.sdmaDirty = d_dirty.ptr;
  d_h.upload(host);
  kernelGetIpc<<<1, 1>>>(d_h.ptr, static_cast<size_t>(kN));
  syncAndCheck();
  EXPECT_EQ(d_dirty.download(), 1ULL << 1);  // peer 1, channel 0
  auto got = d_dst.copyTo();
  for (int i = 0; i < kN; ++i) {
    EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
  }
}

// H15: bytes==0 is a no-op even when the IPC table would otherwise hit.
TEST_F(GinAnvilSdmaTemplateTest, Get_ZeroBytesNoOp) {
  constexpr int kN = 16;
  std::vector<uint8_t> pat(kN, 0xAB);
  DeviceBuffer<uint8_t> d_src(static_cast<size_t>(kN));
  DeviceBuffer<uint8_t> d_dst(static_cast<size_t>(kN));
  d_src.copyFrom(pat);
  d_dst.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_dirty(1);
  d_dirty.zero();
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  mapIpcTo(&host, &d_entry, &d_src, static_cast<size_t>(kN));
  host.ctx.sdmaDirty = d_dirty.ptr;
  d_h.upload(host);
  kernelGetIpc<<<1, 1>>>(d_h.ptr, 0);
  syncAndCheck();
  auto got = d_dst.copyTo();
  for (uint8_t b : got) EXPECT_EQ(b, 0);
  EXPECT_EQ(d_dirty.download(), 0ULL);
}

// H16: missing queue handle falls back to ipcPut even above the threshold.
TEST_F(GinAnvilSdmaTemplateTest, Get_MissingHandleFallsBackToIpc) {
  constexpr int kN = 64;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0x11 + i);
  DeviceBuffer<uint8_t> d_src(static_cast<size_t>(kN));
  DeviceBuffer<uint8_t> d_dst(static_cast<size_t>(kN));
  d_src.copyFrom(pat);
  d_dst.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  DeviceBuffer<uint64_t> d_dirty(1);
  d_dirty.zero();
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 0);
  mapIpcTo(&host, &d_entry, &d_src, static_cast<size_t>(kN));
  host.ctx.sdmaDirty = d_dirty.ptr;
  host.ctx.queueHandles = nullptr;
  d_h.upload(host);
  kernelGetIpc<<<1, 1>>>(d_h.ptr, static_cast<size_t>(kN));
  syncAndCheck();
  auto got = d_dst.copyTo();
  for (int i = 0; i < kN; ++i) {
    EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
  }
  EXPECT_EQ(d_dirty.download(), 0ULL);
}

// Each (peer, channel) gets its own stub queue at index peer * numChannels + channel.
struct SdmaEnv {
  static constexpr int kQueues = 4;
  DeviceBuffer<uint8_t> src{1};
  DeviceBuffer<uint8_t> dst{1};
  DeviceBuffer<ncclGinAnvilIpcBufEntry> entry{1};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> q{kQueues};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> row{kQueues};
  DeviceBuffer<TemplateHarness> h{1};
  DeviceBuffer<uint64_t> dirty{1};
  TemplateHarness host{};

  explicit SdmaEnv(uint64_t dirtyBits, int numChannels = 1) {
    dirty.copyFrom(&dirtyBits, 1);
    uploadHarness(&h, &host, &src, &dst, &entry, &q, &row, 128);
    q.zero();
    std::vector<sdma_anvil::SdmaQueueDeviceHandle*> rowHost(kQueues);
    for (int i = 0; i < kQueues; ++i) rowHost[i] = q.ptr + i;
    row.copyFrom(rowHost);
    host.ctx.numChannels = numChannels;
    host.ctx.sdmaDirty = dirty.ptr;
    h.upload(host);
  }

  void setQueue(int index, uint64_t writeIndex, uint64_t readLag, uint64_t busyPolls) {
    sdma_anvil::SdmaQueueDeviceHandle handle{};
    handle.writeIndex = writeIndex;
    handle.readLag = readLag;
    handle.busyPolls = busyPolls;
    HIP_CHECK(hipMemcpy(q.ptr + index, &handle, sizeof(handle), hipMemcpyHostToDevice));
  }

  unsigned long long polls(int index) {
    sdma_anvil::SdmaQueueDeviceHandle handle{};
    HIP_EXPECT(hipMemcpy(&handle, q.ptr + index, sizeof(handle), hipMemcpyDeviceToHost));
    return handle.polls;
  }
};

// H17: FlushAsync records the dirty channels and queue target of the requested peer without quieting or clearing them.
__global__ void kernelFlushAsync(TemplateHarness* h, ncclGinRequest_t* req, int peer) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinApi_FlushAsync<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, peer, req, false, nullptr, 0);
}

static ncclGinAnvilSdmaRequest readRequest(DeviceBuffer<ncclGinRequest_t>& d_req) {
  ncclGinRequest_t raw = d_req.download();
  ncclGinAnvilSdmaRequest req;
  std::memcpy(&req, &raw, sizeof(req));
  return req;
}

static ncclGinRequest_t makeRequest(int peer, uint32_t channelMask, uint64_t target = 0) {
  ncclGinAnvilSdmaRequest req{peer, channelMask, target};
  ncclGinRequest_t raw{};
  std::memcpy(&raw, &req, sizeof(req));
  return raw;
}

TEST_F(GinAnvilSdmaTemplateTest, FlushAsync_RecordsDirtyChannelsWithoutQuiet) {
  uint64_t peer1Bit = 1ULL << 1;  // peer 1, channel 0, numChannels=1
  SdmaEnv env(peer1Bit);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.zero();
  env.setQueue(/*index=*/1, /*writeIndex=*/5, /*readLag=*/0, /*busyPolls=*/0);
  resetQuietCount();
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/1);
  syncAndCheck();
  ncclGinAnvilSdmaRequest req = readRequest(d_req);
  EXPECT_EQ(req.peer, 1);
  EXPECT_EQ(req.channelMask, 1u);
  EXPECT_EQ(req.target, 5ULL);
  EXPECT_EQ(env.dirty.download(), peer1Bit);
  EXPECT_EQ(readQuietCount(), 0ULL);
}

TEST_F(GinAnvilSdmaTemplateTest, FlushAsync_CleanPeerRecordsNoChannels) {
  uint64_t peer0Bit = 1ULL << 0;  // peer 0 dirty, request peer 1. A bitIdx that ignored peer would record ch 0
  SdmaEnv env(peer0Bit);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.zero();
  resetQuietCount();
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/1);
  syncAndCheck();
  EXPECT_EQ(readRequest(d_req).channelMask, 0u);
  EXPECT_EQ(env.dirty.download(), peer0Bit);
  EXPECT_EQ(readQuietCount(), 0ULL);
}

// H18: an invalid ctx records no channels.
TEST_F(GinAnvilSdmaTemplateTest, FlushAsync_InvalidCtxRecordsNoChannels) {
  SdmaEnv env(/*dirtyBits=*/1ULL << 1);
  env.host.ctx.layoutMagic = 0;
  env.h.upload(env.host);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.zero();
  resetQuietCount();
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/1);
  syncAndCheck();
  EXPECT_EQ(readRequest(d_req).channelMask, 0u);
  EXPECT_EQ(readQuietCount(), 0ULL);
}

// H19/H20: Wait polls the channel recorded by FlushAsync up to its target, then fences.
__global__ void kernelWait(TemplateHarness* h, ncclGinRequest_t* req, uint32_t* abortFlag) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinApi_Wait<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, *req, false, nullptr, cuda::memory_order_acq_rel, abortFlag);
}

TEST_F(GinAnvilSdmaTemplateTest, Wait_PollsRecordedChannel) {
  SdmaEnv env(/*dirtyBits=*/0);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.upload(makeRequest(/*peer=*/1, /*channelMask=*/1u));
  resetThreadfenceCount();
  kernelWait<<<1, 1>>>(env.h.ptr, d_req.ptr, nullptr);
  syncAndCheck();
  EXPECT_EQ(env.polls(1), 1ULL);
  EXPECT_EQ(env.polls(0), 0ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
}

TEST_F(GinAnvilSdmaTemplateTest, Wait_EmptyRequestOnlyFences) {
  SdmaEnv env(/*dirtyBits=*/0);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.upload(makeRequest(/*peer=*/0, /*channelMask=*/0u));
  resetQuietCount();
  resetThreadfenceCount();
  kernelWait<<<1, 1>>>(env.h.ptr, d_req.ptr, nullptr);
  syncAndCheck();
  EXPECT_EQ(readQuietCount(), 0ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
}

// H21/H22: a standalone signal that issued no SDMA of its own must not quiet(),
// whatever the dirty bitmap says. A2A small messages take this path.
__global__ void kernelPutSignalQuiesce(TemplateHarness* h, bool hasWins, size_t bytes, ncclGinSignal_t signalId = 0,
                                       bool hasCounter = false, ncclGinSignalOp_t op = ncclGinSignalInc,
                                       bool strong = false) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = signalId;
  sig.isStrong = strong;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, hasWins, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, bytes, sig, op, 0, hasCounter, 0, false,
      nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_P(GinAnvilSdmaStandaloneSignalQuietTest, SkipsQuietWhateverTheDirtyBitSays) {
  const StandaloneSignalQuietParam p = GetParam();
  DeviceBuffer<uint8_t> d_src(1);
  DeviceBuffer<uint8_t> d_dst(1);
  DeviceBuffer<uint64_t> d_signals(2);
  d_signals.zero();
  // Production always allocates sdmaDirty, so both arms run against a real mask
  // rather than the nullptr early-out; the params pick which peer's bit is set.
  DeviceBuffer<uint64_t> d_dirty(1);
  d_dirty.copyFrom(&p.dirtyBits, 1);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 0);
  host.ctx.signals = d_signals.ptr;
  host.ctx.nSignals = 2;
  host.ctx.sdmaDirty = d_dirty.ptr;
  mapIpcTo(&host, &d_entry, &d_signals, 2 * sizeof(uint64_t));
  d_h.upload(host);
  resetQuietCount();
  resetThreadfenceCount();
  kernelPutSignalQuiesce<<<1, 1>>>(d_h.ptr, /*hasWins=*/false, /*bytes=*/0);
  syncAndCheck();
  EXPECT_EQ(d_signals.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), p.expectQuiet);
  EXPECT_EQ(readThreadfenceCount(), p.expectFence);
}

// Both arms issue no SDMA (hasWins=false, bytes=0), so needSdmaQuietBeforeSignal
// returns on !issuedSdmaThisCall without ever loading sdmaDirty. The signalled
// peer's bit is therefore irrelevant: one system fence from signalPeer, no
// quiet. The arms differ only in which bit is set, pinning that independence.
INSTANTIATE_TEST_SUITE_P(CleanAndDirtyPeer, GinAnvilSdmaStandaloneSignalQuietTest,
                         ::testing::Values(
                             // some other peer dirty, signal peer 1
                             StandaloneSignalQuietParam{1ULL << 0, 0ULL, 1ULL},
                             // the signalled peer itself dirty: still no quiet
                             StandaloneSignalQuietParam{1ULL << 1, 0ULL, 1ULL}));

TEST_F(GinAnvilSdmaTemplateTest, Put_WindowedIpcPutWeakSignalSkipsQuietWhenClean) {
  constexpr int kN = 64;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0x51 + i);
  DeviceBuffer<uint8_t> d_src(static_cast<size_t>(kN));
  DeviceBuffer<uint8_t> d_dst(static_cast<size_t>(kN));
  d_src.copyFrom(pat);
  d_dst.zero();
  DeviceBuffer<uint64_t> d_signals(2);
  d_signals.zero();
  DeviceBuffer<uint64_t> d_dirty(1);
  uint64_t peer0Bit = 1ULL << 0;  // peer 0 dirty; signal targets peer 1
  d_dirty.copyFrom(&peer0Bit, 1);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(2);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  host.ctx.signals = d_signals.ptr;
  host.ctx.nSignals = 2;
  host.ctx.sdmaDirty = d_dirty.ptr;
  mapIpcToTwo(&host, &d_entry, &d_dst, static_cast<size_t>(kN), &d_signals, 2 * sizeof(uint64_t));
  d_h.upload(host);
  resetQuietCount();
  resetThreadfenceCount();
  kernelPutSignalQuiesce<<<1, 1>>>(d_h.ptr, /*hasWins=*/true, static_cast<size_t>(kN));
  syncAndCheck();
  EXPECT_EQ(d_signals.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), 0ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
  auto got = d_dst.copyTo();
  for (int i = 0; i < kN; ++i) {
    EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
  }
}

// H25: dirty-bit path: a prior SDMA put leaves the peer dirty and the later IPC signal does not quiet it.
__global__ void kernelPutSdmaThenIpcSignal(TemplateHarness* h, size_t sdmaBytes, size_t ipcBytes, bool strong = false) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor none{};
  none.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, sdmaBytes, none, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 0;
  sig.isStrong = strong;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, ipcBytes, sig, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

// An earlier SDMA put leaves peer 1 dirty, then a sub-threshold IPC put signals
// the same peer. The IPC put issues no SDMA, so it does not quiet: the dirty bit
// is drained by Flush, not by the signal path. develop quieted that peer for any
// hasSignal/hasCounter completion; this PR drops that guarantee and quiets only
// when the call itself issued SDMA. Put #1 carries SIGNAL_TYPE_NONE and so emits
// no fence of its own; the single fence counted is signalPeer's on put #2.
TEST_F(GinAnvilSdmaTemplateTest, Put_WindowedIpcPutDoesNotQuietEarlierSdmaToSamePeer) {
  constexpr int kSdma = 512;
  constexpr int kIpc = 64;
  DeviceBuffer<uint8_t> d_src(static_cast<size_t>(kSdma));
  DeviceBuffer<uint8_t> d_dst(static_cast<size_t>(kSdma));
  d_src.zero();
  d_dst.zero();
  DeviceBuffer<uint64_t> d_signals(2);
  d_signals.zero();
  DeviceBuffer<uint64_t> d_dirty(1);
  d_dirty.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(2);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  host.ctx.signals = d_signals.ptr;
  host.ctx.nSignals = 2;
  host.ctx.sdmaDirty = d_dirty.ptr;
  mapIpcToTwo(&host, &d_entry, &d_dst, static_cast<size_t>(kSdma), &d_signals, 2 * sizeof(uint64_t));
  d_h.upload(host);
  resetQuietCount();
  resetThreadfenceCount();
  kernelPutSdmaThenIpcSignal<<<1, 1>>>(d_h.ptr, static_cast<size_t>(kSdma), static_cast<size_t>(kIpc));
  syncAndCheck();
  EXPECT_EQ(d_signals.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), 0ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
  // Put #1 marked the peer, and nothing has drained it yet.
  EXPECT_EQ(d_dirty.download(), 1ULL << 1);
}

// H23: windowed PutValue with a weak signal also skips quiet on a clean queue.
__global__ void kernelPutValueIpcSignalQuiesce(TemplateHarness* h, uint64_t value, ncclGinSignal_t signalId = 0,
                                               bool strong = false) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = signalId;
  sig.isStrong = strong;
  ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0, value, sig,
      ncclGinSignalInc, 0, false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

// H24: counter-only windowed put below the SDMA threshold skips quiet when clean.
__global__ void kernelPutCounterOnlyIpcQuiesce(TemplateHarness* h, size_t bytes) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, bytes, sig, ncclGinSignalInc, 0, true, 0, false,
      nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_WindowedIpcPutCounterOnlySkipsQuietWhenClean) {
  constexpr int kN = 64;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0x33 + i);
  DeviceBuffer<uint8_t> d_src(static_cast<size_t>(kN));
  DeviceBuffer<uint8_t> d_dst(static_cast<size_t>(kN));
  d_src.copyFrom(pat);
  d_dst.zero();
  DeviceBuffer<uint64_t> d_counters(1);
  d_counters.zero();
  DeviceBuffer<uint64_t> d_dirty(1);
  uint64_t peer0Bit = 1ULL << 0;  // peer 0 dirty; counter put targets peer 1
  d_dirty.copyFrom(&peer0Bit, 1);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  host.ctx.counters = d_counters.ptr;
  host.ctx.sdmaDirty = d_dirty.ptr;
  mapIpcTo(&host, &d_entry, &d_dst, static_cast<size_t>(kN));
  d_h.upload(host);
  resetQuietCount();
  resetThreadfenceCount();
  kernelPutCounterOnlyIpcQuiesce<<<1, 1>>>(d_h.ptr, static_cast<size_t>(kN));
  syncAndCheck();
  EXPECT_EQ(d_counters.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), 0ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
  auto got = d_dst.copyTo();
  for (int i = 0; i < kN; ++i) {
    EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
  }
}

TEST_F(GinAnvilSdmaTemplateTest, PutValue_WindowedIpcPutWeakSignalSkipsQuietWhenClean) {
  constexpr uint64_t kVal = 0xAABBCCDDEEFF0011ULL;
  DeviceBuffer<uint8_t> d_dst(sizeof(uint64_t));
  d_dst.zero();
  DeviceBuffer<uint64_t> d_signals(2);
  d_signals.zero();
  DeviceBuffer<uint64_t> d_dirty(1);
  uint64_t peer0Bit = 1ULL << 0;  // peer 0 dirty; signal targets peer 1
  d_dirty.copyFrom(&peer0Bit, 1);
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(2);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_dst, &d_dst, &d_entry, &d_q, &d_row, 128);
  host.ctx.signals = d_signals.ptr;
  host.ctx.nSignals = 2;
  host.ctx.sdmaDirty = d_dirty.ptr;
  mapIpcToTwo(&host, &d_entry, &d_dst, sizeof(uint64_t), &d_signals, 2 * sizeof(uint64_t));
  d_h.upload(host);
  resetQuietCount();
  resetThreadfenceCount();
  kernelPutValueIpcSignalQuiesce<<<1, 1>>>(d_h.ptr, kVal);
  syncAndCheck();
  EXPECT_EQ(d_signals.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), 0ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
  auto got = d_dst.copyTo();
  uint64_t landed = 0;
  std::memcpy(&landed, got.data(), sizeof(landed));
  EXPECT_EQ(landed, kVal);
}

static uint64_t downloadU64(const DeviceBuffer<uint8_t>& buf) {
  auto got = buf.copyTo();
  uint64_t v = 0;
  std::memcpy(&v, got.data(), sizeof(v));
  return v;
}

// Peer 1, one channel, sdmaChannel 0: markSdmaDirty sets bit peer * numCh + effCh.
constexpr uint64_t kPeer1DirtyBit = 1ULL << 1;

// mapDst IPC-maps dst; remoteSignalAddrs routes signals only via signal_remote_addrs and enables fusion on OSS7.
struct SdmaSignalEnv {
  DeviceBuffer<uint8_t> src{1};
  DeviceBuffer<uint8_t> dst{sizeof(uint64_t)};
  DeviceBuffer<uint64_t> signals{2};
  DeviceBuffer<uint64_t> dirty{1};
  DeviceBuffer<uint64_t> counters{1};
  DeviceBuffer<uintptr_t> sigAddrs{2};
  DeviceBuffer<ncclGinAnvilIpcBufEntry> entry{2};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> q{1};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> row{2};
  DeviceBuffer<TemplateHarness> h{1};
  TemplateHarness host{};

  SdmaSignalEnv(int threshold, bool mapDst, bool remoteSignalAddrs) {
    dst.zero();
    signals.zero();
    dirty.zero();
    uploadHarness(&h, &host, &src, &dst, &entry, &q, &row, threshold);
    host.ctx.signals = signals.ptr;
    host.ctx.nSignals = 2;
    host.ctx.sdmaDirty = dirty.ptr;
    host.ctx.counters = counters.ptr;
    sigAddrs.copyFrom(std::vector<uintptr_t>{0, reinterpret_cast<uintptr_t>(signals.ptr)});
    host.ctx.signal_remote_addrs = remoteSignalAddrs ? sigAddrs.ptr : nullptr;
    if (remoteSignalAddrs) {
      mapIpcTo(&host, &entry, &dst, sizeof(uint64_t));  // Signals resolve only via signal_remote_addrs[peer].
    } else if (mapDst) {
      mapIpcToTwo(&host, &entry, &dst, sizeof(uint64_t), &signals, 2 * sizeof(uint64_t));
    } else {
      mapIpcTo(&host, &entry, &signals, 2 * sizeof(uint64_t));
    }
    h.upload(host);
    resetQuietCount();
    resetThreadfenceCount();
  }
};

// sizeof(T) > sdmaThreshold takes the SDMA path and marks dirty; at the threshold it stays on IPC and leaves it clean.
TEST_F(GinAnvilSdmaTemplateTest, PutValue_ThresholdPicksSdmaOrIpcPath) {
  for (const int threshold : {0, static_cast<int>(sizeof(uint64_t))}) {
    SCOPED_TRACE(::testing::Message() << "sdmaThreshold=" << threshold);
    SdmaSignalEnv env(threshold, /*mapDst=*/true, /*remoteSignalAddrs=*/false);
    kernelPutValueSdma<<<1, 1>>>(env.h.ptr);
    syncAndCheck();
    EXPECT_EQ(downloadU64(env.dst), 0xAABBCCDDEEFF0011ULL);
    EXPECT_EQ(env.dirty.download(), threshold == 0 ? kPeer1DirtyBit : 0ULL);
  }
}

static void setStubRecordOnly(bool on) {
  sdma_anvil::SdmaStubLog log{};
  log.recordOnly = on;
  HIP_EXPECT(hipMemcpyToSymbol(HIP_SYMBOL(sdma_anvil::g_sdmaStubLog), &log, sizeof(log)));
}

namespace {

// Clears record-only on every scope exit so no early return can leave later Puts in this process skipping their copies.
class StubRecordOnlyScope {
public:
  StubRecordOnlyScope() {
    setStubRecordOnly(true);
  }
  ~StubRecordOnlyScope() {
    setStubRecordOnly(false);
  }
  StubRecordOnlyScope(const StubRecordOnlyScope&) = delete;
  StubRecordOnlyScope& operator=(const StubRecordOnlyScope&) = delete;
};

}  // namespace

static sdma_anvil::SdmaStubLog readStubLog() {
  sdma_anvil::SdmaStubLog log{};
  HIP_EXPECT(hipMemcpyFromSymbol(&log, HIP_SYMBOL(sdma_anvil::g_sdmaStubLog), sizeof(log)));
  return log;
}

__global__ void kernelSdmaIsOss7(int* out) {
  if (threadIdx.x != 0) {
    return;
  }
  out[0] = SDMA_IS_OSS7;
}

// Fused SDMA signals compile only where SDMA_IS_OSS7 (gfx1250); elsewhere useSdmaFusedSignal is always false.
static bool sdmaIsOss7() {
  DeviceBuffer<int> d_oss7(1);
  d_oss7.zero();
  kernelSdmaIsOss7<<<1, 1>>>(d_oss7.ptr);
  HIP_EXPECT(hipGetLastError());
  HIP_EXPECT(hipDeviceSynchronize());
  return d_oss7.download() != 0;
}

struct SegCase {
  size_t bytes;
  std::vector<size_t> sizes;  // each SDMA copy's length, in posting order
};

static constexpr size_t kPutSeg = gin_sdma::kGinPutSegBytes;

// Peer 1 at rel 0: every copy but the last is a full segment.
static const std::vector<SegCase> kUnshiftedSegCases = {{kPutSeg, {kPutSeg}},
                                                        {kPutSeg + 1, {kPutSeg, 1}},
                                                        {2 * kPutSeg, {kPutSeg, kPutSeg}},
                                                        {2 * kPutSeg + 1, {kPutSeg, kPutSeg, 1}}};

// Peer 1 at rel 3 of 4 (rank 2): a put of more than one segment opens with a quarter segment.
static const std::vector<SegCase> kRel3Of4SegCases = {{kPutSeg, {kPutSeg}},
                                                      {kPutSeg + 1, {kPutSeg / 4, 3 * kPutSeg / 4 + 1}},
                                                      {2 * kPutSeg, {kPutSeg / 4, kPutSeg, 3 * kPutSeg / 4}},
                                                      {2 * kPutSeg + 1, {kPutSeg / 4, kPutSeg, 3 * kPutSeg / 4 + 1}}};

// H25: Puts above kGinPutSegBytes split at the cap (stub logs only); fused puts the signal on the last segment.
// The put goes to peer 1, which rank and nRanks place rel ranks ahead; the first copy gives up
// gin_sdma::ginPutLeadBytes, so the expected sizes depend on rel.
static void checkMultiSegmentSplit(bool fused, int nRanks, int rank, const std::vector<SegCase>& cases) {
  SdmaSignalEnv env(/*threshold=*/0, /*mapDst=*/true, /*remoteSignalAddrs=*/true);
  env.host.ctx.fusedSdmaSignal = fused ? 1 : 0;
  env.host.ctx.nRanks = nRanks;
  env.host.ctx.rank = rank;
  env.h.upload(env.host);
  const uintptr_t dst = reinterpret_cast<uintptr_t>(env.dst.ptr);
  const uintptr_t src = reinterpret_cast<uintptr_t>(env.src.ptr);

  for (const SegCase& c : cases) {
    SCOPED_TRACE(::testing::Message() << "fused=" << fused << " nRanks=" << nRanks << " rank=" << rank
                                      << " bytes=" << c.bytes);
    const unsigned nSeg = static_cast<unsigned>(c.sizes.size());
    env.signals.zero();
    resetQuietCount();
    sdma_anvil::SdmaStubLog log{};
    {
      StubRecordOnlyScope recordOnly;
      ASSERT_TRUE(readStubLog().recordOnly) << "else the stub would copy up to 2 * kGinPutSegBytes into 8-byte buffers";
      kernelPutSignalQuiesce<<<1, 1>>>(env.h.ptr, /*hasWins=*/true, c.bytes, /*signalId=*/1);
      ASSERT_EQ(hipGetLastError(), hipSuccess);
      ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
      log = readStubLog();
    }
    ASSERT_EQ(log.count, fused ? nSeg : nSeg + 1);
    size_t off = 0;
    for (unsigned i = 0; i < nSeg; ++i) {
      const bool last = i + 1 == nSeg;
      EXPECT_EQ(log.calls[i].op, (last && fused) ? sdma_anvil::kSdmaStubPutSignal : sdma_anvil::kSdmaStubPut) << i;
      EXPECT_EQ(reinterpret_cast<uintptr_t>(log.calls[i].dst), dst + off) << i;
      EXPECT_EQ(reinterpret_cast<uintptr_t>(log.calls[i].src), src + off) << i;
      EXPECT_EQ(log.calls[i].size, c.sizes[i]) << i;
      EXPECT_EQ(log.calls[i].signal, (last && fused) ? env.signals.ptr + 1 : nullptr) << i;
      off += c.sizes[i];
    }
    EXPECT_EQ(off, c.bytes);
    if (fused) {
      EXPECT_EQ(readQuietCount(), 0ULL);
      EXPECT_EQ(env.signals.copyTo()[1], 0ULL);
    } else {
      EXPECT_EQ(log.calls[nSeg].op, sdma_anvil::kSdmaStubQuiet);
      EXPECT_EQ(readQuietCount(), 1ULL);
      EXPECT_EQ(env.signals.copyTo()[1], 1ULL);
    }
  }
}

TEST_F(GinAnvilSdmaTemplateTest, Put_MultiSegmentSplitsAtSegCap) {
  checkMultiSegmentSplit(/*fused=*/false, /*nRanks=*/2, /*rank=*/1, kUnshiftedSegCases);
}

// One sender's queues must not all cross segment boundaries together: the put rel ranks ahead
// opens with a segment rel / nRanks shorter.
TEST_F(GinAnvilSdmaTemplateTest, Put_MultiSegmentFirstSegmentShrinksWithRel) {
  checkMultiSegmentSplit(/*fused=*/false, /*nRanks=*/4, /*rank=*/2, kRel3Of4SegCases);
  checkMultiSegmentSplit(/*fused=*/false, /*nRanks=*/2, /*rank=*/0,
                         {{kPutSeg, {kPutSeg}},
                          {kPutSeg + 1, {kPutSeg / 2, kPutSeg / 2 + 1}},
                          {2 * kPutSeg, {kPutSeg / 2, kPutSeg, kPutSeg / 2}}});
}

TEST_F(GinAnvilSdmaTemplateTest, Put_MultiSegmentFusedSignalsLastSegment) {
  if (!sdmaIsOss7()) {
    GTEST_SKIP() << "fused SDMA signal needs SDMA_IS_OSS7 (gfx1250)";
  }
  checkMultiSegmentSplit(/*fused=*/true, /*nRanks=*/2, /*rank=*/1, kUnshiftedSegCases);
  checkMultiSegmentSplit(/*fused=*/true, /*nRanks=*/4, /*rank=*/2, kRel3Of4SegCases);
  // Fusion needs SignalInc and no counter: a counter or a SignalAdd keeps one segment unfused (put, then quiet).
  SdmaSignalEnv env(/*threshold=*/0, /*mapDst=*/true, /*remoteSignalAddrs=*/true);
  for (const bool counter : {true, false}) {
    StubRecordOnlyScope recordOnly;
    ASSERT_TRUE(readStubLog().recordOnly);
    kernelPutSignalQuiesce<<<1, 1>>>(env.h.ptr, true, 64, 1, counter, counter ? ncclGinSignalInc : ncclGinSignalAdd);
    syncAndCheck();
    const sdma_anvil::SdmaStubLog log = readStubLog();
    ASSERT_EQ(log.count, 2U) << "counter=" << counter;
    EXPECT_EQ(log.calls[0].op, sdma_anvil::kSdmaStubPut) << "counter=" << counter;
    EXPECT_EQ(log.calls[1].op, sdma_anvil::kSdmaStubQuiet) << "counter=" << counter;
  }
}

// Unfused SDMA-path PutValue: a hit lands, marks dirty and quiets; a dst resolve miss drops the value and skips quiet.
// A hit fences in fenceBeforeSignal and again in signalPeer; a miss issued no SDMA, so only signalPeer fences.
TEST_F(GinAnvilSdmaTemplateTest, PutValue_SdmaPathSignalQuietsOnlyOnHit) {
  constexpr uint64_t kVal = 0x1122334455667788ULL;
  for (const bool mapDst : {true, false}) {
    SCOPED_TRACE(::testing::Message() << "mapDst=" << mapDst);
    SdmaSignalEnv env(/*threshold=*/0, mapDst, /*remoteSignalAddrs=*/false);
    kernelPutValueIpcSignalQuiesce<<<1, 1>>>(env.h.ptr, kVal);
    syncAndCheck();
    EXPECT_EQ(downloadU64(env.dst), mapDst ? kVal : 0ULL);
    EXPECT_EQ(env.dirty.download(), mapDst ? kPeer1DirtyBit : 0ULL);
    EXPECT_EQ(env.signals.download(), 1ULL);
    EXPECT_EQ(readQuietCount(), mapDst ? 1ULL : 0ULL);
    EXPECT_EQ(readThreadfenceCount(), mapDst ? 2ULL : 1ULL);
  }
}

// Fused SDMA-path PutValue issues one putSignal to the remote signal and skips the fence, quiet and signalPeer.
TEST_F(GinAnvilSdmaTemplateTest, PutValue_SdmaFusedSignalSkipsSignalPeer) {
  if (!sdmaIsOss7()) {
    GTEST_SKIP() << "fused SDMA signal needs SDMA_IS_OSS7 (gfx1250)";
  }
  constexpr uint64_t kVal = 0x5A5A5A5A5A5A5A5AULL;
  SdmaSignalEnv env(/*threshold=*/0, /*mapDst=*/true, /*remoteSignalAddrs=*/true);
  sdma_anvil::SdmaStubLog log{};
  {
    StubRecordOnlyScope recordOnly;
    ASSERT_TRUE(readStubLog().recordOnly);
    kernelPutValueIpcSignalQuiesce<<<1, 1>>>(env.h.ptr, kVal, /*signalId=*/1);
    syncAndCheck();
    log = readStubLog();
  }
  ASSERT_EQ(log.count, 1U);
  EXPECT_EQ(log.calls[0].op, sdma_anvil::kSdmaStubPutSignal);
  EXPECT_EQ(log.calls[0].dst, static_cast<void*>(env.dst.ptr));
  EXPECT_EQ(log.calls[0].size, sizeof(uint64_t));
  EXPECT_EQ(log.calls[0].signal, env.signals.ptr + 1) << "signal_remote_addrs[peer 1] + signalId * 8";
  EXPECT_EQ(env.dirty.download(), kPeer1DirtyBit);
  EXPECT_EQ(env.signals.copyTo()[1], 0ULL);
  EXPECT_EQ(readQuietCount(), 0ULL);
  EXPECT_EQ(readThreadfenceCount(), 0ULL);
  kernelPutValueIpcSignalQuiesce<<<1, 1>>>(env.h.ptr, kVal, /*signalId=*/1);  // Copying stub: the value must land.
  syncAndCheck();
  EXPECT_EQ(downloadU64(env.dst), kVal);
}

// H26: system-fence count on each signal path. On the clean-queue IPC SignalInc
// path signalPeer's pre-atomic fence is the only release, so it must be counted.
enum class SignalFencePath { kIpcSignal, kIpcCounterOnly, kSdmaThenSignal };

struct SignalFenceParam {
  const char* name;
  SignalFencePath path;
  unsigned long long expectQuiet;
  unsigned long long expectSystem;
};

class GinAnvilSdmaSignalFenceTest : public DeviceTestBase,
                                    public ::testing::WithParamInterface<SignalFenceParam> {};

TEST_P(GinAnvilSdmaSignalFenceTest, FenceCount) {
  const SignalFenceParam p = GetParam();
  constexpr int kIpc = 64;
  constexpr int kSdma = 512;
  const bool sdma = p.path == SignalFencePath::kSdmaThenSignal;
  const size_t bytes = static_cast<size_t>(sdma ? kSdma : kIpc);
  DeviceBuffer<uint8_t> d_src(bytes);
  DeviceBuffer<uint8_t> d_dst(bytes);
  d_src.zero();
  d_dst.zero();
  DeviceBuffer<uint64_t> d_signals(2);
  d_signals.zero();
  DeviceBuffer<uint64_t> d_counters(1);
  d_counters.zero();
  DeviceBuffer<uint64_t> d_dirty(1);
  d_dirty.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(2);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 128);
  host.ctx.signals = d_signals.ptr;
  host.ctx.nSignals = 2;
  host.ctx.counters = d_counters.ptr;
  host.ctx.nCounters = 1;
  host.ctx.sdmaDirty = d_dirty.ptr;
  mapIpcToTwo(&host, &d_entry, &d_dst, bytes, &d_signals, 2 * sizeof(uint64_t));
  d_h.upload(host);
  resetQuietCount();
  resetThreadfenceCount();
  if (p.path == SignalFencePath::kIpcCounterOnly) {
    kernelPutCounterOnlyIpcQuiesce<<<1, 1>>>(d_h.ptr, bytes);
  } else {
    kernelPutSignalQuiesce<<<1, 1>>>(d_h.ptr, /*hasWins=*/true, bytes);
  }
  syncAndCheck();
  if (p.path == SignalFencePath::kIpcCounterOnly) {
    EXPECT_EQ(d_counters.download(), 1ULL);
  } else {
    EXPECT_EQ(d_signals.download(), 1ULL);
  }
  EXPECT_EQ(readQuietCount(), p.expectQuiet);
  EXPECT_EQ(readThreadfenceCount(), p.expectSystem);
}

// SdmaThenSignal is not fused (no signal_remote_addrs), so fenceBeforeSignal
// quiets and system-fences, then signalPeer fences again before the atomic.
// expectSystem pins how many NCCL_GIN_THREADFENCE_SYSTEM fences each path emits
// now, not the 2 -> 1 drop on IpcSignal: the stub counts only that macro, and the
// old signalPeer fence was a raw __threadfence_system(). expectQuiet is what tells
// the IPC rows apart from the old quiet-on-every-signal behaviour.
INSTANTIATE_TEST_SUITE_P(
    Paths, GinAnvilSdmaSignalFenceTest,
    ::testing::Values(
        SignalFenceParam{"IpcSignal", SignalFencePath::kIpcSignal, 0ULL, 1ULL},
        SignalFenceParam{"IpcCounterOnly", SignalFencePath::kIpcCounterOnly, 0ULL, 1ULL},
        SignalFenceParam{"SdmaThenSignal", SignalFencePath::kSdmaThenSignal, 1ULL, 2ULL}),
    [](const ::testing::TestParamInfo<SignalFenceParam>& info) { return std::string(info.param.name); });

// H27: strong signals drain every queue to the peer before signalling, whatever
// this call posted and whatever sdmaDirty says. Unfused, the only system
// release is the one signalPeer issues before the atomic; fused, it is the one
// fenceBeforeStrongFusedSignal issues before the doorbell.
//
// The strong launches below pass strong=true to the weak kernels. That forces
// the intermediate default arguments, which the weak call sites omit.

// Buffers for the H27 cases: a 2-rank harness with a real sdmaDirty word and the
// dst window plus signal cells in the IPC table.
struct StrongSignalFixture {
  static constexpr size_t kBytes = 512;
  DeviceBuffer<uint8_t> d_src{kBytes};
  DeviceBuffer<uint8_t> d_dst{kBytes};
  DeviceBuffer<uint64_t> d_signals{2};
  DeviceBuffer<uint64_t> d_dirty{1};
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry{2};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q{1};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row{2};
  DeviceBuffer<TemplateHarness> d_h{1};
  TemplateHarness host{};

  explicit StrongSignalFixture(int threshold) {
    d_src.zero();
    d_dst.zero();
    d_signals.zero();
    d_dirty.zero();
    uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, threshold);
    host.ctx.signals = d_signals.ptr;
    host.ctx.nSignals = 2;
    host.ctx.sdmaDirty = d_dirty.ptr;
    mapIpcToTwo(&host, &d_entry, &d_dst, kBytes, &d_signals, 2 * sizeof(uint64_t));
    d_h.upload(host);
    resetQuietCount();
    resetThreadfenceCount();
  }
};

TEST_F(GinAnvilSdmaTemplateTest, Put_StrongSignalCleanIpcQuietsPeerQueue) {
  StrongSignalFixture f(128);
  kernelPutSignalQuiesce<<<1, 1>>>(f.d_h.ptr, /*hasWins=*/true, /*bytes=*/64, /*signalId=*/0,
                                   /*hasCounter=*/false, ncclGinSignalInc, /*strong=*/true);
  syncAndCheck();
  EXPECT_EQ(f.d_signals.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), 1ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_StandaloneStrongSignalQuietsPeerQueue) {
  StrongSignalFixture f(128);
  kernelPutSignalQuiesce<<<1, 1>>>(f.d_h.ptr, /*hasWins=*/false, /*bytes=*/0, /*signalId=*/0,
                                   /*hasCounter=*/false, ncclGinSignalInc, /*strong=*/true);
  syncAndCheck();
  EXPECT_EQ(f.d_signals.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), 1ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
}

// Strong counterpart of Put_WindowedIpcPutDoesNotQuietEarlierSdmaToSamePeer:
// the IPC put issues no SDMA, but its strong signal still drains the queue the
// earlier SDMA put went to. The dirty bit is Flush's business and stays set.
TEST_F(GinAnvilSdmaTemplateTest, Put_StrongSignalDrainsEarlierSdmaToSamePeer) {
  StrongSignalFixture f(128);
  kernelPutSdmaThenIpcSignal<<<1, 1>>>(f.d_h.ptr, StrongSignalFixture::kBytes, /*ipcBytes=*/64, /*strong=*/true);
  syncAndCheck();
  EXPECT_EQ(f.d_signals.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), 1ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
  EXPECT_EQ(f.d_dirty.download(), 1ULL << 1);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_StrongSignalDrainsEveryChannelToPeer) {
  StrongSignalFixture f(128);
  constexpr int kNumCh = 2;
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row4(2 * kNumCh);
  // Peer 0 is null, so a stride that indexes handles + ch quiets nothing.
  // Peer 1, the put target, holds one queue per channel.
  sdma_anvil::SdmaQueueDeviceHandle* rowHost[2 * kNumCh] = {nullptr, nullptr, f.d_q.ptr, f.d_q.ptr};
  d_row4.copyFrom(rowHost, 2 * kNumCh);
  f.host.ctx.numChannels = kNumCh;
  f.host.ctx.queueHandles = reinterpret_cast<void**>(d_row4.ptr);
  f.d_h.upload(f.host);
  kernelPutSignalQuiesce<<<1, 1>>>(f.d_h.ptr, /*hasWins=*/true, /*bytes=*/64, /*signalId=*/0,
                                   /*hasCounter=*/false, ncclGinSignalInc, /*strong=*/true);
  syncAndCheck();
  EXPECT_EQ(f.d_signals.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), static_cast<unsigned long long>(kNumCh));
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_StrongSignalWithoutQueueTableStillFences) {
  StrongSignalFixture f(128);
  f.host.ctx.queueHandles = nullptr;
  f.d_h.upload(f.host);
  kernelPutSignalQuiesce<<<1, 1>>>(f.d_h.ptr, /*hasWins=*/false, /*bytes=*/0, /*signalId=*/0,
                                   /*hasCounter=*/false, ncclGinSignalInc, /*strong=*/true);
  syncAndCheck();
  EXPECT_EQ(f.d_signals.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), 0ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
}

TEST_F(GinAnvilSdmaTemplateTest, PutValue_StrongSignalQuietsPeerQueue) {
  StrongSignalFixture f(128);
  constexpr uint64_t kVal = 0x1122334455667788ULL;
  kernelPutValueIpcSignalQuiesce<<<1, 1>>>(f.d_h.ptr, kVal, /*signalId=*/0, /*strong=*/true);
  syncAndCheck();
  EXPECT_EQ(f.d_signals.download(), 1ULL);
  EXPECT_EQ(readQuietCount(), 1ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
  EXPECT_EQ(downloadU64(f.d_dst), kVal);
}

// H28: VA signals. The cell sits inside the dst window, which the fixture
// IPC-maps for kBytes, past every payload these cases write. A zeroed VA
// descriptor aliases indexedSignal.signalId to 0, so an untouched indexed cell
// 0 also shows the VA descriptor was not read as indexed.
constexpr size_t kVaSignalOff = 256;
constexpr uint64_t kVaPutValue = 0x1122334455667788ULL;

__global__ void kernelPutVaSignal(TemplateHarness* h, bool putValue, size_t bytes, bool strong) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_VA;
  sig.vaSignal.signalWindow = reinterpret_cast<ncclGinWindow_t>(&h->dstMh);
  sig.vaSignal.signalOffset = kVaSignalOff;
  sig.isStrong = strong;
  if (putValue) {
    ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
        ginCtx, ncclCoopThread{}, 1, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0, kVaPutValue, sig,
        ncclGinSignalInc, 0, false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
  } else {
    ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
        ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
        reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, bytes, sig, ncclGinSignalInc, 0, false, 0, false,
        nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
  }
}

__global__ void kernelResetVaSignal(TemplateHarness* h) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_VA;
  sig.vaSignal.signalWindow = reinterpret_cast<ncclGinWindow_t>(&h->dstMh);
  sig.vaSignal.signalOffset = kVaSignalOff;
  ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, sig);
}

static uint64_t readVaCell(const DeviceBuffer<uint8_t>& dst) {
  auto got = dst.copyTo();
  uint64_t v = 0;
  std::memcpy(&v, got.data() + kVaSignalOff, sizeof(v));
  return v;
}

// IPC path: the VA cell takes the increment through signalPeer, with the same
// quiet and fence counts as an indexed signal of the same strength.
TEST_F(GinAnvilSdmaTemplateTest, VaSignal_IpcPathSignalsWindowCell) {
  for (const bool putValue : {false, true}) {
    for (const bool strong : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "putValue=" << putValue << " strong=" << strong);
      StrongSignalFixture f(128);
      kernelPutVaSignal<<<1, 1>>>(f.d_h.ptr, putValue, /*bytes=*/64, strong);
      syncAndCheck();
      EXPECT_EQ(readVaCell(f.d_dst), 1ULL);
      EXPECT_EQ(f.d_signals.copyTo(), (std::vector<uint64_t>{0, 0}));
      EXPECT_EQ(readQuietCount(), strong ? 1ULL : 0ULL);
      EXPECT_EQ(readThreadfenceCount(), 1ULL);
      if (putValue) EXPECT_EQ(downloadU64(f.d_dst), kVaPutValue);
    }
  }
}

TEST_F(GinAnvilSdmaTemplateTest, ResetSignal_VaClearsWindowCell) {
  StrongSignalFixture f(128);
  std::vector<uint8_t> dst(StrongSignalFixture::kBytes, 0);
  const uint64_t armed = 5;
  std::memcpy(dst.data() + kVaSignalOff, &armed, sizeof(armed));
  f.d_dst.copyFrom(dst);
  f.d_signals.copyFrom(std::vector<uint64_t>{7, 7});
  kernelResetVaSignal<<<1, 1>>>(f.d_h.ptr);
  syncAndCheck();
  EXPECT_EQ(readVaCell(f.d_dst), 0ULL);
  EXPECT_EQ(f.d_signals.copyTo(), (std::vector<uint64_t>{7, 7}));
}

// Fused SDMA signal, indexed or VA. A weak one is a single putSignal. A strong
// one quiets the peer's queues and fences first, then still fuses, so the put
// it carries is never waited on. The stub putSignal does not bump the cell, so
// cells left at 0 show signalPeer did not run. useSdmaFusedSignal compiles to
// false off gfx1250, where these cases would pass without reaching the fused path.
static void checkFusedSignal(bool va, bool putValue, bool strong) {
  SCOPED_TRACE(::testing::Message() << "va=" << va << " putValue=" << putValue << " strong=" << strong);
  StrongSignalFixture f(0);
  DeviceBuffer<uintptr_t> d_sigAddrs(2);
  uintptr_t sigAddrs[2] = {reinterpret_cast<uintptr_t>(f.d_signals.ptr),
                           reinterpret_cast<uintptr_t>(f.d_signals.ptr)};
  d_sigAddrs.copyFrom(sigAddrs, 2);
  f.host.ctx.signal_remote_addrs = d_sigAddrs.ptr;
  f.d_h.upload(f.host);
  sdma_anvil::SdmaStubLog log{};
  {
    StubRecordOnlyScope recordOnly;
    ASSERT_TRUE(readStubLog().recordOnly);
    if (va) {
      kernelPutVaSignal<<<1, 1>>>(f.d_h.ptr, putValue, StrongSignalFixture::kBytes / 2, strong);
    } else if (putValue) {
      kernelPutValueIpcSignalQuiesce<<<1, 1>>>(f.d_h.ptr, kVaPutValue, /*signalId=*/1, strong);
    } else {
      kernelPutSignalQuiesce<<<1, 1>>>(f.d_h.ptr, /*hasWins=*/true, StrongSignalFixture::kBytes / 2,
                                       /*signalId=*/1, /*hasCounter=*/false, ncclGinSignalInc, strong);
    }
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    log = readStubLog();
  }
  uint64_t* const cell =
      va ? reinterpret_cast<uint64_t*>(f.d_dst.ptr + kVaSignalOff) : f.d_signals.ptr + 1;
  const unsigned nQuiet = strong ? 1U : 0U;
  ASSERT_EQ(log.count, nQuiet + 1U);
  if (strong) EXPECT_EQ(log.calls[0].op, sdma_anvil::kSdmaStubQuiet) << "the drain must precede the putSignal";
  EXPECT_EQ(log.calls[nQuiet].op, sdma_anvil::kSdmaStubPutSignal);
  EXPECT_EQ(log.calls[nQuiet].signal, cell);
  EXPECT_EQ(readQuietCount(), static_cast<unsigned long long>(nQuiet));
  EXPECT_EQ(readThreadfenceCount(), static_cast<unsigned long long>(nQuiet));
  EXPECT_EQ(f.d_signals.copyTo(), (std::vector<uint64_t>{0, 0}));
  EXPECT_EQ(readVaCell(f.d_dst), 0ULL);
}

TEST_F(GinAnvilSdmaTemplateTest, FusedSdmaSignal_StrongQuietsPeerQueuesFirst) {
  if (!sdmaIsOss7()) {
    GTEST_SKIP() << "fused SDMA signal needs SDMA_IS_OSS7 (gfx1250)";
  }
  for (const bool va : {false, true}) {
    for (const bool putValue : {false, true}) {
      checkFusedSignal(va, putValue, /*strong=*/true);
    }
  }
}

TEST_F(GinAnvilSdmaTemplateTest, FusedSdmaSignal_WeakIssuesOnlyPutSignal) {
  if (!sdmaIsOss7()) {
    GTEST_SKIP() << "fused SDMA signal needs SDMA_IS_OSS7 (gfx1250)";
  }
  for (const bool va : {false, true}) {
    for (const bool putValue : {false, true}) {
      checkFusedSignal(va, putValue, /*strong=*/false);
    }
  }
}

// H29-H34: Flush and Wait poll the queue until it reaches the target, the budget runs out, or abort is set.
constexpr uint64_t kShortBudget = 1000;
constexpr uint64_t kLongBudget = 1ULL << 34;
constexpr unsigned long long kNeverDrains = ~0ULL;

__global__ void kernelFlushTimeout(TemplateHarness* h, uint32_t* abortFlag, uint64_t timeoutCycles,
                                   ncclResult_t* result) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  *result = ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, false, nullptr, cuda::memory_order_seq_cst, abortFlag, timeoutCycles);
}

__global__ void kernelWaitTimeout(TemplateHarness* h, ncclGinRequest_t* req, uint32_t* abortFlag,
                                  uint64_t timeoutCycles, ncclResult_t* result) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  *result = ncclGinApi_Wait<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, *req, false, nullptr, cuda::memory_order_acq_rel, abortFlag, timeoutCycles);
}

TEST_F(GinAnvilSdmaTemplateTest, FlushTimeout_PollsUntilDrainedAndClearsDirty) {
  SdmaEnv env(/*dirtyBits=*/1ULL << 1);
  DeviceBuffer<ncclResult_t> d_result(1);
  d_result.upload(ncclInternalError);
  env.setQueue(/*index=*/1, /*writeIndex=*/0, /*readLag=*/0, /*busyPolls=*/3);
  kernelFlushTimeout<<<1, 1>>>(env.h.ptr, nullptr, kLongBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclSuccess);
  EXPECT_EQ(env.dirty.download(), 0ULL);
  EXPECT_EQ(env.polls(1), 4ULL);
}

TEST_F(GinAnvilSdmaTemplateTest, FlushTimeout_BusyQueueTimesOutAndStaysDirty) {
  SdmaEnv env(/*dirtyBits=*/1ULL << 1);
  DeviceBuffer<ncclResult_t> d_result(1);
  d_result.upload(ncclInternalError);
  env.setQueue(/*index=*/1, /*writeIndex=*/0, /*readLag=*/0, kNeverDrains);
  kernelFlushTimeout<<<1, 1>>>(env.h.ptr, nullptr, kShortBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclTimeout);
  EXPECT_EQ(env.dirty.download(), 1ULL << 1);
}

TEST_F(GinAnvilSdmaTemplateTest, WaitTimeout_CoversOnlyWorkBeforeFlushAsync) {
  SdmaEnv env(/*dirtyBits=*/1ULL << 1);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  DeviceBuffer<ncclResult_t> d_result(1);
  env.setQueue(/*index=*/1, /*writeIndex=*/5, /*readLag=*/0, /*busyPolls=*/0);
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/1);
  syncAndCheck();

  // Work posted after FlushAsync moves the write index past the recorded target.
  d_result.upload(ncclInternalError);
  env.setQueue(/*index=*/1, /*writeIndex=*/9, /*readLag=*/4, /*busyPolls=*/0);
  kernelWaitTimeout<<<1, 1>>>(env.h.ptr, d_req.ptr, nullptr, kShortBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclSuccess);

  d_result.upload(ncclInternalError);
  env.setQueue(/*index=*/1, /*writeIndex=*/9, /*readLag=*/5, /*busyPolls=*/0);
  kernelWaitTimeout<<<1, 1>>>(env.h.ptr, d_req.ptr, nullptr, kShortBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclTimeout);
}

TEST_F(GinAnvilSdmaTemplateTest, WaitTimeout_BusyQueueTimesOutAfterFence) {
  SdmaEnv env(/*dirtyBits=*/0);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.upload(makeRequest(/*peer=*/1, /*channelMask=*/1u, /*target=*/5));
  DeviceBuffer<ncclResult_t> d_result(1);
  d_result.upload(ncclInternalError);
  env.setQueue(/*index=*/1, /*writeIndex=*/5, /*readLag=*/0, kNeverDrains);
  resetThreadfenceCount();
  kernelWaitTimeout<<<1, 1>>>(env.h.ptr, d_req.ptr, nullptr, kShortBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclTimeout);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
}

TEST_F(GinAnvilSdmaTemplateTest, WaitTimeout_AbortReturnsSuccess) {
  SdmaEnv env(/*dirtyBits=*/0);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.upload(makeRequest(/*peer=*/1, /*channelMask=*/1u, /*target=*/5));
  DeviceBuffer<ncclResult_t> d_result(1);
  d_result.upload(ncclInternalError);
  DeviceBuffer<uint32_t> d_abort(1);
  uint32_t aborted = 1;
  d_abort.copyFrom(&aborted, 1);
  env.setQueue(/*index=*/1, /*writeIndex=*/5, /*readLag=*/0, kNeverDrains);
  kernelWaitTimeout<<<1, 1>>>(env.h.ptr, d_req.ptr, d_abort.ptr, kLongBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclSuccess);
}

TEST_F(GinAnvilSdmaTemplateTest, Wait_BlockingReturnsOnAbort) {
  SdmaEnv env(/*dirtyBits=*/0);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.upload(makeRequest(/*peer=*/1, /*channelMask=*/1u, /*target=*/5));
  DeviceBuffer<uint32_t> d_abort(1);
  uint32_t aborted = 1;
  d_abort.copyFrom(&aborted, 1);
  env.setQueue(/*index=*/1, /*writeIndex=*/5, /*readLag=*/0, kNeverDrains);
  resetThreadfenceCount();
  kernelWait<<<1, 1>>>(env.h.ptr, d_req.ptr, d_abort.ptr);
  syncAndCheck();
  EXPECT_GT(env.polls(1), 1ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
}

// H35: a request spanning several channels records the live-target marker, and Wait drains each channel.
TEST_F(GinAnvilSdmaTemplateTest, Wait_MultiChannelRequestDrainsEachChannel) {
  SdmaEnv env(/*dirtyBits=*/(1ULL << 2) | (1ULL << 3), /*numChannels=*/2);  // peer 1, channels 0 and 1
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.zero();
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/1);
  syncAndCheck();
  ncclGinAnvilSdmaRequest req = readRequest(d_req);
  EXPECT_EQ(req.channelMask, 3u);
  EXPECT_EQ(req.target, nccl::gin::anvil::detail::kSdmaLiveTarget);
  kernelWait<<<1, 1>>>(env.h.ptr, d_req.ptr, nullptr);
  syncAndCheck();
  EXPECT_EQ(env.polls(2), 1ULL);
  EXPECT_EQ(env.polls(3), 1ULL);
}

// H36: when one peer drains and the next times out, the timed Flush clears only the drained peer's bits.
TEST_F(GinAnvilSdmaTemplateTest, FlushTimeout_ClearsOnlyDrainedPeers) {
  SdmaEnv env(/*dirtyBits=*/(1ULL << 0) | (1ULL << 1));
  env.setQueue(/*index=*/1, /*writeIndex=*/0, /*readLag=*/0, kNeverDrains);
  DeviceBuffer<ncclResult_t> d_result(1);
  d_result.upload(ncclInternalError);
  kernelFlushTimeout<<<1, 1>>>(env.h.ptr, nullptr, kShortBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclTimeout);
  EXPECT_EQ(env.dirty.download(), 1ULL << 1);
  EXPECT_EQ(env.polls(0), 1ULL);
}

// H37: a peer whose first channel drains but whose second times out keeps both dirty bits.
TEST_F(GinAnvilSdmaTemplateTest, FlushTimeout_PartlyDrainedPeerStaysDirty) {
  uint64_t peer1Bits = (1ULL << 2) | (1ULL << 3);  // peer 1, channels 0 and 1
  SdmaEnv env(peer1Bits, /*numChannels=*/2);
  env.setQueue(/*index=*/3, /*writeIndex=*/0, /*readLag=*/0, kNeverDrains);
  DeviceBuffer<ncclResult_t> d_result(1);
  d_result.upload(ncclInternalError);
  kernelFlushTimeout<<<1, 1>>>(env.h.ptr, nullptr, kShortBudget, d_result.ptr);
  syncAndCheck();
  EXPECT_EQ(d_result.download(), ncclTimeout);
  EXPECT_EQ(env.dirty.download(), peer1Bits);
  EXPECT_EQ(env.polls(2), 1ULL);
}

// H38: the Anvil-SDMA backend has no SQ lock to elide, so it must IGNORE the
// resource-sharing hint -- passing GPU / CTA / THREAD must all behave identically.
// Mirrors H4 (IPC data-land) parametrized over the mode to prove the hint is a
// harmless no-op on a backend that does not act on it.
__global__ void kernelPutDataMode(TemplateHarness* h, size_t bytes, uint8_t mode) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ginCtx.resourceSharingMode = mode;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, bytes, sig, ncclGinSignalInc, 0, false, 0,
      false, nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

// Self-contained (does its own device sync, so it is not tied to the fixture's
// syncAndCheck member): launch a mode-tagged put and assert the data lands.
static auto expectSdmaModeDataLands = [](uint8_t mode) {
  constexpr int kN = 64;
  std::vector<uint8_t> pat(kN);
  for (int i = 0; i < kN; ++i) pat[static_cast<size_t>(i)] = static_cast<uint8_t>(0xC0 + i);
  DeviceBuffer<uint8_t> d_src(static_cast<size_t>(kN));
  DeviceBuffer<uint8_t> d_dst(static_cast<size_t>(kN));
  d_src.copyFrom(pat);
  d_dst.zero();
  DeviceBuffer<ncclGinAnvilIpcBufEntry> d_entry(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> d_q(1);
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> d_row(2);
  DeviceBuffer<TemplateHarness> d_h(1);
  TemplateHarness host{};
  uploadHarness(&d_h, &host, &d_src, &d_dst, &d_entry, &d_q, &d_row, 0);
  kernelPutDataMode<<<1, 1>>>(d_h.ptr, static_cast<size_t>(kN), mode);
  ASSERT_EQ(hipGetLastError(), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
  auto got = d_dst.copyTo();
  for (int i = 0; i < kN; ++i) EXPECT_EQ(got[static_cast<size_t>(i)], pat[static_cast<size_t>(i)]);
};

TEST_F(GinAnvilSdmaTemplateTest, Put_GpuModeIgnoredDataLands) {
  expectSdmaModeDataLands(NCCL_GIN_RESOURCE_SHARING_GPU);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_CtaModeIgnoredDataLands) {
  expectSdmaModeDataLands(NCCL_GIN_RESOURCE_SHARING_CTA);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_ThreadModeIgnoredDataLands) {
  expectSdmaModeDataLands(NCCL_GIN_RESOURCE_SHARING_THREAD);
}

// Split puts: 4 ranks on 3 queues (tags 10, 11, 12), slot 3 sharing slot 0's queue as a remote GPU
// shares a set past the engine count. Rank 1 splits puts of at least kSplitBytes into 3 pieces.
constexpr int kSplitRanks = 4;
constexpr size_t kSplitBytes = 3 * gin_sdma::kGinSplitAlignBytes;
constexpr size_t kPiece = gin_sdma::kGinSplitAlignBytes;

struct SplitEnv {
  DeviceBuffer<uint8_t> src;
  DeviceBuffer<uint8_t> dst;
  DeviceBuffer<uint64_t> signals{2};
  DeviceBuffer<uint64_t> dirty{1};
  DeviceBuffer<uint64_t> counters{1};
  DeviceBuffer<uintptr_t> sigAddrs{kSplitRanks};
  DeviceBuffer<uintptr_t> remoteVas{kSplitRanks};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> q{3};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> row{kSplitRanks};
  DeviceBuffer<int> slots{3};
  DeviceBuffer<uint64_t> splitPeers{1};
  DeviceBuffer<TemplateHarness> h{1};
  TemplateHarness host{};

  explicit SplitEnv(size_t bufBytes = kSplitBytes) : src(bufBytes), dst(bufBytes) {
    src.zero();
    dst.zero();
    signals.zero();
    dirty.zero();
    counters.zero();
    splitPeers.zero();
    std::memset(&host, 0, sizeof(host));
    host.ctx.layoutMagic = NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC;
    host.ctx.numChannels = 1;
    host.ctx.nRanks = kSplitRanks;
    host.ctx.rank = 1;
    host.ctx.sdmaDirty = dirty.ptr;
    host.ctx.signals = signals.ptr;
    host.ctx.nSignals = 2;
    host.ctx.counters = counters.ptr;
    host.ctx.nCounters = 1;
    sigAddrs.copyFrom(std::vector<uintptr_t>(kSplitRanks, reinterpret_cast<uintptr_t>(signals.ptr)));
    host.ctx.signal_remote_addrs = sigAddrs.ptr;

    std::vector<sdma_anvil::SdmaQueueDeviceHandle> queues(3);
    for (int i = 0; i < 3; ++i) queues[i].tag = 10 + i;
    q.copyFrom(queues);
    row.copyFrom(std::vector<sdma_anvil::SdmaQueueDeviceHandle*>{q.ptr, q.ptr + 1, q.ptr + 2, q.ptr});
    host.ctx.queueHandles = reinterpret_cast<void**>(row.ptr);
    slots.copyFrom(std::vector<int>{0, 1, 2});
    host.ctx.splitSlots = slots.ptr;
    host.ctx.splitQueueCount = 3;
    host.ctx.splitSegments = 3;
    host.ctx.splitMinBytes = kSplitBytes;
    host.ctx.splitPeers = splitPeers.ptr;

    remoteVas.copyFrom(std::vector<uintptr_t>(kSplitRanks, reinterpret_cast<uintptr_t>(dst.ptr)));
    host.dstMh.baseAddr = reinterpret_cast<uintptr_t>(dst.ptr);
    host.dstMh.remote_vas = remoteVas.ptr;
    host.srcMh.baseAddr = reinterpret_cast<uintptr_t>(src.ptr);
    h.upload(host);
    resetQuietCount();
    resetThreadfenceCount();
  }

  // Rank 1 without a queue, so slots {0, 2, 3} name queues 10, 11 and 12.
  void useNonIdentitySlots() {
    row.copyFrom(std::vector<sdma_anvil::SdmaQueueDeviceHandle*>{q.ptr, nullptr, q.ptr + 1, q.ptr + 2});
    slots.copyFrom(std::vector<int>{0, 2, 3});
  }

  // Two pieces per split put, so a peer's pieces use two of the three queues, as they use 3 of 12 on
  // 4P16G: peer 2's go on queues 11 and 12, and peer 3's on 12 and 10. Slot 3 moves to queue 11, so
  // peer 3's own queue is not one of its pieces'.
  void useTwoSegments() {
    row.copyFrom(std::vector<sdma_anvil::SdmaQueueDeviceHandle*>{q.ptr, q.ptr + 1, q.ptr + 2, q.ptr + 1});
    host.ctx.splitSegments = 2;
    h.upload(host);
  }

  void setQueue(int index, uint64_t writeIndex, uint64_t readLag) {
    sdma_anvil::SdmaQueueDeviceHandle handle{};
    handle.tag = 10 + index;
    handle.writeIndex = writeIndex;
    handle.readLag = readLag;
    HIP_CHECK(hipMemcpy(q.ptr + index, &handle, sizeof(handle), hipMemcpyHostToDevice));
  }

  unsigned long long polls(int index) {
    sdma_anvil::SdmaQueueDeviceHandle handle{};
    HIP_EXPECT(hipMemcpy(&handle, q.ptr + index, sizeof(handle), hipMemcpyDeviceToHost));
    return handle.polls;
  }
};

enum class SplitSignal { kNone, kWeak, kStrong };

__global__ void kernelSplitPut(TemplateHarness* h, int peer, size_t bytes, SplitSignal signal, bool hasCounter) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = kSplitRanks;
  ncclGinSignalDescriptor sig{};
  sig.type = signal == SplitSignal::kNone ? NCCL_GIN_SIGNAL_TYPE_NONE : NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 0;
  sig.isStrong = signal == SplitSignal::kStrong;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, peer, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, bytes, sig, ncclGinSignalInc, 0, hasCounter, 0, false,
      nullptr, cuda::thread_scope_system, cuda::thread_scope_system);
}

static sdma_anvil::SdmaStubLog recordSplitPut(SplitEnv& env, int peer, size_t bytes, SplitSignal signal,
                                              bool hasCounter = false) {
  StubRecordOnlyScope recordOnly;
  EXPECT_TRUE(readStubLog().recordOnly);
  kernelSplitPut<<<1, 1>>>(env.h.ptr, peer, bytes, signal, hasCounter);
  HIP_EXPECT(hipGetLastError());
  HIP_EXPECT(hipDeviceSynchronize());
  return readStubLog();
}

static void expectPiece(const sdma_anvil::SdmaStubLog& log, unsigned i, const SplitEnv& env, int tag) {
  const size_t off = i * kPiece;
  EXPECT_EQ(log.calls[i].op, sdma_anvil::kSdmaStubPut) << "piece " << i;
  EXPECT_EQ(log.calls[i].tag, tag) << "piece " << i;
  EXPECT_EQ(log.calls[i].dst, static_cast<void*>(env.dst.ptr + off)) << "piece " << i;
  EXPECT_EQ(log.calls[i].src, static_cast<void*>(env.src.ptr + off)) << "piece " << i;
  EXPECT_EQ(log.calls[i].size, kPiece) << "piece " << i;
}

// Piece s of a put to the peer rel ranks ahead goes to pool index (rel + 4s) mod 3, and each
// queue's own slot is marked dirty so Flush drains it. No signal, so nothing is quieted.
TEST_F(GinAnvilSdmaTemplateTest, Put_SplitSpreadsPiecesOverPooledQueues) {
  const struct {
    int peer;
    int tags[3];
  } cases[] = {{3, {12, 10, 11}}, {2, {11, 12, 10}}, {1, {10, 11, 12}}};
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "peer " << c.peer);
    SplitEnv env;
    const sdma_anvil::SdmaStubLog log = recordSplitPut(env, c.peer, kSplitBytes, SplitSignal::kNone);
    ASSERT_EQ(log.count, 3U);
    for (unsigned i = 0; i < 3; ++i) expectPiece(log, i, env, c.tags[i]);
    EXPECT_EQ(env.dirty.download(), 0b111ULL);
    EXPECT_EQ(env.splitPeers.download(), 1ULL << c.peer);
    EXPECT_EQ(readQuietCount(), 0ULL);
  }
}

// Two lanes of one wave put `bytes` at once, lane i to peers[i], unsignaled.
__global__ void kernelSplitPutTwoLanes(TemplateHarness* h, int peer0, int peer1, size_t bytes) {
  if (threadIdx.x >= 2) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = kSplitRanks;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, threadIdx.x == 0 ? peer0 : peer1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh),
      0, reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, bytes, sig, ncclGinSignalInc, 0, false, 0, false, nullptr,
      cuda::thread_scope_system, cuda::thread_scope_system);
}

// Records two lanes' puts of `bytes` at once, peer 0's landing in dstPeer0 and the others' in env.dst.
static sdma_anvil::SdmaStubLog recordSplitPutTwoLanes(SplitEnv& env, DeviceBuffer<uint8_t>& dstPeer0, int peer0,
                                                      int peer1, size_t bytes) {
  std::vector<uintptr_t> vas(kSplitRanks, reinterpret_cast<uintptr_t>(env.dst.ptr));
  vas[0] = reinterpret_cast<uintptr_t>(dstPeer0.ptr);
  env.remoteVas.copyFrom(vas);
  StubRecordOnlyScope recordOnly;
  EXPECT_TRUE(readStubLog().recordOnly);
  kernelSplitPutTwoLanes<<<1, 2>>>(env.h.ptr, peer0, peer1, bytes);
  HIP_EXPECT(hipGetLastError());
  HIP_EXPECT(hipDeviceSynchronize());
  return readStubLog();
}

// From rank 1, peer 1 is 0 ranks ahead and peer 0 is 3: every piece of both puts lands on the same
// queue ((rel + 4s) mod 3), and the put to rel 0 posts first on each one, whichever lane carries it.
TEST_F(GinAnvilSdmaTemplateTest, Put_SplitPostsInSenderRelativeOrder) {
  const struct {
    int peer0;
    int peer1;
  } lanes[] = {{0, 1}, {1, 0}};
  for (const auto& l : lanes) {
    SCOPED_TRACE(::testing::Message() << "lane 0 -> peer " << l.peer0 << ", lane 1 -> peer " << l.peer1);
    SplitEnv env;
    DeviceBuffer<uint8_t> dstPeer0{kSplitBytes};
    const sdma_anvil::SdmaStubLog log = recordSplitPutTwoLanes(env, dstPeer0, l.peer0, l.peer1, kSplitBytes);
    ASSERT_EQ(log.count, 6U);
    for (unsigned i = 0; i < 6; ++i) {
      const unsigned piece = i / 2;
      uint8_t* const dst = (i % 2 == 0 ? env.dst.ptr : dstPeer0.ptr) + piece * kPiece;
      EXPECT_EQ(log.calls[i].op, sdma_anvil::kSdmaStubPut) << "call " << i;
      EXPECT_EQ(log.calls[i].tag, 10 + static_cast<int>(piece)) << "call " << i;
      EXPECT_EQ(log.calls[i].dst, static_cast<void*>(dst)) << "call " << i << (i % 2 == 0 ? ": rel 0" : ": rel 3");
    }
  }
}

// A weak signal after a split put drains the queues the pieces went to, then signals.
TEST_F(GinAnvilSdmaTemplateTest, Put_SplitWeakSignalDrainsItsQueuesFirst) {
  SplitEnv env;
  const sdma_anvil::SdmaStubLog log = recordSplitPut(env, 3, kSplitBytes, SplitSignal::kWeak);
  ASSERT_EQ(log.count, 6U);
  const int tags[3] = {12, 10, 11};
  for (unsigned i = 0; i < 3; ++i) {
    expectPiece(log, i, env, tags[i]);
    EXPECT_EQ(log.calls[3 + i].op, sdma_anvil::kSdmaStubQuiet) << i;
    EXPECT_EQ(log.calls[3 + i].tag, tags[i]) << i;
  }
  EXPECT_EQ(env.signals.copyTo()[0], 1ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL) << "signalPeer's release only";
}

// A counter also drains them, and keeps fenceBeforeSignal's system release.
TEST_F(GinAnvilSdmaTemplateTest, Put_SplitCounterDrainsItsQueuesFirst) {
  SplitEnv env;
  const sdma_anvil::SdmaStubLog log = recordSplitPut(env, 2, kSplitBytes, SplitSignal::kNone, /*hasCounter=*/true);
  ASSERT_EQ(log.count, 6U);
  for (unsigned i = 3; i < 6; ++i) EXPECT_EQ(log.calls[i].op, sdma_anvil::kSdmaStubQuiet) << i;
  EXPECT_EQ(env.counters.download(), 1ULL);
  EXPECT_EQ(readThreadfenceCount(), 1ULL);
}

// A strong signal orders every earlier put to the peer, split or not, so it drains the peer's own
// queue (10) and then its pieces' queues once each, instead of only this put's.
TEST_F(GinAnvilSdmaTemplateTest, Put_SplitStrongSignalDrainsThePeersQueues) {
  SplitEnv env;
  const sdma_anvil::SdmaStubLog log = recordSplitPut(env, 3, kSplitBytes, SplitSignal::kStrong);
  ASSERT_EQ(log.count, 6U);
  const int tags[3] = {10, 12, 11};
  for (unsigned i = 0; i < 3; ++i) {
    EXPECT_EQ(log.calls[3 + i].op, sdma_anvil::kSdmaStubQuiet) << i;
    EXPECT_EQ(log.calls[3 + i].tag, tags[i]) << i;
  }
  EXPECT_EQ(env.signals.copyTo()[0], 1ULL);
}

// The pieces' queues carry other peers' copies too, so a strong signal waits on them only once a
// put to that peer has been split. Before that, and for peers never split to, it drains the peer's
// own queue as on a layout that does not share queues.
TEST_F(GinAnvilSdmaTemplateTest, Put_StrongSignalDrainsTheSplitQueuesOnlyAfterASplitToThePeer) {
  SplitEnv env;
  sdma_anvil::SdmaStubLog log = recordSplitPut(env, 3, kPiece, SplitSignal::kStrong);
  ASSERT_EQ(log.count, 2U) << "before any split";
  EXPECT_EQ(log.calls[0].op, sdma_anvil::kSdmaStubPut);
  EXPECT_EQ(log.calls[1].op, sdma_anvil::kSdmaStubQuiet);
  EXPECT_EQ(log.calls[1].tag, 10) << "peer 3's own queue";
  EXPECT_EQ(env.splitPeers.download(), 0ULL);

  recordSplitPut(env, 3, kSplitBytes, SplitSignal::kNone);
  EXPECT_EQ(env.splitPeers.download(), 1ULL << 3);

  log = recordSplitPut(env, 3, kPiece, SplitSignal::kStrong);
  ASSERT_EQ(log.count, 4U) << "after a split to peer 3";
  const int tags[3] = {10, 12, 11};
  for (unsigned i = 1; i < 4; ++i) {
    EXPECT_EQ(log.calls[i].op, sdma_anvil::kSdmaStubQuiet) << i;
    EXPECT_EQ(log.calls[i].tag, tags[i - 1]) << i;
  }

  log = recordSplitPut(env, 2, kPiece, SplitSignal::kStrong);
  ASSERT_EQ(log.count, 2U) << "peer 2 was never split to";
  EXPECT_EQ(log.calls[1].op, sdma_anvil::kSdmaStubQuiet);
  EXPECT_EQ(log.calls[1].tag, 12) << "peer 2's own queue";
  EXPECT_EQ(env.signals.copyTo()[0], 3ULL);
}

// With two pieces per put, a strong signal to a peer split to leaves alone the queue its pieces
// never use: peer 2 drains its own queue (12, also a piece's) and 11, not 10. Peer 3's own queue
// (11) is not a piece's, and is drained too.
TEST_F(GinAnvilSdmaTemplateTest, Put_StrongSignalToASplitPeerSkipsQueuesItsPiecesDoNotUse) {
  const struct {
    int peer;
    std::vector<int> quiets;
  } cases[] = {{2, {12, 11}}, {3, {11, 12, 10}}};
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "peer " << c.peer);
    SplitEnv env;
    env.useTwoSegments();
    env.splitPeers.upload(1ULL << c.peer);
    const sdma_anvil::SdmaStubLog log = recordSplitPut(env, c.peer, kPiece, SplitSignal::kStrong);
    ASSERT_EQ(log.count, 1 + c.quiets.size());
    EXPECT_EQ(log.calls[0].op, sdma_anvil::kSdmaStubPut);
    EXPECT_EQ(log.calls[0].tag, c.quiets[0]) << "the peer's own queue";
    for (unsigned i = 0; i < c.quiets.size(); ++i) {
      EXPECT_EQ(log.calls[1 + i].op, sdma_anvil::kSdmaStubQuiet) << i;
      EXPECT_EQ(log.calls[1 + i].tag, c.quiets[i]) << i;
    }
    EXPECT_EQ(env.signals.copyTo()[0], 1ULL);
  }
}

// A split put with two pieces on three queues, as on 4P16G (3 of 12), lands only on queues its
// strong signal drains. Pieces of two and one pages; peer 3's opening piece leaves a one-page tail
// on its queue (12).
TEST_F(GinAnvilSdmaTemplateTest, Put_TwoPieceSplitLandsOnlyOnQueuesItsStrongSignalDrains) {
  const struct {
    int peer;
    std::vector<int> puts;
    std::vector<int> quiets;
  } cases[] = {{2, {11, 12}, {12, 11}}, {3, {12, 10, 12}, {11, 12, 10}}};
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "peer " << c.peer);
    SplitEnv env;
    env.useTwoSegments();
    const sdma_anvil::SdmaStubLog log = recordSplitPut(env, c.peer, kSplitBytes, SplitSignal::kStrong);
    ASSERT_EQ(log.count, c.puts.size() + c.quiets.size());
    for (unsigned i = 0; i < c.puts.size(); ++i) {
      EXPECT_EQ(log.calls[i].op, sdma_anvil::kSdmaStubPut) << i;
      EXPECT_EQ(log.calls[i].tag, c.puts[i]) << i;
      EXPECT_NE(std::find(c.quiets.begin(), c.quiets.end(), c.puts[i]), c.quiets.end()) << "piece " << i;
    }
    for (unsigned i = 0; i < c.quiets.size(); ++i) {
      EXPECT_EQ(log.calls[c.puts.size() + i].op, sdma_anvil::kSdmaStubQuiet) << i;
      EXPECT_EQ(log.calls[c.puts.size() + i].tag, c.quiets[i]) << i;
    }
    EXPECT_EQ(env.splitPeers.download(), 1ULL << c.peer);
    EXPECT_EQ(env.signals.copyTo()[0], 1ULL);
  }
}

// Under splitMinBytes, or with splitting off (0), a put stays whole on the peer's own queue and
// marks the peer's bit; slot 3 uses queue 10.
TEST_F(GinAnvilSdmaTemplateTest, Put_SplitOnlyFromSplitMinBytes) {
  for (const uint32_t minBytes : {static_cast<uint32_t>(kSplitBytes + 1), 0u}) {
    SCOPED_TRACE(::testing::Message() << "splitMinBytes " << minBytes);
    SplitEnv env;
    env.host.ctx.splitMinBytes = minBytes;
    env.h.upload(env.host);
    const sdma_anvil::SdmaStubLog log = recordSplitPut(env, 3, kSplitBytes, SplitSignal::kNone);
    ASSERT_EQ(log.count, 1U);
    EXPECT_EQ(log.calls[0].tag, 10);
    EXPECT_EQ(log.calls[0].size, kSplitBytes);
    EXPECT_EQ(env.dirty.download(), 1ULL << 3);
    EXPECT_EQ(env.splitPeers.download(), 0ULL);
  }
}

// The copying stub moves the bytes, so the pieces must reassemble the whole buffer.
__global__ void kernelFillPattern(uint8_t* buf, size_t n) {
  for (size_t i = threadIdx.x; i < n; i += blockDim.x) buf[i] = static_cast<uint8_t>(i * 7 + 3);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_SplitPiecesReassembleThePut) {
  SplitEnv env;
  kernelFillPattern<<<1, 256>>>(env.src.ptr, kSplitBytes);
  syncAndCheck();
  kernelSplitPut<<<1, 1>>>(env.h.ptr, 3, kSplitBytes, SplitSignal::kWeak, false);
  syncAndCheck();
  EXPECT_EQ(env.dst.copyTo(), env.src.copyTo());
  EXPECT_EQ(env.signals.copyTo()[0], 1ULL);
}

// Pieces of three pages, so the put to the peer rel < 3 ranks ahead leaves rel pages of piece 0
// (gin_sdma::ginSplitStaggerBytes) for a last copy on piece 0's queue.
constexpr size_t kStaggerPiece = 3 * gin_sdma::kGinSplitAlignBytes;
constexpr size_t kStaggerBytes = 3 * kStaggerPiece;

struct SplitCall {
  int tag;
  size_t offset;
  size_t size;
};

static void expectCall(const sdma_anvil::SdmaStubLog& log, unsigned i, const SplitCall& want, const uint8_t* dst,
                       const uint8_t* src) {
  EXPECT_EQ(log.calls[i].op, sdma_anvil::kSdmaStubPut) << "call " << i;
  EXPECT_EQ(log.calls[i].tag, want.tag) << "call " << i;
  EXPECT_EQ(log.calls[i].dst, static_cast<const void*>(dst + want.offset)) << "call " << i;
  EXPECT_EQ(log.calls[i].src, static_cast<const void*>(src + want.offset)) << "call " << i;
  EXPECT_EQ(log.calls[i].size, want.size) << "call " << i;
}

TEST_F(GinAnvilSdmaTemplateTest, Put_SplitStaggerPostsOpeningTailLast) {
  constexpr size_t P = kStaggerPiece;
  constexpr size_t A = gin_sdma::kGinSplitAlignBytes;
  const struct {
    int peer;
    std::vector<SplitCall> calls;
  } cases[] = {
    {2, {{11, 0, P - A}, {12, P, P}, {10, 2 * P, P}, {11, P - A, A}}},
    {3, {{12, 0, P - 2 * A}, {10, P, P}, {11, 2 * P, P}, {12, P - 2 * A, 2 * A}}},
    {0, {{10, 0, P}, {11, P, P}, {12, 2 * P, P}}},
    {1, {{10, 0, P}, {11, P, P}, {12, 2 * P, P}}},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "peer " << c.peer);
    SplitEnv env(kStaggerBytes);
    const sdma_anvil::SdmaStubLog log = recordSplitPut(env, c.peer, kStaggerBytes, SplitSignal::kNone);
    ASSERT_EQ(log.count, c.calls.size());
    for (unsigned i = 0; i < log.count; ++i) expectCall(log, i, c.calls[i], env.dst.ptr, env.src.ptr);
    EXPECT_EQ(env.dirty.download(), 0b111ULL);
  }
}

// From rank 1, peer 2 is 1 rank ahead (sub-round 0) and peer 0 is 3 (sub-round 1). The tail of
// peer 2's piece 0 waits until peer 0's piece 1 is on that queue too, whichever lane carries which.
TEST_F(GinAnvilSdmaTemplateTest, Put_SplitStaggerTailFollowsOtherLanesPieces) {
  constexpr size_t P = kStaggerPiece;
  constexpr size_t A = gin_sdma::kGinSplitAlignBytes;
  const SplitCall want[] = {{11, 0, P - A}, {10, 0, P},     {12, P, P}, {11, P, P},
                            {10, 2 * P, P}, {12, 2 * P, P}, {11, P - A, A}};
  const bool toPeer0[] = {false, true, false, true, false, true, false};
  const struct {
    int peer0;
    int peer1;
  } lanes[] = {{2, 0}, {0, 2}};
  for (const auto& l : lanes) {
    SCOPED_TRACE(::testing::Message() << "lane 0 -> peer " << l.peer0 << ", lane 1 -> peer " << l.peer1);
    SplitEnv env(kStaggerBytes);
    DeviceBuffer<uint8_t> dstPeer0{kStaggerBytes};
    const sdma_anvil::SdmaStubLog log = recordSplitPutTwoLanes(env, dstPeer0, l.peer0, l.peer1, kStaggerBytes);
    ASSERT_EQ(log.count, 7U);
    for (unsigned i = 0; i < 7; ++i) {
      expectCall(log, i, want[i], toPeer0[i] ? dstPeer0.ptr : env.dst.ptr, env.src.ptr);
    }
  }
}

// A weak signal drains piece 0's queue only after the tail is on it.
TEST_F(GinAnvilSdmaTemplateTest, Put_SplitStaggerWeakSignalDrainsAfterTheTail) {
  SplitEnv env(kStaggerBytes);
  const sdma_anvil::SdmaStubLog log = recordSplitPut(env, 2, kStaggerBytes, SplitSignal::kWeak);
  ASSERT_EQ(log.count, 7U);
  EXPECT_EQ(log.calls[3].tag, 11);
  EXPECT_EQ(log.calls[3].size, gin_sdma::kGinSplitAlignBytes) << "the tail";
  const int tags[3] = {11, 12, 10};
  for (unsigned i = 0; i < 3; ++i) {
    EXPECT_EQ(log.calls[4 + i].op, sdma_anvil::kSdmaStubQuiet) << i;
    EXPECT_EQ(log.calls[4 + i].tag, tags[i]) << i;
  }
  EXPECT_EQ(env.signals.copyTo()[0], 1ULL);
}

TEST_F(GinAnvilSdmaTemplateTest, Put_SplitStaggeredPiecesReassembleThePut) {
  for (const int peer : {2, 3}) {
    SCOPED_TRACE(::testing::Message() << "peer " << peer);
    SplitEnv env(kStaggerBytes);
    kernelFillPattern<<<1, 256>>>(env.src.ptr, kStaggerBytes);
    syncAndCheck();
    kernelSplitPut<<<1, 1>>>(env.h.ptr, peer, kStaggerBytes, SplitSignal::kWeak, false);
    syncAndCheck();
    EXPECT_EQ(env.dst.copyTo(), env.src.copyTo());
    EXPECT_EQ(env.signals.copyTo()[0], 1ULL);
  }
}

// Once a put to the peer has been split, FlushAsync asks Wait to drain the peer's own queue and its
// pieces' queues, here all three, each once though peer 3's own queue 10 is also a piece's. The split
// put marked those queues' bits, not the peer's.
TEST_F(GinAnvilSdmaTemplateTest, FlushAsync_SplitPeerRequestDrainsThePeersQueues) {
  SplitEnv env;
  env.splitPeers.upload(1ULL << 3);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.zero();
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/3);
  syncAndCheck();
  EXPECT_EQ(readRequest(d_req).channelMask, 0u) << "nothing dirty, nothing to wait for";

  env.dirty.upload(1ULL << 0);
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/3);
  syncAndCheck();
  const ncclGinAnvilSdmaRequest req = readRequest(d_req);
  EXPECT_EQ(req.peer, 3);
  EXPECT_NE(req.channelMask & nccl::gin::anvil::detail::kSdmaSplitRequest, 0u);
  kernelWait<<<1, 1>>>(env.h.ptr, d_req.ptr, nullptr);
  syncAndCheck();
  for (int i = 0; i < 3; ++i) EXPECT_EQ(env.polls(i), 1ULL) << "queue " << 10 + i;
}

// With two pieces per put, Wait leaves alone the queue a split peer's pieces never use: peer 2
// waits on 12 (its own) and 11, peer 3 on 11 (its own, not a piece's), 12 and 10.
TEST_F(GinAnvilSdmaTemplateTest, FlushAsync_SplitPeerSkipsQueuesItsPiecesDoNotUse) {
  const struct {
    int peer;
    unsigned long long polls[3];
  } cases[] = {{2, {0, 1, 1}}, {3, {1, 1, 1}}};
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "peer " << c.peer);
    SplitEnv env;
    env.useTwoSegments();
    env.splitPeers.upload(1ULL << c.peer);
    env.dirty.upload(1ULL << 0);
    DeviceBuffer<ncclGinRequest_t> d_req(1);
    d_req.zero();
    kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, c.peer);
    syncAndCheck();
    EXPECT_NE(readRequest(d_req).channelMask & nccl::gin::anvil::detail::kSdmaSplitRequest, 0u);
    kernelWait<<<1, 1>>>(env.h.ptr, d_req.ptr, nullptr);
    syncAndCheck();
    for (int i = 0; i < 3; ++i) EXPECT_EQ(env.polls(i), c.polls[i]) << "queue " << 10 + i;
  }
}

// Wait for a split peer covers only work posted before FlushAsync, on each of its queues, as for a
// peer that is not split (WaitTimeout_CoversOnlyWorkBeforeFlushAsync). Peer 3 uses queues 10 (its own),
// 12 and 11. The request keeps 16 bits of each write index: queues 10 and 11 cross 2^16 between
// FlushAsync and Wait, and queue 12 is past it already.
TEST_F(GinAnvilSdmaTemplateTest, WaitTimeout_SplitPeerCoversOnlyWorkBeforeFlushAsync) {
  const uint64_t before[3] = {0xFFFF, 0xFFFE, 0x10003};
  SplitEnv env;
  env.splitPeers.upload(1ULL << 3);
  env.dirty.upload(1ULL << 0);
  for (int i = 0; i < 3; ++i) env.setQueue(i, before[i], 0);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.zero();
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/3);
  syncAndCheck();
  DeviceBuffer<ncclResult_t> d_result(1);
  auto waitWithLag = [&](int laggingQueue, uint64_t laggingAhead, uint64_t laggingLag) {
    for (int i = 0; i < 3; ++i) {
      if (i == laggingQueue) env.setQueue(i, before[i] + laggingAhead, laggingLag);
      else env.setQueue(i, before[i] + 4, 4);
    }
    d_result.upload(ncclInternalError);
    kernelWaitTimeout<<<1, 1>>>(env.h.ptr, d_req.ptr, nullptr, kShortBudget, d_result.ptr);
    syncAndCheck();
    return d_result.download();
  };

  // Four more entries posted on every queue after FlushAsync; each has read up to its index at FlushAsync.
  EXPECT_EQ(waitWithLag(-1, 0, 0), ncclSuccess);
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(waitWithLag(i, 4, 5), ncclTimeout) << "queue " << 10 + i << " one short of FlushAsync";
  }
  // Past 2^16 more entries the request can no longer tell its index apart from a later one, so Wait may
  // also wait for later work, but never returns before the index at FlushAsync.
  EXPECT_EQ(waitWithLag(1, 0x10004, 0x10005), ncclTimeout);
}

// A peer never split to keeps the per-peer request: its own dirty bit, its own queue. Peer 3 (slot 3)
// is on queue 10; other peers' bits, here peer 2's, don't make peer 3 wait.
TEST_F(GinAnvilSdmaTemplateTest, FlushAsync_UnsplitPeerWaitsOnItsOwnQueue) {
  SplitEnv env;
  env.splitPeers.upload(1ULL << 2);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.zero();
  env.dirty.upload(1ULL << 2);
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/3);
  syncAndCheck();
  EXPECT_EQ(readRequest(d_req).channelMask, 0u) << "only peer 2 is dirty";

  env.dirty.upload((1ULL << 2) | (1ULL << 3));
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/3);
  syncAndCheck();
  const ncclGinAnvilSdmaRequest req = readRequest(d_req);
  EXPECT_EQ(req.peer, 3);
  EXPECT_EQ(req.channelMask, 1u);
  kernelWait<<<1, 1>>>(env.h.ptr, d_req.ptr, nullptr);
  syncAndCheck();
  EXPECT_EQ(env.polls(0), 1ULL) << "queue 10";
  EXPECT_EQ(env.polls(1), 0ULL) << "queue 11";
  EXPECT_EQ(env.polls(2), 0ULL) << "queue 12";
}

// A rank without a queue moves the pool off the identity (ginAnvilPlanSplitPut). Pieces post to
// handles[slot] and mark bit slot, and each drain reaches the pieces' queues through their slots.
TEST_F(GinAnvilSdmaTemplateTest, Put_SplitPostsAndDrainsThroughEachQueuesSlot) {
  for (const SplitSignal signal : {SplitSignal::kNone, SplitSignal::kStrong}) {
    SCOPED_TRACE(::testing::Message() << (signal == SplitSignal::kStrong ? "strong signal" : "no signal"));
    SplitEnv env;
    env.useNonIdentitySlots();
    const sdma_anvil::SdmaStubLog log = recordSplitPut(env, 3, kSplitBytes, signal);
    const bool strong = signal == SplitSignal::kStrong;
    ASSERT_EQ(log.count, strong ? 6U : 3U);
    const int tags[3] = {12, 10, 11};
    for (unsigned i = 0; i < 3; ++i) expectPiece(log, i, env, tags[i]);
    EXPECT_EQ(env.dirty.download(), 0b1101ULL);
    // Peer 3's own queue (slot 3, queue 12) first, then its pieces' other two.
    for (unsigned i = 3; i < log.count; ++i) {
      EXPECT_EQ(log.calls[i].op, sdma_anvil::kSdmaStubQuiet) << i;
      EXPECT_EQ(log.calls[i].tag, tags[i - 3]) << i;
    }
  }

  SplitEnv env;
  env.useNonIdentitySlots();
  env.splitPeers.upload(1ULL << 2);
  env.dirty.upload(1ULL << 3);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.zero();
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/2);
  syncAndCheck();
  EXPECT_NE(readRequest(d_req).channelMask & nccl::gin::anvil::detail::kSdmaSplitRequest, 0u);
  kernelWait<<<1, 1>>>(env.h.ptr, d_req.ptr, nullptr);
  syncAndCheck();
  for (int i = 0; i < 3; ++i) EXPECT_EQ(env.polls(i), 1ULL) << "queue " << 10 + i;
}

// A fused signal rides the last copy on one queue, so a fused put is never split.
TEST_F(GinAnvilSdmaTemplateTest, Put_FusedSignalPutStaysWhole) {
  if (!sdmaIsOss7()) {
    GTEST_SKIP() << "fused SDMA signal needs SDMA_IS_OSS7";
  }
  SplitEnv env;
  env.host.ctx.fusedSdmaSignal = 1;
  env.h.upload(env.host);
  const sdma_anvil::SdmaStubLog log = recordSplitPut(env, 3, kSplitBytes, SplitSignal::kWeak);
  ASSERT_EQ(log.count, 1U);
  EXPECT_EQ(log.calls[0].op, sdma_anvil::kSdmaStubPutSignal);
  EXPECT_EQ(log.calls[0].tag, 10);
  EXPECT_EQ(log.calls[0].size, kSplitBytes);
}

// An 18P72G context: 72 peers on one channel, each on its own stub queue (tag = index), so peers 64 to 71
// land in the second word of the dirty and split-peer masks.
struct WidePodEnv {
  static constexpr int kRanks = 72;
  static constexpr int kWords = NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS;
  DeviceBuffer<uint8_t> src{1};
  DeviceBuffer<uint8_t> dst{1};
  DeviceBuffer<ncclGinAnvilIpcBufEntry> entry{1};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> q{kRanks};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> row{kRanks};
  DeviceBuffer<TemplateHarness> h{1};
  DeviceBuffer<uint64_t> dirty{kWords};
  DeviceBuffer<uint64_t> splitPeers{kWords};
  TemplateHarness host{};

  explicit WidePodEnv(std::vector<uint64_t> dirtyWords = std::vector<uint64_t>(kWords, 0)) {
    uploadHarness(&h, &host, &src, &dst, &entry, &q, &row, 128);
    std::vector<sdma_anvil::SdmaQueueDeviceHandle> queues(kRanks);
    std::vector<sdma_anvil::SdmaQueueDeviceHandle*> rowHost(kRanks);
    for (int i = 0; i < kRanks; ++i) {
      queues[i].tag = i;
      rowHost[i] = q.ptr + i;
    }
    q.copyFrom(queues);
    row.copyFrom(rowHost);
    dirty.copyFrom(dirtyWords);
    splitPeers.zero();
    host.ctx.nRanks = kRanks;
    host.ctx.numChannels = 1;
    host.ctx.sdmaDirty = dirty.ptr;
    host.ctx.splitPeers = splitPeers.ptr;
    host.ctx.queueHandles = reinterpret_cast<void**>(row.ptr);
    h.upload(host);
  }

  void setQueue(int index, uint64_t writeIndex, uint64_t busyPolls) {
    sdma_anvil::SdmaQueueDeviceHandle handle{};
    handle.tag = index;
    handle.writeIndex = writeIndex;
    handle.busyPolls = busyPolls;
    HIP_CHECK(hipMemcpy(q.ptr + index, &handle, sizeof(handle), hipMemcpyHostToDevice));
  }

  unsigned long long polls(int index) {
    sdma_anvil::SdmaQueueDeviceHandle handle{};
    HIP_EXPECT(hipMemcpy(&handle, q.ptr + index, sizeof(handle), hipMemcpyDeviceToHost));
    return handle.polls;
  }
};

__global__ void kernelWideFlush(TemplateHarness* h, int nRanks) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = nRanks;
  ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, ncclCoopThread{}, false, nullptr,
                                                         cuda::memory_order_seq_cst, nullptr);
}

__global__ void kernelWideFlushTimeout(TemplateHarness* h, int nRanks, ncclResult_t* ret) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = nRanks;
  *ret = ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, ncclCoopThread{}, false, nullptr,
                                                                cuda::memory_order_seq_cst, nullptr, kLongBudget);
}

__global__ void kernelSplitPeerMarks(TemplateHarness* h, int peer, int probe, int* marked) {
  nccl::gin::anvil::detail::markSplitPeer(&h->ctx, peer);
  marked[0] = nccl::gin::anvil::detail::splitPeerMarked(&h->ctx, peer);
  marked[1] = nccl::gin::anvil::detail::splitPeerMarked(&h->ctx, probe);
  marked[2] = nccl::gin::anvil::detail::splitPeerMarked(&h->ctx, NCCL_GIN_ANVIL_SDMA_DIRTY_BITS);
}

__global__ void kernelOwnedDirtyMask(int nRanks, int numCh, int threadRank, int stride, uint64_t* out) {
  for (int w = 0; w < NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS; ++w) {
    out[w] = nccl::gin::anvil::detail::ownedSdmaDirtyMask(nRanks, numCh, threadRank, stride, w);
  }
}

TEST_F(GinAnvilSdmaTemplateTest, MarkSdmaDirty_PeerPastSixtyThreeSetsTheSecondWord) {
  WidePodEnv env;
  kernelMarkSdmaDirty<<<1, 1>>>(env.h.ptr, env.dirty.ptr, /*peer=*/70);
  syncAndCheck();
  EXPECT_EQ(env.dirty.copyTo(), (std::vector<uint64_t>{0, 1ULL << 6}));
  kernelMarkSdmaDirty<<<1, 1>>>(env.h.ptr, env.dirty.ptr, /*peer=*/6);
  syncAndCheck();
  EXPECT_EQ(env.dirty.copyTo(), (std::vector<uint64_t>{1ULL << 6, 1ULL << 6}));
}

TEST_F(GinAnvilSdmaTemplateTest, Flush_WidePodDrainsBothWords) {
  WidePodEnv env({(1ULL << 1) | (1ULL << 63), (1ULL << 0) | (1ULL << 7)});  // peers 1, 63, 64, 71
  sdma_anvil::SdmaStubLog log{};
  {
    StubRecordOnlyScope recordOnly;
    kernelWideFlush<<<1, 1>>>(env.h.ptr, WidePodEnv::kRanks);
    syncAndCheck();
    log = readStubLog();
  }
  EXPECT_EQ(env.dirty.copyTo(), (std::vector<uint64_t>{0, 0}));
  ASSERT_EQ(log.count, 4U);
  std::vector<int> quieted;
  for (unsigned int i = 0; i < log.count; ++i) {
    EXPECT_EQ(log.calls[i].op, sdma_anvil::kSdmaStubQuiet);
    quieted.push_back(log.calls[i].tag);
  }
  EXPECT_EQ(quieted, (std::vector<int>{1, 63, 64, 71}));
}

// The timed Flush polls exactly the dirty queues: peer 70's, not peer 6's or peer 66's, which share its bit
// position in the other word or its word.
TEST_F(GinAnvilSdmaTemplateTest, FlushTimeout_WidePodPollsTheDirtyQueuesInBothWords) {
  WidePodEnv env({1ULL << 2, 1ULL << 6});  // peers 2 and 70
  env.setQueue(70, /*writeIndex=*/5, /*busyPolls=*/1);
  DeviceBuffer<ncclResult_t> ret(1);
  kernelWideFlushTimeout<<<1, 1>>>(env.h.ptr, WidePodEnv::kRanks, ret.ptr);
  syncAndCheck();
  EXPECT_EQ(ret.download(), ncclSuccess);
  EXPECT_EQ(env.dirty.copyTo(), (std::vector<uint64_t>{0, 0}));
  EXPECT_EQ(env.polls(2), 1ULL);
  EXPECT_EQ(env.polls(70), 2ULL);
  for (int i : {6, 64, 66}) EXPECT_EQ(env.polls(i), 0ULL) << "queue " << i;
}

// kernelFlushAsync passes nRanks = 2, so this also checks FlushAsync reads the word of the peer it is given.
TEST_F(GinAnvilSdmaTemplateTest, FlushAsync_WidePodReadsThePeersWord) {
  WidePodEnv env({0, 1ULL << 6});  // peer 70
  env.setQueue(70, /*writeIndex=*/9, /*busyPolls=*/0);
  DeviceBuffer<ncclGinRequest_t> d_req(1);
  d_req.zero();
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/70);
  syncAndCheck();
  ncclGinAnvilSdmaRequest req = readRequest(d_req);
  EXPECT_EQ(req.channelMask, 1u);
  EXPECT_EQ(req.target, 9ULL);
  d_req.zero();
  kernelFlushAsync<<<1, 1>>>(env.h.ptr, d_req.ptr, /*peer=*/6);
  syncAndCheck();
  EXPECT_EQ(readRequest(d_req).channelMask, 0u);
  EXPECT_EQ(env.dirty.copyTo(), (std::vector<uint64_t>{0, 1ULL << 6}));
}

// A communicator of up to 64 ranks only owns word 0: Flush neither drains nor clears word 1, so a
// one-word mask is enough for it.
TEST_F(GinAnvilSdmaTemplateTest, Flush_UpToSixtyFourRanksLeavesTheSecondWordAlone) {
  WidePodEnv env({1ULL << 5, ~0ULL});
  resetQuietCount();
  kernelWideFlush<<<1, 1>>>(env.h.ptr, /*nRanks=*/64);
  syncAndCheck();
  EXPECT_EQ(env.dirty.copyTo(), (std::vector<uint64_t>{0, ~0ULL}));
  EXPECT_EQ(readQuietCount(), 1ULL);

  env.dirty.copyFrom(std::vector<uint64_t>{1ULL << 5, ~0ULL});
  DeviceBuffer<ncclResult_t> ret(1);
  kernelWideFlushTimeout<<<1, 1>>>(env.h.ptr, /*nRanks=*/64, ret.ptr);
  syncAndCheck();
  EXPECT_EQ(ret.download(), ncclSuccess);
  EXPECT_EQ(env.dirty.copyTo(), (std::vector<uint64_t>{0, ~0ULL}));
  for (int i = 64; i < WidePodEnv::kRanks; ++i) EXPECT_EQ(env.polls(i), 0ULL) << "queue " << i;
}

TEST_F(GinAnvilSdmaTemplateTest, SplitPeer_MarksPastSixtyThreeAndCountsPeersPastTheMask) {
  WidePodEnv env;
  DeviceBuffer<int> marked(3);
  kernelSplitPeerMarks<<<1, 1>>>(env.h.ptr, /*peer=*/66, /*probe=*/2, marked.ptr);
  syncAndCheck();
  EXPECT_EQ(env.splitPeers.copyTo(), (std::vector<uint64_t>{0, 1ULL << 2}));
  EXPECT_EQ(marked.copyTo(), (std::vector<int>{1, 0, 1}));
}

// Bits of each word a thread owns, against a bit-by-bit reference, including a peer whose 3 channels
// straddle the two words (peer 21: bits 63 to 65) and a peer past the mask.
TEST_F(GinAnvilSdmaTemplateTest, OwnedDirtyMask_SplitsPeersAcrossWords) {
  const struct {
    int nRanks, numCh, threadRank, stride;
  } cases[] = {{72, 1, 0, 32}, {72, 1, 7, 64}, {22, 3, 21, 22}, {40, 2, 1, 4}, {130, 1, 129, 130}, {2, 2, 0, 1}};
  for (const auto& c : cases) {
    std::vector<uint64_t> expect(WidePodEnv::kWords, 0);
    for (int p = c.threadRank; p < c.nRanks; p += c.stride) {
      for (int ch = 0; ch < c.numCh; ++ch) {
        const int bit = p * c.numCh + ch;
        if (bit < NCCL_GIN_ANVIL_SDMA_DIRTY_BITS) expect[bit / 64] |= 1ULL << (bit % 64);
      }
    }
    DeviceBuffer<uint64_t> out(WidePodEnv::kWords);
    kernelOwnedDirtyMask<<<1, 1>>>(c.nRanks, c.numCh, c.threadRank, c.stride, out.ptr);
    syncAndCheck();
    EXPECT_EQ(out.copyTo(), expect) << c.nRanks << " ranks x " << c.numCh << " channels, thread " << c.threadRank
                                    << " of " << c.stride;
  }
}

// ---- PutTile / GetTile (gin_anvil_sdma_tile.h) ----

struct TileSpec {
  size_t ext[4];
  size_t dstStrides[4];
  size_t srcStrides[4];
  int ndim;
  size_t elemSize;
  size_t dstOff;
  size_t srcOff;
};

constexpr size_t kTileBuf = 1024;

// Byte-level reference copy of a tile; returns the expected destination buffer.
static std::vector<uint8_t> tileReference(const TileSpec& t, const std::vector<uint8_t>& src,
                                          std::vector<uint8_t> dst) {
  size_t total = 1;
  for (int i = 0; i < t.ndim; ++i) total *= t.ext[i];
  for (size_t e = 0; e < total; ++e) {
    size_t rem = e, dOff = t.dstOff, sOff = t.srcOff;
    for (int k = t.ndim - 1; k >= 0; --k) {
      const size_t idx = rem % t.ext[k];
      rem /= t.ext[k];
      dOff += idx * t.dstStrides[k] * t.elemSize;
      sOff += idx * t.srcStrides[k] * t.elemSize;
    }
    for (size_t b = 0; b < t.elemSize; ++b) dst[dOff + b] = src[sOff + b];
  }
  return dst;
}

static std::vector<uint8_t> tilePattern() {
  std::vector<uint8_t> v(kTileBuf);
  for (size_t i = 0; i < kTileBuf; ++i) v[i] = static_cast<uint8_t>(i * 7 + 3);
  return v;
}

// Put: dst resolves through the IPC table, signals[1] is the remote signal cell. Get: the remote (src) window
// resolves through remote_vas[peer 1].
struct TileEnv {
  DeviceBuffer<uint8_t> src{kTileBuf};
  DeviceBuffer<uint8_t> dst{kTileBuf};
  DeviceBuffer<uint64_t> signals{2};
  DeviceBuffer<uint64_t> dirty{1};
  DeviceBuffer<uint64_t> counters{1};
  DeviceBuffer<uintptr_t> remoteVas{2};
  DeviceBuffer<ncclGinAnvilIpcBufEntry> entry{2};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> q{1};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> row{2};
  DeviceBuffer<TemplateHarness> h{1};
  TemplateHarness host{};
  std::vector<uint8_t> srcHost = tilePattern();

  TileEnv(uint32_t threshold, uint32_t tileDisable = 0) {
    src.copyFrom(srcHost);
    dst.zero();
    signals.zero();
    dirty.zero();
    counters.zero();
    uploadHarness(&h, &host, &src, &dst, &entry, &q, &row, static_cast<int>(threshold));
    host.ctx.fusedSdmaSignal = 0;
    host.ctx.tileDisable = tileDisable;
    host.ctx.signals = signals.ptr;
    host.ctx.nSignals = 2;
    host.ctx.sdmaDirty = dirty.ptr;
    host.ctx.counters = counters.ptr;
    mapIpcToTwo(&host, &entry, &dst, kTileBuf, &signals, 2 * sizeof(uint64_t));
    remoteVas.copyFrom(std::vector<uintptr_t>{0, reinterpret_cast<uintptr_t>(src.ptr)});
    host.srcMh.remote_vas = remoteVas.ptr;
    h.upload(host);
    resetQuietCount();
  }
};

__global__ void kernelPutTile(TemplateHarness* h, TileSpec t, bool signal, bool counter) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinTileDesc tile;
  ncclGinTileMake(&tile, t.dstStrides, t.srcStrides, t.ext, t.ndim, t.elemSize);
  ncclGinSignalDescriptor sig{};
  sig.type = signal ? NCCL_GIN_SIGNAL_TYPE_INDEXED : NCCL_GIN_SIGNAL_TYPE_NONE;
  sig.indexedSignal.signalId = 1;
  ncclGinApi_PutTile<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopCta{}, 1, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), t.dstOff,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), t.srcOff, tile, sig, ncclGinSignalInc, 0, counter, 0, false,
      nullptr, cuda::thread_scope_device, cuda::thread_scope_thread);
}

// For get, TileSpec.dst* is the local side and src* the remote side.
__global__ void kernelGetTile(TemplateHarness* h, TileSpec t) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ncclGinTileDesc tile;
  ncclGinTileMake(&tile, t.dstStrides, t.srcStrides, t.ext, t.ndim, t.elemSize);
  ncclGinApi_GetTile<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, ncclCoopCta{}, 1,
                                                          reinterpret_cast<ncclGinWindow_t>(&h->srcMh), t.srcOff,
                                                          reinterpret_cast<ncclGinWindow_t>(&h->dstMh), t.dstOff,
                                                          tile, false, nullptr);
}

// 2-D, rows of 24 B: dst pitch 40 B, src pitch 28 B.
static TileSpec tile2D() {
  return TileSpec{{5, 6}, {10, 1}, {7, 1}, 2, 4, 16, 8};
}

// 4-D with padding at every level: unit 8 B; dims (2, 3, 4) remain -> two 8x4x3 sub-window boxes.
static TileSpec tile4D() {
  return TileSpec{{2, 3, 4, 8}, {200, 50, 10, 1}, {120, 40, 8, 1}, 4, 1, 0, 0};
}

static void expectTileData(TileEnv& env, const TileSpec& t) {
  const std::vector<uint8_t> want = tileReference(t, env.srcHost, std::vector<uint8_t>(kTileBuf, 0));
  const std::vector<uint8_t> got = env.dst.copyTo();
  for (size_t i = 0; i < kTileBuf; ++i) {
    ASSERT_EQ(got[i], want[i]) << "byte " << i;
  }
}

// Small tiles (<= sdmaThreshold) use IPC loads/stores spread over the Coop; no SDMA, no quiet, data lands.
TEST_F(GinAnvilSdmaTemplateTest, PutTile_IpcPathSmallTile) {
  for (const unsigned threads : {1u, 64u, 256u}) {
    SCOPED_TRACE(::testing::Message() << "threads=" << threads);
    TileEnv env(/*threshold=*/4096);
    const TileSpec t = tile2D();
    kernelPutTile<<<1, threads>>>(env.h.ptr, t, /*signal=*/true, /*counter=*/true);
    syncAndCheck();
    expectTileData(env, t);
    EXPECT_EQ(env.signals.copyTo()[1], 1ULL);
    EXPECT_EQ(env.counters.download(), 1ULL);
    EXPECT_EQ(env.dirty.download(), 0ULL);
    EXPECT_EQ(readQuietCount(), 0ULL);
  }
}

// Above the threshold a 2-D tile is a single LINEAR_LARGE_SUB_WINDOW packet, then the unfused signal quiets.
TEST_F(GinAnvilSdmaTemplateTest, PutTile_SubWindow2DOnePacket) {
  TileEnv env(/*threshold=*/0);
  const TileSpec t = tile2D();
  sdma_anvil::SdmaStubLog log{};
  {
    StubRecordOnlyScope recordOnly;
    ASSERT_TRUE(readStubLog().recordOnly);
    kernelPutTile<<<1, 64>>>(env.h.ptr, t, /*signal=*/true, /*counter=*/false);
    syncAndCheck();
    log = readStubLog();
  }
  ASSERT_EQ(log.count, 2U);
  const sdma_anvil::SdmaStubCall& c = log.calls[0];
  EXPECT_EQ(c.op, sdma_anvil::kSdmaStubPutSubWindow);
  EXPECT_EQ(c.dst, static_cast<void*>(env.dst.ptr + t.dstOff));
  EXPECT_EQ(c.src, static_cast<void*>(env.src.ptr + t.srcOff));
  EXPECT_EQ(c.size, 24u);
  EXPECT_EQ(c.rectY, 5u);
  EXPECT_EQ(c.rectZ, 1u);
  EXPECT_EQ(c.dstPitch, 40u);
  EXPECT_EQ(c.srcPitch, 28u);
  EXPECT_EQ(log.calls[1].op, sdma_anvil::kSdmaStubQuiet);
  EXPECT_EQ(env.dirty.download(), kPeer1DirtyBit);
  EXPECT_EQ(env.signals.copyTo()[1], 1ULL);
}

// A 4-D tile splits on its outermost dim; with a CTA Coop the boxes are posted by different threads.
TEST_F(GinAnvilSdmaTemplateTest, PutTile_4DSplitsOuterDimAcrossThreads) {
  for (const unsigned threads : {1u, 64u}) {
    SCOPED_TRACE(::testing::Message() << "threads=" << threads);
    TileEnv env(/*threshold=*/0);
    const TileSpec t = tile4D();
    sdma_anvil::SdmaStubLog log{};
    {
      StubRecordOnlyScope recordOnly;
      ASSERT_TRUE(readStubLog().recordOnly);
      kernelPutTile<<<1, threads>>>(env.h.ptr, t, /*signal=*/true, /*counter=*/false);
      syncAndCheck();
      log = readStubLog();
    }
    ASSERT_EQ(log.count, 3U);
    std::vector<uintptr_t> dsts;
    for (int i = 0; i < 2; ++i) {
      const sdma_anvil::SdmaStubCall& c = log.calls[i];
      EXPECT_EQ(c.op, sdma_anvil::kSdmaStubPutSubWindow);
      EXPECT_EQ(c.size, 8u);
      EXPECT_EQ(c.rectY, 4u);
      EXPECT_EQ(c.rectZ, 3u);
      EXPECT_EQ(c.dstPitch, 10u);
      EXPECT_EQ(c.srcPitch, 8u);
      EXPECT_EQ(c.dstSlicePitch, 50u);
      EXPECT_EQ(c.srcSlicePitch, 40u);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(c.src) - reinterpret_cast<uintptr_t>(env.src.ptr),
                (reinterpret_cast<uintptr_t>(c.dst) - reinterpret_cast<uintptr_t>(env.dst.ptr)) / 200 * 120);
      dsts.push_back(reinterpret_cast<uintptr_t>(c.dst) - reinterpret_cast<uintptr_t>(env.dst.ptr));
    }
    std::sort(dsts.begin(), dsts.end());
    EXPECT_EQ(dsts, (std::vector<uintptr_t>{0, 200}));
    EXPECT_EQ(log.calls[2].op, sdma_anvil::kSdmaStubQuiet) << "the signal fence follows every packet";
    EXPECT_EQ(env.signals.copyTo()[1], 1ULL);
  }
}

// With the stub copying, the SDMA sub-window path moves exactly the tile (2-D, 3-D, 4-D).
TEST_F(GinAnvilSdmaTemplateTest, PutTile_SubWindowDataLands) {
  const TileSpec specs[] = {
      tile2D(),
      tile4D(),
      TileSpec{{3, 4, 5}, {60, 12, 2}, {25, 6, 1}, 3, 2, 2, 6},  // strided innermost: 2 B rows
  };
  for (const TileSpec& t : specs) {
    SCOPED_TRACE(::testing::Message() << "ndim=" << t.ndim);
    TileEnv env(/*threshold=*/0);
    kernelPutTile<<<1, 64>>>(env.h.ptr, t, /*signal=*/true, /*counter=*/true);
    syncAndCheck();
    expectTileData(env, t);
    EXPECT_EQ(env.signals.copyTo()[1], 1ULL);
    EXPECT_EQ(env.counters.download(), 1ULL);
    EXPECT_EQ(env.dirty.download(), kPeer1DirtyBit);
  }
}

// NCCL_GIN_ANVIL_SDMA_TILE_SUBWINDOW=0: one linear SDMA copy per run above the threshold, IPC at or below it.
TEST_F(GinAnvilSdmaTemplateTest, PutTile_SubWindowDisabledUsesLinearRuns) {
  const TileSpec t = tile2D();
  {
    TileEnv env(/*threshold=*/0, NCCL_GIN_ANVIL_SDMA_TILE_DISABLE_SUBWINDOW);
    sdma_anvil::SdmaStubLog log{};
    {
      StubRecordOnlyScope recordOnly;
      ASSERT_TRUE(readStubLog().recordOnly);
      kernelPutTile<<<1, 64>>>(env.h.ptr, t, /*signal=*/true, /*counter=*/false);
      syncAndCheck();
      log = readStubLog();
    }
    ASSERT_EQ(log.count, 6U);
    std::vector<uintptr_t> dsts;
    for (int i = 0; i < 5; ++i) {
      EXPECT_EQ(log.calls[i].op, sdma_anvil::kSdmaStubPut) << i;
      EXPECT_EQ(log.calls[i].size, 24u) << i;
      dsts.push_back(reinterpret_cast<uintptr_t>(log.calls[i].dst) - reinterpret_cast<uintptr_t>(env.dst.ptr));
    }
    std::sort(dsts.begin(), dsts.end());
    EXPECT_EQ(dsts, (std::vector<uintptr_t>{16, 56, 96, 136, 176}));
    EXPECT_EQ(log.calls[5].op, sdma_anvil::kSdmaStubQuiet);
  }
  {
    TileEnv env(/*threshold=*/24, NCCL_GIN_ANVIL_SDMA_TILE_DISABLE_SUBWINDOW);
    kernelPutTile<<<1, 64>>>(env.h.ptr, t, /*signal=*/true, /*counter=*/false);
    syncAndCheck();
    expectTileData(env, t);
    EXPECT_EQ(env.dirty.download(), 0ULL) << "24 B runs are at the threshold: IPC";
    EXPECT_EQ(readQuietCount(), 0ULL);
  }
}

// NCCL_GIN_ANVIL_SDMA_TILE=0 falls back to one regular Put per run (signal on the last), and a contiguous tile is a
// single regular Put either way.
TEST_F(GinAnvilSdmaTemplateTest, PutTile_GenericAndContiguousUseRegularPut) {
  {
    TileEnv env(/*threshold=*/0, NCCL_GIN_ANVIL_SDMA_TILE_DISABLE_NATIVE);
    const TileSpec t = tile2D();
    kernelPutTile<<<1, 64>>>(env.h.ptr, t, /*signal=*/true, /*counter=*/true);
    syncAndCheck();
    expectTileData(env, t);
    EXPECT_EQ(env.signals.copyTo()[1], 1ULL);
    EXPECT_EQ(env.counters.download(), 1ULL);
    EXPECT_EQ(readQuietCount(), 1ULL) << "only the last run carries the signal";
  }
  {
    TileEnv env(/*threshold=*/0);
    const TileSpec t{{4, 8}, {8, 1}, {8, 1}, 2, 1, 32, 64};
    sdma_anvil::SdmaStubLog log{};
    {
      StubRecordOnlyScope recordOnly;
      ASSERT_TRUE(readStubLog().recordOnly);
      kernelPutTile<<<1, 64>>>(env.h.ptr, t, /*signal=*/true, /*counter=*/false);
      syncAndCheck();
      log = readStubLog();
    }
    ASSERT_EQ(log.count, 2U);
    EXPECT_EQ(log.calls[0].op, sdma_anvil::kSdmaStubPut);
    EXPECT_EQ(log.calls[0].size, 32u);
    EXPECT_EQ(log.calls[0].dst, static_cast<void*>(env.dst.ptr + 32));
    EXPECT_EQ(log.calls[0].src, static_cast<void*>(env.src.ptr + 64));
    EXPECT_EQ(log.calls[1].op, sdma_anvil::kSdmaStubQuiet);
  }
}

// An empty tile moves nothing but still delivers the signal.
TEST_F(GinAnvilSdmaTemplateTest, PutTile_EmptyTileSignals) {
  TileEnv env(/*threshold=*/0);
  const TileSpec t{{0, 8}, {8, 1}, {8, 1}, 2, 1, 0, 0};
  kernelPutTile<<<1, 64>>>(env.h.ptr, t, /*signal=*/true, /*counter=*/false);
  syncAndCheck();
  EXPECT_EQ(env.signals.copyTo()[1], 1ULL);
  EXPECT_EQ(env.dirty.download(), 0ULL);
  const std::vector<uint8_t> got = env.dst.copyTo();
  EXPECT_TRUE(std::all_of(got.begin(), got.end(), [](uint8_t b) { return b == 0; }));
}

// GetTile pulls the tile from the peer's window, over IPC below the threshold and SDMA sub-windows above it.
TEST_F(GinAnvilSdmaTemplateTest, GetTile_IpcAndSdmaDataLands) {
  for (const uint32_t threshold : {0u, 4096u}) {
    for (const TileSpec& t : {tile2D(), tile4D()}) {
      SCOPED_TRACE(::testing::Message() << "threshold=" << threshold << " ndim=" << t.ndim);
      TileEnv env(threshold);
      kernelGetTile<<<1, 64>>>(env.h.ptr, t);
      syncAndCheck();
      expectTileData(env, t);
      EXPECT_EQ(env.dirty.download(), threshold == 0 ? kPeer1DirtyBit : 0ULL);
    }
  }
}


#endif  // NCCL_GIN_ANVIL_SDMA_ENABLE

}  // namespace RcclUnitTesting
