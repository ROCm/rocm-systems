/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Suites C–E: device IPC flat copy, detail helpers, and template IPC paths.

#include "DeviceTestBase.hpp"

#include "nccl_device/coop.h"
#include "nccl_device/gin/gin_device_host_common.h"
#include "nccl_device/gin/gin_device_common.h"
#include "nccl_device/gin/anvil_sdma/gin_anvil_ipc_copy.h"
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma_device_host_common.h"

#if NCCL_GIN_ANVIL_SDMA_ENABLE
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma.h"
#endif

#include <cstring>
#include <string>
#include <vector>

namespace RcclUnitTesting
{

class GinAnvilIpcDeviceTest : public DeviceTestBase {};

// ---------------------------------------------------------------------------
// Suite C: ipcPut / ipcPutScalar / ipcPutRemainder
// ---------------------------------------------------------------------------

__global__ void kernelIpcPutRoundtrip(uint8_t* dst, const uint8_t* src, int nbytes) {
  nccl::gin::anvil::ipcPut(dst, src, static_cast<size_t>(nbytes));
}

// Not zero: ipcPut's remainder holders start at zero, so a stray remainder store past the end shows.
constexpr uint8_t kIpcDstFill = 0xAB;

TEST_F(GinAnvilIpcDeviceTest, IpcPut_RoundtripSizes) {
  constexpr int kMax = 24;
  std::vector<uint8_t> pattern(kMax);
  for (int i = 0; i < kMax; ++i) pattern[static_cast<size_t>(i)] = static_cast<uint8_t>(0xA0 + i);

  DeviceBuffer<uint8_t> d_src(kMax);
  DeviceBuffer<uint8_t> d_dst(kMax);
  d_src.copyFrom(pattern);

  for (int n : {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24}) {
    HIP_CHECK(hipMemset(d_dst.ptr, kIpcDstFill, kMax));
    kernelIpcPutRoundtrip<<<1, 1>>>(d_dst.ptr, d_src.ptr, n);
    syncAndCheck();
    auto got = d_dst.copyTo();
    for (int i = 0; i < n; ++i) {
      EXPECT_EQ(got[static_cast<size_t>(i)], pattern[static_cast<size_t>(i)]) << "n=" << n << " i=" << i;
    }
    for (int i = n; i < kMax; ++i) {
      EXPECT_EQ(got[static_cast<size_t>(i)], kIpcDstFill) << "tail n=" << n;
    }
  }
}

__global__ void kernelIpcPutLanes(uint8_t* dst, const uint8_t* src, int nbytes, int nLanes) {
  if (static_cast<int>(threadIdx.x) < nLanes) {
    nccl::gin::anvil::ipcPutLanes(dst, src, static_cast<size_t>(nbytes), static_cast<int>(threadIdx.x), nLanes);
  }
}

namespace {

constexpr int kIpcGuard = 32;
constexpr int kIpcMax = 1024 + 37;
constexpr int kIpcBuf = kIpcGuard + 16 + kIpcMax + kIpcGuard;

std::vector<uint8_t> ipcPattern() {
  std::vector<uint8_t> pattern(kIpcBuf);
  for (int i = 0; i < kIpcBuf; ++i) pattern[static_cast<size_t>(i)] = static_cast<uint8_t>(i * 131 + (i >> 8) * 7 + 1);
  return pattern;
}

// The n bytes at dstOff are the source's at srcOff; every other byte, the guards included, is still the fill.
void expectIpcCopy(const std::vector<uint8_t>& got, const std::vector<uint8_t>& pattern, int n, int srcOff, int dstOff,
                   int lanes) {
  int bad = 0;
  for (int i = 0; i < kIpcBuf && bad < 4; ++i) {
    const int j = i - kIpcGuard - dstOff;
    const uint8_t expect = (j >= 0 && j < n) ? pattern[static_cast<size_t>(kIpcGuard + srcOff + j)] : kIpcDstFill;
    if (got[static_cast<size_t>(i)] != expect) {
      ++bad;
      ADD_FAILURE() << "n=" << n << " srcOff=" << srcOff << " dstOff=" << dstOff << " lanes=" << lanes << " byte " << j;
    }
  }
}

const std::vector<int> kIpcSizes = {1,   8,   15,  16,  17,  24,  31,  40,  61,  64,  77,  91,  99,  112,
                                    120, 127, 128, 129, 136, 143, 144, 255, 256, 300, 1024, kIpcMax};

}  // namespace

TEST_F(GinAnvilIpcDeviceTest, IpcPut_LoopRemaindersAndMisalignment) {
  const std::vector<uint8_t> pattern = ipcPattern();
  DeviceBuffer<uint8_t> d_src(kIpcBuf);
  DeviceBuffer<uint8_t> d_dst(kIpcBuf);
  d_src.copyFrom(pattern);

  for (int n : kIpcSizes) {
    for (int srcOff : {0, 1, 4, 8, 13}) {
      for (int dstOff : {0, 3, 8}) {
        HIP_CHECK(hipMemset(d_dst.ptr, kIpcDstFill, kIpcBuf));
        kernelIpcPutRoundtrip<<<1, 1>>>(d_dst.ptr + kIpcGuard + dstOff, d_src.ptr + kIpcGuard + srcOff, n);
        syncAndCheck();
        expectIpcCopy(d_dst.copyTo(), pattern, n, srcOff, dstOff, 1);
      }
    }
  }
}

// Lane counts that split the chunks unevenly, leave lanes idle, or run past one 32-lane wave.
TEST_F(GinAnvilIpcDeviceTest, IpcPutLanes_LaneCounts) {
  const std::vector<uint8_t> pattern = ipcPattern();
  DeviceBuffer<uint8_t> d_src(kIpcBuf);
  DeviceBuffer<uint8_t> d_dst(kIpcBuf);
  d_src.copyFrom(pattern);

  for (int lanes : {2, 3, 7, 16, 64}) {
    for (int n : kIpcSizes) {
      for (int srcOff : {0, 13}) {
        for (int dstOff : {0, 3}) {
          HIP_CHECK(hipMemset(d_dst.ptr, kIpcDstFill, kIpcBuf));
          kernelIpcPutLanes<<<1, 64>>>(d_dst.ptr + kIpcGuard + dstOff, d_src.ptr + kIpcGuard + srcOff, n, lanes);
          syncAndCheck();
          expectIpcCopy(d_dst.copyTo(), pattern, n, srcOff, dstOff, lanes);
        }
      }
    }
  }
}

__global__ void kernelIpcPutScalar(uint8_t* dst, uint64_t val, int nbytes) {
  nccl::gin::anvil::ipcPutScalar(dst, &val, static_cast<size_t>(nbytes));
}

TEST_F(GinAnvilIpcDeviceTest, IpcPutScalar_Sizes) {
  constexpr uint64_t kVal = 0x0123456789ABCDEFULL;
  DeviceBuffer<uint8_t> d_dst(8);
  for (int n = 1; n <= 8; ++n) {
    d_dst.zero();
    kernelIpcPutScalar<<<1, 1>>>(d_dst.ptr, kVal, n);
    syncAndCheck();
    auto got = d_dst.copyTo();
    for (int i = 0; i < n; ++i) {
      uint8_t expect = static_cast<uint8_t>((kVal >> (8 * i)) & 0xFF);
      EXPECT_EQ(got[static_cast<size_t>(i)], expect) << "n=" << n << " byte=" << i;
    }
  }
}

__global__ void kernelIpcAtomicAdd(uint64_t* dst, uint64_t addend) {
  nccl::gin::anvil::detail::ipcFlatAtomicAddSys64(dst, addend);
}

TEST_F(GinAnvilIpcDeviceTest, IpcFlatAtomicAddSys64) {
  DeviceBuffer<uint64_t> d_val(1);
  uint64_t zero = 0;
  d_val.copyFrom(&zero, 1);
  kernelIpcAtomicAdd<<<1, 1>>>(d_val.ptr, 7ULL);
  syncAndCheck();
  EXPECT_EQ(d_val.download(), 7ULL);
  kernelIpcAtomicAdd<<<1, 1>>>(d_val.ptr, 5ULL);
  syncAndCheck();
  EXPECT_EQ(d_val.download(), 12ULL);
}

// ---------------------------------------------------------------------------
// Suite D: detail helpers (included via gin_anvil_sdma.h when enabled)
// ---------------------------------------------------------------------------

#if NCCL_GIN_ANVIL_SDMA_ENABLE

using nccl::gin::anvil::detail::anvilCtxValid;
using nccl::gin::anvil::detail::effectiveChannel;
using nccl::gin::anvil::detail::markSdmaDirty;
using nccl::gin::anvil::detail::remoteSignalAddr;
using nccl::utility::loadConst;
using nccl::gin::anvil::detail::useSdmaFusedSignal;
using nccl::gin::anvil::detail::fenceBeforeSignal;

__global__ void kernelDetailHelpers(const ncclGinAnvilSdmaGPUContext* ctx, int blockId,
                                    int* effChOut, bool* fusedOut, uint64_t* dirtyOut) {
  if (threadIdx.x != 0) return;
  ncclGinAnvilSdmaGPUContext* mut =
      const_cast<ncclGinAnvilSdmaGPUContext*>(ctx);
  effChOut[0] = effectiveChannel(mut, blockId);
  fusedOut[0] = useSdmaFusedSignal(mut, true, true, false, ncclGinSignalInc);
  markSdmaDirty(mut, 1, mut->numChannels, effChOut[0]);
  if (mut->sdmaDirty) {
    dirtyOut[0] = __scoped_atomic_load_n(mut->sdmaDirty, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
}

TEST_F(GinAnvilIpcDeviceTest, DetailHelpers_ChannelAndDirty) {
  ncclGinAnvilSdmaGPUContext hostCtx{};
  hostCtx.layoutMagic = NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC;
  hostCtx.numChannels = 4;
  hostCtx.sdmaChannel = 0;
  hostCtx.sdmaChannelStride = 1;
  hostCtx.fusedSdmaSignal = 1;
  hostCtx.signals = reinterpret_cast<uint64_t*>(0x1);  // non-null for fused predicate
  hostCtx.signal_remote_addrs = reinterpret_cast<uintptr_t*>(0x1);

  DeviceBuffer<uint64_t> d_dirty(1);
  d_dirty.zero();
  hostCtx.sdmaDirty = d_dirty.ptr;

  DeviceBuffer<ncclGinAnvilSdmaGPUContext> d_ctx(1);
  d_ctx.upload(hostCtx);

  DeviceBuffer<int> d_eff(1);
  DeviceBuffer<bool> d_fused(1);
  DeviceBuffer<uint64_t> d_dirtyRead(1);
  d_eff.zero();
  d_fused.zero();
  d_dirtyRead.zero();

  // blockId=2, single-warp block (<<<1,1>>> => nWarpsPerBlock clamped to 1, warpId 0)
  // => slot = 2*1 + 0 = 2, effChannel = (baseCh + stride*slot) % numCh.
  kernelDetailHelpers<<<1, 1>>>(d_ctx.ptr, 2, d_eff.ptr, d_fused.ptr, d_dirtyRead.ptr);
  syncAndCheck();

  EXPECT_EQ(d_eff.download(), 2);  // (0 + 1*2) % 4 == 2
  hipDeviceProp_t prop{};
  ASSERT_EQ(hipSuccess, hipGetDeviceProperties(&prop, 0));
  // useSdmaFusedSignal is true only where SDMA_IS_OSS7 is set (gfx1250, including gfx1250-strict).
  const bool oss7 = (std::strstr(prop.gcnArchName, "gfx1250") != nullptr);
  EXPECT_EQ(d_fused.download(), oss7);
  EXPECT_NE(d_dirtyRead.download(), 0ULL);

  // stride 0 → always channel 0
  hostCtx.sdmaChannelStride = 0;
  d_ctx.upload(hostCtx);
  kernelDetailHelpers<<<1, 1>>>(d_ctx.ptr, 999, d_eff.ptr, d_fused.ptr, d_dirtyRead.ptr);
  syncAndCheck();
  EXPECT_EQ(d_eff.download(), 0);

  // null dirty guard
  hostCtx.sdmaDirty = nullptr;
  d_ctx.upload(hostCtx);
  kernelDetailHelpers<<<1, 1>>>(d_ctx.ptr, 0, d_eff.ptr, d_fused.ptr, d_dirtyRead.ptr);
  syncAndCheck();
}

__global__ void kernelAnvilCtxValid(bool* outValid, bool* outSignalNonNull) {
  if (threadIdx.x != 0) return;
  outValid[0] = anvilCtxValid(nullptr);

  ncclGinAnvilSdmaGPUContext bad{};
  bad.layoutMagic = 0;
  outValid[1] = anvilCtxValid(&bad);

  ncclGinAnvilSdmaGPUContext good{};
  good.layoutMagic = NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC;
  outValid[2] = anvilCtxValid(&good);

  outSignalNonNull[0] = !anvilCtxValid(nullptr);
  outSignalNonNull[1] = (loadConst(&good.signals) == nullptr);

  good.signals = nullptr;
  outSignalNonNull[2] = (loadConst(&good.signals) == nullptr);

  uint64_t sigs[2] = {0, 0};
  good.signals = sigs;
  outSignalNonNull[3] = (loadConst(&good.signals) + 1 == sigs + 1);

  outSignalNonNull[4] = (remoteSignalAddr(&good, 0, 0) == nullptr);
}

TEST_F(GinAnvilIpcDeviceTest, AnvilCtxValid_AndSignalPtr) {
  DeviceBuffer<bool> d_valid(3);
  DeviceBuffer<bool> d_sig(5);
  d_valid.zero();
  d_sig.zero();
  kernelAnvilCtxValid<<<1, 1>>>(d_valid.ptr, d_sig.ptr);
  syncAndCheck();
  auto valid = d_valid.copyTo();
  auto sig = d_sig.copyTo();
  EXPECT_FALSE(valid[0]);
  EXPECT_FALSE(valid[1]);
  EXPECT_TRUE(valid[2]);
  for (bool b : sig) EXPECT_TRUE(b);
  EXPECT_TRUE(sig[4]);  // remoteSignalAddr null
}

__global__ void kernelFencePaths(bool sdmaPath) {
  if (threadIdx.x != 0) return;
  fenceBeforeSignal(sdmaPath, nullptr);
}

TEST_F(GinAnvilIpcDeviceTest, FenceBeforeSignal_CompilesAllPaths) {
  for (bool sdma : {false, true}) {
    kernelFencePaths<<<1, 1>>>(sdma);
    syncAndCheck();
  }
}

// ---------------------------------------------------------------------------
// Suite E: template IPC-only Put / Flush (no real SDMA queue)
// ---------------------------------------------------------------------------

struct PutHarness {
  ncclGinAnvilSdmaGPUContext ctx;
  ncclGinAnvilSdmaMemHandle dstMh;
  ncclGinAnvilSdmaMemHandle srcMh;
};

__global__ void kernelPutIpcSmall(PutHarness* h, uint8_t* src, uint8_t* dst, int nbytes) {
  if (threadIdx.x != 0) return;
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ginCtx.rank = 0;

  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_NONE;

  ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, ncclCoopThread{}, 1, true, reinterpret_cast<ncclGinWindow_t>(&h->dstMh), 0,
      reinterpret_cast<ncclGinWindow_t>(&h->srcMh), 0, static_cast<size_t>(nbytes), sig,
      ncclGinSignalInc, 0, false, 0, false, nullptr, cuda::thread_scope_system,
      cuda::thread_scope_system);
}

TEST_F(GinAnvilIpcDeviceTest, Put_IpcSmallMessage) {
  constexpr int kBytes = 32;
  std::vector<uint8_t> srcPat(kBytes);
  for (int i = 0; i < kBytes; ++i) srcPat[static_cast<size_t>(i)] = static_cast<uint8_t>(i);

  DeviceBuffer<uint8_t> d_src(static_cast<size_t>(kBytes));
  DeviceBuffer<uint8_t> d_dst(static_cast<size_t>(kBytes));
  d_src.copyFrom(srcPat);
  d_dst.zero();

  PutHarness host{};
  host.ctx.layoutMagic = NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC;
  host.ctx.sdmaThreshold = 128;
  host.ctx.numChannels = 1;
  host.ctx.queueHandles = nullptr;  // forces IPC for large; small uses IPC anyway

  // Peer 1's copy of the dst window is the local dst buffer.
  DeviceBuffer<uintptr_t> d_remoteVas(2);
  d_remoteVas.copyFrom(std::vector<uintptr_t>{0, reinterpret_cast<uintptr_t>(d_dst.ptr)});
  host.dstMh.remote_vas = d_remoteVas.ptr;

  host.dstMh.baseAddr = reinterpret_cast<uintptr_t>(d_dst.ptr);
  host.srcMh.baseAddr = reinterpret_cast<uintptr_t>(d_src.ptr);

  DeviceBuffer<PutHarness> d_h(1);
  d_h.upload(host);

  kernelPutIpcSmall<<<1, 1>>>(d_h.ptr, d_src.ptr, d_dst.ptr, kBytes);
  syncAndCheck();

  auto got = d_dst.copyTo();
  for (int i = 0; i < kBytes; ++i) {
    EXPECT_EQ(got[static_cast<size_t>(i)], srcPat[static_cast<size_t>(i)]);
  }
}

// A user's coop: a whole CTA whose ranks go round its waves, so ranks 0, 1, 2... are in different waves.
struct StripedCta {
  __device__ static int waves() { return static_cast<int>(blockDim.x) / WARP_SIZE; }
  __device__ int thread_rank() const {
    return static_cast<int>(threadIdx.x) % WARP_SIZE * waves() + static_cast<int>(threadIdx.x) / WARP_SIZE;
  }
  __device__ int size() const { return blockDim.x; }
  __device__ int num_threads() const { return blockDim.x; }
  __device__ void sync() { __syncthreads(); }
};

template <typename Coop>
__device__ Coop makeCoop() {
  return Coop{};
}
template <>
__device__ ncclCoopAny makeCoop<ncclCoopAny>() {
  return ncclCoopAny{ncclCoopCta{}};
}

// The generic put's sequence: every thread offers the coop put, then thread 0 puts if it was declined.
// The put signals indexed signal 0 (SignalInc) and, with withCounter, bumps counter 0.
template <typename Coop>
__global__ void kernelPutCoop(PutHarness* h, int nbytes, bool withCounter, int* doneOut) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  ginCtx.rank = 0;
  ncclGinSignalDescriptor sig{};
  sig.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  sig.indexedSignal.signalId = 0;
  auto dstWin = reinterpret_cast<ncclGinWindow_t>(&h->dstMh);
  auto srcWin = reinterpret_cast<ncclGinWindow_t>(&h->srcMh);
  const bool done = ncclGinApi_PutCoop<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
      ginCtx, makeCoop<Coop>(), 1, dstWin, 0, srcWin, 0, static_cast<size_t>(nbytes), sig, ncclGinSignalInc, 0,
      withCounter, 0, cuda::thread_scope_system, cuda::thread_scope_thread);
  __syncthreads();
  if (threadIdx.x == 0) {
    doneOut[0] = done;
    if (!done) {
      ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(
          ginCtx, ncclCoopThread{}, 1, true, dstWin, 0, srcWin, 0, static_cast<size_t>(nbytes), sig,
          ncclGinSignalInc, 0, withCounter, 0, false, nullptr, cuda::thread_scope_system, cuda::thread_scope_thread);
    }
  }
}

namespace {

// Rank 0's put to peer 1, whose dst window, signal cell and (with a queue) SDMA queue are local.
struct CoopPutRig {
  static constexpr int kMax = 1000, kTail = 32;
  static constexpr int kQueueTag = 42;
  std::vector<uint8_t> srcPat;
  DeviceBuffer<uint8_t> src{kMax};
  DeviceBuffer<uint8_t> dst{kMax + kTail};
  DeviceBuffer<int> done{1};
  DeviceBuffer<uint64_t> signals{1};
  DeviceBuffer<uint64_t> counters{1};
  DeviceBuffer<uintptr_t> remoteVas{2};
  DeviceBuffer<uintptr_t> sigAddrs{2};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle> queue{1};
  DeviceBuffer<sdma_anvil::SdmaQueueDeviceHandle*> queueRow{2};
  DeviceBuffer<PutHarness> h{1};

  CoopPutRig(uint32_t threshold, bool withQueue) : srcPat(kMax) {
    for (int i = 0; i < kMax; ++i) srcPat[static_cast<size_t>(i)] = static_cast<uint8_t>(i * 7 + 3);
    src.copyFrom(srcPat);
    signals.zero();
    counters.zero();
    sdma_anvil::SdmaQueueDeviceHandle stub{};
    stub.tag = kQueueTag;
    queue.upload(stub);
    queueRow.copyFrom(std::vector<sdma_anvil::SdmaQueueDeviceHandle*>{queue.ptr, queue.ptr});
    remoteVas.copyFrom(std::vector<uintptr_t>{0, reinterpret_cast<uintptr_t>(dst.ptr)});
    sigAddrs.copyFrom(std::vector<uintptr_t>{0, reinterpret_cast<uintptr_t>(signals.ptr)});
    PutHarness host{};
    host.ctx.layoutMagic = NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC;
    host.ctx.sdmaThreshold = threshold;
    host.ctx.numChannels = 1;
    host.ctx.nRanks = 2;
    host.ctx.rank = 0;
    host.ctx.queueHandles = withQueue ? reinterpret_cast<void**>(queueRow.ptr) : nullptr;
    host.ctx.counters = counters.ptr;
    host.ctx.signal_remote_addrs = sigAddrs.ptr;
    host.dstMh.remote_vas = remoteVas.ptr;
    host.dstMh.baseAddr = reinterpret_cast<uintptr_t>(dst.ptr);
    host.srcMh.baseAddr = reinterpret_cast<uintptr_t>(src.ptr);
    h.upload(host);
  }

  // A put of n bytes from a 64-thread CTA (or one thread); returns whether PutCoop made it.
  int put(bool cta, int n, bool withCounter) {
    return cta ? putFrom<ncclCoopCta>(64, n, withCounter) : putFrom<ncclCoopThread>(1, n, withCounter);
  }

  template <typename Coop>
  int putFrom(int threads, int n, bool withCounter) {
    HIP_EXPECT(hipMemset(dst.ptr, kIpcDstFill, kMax + kTail));
    done.zero();
    kernelPutCoop<Coop><<<1, threads>>>(h.ptr, n, withCounter, done.ptr);
    HIP_EXPECT(hipGetLastError());
    HIP_EXPECT(hipDeviceSynchronize());
    return done.download();
  }

  // The first `landed` bytes of dst are the payload's; the rest is still the fill.
  void expectDst(int landed, const std::string& what) {
    auto got = dst.copyTo();
    for (int i = 0; i < kMax + kTail; ++i) {
      const uint8_t expect = i < landed ? srcPat[static_cast<size_t>(i)] : kIpcDstFill;
      if (got[static_cast<size_t>(i)] != expect) {
        ADD_FAILURE() << what << " byte " << i;
        break;
      }
    }
  }
};

// While alive, the stub queue logs its calls instead of copying.
class SdmaStubRecordOnly {
public:
  SdmaStubRecordOnly() { set(true); }
  ~SdmaStubRecordOnly() { set(false); }
  SdmaStubRecordOnly(const SdmaStubRecordOnly&) = delete;
  SdmaStubRecordOnly& operator=(const SdmaStubRecordOnly&) = delete;

  static sdma_anvil::SdmaStubLog log() {
    sdma_anvil::SdmaStubLog out{};
    HIP_EXPECT(hipMemcpyFromSymbol(&out, HIP_SYMBOL(sdma_anvil::g_sdmaStubLog), sizeof(out)));
    return out;
  }

private:
  static void set(bool on) {
    sdma_anvil::SdmaStubLog empty{};
    empty.recordOnly = on;
    HIP_EXPECT(hipMemcpyToSymbol(HIP_SYMBOL(sdma_anvil::g_sdmaStubLog), &empty, sizeof(empty)));
  }
};

}  // namespace

// At, below and above the threshold, with no SDMA queue: a CTA makes a put of more than 128 B; a smaller
// put, or one thread, declines it to Put. Either way the payload lands, the bytes after it stay untouched,
// and each put adds one to the signal (and the counter).
TEST_F(GinAnvilIpcDeviceTest, Put_Coop) {
  CoopPutRig rig(/*threshold=*/128, /*withQueue=*/false);
  uint64_t puts = 0, counted = 0;
  for (bool cta : {true, false}) {
    for (int n : {0, 1, 17, 100, 128, 129, CoopPutRig::kMax}) {
      for (bool withCounter : {false, true}) {
        const std::string what = std::string(cta ? "cta" : "thread") + " n=" + std::to_string(n);
        const int done = rig.put(cta, n, withCounter);
        ++puts;
        counted += withCounter;
        EXPECT_EQ(done, cta && n > 128 ? 1 : 0) << what;  // 128 B and less: one thread
        EXPECT_EQ(rig.signals.download(), puts) << what;
        EXPECT_EQ(rig.counters.download(), counted) << what;
        rig.expectDst(n, what);
      }
    }
  }
}

// With a queue to the peer, a CTA makes every put of more than 128 B (Put the 64 B one): up to the SDMA
// threshold with loads and stores, above it as an SDMA copy from thread 0, which the stub logs and does not
// make. Each adds one to the signal and the counter.
TEST_F(GinAnvilIpcDeviceTest, Put_CoopWithQueue) {
  for (uint32_t threshold : {16u, 128u, 256u}) {
    CoopPutRig rig(threshold, /*withQueue=*/true);
    uint64_t puts = 0;
    for (int n : {64, 129, 256, 257, CoopPutRig::kMax}) {
      const std::string what = "threshold=" + std::to_string(threshold) + " n=" + std::to_string(n);
      const bool ipc = n <= static_cast<int>(threshold);
      SdmaStubRecordOnly recordOnly;
      const int done = rig.put(/*cta=*/true, n, /*withCounter=*/true);
      const sdma_anvil::SdmaStubLog log = SdmaStubRecordOnly::log();
      ++puts;
      EXPECT_EQ(done, n > 128 ? 1 : 0) << what;
      EXPECT_EQ(rig.signals.download(), puts) << what;
      EXPECT_EQ(rig.counters.download(), puts) << what;
      rig.expectDst(ipc ? n : 0, what);
      if (ipc) {
        EXPECT_EQ(log.count, 0u) << what;
        continue;
      }
      ASSERT_GE(log.count, 1u) << what;
      EXPECT_EQ(log.calls[0].op, sdma_anvil::kSdmaStubPut) << what;
      EXPECT_EQ(log.calls[0].dst, static_cast<void*>(rig.dst.ptr)) << what;
      EXPECT_EQ(log.calls[0].src, static_cast<void*>(rig.src.ptr)) << what;
      EXPECT_EQ(log.calls[0].size, static_cast<size_t>(n)) << what;
      EXPECT_EQ(log.calls[0].tag, CoopPutRig::kQueueTag) << what;
    }
  }
}

// As Put, a put whose dst window has no copy on the peer copies nothing but still signals and counts.
TEST_F(GinAnvilIpcDeviceTest, Put_CoopUnmappedDst) {
  for (bool withQueue : {false, true}) {
    CoopPutRig rig(/*threshold=*/128, withQueue);
    rig.remoteVas.copyFrom(std::vector<uintptr_t>{0, 0});
    uint64_t puts = 0;
    for (int n : {64, 129, CoopPutRig::kMax}) {
      const std::string what = std::string(withQueue ? "queue" : "no queue") + " n=" + std::to_string(n);
      SdmaStubRecordOnly recordOnly;
      EXPECT_EQ(rig.put(/*cta=*/true, n, /*withCounter=*/true), n > 128 ? 1 : 0) << what;
      ++puts;
      EXPECT_EQ(rig.signals.download(), puts) << what;
      EXPECT_EQ(rig.counters.download(), puts) << what;
      EXPECT_EQ(SdmaStubRecordOnly::log().count, 0u) << what;
      rig.expectDst(0, what);
    }
  }
}

// A coop whose first ranks may span waves is declined, so Put copies from thread 0 alone: rank 0's fence
// before the signal would not wait for another wave's stores. ncclCoopAny can hold such a coop.
TEST_F(GinAnvilIpcDeviceTest, Put_CoopOfUnknownRankOrderIsDeclined) {
  constexpr int kThreads = 256, n = CoopPutRig::kMax;
  CoopPutRig rig(/*threshold=*/4096, /*withQueue=*/true);
  EXPECT_EQ(rig.putFrom<ncclCoopCta>(kThreads, n, /*withCounter=*/true), 1);  // as a control
  rig.expectDst(n, "cta");
  EXPECT_EQ(rig.putFrom<StripedCta>(kThreads, n, /*withCounter=*/true), 0);
  rig.expectDst(n, "striped");
  EXPECT_EQ(rig.putFrom<ncclCoopAny>(kThreads, n, /*withCounter=*/true), 0);
  rig.expectDst(n, "any");
  EXPECT_EQ(rig.signals.download(), 3ULL);
  EXPECT_EQ(rig.counters.download(), 3ULL);
}

// Each copying rank records its wave; rank 0 records the lane count.
template <typename Coop>
__device__ void recordPutCoopLanes(Coop coop, int* nLanesOut, int* waveOut) {
  const int rank = coop.thread_rank();
  const int nLanes = nccl::gin::anvil::detail::putCoopLanes(coop);
  if (rank == 0) nLanesOut[0] = nLanes;
  if (rank < nLanes) waveOut[rank] = static_cast<int>(threadIdx.x) / warpSize;
}

// The coop is built here: ncclCoopWarp's width (WARP_SIZE) differs between the host and the device pass.
enum PutCoopKind { kCoopCta, kCoopWarp, kCoopTile4, kCoopLanes4, kCoopWarpSpan2 };
__global__ void kernelPutCoopLanes(int kind, int* nLanesOut, int* waveOut) {
  const int t = static_cast<int>(threadIdx.x);
  switch (kind) {
    case kCoopCta: recordPutCoopLanes(ncclCoopCta{}, nLanesOut, waveOut); break;
    case kCoopWarp:
      if (t < warpSize) recordPutCoopLanes(ncclCoopWarp{}, nLanesOut, waveOut);
      break;
    case kCoopTile4:
      if (t < 4) recordPutCoopLanes(ncclCoopTile<4>{}, nLanesOut, waveOut);
      break;
    case kCoopLanes4:  // lanes 4 to 7 of warp 1
      if (t >= warpSize + 4 && t < warpSize + 8) recordPutCoopLanes(ncclCoopLanes(0xF0), nLanesOut, waveOut);
      break;
    case kCoopWarpSpan2:  // warps 2 and 3
      if (t >= 2 * warpSize && t < 4 * warpSize) recordPutCoopLanes(ncclCoopWarpSpan(2, 2, 0), nLanesOut, waveOut);
      break;
  }
}

// The copying lanes must be rank 0's wave: rank 0's fence before the signal waits only for its own
// wave's stores. A 256-thread CTA, a warp, a 4-lane tile, 4 lanes of warp 1 and a warp span from warp 2.
TEST_F(GinAnvilIpcDeviceTest, PutCoopLanes_AreRankZerosWave) {
  hipDeviceProp_t prop{};
  ASSERT_EQ(hipSuccess, hipGetDeviceProperties(&prop, 0));
  const int warp = prop.warpSize;
  constexpr int kThreads = 256;
  DeviceBuffer<int> d_nLanes(1);
  DeviceBuffer<int> d_wave(kThreads);
  const struct {
    PutCoopKind kind;
    const char* what;
    int lanes, wave;
  } cases[] = {{kCoopCta, "cta", warp, 0},
               {kCoopWarp, "warp", warp, 0},
               {kCoopTile4, "tile4", 4, 0},
               {kCoopLanes4, "lanes4", 4, 1},
               {kCoopWarpSpan2, "warpspan", warp, 2}};
  for (const auto& c : cases) {
    d_nLanes.zero();
    HIP_CHECK(hipMemset(d_wave.ptr, 0xFF, kThreads * sizeof(int)));
    kernelPutCoopLanes<<<1, kThreads>>>(c.kind, d_nLanes.ptr, d_wave.ptr);
    syncAndCheck();
    EXPECT_EQ(d_nLanes.download(), c.lanes) << c.what;
    auto wave = d_wave.copyTo();
    for (int r = 0; r < c.lanes; ++r) EXPECT_EQ(wave[static_cast<size_t>(r)], c.wave) << c.what << " rank " << r;
  }
}

__global__ void kernelFlushDirty(PutHarness* h, uint64_t* dirty) {
  ncclGinCtx ginCtx{};
  ginCtx.handle = &h->ctx;
  ginCtx.nRanks = 2;
  h->ctx.sdmaDirty = dirty;
  h->ctx.queueHandles = nullptr;
  ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ginCtx, ncclCoopThread{}, false, nullptr,
                                                         cuda::memory_order_seq_cst, nullptr);
}

TEST_F(GinAnvilIpcDeviceTest, Flush_InvalidAndDirtyPaths) {
  PutHarness host{};
  host.ctx.layoutMagic = 0;  // invalid
  DeviceBuffer<PutHarness> d_h(1);
  d_h.upload(host);

  ncclGinCtx ginCtx{};
  ginCtx.handle = &host.ctx;
  // Invalid ctx flush runs threadfence only — compile-time coverage via kernel:
  kernelFlushDirty<<<1, 1>>>(d_h.ptr, nullptr);
  syncAndCheck();

  host.ctx.layoutMagic = NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC;
  host.ctx.numChannels = 1;
  DeviceBuffer<uint64_t> d_dirty(1);
  uint64_t dirtyVal = 1ULL;
  d_dirty.copyFrom(&dirtyVal, 1);
  d_h.upload(host);
  kernelFlushDirty<<<1, 32>>>(d_h.ptr, d_dirty.ptr);
  syncAndCheck();
  EXPECT_EQ(d_dirty.download(), 0ULL);
}

#endif  // NCCL_GIN_ANVIL_SDMA_ENABLE

}  // namespace RcclUnitTesting
