/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// GIN side of the Flow credit scaling (NCCL 2.32.6, "Flow: scale credits across FIFO depths"); the LSA side is
// FlowCreditTests.cpp. ncclGinFlowConn is run on one GPU against a fake GIN backend: the dispatch is narrowed to
// the GDAKI slot, whose put/signal/flush/signal-pointer leaves are replaced below by a loopback that copies the
// payload, applies the signal add to a local array and logs every operation. Credits count in a common
// ncclFlowFifoSlots-step window whatever the FIFO depth (nSlices) of the protocol using the connection state.

#ifdef __CLANG_RDC__
#error "GinFlowCreditTests.cpp must stay non-RDC: its macro overrides would ODR-merge with other TUs"
#endif

// Compile only the GDAKI slot; skip gin_device_api.h since its real header is CUDA-only.
#undef NCCL_GIN_PROXY_ENABLE
#define NCCL_GIN_PROXY_ENABLE 0
#undef NCCL_GIN_GDAKI_ENABLE
#define NCCL_GIN_GDAKI_ENABLE 1
#undef NCCL_GIN_GPI_ENABLE
#define NCCL_GIN_GPI_ENABLE 0
#undef NCCL_GIN_EFA_GDA_ENABLE
#define NCCL_GIN_EFA_GDA_ENABLE 0
#undef NCCL_GIN_ROCSHMEM_GDA_ENABLE
#define NCCL_GIN_ROCSHMEM_GDA_ENABLE 0
#undef NCCL_GIN_ANVIL_SDMA_ENABLE
#define NCCL_GIN_ANVIL_SDMA_ENABLE 0
#define _NCCL_GIN_DEVICE_API_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "DeviceTestBase.hpp"

#include "nccl_device/coop.h"
#include "nccl_device/gin/gin_device_common.h"
#include "nccl_device/gin/gin_device_host_common.h"

namespace RcclUnitTesting
{
namespace
{

constexpr int kMaxSignals = 32;
constexpr int kMaxOps     = 128;
constexpr int kMaxSlices  = 32;

struct FakeGinOp {
  int      peer;
  uint32_t signalId; // ~0u for a put without signal
  uint64_t value;
  uint64_t bytes;
  uint64_t dstOff;
  uint64_t srcOff;
};

// ctx.handle of the fake backend; signals are indexed like ncclGinSignal_t.
struct FakeGin {
  uint64_t  signals[kMaxSignals];
  FakeGinOp ops[kMaxOps];
  uint32_t  nOps;
};

struct FakePutStub {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop, int peer, bool hasWins, ncclGinWindow_t dstWin,
                                      size_t dstOff, ncclGinWindow_t srcWin, size_t srcOff, size_t bytes,
                                      ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool, ncclGinCounter_t, bool, ncclGinDescriptorSmem*,
                                      cuda::thread_scope, cuda::thread_scope,
                                      uint32_t optFlags = ncclGinOptFlagsDefault) {
    (void)optFlags;
    FakeGin* fake = static_cast<FakeGin*>(ctx.handle);
    if (hasWins) {
      char* dst = static_cast<char*>(dstWin) + dstOff;
      char const* src = static_cast<char const*>(srcWin) + srcOff;
      for (size_t i = 0; i < bytes; i++) dst[i] = src[i];
    }
    bool const indexed = signal.type == NCCL_GIN_SIGNAL_TYPE_INDEXED;
    uint64_t const value = signalOp == ncclGinSignalAdd ? signalOpArg : 1;
    if (indexed) fake->signals[signal.indexedSignal.signalId] += value;
    uint32_t const n = fake->nOps++;
    if (n < kMaxOps) {
      fake->ops[n] = {peer, indexed ? signal.indexedSignal.signalId : ~0u, indexed ? value : 0, hasWins ? bytes : 0,
                      dstOff, srcOff};
    }
  }
};

struct FakeSignalPtrStub {
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx ctx, ncclGinSignal_t signalId) {
    return {static_cast<FakeGin*>(ctx.handle)->signals + signalId, 0};
  }
};

struct FakeFlushStub {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx, Coop, bool, ncclGinDescriptorSmem*, cuda::memory_order,
                                      uint32_t*) {}
};

} // namespace
} // namespace RcclUnitTesting

// Must precede gin__funcs.h so put(), signal(), waitSignal() and flush() instantiate them.
template <>
struct ncclGinApi_Put<NCCL_NET_DEVICE_GIN_GDAKI> : RcclUnitTesting::FakePutStub {};
template <>
struct ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_GDAKI> : RcclUnitTesting::FakeSignalPtrStub {};
template <>
struct ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_GDAKI> : RcclUnitTesting::FakeFlushStub {};

#include "nccl_device/impl/core__funcs.h"
#include "nccl_device/impl/gin_flow__funcs.h"

namespace RcclUnitTesting
{
namespace
{

constexpr unsigned kMask = 1u << NCCL_NET_DEVICE_GIN_GDAKI;
static_assert(NCCL_GIN_BACKEND_MASK_ALL == kMask, "this TU must compile exactly the GDAKI slot");

// Literal copy of ncclFlowFifoSlots (spelled ncclFlowCreditSlots before the NCCL 2.32.6 rename).
constexpr int kFifoSlots = 8;
constexpr int kSlices[]  = {1, 2, 4, 8};

constexpr size_t kStepSize    = 64;
constexpr size_t kFifoBytes   = kFifoSlots * kStepSize;
constexpr size_t kRecvOffset  = kFifoBytes;
constexpr size_t kStateOffset = 2 * kFifoBytes;
constexpr size_t kBackingSize = kStateOffset + sizeof(ncclFlowConnState);

constexpr int            kRank        = 2;
constexpr int            kNRanks      = 4;
constexpr int            kPeer        = 3;
constexpr ncclGinSignal_t kSignal0     = 5;
constexpr size_t         kSignalIndex = 3;
constexpr ncclGinSignal_t kRecvSignal = kSignal0 + 2 * kSignalIndex + ncclFlowTypeRecv;
constexpr ncclGinSignal_t kSendSignal = kSignal0 + 2 * kSignalIndex + ncclFlowTypeSend;

constexpr ncclFlowProtocol kSimple = ncclFlowProtocolSimple;
constexpr ncclFlowProtocol kLL     = ncclFlowProtocolLL;

struct Env {
  ncclDevComm                   comm;
  ncclSymPtr<char>              sendFifo;
  ncclSymPtr<char>              recvFifo;
  ncclSymPtr<ncclFlowConnState> state;
  FakeGin*                      fake;
  char*                         base;

  template <ncclFlowProtocol P>
  __device__ ncclGinFlowConn<kMask, P> make(int nSlices, int type, bool recvPost) const
  {
    return ncclGinFlowConn<kMask, P>(comm, /*contextId=*/0, ncclTeamWorld(comm), kPeer, recvFifo, sendFifo, state,
                                     kSignal0, kSignalIndex, nSlices, kStepSize, type, /*waitRole=*/true, recvPost);
  }

  __device__ uint64_t readSignal(ncclGinSignal_t id) const { return *(volatile uint64_t*)&fake->signals[id]; }
};

struct GrantResult {
  int      granted;
  uint64_t signal;
};

struct PumpResult {
  int      overruns;
  int      badData;
  uint64_t sendStep;
  uint64_t recvStep;
  uint32_t sendLlStep;
  uint32_t recvLlStep;
  uint32_t sendOff[kMaxSlices];
  uint32_t recvOff[kMaxSlices];
};

__device__ char pattern(int k, size_t i) { return (char)(k * 7 + i * 3 + 1); }

// A receiver of the previous protocol grants credit; a sender of the next protocol then counts how many slices
// it may use before running out of credit (waitSend gives up on the pre-set abort flag).
template <ncclFlowProtocol Prev, ncclFlowProtocol Next>
__global__ void kernelGrants(Env env, int prevSlices, int nextSlices, GrantResult* out)
{
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  {
    auto recv = env.make<Prev>(prevSlices, ncclFlowTypeRecv, /*recvPost=*/true);
    recv.close();
  }
  auto send = env.make<Next>(nextSlices, ncclFlowTypeSend, /*recvPost=*/false);
  int n = 0;
  for (int i = 0; i < 2 * kFifoSlots; i++) {
    send.waitSend();
    if (env.readSignal(send.localSignal) < send.step) break;
    n++;
  }
  out->granted = n;
  out->signal  = env.readSignal(send.localSignal);
  send.close();
}

template <ncclFlowProtocol P>
__global__ void kernelResume(Env env, int nSlices)
{
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  auto recv = env.make<P>(nSlices, ncclFlowTypeRecv, /*recvPost=*/true);
  recv.close();
}

// Consumes slices without data and records the credit published to the peer after each one.
template <ncclFlowProtocol P>
__global__ void kernelBatch(Env env, int nSlices, int nConsumed, uint64_t* trace)
{
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  auto recv = env.make<P>(nSlices, ncclFlowTypeRecv, /*recvPost=*/true);
  for (int k = 0; k < nConsumed; k++) {
    recv.advanceStep();
    recv.postRecv();
    trace[k] = env.readSignal(recv.peerSignal);
  }
  recv.close();
}

// One sender and one receiver on the same state: every slice is sent, checked where the put landed, consumed
// and credited back.
template <ncclFlowProtocol P>
__global__ void kernelPump(Env env, int nSlices, int count, PumpResult* out)
{
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  auto recv = env.make<P>(nSlices, ncclFlowTypeRecv, /*recvPost=*/true);
  auto send = env.make<P>(nSlices, ncclFlowTypeSend, /*recvPost=*/false);
  size_t const sliceBytes = kStepSize * (kFifoSlots / nSlices);
  for (int k = 0; k < count; k++) {
    char* sp = static_cast<char*>(send.waitSend());
    if (env.readSignal(send.localSignal) < send.step) out->overruns++;
    out->sendOff[k] = (uint32_t)(sp - env.base);
    for (size_t i = 0; i < sliceBytes; i++) sp[i] = pattern(k, i);
    send.postSend(sliceBytes);
    FakeGinOp const& op = env.fake->ops[env.fake->nOps - 1];
    for (size_t i = 0; i < sliceBytes; i++) {
      if (env.base[op.dstOff + i] != pattern(k, i)) out->badData++;
    }
    if constexpr (P == ncclFlowProtocolSimple) {
      out->recvOff[k] = (uint32_t)(static_cast<char*>(recv.waitRecv()) - env.base);
    } else {
      recv.advanceStep();
    }
    recv.postRecv();
  }
  out->sendStep   = send.step;
  out->recvStep   = recv.step;
  out->sendLlStep = send.llStep;
  out->recvLlStep = recv.llStep;
  send.close();
  recv.close();
}

uint64_t alignUp(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

class GinFlowCreditTest : public DeviceTestBase
{
protected:
  DeviceBuffer<char>                backing{kBackingSize};
  DeviceBuffer<int>                 peerDelta4G{1};
  DeviceBuffer<ncclWindow_vidmem>   win{1};
  DeviceBuffer<uint32_t>            abortFlag{1};
  DeviceBuffer<FakeGin>             fake{1};
  DeviceBuffer<GrantResult>         grant{1};
  DeviceBuffer<PumpResult>          pumped{1};
  DeviceBuffer<uint64_t>            trace{kMaxSlices};
  ncclDevComm                       comm{};

  void SetUp() override
  {
    DeviceTestBase::SetUp();
    peerDelta4G.zero();
    abortFlag.upload(1);
    ncclWindow_vidmem hostWin{};
    hostWin.lsaFlatBase                = backing.ptr;
    hostWin.lsaPeerDelta4G             = peerDelta4G.ptr;
    hostWin.ginOffset4K                = 0;
    hostWin.ginWinsDefaultBackend[0]   = backing.ptr;
    hostWin.numSegments                = 1;
    win.copyFrom(&hostWin, 1);
    comm.rank                  = kRank;
    comm.nRanks                = kNRanks;
    comm.abortFlag             = abortFlag.ptr;
    comm.ginConnectionCount    = 1;
    comm.ginConnectionStride   = 1;
    comm.backendIndex          = 0;
    comm.ginNetDeviceTypes[0]  = NCCL_NET_DEVICE_GIN_GDAKI;
    comm.ginHandles[0]         = fake.ptr;
    comm.ginSignalCount        = kMaxSignals;
    reset();
  }

  void reset()
  {
    backing.zero();
    fake.zero();
    grant.zero();
    pumped.zero();
    trace.zero();
  }

  Env env() const
  {
    Env e{};
    e.comm     = comm;
    e.sendFifo = ncclSymPtr<char>(win.ptr, 0);
    e.recvFifo = ncclSymPtr<char>(win.ptr, kRecvOffset);
    e.state    = ncclSymPtr<ncclFlowConnState>(win.ptr, kStateOffset);
    e.fake     = fake.ptr;
    e.base     = backing.ptr;
    return e;
  }

  ncclFlowConnState readState() const
  {
    ncclFlowConnState s;
    HIP_EXPECT(hipMemcpy(&s, backing.ptr + kStateOffset, sizeof(s), hipMemcpyDeviceToHost));
    return s;
  }

  void writeState(ncclFlowConnState const& s)
  {
    HIP_CHECK(hipMemcpy(backing.ptr + kStateOffset, &s, sizeof(s), hipMemcpyHostToDevice));
  }

  template <ncclFlowProtocol Prev, ncclFlowProtocol Next>
  GrantResult runGrants(int prevSlices, int nextSlices)
  {
    kernelGrants<Prev, Next><<<1, 1>>>(env(), prevSlices, nextSlices, grant.ptr);
    syncAndCheck();
    return grant.download();
  }

  // A previous-protocol receiver grants kFifoSlots steps whatever its depth; the next protocol may use
  // kFifoSlots / sliceSteps = its own nSlices of them.
  template <ncclFlowProtocol Prev, ncclFlowProtocol Next>
  void expectGrantSweep()
  {
    for (int prev : kSlices) {
      for (int next : kSlices) {
        SCOPED_TRACE(::testing::Message() << "prev nSlices " << prev << ", next nSlices " << next);
        reset();
        GrantResult r = runGrants<Prev, Next>(prev, next);
        if (HasFatalFailure()) return;
        EXPECT_EQ(r.granted, next);
        EXPECT_EQ(r.signal, (uint64_t)kFifoSlots);
        FakeGin f = fake.download();
        EXPECT_EQ(f.nOps, 1u) << "one credit post from the receiver constructor";
        EXPECT_EQ(f.ops[0].signalId, kSendSignal);
        EXPECT_EQ(f.ops[0].peer, kPeer);
        EXPECT_EQ(f.ops[0].bytes, 0u);
      }
    }
  }

  // A receiver resuming at savedStep aligns up to its slice boundary; credit is republished when that skipped
  // steps, even below the batch size, and left alone otherwise.
  template <ncclFlowProtocol P>
  void expectResumeSweep()
  {
    for (int n : kSlices) {
      uint64_t const sliceSteps = kFifoSlots / n;
      for (uint64_t saved = 0; saved < 2 * kFifoSlots; saved++) {
        SCOPED_TRACE(::testing::Message() << "nSlices " << n << ", saved step " << saved);
        reset();
        ncclFlowConnState s{};
        s.step[ncclFlowTypeRecv]        = saved;
        s.signalValue[ncclFlowTypeRecv] = saved + kFifoSlots;
        writeState(s);
        FakeGin f{};
        f.signals[kSendSignal] = saved + kFifoSlots;
        fake.upload(f);

        kernelResume<P><<<1, 1>>>(env(), n);
        syncAndCheck();
        if (HasFatalFailure()) return;

        uint64_t const aligned = alignUp(saved, sliceSteps);
        uint64_t const credit  = aligned + kFifoSlots;
        s = readState();
        EXPECT_EQ(s.step[ncclFlowTypeRecv], aligned);
        EXPECT_EQ(s.signalValue[ncclFlowTypeRecv], credit);
        EXPECT_EQ(s.llStep[ncclFlowTypeRecv], 0u);
        f = fake.download();
        EXPECT_EQ(f.signals[kSendSignal], credit);
        EXPECT_EQ(f.nOps, aligned == saved ? 0u : 1u);
      }
    }
  }

  // Credit is returned once half of the FIFO, and at least one slice, has been consumed.
  template <ncclFlowProtocol P>
  void expectBatchSweep()
  {
    for (int n : kSlices) {
      int const sliceSteps = kFifoSlots / n;
      int const batch      = std::max(kFifoSlots / 2, sliceSteps);
      int const consumed   = 3 * n;
      SCOPED_TRACE(::testing::Message() << "nSlices " << n);
      reset();
      kernelBatch<P><<<1, 1>>>(env(), n, consumed, trace.ptr);
      syncAndCheck();
      if (HasFatalFailure()) return;

      std::vector<uint64_t> got = trace.copyTo();
      uint64_t published        = kFifoSlots;
      for (int k = 0; k < consumed; k++) {
        uint64_t const value = (uint64_t)(k + 1) * sliceSteps + kFifoSlots;
        if (value - published >= (uint64_t)batch) published = value;
        EXPECT_EQ(got[k], published) << "after consuming slice " << k + 1;
      }
      EXPECT_EQ(fake.download().signals[kSendSignal], published);
    }
  }

  template <ncclFlowProtocol P>
  PumpResult runPump(int nSlices, int count)
  {
    kernelPump<P><<<1, 1>>>(env(), nSlices, count, pumped.ptr);
    syncAndCheck();
    return pumped.download();
  }

  // From a fresh state: payload offsets follow the common step (Simple) or the LL slice sequence, the put lands
  // at the offset the receiver reads, signals carry slice-step deltas and nothing outruns its credit.
  template <ncclFlowProtocol P>
  void expectPumpSweep()
  {
    for (int n : kSlices) {
      int const sliceSteps = kFifoSlots / n;
      int const count      = 3 * n + 1;
      size_t const bytes   = kStepSize * sliceSteps;
      SCOPED_TRACE(::testing::Message() << "nSlices " << n);
      ASSERT_LE(count, kMaxSlices);
      reset();
      PumpResult r = runPump<P>(n, count);
      if (HasFatalFailure()) return;

      EXPECT_EQ(r.overruns, 0);
      EXPECT_EQ(r.badData, 0);
      EXPECT_EQ(r.sendStep, (uint64_t)count * sliceSteps);
      EXPECT_EQ(r.recvStep, (uint64_t)count * sliceSteps);
      EXPECT_EQ(r.sendLlStep, P == kLL ? (uint32_t)count : 0u);
      EXPECT_EQ(r.recvLlStep, P == kLL ? (uint32_t)count : 0u);

      FakeGin f = fake.download();
      ASSERT_LT(f.nOps, (uint32_t)kMaxOps);
      int k = 0;
      for (uint32_t o = 0; o < f.nOps; o++) {
        FakeGinOp const& op = f.ops[o];
        if (op.bytes == 0) continue;
        ASSERT_LT(k, count);
        uint64_t const off = P == kLL ? (uint64_t)(k % n) * sliceSteps * kStepSize :
                                        ((uint64_t)k * sliceSteps % kFifoSlots) * kStepSize;
        EXPECT_EQ(op.peer, kPeer) << "put " << k;
        EXPECT_EQ(op.bytes, bytes) << "put " << k;
        EXPECT_EQ(op.srcOff, off) << "put " << k;
        EXPECT_EQ(op.dstOff, kRecvOffset + off) << "put " << k;
        EXPECT_EQ(op.signalId, P == kLL ? ~0u : (uint32_t)kRecvSignal) << "put " << k;
        EXPECT_EQ(op.value, P == kLL ? 0u : (uint64_t)sliceSteps) << "put " << k;
        EXPECT_EQ((uint64_t)r.sendOff[k], off) << "waitSend " << k;
        if (P == kSimple) EXPECT_EQ((uint64_t)r.recvOff[k], kRecvOffset + off) << "waitRecv " << k;
        k++;
      }
      EXPECT_EQ(k, count);
      EXPECT_EQ(f.signals[kRecvSignal], P == kLL ? 0u : (uint64_t)count * sliceSteps);
    }
  }
};

// An LL receiver grants kFifoSlots steps; a 4-slice Simple sender on the same state may use only four of them,
// or it would overrun its four-slice FIFO.
TEST_F(GinFlowCreditTest, LlGrantAuthorizesFourSimpleSends)
{
  GrantResult r = runGrants<kLL, kSimple>(/*prevSlices=*/kFifoSlots, /*nextSlices=*/4);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(r.granted, 4);
  EXPECT_EQ(r.signal, (uint64_t)kFifoSlots);
  ncclFlowConnState s = readState();
  EXPECT_EQ(s.signalValue[ncclFlowTypeRecv], (uint64_t)kFifoSlots);
  EXPECT_EQ(s.step[ncclFlowTypeSend], 10u) << "four granted 2-step sends plus the one that ran out of credit";
}

// LL left the receive step odd (3) after publishing credit 11; the Simple receiver must align to step 4 and
// republish credit 12 even though that is below its usual batch.
TEST_F(GinFlowCreditTest, SimpleResumeAlignsStepAndRefreshesCredit)
{
  ncclFlowConnState s{};
  s.step[ncclFlowTypeRecv]        = 3;
  s.llStep[ncclFlowTypeRecv]      = 3;
  s.signalValue[ncclFlowTypeRecv] = 3 + kFifoSlots;
  writeState(s);
  FakeGin f{};
  f.signals[kSendSignal] = 3 + kFifoSlots;
  fake.upload(f);

  kernelResume<kSimple><<<1, 1>>>(env(), 4);
  syncAndCheck();
  ASSERT_FALSE(HasFatalFailure());

  s = readState();
  EXPECT_EQ(s.step[ncclFlowTypeRecv], 4u);
  EXPECT_EQ(s.llStep[ncclFlowTypeRecv], 3u);
  EXPECT_EQ(s.signalValue[ncclFlowTypeRecv], 4u + kFifoSlots);
  f = fake.download();
  EXPECT_EQ(f.signals[kSendSignal], 4u + kFifoSlots);
  EXPECT_EQ(f.nOps, 1u);
  EXPECT_EQ(f.ops[0].value, 1u) << "additive signal: only the skipped step is added";
}

TEST_F(GinFlowCreditTest, GrantsSimpleToSimple) { expectGrantSweep<kSimple, kSimple>(); }
TEST_F(GinFlowCreditTest, GrantsLlToSimple) { expectGrantSweep<kLL, kSimple>(); }
TEST_F(GinFlowCreditTest, GrantsSimpleToLl) { expectGrantSweep<kSimple, kLL>(); }
TEST_F(GinFlowCreditTest, GrantsLlToLl) { expectGrantSweep<kLL, kLL>(); }

TEST_F(GinFlowCreditTest, ResumeSimple) { expectResumeSweep<kSimple>(); }
TEST_F(GinFlowCreditTest, ResumeLl) { expectResumeSweep<kLL>(); }

TEST_F(GinFlowCreditTest, ReceiveBatchSimple) { expectBatchSweep<kSimple>(); }
TEST_F(GinFlowCreditTest, ReceiveBatchLl) { expectBatchSweep<kLL>(); }

TEST_F(GinFlowCreditTest, PumpSimpleWrapsFifo) { expectPumpSweep<kSimple>(); }
TEST_F(GinFlowCreditTest, PumpLlWrapsFifo) { expectPumpSweep<kLL>(); }

// Ring protocols share one state across depths: 4-slice Simple then 8-slice LL, and back.
TEST_F(GinFlowCreditTest, SwitchSimpleToLlKeepsCredit)
{
  PumpResult p = runPump<kSimple>(4, 3);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(p.sendStep, 6u);

  // Simple credited 12 of the 14 steps it could (batch of 4); LL then has 6 steps left to send.
  GrantResult g = runGrants<kLL, kLL>(kFifoSlots, kFifoSlots);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(g.granted, 6);
  EXPECT_EQ(g.signal, 12u);
}

TEST_F(GinFlowCreditTest, SwitchLlToSimpleKeepsCredit)
{
  PumpResult p = runPump<kLL>(kFifoSlots, 3);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(p.sendStep, 3u);

  // The Simple receiver aligns step 3 to 4 and refreshes credit to 12: four 2-step sends fit, no more.
  GrantResult g = runGrants<kSimple, kSimple>(4, 4);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(g.granted, 4);
  EXPECT_EQ(g.signal, 12u);
}

TEST_F(GinFlowCreditTest, SwitchThenPumpNeverOverrunsCredit)
{
  struct Phase {
    bool     firstSimple;
    int      firstSlices;
    int      firstCount;
    bool     secondSimple;
    int      secondSlices;
    int      secondCount;
    uint64_t finalStep;
  };
  Phase const phases[] = {
      {true, 4, 3, false, 8, 8, 14},
      {false, 8, 3, true, 4, 4, 12},
      {true, 8, 5, true, 2, 3, 20},
  };
  for (Phase const& ph : phases) {
    SCOPED_TRACE(::testing::Message() << (ph.firstSimple ? "Simple " : "LL ") << ph.firstSlices << " -> "
                                      << (ph.secondSimple ? "Simple " : "LL ") << ph.secondSlices);
    reset();
    PumpResult p = ph.firstSimple ? runPump<kSimple>(ph.firstSlices, ph.firstCount) :
                                    runPump<kLL>(ph.firstSlices, ph.firstCount);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(p.overruns, 0);
    EXPECT_EQ(p.badData, 0);
    p = ph.secondSimple ? runPump<kSimple>(ph.secondSlices, ph.secondCount) :
                          runPump<kLL>(ph.secondSlices, ph.secondCount);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(p.overruns, 0);
    EXPECT_EQ(p.badData, 0);
    EXPECT_EQ(p.sendStep, ph.finalStep);
    EXPECT_EQ(p.recvStep, ph.finalStep);
  }
}

} // namespace
} // namespace RcclUnitTesting
