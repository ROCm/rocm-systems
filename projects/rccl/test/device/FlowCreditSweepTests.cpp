/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Parameterized sweep of Flow credit scaling (NCCL 2.32.6, "Flow: scale credits across FIFO depths") on the LSA
// connection. Protocols sharing one ncclFlowConnState count credits in a common window of ncclFlowFifoSlots steps:
// an nSlices connection advances sliceSteps = ncclFlowFifoSlots / nSlices steps per slice, resumes on a slice
// boundary and republishes credit when that alignment skipped steps. The sweep covers every (previous, next)
// nSlices pair and protocol pairing, every resume residue, the receive batch edges, FIFO wraps and the LL flag wrap.
// Connections loop back to rank 0 through a fake window whose peer pointer is the local pointer, and one thread
// plays both ends; waits give up on a pre-set abort flag, so a missing credit is observed rather than hanging.
//
// Only connection members common to every Flow revision of NCCL 2.32.6 are used, so the file also builds with the
// upstream Flow commits reverted and then fails on the credit assertions rather than at compile time.

#include "DeviceTestBase.hpp"

#include <cstdint>
#include <string>
#include <vector>

#include "nccl_device/impl/core__funcs.h"
#include "nccl_device/impl/lsa_flow__funcs.h"

namespace RcclUnitTesting
{
namespace
{

// ncclFlowFifoSlots, named ncclFlowCreditSlots before the slot/slice rename.
constexpr int      kFifoSlots      = 8;
constexpr size_t   kStepSize       = 64;
constexpr size_t   kStateOffset    = kFifoSlots * kStepSize;
constexpr int      kProbe          = 2 * kFifoSlots + 1;
constexpr int      kWraps          = 3;
constexpr int      kMaxRows        = kWraps * kFifoSlots;
constexpr uint64_t kNearWrapStep   = (1ull << 32) - 3;
constexpr uint32_t kNearWrapLlStep = UINT32_MAX - 1;

constexpr ncclFlowProtocol kProtocols[] = {ncclFlowProtocolSimple, ncclFlowProtocolLL, ncclFlowProtocolLL128};
constexpr int              kSlices[]    = {1, 2, 4, 8};

struct FlowWindow
{
  ncclDevComm                   comm;
  ncclSymPtr<char>              fifo;
  ncclSymPtr<ncclFlowConnState> state;
};

// advanceSlice() is advanceFifoSlot() before the slot/slice rename.
template <typename Conn>
__device__ auto advanceSliceOf(Conn& conn, int) -> decltype(conn.advanceSlice())
{
  return conn.advanceSlice();
}

template <typename Conn>
__device__ void* advanceSliceOf(Conn& conn, long)
{
  return conn.advanceFifoSlot();
}

// Simple receivers wait for the sender's tail. LL and LL128 readiness travels in the data flags, so their receive
// role only advances to the next slice.
template <ncclFlowProtocol P>
__device__ char* recvSlice(ncclLsaFlowConn<P>& recv, bool* ready)
{
  if (P != ncclFlowProtocolSimple) return (char*)advanceSliceOf(recv, 0);
  char* const ptr = (char*)recv.waitRecv();
  *ready          = *ready && recv.cache >= recv.step;
  return ptr;
}

// Send without the receiver consuming anything; returns the number of slices the published credit covers.
template <ncclFlowProtocol P>
__device__ int sendUntilStalled(ncclLsaFlowConn<P>& send)
{
  int n = 0;
  for (; n < kProbe; n++) {
    send.waitSend();
    if (send.cache < send.step) break;
    send.postSend(0);
  }
  return n;
}

template <ncclFlowProtocol P>
__device__ int recvUntilStalled(ncclLsaFlowConn<P>& recv)
{
  int n = 0;
  for (; n < kProbe; n++) {
    recv.waitRecv();
    if (recv.cache < recv.step) break;
  }
  return n;
}

template <ncclFlowProtocol P>
__device__ bool exchangeSlice(ncclLsaFlowConn<P>& send, ncclLsaFlowConn<P>& recv)
{
  send.waitSend();
  bool ok = send.cache >= send.step;
  send.postSend(0);
  recvSlice(recv, &ok);
  recv.postRecv();
  return ok;
}

struct HandoffResult
{
  int      prevStalls;
  uint64_t recvStep;
  uint64_t sendStep;
  uint64_t credit;
  int      granted;
  int      ready;
};

// One operation moves prevCount slices with Prev/prevSlices, then the next operation opens Next/nextSlices
// connections on the same state, as Ring Simple and Ring LL/LL128 do.
template <ncclFlowProtocol Prev, ncclFlowProtocol Next>
__global__ void kernelHandoff(FlowWindow w, int prevSlices, int prevCount, int nextSlices, HandoffResult* out)
{
  {
    ncclLsaFlowConn<Prev> recv(w.comm, w.fifo, w.state, /*peer=*/0, prevSlices, kStepSize, ncclFlowTypeRecv,
                               /*recvPost=*/true);
    ncclLsaFlowConn<Prev> send(w.comm, w.fifo, w.state, /*peer=*/0, prevSlices, kStepSize, ncclFlowTypeSend,
                               /*recvPost=*/false);
    int stalls = 0;
    for (int i = 0; i < prevCount; i++) stalls += exchangeSlice(send, recv) ? 0 : 1;
    send.close();
    recv.close();
    out->prevStalls = stalls;
  }
  ncclLsaFlowConn<Next> recv(w.comm, w.fifo, w.state, /*peer=*/0, nextSlices, kStepSize, ncclFlowTypeRecv,
                             /*recvPost=*/true);
  ncclLsaFlowConn<Next> send(w.comm, w.fifo, w.state, /*peer=*/0, nextSlices, kStepSize, ncclFlowTypeSend,
                             /*recvPost=*/false);
  out->recvStep = recv.step;
  out->sendStep = send.step;
  out->credit   = recv.state->signal[ncclFlowTypeSend];
  out->granted  = sendUntilStalled(send);
  out->ready    = Next == ncclFlowProtocolSimple ? recvUntilStalled(recv) : 0;
}

struct ResumeResult
{
  uint64_t step;
  int      granted;
};

// A receiver resumes and republishes credit; a sender resumes and spends the credit already published.
template <ncclFlowProtocol P>
__global__ void kernelResume(FlowWindow w, int nSlices, int type, ResumeResult* out)
{
  ncclLsaFlowConn<P> conn(w.comm, w.fifo, w.state, /*peer=*/0, nSlices, kStepSize, type,
                          /*recvPost=*/type == ncclFlowTypeRecv);
  out->step = conn.step;
  if (type == ncclFlowTypeRecv) conn.close();
  else out->granted = sendUntilStalled(conn);
}

struct BatchRow
{
  uint64_t sendOffset;
  uint64_t recvOffset;
  uint64_t flag;
  uint64_t tail;
  uint64_t credit;
  int      ok;
};

// Streams kWraps full FIFOs through one connection pair, recording each slice's offsets, flag and signals.
template <ncclFlowProtocol P>
__global__ void kernelBatch(FlowWindow w, int nSlices, BatchRow* rows)
{
  ncclLsaFlowConn<P> recv(w.comm, w.fifo, w.state, /*peer=*/0, nSlices, kStepSize, ncclFlowTypeRecv,
                          /*recvPost=*/true);
  ncclLsaFlowConn<P> send(w.comm, w.fifo, w.state, /*peer=*/0, nSlices, kStepSize, ncclFlowTypeSend,
                          /*recvPost=*/false);
  ncclFlowConnState* const st = recv.state;
  for (int j = 0; j < kWraps * nSlices; j++) {
    BatchRow& row  = rows[j];
    row.sendOffset = (char*)send.waitSend() - send.fifo;
    bool ok        = send.cache >= send.step;
    row.flag       = send.stepFlag();
    send.postSend(0);
    row.tail       = st->signal[ncclFlowTypeRecv];
    row.recvOffset = recvSlice(recv, &ok) - recv.fifo;
    recv.postRecv();
    row.credit = st->signal[ncclFlowTypeSend];
    row.ok     = ok;
  }
  send.close();
  recv.close();
}

template <ncclFlowProtocol Prev>
void launchHandoffFrom(ncclFlowProtocol next, FlowWindow const& w, int prevSlices, int prevCount, int nextSlices,
                       HandoffResult* out)
{
  switch (next) {
  case ncclFlowProtocolSimple:
    kernelHandoff<Prev, ncclFlowProtocolSimple><<<1, 1>>>(w, prevSlices, prevCount, nextSlices, out);
    break;
  case ncclFlowProtocolLL:
    kernelHandoff<Prev, ncclFlowProtocolLL><<<1, 1>>>(w, prevSlices, prevCount, nextSlices, out);
    break;
  default:
    kernelHandoff<Prev, ncclFlowProtocolLL128><<<1, 1>>>(w, prevSlices, prevCount, nextSlices, out);
    break;
  }
}

void launchHandoff(ncclFlowProtocol prev, ncclFlowProtocol next, FlowWindow const& w, int prevSlices, int prevCount,
                   int nextSlices, HandoffResult* out)
{
  switch (prev) {
  case ncclFlowProtocolSimple:
    launchHandoffFrom<ncclFlowProtocolSimple>(next, w, prevSlices, prevCount, nextSlices, out);
    break;
  case ncclFlowProtocolLL:
    launchHandoffFrom<ncclFlowProtocolLL>(next, w, prevSlices, prevCount, nextSlices, out);
    break;
  default:
    launchHandoffFrom<ncclFlowProtocolLL128>(next, w, prevSlices, prevCount, nextSlices, out);
    break;
  }
}

void launchResume(ncclFlowProtocol p, FlowWindow const& w, int nSlices, int type, ResumeResult* out)
{
  switch (p) {
  case ncclFlowProtocolSimple: kernelResume<ncclFlowProtocolSimple><<<1, 1>>>(w, nSlices, type, out); break;
  case ncclFlowProtocolLL: kernelResume<ncclFlowProtocolLL><<<1, 1>>>(w, nSlices, type, out); break;
  default: kernelResume<ncclFlowProtocolLL128><<<1, 1>>>(w, nSlices, type, out); break;
  }
}

void launchBatch(ncclFlowProtocol p, FlowWindow const& w, int nSlices, BatchRow* rows)
{
  switch (p) {
  case ncclFlowProtocolSimple: kernelBatch<ncclFlowProtocolSimple><<<1, 1>>>(w, nSlices, rows); break;
  case ncclFlowProtocolLL: kernelBatch<ncclFlowProtocolLL><<<1, 1>>>(w, nSlices, rows); break;
  default: kernelBatch<ncclFlowProtocolLL128><<<1, 1>>>(w, nSlices, rows); break;
  }
}

// Expected values follow the credit contract in lsa_flow.h and flow.h, independently of the implementation.
uint64_t sliceSteps(int nSlices)
{
  return kFifoSlots / nSlices;
}

// Receive credit is republished once it grew by half the FIFO, rounded up to whole slices.
uint64_t batchSlices(int nSlices)
{
  return (nSlices + 1) / 2;
}

uint64_t alignStep(uint64_t step, int nSlices)
{
  uint64_t const a = sliceSteps(nSlices);
  return (step + a - 1) / a * a;
}

std::string protocolName(ncclFlowProtocol p)
{
  return p == ncclFlowProtocolSimple ? "Simple" : p == ncclFlowProtocolLL ? "LL" : "LL128";
}

std::string connName(ncclFlowProtocol p, int nSlices)
{
  return protocolName(p) + "_n" + std::to_string(nSlices);
}

class FlowCreditSweepBase : public DeviceTestBase
{
protected:
  DeviceBuffer<char>              backing{kStateOffset + sizeof(ncclFlowConnState)};
  DeviceBuffer<int>               peerDelta4G{1};
  DeviceBuffer<ncclWindow_vidmem> win{1};
  DeviceBuffer<uint32_t>          abortFlag{1};
  ncclDevComm                     comm{};

  void SetUp() override
  {
    DeviceTestBase::SetUp();
    backing.zero();
    peerDelta4G.zero();
    abortFlag.upload(1);
    ncclWindow_vidmem hostWin{};
    hostWin.lsaFlatBase    = backing.ptr;
    hostWin.lsaPeerDelta4G = peerDelta4G.ptr;
    win.copyFrom(&hostWin, 1);
    comm.abortFlag = abortFlag.ptr;
  }

  FlowWindow window() const
  {
    return {comm, ncclSymPtr<char>(win.ptr, 0), ncclSymPtr<ncclFlowConnState>(win.ptr, kStateOffset)};
  }

  // State left by an earlier operation stopped at `step` (any protocol), whose receiver had granted a full window.
  void seedState(uint64_t step, uint32_t llStep)
  {
    ncclFlowConnState s{};
    s.step[ncclFlowTypeRecv] = s.step[ncclFlowTypeSend] = step;
    s.llStep[ncclFlowTypeRecv] = s.llStep[ncclFlowTypeSend] = llStep;
    s.signalValue[ncclFlowTypeRecv] = s.signal[ncclFlowTypeSend] = step + kFifoSlots;
    s.signalValue[ncclFlowTypeSend] = s.signal[ncclFlowTypeRecv] = step;
    HIP_CHECK(hipMemcpy(backing.ptr + kStateOffset, &s, sizeof(s), hipMemcpyHostToDevice));
  }

  ncclFlowConnState readState() const
  {
    ncclFlowConnState s;
    HIP_EXPECT(hipMemcpy(&s, backing.ptr + kStateOffset, sizeof(s), hipMemcpyDeviceToHost));
    return s;
  }
};

// ---------------------------------------------------------------------------------------------------------------
// Handoff: every protocol pairing and (prev, next) nSlices pair, with the previous operation idle or three slices in.
// ---------------------------------------------------------------------------------------------------------------

struct HandoffCase
{
  ncclFlowProtocol prev;
  int              prevSlices;
  int              prevCount;
  ncclFlowProtocol next;
  int              nextSlices;
};

class FlowCreditSweepHandoff : public FlowCreditSweepBase, public ::testing::WithParamInterface<HandoffCase>
{};

TEST_P(FlowCreditSweepHandoff, SharedCreditFitsNextFifo)
{
  HandoffCase const& c = GetParam();
  DeviceBuffer<HandoffResult> out(1);
  out.zero();
  launchHandoff(c.prev, c.next, window(), c.prevSlices, c.prevCount, c.nextSlices, out.ptr);
  syncAndCheck();
  HandoffResult const r = out.download();

  uint64_t const prevSteps = sliceSteps(c.prevSlices);
  uint64_t const prevBatch = batchSlices(c.prevSlices);
  uint64_t const stopped   = c.prevCount * prevSteps;
  // The previous receiver published its initial window plus one batch per batchSlices consumed slices.
  uint64_t const published = kFifoSlots + prevSteps * prevBatch * (c.prevCount / prevBatch);
  uint64_t const resume    = alignStep(stopped, c.nextSlices);
  uint64_t const full      = resume + kFifoSlots;
  uint64_t const nextBatch = sliceSteps(c.nextSlices) * batchSlices(c.nextSlices);
  bool const     repost    = full > published && (resume != stopped || full - published >= nextBatch);
  uint64_t const credit    = repost ? full : published;
  int const      granted   = (int)((credit - resume) / sliceSteps(c.nextSlices));

  EXPECT_EQ(r.prevStalls, 0);
  EXPECT_EQ(r.recvStep, resume);
  EXPECT_EQ(r.sendStep, resume);
  EXPECT_EQ(r.credit, credit);
  EXPECT_LE(r.granted, c.nextSlices) << "credit authorizes more slices than the FIFO holds";
  EXPECT_EQ(r.granted, granted);
  EXPECT_EQ(r.ready, c.next == ncclFlowProtocolSimple ? granted : 0);
}

std::vector<HandoffCase> handoffCases()
{
  std::vector<HandoffCase> cases;
  for (ncclFlowProtocol prev : kProtocols)
    for (int prevSlices : kSlices)
      for (int prevCount : {0, 3})
        for (ncclFlowProtocol next : kProtocols)
          for (int nextSlices : kSlices) cases.push_back({prev, prevSlices, prevCount, next, nextSlices});
  return cases;
}

INSTANTIATE_TEST_SUITE_P(FlowCreditSweepTest, FlowCreditSweepHandoff, ::testing::ValuesIn(handoffCases()),
                         [](::testing::TestParamInfo<HandoffCase> const& i) {
                           HandoffCase const& c = i.param;
                           return connName(c.prev, c.prevSlices) + "_after" + std::to_string(c.prevCount) + "_to_" +
                                  connName(c.next, c.nextSlices);
                         });

// ---------------------------------------------------------------------------------------------------------------
// Resume: every saved step residue modulo sliceSteps, odd and even, on the send and receive side.
// ---------------------------------------------------------------------------------------------------------------

struct ResumeCase
{
  ncclFlowProtocol protocol;
  int              nSlices;
  uint64_t         savedStep;
  int              type;
};

class FlowCreditSweepResume : public FlowCreditSweepBase, public ::testing::WithParamInterface<ResumeCase>
{};

TEST_P(FlowCreditSweepResume, AlignsToSliceAndKeepsCreditInFifo)
{
  ResumeCase const& c = GetParam();
  seedState(c.savedStep, /*llStep=*/5);
  DeviceBuffer<ResumeResult> out(1);
  out.zero();
  launchResume(c.protocol, window(), c.nSlices, c.type, out.ptr);
  syncAndCheck();
  ResumeResult const      r = out.download();
  ncclFlowConnState const s = readState();

  uint64_t const resume = alignStep(c.savedStep, c.nSlices);
  EXPECT_EQ(r.step, resume);
  if (c.type == ncclFlowTypeRecv) {
    // Republished even when skipping fewer steps than a batch.
    EXPECT_EQ(s.step[ncclFlowTypeRecv], resume);
    EXPECT_EQ(s.signal[ncclFlowTypeSend], resume + kFifoSlots);
    EXPECT_EQ(s.signalValue[ncclFlowTypeRecv], resume + kFifoSlots);
  } else {
    // Only whole slices of the old window remain usable until the receiver republishes.
    int const granted = (int)((c.savedStep + kFifoSlots - resume) / sliceSteps(c.nSlices));
    EXPECT_LE(r.granted, c.nSlices) << "credit authorizes more slices than the FIFO holds";
    EXPECT_EQ(r.granted, granted);
    bool const tailMoved = c.protocol == ncclFlowProtocolSimple && granted > 0;
    EXPECT_EQ(s.signal[ncclFlowTypeRecv], tailMoved ? resume + granted * sliceSteps(c.nSlices) : c.savedStep);
  }
}

std::vector<ResumeCase> resumeCases()
{
  std::vector<ResumeCase> cases;
  for (int type : {ncclFlowTypeRecv, ncclFlowTypeSend})
    for (ncclFlowProtocol p : kProtocols)
      for (int nSlices : kSlices)
        for (uint64_t saved = 2 * kFifoSlots; saved < 3 * kFifoSlots; saved++)
          cases.push_back({p, nSlices, saved, type});
  return cases;
}

INSTANTIATE_TEST_SUITE_P(FlowCreditSweepTest, FlowCreditSweepResume, ::testing::ValuesIn(resumeCases()),
                         [](::testing::TestParamInfo<ResumeCase> const& i) {
                           ResumeCase const& c = i.param;
                           return std::string(c.type == ncclFlowTypeRecv ? "Recv_" : "Send_") +
                                  connName(c.protocol, c.nSlices) + "_saved" + std::to_string(c.savedStep);
                         });

// ---------------------------------------------------------------------------------------------------------------
// Batch: kWraps FIFOs through one connection pair, from a fresh state and from an unaligned step just below 2^32
// with llStep about to wrap.
// ---------------------------------------------------------------------------------------------------------------

struct BatchCase
{
  ncclFlowProtocol protocol;
  int              nSlices;
  bool             nearWrap;
};

class FlowCreditSweepBatch : public FlowCreditSweepBase, public ::testing::WithParamInterface<BatchCase>
{
protected:
  uint64_t startStep = 0;
  uint32_t startLl   = 0;
  uint64_t resume    = 0;
  int      nRows     = 0;

  std::vector<BatchRow> run()
  {
    BatchCase const& c = GetParam();
    if (c.nearWrap) {
      startStep = kNearWrapStep;
      startLl   = kNearWrapLlStep;
      seedState(startStep, startLl);
    }
    resume = alignStep(startStep, c.nSlices);
    nRows  = kWraps * c.nSlices;
    DeviceBuffer<BatchRow> rows(kMaxRows);
    rows.zero();
    launchBatch(c.protocol, window(), c.nSlices, rows.ptr);
    syncAndCheck();
    std::vector<BatchRow> v = rows.copyTo();
    v.resize(nRows);
    return v;
  }
};

TEST_P(FlowCreditSweepBatch, CreditReturnedAtBatchEdges)
{
  BatchCase const&            c     = GetParam();
  std::vector<BatchRow> const rows  = run();
  uint64_t const              steps = sliceSteps(c.nSlices);
  uint64_t const              batch = batchSlices(c.nSlices);
  uint64_t                    prev  = resume + kFifoSlots;
  for (int j = 0; j < nRows; j++) {
    uint64_t const consumed = j + 1;
    EXPECT_TRUE(rows[j].ok) << "slice " << j;
    EXPECT_EQ(rows[j].credit, resume + kFifoSlots + steps * batch * (consumed / batch)) << "slice " << j;
    EXPECT_EQ(rows[j].credit != prev, consumed % batch == 0) << "slice " << j;
    EXPECT_EQ(rows[j].tail, c.protocol == ncclFlowProtocolSimple ? resume + consumed * steps : startStep)
      << "slice " << j;
    prev = rows[j].credit;
  }
}

TEST_P(FlowCreditSweepBatch, FifoSlotsWrap)
{
  BatchCase const&            c     = GetParam();
  std::vector<BatchRow> const rows  = run();
  uint64_t const              steps = sliceSteps(c.nSlices);
  bool const                  ll    = c.protocol == ncclFlowProtocolLL;
  for (int j = 0; j < nRows; j++) {
    uint32_t const llStep = startLl + (uint32_t)j;
    uint64_t const offset =
      ll ? (llStep % c.nSlices) * steps * kStepSize : ((resume + j * steps) % kFifoSlots) * kStepSize;
    uint64_t const flag = ll ? (uint64_t)NCCL_LL_FLAG((uint32_t)(llStep + 1)) : resume + (j + 1) * steps;
    EXPECT_EQ(rows[j].sendOffset, offset) << "slice " << j;
    EXPECT_EQ(rows[j].recvOffset, offset) << "slice " << j;
    EXPECT_EQ(rows[j].flag, flag) << "slice " << j;
  }
  ncclFlowConnState const s      = readState();
  uint32_t const          llStep = ll ? startLl + (uint32_t)nRows : startLl;
  EXPECT_EQ(s.step[ncclFlowTypeSend], resume + nRows * steps);
  EXPECT_EQ(s.step[ncclFlowTypeRecv], resume + nRows * steps);
  EXPECT_EQ(s.llStep[ncclFlowTypeSend], llStep);
  EXPECT_EQ(s.llStep[ncclFlowTypeRecv], llStep);
}

std::vector<BatchCase> batchCases()
{
  std::vector<BatchCase> cases;
  for (ncclFlowProtocol p : kProtocols)
    for (int nSlices : kSlices)
      for (bool nearWrap : {false, true}) cases.push_back({p, nSlices, nearWrap});
  return cases;
}

INSTANTIATE_TEST_SUITE_P(FlowCreditSweepTest, FlowCreditSweepBatch, ::testing::ValuesIn(batchCases()),
                         [](::testing::TestParamInfo<BatchCase> const& i) {
                           return connName(i.param.protocol, i.param.nSlices) +
                                  (i.param.nearWrap ? "_NearWrap" : "_Fresh");
                         });

} // namespace
} // namespace RcclUnitTesting
