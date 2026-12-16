/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Multi-GPU Flow data path (NCCL 2.32.6, "Flow protocol credit scaling and API cleanup"). Genk is not built for
// AMD, so no collective reaches Flow; these tests drive it directly with one rank per GPU in one process and a
// symmetric window per rank. Each FIFO is 8 small slots, so every message wraps it many times.
//
// As in genk, each protocol has its own FIFO and all protocols share one ncclFlowConnState. ConnRing* run a ring of
// ncclLsaFlowConn send/receive pairs that may change protocol and nSlices between messages; each message's receiver
// starts late, so a sender holding more credit than the new FIFO depth overruns it: Simple then reads overwritten
// data and LL never sees its flag. ProcessorChain* run ncclFlowProcessor broadcasts and sum reductions down a chain
// of ranks with a test-supplied reduction policy, changing nSlices (and, in ProcessorChainMixed, the protocol)
// between kernels on the same connections. A host watchdog raises the abort flag the Flow spin loops poll, so a hang
// fails the case instead of blocking.

// Pre-6e85d51567 trees have no reduction policy; build them with RCCL_FLOW_E2E_PROCESSOR=0.
#ifndef RCCL_FLOW_E2E_PROCESSOR
#define RCCL_FLOW_E2E_PROCESSOR 1
#endif
// The LL processor hangs on gfx942/gfx950 until its FIFO poll stops using a nontemporal load (fixed by AICOMRCCL-3859
// in flow__ll_funcs.h). ProcessorChainMixed runs only with RCCL_FLOW_E2E_LL_PROCESSOR=1 or, at run time,
// RCCL_UT_FLOW_E2E_LL_PROCESSOR=1.
#ifndef RCCL_FLOW_E2E_LL_PROCESSOR
#define RCCL_FLOW_E2E_LL_PROCESSOR 0
#endif
#if RCCL_FLOW_E2E_PROCESSOR && !defined(__CUDACC_EXTENDED_LAMBDA__)
#define __CUDACC_EXTENDED_LAMBDA__ 1
#endif

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "nccl_device/host.h"
#include "nccl_device/impl/core__funcs.h"
#include "nccl_device/impl/lsa_flow__funcs.h"
#include "nccl_device/impl/ptr__funcs.h"
#if RCCL_FLOW_E2E_PROCESSOR
#include "nccl_device/impl/flow__funcs.h"
#endif

#include "../common/IsolatedChildSkip.hpp"
#include "../common/ProcessIsolatedTestRunner.hpp"
#include "../common/SymmetricBufferHelpers.hpp"

namespace RcclUnitTesting {
namespace {

// ncclFlowFifoSlots; the name differs on trees that predate it.
constexpr int kFifoSlots = 8;
constexpr size_t kConnStepBytes = 64;
constexpr size_t kProcStepBytes = 128;
constexpr size_t kConnStateOffset = 0;
constexpr size_t kConnFifoOffset = 4096;
constexpr size_t kProcStateOffset = 8192;
constexpr size_t kProcFifoOffset = 12288;
constexpr size_t kConnFifoBytes = kFifoSlots * kConnStepBytes;
constexpr size_t kProcFifoBytes = kFifoSlots * kProcStepBytes;
constexpr char kLLProcessorEnv[] = "RCCL_UT_FLOW_E2E_LL_PROCESSOR";
constexpr size_t kWindowBytes = 1 << 20;
constexpr int kMaxRanks = 8;
constexpr int kMaxPhases = 3;
constexpr int kMaxElts = 8192;
constexpr int kProcWorkerWarps = 2;
constexpr int kRecvDelayUs = 100;
constexpr uint32_t kSentinel = 0xDEADBEEFu;
constexpr std::chrono::seconds kCaseDeadline{2};
constexpr std::chrono::seconds kAbortGrace{5};
constexpr char kSkipFileEnv[] = "RCCL_UT_FLOW_E2E_SKIP_FILE";

constexpr int kSimple = 0;
constexpr int kLL = 1;

enum : uint32_t {
  kSendGaveUp = 1,
  kRecvGaveUp = 2
};

struct FlowConnPhase {
  int protocol;
  int nSlices;
  int nElts;
};

struct FlowConnCase {
  int nPhases;
  FlowConnPhase phases[kMaxPhases];
};

__host__ __device__ int connSliceElts(int protocol, int nSlices) {
  size_t const sliceBytes = kConnStepBytes * (kFifoSlots / nSlices);
  return (int)(protocol == kLL ? sliceBytes / 8 : sliceBytes / sizeof(uint32_t));
}

__host__ __device__ constexpr size_t connFifoOffset(ncclFlowProtocol protocol) {
  return kConnFifoOffset + (protocol == ncclFlowProtocolLL ? kConnFifoBytes : 0);
}

__device__ void delayTicks(uint64_t ticks) {
  for (uint64_t const t0 = wall_clock64(); wall_clock64() - t0 < ticks;) __builtin_amdgcn_s_sleep(8);
}

// The connection tests also build against the Flow API from before NCCL 2.32.6, where the constructor took the
// slice size rather than the step size and advanceSlice() was advanceFifoSlot(), so trees with the sync commits
// reverted run the same cases.
template <typename Conn>
__host__ __device__ constexpr auto connTakesStepSize(int) -> decltype((void)&Conn::sliceSteps, true) {
  return true;
}
template <typename Conn>
__host__ __device__ constexpr bool connTakesStepSize(long) {
  return false;
}
template <typename Conn>
__device__ auto connAdvanceSlice(Conn& conn, int) -> decltype(conn.advanceSlice()) {
  return conn.advanceSlice();
}
template <typename Conn>
__device__ auto connAdvanceSlice(Conn& conn, long) -> decltype(conn.advanceFifoSlot()) {
  return conn.advanceFifoSlot();
}

// One ncclLLFifoLine: {data1, flag1, data2, flag2}, each data/flag pair published as one 8-byte store.
__device__ void llStoreLine(char* line, uint32_t d1, uint32_t d2, uint32_t flag) {
  uint64_t* const v = (uint64_t*)line;
  __scoped_atomic_store_n(v, d1 | (uint64_t)flag << 32, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  __scoped_atomic_store_n(v + 1, d2 | (uint64_t)flag << 32, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

__device__ bool llLoadLine(char* line, uint32_t flag, uint32_t* abortFlag, uint32_t* d1, uint32_t* d2) {
  uint64_t* const v = (uint64_t*)line;
  uint32_t spins = 0;
  do {
    uint64_t const a = __scoped_atomic_load_n(v, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    uint64_t const b = __scoped_atomic_load_n(v + 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    if ((uint32_t)(a >> 32) == flag && (uint32_t)(b >> 32) == flag) {
      *d1 = (uint32_t)a;
      *d2 = (uint32_t)b;
      return true;
    }
  } while (!nccl::utility::testAbort(abortFlag, spins));
  return false;
}

template <ncclFlowProtocol P>
__device__ bool connSend(ncclDevComm const& comm, ncclWindow_t win, int peer, int nSlices, uint32_t const* src,
                         int nElts) {
  using Conn = ncclLsaFlowConn<P>;
  size_t const sliceBytes = kConnStepBytes * (kFifoSlots / nSlices);
  int const sliceElts = connSliceElts(P == ncclFlowProtocolLL ? kLL : kSimple, nSlices);
  Conn conn(comm, ncclSymPtr<char>(win, connFifoOffset(P)), ncclSymPtr<ncclFlowConnState>(win, kConnStateOffset),
            peer, nSlices, connTakesStepSize<Conn>(0) ? kConnStepBytes : sliceBytes, ncclFlowTypeSend,
            /*recvPost=*/false);
  for (int base = 0; base < nElts; base += sliceElts) {
    int const n = min(sliceElts, nElts - base);
    char* const fifo = (char*)conn.waitSend();
    if (conn.cache < conn.step) return false;
    if (P == ncclFlowProtocolLL) {
      uint32_t const flag = (uint32_t)conn.stepFlag();
      for (int i = 0; i < n; i += 2) llStoreLine(fifo + i * 8, src[base + i], i + 1 < n ? src[base + i + 1] : 0, flag);
    } else {
      for (int i = 0; i < n; i++) __builtin_nontemporal_store(src[base + i], (uint32_t*)fifo + i);
    }
    conn.postSend(n * sizeof(uint32_t));
  }
  conn.close();
  return true;
}

template <ncclFlowProtocol P>
__device__ bool connRecv(ncclDevComm const& comm, ncclWindow_t win, int peer, int nSlices, uint32_t* dst, int nElts,
                         uint64_t startDelay) {
  using Conn = ncclLsaFlowConn<P>;
  size_t const sliceBytes = kConnStepBytes * (kFifoSlots / nSlices);
  int const sliceElts = connSliceElts(P == ncclFlowProtocolLL ? kLL : kSimple, nSlices);
  Conn conn(comm, ncclSymPtr<char>(win, connFifoOffset(P)), ncclSymPtr<ncclFlowConnState>(win, kConnStateOffset),
            peer, nSlices, connTakesStepSize<Conn>(0) ? kConnStepBytes : sliceBytes, ncclFlowTypeRecv,
            /*recvPost=*/true);
  // Give a sender that holds stale credit from the previous protocol time to run ahead.
  delayTicks(startDelay);
  for (int base = 0; base < nElts; base += sliceElts) {
    int const n = min(sliceElts, nElts - base);
    if (P == ncclFlowProtocolLL) {
      char* const fifo = (char*)connAdvanceSlice(conn, 0);
      uint32_t const flag = (uint32_t)conn.stepFlag();
      for (int i = 0; i < n; i += 2) {
        uint32_t d1, d2;
        if (!llLoadLine(fifo + i * 8, flag, comm.abortFlag, &d1, &d2)) return false;
        dst[base + i] = d1;
        if (i + 1 < n) dst[base + i + 1] = d2;
      }
    } else {
      char* const fifo = (char*)conn.waitRecv();
      if (conn.cache < conn.step) return false;
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
      for (int i = 0; i < n; i++) dst[base + i] = __builtin_nontemporal_load((uint32_t*)fifo + i);
    }
    conn.postRecv();
  }
  conn.close();
  return true;
}

// Block 0 sends to the next rank and block 1 receives from the previous one, each on a single thread, so the two
// directions never share a wavefront.
__global__ void flowConnRingKernel(ncclDevComm comm, ncclWindow_t win, FlowConnCase c, int sendPeer, int recvPeer,
                                   uint32_t const* input, uint32_t* output, uint64_t recvDelay, uint32_t* status) {
  bool const sender = blockIdx.x == 0;
  int offset = 0;
  for (int p = 0; p < c.nPhases; p++) {
    FlowConnPhase const ph = c.phases[p];
    bool ok;
    if (sender) {
      ok = ph.protocol == kLL ? connSend<ncclFlowProtocolLL>(comm, win, sendPeer, ph.nSlices, input + offset, ph.nElts)
                              : connSend<ncclFlowProtocolSimple>(comm, win, sendPeer, ph.nSlices, input + offset,
                                                                 ph.nElts);
    } else {
      ok = ph.protocol == kLL
             ? connRecv<ncclFlowProtocolLL>(comm, win, recvPeer, ph.nSlices, output + offset, ph.nElts, recvDelay)
             : connRecv<ncclFlowProtocolSimple>(comm, win, recvPeer, ph.nSlices, output + offset, ph.nElts,
                                                recvDelay);
    }
    if (!ok) {
      atomicOr(status, sender ? kSendGaveUp : kRecvGaveUp);
      return;
    }
    offset += ph.nElts;
  }
}

#if RCCL_FLOW_E2E_PROCESSOR
struct FlowE2ESum {
  __device__ uint32_t operator()(uint32_t a, uint32_t b) const {
    return a + b;
  }
};

struct FlowE2EOps {
  template <typename T, typename RedOp, int MaxSrcs, int MaxDsts, typename SrcFn, typename DstFn>
  __device__ void reduceCopy(int thread, int nThreads, int nSrcs, SrcFn const& srcFn, int nDsts, DstFn const& dstFn,
                             RedOp const& redOp, int nElts) const {
    // Flow's receive wait is a relaxed load; order the FIFO reads after it.
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    T* srcs[MaxSrcs];
    T* dsts[MaxDsts];
    for (int s = 0; s < nSrcs; s++) srcs[s] = srcFn(s);
    for (int d = 0; d < nDsts; d++) dsts[d] = dstFn(d);
    for (int i = thread; i < nElts; i += nThreads) {
      T acc = __builtin_nontemporal_load(srcs[0] + i);
      for (int s = 1; s < nSrcs; s++) acc = redOp(acc, __builtin_nontemporal_load(srcs[s] + i));
      for (int d = 0; d < nDsts; d++) __builtin_nontemporal_store(acc, dsts[d] + i);
    }
    __threadfence_system();
  }

  template <typename RedOp>
  __device__ uint64_t reducePacked(RedOp const& redOp, uint64_t a, uint64_t b) const {
    return redOp((uint32_t)a, (uint32_t)b) | (uint64_t)redOp((uint32_t)(a >> 32), (uint32_t)(b >> 32)) << 32;
  }
};

struct FlowE2EPtr {
  uint32_t* ptr;
  __device__ uint32_t* operator()(int) const {
    return ptr;
  }
};

// A chain 0 -> 1 -> ... -> n-1. Broadcast: rank 0 sends its input, every rank keeps a copy and relays the FIFO.
// Reduce: every rank adds its input to what it receives; the last rank writes the sum.
template <ncclFlowProtocol P, int SlicesPerChunk>
__global__ void flowChainKernel(ncclDevComm comm, ncclWindow_t win, int nSlices, bool reduce, int rank, int nRanks,
                                uint32_t* input, uint32_t* output, size_t nElts) {
  ncclCoopNamedBarrierInit();
  __shared__ ncclFlowShmem shmem;
  size_t const fifoOffset = kProcFifoOffset + (P == ncclFlowProtocolLL ? kProcFifoBytes : 0);
  ncclFlowConfig<0> const config{ncclSymPtr<char>(win, fifoOffset), ncclSymPtr<ncclFlowConnState>(win, kProcStateOffset),
                                 kProcFifoBytes, nSlices, /*connStatesPerChannel=*/1};
  int const sendPeer = rank + 1;
  int const recvPeer = rank - 1;
  bool const send = sendPeer < nRanks;
  bool const recv = recvPeer >= 0;
  ncclLsaFlowProcessor<FlowE2EOps, SlicesPerChunk, 1, P> flow(FlowE2EOps{}, comm, config, &sendPeer, send ? 1 : 0,
                                                             &recvPeer, recv ? 1 : 0, /*channelId=*/0,
                                                             kProcWorkerWarps, shmem);
  size_t const sliceBytes = kProcStepBytes * (kFifoSlots / nSlices);
  size_t const chunkElts =
    P == ncclFlowProtocolLL ? sliceBytes / sizeof(ncclLLFifoLine) * 2 : SlicesPerChunk * sliceBytes / sizeof(uint32_t);
  int const nSrc = reduce || !recv ? 1 : 0;
  int const nDst = !reduce || !send ? 1 : 0;
  ncclSymPtr<uint32_t> const noWindow;
  for (size_t base = 0; base < nElts; base += chunkElts) {
    size_t const n = nElts - base < chunkElts ? nElts - base : chunkElts;
    FlowE2EPtr const src{input + base};
    FlowE2EPtr const dst{output + base};
    if (send && recv) {
      flow.process(ncclFlowSend{}, ncclFlowRecv{}, noWindow, noWindow, src, nSrc, dst, nDst, FlowE2ESum{}, n);
    } else if (send) {
      flow.process(ncclFlowSend{}, ncclFlowNoRecv{}, noWindow, noWindow, src, nSrc, dst, nDst, FlowE2ESum{}, n);
    } else {
      flow.process(ncclFlowNoSend{}, ncclFlowRecv{}, noWindow, noWindow, src, nSrc, dst, nDst, FlowE2ESum{}, n);
    }
  }
  flow.close();
}
#endif

uint32_t patternValue(int rank, int phase, int i) {
  uint32_t x = (uint32_t)rank * 0x9E3779B1u ^ (uint32_t)phase * 0x85EBCA77u ^ (uint32_t)i * 0xC2B2AE3Du;
  x ^= x >> 15;
  x *= 0x2C1B3C6Du;
  x ^= x >> 12;
  return x;
}

std::string protocolName(int protocol) {
  return protocol == kLL ? "LL" : "Simple";
}

// Reports the first differences; returns whether got matches want.
bool expectEqualData(uint32_t const* got, uint32_t const* want, int n, std::string const& what) {
  int wrong = 0;
  int first = -1;
  for (int i = 0; i < n; i++) {
    if (got[i] != want[i] && wrong++ == 0) first = i;
  }
  if (wrong != 0) {
    ADD_FAILURE() << what << ": " << wrong << " of " << n << " elements wrong, first at " << first << " (got 0x"
                  << std::hex << got[first] << ", want 0x" << want[first] << std::dec << ")";
  }
  return wrong == 0;
}

struct FlowE2ERank {
  hipStream_t stream = nullptr;
  ncclDevComm devComm{};
  ncclDevComm flowComm{};
  bool devCommCreated = false;
  uint32_t* input = nullptr;
  uint32_t* output = nullptr;
  uint32_t* status = nullptr;
};

enum class FlowE2EWait {
  kDone,
  kAborted,
  kStuck
};

class FlowE2EWorld {
public:
  ~FlowE2EWorld() {
    // Kernels that ignored the abort still run on these buffers, and syncing them would block until the runner's
    // timeout. Leave them to the isolated child's exit.
    if (stuck) {
      for (RCCLTestHelpers::SymBuf& window : windows) {
        window.win = nullptr;
        window.ptr = nullptr;
      }
      return;
    }
    for (size_t r = 0; r < ranks.size(); r++) {
      FlowE2ERank& rank = ranks[r];
      (void)hipSetDevice((int)r);
      if (rank.stream != nullptr) (void)hipStreamSynchronize(rank.stream);
      if (rank.devCommCreated) (void)ncclDevCommDestroy(comms[r], &rank.devComm);
      if (rank.input != nullptr) (void)hipFree(rank.input);
      if (rank.output != nullptr) (void)hipFree(rank.output);
      if (rank.status != nullptr) (void)hipFree(rank.status);
      if (rank.stream != nullptr) (void)hipStreamDestroy(rank.stream);
    }
    windows.clear();
    for (ncclComm_t comm : comms) {
      if (comm != nullptr) (void)ncclCommDestroy(comm);
    }
    if (abortFlag != nullptr) (void)hipHostFree(abortFlag);
  }

  // Leaves *skip empty when the ranks are ready, or explains why this configuration cannot run Flow.
  void setUp(int nRanks, std::string* skip) {
    comms.assign(nRanks, nullptr);
    ASSERT_EQ(ncclCommInitAll(comms.data(), nRanks, nullptr), ncclSuccess);
    // Skip only without device API support; with it, every call below must succeed.
    for (ncclComm_t comm : comms) {
      ncclCommProperties_t properties = NCCL_COMM_PROPERTIES_INITIALIZER;
      ASSERT_EQ(ncclCommQueryProperties(comm, &properties), ncclSuccess);
      if (!properties.deviceApiSupport) {
        *skip = "the symmetric device API is unsupported (no cuMem, window or P2P support)";
        return;
      }
    }
    ASSERT_EQ(hipHostMalloc((void**)&abortFlag, sizeof(uint32_t),
                            hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent),
              hipSuccess);
    *abortFlag = 0;
    uint32_t* deviceAbortFlag = nullptr;
    ASSERT_EQ(hipHostGetDevicePointer((void**)&deviceAbortFlag, abortFlag, 0), hipSuccess);

    ranks.resize(nRanks);
    for (int r = 0; r < nRanks; r++) {
      FlowE2ERank& rank = ranks[r];
      ASSERT_EQ(hipSetDevice(r), hipSuccess);
      ASSERT_EQ(hipStreamCreate(&rank.stream), hipSuccess);
      ASSERT_EQ(hipMalloc((void**)&rank.input, kMaxElts * sizeof(uint32_t)), hipSuccess);
      ASSERT_EQ(hipMalloc((void**)&rank.output, kMaxElts * sizeof(uint32_t)), hipSuccess);
      ASSERT_EQ(hipMalloc((void**)&rank.status, sizeof(uint32_t)), hipSuccess);
    }
    int rateKHz = 0;
    ASSERT_EQ(hipDeviceGetAttribute(&rateKHz, hipDeviceAttributeWallClockRate, 0), hipSuccess);
    recvDelayTicks = (uint64_t)rateKHz * kRecvDelayUs / 1000;
    hipDeviceProp_t props{};
    ASSERT_EQ(hipGetDeviceProperties(&props, 0), hipSuccess);
    warpSize = props.warpSize;

    ASSERT_EQ(RCCLTestHelpers::ncclSymBufAllocPerRank(comms, kWindowBytes, windows), ncclSuccess);

    ncclDevCommRequirements_t requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    std::vector<ncclResult_t> created(nRanks, ncclSuccess);
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    for (int r = 0; r < nRanks; r++) created[r] = ncclDevCommCreate(comms[r], &requirements, &ranks[r].devComm);
    ncclResult_t const grouped = ncclGroupEnd();
    for (int r = 0; r < nRanks; r++) ranks[r].devCommCreated = created[r] == ncclSuccess;
    ASSERT_EQ(grouped, ncclSuccess);
    for (int r = 0; r < nRanks; r++) {
      ASSERT_EQ(created[r], ncclSuccess) << "rank " << r;
      // Our own abort flag, so the watchdog can stop Flow's spin loops without aborting the communicator.
      ranks[r].flowComm = ranks[r].devComm;
      ranks[r].flowComm.abortFlag = deviceAbortFlag;
    }
  }

  int nRanks() const {
    return (int)ranks.size();
  }

  void zeroWindows(size_t offset, size_t bytes) {
    for (int r = 0; r < nRanks(); r++) {
      ASSERT_EQ(hipSetDevice(r), hipSuccess);
      ASSERT_EQ(hipMemset((char*)windows[r].ptr + offset, 0, bytes), hipSuccess);
      ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    }
  }

  void upload(int r, std::vector<uint32_t> const& input) {
    std::vector<uint32_t> const sentinel(kMaxElts, kSentinel);
    ASSERT_LE(input.size(), (size_t)kMaxElts);
    ASSERT_EQ(hipSetDevice(r), hipSuccess);
    ASSERT_EQ(hipMemcpy(ranks[r].input, input.data(), input.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(ranks[r].output, sentinel.data(), kMaxElts * sizeof(uint32_t), hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemset(ranks[r].status, 0, sizeof(uint32_t)), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
  }

  std::vector<uint32_t> download(int r, int n, uint32_t* status) {
    std::vector<uint32_t> out(n);
    EXPECT_EQ(hipSetDevice(r), hipSuccess);
    EXPECT_EQ(hipMemcpy(out.data(), ranks[r].output, n * sizeof(uint32_t), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(hipMemcpy(status, ranks[r].status, sizeof(uint32_t), hipMemcpyDeviceToHost), hipSuccess);
    return out;
  }

  // Waits for every rank's kernel. Past the deadline it raises the abort flag; the Flow waits then give up and the
  // kernels exit with incomplete data.
  FlowE2EWait wait(std::string const& what) {
    auto const deadline = std::chrono::steady_clock::now() + kCaseDeadline;
    bool aborted = false;
    for (;;) {
      bool done = true;
      for (int r = 0; r < nRanks(); r++) {
        (void)hipSetDevice(r);
        hipError_t const e = hipStreamQuery(ranks[r].stream);
        if (e == hipErrorNotReady) done = false;
        else if (e != hipSuccess) ADD_FAILURE() << what << ": rank " << r << " stream error " << hipGetErrorString(e);
      }
      if (done) break;
      auto const now = std::chrono::steady_clock::now();
      if (!aborted && now > deadline) {
        __atomic_store_n(abortFlag, 1u, __ATOMIC_SEQ_CST);
        aborted = true;
        ADD_FAILURE() << what << ": no completion after " << kCaseDeadline.count()
                      << " s (Flow hang); raised the abort flag";
      }
      if (aborted && now > deadline + kAbortGrace) {
        ADD_FAILURE() << what << ": kernels still running " << kAbortGrace.count() << " s after the abort";
        stuck = true;
        return FlowE2EWait::kStuck;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    __atomic_store_n(abortFlag, 0u, __ATOMIC_SEQ_CST);
    return aborted ? FlowE2EWait::kAborted : FlowE2EWait::kDone;
  }

  std::vector<ncclComm_t> comms;
  std::vector<RCCLTestHelpers::SymBuf> windows;
  std::vector<FlowE2ERank> ranks;
  uint32_t* abortFlag = nullptr;
  uint64_t recvDelayTicks = 0;
  int warpSize = 0;
  bool stuck = false;
};

std::string caseName(FlowConnCase const& c) {
  std::string name;
  for (int p = 0; p < c.nPhases; p++) {
    if (p != 0) name += " -> ";
    name += protocolName(c.phases[p].protocol) + "/" + std::to_string(c.phases[p].nSlices) + " x" +
            std::to_string(c.phases[p].nElts);
  }
  return name;
}

// Returns false when the kernels could not be stopped and no later case can run.
bool runConnCase(FlowE2EWorld& world, FlowConnCase const& c) {
  int const n = world.nRanks();
  std::string const name = caseName(c);
  int total = 0;
  for (int p = 0; p < c.nPhases; p++) total += c.phases[p].nElts;
  std::vector<std::vector<uint32_t>> inputs(n);
  for (int r = 0; r < n; r++) {
    for (int p = 0; p < c.nPhases; p++) {
      for (int i = 0; i < c.phases[p].nElts; i++) inputs[r].push_back(patternValue(r, p, i));
    }
  }

  world.zeroWindows(kConnStateOffset, kProcStateOffset - kConnStateOffset);
  for (int r = 0; r < n; r++) world.upload(r, inputs[r]);
  if (::testing::Test::HasFatalFailure()) return false;
  for (int r = 0; r < n; r++) {
    EXPECT_EQ(hipSetDevice(r), hipSuccess);
    hipLaunchKernelGGL(flowConnRingKernel, dim3(2), dim3(1), 0, world.ranks[r].stream, world.ranks[r].flowComm,
                       world.windows[r].win, c, (r + 1) % n, (r + n - 1) % n, world.ranks[r].input,
                       world.ranks[r].output, world.recvDelayTicks, world.ranks[r].status);
    EXPECT_EQ(hipGetLastError(), hipSuccess) << name << ": launch on rank " << r;
  }
  FlowE2EWait const waited = world.wait(name);
  if (waited == FlowE2EWait::kStuck) return false;

  for (int r = 0; r < n; r++) {
    uint32_t status = 0;
    std::vector<uint32_t> const got = world.download(r, total, &status);
    std::vector<uint32_t> const& want = inputs[(r + n - 1) % n];
    EXPECT_TRUE(status == 0 || waited == FlowE2EWait::kAborted) << name << ": rank " << r << " status " << status;
    int offset = 0;
    for (int p = 0; p < c.nPhases; p++) {
      expectEqualData(got.data() + offset, want.data() + offset, c.phases[p].nElts,
                      name + ": rank " + std::to_string(r) + " phase " + std::to_string(p));
      offset += c.phases[p].nElts;
    }
  }
  return true;
}

void runConnCases(int nRanks, std::vector<FlowConnCase> const& cases) {
  FlowE2EWorld world;
  std::string skip;
  ASSERT_NO_FATAL_FAILURE(world.setUp(nRanks, &skip));
  if (!skip.empty()) {
    SkipOrHandToParent(kSkipFileEnv, skip);
    return;
  }
  for (FlowConnCase const& c : cases) {
    if (!runConnCase(world, c)) return;
  }
}

// Each protocol and nSlices alone, resuming across messages of 1, 7 and 4097 elements.
std::vector<FlowConnCase> uniformCases() {
  std::vector<FlowConnCase> cases;
  for (int protocol : {kSimple, kLL}) {
    for (int nSlices : {1, 2, 4, 8}) {
      cases.push_back({3, {{protocol, nSlices, 1}, {protocol, nSlices, 7}, {protocol, nSlices, 4097}}});
    }
  }
  return cases;
}

// Every protocol and nSlices pair, A -> B -> A on the same connection state. Each phase wraps the FIFO at least
// three times and ends mid-slice, and A leaves the step off B's slice boundary whenever A has more slices.
std::vector<FlowConnCase> switchCases() {
  std::vector<FlowConnCase> cases;
  for (int protocolA : {kSimple, kLL}) {
    for (int protocolB : {kSimple, kLL}) {
      for (int nA : {1, 2, 4, 8}) {
        for (int nB : {1, 2, 4, 8}) {
          // LL selects its slice by llStep % nSlices, not by step, so a new LL depth on the same FIFO can overwrite
          // slices the receiver has not read, whatever the credit. Genk keeps LL at ncclFlowFifoSlots slices.
          if (protocolA == kLL && protocolB == kLL && nA != nB) continue;
          int const eltsA = (3 * nA + 1) * connSliceElts(protocolA, nA) - 3;
          int const eltsB = (3 * nB + 1) * connSliceElts(protocolB, nB) - 1;
          int const eltsC = 3 * nA * connSliceElts(protocolA, nA) + 1;
          cases.push_back({3, {{protocolA, nA, eltsA}, {protocolB, nB, eltsB}, {protocolA, nA, eltsC}}});
        }
      }
    }
  }
  return cases;
}

#if RCCL_FLOW_E2E_PROCESSOR
struct FlowProcStep {
  int protocol;
  int nSlices;
  int slicesPerChunk;
  int nElts;
};

// The state is never reset, so every step resumes the previous step's connections.
std::vector<FlowProcStep> const kSimpleProcSteps = {
  {kSimple, 4, 2, 4097}, {kSimple, 8, 4, 4099}, {kSimple, 2, 2, 4097}, {kSimple, 1, 1, 4097},
  {kSimple, 4, 4, 7},    {kSimple, 8, 1, 1},    {kSimple, 2, 1, 1031}, {kSimple, 4, 2, 4097},
};
// Genk's ring pairs (LL 8 slices, Simple 4 slices of 2 per chunk) first, then the other legal shapes.
std::vector<FlowProcStep> const kMixedProcSteps = {
  {kLL, 8, 1, 4097},     {kSimple, 4, 2, 4097}, {kLL, 8, 1, 7},        {kSimple, 8, 4, 4099},
  {kLL, 4, 1, 1},        {kSimple, 2, 2, 4097}, {kLL, 2, 1, 1031},     {kSimple, 1, 1, 4097},
  {kLL, 1, 1, 333},      {kSimple, 4, 4, 7},    {kSimple, 8, 1, 1},    {kLL, 8, 1, 4097},
};

template <ncclFlowProtocol P, int SlicesPerChunk>
void launchChain(FlowE2EWorld& world, int r, int nSlices, bool reduce, size_t nElts) {
  FlowE2ERank& rank = world.ranks[r];
  hipLaunchKernelGGL((flowChainKernel<P, SlicesPerChunk>), dim3(1), dim3(world.warpSize * (kProcWorkerWarps + 2)), 0,
                     rank.stream, rank.flowComm, world.windows[r].win, nSlices, reduce, r, world.nRanks(), rank.input,
                     rank.output, nElts);
}

void launchChainStep(FlowE2EWorld& world, int r, FlowProcStep const& step, bool reduce) {
  if (step.protocol == kLL) return launchChain<ncclFlowProtocolLL, 1>(world, r, step.nSlices, reduce, step.nElts);
  switch (step.slicesPerChunk) {
    case 1: return launchChain<ncclFlowProtocolSimple, 1>(world, r, step.nSlices, reduce, step.nElts);
    case 2: return launchChain<ncclFlowProtocolSimple, 2>(world, r, step.nSlices, reduce, step.nElts);
    default: return launchChain<ncclFlowProtocolSimple, 4>(world, r, step.nSlices, reduce, step.nElts);
  }
}

void runProcessorChain(int nRanks, std::vector<FlowProcStep> const& steps) {
  FlowE2EWorld world;
  std::string skip;
  ASSERT_NO_FATAL_FAILURE(world.setUp(nRanks, &skip));
  if (!skip.empty()) {
    SkipOrHandToParent(kSkipFileEnv, skip);
    return;
  }
  ASSERT_NO_FATAL_FAILURE(world.zeroWindows(kProcStateOffset, kProcFifoOffset - kProcStateOffset + 2 * kProcFifoBytes));
  int phase = 0;
  for (FlowProcStep const& step : steps) {
    for (bool reduce : {false, true}) {
      std::string const name = std::string(reduce ? "reduce " : "broadcast ") + protocolName(step.protocol) + "/" +
                               std::to_string(step.nSlices) + " chunk " + std::to_string(step.slicesPerChunk) +
                               " x" + std::to_string(step.nElts);
      std::vector<std::vector<uint32_t>> inputs(nRanks, std::vector<uint32_t>(step.nElts));
      std::vector<uint32_t> sum(step.nElts, 0);
      for (int r = 0; r < nRanks; r++) {
        for (int i = 0; i < step.nElts; i++) {
          inputs[r][i] = patternValue(r, phase, i);
          sum[i] += inputs[r][i];
        }
        ASSERT_NO_FATAL_FAILURE(world.upload(r, inputs[r]));
      }
      for (int r = 0; r < nRanks; r++) {
        ASSERT_EQ(hipSetDevice(r), hipSuccess);
        launchChainStep(world, r, step, reduce);
        ASSERT_EQ(hipGetLastError(), hipSuccess) << name << ": launch on rank " << r;
      }
      // A hang leaves the persistent connection state mid-transfer, so later steps would not mean anything.
      if (world.wait(name) != FlowE2EWait::kDone) return;
      for (int r = reduce ? nRanks - 1 : 0; r < nRanks; r++) {
        uint32_t status = 0;
        std::vector<uint32_t> const got = world.download(r, step.nElts, &status);
        expectEqualData(got.data(), reduce ? sum.data() : inputs[0].data(), step.nElts,
                        name + ": rank " + std::to_string(r));
      }
      phase++;
    }
  }
}
#endif

// The ring needs every rank to reach its neighbours; try all visible GPUs (up to 8), then just two.
int flowE2ERanks() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess) return 0;
  auto allPeers = [](int n) {
    for (int a = 0; a < n; a++) {
      for (int b = 0; b < n; b++) {
        int can = 0;
        if (a != b && (hipDeviceCanAccessPeer(&can, a, b) != hipSuccess || !can)) return false;
      }
    }
    return true;
  };
  int const n = std::min(count, kMaxRanks);
  if (n >= 2 && allPeers(n)) return n;
  return count >= 2 && allPeers(2) ? 2 : 0;
}

std::string makeSkipFile() {
  std::string path = "/tmp/rccl_flow_e2e_skip_XXXXXX";
  int const fd = mkstemp(&path[0]);
  if (fd < 0) return "";
  close(fd);
  return path;
}

// Gates in the parent and passes the child's skip back, since a skipped isolated child scores as a pass.
void runIsolated(std::string const& name, std::function<void(int)> const& body) {
  int const nRanks = flowE2ERanks();
  if (nRanks == 0) {
    SkipOrHandToParent(kSkipFileEnv, "needs at least 2 GPUs with peer access to each other");
    return;
  }
  // A re-exec'd child runs this body again; reuse the parent's file rather than leave a new one behind.
  char const* inherited =
    std::getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) != nullptr ? std::getenv(kSkipFileEnv) : nullptr;
  std::string const skipFile = inherited != nullptr ? inherited : makeSkipFile();
  ASSERT_FALSE(skipFile.empty()) << "mkstemp failed";
  ::testing::Test::RecordProperty("ranks", nRanks);
  std::printf("[ INFO     ] %s: ring of %d ranks\n", name.c_str(), nRanks);
  RUN_ISOLATED_TESTS(ProcessIsolatedTestRunner::TestConfig(name, [nRanks, body]() { body(nRanks); })
                       .withEnvironment({
                         {"NCCL_CUMEM_ENABLE", "1"},
                         {"NCCL_WIN_ENABLE", "1"},
                         {"NCCL_SOCKET_IFNAME", "lo"},
                         {"NCCL_DEBUG", "WARN"},
                         {kSkipFileEnv, skipFile},
                       })
                       .withTimeout(std::chrono::seconds(240))
                       .withNumGpus(nRanks));
  std::string const reason = TakeHandedSkip(skipFile);
  if (!reason.empty()) GTEST_SKIP() << reason;
}

}  // namespace

// Control: one protocol per connection, so credits never cross a FIFO-depth change.
TEST(FlowE2ETest, ConnRingUniform) {
  runIsolated("FlowE2ETest.ConnRingUniform", [](int nRanks) { runConnCases(nRanks, uniformCases()); });
}

// A protocol or nSlices change on a shared ncclFlowConnState must not let the old credit overrun the new FIFO.
TEST(FlowE2ETest, ConnRingProtocolSwitch) {
  runIsolated("FlowE2ETest.ConnRingProtocolSwitch", [](int nRanks) { runConnCases(nRanks, switchCases()); });
}

#if RCCL_FLOW_E2E_PROCESSOR
TEST(FlowE2ETest, ProcessorChain) {
  runIsolated("FlowE2ETest.ProcessorChain", [](int nRanks) { runProcessorChain(nRanks, kSimpleProcSteps); });
}

TEST(FlowE2ETest, ProcessorChainMixed) {
  char const* enabled = std::getenv(kLLProcessorEnv);
  bool const child = std::getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) != nullptr;
  if (!RCCL_FLOW_E2E_LL_PROCESSOR && !child && (enabled == nullptr || std::string(enabled) != "1")) {
    GTEST_SKIP() << "the LL Flow processor hangs on gfx942/gfx950 until its FIFO poll stops using a nontemporal load "
                    "(AICOMRCCL-3859); set "
                 << kLLProcessorEnv << "=1 to run";
  }
  runIsolated("FlowE2ETest.ProcessorChainMixed", [](int nRanks) { runProcessorChain(nRanks, kMixedProcSteps); });
}
#endif

}  // namespace RcclUnitTesting
