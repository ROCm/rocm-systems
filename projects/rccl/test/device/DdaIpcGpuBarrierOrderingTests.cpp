/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// 8-GPU litmus for ipc_gpu_barrier.h, the posted-epoch barrier; rounds repeat inside one kernel so kernel boundaries
// cannot hide a missing fence. AbortedBarrierStaysSilent needs one GPU and checks a barrier gives up for good on abort.

#include <hip/hip_runtime.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

#include "../common/ProcessIsolatedTestRunner.hpp"
#include "../common/TestChecks.hpp"
#include "algorithms/dda/ipc/ipc_gpu_barrier.h"

namespace RcclUnitTesting {

namespace {

using dda::common::DdaKernelParams;
using dda::common::DeviceMailbox;
using dda::common::IpcGpuBarrier;

constexpr int kRanks = 8;
// The most blocks the control buffer holds epoch words for.
constexpr int kBlocks = dda::common::kIpcEpochMaxBlocks;
constexpr int kMpWords = 16;
constexpr int kMpIters = 100000;
constexpr int kFlatIters = 20000;
constexpr int kFlatThreads = 512;  // the DDA kernels' __launch_bounds__
constexpr int kFlatSlice = kFlatThreads;  // one word per thread, so no lane idles
constexpr int kSkewSleeps = 4;  // ~16 us of s_sleep 127, well above an XGMI flag round trip
constexpr int kBankedCalls = 20000;
// Banked shapes: the production 24-block mailbox, and per-call grids that differ from it, the same on every rank.
constexpr int kBankedBlocks = 24;
constexpr int kBankedGrids[] = {1, 8, 24, 3};
// Mixed grids: launches of these grids back to back, kMixedIters barriered rounds each, on the 24-block mailbox.
constexpr int kMixedGrids[] = {1, 16, 4, 24};
constexpr int kMixedLaunches = 2000;
constexpr int kMixedIters = 8;
// Epoch wrap: epoch words and slots start here, so 64 barriers cross 2^32.
constexpr uint32_t kWrapStart = 0xFFFFFFF0u;
constexpr int kWrapIters = 32;  // two barriers per round

// No host constructor works without a bootstrap, so build the objects bitwise; the asserts catch size changes only.
struct MailboxImage {
  int nBlocks;
  uint32_t* flags;
};
struct BarrierImage {
  int nBlocks;
  int selfRank;
  std::array<DeviceMailbox, kRanks> mailboxes;
  DdaKernelParams params;
  uint32_t* barrierCtl;
  bool exchangeEpoch{false};
};
static_assert(sizeof(MailboxImage) == sizeof(DeviceMailbox), "DeviceMailbox layout changed");
static_assert(sizeof(BarrierImage) == sizeof(IpcGpuBarrier), "IpcGpuBarrier layout changed");
static_assert(std::is_trivially_copyable<DeviceMailbox>::value, "DeviceMailbox must be bit-copyable");
static_assert(std::is_trivially_copyable<IpcGpuBarrier>::value, "IpcGpuBarrier must be bit-copyable");

DeviceMailbox makeMailbox(uint32_t* flags, int nBlocks = kBlocks) {
  MailboxImage img{nBlocks, flags};
  DeviceMailbox mb;
  std::memcpy(static_cast<void*>(&mb), &img, sizeof(mb));
  return mb;
}

IpcGpuBarrier makeBarrier(int selfRank, const std::vector<DeviceMailbox>& mailboxes, DdaKernelParams params = {},
                          int nBlocks = kBlocks, uint32_t* barrierCtl = nullptr) {
  BarrierImage img{nBlocks, selfRank, {}, params, barrierCtl};
  for (int r = 0; r < kRanks; ++r) {
    img.mailboxes[r] = mailboxes[r];
  }
  IpcGpuBarrier bar;
  std::memcpy(static_cast<void*>(&bar), &img, sizeof(bar));
  return bar;
}

__device__ __forceinline__ uint32_t payloadValue(int rank, int iter, int block, int idx) {
  return static_cast<uint32_t>(iter + 1) * 0x9E3779B1u ^ (static_cast<uint32_t>(rank) << 24) ^
         (static_cast<uint32_t>(block) << 12) ^ static_cast<uint32_t>(idx);
}

// Block b sends to rank self+1 and receives from self-1; the ack mailbox keeps the sender from overwriting unread data.
// Round it posts data epoch it + 1 and ack epoch it + 1.
template <bool kPush>
__global__ void mailboxMessagePassing(DeviceMailbox* dataMb, DeviceMailbox* ackMb, uint32_t* const* bufs, int self,
                                      int iters, unsigned long long* bad, bool exchange) {
  if (threadIdx.x != 0) {
    return;
  }
  const int b = blockIdx.x;
  const int dst = (self + 1) % kRanks;
  const int src = (self + kRanks - 1) % kRanks;
  uint32_t* outSlot = (kPush ? bufs[dst] : bufs[self]) + static_cast<size_t>(b) * kMpWords;
  const uint32_t* inSlot = (kPush ? bufs[self] : bufs[src]) + static_cast<size_t>(b) * kMpWords;
  unsigned long long mismatches = 0;
  for (int it = 0; it < iters; ++it) {
    const uint32_t epoch = static_cast<uint32_t>(it) + 1u;
    if (it > 0) {
      ackMb[self].waitEpoch<true>(dst, b, epoch - 1u, DdaKernelParams{});
    }
    for (int i = 0; i < kMpWords; ++i) {
      outSlot[i] = payloadValue(self, it, b, i);
    }
    dataMb[dst].postEpoch<true>(self, b, epoch, exchange);
    dataMb[self].waitEpoch<true>(src, b, epoch, DdaKernelParams{});
    for (int i = 0; i < kMpWords; ++i) {
      if (inSlot[i] != payloadValue(src, it, b, i)) {
        mismatches++;
      }
    }
    if (it + 1 < iters) {
      ackMb[src].postEpoch<true>(self, b, epoch, exchange);
    }
  }
  if (mismatches != 0) {
    atomicAdd(bad, mismatches);
  }
}

// The DDA flat IPC shape: write own slice, barrier, read every peer slice, release-only barrier.
// kAcquireOnly opens with the <false, true> entry barrier that follows a prior kernel or memcpy in production.
// itBase numbers the rounds across launches, so a launch never sees the same payload as the one before.
template <bool kAcquireOnly>
__global__ void flatSync(IpcGpuBarrier bar, uint32_t* const* bufs, int self, int iters, int slice,
                         unsigned long long* bad, int itBase = 0) {
  bool barAborted = false;
  const int b = blockIdx.x;
  unsigned long long mismatches = 0;
  for (int round = 0; round < iters; ++round) {
    const int it = itBase + round;
    uint32_t* mine = bufs[self] + static_cast<size_t>(b) * slice;
    // Half the ranks delay later waves so an early flag shows unwritten data; uniform test as s_sleep ignores EXEC.
    if ((self + it) % 2 == 1 && __builtin_amdgcn_readfirstlane(threadIdx.x) >= warpSize) {
      for (int k = 0; k < kSkewSleeps; ++k) {
        __builtin_amdgcn_s_sleep(127);
      }
    }
    for (int i = threadIdx.x; i < slice; i += blockDim.x) {
      mine[i] = payloadValue(self, it, b, i);
    }
    if constexpr (kAcquireOnly) {
      // Release-only stand-in for the prior kernel end; with no acquire here, only the barrier orders the reads.
      __syncthreads();
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
      bar.syncOnSameBlockIdx<false, true>(barAborted);
    } else {
      bar.syncOnSameBlockIdx<true, true>(barAborted);
    }
    for (int p = 0; p < kRanks; ++p) {
      if (p == self) {
        continue;
      }
      const uint32_t* peer = bufs[p] + static_cast<size_t>(b) * slice;
      for (int i = threadIdx.x; i < slice; i += blockDim.x) {
        if (peer[i] != payloadValue(p, it, b, i)) {
          mismatches++;
        }
      }
    }
    bar.syncOnSameBlockIdx<true, false>(barAborted);
    // Stands in for the kernel end that follows <true, false> in production.
    __syncthreads();
  }
  if (mismatches != 0) {
    atomicAdd(bad, mismatches);
  }
}

// One banked call per launch; half the ranks read late so early bank reuse shows. kMixUnbanked: every third unbanked.
template <bool kMixUnbanked>
__global__ void bankedCall(IpcGpuBarrier bar, uint32_t* const* bankTable, int self, int call, int slice,
                           unsigned long long* bad) {
  bool barAborted = false;
  const bool unbanked = kMixUnbanked && call % 3 == 2;
  uint32_t* const* bufs =
    unbanked ? bar.stagingBuffers<false>(bankTable + 2 * kRanks) : bar.stagingBuffers<true>(bankTable);
  const int b = blockIdx.x;
  uint32_t* mine = bufs[self] + static_cast<size_t>(b) * slice;
  for (int i = threadIdx.x; i < slice; i += blockDim.x) {
    mine[i] = payloadValue(self, call, b, i);
  }
  if (unbanked) {
    bar.syncOnSameBlockIdx<true, true>(barAborted);
  } else {
    bar.syncOnSameBlockIdx<true, true, true>(barAborted);
  }
  if ((self + call) % 2 == 1) {
    for (int k = 0; k < kSkewSleeps; ++k) {
      __builtin_amdgcn_s_sleep(127);
    }
  }
  unsigned long long mismatches = 0;
  for (int p = 0; p < kRanks; ++p) {
    const uint32_t* peer = bufs[p] + static_cast<size_t>(b) * slice;
    for (int i = threadIdx.x; i < slice; i += blockDim.x) {
      if (peer[i] != payloadValue(p, call, b, i)) {
        mismatches++;
      }
    }
  }
  if (mismatches != 0) {
    atomicAdd(bad, mismatches);
  }
  if (unbanked) {
    bar.syncAfterPeerReads<false>(barAborted);
  } else {
    bar.syncAfterPeerReads<true>(barAborted);
  }
}

// One rank with its abort flag raised and no live peers: barrier 1 posts epoch 1 and gives up.
// Barrier 2 must post nothing, or a late peer would pair with it and read a shard this rank never produced.
__global__ void abortedBarrierStaysSilent(IpcGpuBarrier bar) {
  bool barAborted = false;
  bar.syncOnSameBlockIdx<true, true>(barAborted);
  __syncthreads();
  bar.syncOnSameBlockIdx<true, false>(barAborted);
}

__global__ void preAbortedBankedBarrierKeepsCounters(IpcGpuBarrier barrier) {
  bool aborted = true;
  barrier.syncOnSameBlockIdx<true, true, true>(aborted);
}

// Uncached is the production scratch; Coarse (cached) is the only allocation where a relaxed release is observable.
enum class Alloc {
  kUncached,
  kCoarse
};
enum class Shape {
  kPull,
  kPush,
  kFlat,
  kFlatAcquireOnly,
  kBanked,
  kBankedMixed,
  kMixedGrids,
  kEpochWrap
};

bool isBankedShape(Shape shape) {
  return shape == Shape::kBanked || shape == Shape::kBankedMixed;
}

// Shapes on the production 24-block mailbox.
bool usesBankedBlocks(Shape shape) {
  return isBankedShape(shape) || shape == Shape::kMixedGrids;
}

bool haveEightPeerGpus(bool exchange) {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess || n < kRanks) {
    return false;
  }
  for (int i = 0; i < kRanks; ++i) {
    for (int j = 0; j < kRanks; ++j) {
      if (i == j) continue;
      int can = 0;
      if (hipDeviceCanAccessPeer(&can, i, j) != hipSuccess || !can) {
        return false;
      }
      int supported = 0;
      if (exchange && (hipDeviceGetP2PAttribute(&supported, hipDevP2PAttrNativeAtomicSupported, i, j) != hipSuccess ||
                       !supported)) {
        return false;
      }
    }
  }
  return true;
}

// Gate in the parent only: a skipped isolated child is scored as a pass.
bool shouldSkip(bool exchange = false) {
  return std::getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) == nullptr && !haveEightPeerGpus(exchange);
}

void* allocZeroed(size_t bytes, Alloc alloc) {
  void* p = nullptr;
  if (alloc == Alloc::kUncached) {
    HIP_EXPECT(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached));
  } else {
    HIP_EXPECT(hipMalloc(&p, bytes));
  }
  HIP_EXPECT(hipMemset(p, 0, bytes));
  return p;
}

void runOrderingTest(Shape shape, Alloc alloc, int iters, int slice, bool exchange) {
  for (int i = 0; i < kRanks; ++i) {
    HIP_CHECK(hipSetDevice(i));
    for (int j = 0; j < kRanks; ++j) {
      if (i != j) {
        hipError_t e = hipDeviceEnablePeerAccess(j, 0);
        ASSERT_TRUE(e == hipSuccess || e == hipErrorPeerAccessAlreadyEnabled) << hipGetErrorString(e);
      }
    }
  }
  const bool flat = shape != Shape::kPull && shape != Shape::kPush;
  const int words = flat ? slice : kMpWords;
  const int blocks = usesBankedBlocks(shape) ? kBankedBlocks : kBlocks;
  // Banked shapes hold bank 0, bank 1, then the unbanked region the mixed shape uses.
  const size_t regions = isBankedShape(shape) ? 3 : 1;
  const size_t payloadBytes = regions * blocks * words * sizeof(uint32_t);
  const size_t flagBytes = static_cast<size_t>(kRanks) * blocks * sizeof(uint32_t);

  std::vector<void*> allocations;
  std::vector<uint32_t*> bufs(kRanks);
  std::vector<DeviceMailbox> dataMb(kRanks);
  std::vector<DeviceMailbox> ackMb(kRanks);
  std::vector<uint32_t*> ctl(kRanks);  // barrier control words: staging bank words, then per-block epochs
  for (int r = 0; r < kRanks; ++r) {
    HIP_CHECK(hipSetDevice(r));
    bufs[r] = static_cast<uint32_t*>(allocZeroed(payloadBytes, alloc));
    // Mailbox flags and control words always use the production DeviceBuffer allocation.
    void* d = allocZeroed(flagBytes, Alloc::kUncached);
    void* a = allocZeroed(flagBytes, Alloc::kUncached);
    ctl[r] = static_cast<uint32_t*>(allocZeroed(dda::common::kIpcBarrierCtlBytes, Alloc::kUncached));
    allocations.insert(allocations.end(), {bufs[r], d, a, ctl[r]});
    dataMb[r] = makeMailbox(static_cast<uint32_t*>(d), blocks);
    ackMb[r] = makeMailbox(static_cast<uint32_t*>(a), blocks);
    if (shape == Shape::kEpochWrap) {
      // Every slot and epoch word just below 2^32, as after 4 billion barriers of each block.
      const std::vector<uint32_t> near(static_cast<size_t>(kRanks) * blocks, kWrapStart);
      HIP_CHECK(hipMemcpy(d, near.data(), flagBytes, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(ctl[r] + dda::common::kIpcEpochWordBase, near.data(), blocks * sizeof(uint32_t),
                          hipMemcpyHostToDevice));
    }
  }

  // Banked shapes: kRanks pointers into bank 0, bank 1 (the production table), then the unbanked region.
  std::vector<uint32_t*> bankTable(regions * kRanks);
  for (size_t region = 0; region < regions; ++region) {
    for (int r = 0; r < kRanks; ++r) {
      bankTable[region * kRanks + r] = bufs[r] + region * blocks * words;
    }
  }
  std::vector<uint32_t**> dBufs(kRanks);
  std::vector<DeviceMailbox*> dData(kRanks);
  std::vector<DeviceMailbox*> dAck(kRanks);
  std::vector<unsigned long long*> dBad(kRanks);
  std::vector<hipStream_t> streams(kRanks);
  for (int r = 0; r < kRanks; ++r) {
    HIP_CHECK(hipSetDevice(r));
    HIP_CHECK(hipMalloc(&dBufs[r], bankTable.size() * sizeof(uint32_t*)));
    HIP_CHECK(hipMemcpy(dBufs[r], bankTable.data(), bankTable.size() * sizeof(uint32_t*), hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&dData[r], kRanks * sizeof(DeviceMailbox)));
    HIP_CHECK(hipMemcpy(dData[r], dataMb.data(), kRanks * sizeof(DeviceMailbox), hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&dAck[r], kRanks * sizeof(DeviceMailbox)));
    HIP_CHECK(hipMemcpy(dAck[r], ackMb.data(), kRanks * sizeof(DeviceMailbox), hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&dBad[r], sizeof(unsigned long long)));
    HIP_CHECK(hipMemset(dBad[r], 0, sizeof(unsigned long long)));
    HIP_CHECK(hipStreamCreateWithFlags(&streams[r], hipStreamNonBlocking));
  }

  // All eight kernels spin on each other, so every launch precedes the first synchronize.
  uint32_t bankedCalls = 0;
  for (int call = 0; isBankedShape(shape) && call < iters; ++call) {
    const dim3 grid(kBankedGrids[call % std::size(kBankedGrids)]);
    bankedCalls += (shape == Shape::kBanked || call % 3 != 2) ? 1 : 0;  // bankedCall<true> runs every third unbanked
    for (int r = 0; r < kRanks; ++r) {
      HIP_CHECK(hipSetDevice(r));
      const IpcGpuBarrier bar = makeBarrier(r, dataMb, {}, blocks, ctl[r]);
      if (shape == Shape::kBanked) {
        hipLaunchKernelGGL(bankedCall<false>, grid, dim3(kFlatThreads), 0, streams[r], bar, dBufs[r], r, call, slice,
                           dBad[r]);
      } else {
        hipLaunchKernelGGL(bankedCall<true>, grid, dim3(kFlatThreads), 0, streams[r], bar, dBufs[r], r, call, slice,
                           dBad[r]);
      }
      HIP_CHECK(hipGetLastError());
    }
  }
  // Each launch takes its grid from the list; every rank runs the same sequence, as production does.
  for (int launch = 0; shape == Shape::kMixedGrids && launch < iters; ++launch) {
    const dim3 grid(kMixedGrids[launch % std::size(kMixedGrids)]);
    for (int r = 0; r < kRanks; ++r) {
      HIP_CHECK(hipSetDevice(r));
      hipLaunchKernelGGL(flatSync<false>, grid, dim3(kFlatThreads), 0, streams[r], makeBarrier(r, dataMb, {}, blocks,
                         ctl[r]), dBufs[r], r, kMixedIters, slice, dBad[r], launch * kMixedIters);
      HIP_CHECK(hipGetLastError());
    }
  }
  const bool oneLaunch = !isBankedShape(shape) && shape != Shape::kMixedGrids;
  for (int r = 0; oneLaunch && r < kRanks; ++r) {
    HIP_CHECK(hipSetDevice(r));
    IpcGpuBarrier bar = makeBarrier(r, dataMb, {}, blocks, ctl[r]);
    bar.setExchangeEpoch(exchange);
    if (shape == Shape::kFlat || shape == Shape::kEpochWrap) {
      hipLaunchKernelGGL(flatSync<false>, dim3(kBlocks), dim3(kFlatThreads), 0, streams[r], bar, dBufs[r], r, iters,
                         slice, dBad[r], 0);
    } else if (shape == Shape::kFlatAcquireOnly) {
      hipLaunchKernelGGL(flatSync<true>, dim3(kBlocks), dim3(kFlatThreads), 0, streams[r], bar, dBufs[r], r, iters,
                         slice, dBad[r], 0);
    } else if (shape == Shape::kPull) {
      hipLaunchKernelGGL(mailboxMessagePassing<false>, dim3(kBlocks), dim3(64), 0, streams[r], dData[r], dAck[r],
                         dBufs[r], r, iters, dBad[r], exchange);
    } else {
      hipLaunchKernelGGL(mailboxMessagePassing<true>, dim3(kBlocks), dim3(64), 0, streams[r], dData[r], dAck[r],
                         dBufs[r], r, iters, dBad[r], exchange);
    }
    HIP_CHECK(hipGetLastError());
  }

  unsigned long long totalBad = 0;
  for (int r = 0; r < kRanks; ++r) {
    HIP_CHECK(hipSetDevice(r));
    HIP_CHECK(hipStreamSynchronize(streams[r]));
    unsigned long long bad = 0;
    HIP_CHECK(hipMemcpy(&bad, dBad[r], sizeof(bad), hipMemcpyDeviceToHost));
    totalBad += bad;
  }
  EXPECT_EQ(totalBad, 0ull) << "receivers observed payload words older than the epoch they acquired";
  // After the wrap every block of every rank counted its 2 * kWrapIters barriers past 2^32.
  for (int r = 0; shape == Shape::kEpochWrap && r < kRanks; ++r) {
    std::vector<uint32_t> epochs(blocks);
    HIP_CHECK(hipSetDevice(r));
    HIP_CHECK(hipMemcpy(epochs.data(), ctl[r] + dda::common::kIpcEpochWordBase, blocks * sizeof(uint32_t),
                        hipMemcpyDeviceToHost));
    for (int b = 0; b < blocks; ++b) {
      EXPECT_EQ(kWrapStart + 2u * kWrapIters, epochs[b]) << "rank " << r << " block " << b;
    }
  }
  // Each banked call bumps the call word once and leaves no arrivals behind.
  for (int r = 0; isBankedShape(shape) && r < kRanks; ++r) {
    uint32_t words[2] = {};
    HIP_CHECK(hipSetDevice(r));
    HIP_CHECK(hipMemcpy(words, ctl[r], sizeof(words), hipMemcpyDeviceToHost));
    EXPECT_EQ(bankedCalls, words[dda::common::kIpcStagingBankCallWord]) << "rank " << r;
    EXPECT_EQ(0u, words[dda::common::kIpcStagingBankArrivedWord]) << "rank " << r;
  }

  for (int r = 0; r < kRanks; ++r) {
    HIP_CHECK(hipSetDevice(r));
    HIP_EXPECT(hipStreamDestroy(streams[r]));
    HIP_EXPECT(hipFree(dBufs[r]));
    HIP_EXPECT(hipFree(dData[r]));
    HIP_EXPECT(hipFree(dAck[r]));
    HIP_EXPECT(hipFree(dBad[r]));
  }
  for (void* p : allocations) {
    HIP_EXPECT(hipFree(p));
  }
}

// All eight mailboxes live on one GPU, so no peer access is needed and the other "ranks" never run.
void runStickyAbortTest() {
  constexpr int kSelf = 0;
  HIP_CHECK(hipSetDevice(0));
  const size_t flagBytes = static_cast<size_t>(kRanks) * kBlocks * sizeof(uint32_t);
  std::vector<uint32_t*> flags(kRanks);
  std::vector<DeviceMailbox> mailboxes(kRanks);
  for (int r = 0; r < kRanks; ++r) {
    flags[r] = static_cast<uint32_t*>(allocZeroed(flagBytes, Alloc::kUncached));
    mailboxes[r] = makeMailbox(flags[r]);
  }
  uint32_t* abortFlag = nullptr;
  const uint32_t raised = 1;
  HIP_CHECK(hipMalloc(&abortFlag, sizeof(uint32_t)));
  HIP_CHECK(hipMemcpy(abortFlag, &raised, sizeof(raised), hipMemcpyHostToDevice));
  uint32_t* ctl = static_cast<uint32_t*>(allocZeroed(dda::common::kIpcBarrierCtlBytes, Alloc::kUncached));

  hipLaunchKernelGGL(abortedBarrierStaysSilent, dim3(kBlocks), dim3(64), 0, nullptr,
                     makeBarrier(kSelf, mailboxes, DdaKernelParams{abortFlag}, kBlocks, ctl));
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());

  // Barrier 1 posts epoch 1 to every peer before it gives up; barrier 2 posts nothing, so no slot reaches 2.
  int wrong = 0;
  std::vector<uint32_t> host(static_cast<size_t>(kRanks) * kBlocks);
  for (int p = 0; p < kRanks; ++p) {
    HIP_CHECK(hipMemcpy(host.data(), flags[p], flagBytes, hipMemcpyDeviceToHost));
    for (int b = 0; b < kBlocks; ++b) {
      wrong += host[static_cast<size_t>(b) * kRanks + kSelf] != 1u;
    }
  }
  EXPECT_EQ(wrong, 0) << "an aborted block posted a barrier after giving up on an earlier one";
  HIP_EXPECT(hipFree(ctl));

  // A block that starts aborted touches no control word: neither the bank counters nor its epoch.
  std::vector<uint32_t> initialControl(dda::common::kIpcBarrierCtlBytes / sizeof(uint32_t), 0u);
  initialControl[dda::common::kIpcStagingBankCallWord] = 17u;
  initialControl[dda::common::kIpcEpochWordBase] = 5u;
  std::vector<uint32_t> observedControl(initialControl.size());
  uint32_t* barrierControl = static_cast<uint32_t*>(allocZeroed(dda::common::kIpcBarrierCtlBytes, Alloc::kUncached));
  HIP_CHECK(hipMemcpy(barrierControl, initialControl.data(), dda::common::kIpcBarrierCtlBytes, hipMemcpyHostToDevice));
  hipLaunchKernelGGL(preAbortedBankedBarrierKeepsCounters, dim3(1), dim3(64), 0, nullptr,
                     makeBarrier(kSelf, mailboxes, DdaKernelParams{abortFlag}, kBlocks, barrierControl));
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(observedControl.data(), barrierControl, dda::common::kIpcBarrierCtlBytes,
                      hipMemcpyDeviceToHost));
  EXPECT_EQ(initialControl, observedControl);
  HIP_EXPECT(hipFree(barrierControl));

  HIP_EXPECT(hipFree(abortFlag));
  for (uint32_t* f : flags) {
    HIP_EXPECT(hipFree(f));
  }
}

ProcessIsolatedTestRunner::TestConfig makeConfig(const char* name, Shape shape, Alloc alloc, int iters,
                                                  int slice = 0, bool exchange = false) {
  return ProcessIsolatedTestRunner::TestConfig(name, [=]() { runOrderingTest(shape, alloc, iters, slice, exchange); })
    .withTimeout(std::chrono::seconds(60))
    .withNumGpus(kRanks);
}

constexpr const char* kSkipReason = "needs 8 GPUs with full peer access";

} // namespace

TEST(DdaIpcGpuBarrierOrdering, MailboxPull_Uncached) {
  if (shouldSkip()) {
    GTEST_SKIP() << kSkipReason;
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.MailboxPull_Uncached", Shape::kPull, Alloc::kUncached,
                                kMpIters));
}

TEST(DdaIpcGpuBarrierOrdering, MailboxPull_Coarse) {
  if (shouldSkip()) {
    GTEST_SKIP() << kSkipReason;
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.MailboxPull_Coarse", Shape::kPull, Alloc::kCoarse, kMpIters));
}

TEST(DdaIpcGpuBarrierOrdering, MailboxPush_Coarse) {
  if (shouldSkip()) {
    GTEST_SKIP() << kSkipReason;
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.MailboxPush_Coarse", Shape::kPush, Alloc::kCoarse, kMpIters));
}

TEST(DdaIpcGpuBarrierOrdering, FlatSync_Uncached) {
  if (shouldSkip()) {
    GTEST_SKIP() << kSkipReason;
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.FlatSync_Uncached", Shape::kFlat, Alloc::kUncached,
                                kFlatIters, kFlatSlice));
}

TEST(DdaIpcGpuBarrierOrdering, FlatSync_Coarse) {
  if (shouldSkip()) {
    GTEST_SKIP() << kSkipReason;
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.FlatSync_Coarse", Shape::kFlat, Alloc::kCoarse, kFlatIters,
                                kFlatSlice));
}

TEST(DdaIpcGpuBarrierOrdering, FlatAcquireOnly_Uncached) {
  if (shouldSkip()) {
    GTEST_SKIP() << kSkipReason;
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.FlatAcquireOnly_Uncached", Shape::kFlatAcquireOnly,
                                Alloc::kUncached, kFlatIters, kFlatSlice));
}

TEST(DdaIpcGpuBarrierOrdering, FlatAcquireOnly_Coarse) {
  if (shouldSkip()) {
    GTEST_SKIP() << kSkipReason;
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.FlatAcquireOnly_Coarse", Shape::kFlatAcquireOnly,
                                Alloc::kCoarse, kFlatIters, kFlatSlice));
}

// Banked calls on the epoch barrier: one barrier per call, no trailing barrier, two banks, grids 1 to 24.
TEST(DdaIpcGpuBarrierOrdering, BankedCallsHandshake_Uncached) {
  if (shouldSkip()) {
    GTEST_SKIP() << kSkipReason;
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.BankedCallsHandshake_Uncached", Shape::kBanked,
                                Alloc::kUncached, kBankedCalls, kFlatSlice));
}

// The same with unbanked two-barrier calls in between: one or two barriers per call on the same epoch slots.
TEST(DdaIpcGpuBarrierOrdering, BankedCallsHandshakeMixed_Uncached) {
  if (shouldSkip()) {
    GTEST_SKIP() << kSkipReason;
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.BankedCallsHandshakeMixed_Uncached", Shape::kBankedMixed,
                                Alloc::kUncached, kBankedCalls, kFlatSlice));
}

// Grids of 1, 16, 4 and 24 blocks back to back: each block keeps its own epoch, so a block that sat out a launch
// still pairs with the same block of every peer in the next one.
TEST(DdaIpcGpuBarrierOrdering, MixedGrids_Uncached) {
  if (shouldSkip()) {
    GTEST_SKIP() << kSkipReason;
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.MixedGrids_Uncached", Shape::kMixedGrids, Alloc::kUncached,
                                kMixedLaunches, kFlatSlice));
}

// Epoch words and slots start 16 below 2^32: 64 barriers wrap them and the wrap-safe compare still orders every round.
TEST(DdaIpcGpuBarrierOrdering, EpochWrap_Uncached) {
  if (shouldSkip()) {
    GTEST_SKIP() << kSkipReason;
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.EpochWrap_Uncached", Shape::kEpochWrap, Alloc::kUncached,
                                kWrapIters, kFlatSlice));
}

TEST(DdaIpcGpuBarrierOrdering, MailboxPull_Exchange) {
  if (shouldSkip(true /* exchange */)) {
    GTEST_SKIP() << kSkipReason << " and native peer atomics";
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.MailboxPull_Exchange", Shape::kPull,
                                Alloc::kUncached, kMpIters, 0, true /* exchange */));
}

TEST(DdaIpcGpuBarrierOrdering, FlatAcquireOnly_Exchange) {
  if (shouldSkip(true /* exchange */)) {
    GTEST_SKIP() << kSkipReason << " and native peer atomics";
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.FlatAcquireOnly_Exchange", Shape::kFlatAcquireOnly,
                                Alloc::kUncached, kFlatIters, kFlatSlice, true /* exchange */));
}

TEST(DdaIpcGpuBarrierOrdering, EpochWrap_Exchange) {
  if (shouldSkip(true /* exchange */)) {
    GTEST_SKIP() << kSkipReason << " and native peer atomics";
  }
  RUN_ISOLATED_TESTS(makeConfig("DdaIpcGpuBarrierOrdering.EpochWrap_Exchange", Shape::kEpochWrap,
                                Alloc::kUncached, kWrapIters, kFlatSlice, true /* exchange */));
}

TEST(DdaIpcGpuBarrierOrdering, AbortedBarrierStaysSilent) {
  int n = 0;
  if (std::getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) == nullptr &&
      (hipGetDeviceCount(&n) != hipSuccess || n < 1)) {
    GTEST_SKIP() << "needs a GPU";
  }
  RUN_ISOLATED_TESTS(ProcessIsolatedTestRunner::TestConfig("DdaIpcGpuBarrierOrdering.AbortedBarrierStaysSilent",
                                                           runStickyAbortTest)
                       .withTimeout(std::chrono::seconds(60))
                       .withNumGpus(1));
}

} // namespace RcclUnitTesting
