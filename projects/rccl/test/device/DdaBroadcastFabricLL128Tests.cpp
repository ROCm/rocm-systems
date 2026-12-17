/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// DDA LL128 Broadcast one-shot on one GPU, both ranks' scratch in its memory. The start tokens share the LL128 bank
// with the other LL128 tiers, so each test first fills the bank the way an LL128 call two epochs back leaves it:
// every payload word equal to this call's flag, every flag word holding that older call's flag.
//
//   RootWaitsForTheTokenNotStalePayload - with no peer running, the root must still be waiting for the token
//   RootAndPeerBroadcastOverStalePayload - root and peer kernels run together and the peer gets the root's data;
//                the token lands in the flag word of the peer's line and nowhere else
//
// The host raises the abort flag after kWatchdog, so a kernel that never sees its token or data fails instead of
// hanging.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "DeviceTestBase.hpp"
#include "algorithms/dda/broadcast/broadcast_dda_fabric_ll128.h"

namespace RcclUnitTesting {

namespace {

using dda::common::DdaKernelParams;
using dda::common::kDdaLL128DataBytesPerSlice;
using dda::common::kDdaLL128LineElems;
using dda::common::kDdaLL128WireWordsPerSlice;

constexpr int kRanks = 2;
constexpr int kRoot = 0;
constexpr int kPeer = 1;
constexpr uint32_t kFlag = 4;       // epoch cells start at 3, so the call uses flag 4 and bank 0
constexpr uint32_t kStaleFlag = 2;  // an earlier call on bank 0
constexpr unsigned kThreads = 512;
constexpr int kEpochCells = 8;
// Three slices, the last one partial.
constexpr size_t kBytes = 2 * kDdaLL128DataBytesPerSlice + 64;
constexpr size_t kSlices = (kBytes + kDdaLL128DataBytesPerSlice - 1) / kDdaLL128DataBytesPerSlice;
constexpr size_t kTokenWords = dda::common::ddaLL128BcTokenWords(kRanks, kDdaLL128LineElems, kDdaLL128WireWordsPerSlice);
constexpr size_t kBankWords = kTokenWords + kSlices * kDdaLL128WireWordsPerSlice;
constexpr size_t kBankBytes = kBankWords * sizeof(uint64_t);
static_assert(dda::common::ddaLL128BcSlotSlices(kBankBytes, kRanks, kDdaLL128LineElems, kDdaLL128WireWordsPerSlice) ==
              kSlices);

constexpr uint64_t both(uint32_t v) { return ((uint64_t)v << 32) | v; }

// How long the root must keep waiting with no token; with stale payload taken for it, it finishes in well under 1 ms.
constexpr auto kNoTokenWait = std::chrono::milliseconds(200);
constexpr auto kWatchdog = std::chrono::seconds(5);

// Host-mapped abort flag, standing in for comm->abortFlagDev.
class AbortFlag {
public:
  AbortFlag() {
    HIP_EXPECT(hipHostMalloc(reinterpret_cast<void**>(&host_), sizeof(uint32_t),
                             hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable));
    if (host_ != nullptr) *host_ = 0;
  }
  ~AbortFlag() {
    if (host_ != nullptr) HIP_EXPECT(hipHostFree(host_));
  }
  AbortFlag(const AbortFlag&) = delete;
  AbortFlag& operator=(const AbortFlag&) = delete;

  DdaKernelParams params() const {
    void* dev = nullptr;
    HIP_EXPECT(hipHostGetDevicePointer(&dev, host_, 0));
    return DdaKernelParams{static_cast<const uint32_t*>(dev)};
  }
  void raise() {
    if (host_ != nullptr) __atomic_store_n(host_, 1u, __ATOMIC_SEQ_CST);
  }
  void lower() {
    if (host_ != nullptr) __atomic_store_n(host_, 0u, __ATOMIC_SEQ_CST);
  }

private:
  uint32_t* host_ = nullptr;
};

// Waits for the streams, raising the abort flag after kWatchdog; returns true if it had to.
bool waitOrAbort(const std::vector<hipStream_t>& streams, AbortFlag& abort) {
  const auto start = std::chrono::steady_clock::now();
  bool fired = false;
  for (hipStream_t stream : streams) {
    while (hipStreamQuery(stream) == hipErrorNotReady) {
      if (!fired && std::chrono::steady_clock::now() - start > kWatchdog) {
        abort.raise();
        fired = true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    HIP_EXPECT(hipStreamSynchronize(stream));
  }
  return fired;
}

} // namespace

class DdaBroadcastFabricLL128 : public DeviceTestBase {
protected:
  void SetUp() override {
    DeviceTestBase::SetUp();
    if (!isGfx1250()) {
      GTEST_SKIP() << "the LL128 Broadcast tier runs on gfx1250";
    }
    std::vector<char*> ptrs;
    for (int r = 0; r < kRanks; ++r) {
      scratch_.emplace_back(2 * kBankWords);
      ptrs.push_back(reinterpret_cast<char*>(scratch_.back().ptr));
      epoch_.emplace_back(kEpochCells);
      recv_.emplace_back(kBytes);
      HIP_CHECK(hipStreamCreateWithFlags(&streams_[r], hipStreamNonBlocking));
    }
    reset();
    peers_ = std::make_unique<DeviceBuffer<char*>>(ptrs.size());
    peers_->copyFrom(ptrs);
    std::vector<uint8_t> src(kBytes);
    for (size_t i = 0; i < kBytes; ++i) {
      src[i] = (uint8_t)((i * 7 + (i >> 8) + 1) & 0xff);
    }
    send_ = std::make_unique<DeviceBuffer<uint8_t>>(kBytes);
    send_->copyFrom(src);
    sent_ = src;
  }

  void TearDown() override {
    for (hipStream_t& s : streams_) {
      if (s != nullptr) {
        HIP_EXPECT(hipStreamDestroy(s));
        s = nullptr;
      }
    }
    DeviceTestBase::TearDown();
  }

  // Both banks as an LL128 call two epochs back leaves them, epoch cells one below kFlag, recvbuffs zeroed.
  void reset() {
    std::vector<uint64_t> stale(2 * kBankWords);
    for (size_t w = 0; w < stale.size(); ++w) {
      stale[w] = w % kDdaLL128LineElems == kDdaLL128LineElems - 1 ? both(kStaleFlag) : both(kFlag);
    }
    for (int r = 0; r < kRanks; ++r) {
      scratch_[r].copyFrom(stale);
      epoch_[r].copyFrom(std::vector<uint32_t>(kEpochCells, kFlag - 1));
      recv_[r].zero();
    }
  }

  // Loads the kernel's code object: the first launch in a process can take longer than kNoTokenWait to start.
  // The abort flag is raised, so the root does not wait for the token.
  void warmUp(AbortFlag& abort) {
    abort.raise();
    launch(kRoot, abort);
    HIP_EXPECT(hipStreamSynchronize(streams_[kRoot]));
    abort.lower();
    reset();
  }

  void launch(int self, const AbortFlag& abort) {
    const dim3 grid = self == kRoot ? dim3(kRanks - 1, 1) : dim3(1);
    hipLaunchKernelGGL((dda::common::ddaBroadcastFabricLL128<true>), grid, dim3(kThreads), 0, streams_[self],
                       peers_->ptr, reinterpret_cast<char*>(recv_[self].ptr),
                       reinterpret_cast<const char*>(send_->ptr), kBytes, self, kRanks, kRoot, epoch_[self].ptr,
                       kEpochCells, kBankBytes, abort.params());
    HIP_EXPECT(hipGetLastError());
  }

  std::vector<DeviceBuffer<uint64_t>> scratch_;
  std::vector<DeviceBuffer<uint32_t>> epoch_;
  std::vector<DeviceBuffer<uint8_t>> recv_;
  std::unique_ptr<DeviceBuffer<char*>> peers_;
  std::unique_ptr<DeviceBuffer<uint8_t>> send_;
  std::vector<uint8_t> sent_;
  hipStream_t streams_[kRanks] = {};
};

// The root waits for the peer's token at line kPeer of its bank. Every payload word there equals the call's flag in
// both halves, which an LL-format token (flags in the high half of each 8B word) would take for the token.
TEST_F(DdaBroadcastFabricLL128, RootWaitsForTheTokenNotStalePayload) {
  AbortFlag abort;
  warmUp(abort);
  launch(kRoot, abort);
  // Poll rather than sleep: the runtime may hold the launch until the next call on the stream.
  const auto start = std::chrono::steady_clock::now();
  bool done = false;
  while (!done && std::chrono::steady_clock::now() - start < kNoTokenWait) {
    done = hipStreamQuery(streams_[kRoot]) != hipErrorNotReady;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  EXPECT_FALSE(done) << "the root finished with no peer running: it took stale LL128 payload for the peer's token";
  abort.raise();
  waitOrAbort({streams_[kRoot]}, abort);
}

TEST_F(DdaBroadcastFabricLL128, RootAndPeerBroadcastOverStalePayload) {
  AbortFlag abort;
  launch(kPeer, abort);
  launch(kRoot, abort);
  ASSERT_FALSE(waitOrAbort({streams_[kPeer], streams_[kRoot]}, abort)) << "the broadcast did not finish";

  EXPECT_EQ(recv_[kPeer].copyTo(), sent_) << "the peer did not get the root's data";
  EXPECT_EQ(recv_[kRoot].copyTo(), sent_) << "the root did not copy its data out of place";

  // The token is the flag word of line kPeer; the rest of the root's token region keeps its stale contents.
  const std::vector<uint64_t> rootScratch = scratch_[kRoot].copyTo();
  for (size_t w = 0; w < kTokenWords; ++w) {
    const bool flagWord = w % kDdaLL128LineElems == kDdaLL128LineElems - 1;
    uint64_t want = flagWord ? both(kStaleFlag) : both(kFlag);
    if (w == (size_t)kPeer * kDdaLL128LineElems + kDdaLL128LineElems - 1) {
      want = both(kFlag);
    } else if (w == (size_t)kPeer * kDdaLL128LineElems + kDdaLL128LineElems - 2) {
      want = 0;
    }
    EXPECT_EQ(rootScratch[w], want) << "token region word " << w;
  }
}

} // namespace RcclUnitTesting
