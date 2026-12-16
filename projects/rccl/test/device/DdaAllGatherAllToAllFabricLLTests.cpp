/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// ddaAllGatherFabricLL and ddaAllToAllFabricLL on one GPU, out of place and on their kInPlace instances: the host
// plays the peers by publishing their LL lines into coherent host scratch before the launch. Every word of recvbuff,
// every line the kernel sends to a peer and every epoch cell is checked. Built twice: rccl-UnitTestsFixtures defines
// DWORDX4_INTRINSICS_FORCE_OFF (dword re-read), rccl-UnitTests not (b128).

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "DdaLLHostPeers.hpp"
#include "DeviceTestBase.hpp"
#include "algorithms/dda/all_gather/all_gather_dda_fabric_ll.h"
#include "algorithms/dda/alltoall/alltoall_dda_fabric_ll.h"
#include "gtest/gtest.h"

namespace RcclUnitTesting {

namespace {

using dda::common::DdaKernelParams;
using dda::common::LLPacket16;

constexpr int kMaxRanks = 8;
constexpr size_t kBankBytes = (size_t)kMaxRanks * 64 * 1024;
constexpr size_t kChunkBytes = 1027 * 16;  // per-rank (AllGather) or per-peer (AlltoAll) payload: 2054 packets
constexpr unsigned kThreads = 256;  // 3 blocks per peer leave the last one short; 1 block loops 9 times
constexpr uint32_t kFlag = 2;  // epoch cells start at 1, so the kernels use flag 2 and bank 0
constexpr unsigned kEpochCells = 64;
constexpr uint32_t kUntouched = 0xDEADBEEFu;
constexpr size_t kTailWords = 16;  // canary past recvbuff
constexpr auto kWatchdog = std::chrono::seconds(30);
constexpr bool kInPlace = true;
constexpr bool kOutOfPlace = false;

constexpr size_t kChunkWords = kChunkBytes / sizeof(uint32_t);
constexpr size_t kChunkPkts = kChunkBytes / 8;

// Word w of the data rank src sends to rank dst; AllGather sends one chunk to every peer, so it passes dst = 0.
uint32_t word(int src, int dst, size_t w) {
  return (uint32_t)(src + 1) * 0x9E3779B1u ^ (uint32_t)(dst + 1) * 0x85EBCA6Bu ^ (uint32_t)w * 0x27D4EB2Fu;
}

enum class Coll { kAllGather, kAllToAll };

class DdaFabricLLGatherTest : public DeviceTestBase {
 protected:
  void SetUp() override {
    DeviceTestBase::SetUp();
    peers_.Init(kMaxRanks, 2 * kBankBytes);
    HIP_CHECK(hipMalloc(&dRecv_, recvWords() * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&dSend_, (size_t)kMaxRanks * kChunkBytes));
    HIP_CHECK(hipMalloc(&dEpoch_, kEpochCells * sizeof(uint32_t)));
    HIP_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
  }

  void TearDown() override {
    HIP_EXPECT(hipStreamDestroy(stream_));
    HIP_EXPECT(hipFree(dEpoch_));
    HIP_EXPECT(hipFree(dSend_));
    HIP_EXPECT(hipFree(dRecv_));
    peers_.Release();
  }

  static size_t recvWords() { return (size_t)kMaxRanks * kChunkWords + kTailWords; }

  size_t slotPkts() const {
    return coll_ == Coll::kAllGather ? dda::common::ddaLLAgSlotPkts(kBankBytes, nRanks_)
                                     : dda::common::ddaLLPeerSlotPkts(kBankBytes, nRanks_);
  }

  // Line pk of sender's slot in owner's scratch, bank 0.
  volatile uint32_t* line(int owner, int sender, size_t pk) {
    LLPacket16* base = static_cast<LLPacket16*>(peers_.Host(owner));
    return reinterpret_cast<volatile uint32_t*>(&base[(size_t)sender * slotPkts() + pk]);
  }

  // Word w of what rank src sends to rank dst in this collective.
  uint32_t sent(int src, int dst, size_t w) const { return word(src, coll_ == Coll::kAllGather ? 0 : dst, w); }

  // Zeroed scratch holding every peer's lines for self_, fresh epoch cells, and my input in place or in sendbuff.
  void prepare() {
    for (int r = 0; r < kMaxRanks; ++r) {
      std::memset(peers_.Host(r), 0, 2 * kBankBytes);
    }
    *peers_.AbortFlag() = 0;
    for (int peer = 0; peer < nRanks_; ++peer) {
      if (peer == self_) {
        continue;
      }
      for (size_t pk = 0; pk < kChunkPkts; ++pk) {
        DdaLLHostPeers::PublishLine(line(self_, peer, pk), sent(peer, self_, 2 * pk), sent(peer, self_, 2 * pk + 1),
                                    kFlag);
      }
    }
    const std::vector<uint32_t> epoch(kEpochCells, kFlag - 1);
    HIP_CHECK(hipMemcpy(dEpoch_, epoch.data(), kEpochCells * sizeof(uint32_t), hipMemcpyHostToDevice));

    // AllGather input: my chunk, at recvbuff[self] in place. AlltoAll: my chunk for every rank, recvbuff in place.
    const int nIn = coll_ == Coll::kAllGather ? 1 : nRanks_;
    std::vector<uint32_t> in((size_t)nIn * kChunkWords);
    for (int d = 0; d < nIn; ++d) {
      for (size_t w = 0; w < kChunkWords; ++w) {
        in[d * kChunkWords + w] = sent(self_, d, w);
      }
    }
    std::vector<uint32_t> recv(recvWords(), kUntouched);
    std::vector<uint32_t> send((size_t)kMaxRanks * kChunkWords, kUntouched);
    std::vector<uint32_t>& dst = inPlace_ ? recv : send;
    const size_t at = inPlace_ && coll_ == Coll::kAllGather ? (size_t)self_ * kChunkWords : 0;
    std::copy(in.begin(), in.end(), dst.begin() + at);
    HIP_CHECK(hipMemcpy(dRecv_, recv.data(), recv.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dSend_, send.data(), send.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
  }

  // In place, sendbuff is recvbuff's self slot (AllGather) or recvbuff itself (AlltoAll), as the launchers pass it.
  const float* sendPtr() const {
    if (!inPlace_) {
      return reinterpret_cast<const float*>(dSend_);
    }
    return reinterpret_cast<const float*>(dRecv_) + (coll_ == Coll::kAllGather ? (size_t)self_ * kChunkWords : 0);
  }

  template <int N, bool kIp>
  void launch(unsigned blocksPerPeer) {
    const dim3 grid((unsigned)nRanks_, blocksPerPeer);
    float* const recv = reinterpret_cast<float*>(dRecv_);
    const DdaKernelParams params{peers_.AbortFlag()};
    if (coll_ == Coll::kAllGather) {
      hipLaunchKernelGGL((dda::common::ddaAllGatherFabricLL<float, N, kIp>), grid, dim3(kThreads), 0, stream_,
                         peers_.DevPeers<float>(), recv, sendPtr(), kChunkBytes, self_, nRanks_, dEpoch_,
                         (int)kEpochCells, kBankBytes, params);
    } else {
      hipLaunchKernelGGL((dda::common::ddaAllToAllFabricLL<float, N, kIp>), grid, dim3(kThreads), 0, stream_,
                         peers_.DevPeers<float>(), recv, sendPtr(), kChunkBytes, self_, nRanks_, dEpoch_,
                         (int)kEpochCells, kBankBytes, params);
    }
    ASSERT_EQ(hipGetLastError(), hipSuccess);
  }

  // recvbuff[src] holds what src sent me, the canary past it is untouched, every peer holds my lines for it, and every
  // epoch cell moved to the flag.
  void expectDone() {
    std::vector<uint32_t> recv(recvWords());
    ASSERT_EQ(hipMemcpy(recv.data(), dRecv_, recv.size() * sizeof(uint32_t), hipMemcpyDeviceToHost), hipSuccess);
    for (int src = 0; src < nRanks_; ++src) {
      for (size_t w = 0; w < kChunkWords; ++w) {
        ASSERT_EQ(recv[src * kChunkWords + w], sent(src, self_, w)) << "recvbuff[" << src << "] word " << w;
      }
    }
    for (size_t w = (size_t)nRanks_ * kChunkWords; w < recv.size(); ++w) {
      ASSERT_EQ(recv[w], kUntouched) << "word " << w << " past recvbuff";
    }
    for (int peer = 0; peer < nRanks_; ++peer) {
      if (peer == self_) {
        continue;
      }
      for (size_t pk = 0; pk < kChunkPkts; ++pk) {
        volatile uint32_t* l = line(peer, self_, pk);
        ASSERT_TRUE(l[0] == sent(self_, peer, 2 * pk) && l[1] == kFlag && l[2] == sent(self_, peer, 2 * pk + 1) &&
                    l[3] == kFlag)
            << "line " << pk << " sent to " << peer;
      }
    }
    std::vector<uint32_t> epoch(kEpochCells);
    ASSERT_EQ(hipMemcpy(epoch.data(), dEpoch_, kEpochCells * sizeof(uint32_t), hipMemcpyDeviceToHost), hipSuccess);
    for (unsigned e = 0; e < kEpochCells; ++e) {
      ASSERT_EQ(epoch[e], kFlag) << "epoch cell " << e;
    }
  }

  // Every self rank of an nRanks comm (first, second, last) on one block per peer and on three.
  template <int N, bool kIp>
  void runAll(Coll coll, int nRanks) {
    coll_ = coll;
    nRanks_ = nRanks;
    inPlace_ = kIp;
    for (const int self : {0, 1, nRanks - 1}) {
      for (const unsigned bpp : {1u, 3u}) {
        SCOPED_TRACE(::testing::Message() << nRanks << " ranks, self " << self << ", " << bpp << " blocks per peer"
                                          << (kIp ? ", in place" : ", out of place"));
        self_ = self;
        prepare();
        ASSERT_NO_FATAL_FAILURE((launch<N, kIp>(bpp)));
        ASSERT_TRUE(peers_.Finishes(stream_, [] {}, kWatchdog)) << "kernel did not finish";
        ASSERT_NO_FATAL_FAILURE(expectDone());
      }
    }
  }

  DdaLLHostPeers peers_;
  Coll coll_ = Coll::kAllGather;
  int nRanks_ = kMaxRanks;
  int self_ = 1;
  bool inPlace_ = false;
  uint32_t* dRecv_ = nullptr;
  uint32_t* dSend_ = nullptr;
  uint32_t* dEpoch_ = nullptr;
  hipStream_t stream_ = nullptr;
};

class DdaAllGatherFabricLL : public DdaFabricLLGatherTest {};
class DdaAllToAllFabricLL : public DdaFabricLLGatherTest {};

}  // namespace

TEST_F(DdaAllGatherFabricLL, OutOfPlace) {
  ASSERT_NO_FATAL_FAILURE((runAll<4, kOutOfPlace>(Coll::kAllGather, 4)));
  ASSERT_NO_FATAL_FAILURE((runAll<8, kOutOfPlace>(Coll::kAllGather, 8)));
  ASSERT_NO_FATAL_FAILURE((runAll<0, kOutOfPlace>(Coll::kAllGather, 6)));
}

// The kInPlace instance reads my chunk through recvbuff[self], leaves it in place and still bumps its epoch cells.
TEST_F(DdaAllGatherFabricLL, InPlace) {
  ASSERT_NO_FATAL_FAILURE((runAll<4, kInPlace>(Coll::kAllGather, 4)));
  ASSERT_NO_FATAL_FAILURE((runAll<8, kInPlace>(Coll::kAllGather, 8)));
  ASSERT_NO_FATAL_FAILURE((runAll<0, kInPlace>(Coll::kAllGather, 6)));
}

TEST_F(DdaAllToAllFabricLL, OutOfPlace) {
  ASSERT_NO_FATAL_FAILURE((runAll<4, kOutOfPlace>(Coll::kAllToAll, 4)));
  ASSERT_NO_FATAL_FAILURE((runAll<8, kOutOfPlace>(Coll::kAllToAll, 8)));
  ASSERT_NO_FATAL_FAILURE((runAll<0, kOutOfPlace>(Coll::kAllToAll, 6)));
}

// Every peer's lines are already there, so each thread gathers right after it sends: it must read its packets of
// recvbuff[peer] before it overwrites them.
TEST_F(DdaAllToAllFabricLL, InPlace) {
  ASSERT_NO_FATAL_FAILURE((runAll<4, kInPlace>(Coll::kAllToAll, 4)));
  ASSERT_NO_FATAL_FAILURE((runAll<8, kInPlace>(Coll::kAllToAll, 8)));
  ASSERT_NO_FATAL_FAILURE((runAll<0, kInPlace>(Coll::kAllToAll, 6)));
}

}  // namespace RcclUnitTesting
