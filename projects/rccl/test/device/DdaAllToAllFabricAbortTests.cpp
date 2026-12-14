#include <cstddef>
#include <cstdint>
#include <vector>

#include "DeviceTestBase.hpp"
#include "algorithms/dda/alltoall/alltoall_dda_fabric_ll.h"
#include "algorithms/dda/alltoall/alltoall_dda_fabric_ll128.h"

namespace RcclUnitTesting {
namespace {

constexpr uint8_t kUntouched = 0xA5;
constexpr size_t kGuardBytes = 256;
constexpr size_t kChunkBytes = dda::common::kDdaLL128DataBytesPerSlice + 16;

class DdaAllToAllFabricAbort : public DeviceTestBase {
 protected:
  void SetUp() override {
    DeviceTestBase::SetUp();
    if (!isGfx1250()) {
      GTEST_SKIP() << "the fabric LL128 kernels require gfx1250";
    }
  }

  template <bool UseLL128, int StaticRanks = 0>
  void runCase(int ranks, int self, unsigned columns, uint32_t initialEpoch) {
    SCOPED_TRACE(::testing::Message() << "ranks=" << ranks << " self=" << self << " columns=" << columns
                                     << " initialEpoch=" << initialEpoch);
    const size_t slices = dda::common::ddaLL128Slices(kChunkBytes);
    const size_t slotBytes = UseLL128
      ? slices * dda::common::kDdaLL128WireWordsPerSlice * sizeof(uint64_t)
      : ((kChunkBytes / 8 + 15) / 16) * 16 * sizeof(dda::common::LLPacket16);
    const size_t bankBytes = static_cast<size_t>(ranks) * slotBytes;
    const dim3 grid(columns, 2);
    const int epochCells = static_cast<int>(grid.x * grid.y) + 3;
    std::vector<DeviceBuffer<uint8_t>> scratch;
    scratch.reserve(ranks);
    std::vector<uint8_t*> pointers;
    for (int peer = 0; peer < ranks; ++peer) {
      scratch.emplace_back(2 * bankBytes + 2 * kGuardBytes);
      HIP_CHECK(hipMemset(scratch.back().ptr, kUntouched, scratch.back().count));
      HIP_CHECK(hipMemset(scratch.back().ptr + kGuardBytes, 0, 2 * bankBytes));
      pointers.push_back(scratch.back().ptr + kGuardBytes);
    }
    DeviceBuffer<uint8_t*> scratchPointers(pointers.size());
    scratchPointers.copyFrom(pointers);
    std::vector<uint8_t> input(static_cast<size_t>(ranks) * kChunkBytes);
    for (size_t offset = 0; offset < input.size(); ++offset) {
      input[offset] = static_cast<uint8_t>((offset * 17 + offset / kChunkBytes) % 127);
    }
    DeviceBuffer<uint8_t> send(input.size());
    send.copyFrom(input);
    DeviceBuffer<uint8_t> receive(input.size() + 2 * kGuardBytes);
    HIP_CHECK(hipMemset(receive.ptr, kUntouched, receive.count));
    DeviceBuffer<uint32_t> epochs(epochCells);
    epochs.copyFrom(std::vector<uint32_t>(epochCells, initialEpoch));
    DeviceBuffer<uint32_t> abortFlag(1);
    abortFlag.upload(1);
    const dda::common::DdaKernelParams params{abortFlag.ptr};

    if constexpr (UseLL128) {
      hipLaunchKernelGGL((dda::common::ddaAllToAllFabricLL128<uint8_t>), grid, dim3(128), 0, 0,
                         scratchPointers.ptr, receive.ptr + kGuardBytes, send.ptr, kChunkBytes, self, ranks,
                         epochs.ptr, epochCells, slices, bankBytes, params);
    } else {
      hipLaunchKernelGGL((dda::common::ddaAllToAllFabricLL<uint8_t, StaticRanks>), grid, dim3(128), 0, 0,
                         scratchPointers.ptr, receive.ptr + kGuardBytes, send.ptr, kChunkBytes, self, ranks,
                         epochs.ptr, epochCells, bankBytes, params);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    const auto output = receive.copyTo();
    const size_t selfBegin = kGuardBytes + static_cast<size_t>(self) * kChunkBytes;
    for (size_t offset = 0; offset < output.size(); ++offset) {
      const uint8_t expected = offset >= selfBegin && offset < selfBegin + kChunkBytes
        ? input[offset - kGuardBytes] : kUntouched;
      ASSERT_EQ(output[offset], expected) << "receive byte " << offset;
    }
    EXPECT_EQ(send.copyTo(), input);
    EXPECT_EQ(epochs.copyTo(), std::vector<uint32_t>(epochCells, initialEpoch + 1));
    EXPECT_EQ(abortFlag.download(), 1u);
    for (int peer = 0; peer < ranks; ++peer) {
      const auto bytes = scratch[peer].copyTo();
      for (size_t offset = 0; offset < kGuardBytes; ++offset) {
        ASSERT_EQ(bytes[offset], kUntouched) << "scratch prefix, peer " << peer;
        ASSERT_EQ(bytes[kGuardBytes + 2 * bankBytes + offset], kUntouched) << "scratch suffix, peer " << peer;
      }
    }
  }

  template <bool UseLL128, int StaticRanks = 0>
  void runLayouts(int ranks, unsigned columns) {
    for (int self : {0, ranks - 1}) {
      for (uint32_t initialEpoch : {0u, 1u}) {
        runCase<UseLL128, StaticRanks>(ranks, self, columns, initialEpoch);
        if (HasFatalFailure()) return;
      }
    }
  }
};

TEST_F(DdaAllToAllFabricAbort, LLRuntimeRanksKeepMissingPeersUntouchedAndAdvanceEpochs) {
  runLayouts<false>(4, 4);
}

TEST_F(DdaAllToAllFabricAbort, LLStaticRanksKeepMissingPeersUntouchedAndAdvanceEpochs) {
  runLayouts<false, 4>(4, 4);
}

TEST_F(DdaAllToAllFabricAbort, LL128OnePeerPerColumnKeepsMissingPeersUntouchedAndAdvancesEpochs) {
  runLayouts<true>(4, 3);
}

TEST_F(DdaAllToAllFabricAbort, LL128SeveralPeersPerColumnKeepMissingPeersUntouchedAndAdvanceEpochs) {
  runLayouts<true>(6, 2);
}

}
}
