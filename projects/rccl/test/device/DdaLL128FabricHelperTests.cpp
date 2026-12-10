#include <cstdint>
#include <vector>

#include "DeviceTestBase.hpp"
#include "algorithms/dda/device/CollCommon_ll128.h"
#include "gtest/gtest.h"

namespace RcclUnitTesting {
namespace {

constexpr uint64_t kStoredWord = 0x123456789abcdef0ull;
constexpr uint64_t kGuardWord = 0xa55aa55aa55aa55aull;
constexpr size_t kGuardWords = 64;
constexpr size_t kSliceWords = dda::common::kDdaLL128WireWordsPerSlice;

__global__ void scalarWordAndFlag(uint64_t* wire, uint64_t* result, uint64_t expected,
                                  const uint32_t* abortFlag) {
  dda::common::ddaLL128StoreWord(wire, kStoredWord);
  dda::common::ddaLL128WaitStores();
  result[0] = dda::common::ddaLL128LoadWord(wire);
  result[1] = dda::common::ddaLL128WaitFlag(wire, expected, dda::common::DdaKernelParams{abortFlag});
}

__global__ void clearSeparatedSlices(uint64_t* wire) {
  const int lane = threadIdx.x;
  dda::common::ddaLL128ClearWire(wire + 2 * lane, lane);
  dda::common::ddaLL128ClearWire<dda::common::kDdaLL128Warp>(wire + 2 * kSliceWords + 2 * lane);
}

__global__ void lineCounts(const size_t* words, size_t* counts, size_t count) {
  const size_t index = threadIdx.x;
  if (index < count) {
    counts[index] = dda::common::ddaLL128NumLines(words[index]);
  }
}

class DdaLL128FabricHelpers : public DeviceTestBase {
 protected:
  void SetUp() override {
    DeviceTestBase::SetUp();
    if (!isGfx1250()) {
      GTEST_SKIP() << "DDA fabric LL128 helpers require gfx1250";
    }
  }

  void expectScalarFlag(uint64_t expected, uint32_t abortValue, bool matched) {
    DeviceBuffer<uint64_t> wire(1);
    DeviceBuffer<uint64_t> result(2);
    DeviceBuffer<uint32_t> abortFlag(1);
    wire.zero();
    result.copyFrom(std::vector<uint64_t>(2, kGuardWord));
    abortFlag.upload(abortValue);
    hipLaunchKernelGGL(scalarWordAndFlag, dim3(1), dim3(1), 0, nullptr,
                       wire.ptr, result.ptr, expected, abortFlag.ptr);
    syncAndCheck();
    const auto actual = result.copyTo();
    EXPECT_EQ(actual[0], kStoredWord);
    EXPECT_EQ(actual[1], static_cast<uint64_t>(matched));
    EXPECT_EQ(wire.download(), kStoredWord);
  }
};

TEST_F(DdaLL128FabricHelpers, ScalarFlagReady) {
  expectScalarFlag(kStoredWord, 0, true);
  expectScalarFlag(kStoredWord, 1, true);
}

TEST_F(DdaLL128FabricHelpers, ScalarFlagAbort) {
  expectScalarFlag(kStoredWord + 1, 1, false);
}

TEST_F(DdaLL128FabricHelpers, ClearOverloadsPreserveOtherSlicesAndGuards) {
  DeviceBuffer<uint64_t> wire(2 * kGuardWords + 3 * kSliceWords);
  wire.copyFrom(std::vector<uint64_t>(wire.count, kGuardWord));
  hipLaunchKernelGGL(clearSeparatedSlices, dim3(1), dim3(dda::common::kDdaLL128Warp),
                     0, nullptr, wire.ptr + kGuardWords);
  syncAndCheck();
  const auto actual = wire.copyTo();
  for (size_t index = 0; index < actual.size(); ++index) {
    const bool firstSlice = index >= kGuardWords && index < kGuardWords + kSliceWords;
    const bool thirdSlice = index >= kGuardWords + 2 * kSliceWords
                            && index < kGuardWords + 3 * kSliceWords;
    ASSERT_EQ(actual[index], firstSlice || thirdSlice ? uint64_t{0} : kGuardWord) << "word " << index;
  }
}

TEST_F(DdaLL128FabricHelpers, LineCountRoundsUpAtPayloadBoundaries) {
  const std::vector<size_t> words{0, 1, 14, 15, 16, 29, 30, 31, 255, 256};
  const std::vector<size_t> expected{0, 1, 1, 1, 2, 2, 2, 3, 17, 18};
  DeviceBuffer<size_t> input(words.size());
  DeviceBuffer<size_t> output(words.size());
  input.copyFrom(words);
  output.zero();
  hipLaunchKernelGGL(lineCounts, dim3(1), dim3(dda::common::kDdaLL128Warp), 0, nullptr,
                     input.ptr, output.ptr, words.size());
  syncAndCheck();
  EXPECT_EQ(output.copyTo(), expected);
}

}
}
