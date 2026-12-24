/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_cumask.hh>

#if HT_AMD

namespace {

using HipTest::CuMask::Mask;

struct MaskedStream {
  HipTest::CuMaskExecutionValidator validator;
  hipStream_t stream = nullptr;

  // Keep the exact HIP request as the reference for every launch on this stream.
  explicit MaskedStream(const Mask& mask) {
    validator.setExpectedMask(mask);
    HIP_CHECK(hipExtStreamCreateWithCUMask(&stream, mask.size(), mask.data()));
  }

  ~MaskedStream() {
    if (stream) {
      static_cast<void>(hipStreamDestroy(stream));
    }
  }

  MaskedStream(const MaskedStream&) = delete;
  MaskedStream& operator=(const MaskedStream&) = delete;
};

// =================================================================================================
uint32_t unit_count(uint32_t minimum) {
  const auto device_id = HipTest::CuMask::CheckCuMaskEnvironment();
  const auto& topology = HipTest::CuMask::GetOrDiscoverTopology(device_id);
  if (topology.bits.size() < minimum) {
    HIP_SKIP_TEST(topology.arch << " has too few logical units for this mask");
  }
  return static_cast<uint32_t>(topology.bits.size());
}

// =================================================================================================
// Keep the full device width even when the enabled range fits in a single word.
Mask range_mask(uint32_t count, uint32_t first, uint32_t length) {
  Mask mask((count + 31) / 32);
  for (uint32_t bit = first; bit < first + length; ++bit) {
    HipTest::CuMask::set_bit(mask, bit);
  }
  return mask;
}

// =================================================================================================
void check_mask(const Mask& mask) {
  MaskedStream masked(mask);
  masked.validator.launchStreamProbe(masked.stream);
  masked.validator.collectAndValidate();
}

// =================================================================================================
__global__ void instrumented_kernel(HipTest::CuMaskDeviceView view) {
  HipTest::RecordWaveSmid(view);
}

}  // namespace

// =================================================================================================
HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_SingleBitExecution) {
  if (HT_LINUX) {
    HIP_SKIP_TEST("Disabled pending investigation of out-of-mask execution on gfx1250");
  }
  check_mask(range_mask(unit_count(1), 0, 1));
}

// =================================================================================================
HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_HalfMaskExecution) {
  const auto count = unit_count(2);
  check_mask(range_mask(count, 0, count / 2));
}

// =================================================================================================
HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_QuarterMaskExecution) {
  const auto count = unit_count(4);
  check_mask(range_mask(count, 0, count / 4));
}

// =================================================================================================
HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_SparseMaskExecution) {
  if (HT_LINUX) {
    HIP_SKIP_TEST("Disabled pending investigation of out-of-mask execution on gfx1250");
  }
  const auto count = unit_count(4);
  auto mask = range_mask(count, 0, 1);
  if (count > 32) {
    // Exercise both sides of the word boundary.
    HipTest::CuMask::set_bit(mask, 31);
    HipTest::CuMask::set_bit(mask, 32);
  } else {
    HipTest::CuMask::set_bit(mask, (count - 1) / 2);
    HipTest::CuMask::set_bit(mask, count - 1);
  }
  check_mask(mask);
}

// =================================================================================================
HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_DisjointMaskExecution) {
  const auto count = unit_count(4);
  const auto quarter = count / 4;
  MaskedStream first(range_mask(count, 0, quarter));
  MaskedStream last(range_mask(count, count - quarter, quarter));

  // Submit both probes before waiting. Each stream has its own expected mask.
  first.validator.launchStreamProbe(first.stream);
  last.validator.launchStreamProbe(last.stream);
  first.validator.collectAndValidate();
  last.validator.collectAndValidate();
}

// =================================================================================================
HIP_TEST_CASE(Unit_CuMaskExecutionValidator_CustomKernel) {
  const auto count = unit_count(4);
  auto expected = range_mask(count, 0, count / 2);
  MaskedStream masked(expected);
  expected.clear();  // The validator must retain its own copy.

  // Exercise a partial final wave in each 3D block, then reuse the buffer for just one wave.
  const dim3 grid(7, 3, 2), block(5, 7, 3);
  auto view = masked.validator.prepareWaveRecording(grid, block, masked.stream);
  instrumented_kernel<<<grid, block, 0, masked.stream>>>(view);
  HIP_CHECK(hipGetLastError());
  masked.validator.collectAndValidate();

  view = masked.validator.prepareWaveRecording(1, 1, masked.stream);
  instrumented_kernel<<<1, 1, 0, masked.stream>>>(view);
  HIP_CHECK(hipGetLastError());
  const auto observed = masked.validator.collectAndValidate();
  REQUIRE(HipTest::CountUniqueUnits(observed) == 1);
}

// =================================================================================================
HIP_TEST_CASE(Unit_CuMaskExecutionValidator_LegacyStream) {
  const auto count = unit_count(1);
  HipTest::CuMaskExecutionValidator validator;
  validator.setExpectedMask(range_mask(count, 0, count));
  validator.launchStreamProbe(hipStreamLegacy);
  validator.collectAndValidate();
}

#endif  // HT_AMD
