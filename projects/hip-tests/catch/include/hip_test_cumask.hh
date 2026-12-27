/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hip_test_cumask_helpers.hh"

namespace HipTest {

/**
 * @brief Verify that every wave of a probe or custom kernel ran within the requested CU/WGP mask.
 *
 * The validator binds to the current device and reuses its cached CU/WGP mapping.
 * setExpectedMask() copies the exact words passed to hipExtStreamCreateWithCUMask(),
 * before any WGP expansion. It leaves the stream configuration unchanged.
 *
 * launchStreamProbe() measures only the probe itself. Use it to test a masked stream.
 * @code
 * HipTest::CuMaskExecutionValidator validator;
 * validator.setExpectedMask(mask);
 * validator.launchStreamProbe(stream);
 * auto probe_mask = validator.collectAndValidate();
 * @endcode
 *
 * To check your own kernel, call HipTest::RecordWaveSmid(view) in every thread
 * before divergence. Reuse the same validator and expected mask for the next launch.
 * @code
 * auto view = validator.prepareWaveRecording(grid, block, stream);
 * myKernel<<<grid, block, 0, stream>>>(data, view);
 * HIP_CHECK(hipGetLastError());
 * auto kernel_mask = validator.collectAndValidate();
 * auto active_units = HipTest::CountUniqueUnits(kernel_mask);
 * @endcode
 *
 * collectAndValidate() waits for the stream and returns the observed logical mask.
 * Any nonempty subset passes. Missing, unmappable or out-of-mask waves fail the test.
 * CountUniqueUnits() counts distinct CUs or WGPs visited. It cannot measure concurrency.
 * Use one validator per in-flight dispatch on the Catch test thread.
 */
class CuMaskExecutionValidator {
 public:
  using Mask = CuMask::Mask;
  /// Bind to the current HIP device and discover its CU/WGP topology if needed.
  CuMaskExecutionValidator()
      : device_id_(CuMask::CheckCuMaskEnvironment()),
        topology_(CuMask::GetOrDiscoverTopology(device_id_)) {}

  /// Check the mask width and padding, then copy the original HIP mask.
  void setExpectedMask(const Mask& mask) {
    REQUIRE_FALSE(wave_buffer_.pending());
    CuMask::CheckMaskSizeAndPadding(mask, topology_.bits.size());
    cu_mask_expected_ = mask;
  }

  /// Reset the wave buffer and return its view for one custom kernel launch.
  [[nodiscard]] CuMaskDeviceView prepareWaveRecording(dim3 grid, dim3 block, hipStream_t stream) {
    REQUIRE_FALSE(cu_mask_expected_.empty());
    return CuMask::PrepareWaveBuffer(device_id_, wave_buffer_, grid, block, stream);
  }

  /// Enqueue a standalone kernel that records one SMID per wave on the given stream.
  void launchStreamProbe(hipStream_t stream) {
    const auto view = prepareWaveRecording(1024, 256, stream);
    CuMask::LaunchCuMaskProbe(view, stream);
  }

  /// Wait for the stream, verify every wave ran within the mask, and return the observed bits.
  Mask collectAndValidate() {
    const auto smids = CuMask::ReadWaveSmids(device_id_, wave_buffer_);
    return CuMask::ValidateWavePlacement(topology_, cu_mask_expected_, smids);
  }

 private:
  const int device_id_;
  const CuMask::CuMaskTopology& topology_;
  Mask cu_mask_expected_;
  CuMask::WaveBuffer wave_buffer_;
};

}  // namespace HipTest
