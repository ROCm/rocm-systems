/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

#include <gtest/gtest.h>

#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <nccl.h>

#include "reshard_internal.h"

namespace {

/* The staging launch geometry comes from this warp size, and on AMD the call
 * also checks the loaded code object against it. */
TEST(StagingWarpSizeTest, MatchesDeviceAttributeOnEveryDevice) {
  int count = 0;
  ASSERT_EQ(cudaSuccess, cudaGetDeviceCount(&count));
  if (count == 0) GTEST_SKIP() << "no GPU";
  int savedDev = 0;
  ASSERT_EQ(cudaSuccess, cudaGetDevice(&savedDev));
  for (int dev = 0; dev < count; dev++) {
    ASSERT_EQ(cudaSuccess, cudaSetDevice(dev));
    int expected = 0;
    ASSERT_EQ(cudaSuccess, cudaDeviceGetAttribute(&expected, cudaDevAttrWarpSize, dev));
    for (int call = 0; call < 2; call++) {
      int warpSize = 0;
      ASSERT_EQ(ncclSuccess, stagingDeviceWarpSizeForTest(&warpSize)) << "device " << dev << " call " << call;
      EXPECT_EQ(expected, warpSize) << "device " << dev << " call " << call;
    }
  }
  ASSERT_EQ(cudaSuccess, cudaSetDevice(savedDev));
}

/* Every device on a single-arch node reports the same warp size, so matching
 * values alone cannot tell a per-device cache from a per-thread one. Check the
 * entries instead, on a fresh thread so no earlier test has filled them. */
TEST(StagingWarpSizeTest, CachesOneEntryPerDevice) {
  int count = 0;
  ASSERT_EQ(cudaSuccess, cudaGetDeviceCount(&count));
  if (count == 0) GTEST_SKIP() << "no GPU";

  struct Step {
    int expected = 0;
    ncclResult_t result = ncclInternalError;
    std::vector<int> before, after;
  };
  std::vector<Step> steps(count);
  std::thread worker([&] {
    for (int dev = 0; dev < count; dev++) {
      Step& s = steps[dev];
      if (cudaSetDevice(dev) != cudaSuccess ||
          cudaDeviceGetAttribute(&s.expected, cudaDevAttrWarpSize, dev) != cudaSuccess) {
        return;
      }
      for (int d = 0; d < count; d++) s.before.push_back(stagingCachedWarpSizeForTest(d));
      int warpSize = 0;
      s.result = stagingDeviceWarpSizeForTest(&warpSize);
      for (int d = 0; d < count; d++) s.after.push_back(stagingCachedWarpSizeForTest(d));
    }
  });
  worker.join();

  for (int dev = 0; dev < count; dev++) {
    const Step& s = steps[dev];
    ASSERT_EQ(ncclSuccess, s.result) << "device " << dev;
    for (int d = 0; d < count; d++) {
      EXPECT_EQ(d < dev ? steps[d].expected : 0, s.before[d]) << "before device " << dev << ", entry " << d;
      EXPECT_EQ(d <= dev ? steps[d].expected : 0, s.after[d]) << "after device " << dev << ", entry " << d;
    }
  }
  EXPECT_EQ(0, stagingCachedWarpSizeForTest(-1));
  EXPECT_EQ(0, stagingCachedWarpSizeForTest(1 << 20));
}

} // namespace
