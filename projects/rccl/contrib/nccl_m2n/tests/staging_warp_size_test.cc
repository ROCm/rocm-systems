/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

#include <gtest/gtest.h>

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

} // namespace
