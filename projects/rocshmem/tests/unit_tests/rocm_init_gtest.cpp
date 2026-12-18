/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#include "gtest/gtest.h"

#include "../src/util.hpp"

using namespace rocshmem;

// rocm_init fills device_properties once per device, even when called again
// before rocm_fini (RO with unique-ID initialization does). rocm_fini empties
// it so that the next rocm_init (re-initialization) fills it again.
TEST(RocmInitTest, fills_device_properties_once_per_init) {
  int device_count = 0;
  CHECK_HIP(hipGetDeviceCount(&device_count));
  ASSERT_GT(device_count, 0);
  ASSERT_TRUE(device_properties.empty());

  ASSERT_EQ(rocm_init(), 0);
  EXPECT_EQ(device_properties.size(), static_cast<size_t>(device_count));

  ASSERT_EQ(rocm_init(), 0);
  EXPECT_EQ(device_properties.size(), static_cast<size_t>(device_count));

  rocm_fini();
  EXPECT_TRUE(device_properties.empty());

  ASSERT_EQ(rocm_init(), 0);
  EXPECT_EQ(device_properties.size(), static_cast<size_t>(device_count));

  rocm_fini();
  EXPECT_TRUE(device_properties.empty());
}
