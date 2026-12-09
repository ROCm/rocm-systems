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

// Hardware test for the LINEAR_LARGE_SUB_WINDOW SDMA packet
// (CreateLargeSubWindowCopyPacket / putSubWindow in src/sdma/anvil_device.hpp):
// posts real packets on an Anvil SDMA queue and checks that exactly the box
// lands, byte for byte, with padding untouched. Pins down the field encoding
// (byte units; pitch, slice pitch and rect all minus one).

#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "../src/sdma/anvil.hpp"

namespace {

struct Box {
  uint32_t rectX, rectY, rectZ;
  uint32_t srcPitch, dstPitch;
  uint64_t srcSlicePitch, dstSlicePitch;
  size_t srcOff, dstOff;
};

// Every thread posts one box (multi-producer queue), thread 0 then drains it.
__global__ void kernelPutSubWindows(sdma_anvil::SdmaQueueDeviceHandle* h, char* dst, const char* src,
                                    const Box* boxes, int nBoxes) {
  const int t = threadIdx.x;
  if (t < nBoxes) {
    const Box b = boxes[t];
    sdma_anvil::SubWindow w{b.rectX, b.rectY, b.rectZ, b.srcPitch, b.dstPitch, b.srcSlicePitch, b.dstSlicePitch};
    sdma_anvil::putSubWindow(*h, dst + b.dstOff, src + b.srcOff, w);
  }
  __syncthreads();
  if (t == 0) sdma_anvil::quiet(*h);
}

class SdmaSubWindowTest : public ::testing::Test {
 protected:
  static constexpr size_t kBytes = 1 << 20;

  void SetUp() override {
    int nDev = 0;
    if (hipGetDeviceCount(&nDev) != hipSuccess || nDev < 1) GTEST_SKIP() << "no GPU";
    srcDev_ = 0;
    dstDev_ = nDev > 1 ? 1 : 0;
    auto& lib = sdma_anvil::AnvilLib::getInstance();
    lib.init();
    ASSERT_EQ(hipSetDevice(srcDev_), hipSuccess);
    if (dstDev_ != srcDev_) {
      // Already enabled by an earlier test is fine; clear the sticky error either way.
      (void)hipDeviceEnablePeerAccess(dstDev_, 0);
      (void)hipGetLastError();
    }
    if (!lib.connect(srcDev_, dstDev_, 1)) GTEST_SKIP() << "no SDMA queue for " << srcDev_ << "->" << dstDev_;
    sdma_anvil::SdmaQueue* q = lib.getSdmaQueue(srcDev_, dstDev_, 0);
    if (q == nullptr || !q->valid()) GTEST_SKIP() << "SDMA queue not valid";
    handle_ = q->deviceHandle();

    ASSERT_EQ(hipMalloc(&src_, kBytes), hipSuccess);
    ASSERT_EQ(hipSetDevice(dstDev_), hipSuccess);
    ASSERT_EQ(hipMalloc(&dst_, kBytes), hipSuccess);
    ASSERT_EQ(hipSetDevice(srcDev_), hipSuccess);
    ASSERT_EQ(hipMalloc(&boxes_, 1024 * sizeof(Box)), hipSuccess);
    srcHost_.resize(kBytes);
    for (size_t i = 0; i < kBytes; ++i) srcHost_[i] = static_cast<char>(i * 7 + 3);
    ASSERT_EQ(hipMemcpy(src_, srcHost_.data(), kBytes, hipMemcpyHostToDevice), hipSuccess);
  }

  void TearDown() override {
    if (src_) (void)hipFree(src_);
    if (dst_) (void)hipFree(dst_);
    if (boxes_) (void)hipFree(boxes_);
  }

  // Posts the boxes (one per thread), then compares the whole destination
  // against a host reference: box bytes copied, everything else still zero.
  void runAndCheck(const std::vector<Box>& boxes) {
    ASSERT_EQ(hipSetDevice(dstDev_), hipSuccess);
    ASSERT_EQ(hipMemset(dst_, 0, kBytes), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_EQ(hipSetDevice(srcDev_), hipSuccess);
    ASSERT_EQ(hipMemcpy(boxes_, boxes.data(), boxes.size() * sizeof(Box), hipMemcpyHostToDevice), hipSuccess);
    const int n = static_cast<int>(boxes.size());
    kernelPutSubWindows<<<1, n < 64 ? 64 : n>>>(handle_, dst_, src_, boxes_, n);
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    std::vector<char> want(kBytes, 0), got(kBytes);
    for (const Box& b : boxes)
      for (size_t z = 0; z < b.rectZ; ++z)
        for (size_t y = 0; y < b.rectY; ++y)
          for (size_t x = 0; x < b.rectX; ++x)
            want[b.dstOff + z * b.dstSlicePitch + y * b.dstPitch + x] =
                srcHost_[b.srcOff + z * b.srcSlicePitch + y * b.srcPitch + x];
    ASSERT_EQ(hipMemcpy(got.data(), dst_, kBytes, hipMemcpyDeviceToHost), hipSuccess);
    for (size_t i = 0; i < kBytes; ++i) {
      ASSERT_EQ(got[i], want[i]) << "byte " << i;
    }
  }

  int srcDev_{0}, dstDev_{0};
  sdma_anvil::SdmaQueueDeviceHandle* handle_{nullptr};
  char* src_{nullptr};
  char* dst_{nullptr};
  Box* boxes_{nullptr};
  std::vector<char> srcHost_;
};

TEST_F(SdmaSubWindowTest, TwoD) {
  runAndCheck({{24, 5, 1, 28, 40, 0, 0, 8, 16}});
}

TEST_F(SdmaSubWindowTest, ThreeD) {
  runAndCheck({{8, 4, 3, 8, 10, 40, 50, 0, 0}});
  runAndCheck({{100, 3, 2, 150, 200, 1000, 2000, 5, 9}});
}

TEST_F(SdmaSubWindowTest, OddWidthsAndPitches) {
  runAndCheck({{3, 7, 1, 5, 7, 0, 0, 1, 3}});
}

TEST_F(SdmaSubWindowTest, ManyTinyRows) {
  runAndCheck({{2, 1000, 1, 2, 4, 0, 0, 0, 0}});
}

TEST_F(SdmaSubWindowTest, WideRows) {
  runAndCheck({{4096, 8, 1, 8192, 4096 + 64, 0, 0, 0, 0}});
}

TEST_F(SdmaSubWindowTest, MultiProducer) {
  // 256 threads each post a disjoint 96 B x 7-row box into the same queue.
  std::vector<Box> boxes;
  for (uint32_t t = 0; t < 256; ++t) {
    boxes.push_back({96, 7, 1, 128, 160, 0, 0, size_t(t) * 7 * 128, size_t(t) * 7 * 160});
  }
  runAndCheck(boxes);
}

}  // namespace
