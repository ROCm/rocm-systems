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

// Runs the real SDMA put across the end of the ring, on a queue whose ring, pointers and doorbell
// are plain host memory. No SDMA engine is involved.

#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>

#include "gtest/gtest.h"
#include "../src/sdma/anvil_device.hpp"
#include "../src/util.hpp"

namespace {

using sdma_anvil::SDMA_QUEUE_SIZE;
using sdma_anvil::SdmaQueueDeviceHandle;
using sdma_anvil::SdmaQueueSingleProducerDeviceHandle;

constexpr uint64_t kCopyBytes = sizeof(SDMA_PKT_COPY_LINEAR);

struct FakeQueue {
  SdmaQueueDeviceHandle handle;
  HSAuint64 rptr;
  HSAuint64 wptr;
  HSAuint64 doorbell;
  uint64_t cached_wptr;
  uint64_t committed_wptr;
  alignas(64) uint32_t ring[SDMA_QUEUE_SIZE / sizeof(uint32_t)];
};

template <typename Handle>
__global__ void run_puts(SdmaQueueDeviceHandle* handle, int count) {
  for (int i = 0; i < count; i++) {
    sdma_anvil::put(*static_cast<Handle*>(handle), reinterpret_cast<void*>(0x2000),
                    reinterpret_cast<void*>(0x1000), 4);
  }
}

class SdmaRingWrap : public ::testing::Test {
 protected:
  void SetUp() override {
    CHECK_HIP(hipSetDevice(0));
    // Coherent, so the kernel sees the host's write that releases a stuck put.
    CHECK_HIP(hipHostMalloc(&q_, sizeof(FakeQueue), hipHostMallocCoherent));
  }

  void TearDown() override { CHECK_HIP(hipHostFree(q_)); }

  // Starts with room for one copy and 4 more bytes, so the second put has to wrap. The indices are
  // set only once, as when the queue is created: a put must leave them right for the next one.
  template <typename Handle>
  void check() {
    const uint64_t start = SDMA_QUEUE_SIZE - kCopyBytes - 4;
    std::memset(q_->ring, 0xFF, sizeof(q_->ring));
    q_->rptr = q_->wptr = q_->doorbell = q_->cached_wptr = q_->committed_wptr = start;
    q_->handle = {q_->ring,         &q_->rptr,           &q_->wptr, &q_->doorbell,
                  &q_->cached_wptr, &q_->committed_wptr, start,     start};

    run_puts<Handle><<<1, 1>>>(&q_->handle, 2);

    // Let a stuck kernel finish, so that a regression fails instead of hanging the whole run.
    bool stuck          = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (hipStreamQuery(nullptr) == hipErrorNotReady) {
      if (!stuck && std::chrono::steady_clock::now() > deadline) {
        stuck = true;
        __atomic_store_n(&q_->committed_wptr, __atomic_load_n(&q_->wptr, __ATOMIC_SEQ_CST),
                         __ATOMIC_SEQ_CST);
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    CHECK_HIP(hipDeviceSynchronize());
    ASSERT_FALSE(stuck) << "the put that wraps the ring waited for committedWptr";

    const uint64_t end = SDMA_QUEUE_SIZE + kCopyBytes;
    EXPECT_EQ(q_->wptr, end);
    EXPECT_EQ(q_->doorbell, end);
    EXPECT_EQ(q_->cached_wptr, end);
    EXPECT_EQ(q_->handle.maxWritePtr, end);
    const uint32_t copy = SDMA_OP_COPY | (SDMA_SUBOP_COPY_LINEAR << 8);
    EXPECT_EQ(dword(start) & 0xFFFF, copy);
    EXPECT_EQ(dword(start + kCopyBytes), 0u) << "the rest of the ring must be a NOP";
    EXPECT_EQ(dword(SDMA_QUEUE_SIZE) & 0xFFFF, copy);
  }

  uint32_t dword(uint64_t index) const { return q_->ring[index % SDMA_QUEUE_SIZE / 4]; }

  FakeQueue* q_ = nullptr;
};

TEST_F(SdmaRingWrap, Shared) {
  check<SdmaQueueDeviceHandle>();
}

TEST_F(SdmaRingWrap, SingleProducer) {
  check<SdmaQueueSingleProducerDeviceHandle>();
}

}  // namespace
