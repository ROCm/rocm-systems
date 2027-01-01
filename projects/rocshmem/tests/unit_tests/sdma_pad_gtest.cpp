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

// ROCM-37570 padding: runs the real put on a queue in host memory and decodes the ring, no engine.

#include <cstdint>
#include <cstring>
#include <string>

#include "gtest/gtest.h"
#include "../src/sdma/anvil_device.hpp"
#include "../src/util.hpp"

namespace {

using sdma_anvil::SDMA_PAD_ALIGN;
using sdma_anvil::SDMA_PAD_MIN_COPY_BYTES;
using sdma_anvil::SDMA_QUEUE_SIZE;
using sdma_anvil::SdmaQueueDeviceHandle;
using sdma_anvil::SdmaQueueSingleProducerDeviceHandle;

constexpr uint64_t kCopyBytes   = sizeof(SDMA_PKT_COPY_LINEAR);
constexpr uint64_t kAtomicBytes = sizeof(SDMA_PKT_ATOMIC);
constexpr uint64_t kSrc         = 0x123456789000;
constexpr uint64_t kDst         = 0x2468ACF13000;
constexpr uint64_t kSignal      = 0x3579BDF24000;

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
__global__ void run_put(SdmaQueueDeviceHandle* handle, size_t size, bool with_signal) {
  auto& h = *static_cast<Handle*>(handle);
  if (with_signal) {
    sdma_anvil::putSignal(h, reinterpret_cast<void*>(kDst), reinterpret_cast<void*>(kSrc), size,
                          reinterpret_cast<uint64_t*>(kSignal));
  } else {
    sdma_anvil::put(h, reinterpret_cast<void*>(kDst), reinterpret_cast<void*>(kSrc), size);
  }
}

class SdmaPad : public ::testing::Test {
 protected:
  void SetUp() override {
    hipDeviceProp_t prop;
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    CHECK_HIP(hipSetDevice(0));
    const std::string arch = prop.gcnArchName;
    pads_                  = arch.rfind("gfx942", 0) == 0 || arch.rfind("gfx950", 0) == 0;
    CHECK_HIP(hipHostMalloc(&q_, sizeof(FakeQueue), 0));
  }

  void TearDown() override { CHECK_HIP(hipHostFree(q_)); }

  // Submits one put at write index `start` and checks everything between start and the new wptr.
  template <typename Handle>
  void check(uint64_t start, size_t size, bool with_signal) {
    SCOPED_TRACE("start=" + std::to_string(start) + " size=" + std::to_string(size) +
                 " signal=" + std::to_string(with_signal));
    std::memset(q_->ring, 0xFF, sizeof(q_->ring));
    q_->rptr = q_->wptr = q_->doorbell = q_->cached_wptr = q_->committed_wptr = start;
    q_->handle = {q_->ring,         &q_->rptr,           &q_->wptr, &q_->doorbell,
                  &q_->cached_wptr, &q_->committed_wptr, start,     start};

    run_put<Handle><<<1, 1>>>(&q_->handle, size, with_signal);
    CHECK_HIP(hipDeviceSynchronize());

    const uint64_t end = q_->wptr;
    ASSERT_EQ(q_->doorbell, end);
    ASSERT_EQ(q_->cached_wptr, end);

    // NOPs, then the packets, and nothing after them.
    uint64_t at = start;
    while (at < end && (dword(at) & 0xFF) == SDMA_OP_NOP) {
      const uint64_t bytes = (((dword(at) >> 16) & 0x3FFF) + 1) * sizeof(uint32_t);
      ASSERT_LE(at % SDMA_QUEUE_SIZE + bytes, SDMA_QUEUE_SIZE) << "NOP crosses the end of the ring";
      at += bytes;
    }
    const uint64_t packets = kCopyBytes + (with_signal ? kAtomicBytes : 0);
    ASSERT_EQ(at + packets, end);
    ASSERT_LE(at % SDMA_QUEUE_SIZE + packets, SDMA_QUEUE_SIZE)
        << "packets cross the end of the ring";

    EXPECT_EQ(dword(at) & 0xFFFF, SDMA_OP_COPY | (SDMA_SUBOP_COPY_LINEAR << 8));
    EXPECT_EQ(dword(at + 4) & 0x3FFFFFFF, size - 1);
    EXPECT_EQ(qword(at + 12), kSrc);
    EXPECT_EQ(qword(at + 20), kDst);
    if (with_signal) {
      EXPECT_EQ(dword(at + kCopyBytes) & 0xFF, SDMA_OP_ATOMIC);
      EXPECT_EQ(qword(at + kCopyBytes + 4), kSignal);
    }

    // Bytes the NOPs would take without the workaround: only the rest of the ring on a wrap.
    const uint64_t room = SDMA_QUEUE_SIZE - start % SDMA_QUEUE_SIZE;
    if (pads_ && size >= SDMA_PAD_MIN_COPY_BYTES) {
      EXPECT_EQ(end % SDMA_PAD_ALIGN, 0u) << "a long copy must end 32-byte aligned";
      EXPECT_LT(at - start, at / SDMA_QUEUE_SIZE == start / SDMA_QUEUE_SIZE
                                ? SDMA_PAD_ALIGN
                                : room + SDMA_PAD_ALIGN);
    } else {
      EXPECT_EQ(at - start, packets > room ? room : 0);
    }
  }

  template <typename Handle>
  void sweep() {
    for (bool with_signal : {false, true}) {
      // gfx1250 fuses the signal into the copy packet, which this decoder does not read.
      if (with_signal && !pads_)
        continue;
      for (size_t size :
           {size_t{4}, SDMA_PAD_MIN_COPY_BYTES - 1, SDMA_PAD_MIN_COPY_BYTES, size_t{1} << 20}) {
        for (uint64_t start = 0; start < 32; start += 4) {
          check<Handle>(start, size, with_signal);
        }
        for (uint64_t start = SDMA_QUEUE_SIZE - 128; start < SDMA_QUEUE_SIZE; start += 4) {
          check<Handle>(start, size, with_signal);
        }
      }
    }
  }

  uint32_t dword(uint64_t index) const { return q_->ring[index % SDMA_QUEUE_SIZE / 4]; }
  uint64_t qword(uint64_t index) const {
    return dword(index) | static_cast<uint64_t>(dword(index + 4)) << 32;
  }

  FakeQueue* q_ = nullptr;
  bool pads_    = false;
};

TEST_F(SdmaPad, LongCopiesEndAligned) {
  sweep<SdmaQueueDeviceHandle>();
}

TEST_F(SdmaPad, LongCopiesEndAlignedSingleProducer) {
  sweep<SdmaQueueSingleProducerDeviceHandle>();
}

}  // namespace
