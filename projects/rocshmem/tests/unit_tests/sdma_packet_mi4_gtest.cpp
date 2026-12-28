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

// Encoding of the OSS7 (gfx1250) COPY_LINEAR_WAIT_SIGNAL packet: enabled blocks only, system scope.
// The host test runs on every GPU; the device test checks the gfx1250 build of the same builder.

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "../src/sdma/anvil_device.hpp"
#include "../src/util.hpp"

namespace {

constexpr uint64_t kSrc        = 0x0000123456789ab4ull;
constexpr uint64_t kDst        = 0x00007edcba987650ull;
constexpr long long kSize      = 4096;
constexpr uint64_t kSignal     = 0x00001111aaaa2228ull;
constexpr uint64_t kSignalData = 0x0000000300000001ull;
constexpr uint64_t kWait       = 0x00002222bbbb3330ull;
constexpr uint64_t kWaitRef    = 0x0000000500000007ull;
constexpr uint64_t kWaitMask   = 0xffffffff0000ffffull;

constexpr int kMaxDwords = 19;

// Index i encodes (wait, signal) = (i & 1, i >> 1).
struct EncodedPackets {
  int isOss7;
  uint32_t numDwords[4];
  uint32_t dw[4][kMaxDwords];
};

template <bool WAIT, bool SIGNAL>
__host__ __device__ void encodePacket(EncodedPackets* out) {
  auto pkt = sdma_anvil::CreateCopyWaitSignalPacketMI4<WAIT, SIGNAL>(
      reinterpret_cast<void*>(kSrc), reinterpret_cast<void*>(kDst), kSize,
      reinterpret_cast<uint64_t*>(kSignal), kSignalData, reinterpret_cast<uint64_t*>(kWait),
      kWaitRef, kWaitMask);
  constexpr int idx   = (WAIT ? 1 : 0) | (SIGNAL ? 2 : 0);
  constexpr int n     = sizeof(pkt) / sizeof(uint32_t);
  out->numDwords[idx] = n;
  for (int i = 0; i < n; i++) {
    out->dw[idx][i] = pkt.dw[i];
  }
}

__host__ __device__ void encodeAll(EncodedPackets* out) {
  encodePacket<false, false>(out);
  encodePacket<true, false>(out);
  encodePacket<false, true>(out);
  encodePacket<true, true>(out);
}

__global__ void encodePackets(EncodedPackets* out) {
#if SDMA_IS_OSS7
  out->isOss7 = 1;
  encodeAll(out);
#else
  out->isOss7 = 0;
#endif
}

uint32_t lo(uint64_t v) {
  return static_cast<uint32_t>(v);
}
uint32_t hi(uint64_t v) {
  return static_cast<uint32_t>(v >> 32);
}

std::vector<uint32_t> expectedPacket(bool wait, bool signal) {
  constexpr uint32_t sys = SDMA_MEMORY_SCOPE_SYS_MI4;
  std::vector<uint32_t> dw;
  dw.push_back(SDMA_OP_COPY | (SDMA_SUBOP_COPY_LINEAR_WAIT_SIGNAL_MI4 << 8) |
               (wait ? 1u << 30 : 0u) | (signal ? 1u << 31 : 0u));
  if (wait) {
    dw.insert(dw.end(), {SDMA_WAIT_FUNC_GEQ_MI4 | sys << 18, lo(kWait) & ~7u, hi(kWait),
                         lo(kWaitRef), hi(kWaitRef), lo(kWaitMask), hi(kWaitMask)});
  }
  dw.insert(dw.end(), {static_cast<uint32_t>(kSize - 1), sys << 18 | sys << 26, lo(kSrc), hi(kSrc),
                       lo(kDst), hi(kDst)});
  if (signal) {
    dw.insert(dw.end(), {SDMA_SIGNAL_OP_ADD64_MI4 | sys << 18, lo(kSignal) & ~7u, hi(kSignal),
                         lo(kSignalData), hi(kSignalData)});
  }
  return dw;
}

void expectEncoding(const EncodedPackets& out) {
  for (int idx = 0; idx < 4; idx++) {
    const bool wait                  = idx & 1;
    const bool signal                = idx & 2;
    const std::vector<uint32_t> want = expectedPacket(wait, signal);
    const std::vector<uint32_t> got(out.dw[idx], out.dw[idx] + out.numDwords[idx]);
    EXPECT_EQ(got, want) << "wait=" << wait << " signal=" << signal;
  }
  // With neither block the packet is the plain 7-DW COPY_LINEAR.
  EXPECT_EQ(out.numDwords[0] * sizeof(uint32_t), sizeof(SDMA_PKT_COPY_LINEAR));
}

}  // namespace

TEST(SdmaPacketMI4, CopyWaitSignalEmitsOnlyEnabledBlocks) {
  EncodedPackets out = {};
  encodeAll(&out);
  expectEncoding(out);
}

TEST(SdmaPacketMI4, CopyWaitSignalDeviceEncodingMatches) {
  EncodedPackets* out;
  CHECK_HIP(hipHostMalloc(&out, sizeof(*out), 0));
  *out        = {};
  out->isOss7 = -1;

  encodePackets<<<1, 1>>>(out);
  CHECK_HIP(hipDeviceSynchronize());
  ASSERT_NE(out->isOss7, -1);
  if (out->isOss7 == 0) {
    CHECK_HIP(hipHostFree(out));
    GTEST_SKIP() << "COPY_LINEAR_WAIT_SIGNAL_MI4 is placed on the ring only on OSS7 (gfx1250)";
  }
  expectEncoding(*out);
  CHECK_HIP(hipHostFree(out));
}
