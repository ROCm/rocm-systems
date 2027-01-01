/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <resource_guards.hh>

#include <algorithm>
#include <vector>

namespace {
constexpr unsigned kWidth = 16;
constexpr unsigned kHostPitch = 32;
constexpr unsigned kDevicePitch = 64;
constexpr unsigned kHostOffset = 4;
constexpr unsigned kDeviceOffset = 8;

struct Rectangle {
  unsigned* data;
  unsigned pitch;
};

__global__ void produceRows(Rectangle dst, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst.data[(i / kWidth) * dst.pitch + i % kWidth] = i + 1;
}

__global__ void consumeRows(Rectangle src, unsigned* out, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = src.data[(i / kWidth) * src.pitch + i % kWidth];
}
}  // namespace

HIP_TEST_CASE(Unit_hipMemcpy2DAsync_TallPinnedRows) {
  StreamGuard stream(Streams::withFlags, hipStreamNonBlocking);
  const bool crossStream = GENERATE(false, true);
  CAPTURE(crossStream);
  StreamGuard other(Streams::withFlags, hipStreamNonBlocking);
  const hipStream_t consumer = crossStream ? other.stream() : stream.stream();
  EventsGuard event(1);
  // Exercise an intervening record on one stream and a real producer-to-consumer
  // dependency across streams. The consumer must observe even the final partial tile.
  auto handoff = [&] {
    HIP_CHECK(hipEventRecord(event[0], stream.stream()));
    if (crossStream) {
      HIP_CHECK(hipStreamWaitEvent(consumer, event[0], 0));
    }
  };
  for (unsigned height : {16383u, 16384u, 16385u, 32767u}) {
    CAPTURE(height);
    const unsigned count = kWidth * height;
    const unsigned blocks = (count + 255) / 256;
    const size_t hostSize = (height + 1) * kHostPitch;
    const size_t deviceSize = (height + 1) * kDevicePitch;
    const size_t deviceBytes = deviceSize * sizeof(unsigned);
    LinearAllocGuard<unsigned> host(LinearAllocs::hipHostMalloc, hostSize * sizeof(unsigned));
    LinearAllocGuard<unsigned> device(LinearAllocs::hipMalloc, deviceBytes);
    LinearAllocGuard<unsigned> output(LinearAllocs::hipMalloc, count * sizeof(unsigned));
    const Rectangle rect{device.ptr() + kDeviceOffset, kDevicePitch};
    std::vector<unsigned> expectedHost(hostSize, 0xadadadadu);
    std::vector<unsigned> expectedDevice(deviceSize, 0x51515151u);
    std::vector<unsigned> actual(deviceSize);
    std::vector<unsigned> expectedOutput(count);
    const size_t hostPitch = kHostPitch * sizeof(unsigned);
    const size_t devicePitch = kDevicePitch * sizeof(unsigned);

    for (bool upload : {false, true}) {
      CAPTURE(upload);
      // Use a different payload in each direction to expose stale data.
      for (unsigned i = 0; i < count; ++i) {
        const unsigned value = upload ? ~i : i + 1;
        expectedHost[kHostOffset + (i / kWidth) * kHostPitch + i % kWidth] = value;
        expectedDevice[kDeviceOffset + (i / kWidth) * kDevicePitch + i % kWidth] = value;
        expectedOutput[i] = value;
      }

      HIP_CHECK(hipMemsetAsync(device.ptr(), 0x51, deviceBytes, stream.stream()));
      if (upload) {
        std::copy(expectedHost.begin(), expectedHost.end(), host.host_ptr());
        HIP_CHECK(hipMemcpy2DAsync(rect.data, devicePitch, host.host_ptr() + kHostOffset, hostPitch,
                                   kWidth * sizeof(unsigned), height, hipMemcpyHostToDevice,
                                   stream.stream()));
        handoff();
        hipLaunchKernelGGL(consumeRows, blocks, 256, 0, consumer, rect, output.ptr(), count);
        HIP_CHECK(hipGetLastError());
      } else {
        std::fill_n(host.host_ptr(), hostSize, 0xadadadadu);
        hipLaunchKernelGGL(produceRows, blocks, 256, 0, stream.stream(), rect, count);
        HIP_CHECK(hipGetLastError());
        handoff();
        HIP_CHECK(hipMemcpy2DAsync(host.host_ptr() + kHostOffset, hostPitch, rect.data, devicePitch,
                                   kWidth * sizeof(unsigned), height, hipMemcpyDeviceToHost,
                                   consumer));
      }
      HIP_CHECK(hipStreamSynchronize(consumer));

      // Check both allocations including the prefix, row padding and final guard.
      CHECK(std::equal(expectedHost.begin(), expectedHost.end(), host.host_ptr()));
      HIP_CHECK(hipMemcpy(actual.data(), device.ptr(), deviceBytes, hipMemcpyDeviceToHost));
      CHECK(std::equal(expectedDevice.begin(), expectedDevice.end(), actual.begin()));
      if (upload) {
        HIP_CHECK(hipMemcpy(actual.data(), output.ptr(), count * sizeof(unsigned),
                            hipMemcpyDeviceToHost));
        CHECK(std::equal(expectedOutput.begin(), expectedOutput.end(), actual.begin()));
      }
    }
  }
}

HIP_TEST_CASE(Unit_hipMemcpy2DAsync_TallPinnedAlignment) {
  constexpr size_t height = 16384;
  struct Layout {
    size_t width, hostOffset, deviceOffset, hostPitch, devicePitch;
  };
  // DWORD width, shifted starts, byte fallback and a tight row on one side.
  for (auto layout : {Layout{60, 16, 32, 128, 256}, Layout{64, 4, 8, 128, 256},
                      Layout{64, 1, 3, 128, 256}, Layout{60, 4, 8, 60, 68}}) {
    const auto [width, a, b, hp, dp] = layout;
    CAPTURE(width, a, b, hp, dp);
    const size_t hn = a + height * hp + 16;
    const size_t dn = b + height * dp + 16;
    LinearAllocGuard<unsigned char> host(LinearAllocs::hipHostMalloc, hn);
    LinearAllocGuard<unsigned char> device(LinearAllocs::hipMalloc, dn);
    StreamGuard stream(Streams::withFlags, hipStreamNonBlocking);
    for (bool upload : {true, false}) {
      CAPTURE(upload);
      std::vector<unsigned char> h(hn, 0xad), d(dn, 0x51), actual(dn);
      if (!upload) std::fill_n(host.host_ptr(), hn, 0xad);
      if (upload) {
        HIP_CHECK(hipMemcpy(device.ptr(), d.data(), dn, hipMemcpyHostToDevice));
      }
      for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
          const auto value = static_cast<unsigned char>(y + (y >> 8) + 17 * x + upload);
          h[a + y * hp + x] = d[b + y * dp + x] = value;
        }
      }
      if (upload) {
        std::copy(h.begin(), h.end(), host.host_ptr());
        HIP_CHECK(hipMemcpy2DAsync(device.ptr() + b, dp, host.host_ptr() + a, hp, width, height,
                                   hipMemcpyHostToDevice, stream.stream()));
      } else {
        HIP_CHECK(hipMemcpy(device.ptr(), d.data(), dn, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy2DAsync(host.host_ptr() + a, hp, device.ptr() + b, dp, width, height,
                                   hipMemcpyDeviceToHost, stream.stream()));
      }
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
      HIP_CHECK(hipMemcpy(actual.data(), device.ptr(), dn, hipMemcpyDeviceToHost));
      CHECK(std::equal(h.begin(), h.end(), host.host_ptr()));
      CHECK(std::equal(d.begin(), d.end(), actual.begin()));
    }
  }
}
