/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <resource_guards.hh>

#include <algorithm>
#include <vector>

HIP_TEST_CASE(Unit_hipMemcpy3DAsync_DeepPinnedPlanes) {
  constexpr size_t width = 1024, height = 8;
  constexpr size_t a = 16, b = 32;
  StreamGuard stream(Streams::withFlags, hipStreamNonBlocking);
  struct Layout {
    size_t hostPitch, devicePitch, hostRows, deviceRows;
  };
  for (auto layout : {Layout{width, width, height, height}, Layout{1088, 1216, height, height},
                      Layout{1088, 1216, 10, 11}}) {
    const auto [hp, dp, hr, dr] = layout;
    const size_t hs = hp * hr, ds = dp * dr;
    for (size_t depth : {2047, 2048, 2049}) {
      CAPTURE(hp, dp, hr, dr, depth);
      const size_t hn = a + hs * depth + 16, dn = b + ds * depth + 16;
      LinearAllocGuard<unsigned char> host(LinearAllocs::hipHostMalloc, hn);
      LinearAllocGuard<unsigned char> device(LinearAllocs::hipMalloc, dn);
      for (bool upload : {true, false}) {
        CAPTURE(upload);
        std::vector<unsigned char> h(hn, 0xad), d(dn, 0x51), actual(dn);
        if (upload) {
          HIP_CHECK(hipMemcpy(device.ptr(), d.data(), dn, hipMemcpyHostToDevice));
        } else {
          std::fill_n(host.host_ptr(), hn, 0xad);
        }
        for (size_t z = 0; z < depth; ++z) {
          for (size_t y = 0; y < height; ++y) {
            auto* row = h.data() + a + z * hs + y * hp;
            std::fill_n(row, width, static_cast<unsigned char>(z + y * 31 + upload));
            row[0] = static_cast<unsigned char>(z >> 8);
            row[16] ^= 0x5a;
            std::copy_n(row, width, d.data() + b + z * ds + y * dp);
          }
        }
        auto cpu = make_hipPitchedPtr(host.host_ptr() + a, hp, width, hr);
        auto gpu = make_hipPitchedPtr(device.ptr() + b, dp, width, dr);
        if (upload) {
          std::copy(h.begin(), h.end(), host.host_ptr());
        } else {
          HIP_CHECK(hipMemcpy(device.ptr(), d.data(), dn, hipMemcpyHostToDevice));
        }
        hipMemcpy3DParms params{};
        params.srcPtr = upload ? cpu : gpu;
        params.dstPtr = upload ? gpu : cpu;
        params.kind = upload ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost;
        params.extent = make_hipExtent(width, height, depth);
        HIP_CHECK(hipMemcpy3DAsync(&params, stream.stream()));
        HIP_CHECK(hipStreamSynchronize(stream.stream()));
        HIP_CHECK(hipMemcpy(actual.data(), device.ptr(), dn, hipMemcpyDeviceToHost));
        CHECK(std::equal(h.begin(), h.end(), host.host_ptr()));
        CHECK(std::equal(d.begin(), d.end(), actual.begin()));
      }
    }
  }
}
