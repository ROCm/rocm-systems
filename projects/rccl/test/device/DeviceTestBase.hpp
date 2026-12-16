/*************************************************************************
 * Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#pragma once

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <vector>
#include <cstring>
#include <string>

#include "../common/TestChecks.hpp"
#include "nccl_device/rccl_arch.h"

namespace RcclUnitTesting
{

// RAII typed device memory buffer with host<->device transfer helpers.
// Standalone — no RCCL or NCCL dependencies.
template<typename T>
class DeviceBuffer {
public:
  T*     ptr   = nullptr;
  size_t count = 0;

  explicit DeviceBuffer(size_t n) : count(n) {
    HIP_EXPECT(hipMalloc(&ptr, n * sizeof(T)));
  }

  ~DeviceBuffer() { if (ptr) HIP_EXPECT(hipFree(ptr)); }

  DeviceBuffer(const DeviceBuffer&)            = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& o) noexcept : ptr(o.ptr), count(o.count) {
    o.ptr = nullptr;
  }

  void copyFrom(const std::vector<T>& h) {
    HIP_CHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  }

  void copyFrom(const T* src, size_t n) {
    HIP_CHECK(hipMemcpy(ptr, src, n * sizeof(T), hipMemcpyHostToDevice));
  }

  void upload(const T& val) {
    HIP_CHECK(hipMemcpy(ptr, &val, sizeof(T), hipMemcpyHostToDevice));
  }

  std::vector<T> copyTo() const {
    std::vector<T> h(count);
    HIP_EXPECT(hipMemcpy(h.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
    return h;
  }

  T download() const {
    T val;
    HIP_EXPECT(hipMemcpy(&val, ptr, sizeof(T), hipMemcpyDeviceToHost));
    return val;
  }

  void zero() { HIP_CHECK(hipMemset(ptr, 0, count * sizeof(T))); }
};

// std::vector<bool> has no contiguous data(); specialize for device bool buffers.
template<>
class DeviceBuffer<bool> {
public:
  bool*  ptr   = nullptr;
  size_t count = 0;

  explicit DeviceBuffer(size_t n) : count(n) {
    HIP_EXPECT(hipMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(bool)));
  }

  ~DeviceBuffer() {
    if (ptr) HIP_EXPECT(hipFree(ptr));
  }

  DeviceBuffer(const DeviceBuffer&)            = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& o) noexcept : ptr(o.ptr), count(o.count) {
    o.ptr = nullptr;
  }

  void copyFrom(const std::vector<bool>& h) {
    std::vector<uint8_t> raw(h.size());
    for (size_t i = 0; i < h.size(); ++i) raw[i] = h[i] ? 1 : 0;
    HIP_CHECK(hipMemcpy(ptr, raw.data(), raw.size() * sizeof(bool), hipMemcpyHostToDevice));
  }

  void copyFrom(const bool* src, size_t n) {
    HIP_CHECK(hipMemcpy(ptr, src, n * sizeof(bool), hipMemcpyHostToDevice));
  }

  void upload(const bool& val) {
    HIP_CHECK(hipMemcpy(ptr, &val, sizeof(bool), hipMemcpyHostToDevice));
  }

  std::vector<bool> copyTo() const {
    std::vector<uint8_t> raw(count);
    HIP_EXPECT(hipMemcpy(raw.data(), ptr, count * sizeof(bool), hipMemcpyDeviceToHost));
    std::vector<bool> h(count);
    for (size_t i = 0; i < count; ++i) h[i] = raw[i] != 0;
    return h;
  }

  bool download() const {
    bool val = false;
    HIP_EXPECT(hipMemcpy(&val, ptr, sizeof(bool), hipMemcpyDeviceToHost));
    return val;
  }

  void zero() { HIP_CHECK(hipMemset(ptr, 0, count * sizeof(bool))); }
};

// Base test fixture: selects GPU 0 and provides launch helpers.
class DeviceTestBase : public ::testing::Test {
protected:
  void SetUp() override { ASSERT_EQ(hipSetDevice(0), hipSuccess); }

  static constexpr int kDefaultBlockSize = 256;

  static dim3 gridFor(size_t n, int blockSize = kDefaultBlockSize) {
    return dim3(static_cast<unsigned>((n + blockSize - 1) / blockSize));
  }

  void syncAndCheck() {
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
  }

  // Prefix match, so gfx1250 strict counts too.
  static bool isGfx1250(int device = 0) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
    return std::string(prop.gcnArchName).rfind("gfx1250", 0) == 0;
  }

  // The arches device code compiles for under RCCL_IS_GFX125X(). Use this, not isGfx1250(), when
  // checking a device-side macro; isGfx1250() matches host policy, which still keys on gfx1250.
  static bool isGfx125x(int device = 0) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
    const std::string arch(prop.gcnArchName);
    for (const char* name : {RCCL_GFX125X_ARCH_NAMES}) {
      if (arch.rfind(name, 0) == 0) return true;
    }
    return false;
  }
};

} // namespace RcclUnitTesting
