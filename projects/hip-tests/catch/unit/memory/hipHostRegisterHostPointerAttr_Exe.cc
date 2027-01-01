/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Standalone helper spawned by Unit_hipHostRegister_CanUseHostPointerAttribute (see
// hipHostRegister.cc). The parent chooses HSA_USE_SVM, which is only read when the runtime
// initializes, and then checks this program's exit code.
//
// On every visible device, hipDeviceAttributeCanUseHostPointerForRegisteredMem must be set exactly
// when hipHostRegister maps the memory at the host address. Where it is set, a kernel must be able
// to read and write the memory through the host pointer.
//
// Not a Catch test binary: plain main(), consistent with the other *_Exe helpers in this directory.
// Exit code: 1 on success, 0 on any failure.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

constexpr int kElems = 4096;

__global__ void AddOne(int* ptr, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    ptr[i] += 1;
  }
}

namespace {

bool Check(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    fprintf(stderr, "%s failed: %s\n", what, hipGetErrorString(err));
    return false;
  }
  return true;
}

bool CheckDevice(int device, int* host, int expected) {
  int attr = -1;
  void* mapped = nullptr;
  if (!Check(hipSetDevice(device), "hipSetDevice") ||
      !Check(
          hipDeviceGetAttribute(&attr, hipDeviceAttributeCanUseHostPointerForRegisteredMem, device),
          "hipDeviceGetAttribute") ||
      !Check(hipHostGetDevicePointer(&mapped, host, 0), "hipHostGetDevicePointer")) {
    return false;
  }

  const bool sameAddress = mapped == host;
  printf("device %d: attribute %d, host %p, device pointer %p\n", device, attr,
         static_cast<void*>(host), mapped);
  if ((attr != 0) != sameAddress) {
    fprintf(stderr, "device %d: the attribute does not match the mapping\n", device);
    return false;
  }

  // Without the attribute the host pointer is not valid on the device, so use the mapped one.
  AddOne<<<kElems / 64, 64>>>(sameAddress ? host : static_cast<int*>(mapped), kElems);
  if (!Check(hipGetLastError(), "kernel launch") ||
      !Check(hipDeviceSynchronize(), "hipDeviceSynchronize")) {
    return false;
  }
  for (int i = 0; i < kElems; ++i) {
    if (host[i] != expected) {
      fprintf(stderr, "device %d: element %d is %d, expected %d\n", device, i, host[i], expected);
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  int numDevices = 0;
  if (!Check(hipGetDeviceCount(&numDevices), "hipGetDeviceCount")) return 0;

  std::vector<int> buf(kElems, 0);
  if (!Check(hipHostRegister(buf.data(), kElems * sizeof(int), hipHostRegisterDefault),
             "hipHostRegister")) {
    return 0;
  }
  bool ok = numDevices > 0;
  for (int device = 0; ok && device < numDevices; ++device) {
    ok = CheckDevice(device, buf.data(), device + 1);
  }
  ok = Check(hipHostUnregister(buf.data()), "hipHostUnregister") && ok;
  return ok ? 1 : 0;
}
