/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Standalone helper spawned by the Unit_BlitProgramCache tests (see hipBlitProgramCache.cc).
//
// The HIP runtime builds its internal copy and fill (blit) kernels when a process creates its
// first queue, either from source or from the code object an earlier process saved in the blit
// program cache. The parent chooses which by setting the cache's environment variables before
// spawning this program. Either way the kernels must work, so this program uses them and checks
// the results:
//   - a host-to-device copy small enough to go through the blit copy kernel;
//   - a device fill, which goes through the blit fill kernel;
//   - a device-to-device copy;
//   - device-to-host copies to read the results back.
//
// Not a Catch test binary: plain main(), consistent with the other *_Exe helpers in this
// directory. Exit code: 1 on success, 0 on any failure.

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// Small enough that the runtime copies it with the blit kernel rather than a copy engine.
constexpr size_t kBytes = 16 * 1024;

bool Check(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    fprintf(stderr, "%s failed: %s\n", what, hipGetErrorString(err));
    return false;
  }
  return true;
}

}  // namespace

int main() {
  std::vector<unsigned char> pattern(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    pattern[i] = static_cast<unsigned char>((i * 7 + 3) & 0xff);
  }
  std::vector<unsigned char> readback(kBytes, 0);

  unsigned char* first = nullptr;
  unsigned char* second = nullptr;
  if (!Check(hipMalloc(&first, kBytes), "hipMalloc") ||
      !Check(hipMalloc(&second, kBytes), "hipMalloc")) {
    return 0;
  }

  // Host to device, then back.
  if (!Check(hipMemcpy(first, pattern.data(), kBytes, hipMemcpyHostToDevice), "hipMemcpy H2D") ||
      !Check(hipMemcpy(readback.data(), first, kBytes, hipMemcpyDeviceToHost), "hipMemcpy D2H")) {
    return 0;
  }
  if (memcmp(pattern.data(), readback.data(), kBytes) != 0) {
    fprintf(stderr, "host-to-device copy read back different data\n");
    return 0;
  }

  // Device to device, then back.
  if (!Check(hipMemcpy(second, first, kBytes, hipMemcpyDeviceToDevice), "hipMemcpy D2D") ||
      !Check(hipDeviceSynchronize(), "hipDeviceSynchronize") ||
      !Check(hipMemcpy(readback.data(), second, kBytes, hipMemcpyDeviceToHost), "hipMemcpy D2H")) {
    return 0;
  }
  if (memcmp(pattern.data(), readback.data(), kBytes) != 0) {
    fprintf(stderr, "device-to-device copy read back different data\n");
    return 0;
  }

  // Fill, then back.
  if (!Check(hipMemset(first, 0xA7, kBytes), "hipMemset") ||
      !Check(hipMemcpy(readback.data(), first, kBytes, hipMemcpyDeviceToHost), "hipMemcpy D2H")) {
    return 0;
  }
  for (size_t i = 0; i < kBytes; ++i) {
    if (readback[i] != 0xA7) {
      fprintf(stderr, "fill read back 0x%02x at byte %zu\n", readback[i], i);
      return 0;
    }
  }

  if (!Check(hipFree(first), "hipFree") || !Check(hipFree(second), "hipFree")) {
    return 0;
  }
  return 1;
}
