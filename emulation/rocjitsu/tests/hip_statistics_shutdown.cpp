// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <string_view>
#include <unistd.h>

__global__ void write_result(int *result) { *result = 42; }

int main(int argc, char **argv) {
  if (argc == 4 && std::string_view(argv[1]) == "kfd") {
    const int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (fd < 0) {
      return 98;
    }
    if (std::string_view(argv[2]) == "close" && close(fd) != 0) {
      return 99;
    }
    return std::string_view(argv[3]) == "fail" ? 7 : 0;
  }
  int *device = nullptr;
  if (hipMalloc(&device, sizeof(int)) != hipSuccess) {
    return 1;
  }
  write_result<<<1, 1>>>(device);
  if (hipGetLastError() != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
    return 2;
  }
  int result = 0;
  if (hipMemcpy(&result, device, sizeof(result), hipMemcpyDeviceToHost) != hipSuccess ||
      result != 42) {
    return 3;
  }
  if (hipFree(device) != hipSuccess) {
    return 4;
  }
  if (argc > 1 && std::string_view(argv[1]) == "reset" && hipDeviceReset() != hipSuccess) {
    return 5;
  }
  return 0;
}
