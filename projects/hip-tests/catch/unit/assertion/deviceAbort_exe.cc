/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Helper process for device_abort.cc. Launches a kernel that stops the wave in the way named on
// the command line and reports what hipDeviceSynchronize returned, if the process survives.
//
//   deviceAbort_exe abort   kernel calls abort()          (s_trap 2)
//   deviceAbort_exe assert  kernel fails an assert()      (s_trap 2)
//   deviceAbort_exe trap    kernel executes s_trap 1      (a trap other than abort)
//
// The core file limit is set to 0 first, so no core files are written and the host abort cannot
// come from the core-file heuristic of the runtime.
//
// Exit codes: 0 if hipDeviceSynchronize returned hipErrorLaunchFailure, 1 for any other result,
// 2 for a usage or setup error. A process killed by a signal is reported by the parent.

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>

#include <sys/resource.h>

__global__ void AbortKernel() { abort(); }

__global__ void AssertKernel(int value) { assert(value == 1); }

__global__ void OtherTrapKernel() { __asm__ volatile("s_trap 1"); }

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("usage: %s abort|assert|trap\n", argv[0]);
    return 2;
  }

  const rlimit no_core = {0, 0};
  if (setrlimit(RLIMIT_CORE, &no_core) != 0) {
    std::printf("setrlimit(RLIMIT_CORE) failed\n");
    return 2;
  }

  const char* mode = argv[1];
  if (std::strcmp(mode, "abort") == 0) {
    AbortKernel<<<1, 1>>>();
  } else if (std::strcmp(mode, "assert") == 0) {
    AssertKernel<<<1, 1>>>(0);
  } else if (std::strcmp(mode, "trap") == 0) {
    OtherTrapKernel<<<1, 1>>>();
  } else {
    std::printf("unknown mode: %s\n", mode);
    return 2;
  }

  const hipError_t err = hipDeviceSynchronize();
  std::printf("hipDeviceSynchronize returned %s\n", hipGetErrorName(err));
  std::fflush(stdout);
  return err == hipErrorLaunchFailure ? 0 : 1;
}
