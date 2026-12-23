/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime.h>

// With the null terminator these strings take exactly 24, 40 and 56 bytes, so there is no padding
// after them.
__global__ void literal_format() {
  printf("23 characters, no args\n");
  printf("a literal format string, 39 characters\n");
  printf("a literal format string without args, 55 characters...\n");
}

// The format string is only known at run time, so the printf record holds the string itself.
__global__ void runtime_format(int sel, int value) {
  printf(sel ? "chosen at run time, 23\n" : "not used\n");
  printf(sel ? "run time, with a value: %d\n" : "not used %d\n", value);
}

int main() {
  // The runtime decodes one record at a time into a heap buffer. Repeat the launches so that a
  // write past the end of that buffer reaches heap metadata that is checked later.
  for (int i = 0; i < 100; i++) {
    literal_format<<<1, 1>>>();
    runtime_format<<<1, 1>>>(1, i);
    if (hipDeviceSynchronize() != hipSuccess) {
      return 1;
    }
  }
  return 0;
}
