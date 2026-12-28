/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Child of Unit_hipInit_Positive_AfterClearenv. Returns 0 when HIP initializes without an
// environment, 1 on a HIP error (printed to stderr). hipErrorNoDevice counts as initialized: a GPU
// model is selected by environment variables, so it is not found after clearenv().

#include <hip/hip_runtime.h>

#include <stdlib.h>

#include <iostream>

int main() {
  // glibc and musl set environ to NULL here.
  clearenv();

  hipError_t err = hipInit(0);
  if (err != hipSuccess && err != hipErrorNoDevice) {
    std::cerr << "hipInit failed: " << hipGetErrorString(err) << std::endl;
    return 1;
  }
  return 0;
}
