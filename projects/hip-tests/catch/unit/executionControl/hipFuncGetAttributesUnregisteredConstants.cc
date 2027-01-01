/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime.h>

#include "hipFuncGetAttributesConstantFixtures.hh"

namespace {
// Volatile reads keep the array allocated even though its initializer is known.
// Only device code refers to it, so it has no host-side variable registration.
static __constant__ volatile unsigned int device_only_constants[256] = {17};

__global__ void unregistered_constants_kernel(unsigned int* output, unsigned int index) {
  output[0] = device_only_constants[index % 256];
}
}  // namespace

const void* ConstantAttributeTest::UnregisteredConstantsKernel() {
  return reinterpret_cast<const void*>(unregistered_constants_kernel);
}
