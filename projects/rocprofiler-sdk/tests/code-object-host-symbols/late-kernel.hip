// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include <hip/hip_runtime.h>

// Only the registration of this name matters; the test never launches the kernel.
extern "C" __global__ void
copyA()
{}
