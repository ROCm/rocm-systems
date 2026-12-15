/*
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
*/

/*
Fixture for Unit_FatBin_NoCompatibleCodeObject_ReturnsInvalidImage and
Unit_FatBin_NoCompatibleCodeObject_LateDlopen.

Both the device-only module and the shared library target gfx900 and gfx906
only (two Vega archs), producing a multi-entry offload bundle. Loaded on
any non-Vega device, no bundle entry matches the device's ISA, which drives
FatBinaryInfo::ExtractFatBinaryUsingCOMGR through its "no compatible code object"
else-branch and must return hipErrorInvalidImage.
*/

#include <hip/hip_runtime.h>

static __managed__ int managedValue = 42;

extern "C" int* mismatch_managed_address() { return &managedValue; }

extern "C" __global__ void mismatch_kernel(int* out) { *out = 1; }
