/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Link-time stand-ins for the __global__ kernels of src/device/common.cu. Do not include the kernel's header here:
// the kernel is __global__ there and a host definition cannot overload it.

#include <cstdint>

struct IbCastSigBatchArgs {
  uint64_t unused;
};
void IbCastSigApplyKernel(IbCastSigBatchArgs, int) {}
