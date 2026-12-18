/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef GIN_SIGNAL_BATCH_H_
#define GIN_SIGNAL_BATCH_H_

#include <stdint.h>

// Batch of 64-bit adds to GPU signal cells, applied by IbCastSigApplyKernel (src/device/common.cu).
#define IBCAST_SIG_BATCH_MAX 32

struct IbCastSigEnt {
  uint64_t addr;  // device address of the 64-bit signal cell
  uint64_t add;
};

struct IbCastSigBatchArgs {
  IbCastSigEnt e[IBCAST_SIG_BATCH_MAX];
};

// Launch with one block of IBCAST_SIG_BATCH_MAX threads; thread i applies entry i if i < n (system-scope atomic add).
extern __global__ void IbCastSigApplyKernel(IbCastSigBatchArgs a, int n);

#endif  // GIN_SIGNAL_BATCH_H_
