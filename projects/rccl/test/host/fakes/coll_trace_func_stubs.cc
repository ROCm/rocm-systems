/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Floors for src/misc/latency_profiler/CollTraceFunc.cc: ncclLaunchKernel's trace bracket records nothing.

#include "latency_profiler/CollTraceFunc.h"

namespace latency_profiler {
std::unique_ptr<CollTraceEvent> collTraceAquireEventBaseline(ncclKernelPlan*, hipStream_t) { return nullptr; }
ncclResult_t collTraceRecordStartEvent(ncclComm*, hipStream_t, CollTraceEvent*) { return ncclSuccess; }
ncclResult_t collTraceRecordEndEvent(ncclComm*, ncclKernelPlan*, hipStream_t, std::unique_ptr<CollTraceEvent>) {
  return ncclSuccess;
}
}  // namespace latency_profiler
