/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// The sched_stubs.cc entries that are controllable seams, not hard aborts.

#ifndef RCCL_TEST_HOST_SCHED_STUBS_H_
#define RCCL_TEST_HOST_SCHED_STUBS_H_

#include <cstddef>
#include <functional>

#include <hip/hip_runtime_api.h>

#include "nccl.h"

struct ncclComm;
struct ncclDevRedOpFull;
struct ncclTaskColl;

extern std::function<void(struct ncclComm*, struct ncclTaskColl*)> g_convertSymTaskDevOp;

// device/onerank.cu. Fails loud by default.
extern std::function<ncclResult_t(void*, void const*, size_t, struct ncclDevRedOpFull, ncclDataType_t, hipStream_t,
                                  hipEvent_t, void const*)>
    g_ncclLaunchOneRank;

// device/onerank.cu fp8 widen/narrow launchers (the widened fp8 ReduceScatter in collectives.cc). Fail loud by default.
extern std::function<ncclResult_t(float* /*dst*/, void const* /*src*/, size_t /*rowStride*/, size_t /*nRows*/,
                                  size_t /*chunk*/, ncclDataType_t /*type*/, hipStream_t /*stream*/)>
    g_rcclLaunchFp8Widen;
extern std::function<ncclResult_t(void* /*dst*/, float const* /*src*/, size_t /*n*/, float /*divisor*/,
                                  ncclDataType_t /*type*/, hipStream_t /*stream*/)>
    g_rcclLaunchFp8Narrow;
// The two-level path's stage 2 and stage 4 launchers. Fail loud by default.
extern std::function<ncclResult_t(float* /*dst*/, void const* /*src*/, size_t /*nSlices*/, size_t /*n*/,
                                  ncclDataType_t /*type*/, hipStream_t /*stream*/)>
    g_rcclLaunchFp8SumSlices;
extern std::function<ncclResult_t(void* /*dst*/, float const* /*src*/, float const* /*selfSrc*/, size_t /*self*/,
                                  size_t /*nSlices*/, size_t /*n*/, float /*divisor*/, ncclDataType_t /*type*/,
                                  hipStream_t /*stream*/)>
    g_rcclLaunchFp8SumNarrow;

void ResetSchedStubs();

#endif  // RCCL_TEST_HOST_SCHED_STUBS_H_
