/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Fakes for the symbols defined by src/group.cc.

#ifndef RCCL_TEST_HOST_GROUP_FAKES_H_
#define RCCL_TEST_HOST_GROUP_FAKES_H_

#include <functional>

#include "nccl.h"

struct ncclComm;
struct ncclGroupJob;

extern std::function<ncclResult_t(struct ncclGroupJob*)> g_ncclGroupJobAbort;

extern std::function<ncclResult_t(struct ncclGroupJob*)> g_ncclGroupJobComplete;

extern std::function<ncclResult_t(struct ncclComm*, bool*)> g_ncclCollPreconnect;

extern std::function<ncclResult_t(struct ncclComm*, int)> g_doLaunches;

// The public ncclGroupStart/ncclGroupEnd. Fail loud until a test installs them.
extern std::function<ncclResult_t()> g_ncclGroupStart;
extern std::function<ncclResult_t()> g_ncclGroupEnd;

// ncclGroupStartInternal/ncclGroupEndInternal. By default a no-op, and an end that only stops the profiler's
// GroupApi event as the real one does.
extern std::function<ncclResult_t()> g_ncclGroupStartInternal;
extern std::function<ncclResult_t(ncclSimInfo_t*)> g_ncclGroupEndInternal;

void ResetGroupFakes();

#endif  // RCCL_TEST_HOST_GROUP_FAKES_H_
