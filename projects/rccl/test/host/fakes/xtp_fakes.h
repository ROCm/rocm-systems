/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Fakes for the entry points defined by src/misc/xtp_wrap.cc, named after the
// PRODUCTION TU that owns them. The defaults answer "no profile", which is what
// RCCL sees with RCCL_XTP unset.

#ifndef RCCL_TEST_HOST_XTP_FAKES_H_
#define RCCL_TEST_HOST_XTP_FAKES_H_

#include <cstdint>
#include <functional>

#include "xtp_wrap.h"

// rcclSetPxn / rcclSetP2pNetChunkSize consult the profile through this.
extern std::function<bool(struct ncclComm*, const char*, int64_t*)> g_xtpClassAInt;

// initTransportsRank compares this across ranks.
extern std::function<bool()> g_xtpActive;

// commFree's release of the comm's binding.
extern std::function<void(struct ncclComm*)> g_xtpCommFree;

// Back to the defaults. Call from SetUp.
void ResetXtpFakes();

#endif  // RCCL_TEST_HOST_XTP_FAKES_H_
