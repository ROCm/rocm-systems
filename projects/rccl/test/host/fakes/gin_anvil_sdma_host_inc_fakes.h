/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Seams for the host-driven SDMA increment API of src/gin/gin_anvil_sdma_host_inc.cc, for binaries that do not compile
// it. Each fails loud by default: install a hook with ScopedHook for the call the test expects.

#ifndef RCCL_TEST_HOST_GIN_ANVIL_SDMA_HOST_INC_FAKES_H_
#define RCCL_TEST_HOST_GIN_ANVIL_SDMA_HOST_INC_FAKES_H_

#include <functional>

#include "gin/gin_anvil_sdma_host_inc.h"

extern std::function<int(int /*device_id*/, gin_anvil_sdma_host_inc_t* /*out_handle*/)> g_ginAnvilSdmaHostIncCreate;
extern std::function<void(gin_anvil_sdma_host_inc_t /*handle*/)> g_ginAnvilSdmaHostIncDestroy;
extern std::function<int(gin_anvil_sdma_host_inc_t /*handle*/, const gin_anvil_sdma_inc_t* /*incs*/, size_t /*n*/,
                         uint64_t* /*out_ticket*/)>
    g_ginAnvilSdmaHostIncSubmit;

#endif  // RCCL_TEST_HOST_GIN_ANVIL_SDMA_HOST_INC_FAKES_H_
