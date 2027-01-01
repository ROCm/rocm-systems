/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Implementation of the src/gin/gin_anvil_sdma_host_inc.cc fakes. See gin_anvil_sdma_host_inc_fakes.h.

#include "gin_anvil_sdma_host_inc_fakes.h"

#include "fail_loud.h"
#include "signature-drift.h"

static int DefaultCreate(int, gin_anvil_sdma_host_inc_t*) {
  FailLoudUnfaked("gin_anvil_sdma_host_inc_fakes", "gin_anvil_sdma_host_inc_create");
}
static void DefaultDestroy(gin_anvil_sdma_host_inc_t) {
  FailLoudUnfaked("gin_anvil_sdma_host_inc_fakes", "gin_anvil_sdma_host_inc_destroy");
}
static int DefaultSubmit(gin_anvil_sdma_host_inc_t, const gin_anvil_sdma_inc_t*, size_t, uint64_t*) {
  FailLoudUnfaked("gin_anvil_sdma_host_inc_fakes", "gin_anvil_sdma_host_inc_submit");
}

std::function<int(int, gin_anvil_sdma_host_inc_t*)> g_ginAnvilSdmaHostIncCreate = DefaultCreate;
std::function<void(gin_anvil_sdma_host_inc_t)> g_ginAnvilSdmaHostIncDestroy = DefaultDestroy;
std::function<int(gin_anvil_sdma_host_inc_t, const gin_anvil_sdma_inc_t*, size_t, uint64_t*)>
    g_ginAnvilSdmaHostIncSubmit = DefaultSubmit;

ASSERT_HOOK_MATCHES_PROD(g_ginAnvilSdmaHostIncCreate, gin_anvil_sdma_host_inc_create);
ASSERT_HOOK_MATCHES_PROD(g_ginAnvilSdmaHostIncDestroy, gin_anvil_sdma_host_inc_destroy);
ASSERT_HOOK_MATCHES_PROD(g_ginAnvilSdmaHostIncSubmit, gin_anvil_sdma_host_inc_submit);

extern "C" int gin_anvil_sdma_host_inc_create(int device_id, gin_anvil_sdma_host_inc_t* out_handle) {
  return g_ginAnvilSdmaHostIncCreate(device_id, out_handle);
}
extern "C" void gin_anvil_sdma_host_inc_destroy(gin_anvil_sdma_host_inc_t handle)
{
  g_ginAnvilSdmaHostIncDestroy(handle);
}
extern "C" int gin_anvil_sdma_host_inc_submit(gin_anvil_sdma_host_inc_t handle, const gin_anvil_sdma_inc_t* incs,
                                              size_t n, uint64_t* out_ticket) {
  return g_ginAnvilSdmaHostIncSubmit(handle, incs, n, out_ticket);
}
