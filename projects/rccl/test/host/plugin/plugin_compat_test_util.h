/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Shared by the GIN/RMA compat-layer microtests: a recorder for the pre-abort-flag connect() and its check.

#ifndef RCCL_TEST_HOST_PLUGIN_PLUGIN_COMPAT_TEST_UTIL_H_
#define RCCL_TEST_HOST_PLUGIN_PLUGIN_COMPAT_TEST_UTIL_H_

#include <gtest/gtest.h>

#include <cstdint>

#include "nccl.h"

namespace plugin_compat_test {

// What the older plugin's connect() was last given; GIN v13/v14 and RMA v13-v16 share its signature.
struct ConnectCall {
  void* ctx = nullptr;
  void** handles = nullptr;
  int nranks = -1;
  int rank = -1;
  void* listenComm = nullptr;
  void** collComm = nullptr;
};
inline ConnectCall g_connect;

inline ncclResult_t RecordConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm,
                                  void** collComm) {
  g_connect = {ctx, handles, nranks, rank, listenComm, collComm};
  return ncclInProgress;
}

// Calls the adapter's connect() with a set abort flag, then with none (the flag may be NULL); the older plugin must
// get every other argument unchanged.
template <typename Adapter>
void ExpectConnectForwardsAllButTheAbortFlag(const Adapter* adapter) {
  g_connect = {};
  void* handles[4] = {};
  void* const ctx = reinterpret_cast<void*>(0x100);
  void* const listen = reinterpret_cast<void*>(0x500);
  void* collComm = nullptr;
  volatile uint32_t abortFlag = 1;
  EXPECT_EQ(ncclInProgress, adapter->connect(ctx, handles, 4, 2, listen, &collComm, &abortFlag));
  EXPECT_EQ(ctx, g_connect.ctx);
  EXPECT_EQ(handles, g_connect.handles);
  EXPECT_EQ(4, g_connect.nranks);
  EXPECT_EQ(2, g_connect.rank);
  EXPECT_EQ(listen, g_connect.listenComm);
  EXPECT_EQ(&collComm, g_connect.collComm);
  g_connect = {};
  EXPECT_EQ(ncclInProgress, adapter->connect(ctx, handles, 4, 2, listen, &collComm, nullptr));
  EXPECT_EQ(listen, g_connect.listenComm);
}

}  // namespace plugin_compat_test

#endif  // RCCL_TEST_HOST_PLUGIN_PLUGIN_COMPAT_TEST_UTIL_H_
