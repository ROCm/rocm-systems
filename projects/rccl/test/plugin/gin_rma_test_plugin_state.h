/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// How GinRmaPluginVersionTests steers the GIN/RMA test plugin and what the plugin records, exported by the plugin.

#ifndef RCCL_TEST_PLUGIN_GIN_RMA_TEST_PLUGIN_STATE_H_
#define RCCL_TEST_PLUGIN_GIN_RMA_TEST_PLUGIN_STATE_H_

#include <semaphore.h>

#define RCCL_TEST_GIN_RMA_PLUGIN_STATE "rcclTestGinRmaPluginState"

struct RcclTestGinRmaPluginState {
  // Set by the test before comm init.
  int rmaDevices;            // adapters the RMA devices() reports
  int blockGinProxyConnect;  // connect() from RCCL's GIN proxy waits for the abort flag
  int blockRmaProxyConnect;  // connect() from RCCL's RMA proxy waits for the abort flag
  int connectTimeoutMs;      // how long a blocked connect() waits before giving up
  sem_t connectBlocked;      // posted by each connect() that starts to wait; the test inits it

  // Counted by the plugin. RCCL's GIN proxy and its RMA proxy both connect through it.
  int ginProxyConnect;
  int rmaProxyConnect;
  int rmaConnectAborted;   // blocked connect() calls that saw the abort flag
  int rmaConnectTimedOut;  // blocked connect() calls that never saw it
};

#endif  // RCCL_TEST_PLUGIN_GIN_RMA_TEST_PLUGIN_STATE_H_
