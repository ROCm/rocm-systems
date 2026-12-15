/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// GIN v15 / RMA v17 plugin for GinRmaPluginVersionTests. Each init()/finalize() appends a line to
// RCCL_TEST_{GIN,RMA}_LATEST_{INIT,FINALIZE}_FILE. The RMA plugin reports no devices unless the test sets
// gin_rma_test_plugin_state.h's rmaDevices; then RCCL's GIN and RMA proxies connect through it.

#include <semaphore.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gin/gin_v15.h"
#include "gin_rma_test_plugin_state.h"
#include "nccl_net.h"
#include "rma/rma_v17.h"

#define __hidden __attribute__((visibility("hidden")))

extern "C" __attribute__((visibility("default"))) RcclTestGinRmaPluginState rcclTestGinRmaPluginState = {};

static RcclTestGinRmaPluginState& state() { return rcclTestGinRmaPluginState; }

static void count(int* counter) { __atomic_fetch_add(counter, 1, __ATOMIC_RELAXED); }

static int load(const int* value) { return __atomic_load_n(value, __ATOMIC_RELAXED); }

static void recordLine(const char* envVar) {
  const char* path = getenv(envVar);
  if (path == nullptr) {
    return;
  }
  FILE* f = fopen(path, "a");
  if (f == nullptr) {
    return;
  }
  fputs("1\n", f);
  fclose(f);
}

static long long nowMs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000LL + ts.tv_nsec / 1000000;
}

__hidden ncclResult_t ginInit(void** ctx, uint64_t, ncclDebugLogger_t) {
  recordLine("RCCL_TEST_GIN_LATEST_INIT_FILE");
  *ctx = calloc(1, 1);
  return *ctx ? ncclSuccess : ncclSystemError;
}

__hidden ncclResult_t ginFinalize(void* ctx) {
  recordLine("RCCL_TEST_GIN_LATEST_FINALIZE_FILE");
  free(ctx);
  return ncclSuccess;
}

__hidden ncclResult_t rmaInit(void** ctx, uint64_t, ncclDebugLogger_t) {
  recordLine("RCCL_TEST_RMA_LATEST_INIT_FILE");
  *ctx = calloc(1, 1);
  return *ctx ? ncclSuccess : ncclSystemError;
}

__hidden ncclResult_t rmaFinalize(void* ctx) {
  recordLine("RCCL_TEST_RMA_LATEST_FINALIZE_FILE");
  free(ctx);
  return ncclSuccess;
}

__hidden ncclResult_t noDevices(int* ndev) {
  *ndev = 0;
  return ncclSuccess;
}

__hidden ncclResult_t rmaDevices(int* ndev) {
  *ndev = load(&state().rmaDevices);
  return ncclSuccess;
}

__hidden ncclResult_t rmaGetProperties(int dev, ncclNetProperties_v12_t* props) {
  static char name[] = "rccl_test_rma";
  memset(props, 0, sizeof(*props));
  props->name = name;
  props->guid = 0x7e57000000000000ULL + dev;
  props->ptrSupport = NCCL_PTR_HOST | NCCL_PTR_CUDA;
  props->speed = 100000;
  props->port = 1;
  props->maxComms = 1024;
  props->maxRecvs = 1;
  props->netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  props->maxP2pBytes = NCCL_MAX_NET_SIZE_BYTES;
  props->maxCollBytes = NCCL_MAX_NET_SIZE_BYTES;
  props->maxMultiRequestSize = 1;
  return ncclSuccess;
}

__hidden ncclResult_t rmaGetRmaProperties(void*, ncclRmaProperties_v16_t* rmaProps) {
  rmaProps->flushesAllPutsOnAnySignal = false;
  return ncclSuccess;
}

__hidden ncclResult_t rmaListen(void*, int, void* handle, void** listenComm) {
  memset(handle, 0x5a, 8);
  *listenComm = calloc(1, 1);
  return *listenComm ? ncclSuccess : ncclSystemError;
}

__hidden ncclResult_t rmaCloseListen(void* listenComm) {
  free(listenComm);
  return ncclSuccess;
}

// On each comm's init thread RCCL connects its GIN proxy (devCommSetup), then its RMA proxy (eager RMA connect).
static thread_local int connectsOnThisThread = 0;

// Waits for the abort flag the way a real plugin's handshake would, until connectTimeoutMs passes.
static ncclResult_t waitForAbort(volatile uint32_t* abortFlag) {
  RcclTestGinRmaPluginState& s = state();
  sem_post(&s.connectBlocked);
  const long long deadline = nowMs() + load(&s.connectTimeoutMs);
  while (abortFlag == nullptr || __atomic_load_n(abortFlag, __ATOMIC_ACQUIRE) == 0) {
    if (nowMs() > deadline) {
      count(&s.rmaConnectTimedOut);
      return ncclSystemError;
    }
    struct timespec ts = {0, 1000000};
    nanosleep(&ts, nullptr);
  }
  count(&s.rmaConnectAborted);
  return ncclSystemError;
}

__hidden ncclResult_t rmaConnect(void*, void*[], int, int, void*, void** collComm, volatile uint32_t* abortFlag) {
  RcclTestGinRmaPluginState& s = state();
  const bool fromRmaProxy = connectsOnThisThread++ > 0;
  count(fromRmaProxy ? &s.rmaProxyConnect : &s.ginProxyConnect);
  if (load(fromRmaProxy ? &s.blockRmaProxyConnect : &s.blockGinProxyConnect)) {
    return waitForAbort(abortFlag);
  }
  *collComm = calloc(1, 1);
  return *collComm ? ncclSuccess : ncclSystemError;
}

__hidden ncclResult_t rmaCreateContext(void*, ncclRmaConfig_v17_t*, void** rmaCtx) {
  *rmaCtx = calloc(1, 1);
  return *rmaCtx ? ncclSuccess : ncclSystemError;
}

__hidden ncclResult_t rmaDestroyContext(void* rmaCtx) {
  free(rmaCtx);
  return ncclSuccess;
}

__hidden ncclResult_t rmaCloseColl(void* collComm) {
  free(collComm);
  return ncclSuccess;
}

static int mrToken;

__hidden ncclResult_t rmaRegMrSym(void*, void*, size_t, int, uint64_t, void** mhandle) {
  *mhandle = &mrToken;
  return ncclSuccess;
}

__hidden ncclResult_t rmaRegMrSymDmaBuf(void*, void*, size_t, int, uint64_t, int, uint64_t, void** mhandle) {
  *mhandle = &mrToken;
  return ncclSuccess;
}

__hidden ncclResult_t rmaDeregMrSym(void*, void*) { return ncclSuccess; }

// The tests move no data, so every data-path call is a usage error.
__hidden ncclResult_t rmaIput(void*, int, uint64_t, void*, size_t, uint64_t, void*, uint32_t, uint32_t, void**) {
  return ncclInternalError;
}

__hidden ncclResult_t rmaIputSignal(void*, int, uint64_t, void*, size_t, uint64_t, void*, uint32_t, uint64_t, void*,
                                    uint64_t, uint32_t, bool, uint32_t, void**) {
  return ncclInternalError;
}

__hidden ncclResult_t rmaIget(void*, int, uint64_t, void*, size_t, uint64_t, void*, uint32_t, uint32_t, void**) {
  return ncclInternalError;
}

__hidden ncclResult_t rmaIflush(void*, int, void*, uint32_t, void**) { return ncclInternalError; }

__hidden ncclResult_t rmaTest(void*, void*, int* done) {
  *done = 1;
  return ncclSuccess;
}

__hidden ncclResult_t rmaProgress(void*) { return ncclSuccess; }

__hidden ncclResult_t rmaQueryLastError(void*, bool* hasError) {
  *hasError = false;
  return ncclSuccess;
}

extern "C" __attribute__((visibility("default"))) const ncclGin_v15_t ncclGinPlugin_v15 = {
  .name = "GinLatest",
  .init = ginInit,
  .devices = noDevices,
  .finalize = ginFinalize,
};

extern "C" __attribute__((visibility("default"))) const ncclRma_v17_t ncclRmaPlugin_v17 = {
  .name = "RmaLatest",
  .init = rmaInit,
  .devices = rmaDevices,
  .getRmaProperties = rmaGetRmaProperties,
  .getProperties = rmaGetProperties,
  .listen = rmaListen,
  .connect = rmaConnect,
  .createContext = rmaCreateContext,
  .regMrSym = rmaRegMrSym,
  .regMrSymDmaBuf = rmaRegMrSymDmaBuf,
  .deregMrSym = rmaDeregMrSym,
  .destroyContext = rmaDestroyContext,
  .closeColl = rmaCloseColl,
  .closeListen = rmaCloseListen,
  .iput = rmaIput,
  .iputSignal = rmaIputSignal,
  .iget = rmaIget,
  .iflush = rmaIflush,
  .test = rmaTest,
  .rmaProgress = rmaProgress,
  .queryLastError = rmaQueryLastError,
  .finalize = rmaFinalize,
};
