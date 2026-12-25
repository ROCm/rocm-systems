/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Seams nccl_stubs.cc OWNS, declared once so a signature change is a compile error rather than a link mismatch.

#ifndef RCCL_TEST_HOST_NCCL_STUBS_H_
#define RCCL_TEST_HOST_NCCL_STUBS_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "nccl.h"

struct ncclAsyncJob;
struct ncclComm;

// src/group.cc:39. The default reproduces the real ncclGroupDepth == 0 arm: run func, undo on failure, destruct.
extern std::function<ncclResult_t(struct ncclAsyncJob*, ncclResult_t (*)(struct ncclAsyncJob*),
                                  void (*)(struct ncclAsyncJob*), void (*)(void*), struct ncclComm*)>
    g_ncclAsyncLaunch;

// src/init.cc's device bringup reaches src/enqueue.cc through this. Fail-loud by default; script it to reach past it.
#ifndef RCCL_STUBS_OMIT_ncclInitKernelsForDevice
extern std::function<ncclResult_t(int /*cudaArch*/, int /*maxSharedMem*/, size_t* /*maxStackSize*/)>
    g_ncclInitKernelsForDevice;
#endif

// src/misc/coll_trace.cc: comm teardown tears the trace ring down through this.
extern std::function<ncclResult_t(struct ncclComm*)> g_collTraceDestroy;

// src/ras/ras.cc: init registers the init-time RAS diagnostics and teardown waits for them through these.
extern std::function<ncclResult_t(struct ncclComm*)> g_ncclRunRasDiagnostics;
extern std::function<void(struct ncclComm*)> g_ncclRasCommExpectDiagnostics;
extern std::function<void(const struct ncclComm*)> g_ncclRasCommWaitDiagnostics;
extern std::function<ncclResult_t(struct ncclComm*)> g_ncclDdaIpcCommClosePeerMappings;

extern std::function<ncclResult_t(struct ncclComm*)> g_ncclProfilerThreadDestroy;
extern std::function<ncclResult_t(struct ncclComm*)> g_ncclProfilerPluginFinalize;

// src/plugin/tuner.cc: commCleanup unloads the tuner plugin through this.
extern std::function<ncclResult_t(struct ncclComm*)> g_ncclTunerPluginUnload;

// src/plugin/rma.cc: commAlloc runs RMA/GIN-proxy init through this.
extern std::function<ncclResult_t(struct ncclComm*)> g_ncclRmaInit;

// src/allocator.cc: ce_coll.cc allocates its staging buffers here; the default aborts.
extern std::function<ncclResult_t(void**, size_t)> g_ncclMemAlloc;

// src/misc/mem_manager.cc: commFree releases the single-node size arrays here.
extern std::function<ncclResult_t(void*)> g_ncclMemFree;

// The public entry point commFree recurses through for hierarchical sub-communicators.
extern std::function<ncclResult_t(ncclComm_t)> g_ncclCommDestroy;

// rcclEnsureHierarchicalComms creates its two child communicators through this API.
extern std::function<ncclResult_t(ncclComm_t, int, int, ncclComm_t*, ncclConfig_t*)> g_ncclCommSplit;

// Host-hierarchical AllReduce sets up DDA fabric on its child comms through these. Defaults: no fabric path, and an
// init that must not be reached.
extern std::function<bool(struct ncclComm*)> g_ncclDdaUseFabricPath;
extern std::function<ncclResult_t(struct ncclComm*)> g_ncclDdaFabricCommInit;

// commCleanup() ordering oracle (init.cc:3696). The block is pure ordering + error propagation, so the
// oracle is the call-order log, not any return code. Every teardown step appends its own name in call
// order: "tunerFinalize" (pushed by the test's own ncclTuner_t::finalize), "tunerUnload", and "commFree"
// -- the last pushed by the src/ce_coll.cc ncclCeFinalize fake, which is commFree's FIRST NCCLCHECK and
// therefore marks commFree entry. g_ncclCeFinalizeResult is also the only knob that makes commFree fail;
// note a failing commFree bails before free(comm), so such a test must free it itself.
extern std::vector<std::string> g_cleanupCallOrder;
extern ncclResult_t g_ncclCeFinalizeResult;

// src/init.cc commFree records these and returns the first GIN error after the
// sharedRes frees. ncclRmaProxyFinalize still returns immediately.
extern ncclResult_t g_ncclGinFinalizeResult;
extern int g_ncclGinFinalizeCalls;
extern ncclResult_t g_ncclGinHostFinalizeResult;
extern int g_ncclGinHostFinalizeCalls;
extern ncclResult_t g_ncclRmaProxyFinalizeResult;
extern int g_ncclRmaProxyFinalizeCalls;
// src/plugin/tuner.cc: the comm commCleanup forwarded to ncclTunerPluginUnload.
extern struct ncclComm* g_ncclTunerPluginUnloadLastComm;

// src/mnnvl.cc. The CALL COUNTER, not the result, is the oracle for the :1503-1509 enable/auto/disable logic.
extern ncclResult_t g_ncclMnnvlCheckResult;
extern int g_ncclMnnvlCheckCalls;

// librocm-core's getROCmVersion. Default 1 is != VerSuccess(0), so showVersion()'s runtime-ROCm block is skipped.
extern int g_getROCmVersionResult;
extern unsigned int g_rocmVersionMajor;
extern unsigned int g_rocmVersionMinor;
extern unsigned int g_rocmVersionPatch;

// src/plugin/profiler.cc: no profiler plugin loaded in a host-only binary by default.
extern std::function<bool()> g_profilerPluginLoaded;

// Generated device-function table (src/device/generate.py); empty default matches a miss (-1, with a WARN).
extern std::unordered_map<uint64_t, int> ncclDevFuncNameToId;

// src/misc/cudawrap.cc. ResetNcclStubs() restores this, so a raised version gate cannot leak forward.
constexpr int kDefaultCudaDriverVersion = 12000;
extern int ncclCudaDriverVersionCache;

void ResetNcclStubs();

#endif  // RCCL_TEST_HOST_NCCL_STUBS_H_
