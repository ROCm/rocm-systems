/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Test plugin: exports only ncclProfiler_v8, opts into the CPU clock the environment names and counts stamped events.
//
// It spells out only the leading fields of the v8 structs it reads (see
// src/include/plugin/profiler/profiler_v8.h) so it builds without RCCL headers.

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <mutex>

#include "profiler_v8_stamp_plugin.h"

namespace {

struct DescrV8 {  // ncclProfilerEventDescr_v8_t up to the union
  uint64_t type;
  void* parentObj;
  int rank;
  uint64_t tsCpu;
  uint64_t tsCpuUncertainty;
};
struct StateArgsV8 {  // ncclProfilerEventStateArgs_v8_t up to the union
  uint64_t tsCpu;
  uint64_t tsCpuUncertainty;
};
struct ConfigV8 {  // ncclProfilerConfig_v8_t
  uint32_t cpuClock;
  uint32_t gpuClockSync;
};
struct ProfilerV8 {  // ncclProfiler_v8_t; results are ncclResult_t, 0 == ncclSuccess
  const char* name;
  int (*init)(void**, uint64_t, int*, const char*, int, int, int, void*, ConfigV8*);
  int (*startEvent)(void*, void**, DescrV8*);
  int (*stopEvent)(void*, DescrV8*);
  int (*recordEventState)(void*, int, StateArgsV8*);
  int (*finalize)(void*);
};

// Host-stamped API events, plus the ancestors KernelCh needs to be delivered at all.
constexpr int kGroupApi = 1 << 8, kCollApi = 1 << 9;
constexpr int kGroup = 1 << 0, kColl = 1 << 1, kProxyOp = 1 << 3, kKernelCh = 1 << 6, kKernelPhase = 1 << 15;
constexpr uint32_t kCpuClockMonotonic = 1;

// What startEvent remembered about an event, so stopEvent and recordEventState can
// tell a GPU-timed one from a host-stamped one: the stop descriptor is zeroed apart
// from its timestamps, and the state args carry no type at all.
struct Event {
  uint64_t type;
  uint64_t tsCpu;
};

std::mutex mu;
RcclProfV8Stats stats;
int contextTag;

bool isGpuTimed(uint64_t type) { return type == (uint64_t)kKernelCh || type == (uint64_t)kKernelPhase; }

uint32_t envU32(const char* name, uint32_t fallback) {
  const char* v = getenv(name);
  if (v == nullptr || *v == '\0') return fallback;
  return (uint32_t)strtoul(v, nullptr, 10);
}

// Host-side events carry the clock read at the call site, with no uncertainty.
void noteHost(uint64_t ts, uint64_t uncertainty) {
  if (ts == 0 || uncertainty != 0) ++stats.unstamped;
  if (ts == 0) return;
  if (ts < stats.minTs) stats.minTs = ts;
  if (ts > stats.maxTs) stats.maxTs = ts;
}

// GPU-timed events are mapped through the calibration anchor, so an unstamped one is
// not a failure -- the anchor may not be valid yet -- and a non-zero bound is expected.
void noteGpu(uint64_t ts, uint64_t uncertainty) {
  ++stats.gpuEvents;
  if (ts == 0) return;
  ++stats.gpuStamped;
  if (ts < stats.gpuMinTs) stats.gpuMinTs = ts;
  if (ts > stats.gpuMaxTs) stats.gpuMaxTs = ts;
  if (uncertainty > stats.gpuMaxUncertainty) stats.gpuMaxUncertainty = uncertainty;
}

int init(void** context, uint64_t, int* eActivationMask, const char*, int, int, int, void*, ConfigV8* config) {
  std::lock_guard<std::mutex> lock(mu);
  ++stats.inits;
  const uint32_t clock = envU32(RCCL_TEST_PROF_V8_CLOCK_ENV, kCpuClockMonotonic);
  const uint32_t gpuSync = envU32(RCCL_TEST_PROF_V8_GPUSYNC_ENV, 0) ? 1u : 0u;
  stats.clock = clock;
  stats.gpuClockSync = gpuSync;
  if (config == nullptr) {
    ++stats.initsNoConfig;
  } else {
    config->cpuClock = clock;
    config->gpuClockSync = gpuSync;
  }
  *context = &contextTag;
  // KernelCh is gated on its Coll ancestor, which is gated on the group, so asking for
  // the kernel events means asking for those too. ProxyOp is the one bit this shares with
  // the in-tree KernelCh recorder (test/plugin/profiler_kernelch_recorder.cpp), which also
  // asks for P2p and for none of the API events.
  *eActivationMask =
      gpuSync ? (kGroupApi | kCollApi | kGroup | kColl | kProxyOp | kKernelCh) : (kGroupApi | kCollApi);
  return 0;
}

int startEvent(void*, void** eHandle, DescrV8* eDescr) {
  std::lock_guard<std::mutex> lock(mu);
  Event* ev = new Event{eDescr->type, eDescr->tsCpu};
  if (isGpuTimed(eDescr->type)) {
    noteGpu(eDescr->tsCpu, eDescr->tsCpuUncertainty);
  } else {
    ++stats.starts;
    noteHost(eDescr->tsCpu, eDescr->tsCpuUncertainty);
  }
  *eHandle = ev;
  return 0;
}

int stopEvent(void* eHandle, DescrV8* eDescr) {
  std::lock_guard<std::mutex> lock(mu);
  Event* ev = static_cast<Event*>(eHandle);
  const bool gpuTimed = ev != nullptr && isGpuTimed(ev->type);
  if (!gpuTimed) ++stats.stops;
  if (eDescr == nullptr) {
    if (!gpuTimed) ++stats.unstamped;
  } else if (gpuTimed) {
    noteGpu(eDescr->tsCpu, eDescr->tsCpuUncertainty);
  } else {
    noteHost(eDescr->tsCpu, eDescr->tsCpuUncertainty);
    if (ev != nullptr && eDescr->tsCpu < ev->tsCpu) ++stats.stopBeforeStart;
  }
  delete ev;
  return 0;
}

int recordEventState(void* eHandle, int, StateArgsV8* eStateArgs) {
  std::lock_guard<std::mutex> lock(mu);
  const Event* ev = static_cast<const Event*>(eHandle);
  const bool gpuTimed = ev != nullptr && isGpuTimed(ev->type);
  if (!gpuTimed) ++stats.states;
  if (eStateArgs == nullptr) {
    if (!gpuTimed) ++stats.unstamped;
  } else if (gpuTimed) {
    noteGpu(eStateArgs->tsCpu, eStateArgs->tsCpuUncertainty);
  } else {
    noteHost(eStateArgs->tsCpu, eStateArgs->tsCpuUncertainty);
  }
  return 0;
}

int finalize(void*) { return 0; }

struct StatsInit {
  StatsInit() {
    memset(&stats, 0, sizeof(stats));
    stats.minTs = UINT64_MAX;
    stats.gpuMinTs = UINT64_MAX;
  }
} statsInit;

}  // namespace

extern "C" {

__attribute__((visibility("default"))) ProfilerV8 ncclProfiler_v8 = {
    "V8TimestampCheck", init, startEvent, stopEvent, recordEventState, finalize};

__attribute__((visibility("default"))) void rcclTestProfV8Snapshot(RcclProfV8Stats* out) {
  std::lock_guard<std::mutex> lock(mu);
  *out = stats;
}

}  // extern "C"
