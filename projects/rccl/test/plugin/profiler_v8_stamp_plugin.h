/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Query interface of the v8 timestamp plugin (profiler_v8_stamp_plugin.cpp),
// read by ProfilerV8TimestampTests through dlsym(RCCL_TEST_PROF_V8_SNAPSHOT).

#ifndef RCCL_TEST_PROFILER_V8_STAMP_PLUGIN_H_
#define RCCL_TEST_PROFILER_V8_STAMP_PLUGIN_H_

#include <stdint.h>

#define RCCL_TEST_PROF_V8_SNAPSHOT "rcclTestProfV8Snapshot"

// Read by the plugin in init(), so the test picks the handshake without rebuilding it.
// Values are ncclProfilerCpuClock_v8_t: 1 monotonic, 2 realtime; unset means monotonic.
#define RCCL_TEST_PROF_V8_CLOCK_ENV "RCCL_TEST_PROF_V8_CLOCK"
// "1" also sets ncclProfilerConfig_v8_t::gpuClockSync and adds KernelCh to the activation mask.
#define RCCL_TEST_PROF_V8_GPUSYNC_ENV "RCCL_TEST_PROF_V8_GPUSYNC"

struct RcclProfV8Stats {
  uint64_t inits;          // init() calls
  uint64_t initsNoConfig;  // init() calls given a NULL config
  uint64_t starts;         // startEvent() calls for host-stamped API events
  uint64_t stops;          // stopEvent() calls for host-stamped API events
  uint64_t states;         // recordEventState() calls for host-stamped API events
  uint64_t unstamped;      // of the above, carried no tsCpu (or no descriptor, or a non-zero uncertainty)
  uint64_t stopBeforeStart;  // stops stamped earlier than their own start
  uint64_t minTs;          // smallest host-stamped tsCpu seen, UINT64_MAX when none
  uint64_t maxTs;          // largest host-stamped tsCpu seen, 0 when none

  // GPU-timed events (KernelCh, KernelPhase), delivered only when gpuClockSync was
  // requested. Their tsCpu comes from the calibration anchor, so it is an estimate
  // with a non-zero tsCpuUncertainty and is counted apart from the host-stamped ones.
  uint64_t gpuEvents;         // startEvent/stopEvent/recordEventState calls for those
  uint64_t gpuStamped;        // of those, carried a non-zero tsCpu
  uint64_t gpuMinTs;          // smallest GPU-mapped tsCpu seen, UINT64_MAX when none
  uint64_t gpuMaxTs;          // largest GPU-mapped tsCpu seen, 0 when none
  uint64_t gpuMaxUncertainty; // widest tsCpuUncertainty reported on a mapped tsCpu

  uint32_t clock;          // ncclProfilerCpuClock_v8_t the plugin asked for
  uint32_t gpuClockSync;   // whether it also asked for GPU->CPU mapping
};

typedef void (*RcclProfV8SnapshotFn)(struct RcclProfV8Stats* out);

#endif // RCCL_TEST_PROFILER_V8_STAMP_PLUGIN_H_
