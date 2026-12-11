/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Control interface of the HSA tool library built from intercept_queue_tool.cc.
//
// The library is a miniature queue profiler. It follows the same flow as
// rocprofiler-sdk (source/lib/rocprofiler-sdk/hsa/queue.cpp):
//   * HSA_TOOLS_LIB -> OnLoad() receives the HSA API tables,
//   * hsa_queue_create / hsa_queue_destroy are wrapped in the core table,
//   * GPU queues are created with hsa_amd_queue_intercept_create(),
//     hsa_amd_profiling_set_profiler_enabled() and hsa_amd_queue_intercept_register(),
//   * the interceptor rewrites every kernel dispatch (private completion signal, optional
//     instrumentation packets, barrier carrying the application's completion signal) and
//     tracks completion with hsa_amd_signal_async_handler().
//
// rocrtst dlopen()s the library, which is already loaded by the runtime, to read the
// counters below.

#ifndef ROCRTST_SUITES_FUNCTIONAL_INTERCEPT_QUEUE_INTERCEPT_QUEUE_TOOL_H_
#define ROCRTST_SUITES_FUNCTIONAL_INTERCEPT_QUEUE_INTERCEPT_QUEUE_TOOL_H_

#include <stdint.h>

#include "hsa/hsa.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct intercept_test_tool_stats_s {
  // Number of times the interceptor callback was invoked.
  uint64_t interceptor_calls;
  // Largest packet count handed to a single interceptor invocation.
  uint64_t max_batch;
  // Kernel dispatch packets seen / rewritten.
  uint64_t kernel_dispatches;
  // Every other packet (barriers, ...). Forwarded unchanged.
  uint64_t other_packets;
  // Packets passed to the packet writer.
  uint64_t packets_written;
  // Instrumentation packets added by the tool (see intercept_test_tool_set_inject).
  uint64_t injected_packets;
  // Dispatch completions observed by the asynchronous signal handler.
  uint64_t completions;
  // Completions whose hsa_amd_profiling_get_dispatch_time() record was valid / not valid.
  uint64_t timestamps_valid;
  uint64_t timestamps_invalid;
  // Interceptor calls whose user_pkt_index was not the packet following the previous call.
  uint64_t index_violations;
  // Queues created / destroyed through the wrapped hsa_queue_create / hsa_queue_destroy.
  uint64_t queues_created;
  uint64_t queues_destroyed;
} intercept_test_tool_stats_t;

// Returns non-zero once OnLoad() ran in the current process.
int intercept_test_tool_is_loaded(void);

void intercept_test_tool_reset_stats(void);
void intercept_test_tool_get_stats(intercept_test_tool_stats_t* stats);

// When set, every dispatch is surrounded by instrumentation packets, like the "before kernel"
// and "after kernel" packets of rocprofiler counter collection: a barrier-AND before the
// dispatch (the dispatch then gets the barrier bit), a barrier-AND after it, and a closing
// barrier-AND that completes the private signal.
void intercept_test_tool_set_inject(int enable);

// When set, queues created from now on are plain (non-intercept) queues.
void intercept_test_tool_set_passthrough(int enable);

// Wait until all dispatch completion handlers have run. Returns 0 on success, -1 on timeout.
int intercept_test_tool_wait_idle(uint64_t timeout_ns);

// Direct access to the intercept extension entry points, for argument validation tests.
hsa_status_t intercept_test_tool_intercept_create(hsa_agent_t agent, uint32_t size,
                                                  hsa_queue_type32_t type, hsa_queue_t** queue);
hsa_status_t intercept_test_tool_intercept_register(hsa_queue_t* queue);

#ifdef __cplusplus
}
#endif

#endif  // ROCRTST_SUITES_FUNCTIONAL_INTERCEPT_QUEUE_INTERCEPT_QUEUE_TOOL_H_
