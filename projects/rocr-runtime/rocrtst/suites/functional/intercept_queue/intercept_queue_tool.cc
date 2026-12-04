/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// HSA tool library used by the rocrtst Intercept_Queue_* tests. See intercept_queue_tool.h.
//
// This is a stripped down copy of the way rocprofiler-sdk drives ROCr's InterceptQueue:
//   hsa::create_queue()       (queue_controller.cpp) -> create_queue() below
//   hsa::destroy_queue()      (queue_controller.cpp) -> destroy_queue() below
//   Queue::Queue()            (queue.cpp)            -> create_queue() below
//   WriteInterceptor()        (queue.cpp)            -> write_interceptor() below
//   AsyncSignalHandler()      (queue.cpp)            -> dispatch_completed() below

#include "suites/functional/intercept_queue/intercept_queue_tool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

// hsa_api_trace.h is not usable by tools unless AMD_INTERNAL_BUILD is defined.
#ifndef AMD_INTERNAL_BUILD
#define AMD_INTERNAL_BUILD
#endif
#include "hsa/hsa_api_trace.h"
#include "hsa/hsa_ext_amd.h"

namespace {

// All the AQL packet formats the tool deals with are 64 bytes.
union AqlPacket {
  hsa_kernel_dispatch_packet_t dispatch;
  hsa_barrier_and_packet_t barrier;
  uint8_t raw[64];
};
static_assert(sizeof(AqlPacket) == 64, "AQL packets are 64 bytes");

// Original (un-wrapped) tables, saved by OnLoad() before the wrappers are installed.
CoreApiTable g_core = {};
AmdExtTable g_ext = {};

std::atomic<bool> g_loaded{false};
std::atomic<bool> g_inject{false};
std::atomic<bool> g_passthrough{false};

struct Counters {
  std::atomic<uint64_t> interceptor_calls{0};
  std::atomic<uint64_t> max_batch{0};
  std::atomic<uint64_t> kernel_dispatches{0};
  std::atomic<uint64_t> other_packets{0};
  std::atomic<uint64_t> packets_written{0};
  std::atomic<uint64_t> injected_packets{0};
  std::atomic<uint64_t> completions{0};
  std::atomic<uint64_t> timestamps_valid{0};
  std::atomic<uint64_t> timestamps_invalid{0};
  std::atomic<uint64_t> index_violations{0};
  std::atomic<uint64_t> queues_created{0};
  std::atomic<uint64_t> queues_destroyed{0};
};
Counters g_stats;

// Dispatches that were rewritten but whose completion handler has not run yet.
std::atomic<uint64_t> g_pending{0};
std::mutex g_idle_lock;
std::condition_variable g_idle_cv;

// Per queue state (the "Queue" object of rocprofiler-sdk).
struct QueueState {
  hsa_agent_t agent;
  hsa_queue_t* queue;
  // Packet index expected as user_pkt_index of the next interceptor call.
  uint64_t next_index;
};

std::mutex g_queues_lock;
std::unordered_map<hsa_queue_t*, QueueState*> g_queues;

// State of one in flight dispatch (the "queue_info_session_t" of rocprofiler-sdk).
struct DispatchRecord {
  hsa_agent_t agent;
  hsa_signal_t signal;
};

uint32_t PacketType(uint16_t header) {
  return (header >> HSA_PACKET_HEADER_TYPE) & ((1u << HSA_PACKET_HEADER_WIDTH_TYPE) - 1);
}

AqlPacket MakeBarrier(const hsa_signal_t* dep_signal, const hsa_signal_t* completion_signal) {
  AqlPacket pkt;
  memset(&pkt, 0, sizeof(pkt));
  pkt.barrier.header = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
                       (1 << HSA_PACKET_HEADER_BARRIER);
  if (dep_signal != nullptr) pkt.barrier.dep_signal[0] = *dep_signal;
  if (completion_signal != nullptr) pkt.barrier.completion_signal = *completion_signal;
  return pkt;
}

void UpdateMax(std::atomic<uint64_t>* max, uint64_t value) {
  uint64_t cur = max->load(std::memory_order_relaxed);
  while (cur < value && !max->compare_exchange_weak(cur, value, std::memory_order_relaxed)) {
  }
}

// Asynchronous completion handler of a rewritten dispatch.
bool dispatch_completed(hsa_signal_value_t /*value*/, void* arg) {
  DispatchRecord* record = static_cast<DispatchRecord*>(arg);

  hsa_amd_profiling_dispatch_time_t time = {};
  hsa_status_t status = g_ext.hsa_amd_profiling_get_dispatch_time_fn(record->agent, record->signal,
                                                                     &time);
  if (status == HSA_STATUS_SUCCESS && time.start != 0 && time.end >= time.start)
    g_stats.timestamps_valid.fetch_add(1, std::memory_order_relaxed);
  else
    g_stats.timestamps_invalid.fetch_add(1, std::memory_order_relaxed);

  g_core.hsa_signal_destroy_fn(record->signal);
  delete record;

  g_stats.completions.fetch_add(1, std::memory_order_release);
  {
    std::lock_guard<std::mutex> guard(g_idle_lock);
    g_pending.fetch_sub(1, std::memory_order_acq_rel);
  }
  g_idle_cv.notify_all();
  return false;
}

// The packet interceptor registered on every GPU queue.
void write_interceptor(const void* packets, uint64_t pkt_count, uint64_t user_pkt_index,
                       void* data, hsa_amd_queue_intercept_packet_writer writer) {
  QueueState* queue = static_cast<QueueState*>(data);
  const AqlPacket* in = static_cast<const AqlPacket*>(packets);
  const bool inject = g_inject.load(std::memory_order_relaxed);

  g_stats.interceptor_calls.fetch_add(1, std::memory_order_relaxed);
  UpdateMax(&g_stats.max_batch, pkt_count);

  // The interceptor is serialized by the InterceptQueue, packets arrive in queue order.
  if (user_pkt_index != queue->next_index)
    g_stats.index_violations.fetch_add(1, std::memory_order_relaxed);
  queue->next_index = user_pkt_index + pkt_count;

  std::vector<AqlPacket> out;
  out.reserve(pkt_count * (inject ? 5 : 2));

  for (uint64_t i = 0; i < pkt_count; ++i) {
    if (PacketType(in[i].dispatch.header) != HSA_PACKET_TYPE_KERNEL_DISPATCH) {
      // Barriers etc. are not touched.
      g_stats.other_packets.fetch_add(1, std::memory_order_relaxed);
      out.push_back(in[i]);
      continue;
    }
    g_stats.kernel_dispatches.fetch_add(1, std::memory_order_relaxed);

    // Private completion signal, a callback is registered on it.
    hsa_signal_t signal = {0};
    hsa_status_t status = g_ext.hsa_amd_signal_create_fn(1, 0, nullptr, 0, &signal);
    if (status != HSA_STATUS_SUCCESS) {
      // Cannot track this dispatch, forward it untouched.
      out.push_back(in[i]);
      continue;
    }

    AqlPacket kernel = in[i];
    const hsa_signal_t original_completion = kernel.dispatch.completion_signal;
    kernel.dispatch.completion_signal = signal;

    if (inject) {
      // "before kernel" instrumentation packet. The dispatch has to wait for it.
      out.push_back(MakeBarrier(nullptr, nullptr));
      kernel.dispatch.header |= (1 << HSA_PACKET_HEADER_BARRIER);
      g_stats.injected_packets.fetch_add(1, std::memory_order_relaxed);
    }

    out.push_back(kernel);

    // The application's completion signal is now signalled by a barrier following the dispatch.
    if (original_completion.handle != 0)
      out.push_back(MakeBarrier(nullptr, &original_completion));

    if (inject) {
      // "after kernel" instrumentation packet followed by a barrier that depends on, and
      // then decrements, the private signal. The kernel takes the signal 1 -> 0 and the
      // barrier 0 -> -1, so the callback only runs once the instrumentation retired.
      out.push_back(MakeBarrier(nullptr, nullptr));
      out.push_back(MakeBarrier(&signal, &signal));
      g_stats.injected_packets.fetch_add(2, std::memory_order_relaxed);
    } else {
      // Only the dispatch signals it: 0 -> -1.
      g_core.hsa_signal_store_screlease_fn(signal, 0);
    }

    DispatchRecord* record = new DispatchRecord{queue->agent, signal};
    g_pending.fetch_add(1, std::memory_order_acq_rel);
    status = g_ext.hsa_amd_signal_async_handler_fn(signal, HSA_SIGNAL_CONDITION_EQ, -1,
                                                   dispatch_completed, record);
    if (status != HSA_STATUS_SUCCESS) {
      // Not tracked, but the packets still go out.
      g_pending.fetch_sub(1, std::memory_order_acq_rel);
      delete record;
    }
  }

  if (out.empty()) return;
  g_stats.packets_written.fetch_add(out.size(), std::memory_order_relaxed);
  writer(out.data(), out.size());
}

hsa_status_t create_queue(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
                          void (*callback)(hsa_status_t status, hsa_queue_t* source, void* data),
                          void* data, uint32_t private_segment_size, uint32_t group_segment_size,
                          hsa_queue_t** queue) {
  hsa_device_type_t device_type = HSA_DEVICE_TYPE_CPU;
  uint32_t features = 0;
  const bool is_dispatch_gpu =
      g_core.hsa_agent_get_info_fn(agent, HSA_AGENT_INFO_DEVICE, &device_type) ==
          HSA_STATUS_SUCCESS &&
      device_type == HSA_DEVICE_TYPE_GPU &&
      g_core.hsa_agent_get_info_fn(agent, HSA_AGENT_INFO_FEATURE, &features) ==
          HSA_STATUS_SUCCESS &&
      (features & HSA_AGENT_FEATURE_KERNEL_DISPATCH) != 0;

  if (!is_dispatch_gpu || g_passthrough.load(std::memory_order_relaxed)) {
    return g_core.hsa_queue_create_fn(agent, size, type, callback, data, private_segment_size,
                                      group_segment_size, queue);
  }

  hsa_queue_t* intercept_queue = nullptr;
  hsa_status_t status = g_ext.hsa_amd_queue_intercept_create_fn(
      agent, size, type, callback, data, private_segment_size, group_segment_size,
      &intercept_queue);
  if (status != HSA_STATUS_SUCCESS) return status;

  // Needed for hsa_amd_profiling_get_dispatch_time().
  status = g_ext.hsa_amd_profiling_set_profiler_enabled_fn(intercept_queue, true);
  if (status != HSA_STATUS_SUCCESS) {
    g_core.hsa_queue_destroy_fn(intercept_queue);
    return status;
  }

  QueueState* state = new QueueState{agent, intercept_queue, 0};
  {
    std::lock_guard<std::mutex> guard(g_queues_lock);
    g_queues[intercept_queue] = state;
  }

  // The interceptor may run as soon as it is registered.
  status = g_ext.hsa_amd_queue_intercept_register_fn(intercept_queue, write_interceptor, state);
  if (status != HSA_STATUS_SUCCESS) {
    {
      std::lock_guard<std::mutex> guard(g_queues_lock);
      g_queues.erase(intercept_queue);
    }
    delete state;
    g_core.hsa_queue_destroy_fn(intercept_queue);
    return status;
  }

  g_stats.queues_created.fetch_add(1, std::memory_order_relaxed);
  *queue = intercept_queue;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t destroy_queue(hsa_queue_t* queue) {
  QueueState* state = nullptr;
  {
    std::lock_guard<std::mutex> guard(g_queues_lock);
    auto it = g_queues.find(queue);
    if (it != g_queues.end()) {
      state = it->second;
      g_queues.erase(it);
    }
  }

  if (state != nullptr) {
    // The completion handlers still reference the signals and the runtime, let them finish
    // before the queue goes away (rocprofiler-sdk: Queue::~Queue() -> sync()).
    std::unique_lock<std::mutex> lock(g_idle_lock);
    g_idle_cv.wait_for(lock, std::chrono::seconds(30),
                       [] { return g_pending.load(std::memory_order_acquire) == 0; });
  }

  hsa_status_t status = g_core.hsa_queue_destroy_fn(queue);
  if (state != nullptr) {
    delete state;
    g_stats.queues_destroyed.fetch_add(1, std::memory_order_relaxed);
  }
  return status;
}

}  // namespace

extern "C" {

// Priority of this library when several tools are loaded. Its presence in the dynamic symbol
// table also lets the runtime pick the library up as a tool when it is merely loaded.
__attribute__((visibility("default"))) uint32_t HSA_AMD_TOOL_PRIORITY = 1000;

__attribute__((visibility("default"))) bool OnLoad(HsaApiTable* table, uint64_t runtime_version,
                                                   uint64_t failed_tool_count,
                                                   const char* const* failed_tool_names) {
  if (table == nullptr || table->core_ == nullptr || table->amd_ext_ == nullptr) return false;
  if (g_loaded.load()) return false;

  // The runtime table may be older than the headers this library was built against.
  memset(&g_core, 0, sizeof(g_core));
  memset(&g_ext, 0, sizeof(g_ext));
  memcpy(&g_core, table->core_, std::min<size_t>(sizeof(g_core), table->core_->version.minor_id));
  memcpy(&g_ext, table->amd_ext_,
         std::min<size_t>(sizeof(g_ext), table->amd_ext_->version.minor_id));

  if (g_core.hsa_queue_create_fn == nullptr || g_core.hsa_queue_destroy_fn == nullptr ||
      g_core.hsa_agent_get_info_fn == nullptr || g_core.hsa_signal_destroy_fn == nullptr ||
      g_core.hsa_signal_store_screlease_fn == nullptr ||
      g_ext.hsa_amd_queue_intercept_create_fn == nullptr ||
      g_ext.hsa_amd_queue_intercept_register_fn == nullptr ||
      g_ext.hsa_amd_profiling_set_profiler_enabled_fn == nullptr ||
      g_ext.hsa_amd_profiling_get_dispatch_time_fn == nullptr ||
      g_ext.hsa_amd_signal_create_fn == nullptr ||
      g_ext.hsa_amd_signal_async_handler_fn == nullptr)
    return false;

  table->core_->hsa_queue_create_fn = create_queue;
  table->core_->hsa_queue_destroy_fn = destroy_queue;

  g_loaded.store(true);
  return true;
}

__attribute__((visibility("default"))) void OnUnload() {
  g_loaded.store(false);
  g_inject.store(false);
  g_passthrough.store(false);
}

__attribute__((visibility("default"))) int intercept_test_tool_is_loaded(void) {
  return g_loaded.load() ? 1 : 0;
}

__attribute__((visibility("default"))) void intercept_test_tool_reset_stats(void) {
  g_stats.interceptor_calls = 0;
  g_stats.max_batch = 0;
  g_stats.kernel_dispatches = 0;
  g_stats.other_packets = 0;
  g_stats.packets_written = 0;
  g_stats.injected_packets = 0;
  g_stats.completions = 0;
  g_stats.timestamps_valid = 0;
  g_stats.timestamps_invalid = 0;
  g_stats.index_violations = 0;
  g_stats.queues_created = 0;
  g_stats.queues_destroyed = 0;
}

__attribute__((visibility("default"))) void intercept_test_tool_get_stats(
    intercept_test_tool_stats_t* stats) {
  stats->interceptor_calls = g_stats.interceptor_calls.load();
  stats->max_batch = g_stats.max_batch.load();
  stats->kernel_dispatches = g_stats.kernel_dispatches.load();
  stats->other_packets = g_stats.other_packets.load();
  stats->packets_written = g_stats.packets_written.load();
  stats->injected_packets = g_stats.injected_packets.load();
  stats->completions = g_stats.completions.load(std::memory_order_acquire);
  stats->timestamps_valid = g_stats.timestamps_valid.load();
  stats->timestamps_invalid = g_stats.timestamps_invalid.load();
  stats->index_violations = g_stats.index_violations.load();
  stats->queues_created = g_stats.queues_created.load();
  stats->queues_destroyed = g_stats.queues_destroyed.load();
}

__attribute__((visibility("default"))) void intercept_test_tool_set_inject(int enable) {
  g_inject.store(enable != 0);
}

__attribute__((visibility("default"))) void intercept_test_tool_set_passthrough(int enable) {
  g_passthrough.store(enable != 0);
}

__attribute__((visibility("default"))) int intercept_test_tool_wait_idle(uint64_t timeout_ns) {
  std::unique_lock<std::mutex> lock(g_idle_lock);
  const bool idle = g_idle_cv.wait_for(lock, std::chrono::nanoseconds(timeout_ns), [] {
    return g_pending.load(std::memory_order_acquire) == 0;
  });
  return idle ? 0 : -1;
}

__attribute__((visibility("default"))) hsa_status_t intercept_test_tool_intercept_create(
    hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type, hsa_queue_t** queue) {
  return g_ext.hsa_amd_queue_intercept_create_fn(agent, size, type, nullptr, nullptr, UINT32_MAX,
                                                 UINT32_MAX, queue);
}

static void NullInterceptor(const void* packets, uint64_t pkt_count, uint64_t, void*,
                            hsa_amd_queue_intercept_packet_writer writer) {
  writer(packets, pkt_count);
}

__attribute__((visibility("default"))) hsa_status_t intercept_test_tool_intercept_register(
    hsa_queue_t* queue) {
  return g_ext.hsa_amd_queue_intercept_register_fn(queue, NullInterceptor, nullptr);
}

}  // extern "C"
