/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @file pc_sampling_test.cc
 * @brief Coverage for the hsa_ven_amd_pcs_* PC sampling extension.
 *
 * Exercises hsa_ven_amd_pcs_iterate_configuration(), and a full
 * create/start/dispatch/flush/stop/destroy session lifecycle for the
 * host-trap and stochastic sampling methods. A kernel that busy-waits on a
 * host-writable flag is kept running on the device for the lifetime of the
 * session so the sampler has waves available to sample.
 */

#include "suites/functional/pc_sampling_test.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "hsa/hsa_ven_amd_loader.h"

namespace {

// Deadline for waiting on the busy-wait kernel to complete after it is
// released (seconds).
constexpr uint64_t kCompletionTimeoutSeconds = 5;

// Deadline for the post-dispatch flush-until-samples-arrive loop (seconds).
constexpr uint64_t kFlushDeadlineSeconds = 5;

// How long to sleep between flush attempts while polling for samples.
constexpr uint64_t kFlushPollIntervalMs = 20;

hsa_status_t CollectConfig(const hsa_ven_amd_pcs_configuration_t* configuration,
                           void* callback_data) {
  auto* configs = reinterpret_cast<std::vector<hsa_ven_amd_pcs_configuration_t>*>(callback_data);
  configs->push_back(*configuration);
  return HSA_STATUS_SUCCESS;
}

std::string AgentName(hsa_agent_t agent) {
  char name[64] = {0};
  hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
  return std::string(name);
}

std::string MethodName(hsa_ven_amd_pcs_method_kind_t method) {
  switch (method) {
    case HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1:
      return "hosttrap_v1";
    case HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1:
      return "stochastic_v1";
    default:
      return "unknown(" + std::to_string(static_cast<int>(method)) + ")";
  }
}

bool IsLegalUnits(hsa_ven_amd_pcs_units_t units) {
  return units == HSA_VEN_AMD_PCS_INTERVAL_UNITS_MICRO_SECONDS ||
         units == HSA_VEN_AMD_PCS_INTERVAL_UNITS_CLOCK_CYCLES ||
         units == HSA_VEN_AMD_PCS_INTERVAL_UNITS_INSTRUCTIONS;
}

// Picks a legal sampling interval from a reported configuration: clamped to
// [min_interval, max_interval], and rounded to a power of two inside that
// range when the configuration requires it. min_interval/max_interval are
// already expressed in the configuration's own units (microseconds for
// host-trap, clock cycles for stochastic), so no unit conversion is needed
// here.
size_t ChooseInterval(const hsa_ven_amd_pcs_configuration_t& config) {
  size_t interval = config.min_interval;

  if (config.flags & HSA_VEN_AMD_PCS_CONFIGURATION_FLAGS_INTERVAL_POWER_OF_2) {
    size_t rounded = 1;
    while (rounded < config.min_interval && rounded <= (SIZE_MAX >> 1)) rounded <<= 1;
    if (rounded > config.max_interval) rounded >>= 1;
    interval = rounded;
  }

  if (interval < config.min_interval) interval = config.min_interval;
  if (interval > config.max_interval) interval = config.max_interval;
  return interval;
}

// Context threaded through the HSA_EXTENSION_AMD_LOADER callbacks used by
// FindKernelCodeRange() below.
struct KernelCodeRangeContext {
  const hsa_ven_amd_loader_1_03_pfn_t* loader = nullptr;
  uint64_t kernel_object = 0;
  uint64_t load_base = 0;
  uint64_t load_size = 0;
  bool found = false;
};

hsa_status_t VisitLoadedCodeObject(hsa_executable_t /*executable*/,
                                   hsa_loaded_code_object_t loaded_code_object, void* data) {
  auto* ctx = reinterpret_cast<KernelCodeRangeContext*>(data);

  uint64_t load_base = 0;
  uint64_t load_size = 0;
  hsa_status_t err = ctx->loader->hsa_ven_amd_loader_loaded_code_object_get_info(
      loaded_code_object, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_LOAD_BASE, &load_base);
  if (err != HSA_STATUS_SUCCESS) return err;
  err = ctx->loader->hsa_ven_amd_loader_loaded_code_object_get_info(
      loaded_code_object, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_LOAD_SIZE, &load_size);
  if (err != HSA_STATUS_SUCCESS) return err;

  if (ctx->kernel_object >= load_base && ctx->kernel_object < load_base + load_size) {
    ctx->load_base = load_base;
    ctx->load_size = load_size;
    ctx->found = true;
    return HSA_STATUS_INFO_BREAK;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t VisitExecutable(hsa_executable_t executable, void* data) {
  auto* ctx = reinterpret_cast<KernelCodeRangeContext*>(data);
  return ctx->loader->hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
      executable, VisitLoadedCodeObject, data);
}

// Finds the [code_base, code_base + code_size) device-address range that
// `kernel_object` (an hsa_kernel_dispatch_packet_t::kernel_object value) was
// loaded into, via HSA_EXTENSION_AMD_LOADER v1.03. Returns false if the
// extension or the owning executable cannot be found.
bool FindKernelCodeRange(uint64_t kernel_object, uint64_t* code_base, uint64_t* code_size) {
  hsa_ven_amd_loader_1_03_pfn_t loader = {};
  if (hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof(loader), &loader) !=
      HSA_STATUS_SUCCESS) {
    return false;
  }

  KernelCodeRangeContext ctx;
  ctx.loader = &loader;
  ctx.kernel_object = kernel_object;
  const hsa_status_t err = loader.hsa_ven_amd_loader_iterate_executables(VisitExecutable, &ctx);
  if (err != HSA_STATUS_INFO_BREAK || !ctx.found) return false;

  *code_base = ctx.load_base;
  *code_size = ctx.load_size;
  return true;
}

// State shared between the test thread and the runtime's callback thread.
// data_ready_callback is documented to be serialized per-session, but the
// thread it runs on is the runtime's, not the one that called Start/Flush, so
// every access to `data` and the counters is guarded by `mutex`.
struct PcsCallbackState {
  std::mutex mutex;
  std::vector<uint8_t> data;
  uint32_t ready_calls = 0;
  size_t lost_samples = 0;
  uint32_t copy_failures = 0;
};

void PcsDataReadyCallback(void* client_callback_data, size_t data_size, size_t lost_sample_count,
                          hsa_ven_amd_pcs_data_copy_callback_t data_copy_callback,
                          void* hsa_callback_data) {
  auto* state = reinterpret_cast<PcsCallbackState*>(client_callback_data);

  // This ROCr implementation only accepts the full pending size in one
  // data_copy_callback call (see DataCopyCallback in pcs_runtime.cpp); it
  // does not split a single data-ready notification across calls.
  std::vector<uint8_t> chunk(data_size);
  const hsa_status_t err = data_copy_callback(hsa_callback_data, data_size, chunk.data());

  std::lock_guard<std::mutex> lock(state->mutex);
  state->ready_calls++;
  state->lost_samples += lost_sample_count;
  if (err != HSA_STATUS_SUCCESS) {
    state->copy_failures++;
    return;
  }
  state->data.insert(state->data.end(), chunk.begin(), chunk.end());
}

}  // namespace

PcSamplingTest::PcSamplingTest() : TestBase() {
  set_num_iteration(1);
  set_title("ROCr PC Sampling Tests");
  set_description(
      "Coverage for the hsa_ven_amd_pcs_* extension: configuration "
      "discovery and a full session lifecycle for the host-trap and "
      "stochastic sampling methods.");
}

PcSamplingTest::~PcSamplingTest() {}

void PcSamplingTest::SetUp() {
  hsa_status_t err;

  TestBase::SetUp();
  if (test_skipped_) return;

  err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  err = rocrtst::SetPoolsTypical(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
}

void PcSamplingTest::Run() {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
  TestBase::Run();
}

void PcSamplingTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

void PcSamplingTest::DisplayResults() const {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
}

void PcSamplingTest::Close() { TestBase::Close(); }

void PcSamplingTest::TestIterateConfigurations() {
  std::vector<hsa_agent_t> gpus;
  hsa_status_t err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  bool any_agent_supports_pcs = false;

  for (hsa_agent_t gpu : gpus) {
    std::vector<hsa_ven_amd_pcs_configuration_t> configs;
    const hsa_status_t cfg_err = hsa_ven_amd_pcs_iterate_configuration(gpu, CollectConfig, &configs);

    if (cfg_err != HSA_STATUS_SUCCESS || configs.empty()) {
      std::cout << "  " << AgentName(gpu) << ": PC sampling not supported (status " << cfg_err
                << ", " << configs.size() << " configurations)" << std::endl;
      continue;
    }

    any_agent_supports_pcs = true;
    for (const auto& cfg : configs) {
      std::cout << "  " << AgentName(gpu) << ": " << MethodName(cfg.method) << " units="
                << cfg.units << " interval=[" << cfg.min_interval << ", " << cfg.max_interval
                << "] flags=" << cfg.flags << std::endl;

      EXPECT_TRUE(cfg.method == HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1 ||
                  cfg.method == HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1)
          << AgentName(gpu) << " reported an unrecognised method " << cfg.method;
      EXPECT_TRUE(IsLegalUnits(cfg.units))
          << AgentName(gpu) << " reported an unrecognised units value " << cfg.units;
      EXPECT_LE(cfg.min_interval, cfg.max_interval)
          << AgentName(gpu) << " reported min_interval > max_interval for "
          << MethodName(cfg.method);
      EXPECT_GT(cfg.min_interval, 0u) << AgentName(gpu) << " reported a zero min_interval for "
                                      << MethodName(cfg.method);
    }
  }

  if (!any_agent_supports_pcs) {
    rocrtst::SkipCurrentTest("no GPU agent on this system reports a PC sampling configuration");
  }
}

bool PcSamplingTest::RunSessionLifecycle(hsa_ven_amd_pcs_method_kind_t method,
                                        const char* method_name) {
  hsa_status_t err;
  bool exercised = false;

  std::vector<hsa_agent_t> gpus;
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  EXPECT_EQ(HSA_STATUS_SUCCESS, err);

  std::vector<hsa_agent_t> cpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  EXPECT_EQ(HSA_STATUS_SUCCESS, err);
  if (cpus.empty()) {
    ADD_FAILURE() << "no CPU agent on this system";
    return true;  // Not a "method unsupported" case; don't ask the caller to skip.
  }
  hsa_agent_t cpu = cpus[0];

  for (hsa_agent_t gpu : gpus) {
    std::vector<hsa_ven_amd_pcs_configuration_t> configs;
    const hsa_status_t cfg_err = hsa_ven_amd_pcs_iterate_configuration(gpu, CollectConfig, &configs);
    if (cfg_err != HSA_STATUS_SUCCESS) continue;

    const auto it = std::find_if(configs.begin(), configs.end(),
                                 [method](const hsa_ven_amd_pcs_configuration_t& c) {
                                   return c.method == method;
                                 });
    if (it == configs.end()) continue;

    const hsa_ven_amd_pcs_configuration_t config = *it;
    // An agent advertises `method`; failures from here on are reported
    // through EXPECT/ADD_FAILURE, except for the RESOURCE_BUSY create case
    // below, which skips instead (see that branch for why).
    exercised = true;
    std::cout << "  Testing " << method_name << " on " << AgentName(gpu) << "... ";

    EXPECT_EQ(method, config.method) << method_name << " configuration reported a mismatched "
                                     << "method on " << AgentName(gpu);
    EXPECT_TRUE(IsLegalUnits(config.units))
        << method_name << " configuration reported an unrecognised units value "
        << config.units << " on " << AgentName(gpu);
    if (config.method != method || !IsLegalUnits(config.units)) return exercised;

    // --- Set up a kernel that busy-waits on a host-writable flag, so the ---
    // --- sampler has waves to sample for the lifetime of the session.   ---
    int64_t* wait_flag = nullptr;
    void** kernarg = nullptr;
    hsa_queue_t* queue = nullptr;

    // Early-failure cleanup: only frees resources allocated so far. Every
    // early return below follows a failed EXPECT, so the test is already RED.
    auto free_so_far = [&]() {
      if (queue) hsa_queue_destroy(queue);
      if (kernarg) hsa_amd_memory_pool_free(kernarg);
      if (wait_flag) hsa_amd_memory_pool_free(wait_flag);
    };

    // The kernel polls this flag while the host writes it, so it must come
    // from a fine-grained (coherent) system-memory pool.
    hsa_amd_memory_pool_t flag_pool;
    flag_pool.handle = static_cast<uint64_t>(-1);
    err = hsa_amd_agent_iterate_memory_pools(cpu, rocrtst::FindFineGrainedPool, &flag_pool);
    EXPECT_EQ(HSA_STATUS_INFO_BREAK, err);
    if (err != HSA_STATUS_INFO_BREAK) return exercised;

    hsa_amd_memory_pool_t kernarg_pool;
    kernarg_pool.handle = static_cast<uint64_t>(-1);
    err = hsa_amd_agent_iterate_memory_pools(cpu, rocrtst::GetKernArgMemoryPool, &kernarg_pool);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    if (err != HSA_STATUS_SUCCESS) return exercised;

    // The flag the kernel busy-waits on, and the kernarg buffer holding a
    // pointer to it (matches signal_wait_kernel's single-argument ABI).
    err = hsa_amd_memory_pool_allocate(flag_pool, sizeof(*wait_flag), 0,
                                       reinterpret_cast<void**>(&wait_flag));
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    if (err != HSA_STATUS_SUCCESS) return exercised;
    err = hsa_amd_agents_allow_access(1, &gpu, nullptr, wait_flag);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    if (err != HSA_STATUS_SUCCESS) { free_so_far(); return exercised; }
    __atomic_store_n(wait_flag, 1, __ATOMIC_RELEASE);  // Non-zero: kernel spins until cleared.

    err = hsa_amd_memory_pool_allocate(kernarg_pool, sizeof(*kernarg), 0,
                                       reinterpret_cast<void**>(&kernarg));
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    if (err != HSA_STATUS_SUCCESS) { free_so_far(); return exercised; }
    err = hsa_amd_agents_allow_access(1, &gpu, nullptr, kernarg);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    if (err != HSA_STATUS_SUCCESS) { free_so_far(); return exercised; }
    *kernarg = wait_flag;

    set_kernel_file_name("signal_operations_kernels.hsaco");
    set_kernel_name("signal_wait_kernel");
    err = rocrtst::LoadKernelFromObjFile(this, &gpu);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    if (err != HSA_STATUS_SUCCESS) { free_so_far(); return exercised; }

    // Launch enough waves that the sampler is likely to catch one: four
    // waves' worth of work-items per CU, sized to the agent's wavefront.
    uint32_t cu_count = 0;
    err = hsa_agent_get_info(gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT),
                             &cu_count);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    if (err != HSA_STATUS_SUCCESS) { free_so_far(); return exercised; }

    uint32_t wave_size = 0;
    err = hsa_agent_get_info(gpu, HSA_AGENT_INFO_WAVEFRONT_SIZE, &wave_size);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    if (err != HSA_STATUS_SUCCESS) { free_so_far(); return exercised; }

    const uint32_t workgroup_size = wave_size;
    const uint32_t grid_size = cu_count * 4 * wave_size;

    uint32_t queue_size = 0;
    err = hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    if (err != HSA_STATUS_SUCCESS) { free_so_far(); return exercised; }

    err = hsa_queue_create(gpu, queue_size, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX,
                           UINT32_MAX, &queue);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    if (err != HSA_STATUS_SUCCESS) { free_so_far(); return exercised; }

    hsa_signal_t completion;
    err = hsa_signal_create(1, 0, nullptr, &completion);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    if (err != HSA_STATUS_SUCCESS) { free_so_far(); return exercised; }

    hsa_kernel_dispatch_packet_t aql;
    memset(&aql, 0, sizeof(aql));
    aql.workgroup_size_x = static_cast<uint16_t>(workgroup_size);
    aql.workgroup_size_y = 1;
    aql.workgroup_size_z = 1;
    aql.grid_size_x = grid_size;
    aql.grid_size_y = 1;
    aql.grid_size_z = 1;
    aql.private_segment_size = private_segment_size();
    aql.group_segment_size = group_segment_size();
    aql.kernel_object = kernel_object();
    aql.kernarg_address = kernarg;
    aql.completion_signal = completion;

    uint64_t code_base = 0;
    uint64_t code_size = 0;
    const bool have_code_range = FindKernelCodeRange(aql.kernel_object, &code_base, &code_size);
    EXPECT_TRUE(have_code_range)
        << method_name << " could not locate the loaded code range for the dispatched kernel on "
        << AgentName(gpu);

    // --- Create and start the PC sampling session before the kernel is ---
    // --- dispatched, so the sampler is active for the whole dispatch.  ---
    const size_t sample_struct_size = (method == HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1)
                                          ? sizeof(perf_sample_hosttrap_v1_t)
                                          : sizeof(perf_sample_snapshot_v1_t);
    const size_t buffer_size = 64 * sample_struct_size;
    const size_t interval = ChooseInterval(config);

    PcsCallbackState cb_state;
    hsa_ven_amd_pcs_t session = {0};
    err = hsa_ven_amd_pcs_create(gpu, config.method, config.units, interval,
                                 /*latency=*/0, buffer_size, PcsDataReadyCallback, &cb_state,
                                 &session);
    if (err != HSA_STATUS_SUCCESS) {
      // Creation can still fail if this method is already in use on the device.
      __atomic_store_n(wait_flag, 0, __ATOMIC_RELEASE);
      hsa_queue_destroy(queue);
      hsa_signal_destroy(completion);
      hsa_amd_memory_pool_free(kernarg);
      hsa_amd_memory_pool_free(wait_flag);

      if (err == (hsa_status_t)HSA_STATUS_ERROR_RESOURCE_BUSY) {
        // The method is in use elsewhere (another session or a debugger); the sampler is
        // not broken, so skip rather than fail on a shared machine.
        std::cout << "SKIPPED (" << method_name << " on " << AgentName(gpu)
                  << " is busy)" << std::endl;
        rocrtst::SkipCurrentTest(
            "hsa_ven_amd_pcs_create returned HSA_STATUS_ERROR_RESOURCE_BUSY");
        return exercised;
      }

      std::cout << "FAILED (hsa_ven_amd_pcs_create returned " << err << ")" << std::endl;
      ADD_FAILURE() << method_name << " create failed on " << AgentName(gpu) << " with status "
                    << err;
      return exercised;
    }

    err = hsa_ven_amd_pcs_start(session);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err) << method_name << " start failed on " << AgentName(gpu);

    // Ring the doorbell: write the packet, then the header, matching the
    // sequencing other functional tests use for a raw AQL dispatch.
    const uint32_t queue_mask = queue->size - 1;
    const uint64_t index = hsa_queue_load_write_index_relaxed(queue);
    hsa_queue_store_write_index_relaxed(queue, index + 1);
    rocrtst::WriteAQLToQueueLoc(queue, index, &aql);

    aql.header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE;
    aql.header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
    aql.header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
    aql.setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
    void* q_base = queue->base_address;
    rocrtst::AtomicSetPacketHeader(
        aql.header, aql.setup,
        &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(q_base))[index & queue_mask]);
    hsa_signal_store_relaxed(queue->doorbell_signal, index);

    // Poll with flush until a sample batch arrives or the deadline passes.
    // The busy-wait kernel is still spinning throughout, so the sampler has
    // waves available for the whole loop.
    const auto flush_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(kFlushDeadlineSeconds);
    for (;;) {
      err = hsa_ven_amd_pcs_flush(session);
      EXPECT_EQ(HSA_STATUS_SUCCESS, err) << method_name << " flush failed on " << AgentName(gpu);
      if (err != HSA_STATUS_SUCCESS) break;

      {
        std::lock_guard<std::mutex> lock(cb_state.mutex);
        if (cb_state.ready_calls > 0) break;
      }
      if (std::chrono::steady_clock::now() >= flush_deadline) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(kFlushPollIntervalMs));
    }

    err = hsa_ven_amd_pcs_stop(session);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err) << method_name << " stop failed on " << AgentName(gpu);

    // Release the kernel and wait for the dispatch to retire before tearing
    // anything down. Bounded by wall-clock time, independent of timestamp units.
    __atomic_store_n(wait_flag, 0, __ATOMIC_RELEASE);
    const auto completion_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(kCompletionTimeoutSeconds);
    hsa_signal_value_t remaining = hsa_signal_load_scacquire(completion);
    while (remaining != 0 && std::chrono::steady_clock::now() < completion_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(kFlushPollIntervalMs));
      remaining = hsa_signal_load_scacquire(completion);
    }
    EXPECT_EQ(0, remaining) << method_name << " dispatch did not complete on " << AgentName(gpu);

    // Destroy the queue first, even on timeout, so no wave can still read wait_flag or
    // kernarg when they are freed and the timeout stays the visible failure.
    hsa_queue_destroy(queue);
    queue = nullptr;

    err = hsa_ven_amd_pcs_destroy(session);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err) << method_name << " destroy failed on " << AgentName(gpu);

    // The real oracle: at least one callback fired, every copy into `data`
    // succeeded, the collected bytes form whole sample structs, and at
    // least one of those samples has a pc inside the kernel that was
    // actually dispatched.
    {
      std::lock_guard<std::mutex> lock(cb_state.mutex);

      EXPECT_GT(cb_state.ready_calls, 0u)
          << method_name << " on " << AgentName(gpu) << " never invoked the data-ready callback";
      EXPECT_EQ(0u, cb_state.copy_failures)
          << method_name << " on " << AgentName(gpu) << " had a failing data_copy_callback";
      EXPECT_EQ(0u, cb_state.data.size() % sample_struct_size)
          << method_name << " on " << AgentName(gpu)
          << " produced a sample buffer that is not a multiple of the sample struct size";

      size_t samples_in_kernel = 0;
      if (have_code_range && sample_struct_size > 0) {
        for (size_t offset = 0; offset + sample_struct_size <= cb_state.data.size();
             offset += sample_struct_size) {
          uint64_t pc = 0;
          memcpy(&pc, cb_state.data.data() + offset, sizeof(pc));
          if (pc >= code_base && pc < code_base + code_size) samples_in_kernel++;
        }
        EXPECT_GT(samples_in_kernel, 0u)
            << method_name << " on " << AgentName(gpu)
            << " collected samples but none had a pc inside the dispatched kernel";
      }

      const bool passed = !::testing::Test::HasFailure();
      std::cout << (passed ? "PASSED" : "FAILED") << " (ready_calls=" << cb_state.ready_calls
                << " bytes=" << cb_state.data.size() << " lost=" << cb_state.lost_samples
                << " samples_in_kernel=" << samples_in_kernel << ")" << std::endl;
    }

    hsa_signal_destroy(completion);
    hsa_amd_memory_pool_free(kernarg);
    hsa_amd_memory_pool_free(wait_flag);
    return exercised;
  }

  return exercised;
}

void PcSamplingTest::TestHostTrapSessionLifecycle() {
  if (!RunSessionLifecycle(HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1, "host-trap")) {
    rocrtst::SkipCurrentTest("no GPU agent advertises the host-trap PC sampling method");
  }
}

void PcSamplingTest::TestStochasticSessionLifecycle() {
  if (!RunSessionLifecycle(HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1, "stochastic")) {
    rocrtst::SkipCurrentTest("no GPU agent advertises the stochastic PC sampling method");
  }
}

void PcSamplingTest::TestCrossMethodCreateBusy() {
  std::vector<hsa_agent_t> gpus;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));

  for (hsa_agent_t gpu : gpus) {
    std::vector<hsa_ven_amd_pcs_configuration_t> configs;
    if (hsa_ven_amd_pcs_iterate_configuration(gpu, CollectConfig, &configs) != HSA_STATUS_SUCCESS)
      continue;
    auto find = [&configs](hsa_ven_amd_pcs_method_kind_t m) {
      return std::find_if(configs.begin(), configs.end(),
                          [m](const hsa_ven_amd_pcs_configuration_t& c) { return c.method == m; });
    };
    const auto hosttrap = find(HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1);
    const auto stochastic = find(HSA_VEN_AMD_PCS_METHOD_STOCHASTIC_V1);
    if (hosttrap == configs.end() || stochastic == configs.end()) continue;

    auto create = [gpu](const hsa_ven_amd_pcs_configuration_t& c, PcsCallbackState* state,
                        hsa_ven_amd_pcs_t* session) {
      const size_t sample_size = (c.method == HSA_VEN_AMD_PCS_METHOD_HOSTTRAP_V1)
                                     ? sizeof(perf_sample_hosttrap_v1_t)
                                     : sizeof(perf_sample_snapshot_v1_t);
      return hsa_ven_amd_pcs_create(gpu, c.method, c.units, ChooseInterval(c), /*latency=*/0,
                                    64 * sample_size, PcsDataReadyCallback, state, session);
    };

    std::cout << "  " << AgentName(gpu) << ": ";
    PcsCallbackState ht_state;
    hsa_ven_amd_pcs_t ht_session = {0};
    hsa_status_t err = create(*hosttrap, &ht_state, &ht_session);
    if (err == (hsa_status_t)HSA_STATUS_ERROR_RESOURCE_BUSY) {
      std::cout << "SKIPPED (host-trap is busy)" << std::endl;
      rocrtst::SkipCurrentTest("host-trap PC sampling is in use on this device");
      return;
    }
    ASSERT_EQ(HSA_STATUS_SUCCESS, err) << "host-trap create failed on " << AgentName(gpu);

    // The two methods share one per-XCC stride in the trap handler's TMA, so the
    // runtime must refuse the second method while the first session exists.
    PcsCallbackState st_state;
    hsa_ven_amd_pcs_t st_session = {0};
    err = create(*stochastic, &st_state, &st_session);
    EXPECT_EQ((hsa_status_t)HSA_STATUS_ERROR_RESOURCE_BUSY, err)
        << "stochastic create while a host-trap session exists on " << AgentName(gpu);
    if (err == HSA_STATUS_SUCCESS) hsa_ven_amd_pcs_destroy(st_session);

    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_ven_amd_pcs_destroy(ht_session));

    // With the host-trap session gone, the stochastic method must be available again.
    st_session = {0};
    err = create(*stochastic, &st_state, &st_session);
    EXPECT_EQ(HSA_STATUS_SUCCESS, err)
        << "stochastic create after the host-trap session was destroyed on " << AgentName(gpu);
    if (err == HSA_STATUS_SUCCESS)
      EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_ven_amd_pcs_destroy(st_session));

    std::cout << (::testing::Test::HasFailure() ? "FAILED" : "PASSED") << std::endl;
    return;
  }

  rocrtst::SkipCurrentTest("no GPU agent advertises both host-trap and stochastic PC sampling");
}
