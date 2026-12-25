/*
* Copyright © Advanced Micro Devices, Inc., or its affiliates.
*
* SPDX-License-Identifier: MIT
*/

#include <atomic>
#include <chrono>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

#include "suites/functional/queue_error_recovery.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "common/platform_filter.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"

static const int kRecoveryCycles = 3;
static const int kCallbackTimeoutMs = 5000;
static const int kDispatchTimeoutSec = 30;

struct RecoveryTestData {
  std::atomic<bool> cb_triggered{false};
  std::atomic<hsa_status_t> received_status{HSA_STATUS_SUCCESS};
  std::atomic<bool> queue_mismatch{false};
  hsa_queue_t** queue_pointer{nullptr};
};

static void RecoveryErrorCallback(hsa_status_t status, hsa_queue_t* source,
                                  void* data) {
  RecoveryTestData* td = reinterpret_cast<RecoveryTestData*>(data);
  if (!td) return;

  td->received_status.store(status, std::memory_order_relaxed);

  if (td->queue_pointer && *td->queue_pointer) {
    if (!source || source->id != (*td->queue_pointer)->id)
      td->queue_mismatch.store(true, std::memory_order_relaxed);
  }

  // cb_triggered must be the last store (with release) so the main thread
  // observing cb_triggered==true is guaranteed to also see received_status
  // and queue_mismatch.
  td->cb_triggered.store(true, std::memory_order_release);
}

static bool WaitForCallback(RecoveryTestData& td, int timeout_ms) {
  auto start = std::chrono::steady_clock::now();
  while (!td.cb_triggered.load(std::memory_order_acquire)) {
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();
    if (elapsed > timeout_ms) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return true;
}

static uint64_t GetTimeoutTimestamp(uint32_t timeout_seconds) {
  uint64_t freq;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq);
  return freq * timeout_seconds;
}

QueueErrorRecoveryTest::QueueErrorRecoveryTest() : TestBase() {
  set_num_iteration(10);
  set_title("RocR Queue Error Recovery Tests");
  set_description("Tests that after a queue error callback fires, the faulted "
                  "queue can be destroyed and a new queue can be created and "
                  "used for successful dispatches.");
}

QueueErrorRecoveryTest::~QueueErrorRecoveryTest() {}

void QueueErrorRecoveryTest::SetUp() {
  hsa_status_t err;
  TestBase::SetUp();
  if (test_skipped_) return;

  err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  err = rocrtst::SetPoolsTypical(this);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
}

void QueueErrorRecoveryTest::Run() {
  if (!rocrtst::CheckProfile(this)) return;
  TestBase::Run();
}

void QueueErrorRecoveryTest::DisplayTestInfo() {
  TestBase::DisplayTestInfo();
}

void QueueErrorRecoveryTest::DisplayResults() const {}

void QueueErrorRecoveryTest::ReleaseResources() {
  if (active_queue_) { hsa_queue_destroy(active_queue_); active_queue_ = nullptr; }
  if (active_signal_.handle) { hsa_signal_destroy(active_signal_); active_signal_.handle = 0; }
  if (active_mem_) { hsa_memory_free(active_mem_); active_mem_ = nullptr; }
  if (active_mem2_) { hsa_memory_free(active_mem2_); active_mem2_ = nullptr; }
}

void QueueErrorRecoveryTest::Close() {
  ReleaseResources();
  TestBase::Close();
}

void QueueErrorRecoveryTest::RunOnAllGPUs(RecoveryErrorType error_type,
                                          hsa_status_t expected_status) {
  hsa_status_t err;

  std::vector<hsa_agent_t> cpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  std::vector<hsa_agent_t> gpus;
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // gfx110X does not service s_trap 2, so the error callback never fires
  // and the trap-abort recovery test would fail spuriously on Navi3x.
  bool skip_gfx110x = (error_type == RECOVERY_TRAP_ABORT);
  size_t gpus_tested = 0;

  for (unsigned int i = 0; i < gpus.size(); ++i) {
    uint32_t features = 0;
    err = hsa_agent_get_info(gpus[i], HSA_AGENT_INFO_FEATURE, &features);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    if (!(features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) continue;

    char name[64] = {0};
    hsa_agent_get_info(gpus[i], HSA_AGENT_INFO_NAME, name);

    if (skip_gfx110x && std::string(name).compare(0, 6, "gfx110") == 0) {
      if (verbosity() > 0)
        std::cout << "  GPU: " << name << " SKIPPED (gfx110X)" << std::endl;
      continue;
    }

    ++gpus_tested;
    if (verbosity() > 0)
      std::cout << "  GPU: " << name << std::endl;

    if (!RunRecoveryCycles(cpus[0], gpus[i], error_type, expected_status,
                           kRecoveryCycles))
      return;
  }

  if (skip_gfx110x && gpus_tested == 0) {
    const ::testing::TestInfo* info =
        ::testing::UnitTest::GetInstance()->current_test_info();
    std::string testName = std::string(info->test_case_name()) + "." + info->name();
    std::string reason = "trap_abort recovery not supported on any present GPU (gfx110X)";
    std::cout << "[ SKIPPED ] " << reason << std::endl;
    rocrtst::SkippedTestTracker::getInstance().recordSkip(testName, reason);
  }
}

bool QueueErrorRecoveryTest::RunRecoveryCycles(hsa_agent_t cpu,
                                               hsa_agent_t gpu,
                                               RecoveryErrorType error_type,
                                               hsa_status_t expected_status,
                                               int num_cycles) {
  hsa_status_t err;

  uint32_t queue_max = 0;
  err = hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_max);
  if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot get queue size"; return false; }
  if (queue_max > 1024) queue_max = 1024;

  hsa_amd_memory_pool_t kernarg_pool;
  err = hsa_amd_agent_iterate_memory_pools(cpu,
      rocrtst::GetKernArgMemoryPool, &kernarg_pool);
  if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "No kernarg pool"; return false; }

  set_kernel_file_name("dispatch_time_kernels.hsaco");
  set_kernel_name("empty_kernel");
  err = rocrtst::LoadKernelFromObjFile(this, &gpu);
  if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot load kernel"; return false; }

  uint64_t good_kernel_object = kernel_object();

  uint64_t trap_kernel_object = 0;
  if (error_type == RECOVERY_TRAP_ABORT) {
    set_kernel_file_name("trap_handler_test_kernels.hsaco");
    set_kernel_name("trap_abort");
    err = rocrtst::LoadKernelFromObjFile(this, &gpu);
    if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot load trap kernel"; return false; }
    trap_kernel_object = kernel_object();
  }


  for (int cycle = 0; cycle < num_cycles; ++cycle) {
    if (verbosity() > 0) {
      std::cout << "    Cycle " << (cycle + 1) << "/" << num_cycles
                << ": trigger error..." << std::flush;
    }

    // --- Phase 1: Trigger error on a queue ---
    ReleaseResources();
    hsa_queue_t* err_queue = nullptr;
    RecoveryTestData err_data;
    err_data.queue_pointer = &err_queue;

    err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                           RecoveryErrorCallback, &err_data, 0, 0, &err_queue);
    if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot create queue"; ReleaseResources(); return false; }
    active_queue_ = err_queue;

    hsa_signal_t err_signal;
    err = hsa_signal_create(1, 0, NULL, &err_signal);
    if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot create signal"; ReleaseResources(); return false; }
    active_signal_ = err_signal;

    hsa_kernel_dispatch_packet_t aql;
    memset(&aql, 0, sizeof(aql));
    aql.workgroup_size_x = 1;
    aql.workgroup_size_y = 1;
    aql.workgroup_size_z = 1;
    aql.grid_size_x = 1;
    aql.grid_size_y = 1;
    aql.grid_size_z = 1;
    aql.completion_signal = err_signal;

    switch (error_type) {
      case RECOVERY_INVALID_DIMENSION:
        aql.setup = 4;
        aql.kernel_object = good_kernel_object;
        break;
      case RECOVERY_INVALID_GROUP_MEMORY:
        aql.setup = 1;
        aql.kernel_object = good_kernel_object;
        aql.group_segment_size = (uint32_t)-1;
        break;
      case RECOVERY_INVALID_KERNEL_OBJECT:
        aql.setup = 1;
        aql.kernel_object = 0;
        break;
      case RECOVERY_INVALID_PACKET_FORMAT:
        aql.setup = 1;
        aql.kernel_object = good_kernel_object;
        break;
      case RECOVERY_TRAP_ABORT:
        aql.setup = 1;
        aql.kernel_object = trap_kernel_object;
        {
          hsa_amd_memory_pool_t global_pool;
          global_pool.handle = (uint64_t)-1;
          err = hsa_amd_agent_iterate_memory_pools(gpu,
              rocrtst::GetGlobalMemoryPool, &global_pool);
          if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "No global pool"; ReleaseResources(); return false; }

          err = hsa_amd_memory_pool_allocate(global_pool,
              sizeof(int) * 64, 0, &active_mem_);
          if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot alloc trap buf"; ReleaseResources(); return false; }

          void* trap_args = nullptr;
          err = hsa_amd_memory_pool_allocate(kernarg_pool, 8, 0, &trap_args);
          if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot alloc kernarg"; ReleaseResources(); return false; }
          active_mem2_ = trap_args;
          err = hsa_amd_agents_allow_access(1, &gpu, NULL, trap_args);
          if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot grant access"; ReleaseResources(); return false; }
          memcpy(trap_args, &active_mem_, sizeof(void*));
          aql.kernarg_address = trap_args;
        }
        break;
    }

    const uint32_t queue_mask = err_queue->size - 1;
    uint64_t index = hsa_queue_load_write_index_relaxed(err_queue);
    hsa_queue_store_write_index_relaxed(err_queue, index + 1);

    rocrtst::WriteAQLToQueueLoc(err_queue, index, &aql);

    uint32_t aql_header;
    if (error_type == RECOVERY_INVALID_PACKET_FORMAT) {
      aql_header = 0xFFFF;
    } else {
      aql_header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
      aql_header |= HSA_FENCE_SCOPE_SYSTEM
                     << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
      aql_header |= HSA_FENCE_SCOPE_SYSTEM
                     << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
    }

    rocrtst::AtomicSetPacketHeader(aql_header, aql.setup,
        &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
            err_queue->base_address))[index & queue_mask]);

    hsa_signal_store_relaxed(err_queue->doorbell_signal, index);

    bool cb_fired = WaitForCallback(err_data, kCallbackTimeoutMs);
    if (!cb_fired) {
      ADD_FAILURE() << "Error callback did not fire within "
          << kCallbackTimeoutMs << "ms";
      ReleaseResources(); return false;
    }
    EXPECT_EQ(err_data.received_status.load(), expected_status)
        << "Callback reported unexpected error status";
    EXPECT_FALSE(err_data.queue_mismatch.load())
        << "Callback received wrong queue pointer";

    // --- Phase 2: Destroy faulted queue ---
    // Queue must be destroyed before err_data goes out of scope, since
    // the callback references &err_data.  Clear from guard so destructor
    // does not double-destroy.
    ReleaseResources();

    if (verbosity() > 0) {
      std::cout << " recovered..." << std::flush;
    }

    // --- Phase 3: Create new queue and dispatch good kernel ---
    hsa_queue_t* good_queue = nullptr;
    RecoveryTestData good_data;
    good_data.queue_pointer = &good_queue;

    err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                           RecoveryErrorCallback, &good_data, 0, 0,
                           &good_queue);
    if (err != HSA_STATUS_SUCCESS) {
      ADD_FAILURE() << "Failed to create new queue after "
          "destroying faulted queue — possible KFD resource leak";
      ReleaseResources(); return false;
    }
    active_queue_ = good_queue;

    hsa_signal_t good_signal;
    err = hsa_signal_create(1, 0, NULL, &good_signal);
    if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot create signal"; ReleaseResources(); return false; }
    active_signal_ = good_signal;

    hsa_kernel_dispatch_packet_t good_aql;
    memset(&good_aql, 0, sizeof(good_aql));
    good_aql.setup = 1;
    good_aql.workgroup_size_x = 1;
    good_aql.workgroup_size_y = 1;
    good_aql.workgroup_size_z = 1;
    good_aql.grid_size_x = 1;
    good_aql.grid_size_y = 1;
    good_aql.grid_size_z = 1;
    good_aql.kernel_object = good_kernel_object;
    good_aql.completion_signal = good_signal;

    const uint32_t good_mask = good_queue->size - 1;
    uint64_t good_index = hsa_queue_load_write_index_relaxed(good_queue);
    hsa_queue_store_write_index_relaxed(good_queue, good_index + 1);

    rocrtst::WriteAQLToQueueLoc(good_queue, good_index, &good_aql);

    uint32_t good_header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    good_header |= HSA_FENCE_SCOPE_SYSTEM
                   << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
    good_header |= HSA_FENCE_SCOPE_SYSTEM
                   << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;

    rocrtst::AtomicSetPacketHeader(good_header, good_aql.setup,
        &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
            good_queue->base_address))[good_index & good_mask]);

    hsa_signal_store_relaxed(good_queue->doorbell_signal, good_index);

    uint64_t timeout = GetTimeoutTimestamp(kDispatchTimeoutSec);
    hsa_signal_value_t completion = hsa_signal_wait_scacquire(
        good_signal, HSA_SIGNAL_CONDITION_LT, 1, timeout,
        HSA_WAIT_STATE_ACTIVE);
    if (completion != 0) {
      ADD_FAILURE() << "Good dispatch failed after queue recovery — agent state "
                       "may be corrupted by previous error";
      ReleaseResources(); return false;
    }

    EXPECT_FALSE(good_data.cb_triggered.load())
        << "Error callback fired on the recovery queue during a valid dispatch";

    ReleaseResources();

    if (verbosity() > 0) {
      std::cout << " verified OK" << std::endl;
    }
  }

  clear_code_object();
  return true;
}

void QueueErrorRecoveryTest::TestRecoveryTrapAbort() {
  if (verbosity() > 0)
    std::cout << "  --- Recovery: Trap Abort (s_trap 2) ---" << std::endl;
  RunOnAllGPUs(RECOVERY_TRAP_ABORT, HSA_STATUS_ERROR_EXCEPTION);
}

bool QueueErrorRecoveryTest::DispatchGoodKernel(hsa_agent_t gpu,
                                                hsa_queue_t* queue,
                                                hsa_amd_memory_pool_t kernarg_pool,
                                                uint64_t kernel_obj) {
  hsa_signal_t signal;
  if (hsa_signal_create(1, 0, NULL, &signal) != HSA_STATUS_SUCCESS)
    return false;

  hsa_kernel_dispatch_packet_t aql;
  memset(&aql, 0, sizeof(aql));
  aql.setup = 1;
  aql.workgroup_size_x = 1;
  aql.workgroup_size_y = 1;
  aql.workgroup_size_z = 1;
  aql.grid_size_x = 1;
  aql.grid_size_y = 1;
  aql.grid_size_z = 1;
  aql.kernel_object = kernel_obj;
  aql.completion_signal = signal;

  const uint32_t mask = queue->size - 1;
  uint64_t index = hsa_queue_load_write_index_relaxed(queue);
  hsa_queue_store_write_index_relaxed(queue, index + 1);
  rocrtst::WriteAQLToQueueLoc(queue, index, &aql);

  uint32_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
  header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
  rocrtst::AtomicSetPacketHeader(header, aql.setup,
      &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
          queue->base_address))[index & mask]);
  hsa_signal_store_relaxed(queue->doorbell_signal, index);

  uint64_t timeout = GetTimeoutTimestamp(kDispatchTimeoutSec);
  hsa_signal_value_t result = hsa_signal_wait_scacquire(
      signal, HSA_SIGNAL_CONDITION_LT, 1, timeout, HSA_WAIT_STATE_ACTIVE);
  if (result == 0) {
    // Dispatch completed — safe to destroy signal immediately.
    hsa_signal_destroy(signal);
  } else {
    // Dispatch timed out — the pending packet still references this signal.
    // Hand it to the caller via active_signal_ so ReleaseResources() destroys
    // the queue first (retiring the packet) before destroying the signal.
    active_signal_ = signal;
  }
  return (result == 0);
}

static const int kMultiQueueCount = 16;

void QueueErrorRecoveryTest::TestMultiQueueParallelErrors() {
  if (verbosity() > 0)
    std::cout << "  --- Multi-Queue Parallel Errors (" << kMultiQueueCount
              << " queues) ---" << std::endl;

  hsa_status_t err;
  std::vector<hsa_agent_t> cpus, gpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  for (auto& gpu : gpus) {
    uint32_t features = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_FEATURE, &features);
    if (!(features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) continue;

    char name[64] = {0};
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name);
    if (verbosity() > 0)
      std::cout << "  GPU: " << name << std::endl;

    uint32_t queue_max = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_max);
    if (queue_max > 1024) queue_max = 1024;

    hsa_amd_memory_pool_t kernarg_pool;
    err = hsa_amd_agent_iterate_memory_pools(cpus[0],
        rocrtst::GetKernArgMemoryPool, &kernarg_pool);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);

    set_kernel_file_name("dispatch_time_kernels.hsaco");
    set_kernel_name("empty_kernel");
    err = rocrtst::LoadKernelFromObjFile(this, &gpu);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    uint64_t good_kernel = kernel_object();

    hsa_queue_t* queues[kMultiQueueCount];
    RecoveryTestData data[kMultiQueueCount];
    hsa_signal_t signals[kMultiQueueCount];

    // Phase 1: Create all queues and trigger errors simultaneously
    int created = 0;
    for (int i = 0; i < kMultiQueueCount; ++i) {
      queues[i] = nullptr;
      signals[i].handle = 0;
      data[i].queue_pointer = &queues[i];
      err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                             RecoveryErrorCallback, &data[i], 0, 0, &queues[i]);
      if (err != HSA_STATUS_SUCCESS) {
        ADD_FAILURE() << "Cannot create queue " << i;
        for (int j = 0; j < created; ++j) {
          hsa_queue_destroy(queues[j]);
          hsa_signal_destroy(signals[j]);
        }
        return;
      }
      err = hsa_signal_create(1, 0, NULL, &signals[i]);
      if (err != HSA_STATUS_SUCCESS) {
        hsa_queue_destroy(queues[i]);
        ADD_FAILURE() << "Cannot create signal " << i;
        for (int j = 0; j < created; ++j) {
          hsa_queue_destroy(queues[j]);
          hsa_signal_destroy(signals[j]);
        }
        return;
      }
      ++created;
    }

    // Submit invalid dimension to all queues
    for (int i = 0; i < kMultiQueueCount; ++i) {
      hsa_kernel_dispatch_packet_t aql;
      memset(&aql, 0, sizeof(aql));
      aql.setup = 4;
      aql.workgroup_size_x = 1;
      aql.workgroup_size_y = 1;
      aql.workgroup_size_z = 1;
      aql.grid_size_x = 1;
      aql.grid_size_y = 1;
      aql.grid_size_z = 1;
      aql.kernel_object = good_kernel;
      aql.completion_signal = signals[i];

      const uint32_t mask = queues[i]->size - 1;
      uint64_t index = hsa_queue_load_write_index_relaxed(queues[i]);
      hsa_queue_store_write_index_relaxed(queues[i], index + 1);
      rocrtst::WriteAQLToQueueLoc(queues[i], index, &aql);

      uint32_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
      header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
      header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
      rocrtst::AtomicSetPacketHeader(header, aql.setup,
          &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
              queues[i]->base_address))[index & mask]);
      hsa_signal_store_relaxed(queues[i]->doorbell_signal, index);
    }

    // Phase 2: Wait for all callbacks
    for (int i = 0; i < kMultiQueueCount; ++i) {
      bool fired = WaitForCallback(data[i], kCallbackTimeoutMs);
      EXPECT_TRUE(fired) << "Queue " << i << " callback did not fire";
      EXPECT_EQ(data[i].received_status.load(),
                HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS)
          << "Queue " << i << " wrong error status";
    }

    // Phase 3: Destroy all faulted queues
    for (int i = 0; i < kMultiQueueCount; ++i) {
      err = hsa_queue_destroy(queues[i]);
      EXPECT_EQ(err, HSA_STATUS_SUCCESS) << "Failed to destroy queue " << i;
      hsa_signal_destroy(signals[i]);
    }

    if (verbosity() > 0)
      std::cout << "    All " << kMultiQueueCount
                << " faulted queues destroyed" << std::endl;

    // Phase 4: Create new queues and verify good dispatch on each
    for (int i = 0; i < kMultiQueueCount; ++i) {
      hsa_queue_t* rq = nullptr;
      err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                             NULL, NULL, 0, 0, &rq);
      ASSERT_EQ(err, HSA_STATUS_SUCCESS) << "Failed to create recovery queue "
          << i << " — possible KFD resource leak";

      bool ok = DispatchGoodKernel(gpu, rq, kernarg_pool, good_kernel);
      EXPECT_TRUE(ok) << "Good dispatch failed on recovery queue " << i;
      hsa_queue_destroy(rq);
    }

    if (verbosity() > 0)
      std::cout << "    All " << kMultiQueueCount
                << " recovery queues dispatched OK" << std::endl;

    clear_code_object();
  }
}

void QueueErrorRecoveryTest::TestInterleavedGoodBadDispatches() {
  if (verbosity() > 0)
    std::cout << "  --- Interleaved Good/Bad Dispatches ---" << std::endl;

  hsa_status_t err;
  std::vector<hsa_agent_t> cpus, gpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  for (auto& gpu : gpus) {
    uint32_t features = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_FEATURE, &features);
    if (!(features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) continue;

    char name[64] = {0};
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name);
    if (verbosity() > 0)
      std::cout << "  GPU: " << name << std::endl;

    uint32_t queue_max = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_max);
    if (queue_max > 1024) queue_max = 1024;

    hsa_amd_memory_pool_t kernarg_pool;
    err = hsa_amd_agent_iterate_memory_pools(cpus[0],
        rocrtst::GetKernArgMemoryPool, &kernarg_pool);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);

    set_kernel_file_name("dispatch_time_kernels.hsaco");
    set_kernel_name("empty_kernel");
    err = rocrtst::LoadKernelFromObjFile(this, &gpu);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    uint64_t good_kernel = kernel_object();

    for (int cycle = 0; cycle < 3; ++cycle) {
      if (verbosity() > 0)
        std::cout << "    Cycle " << (cycle + 1) << "/3:" << std::flush;

      ReleaseResources();
      hsa_queue_t* queue = nullptr;
      RecoveryTestData td;
      td.queue_pointer = &queue;

      err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                             RecoveryErrorCallback, &td, 0, 0, &queue);
      if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot create queue"; ReleaseResources(); return; }
      active_queue_ = queue;

      // Step 1: Good dispatch
      bool ok = DispatchGoodKernel(gpu, queue, kernarg_pool, good_kernel);
      if (!ok) { ADD_FAILURE() << "Initial good dispatch failed"; ReleaseResources(); return; }
      EXPECT_FALSE(td.cb_triggered.load()) << "Spurious callback on good dispatch";
      if (verbosity() > 0) std::cout << " good1" << std::flush;

      // Step 2: Bad dispatch (invalid dimension)
      td.cb_triggered.store(false);
      td.received_status.store(HSA_STATUS_SUCCESS);
      {
        hsa_signal_t bad_sig;
        err = hsa_signal_create(1, 0, NULL, &bad_sig);
        if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot create signal"; ReleaseResources(); return; }
        active_signal_ = bad_sig;

        hsa_kernel_dispatch_packet_t aql;
        memset(&aql, 0, sizeof(aql));
        aql.setup = 4;
        aql.workgroup_size_x = 1;
        aql.workgroup_size_y = 1;
        aql.workgroup_size_z = 1;
        aql.grid_size_x = 1;
        aql.grid_size_y = 1;
        aql.grid_size_z = 1;
        aql.kernel_object = good_kernel;
        aql.completion_signal = bad_sig;

        const uint32_t mask = queue->size - 1;
        uint64_t index = hsa_queue_load_write_index_relaxed(queue);
        hsa_queue_store_write_index_relaxed(queue, index + 1);
        rocrtst::WriteAQLToQueueLoc(queue, index, &aql);

        uint32_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
        header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
        header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
        rocrtst::AtomicSetPacketHeader(header, aql.setup,
            &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
                queue->base_address))[index & mask]);
        hsa_signal_store_relaxed(queue->doorbell_signal, index);

        bool fired = WaitForCallback(td, kCallbackTimeoutMs);
        if (!fired) { ADD_FAILURE() << "Error callback did not fire"; ReleaseResources(); return; }
        EXPECT_EQ(td.received_status.load(),
                  HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);
        hsa_signal_destroy(bad_sig);
        active_signal_.handle = 0;
      }
      if (verbosity() > 0) std::cout << " bad" << std::flush;

      // Step 3: Destroy and recreate
      ReleaseResources();

      RecoveryTestData td2;
      hsa_queue_t* queue2 = nullptr;
      td2.queue_pointer = &queue2;
      err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                             RecoveryErrorCallback, &td2, 0, 0, &queue2);
      if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot create recovery queue"; ReleaseResources(); return; }
      active_queue_ = queue2;

      // Step 4: Good dispatch on new queue
      ok = DispatchGoodKernel(gpu, queue2, kernarg_pool, good_kernel);
      if (!ok) { ADD_FAILURE() << "Good dispatch after recovery failed"; ReleaseResources(); return; }
      EXPECT_FALSE(td2.cb_triggered.load()) << "Spurious callback on recovery";
      ReleaseResources();
      if (verbosity() > 0) std::cout << " good2 OK" << std::endl;
    }

    clear_code_object();
  }
}

void QueueErrorRecoveryTest::TestCrossAgentRecovery() {
  if (verbosity() > 0)
    std::cout << "  --- Cross-Agent Recovery ---" << std::endl;

  hsa_status_t err;
  std::vector<hsa_agent_t> cpus, gpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // Filter to dispatch-capable GPUs
  std::vector<hsa_agent_t> dispatch_gpus;
  for (auto& gpu : gpus) {
    uint32_t features = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_FEATURE, &features);
    if (features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)
      dispatch_gpus.push_back(gpu);
  }

  if (dispatch_gpus.size() < 2) {
    std::cout << "  SKIPPED: requires 2+ GPUs (found "
              << dispatch_gpus.size() << ")" << std::endl;
    return;
  }

  hsa_amd_memory_pool_t kernarg_pool;
  err = hsa_amd_agent_iterate_memory_pools(cpus[0],
      rocrtst::GetKernArgMemoryPool, &kernarg_pool);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  for (unsigned int i = 0; i < dispatch_gpus.size(); ++i) {
    hsa_agent_t err_gpu = dispatch_gpus[i];
    hsa_agent_t good_gpu = dispatch_gpus[(i + 1) % dispatch_gpus.size()];

    char err_name[64] = {0}, good_name[64] = {0};
    hsa_agent_get_info(err_gpu, HSA_AGENT_INFO_NAME, err_name);
    hsa_agent_get_info(good_gpu, HSA_AGENT_INFO_NAME, good_name);
    if (verbosity() > 0)
      std::cout << "    Error on " << err_name << ", recover on "
                << good_name << "..." << std::flush;

    uint32_t queue_max = 0;
    hsa_agent_get_info(err_gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_max);
    if (queue_max > 1024) queue_max = 1024;

    // Load kernel for error GPU
    set_kernel_file_name("dispatch_time_kernels.hsaco");
    set_kernel_name("empty_kernel");
    err = rocrtst::LoadKernelFromObjFile(this, &err_gpu);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    uint64_t err_kernel = kernel_object();

    // Trigger error on err_gpu
    ReleaseResources();
    hsa_queue_t* eq = nullptr;
    RecoveryTestData ed;
    ed.queue_pointer = &eq;
    err = hsa_queue_create(err_gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                           RecoveryErrorCallback, &ed, 0, 0, &eq);
    if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot create queue"; ReleaseResources(); return; }
    active_queue_ = eq;

    hsa_signal_t esig;
    err = hsa_signal_create(1, 0, NULL, &esig);
    if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot create signal"; ReleaseResources(); return; }
    active_signal_ = esig;

    hsa_kernel_dispatch_packet_t aql;
    memset(&aql, 0, sizeof(aql));
    aql.setup = 4;
    aql.workgroup_size_x = 1;
    aql.workgroup_size_y = 1;
    aql.workgroup_size_z = 1;
    aql.grid_size_x = 1;
    aql.grid_size_y = 1;
    aql.grid_size_z = 1;
    aql.kernel_object = err_kernel;
    aql.completion_signal = esig;

    const uint32_t mask = eq->size - 1;
    uint64_t index = hsa_queue_load_write_index_relaxed(eq);
    hsa_queue_store_write_index_relaxed(eq, index + 1);
    rocrtst::WriteAQLToQueueLoc(eq, index, &aql);

    uint32_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
    rocrtst::AtomicSetPacketHeader(header, aql.setup,
        &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
            eq->base_address))[index & mask]);
    hsa_signal_store_relaxed(eq->doorbell_signal, index);

    bool fired = WaitForCallback(ed, kCallbackTimeoutMs);
    if (!fired) { ADD_FAILURE() << "Error callback did not fire on " << err_name; ReleaseResources(); return; }

    ReleaseResources();

    // Now dispatch on good_gpu
    uint32_t gq_max = 0;
    hsa_agent_get_info(good_gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &gq_max);
    if (gq_max > 1024) gq_max = 1024;

    err = rocrtst::LoadKernelFromObjFile(this, &good_gpu);
    if (err != HSA_STATUS_SUCCESS) { ADD_FAILURE() << "Cannot load kernel"; ReleaseResources(); return; }
    uint64_t good_kernel = kernel_object();

    hsa_queue_t* gq = nullptr;
    err = hsa_queue_create(good_gpu, gq_max, HSA_QUEUE_TYPE_SINGLE,
                           NULL, NULL, 0, 0, &gq);
    if (err != HSA_STATUS_SUCCESS) {
      ADD_FAILURE() << "Failed to create queue on " << good_name
          << " after error on " << err_name;
      return;
    }
    active_queue_ = gq;

    bool ok = DispatchGoodKernel(good_gpu, gq, kernarg_pool, good_kernel);
    if (!ok) {
      ADD_FAILURE() << "Good dispatch on " << good_name
          << " failed after error on " << err_name
          << " — cross-agent state corruption";
      ReleaseResources();
      return;
    }
    ReleaseResources();

    if (verbosity() > 0)
      std::cout << " OK" << std::endl;
    clear_code_object();
  }
}

static const int kExtendedCycles = 20;

void QueueErrorRecoveryTest::TestExtendedRecoveryCycles() {
  if (verbosity() > 0)
    std::cout << "  --- Extended Recovery Cycles (" << kExtendedCycles
              << " cycles, all error types) ---" << std::endl;

  hsa_status_t err;
  std::vector<hsa_agent_t> cpus, gpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  struct ErrorSpec {
    RecoveryErrorType type;
    hsa_status_t status;
    const char* name;
  };
  ErrorSpec errors[] = {
    {RECOVERY_INVALID_DIMENSION, HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS,
     "InvalidDimension"},
    {RECOVERY_INVALID_GROUP_MEMORY, HSA_STATUS_ERROR_INVALID_ALLOCATION,
     "InvalidGroupMemory"},
    {RECOVERY_INVALID_KERNEL_OBJECT, HSA_STATUS_ERROR_INVALID_CODE_OBJECT,
     "InvalidKernelObject"},
    {RECOVERY_INVALID_PACKET_FORMAT, HSA_STATUS_ERROR_INVALID_PACKET_FORMAT,
     "InvalidPacketFormat"},
  };

  for (auto& gpu : gpus) {
    uint32_t features = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_FEATURE, &features);
    if (!(features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) continue;

    char name[64] = {0};
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name);
    if (verbosity() > 0)
      std::cout << "  GPU: " << name << std::endl;

    for (auto& e : errors) {
      if (verbosity() > 0)
        std::cout << "    " << e.name << ": " << std::flush;
      if (!RunRecoveryCycles(cpus[0], gpu, e.type, e.status, kExtendedCycles))
        return;
      if (verbosity() > 0)
        std::cout << "    " << kExtendedCycles << " cycles OK" << std::endl;
    }
  }
}

// Fuzz test: random error types, random GPUs, and random delays between
// cycles. Runs for 30 seconds by default. Catches race conditions and
// edge cases that deterministic tests miss.
static const int kFuzzDefaultSeconds = 30;

void QueueErrorRecoveryTest::TestFuzzRecovery() {
  hsa_status_t err;

  std::vector<hsa_agent_t> cpus, gpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // Filter to dispatch-capable GPUs, skip gfx110X for trap tests
  std::vector<hsa_agent_t> dispatch_gpus;
  std::vector<bool> supports_trap;
  for (auto& gpu : gpus) {
    uint32_t features = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_FEATURE, &features);
    if (!(features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) continue;
    char name[64] = {0};
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name);
    dispatch_gpus.push_back(gpu);
    supports_trap.push_back(std::string(name).compare(0, 6, "gfx110") != 0);
  }

  if (dispatch_gpus.empty()) {
    std::cout << "  SKIPPED: no dispatch-capable GPUs" << std::endl;
    return;
  }

  hsa_amd_memory_pool_t kernarg_pool;
  err = hsa_amd_agent_iterate_memory_pools(cpus[0],
      rocrtst::GetKernArgMemoryPool, &kernarg_pool);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // Error types with expected status codes
  struct ErrorSpec {
    RecoveryErrorType type;
    hsa_status_t status;
    bool needs_trap;
  };
  static const ErrorSpec errors[] = {
    {RECOVERY_INVALID_DIMENSION, HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS, false},
    {RECOVERY_INVALID_GROUP_MEMORY, HSA_STATUS_ERROR_INVALID_ALLOCATION, false},
    {RECOVERY_INVALID_KERNEL_OBJECT, HSA_STATUS_ERROR_INVALID_CODE_OBJECT, false},
    {RECOVERY_INVALID_PACKET_FORMAT, HSA_STATUS_ERROR_INVALID_PACKET_FORMAT, false},
    {RECOVERY_TRAP_ABORT, HSA_STATUS_ERROR_EXCEPTION, true},
  };
  static const int kNumErrors = sizeof(errors) / sizeof(errors[0]);

  uint64_t seed_val =
      static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  std::mt19937_64 rng(seed_val);

  uint32_t fuzz_seconds = kFuzzDefaultSeconds;
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(fuzz_seconds);

  std::cout << "  Fuzz mode: " << fuzz_seconds << "s, seed=" << seed_val
            << ", " << dispatch_gpus.size() << " GPU(s)" << std::endl;

  std::uniform_int_distribution<int> gpu_dist(0, dispatch_gpus.size() - 1);
  std::uniform_int_distribution<int> err_dist(0, kNumErrors - 1);
  std::uniform_int_distribution<int> delay_dist(0, 50);

  uint32_t rounds = 0;
  uint32_t skipped_trap = 0;

  while (std::chrono::steady_clock::now() < deadline) {
    int gpu_idx = gpu_dist(rng);
    hsa_agent_t gpu = dispatch_gpus[gpu_idx];

    // Pick random error, skip trap on gfx110X
    int err_idx = err_dist(rng);
    if (errors[err_idx].needs_trap && !supports_trap[gpu_idx]) {
      ++skipped_trap;
      continue;
    }

    // Run 1 recovery cycle with the random error type
    if (!RunRecoveryCycles(cpus[0], gpu, errors[err_idx].type,
                           errors[err_idx].status, 1)) {
      ADD_FAILURE() << "Fuzz round " << rounds << " failed: error_type="
                    << err_idx << " gpu=" << gpu_idx
                    << " seed=" << seed_val;
      return;
    }

    // Random delay between cycles (0-50ms)
    int delay = delay_dist(rng);
    if (delay > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(delay));

    ++rounds;
    if (verbosity() > 1 && (rounds % 100 == 0))
      std::cout << "    " << rounds << " rounds..." << std::endl;
  }

  if (verbosity() > 0)
    std::cout << "  Fuzz completed: " << rounds << " rounds, "
              << skipped_trap << " trap-skips" << std::endl;

  clear_code_object();
}
