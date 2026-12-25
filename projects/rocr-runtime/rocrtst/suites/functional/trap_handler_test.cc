/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @file trap_handler_test.cc
 * @brief Comprehensive tests for ROCr trap handler functionality
 *
 * This test suite validates that the ROCr trap handler correctly:
 * - Detects various GPU exceptions (traps, memory violations, illegal instructions)
 * - Reports exceptions via queue error callbacks
 * - Maps hardware exception codes to correct HSA status values
 *
 * Tests run on all available GPU agents to ensure coverage across GFX generations.
 */

#include "suites/functional/trap_handler_test.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "common/platform_filter.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

// Number of work items for test kernels
static const uint32_t kNumWorkItems = 64;

// Timeout for waiting on trap (milliseconds)
static const uint64_t kTrapTimeoutMs = 5000;

// Queue error callback function
static void TrapErrorCallback(hsa_status_t status, hsa_queue_t* source, void* data) {
  TrapTestData* test_data = reinterpret_cast<TrapTestData*>(data);
  if (test_data == nullptr) {
    std::cerr << "ERROR: Trap callback received null data pointer" << std::endl;
    return;
  }

  test_data->received_status.store(status, std::memory_order_release);

  // Ask the queue which wave exception fired. Query the queue handed to the
  // callback (it may be an intercept queue when a tool is loaded).
  uint32_t reason = 0;
  hsa_status_t query = source == nullptr
      ? HSA_STATUS_ERROR_INVALID_QUEUE
      : hsa_amd_queue_get_info(source, HSA_AMD_QUEUE_INFO_EXCEPTION_REASON, &reason);
  if (query == static_cast<hsa_status_t>(HSA_STATUS_ERROR_NOT_SUPPORTED)) {
    test_data->reason_unsupported.store(true, std::memory_order_release);
  } else if (query != HSA_STATUS_SUCCESS) {
    test_data->reason_query_failed.store(true, std::memory_order_release);
  }
  test_data->exception_reason.store(reason, std::memory_order_release);

  // Verify queue pointer if available
  if (test_data->queue_pointer != nullptr) {
    hsa_queue_t* expected_queue = *(test_data->queue_pointer);
    if (expected_queue != nullptr) {
      if (source == nullptr) {
        std::cerr << "ERROR: Queue source is NULL in callback" << std::endl;
        test_data->queue_mismatch.store(true, std::memory_order_release);
      } else if (source->id != expected_queue->id) {
        std::cerr << "ERROR: Queue ID mismatch in callback. "
                  << "Expected: " << expected_queue->id << " Got: " << source->id << std::endl;
        test_data->queue_mismatch.store(true, std::memory_order_release);
      }
    }
  }

  // Set last, so the waiting thread sees every field above once it observes this.
  test_data->trap_triggered.store(true, std::memory_order_release);
}

TrapHandlerTest::TrapHandlerTest() : TestBase() {
  set_num_iteration(1);
  set_title("ROCr Trap Handler Tests");
  set_description(
      "Comprehensive test suite for ROCr trap handler functionality. "
      "Tests S_TRAP instructions, memory violations, illegal instructions, "
      "and math exceptions across all GPU agents.");
  set_kernel_file_name("trap_handler_test_kernels.hsaco");
}

TrapHandlerTest::~TrapHandlerTest() {}

void TrapHandlerTest::SetUp() {
  hsa_status_t err;

  TestBase::SetUp();
  if (test_skipped_) return;

  err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  err = rocrtst::SetPoolsTypical(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
}

void TrapHandlerTest::Run() {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
  TestBase::Run();
}

void TrapHandlerTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

void TrapHandlerTest::DisplayResults() const {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  std::cout << "\n=== Trap Handler Test Results ===" << std::endl;
  std::cout << "Passed: " << tests_passed_ << std::endl;
  std::cout << "Failed: " << tests_failed_ << std::endl;
  std::cout << "=================================" << std::endl;
}

void TrapHandlerTest::Close() { TestBase::Close(); }

bool TrapHandlerTest::RunTrapTest(hsa_agent_t cpuAgent, hsa_agent_t gpuAgent,
                                  const char* kernel_name, hsa_status_t expected_status,
                                  bool pass_null_ptr, int out_multiplier,
                                  uint32_t expected_reason) {
  hsa_status_t err;
  hsa_queue_t* queue = nullptr;
  hsa_signal_t signal = {0};
  bool test_passed = true;

  // Get GPU name for logging
  char gpu_name[64] = {0};
  hsa_agent_get_info(gpuAgent, HSA_AGENT_INFO_NAME, gpu_name);

  std::cout << "  Testing " << kernel_name << " on " << gpu_name << "... ";

  // Initialize test data
  TrapTestData test_data;
  test_data.queue_pointer = &queue;

  // Get queue size
  uint32_t queue_size = 0;
  err = hsa_agent_get_info(gpuAgent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size);
  if (err != HSA_STATUS_SUCCESS) {
    std::cout << "FAILED (cannot get queue size)" << std::endl;
    return false;
  }

  // Create queue with error callback. Use SINGLE since this is a single-producer test.
  err = hsa_queue_create(gpuAgent, queue_size, HSA_QUEUE_TYPE_SINGLE, TrapErrorCallback, &test_data,
                         0, 0, &queue);
  if (err != HSA_STATUS_SUCCESS) {
    std::cout << "FAILED (cannot create queue)" << std::endl;
    return false;
  }

  // Find memory pools
  hsa_amd_memory_pool_t kernarg_pool;
  err = hsa_amd_agent_iterate_memory_pools(cpuAgent, rocrtst::GetKernArgMemoryPool, &kernarg_pool);
  if (err != HSA_STATUS_SUCCESS) {
    hsa_queue_destroy(queue);
    std::cout << "FAILED (no kernarg pool)" << std::endl;
    return false;
  }

  hsa_amd_memory_pool_t global_pool;
  err = hsa_amd_agent_iterate_memory_pools(cpuAgent, rocrtst::GetGlobalMemoryPool, &global_pool);
  if (err != HSA_STATUS_SUCCESS) {
    hsa_queue_destroy(queue);
    std::cout << "FAILED (no global pool)" << std::endl;
    return false;
  }

  // Allocate output buffer
  int* out_buffer = nullptr;
  err = hsa_amd_memory_pool_allocate(global_pool, kNumWorkItems * sizeof(int), 0,
                                     reinterpret_cast<void**>(&out_buffer));
  if (err != HSA_STATUS_SUCCESS) {
    hsa_queue_destroy(queue);
    std::cout << "FAILED (cannot allocate output buffer)" << std::endl;
    return false;
  }

  err = hsa_amd_agents_allow_access(1, &gpuAgent, NULL, out_buffer);
  if (err != HSA_STATUS_SUCCESS) {
    hsa_memory_free(out_buffer);
    hsa_queue_destroy(queue);
    std::cout << "FAILED (cannot allow GPU access)" << std::endl;
    return false;
  }

  memset(out_buffer, 0, kNumWorkItems * sizeof(int));

  // Allocate pointer buffer for memory violation test
  int* ptr_buffer = nullptr;
  if (!pass_null_ptr) {
    err = hsa_amd_memory_pool_allocate(global_pool, kNumWorkItems * sizeof(int), 0,
                                       reinterpret_cast<void**>(&ptr_buffer));
    if (err != HSA_STATUS_SUCCESS) {
      hsa_memory_free(out_buffer);
      hsa_queue_destroy(queue);
      std::cout << "FAILED (cannot allocate ptr buffer)" << std::endl;
      return false;
    }
    err = hsa_amd_agents_allow_access(1, &gpuAgent, NULL, ptr_buffer);
    if (err != HSA_STATUS_SUCCESS) {
      hsa_memory_free(ptr_buffer);
      hsa_memory_free(out_buffer);
      hsa_queue_destroy(queue);
      std::cout << "FAILED (cannot allow GPU access to ptr buffer)" << std::endl;
      return false;
    }
    memset(ptr_buffer, 0x42, kNumWorkItems * sizeof(int));
  }

  // Load the kernel before sizing the kernarg buffer: the descriptor's
  // kernarg segment covers the implicit arguments too, and a fixed size would
  // leave those unzeroed.
  set_kernel_name(kernel_name);
  err = rocrtst::LoadKernelFromObjFile(this, &gpuAgent);
  if (err != HSA_STATUS_SUCCESS) {
    if (ptr_buffer) hsa_memory_free(ptr_buffer);
    hsa_memory_free(out_buffer);
    hsa_queue_destroy(queue);
    std::cout << "FAILED (kernel not found: " << kernel_name << ")" << std::endl;
    return false;  // Kernel loading failure is a test failure
  }

  // Kernel arguments. Every kernel here takes either [out] or [ptr, out],
  // so never allocate less than two pointers even if the descriptor is
  // smaller.
  const size_t kExplicitKernargSize = 2 * sizeof(void*);
  const size_t max_kernarg_size =
      kernarg_size() > kExplicitKernargSize ? kernarg_size() : kExplicitKernargSize;

  void* kern_args = nullptr;
  err = hsa_amd_memory_pool_allocate(kernarg_pool, max_kernarg_size, 0, &kern_args);
  if (err != HSA_STATUS_SUCCESS) {
    if (ptr_buffer) hsa_memory_free(ptr_buffer);
    hsa_memory_free(out_buffer);
    hsa_queue_destroy(queue);
    std::cout << "FAILED (cannot allocate kernargs)" << std::endl;
    return false;
  }

  err = hsa_amd_agents_allow_access(1, &gpuAgent, NULL, kern_args);
  if (err != HSA_STATUS_SUCCESS) {
    hsa_memory_free(kern_args);
    if (ptr_buffer) hsa_memory_free(ptr_buffer);
    hsa_memory_free(out_buffer);
    hsa_queue_destroy(queue);
    std::cout << "FAILED (cannot allow kernarg access)" << std::endl;
    return false;
  }

  // Zero-initialize kernarg buffer
  memset(kern_args, 0, max_kernarg_size);

  // Set kernel arguments based on kernel type
  bool is_memory_violation = (strstr(kernel_name, "memory_violation") != nullptr);

  if (is_memory_violation) {
    // trap_memory_violation(__global int *ptr, __global int *out)
    // ABI layout: [ptr at offset 0, out at offset 8]
    void** args = reinterpret_cast<void**>(kern_args);
    args[0] = pass_null_ptr ? nullptr : ptr_buffer;  // ptr
    args[1] = out_buffer;                            // out
  } else {
    // Single pointer kernels: trap_abort, trap_debugger, trap_generic, etc.
    // ABI layout: [out at offset 0]
    void** args = reinterpret_cast<void**>(kern_args);
    args[0] = out_buffer;
  }

  // Create completion signal
  err = hsa_signal_create(1, 0, NULL, &signal);
  if (err != HSA_STATUS_SUCCESS) {
    hsa_memory_free(kern_args);
    if (ptr_buffer) hsa_memory_free(ptr_buffer);
    hsa_memory_free(out_buffer);
    hsa_queue_destroy(queue);
    std::cout << "FAILED (cannot create signal)" << std::endl;
    return false;
  }

  // Create and dispatch AQL packet
  hsa_kernel_dispatch_packet_t aql;
  memset(&aql, 0, sizeof(aql));

  aql.setup = 1;
  aql.workgroup_size_x = kNumWorkItems;
  aql.workgroup_size_y = 1;
  aql.workgroup_size_z = 1;
  aql.grid_size_x = kNumWorkItems;
  aql.grid_size_y = 1;
  aql.grid_size_z = 1;
  aql.private_segment_size = 0;
  aql.group_segment_size = 0;
  aql.kernel_object = kernel_object();
  aql.kernarg_address = kern_args;
  aql.completion_signal = signal;

  const uint32_t queue_mask = queue->size - 1;
  uint64_t index = hsa_queue_load_write_index_relaxed(queue);
  hsa_queue_store_write_index_relaxed(queue, index + 1);

  hsa_kernel_dispatch_packet_t* queue_packet =
      reinterpret_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address) + (index & queue_mask);

  // Copy packet (except header)
  memcpy(reinterpret_cast<char*>(queue_packet) + 4, reinterpret_cast<char*>(&aql) + 4,
         sizeof(aql) - 4);

  // Set header atomically
  uint32_t aql_header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  aql_header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
  aql_header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;

  __atomic_store_n(reinterpret_cast<uint32_t*>(queue_packet), aql_header | (aql.setup << 16),
                   __ATOMIC_RELEASE);

  // Ring doorbell
  hsa_signal_store_relaxed(queue->doorbell_signal, index);

  // Wait for completion or trap
  // If we expect a trap, the signal may never complete
  bool wait_for_trap = (expected_status != HSA_STATUS_SUCCESS);
  hsa_signal_value_t completion = 1;

  if (wait_for_trap) {
    // Poll for trap callback with timeout
    auto start = std::chrono::steady_clock::now();
    while (!test_data.trap_triggered.load(std::memory_order_acquire)) {
      auto now = std::chrono::steady_clock::now();
      auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
      if (elapsed > kTrapTimeoutMs) {
        break;
      }
      // Brief sleep to avoid busy-waiting
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // If trap callback not received, wait briefly for kernel completion to avoid
    // freeing resources while dispatch may still be in-flight
    if (!test_data.trap_triggered.load(std::memory_order_acquire)) {
      hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, 500000000ULL /* 500ms */,
                                HSA_WAIT_STATE_BLOCKED);
    }
  } else {
    // Wait for normal completion
    completion = hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1,
                                           kTrapTimeoutMs * 1000000ULL, HSA_WAIT_STATE_BLOCKED);
  }

  // Check for queue ID mismatch (applies to all test types)
  if (test_data.queue_mismatch.load(std::memory_order_acquire)) {
    std::cout << "FAILED (queue ID mismatch in callback)" << std::endl;
    test_passed = false;
  }

  // Verify results
  if (test_passed && expected_status != HSA_STATUS_SUCCESS) {
    // We expected a trap
    if (!test_data.trap_triggered.load(std::memory_order_acquire)) {
      std::cout << "FAILED (trap not triggered)" << std::endl;
      test_passed = false;
    } else {
      hsa_status_t received = test_data.received_status.load(std::memory_order_acquire);
      if (received != expected_status) {
        std::cout << "FAILED (wrong status: expected 0x" << std::hex << expected_status << " got 0x"
                  << received << std::dec << ")" << std::endl;
        test_passed = false;
      } else if (expected_reason != 0 &&
                 test_data.reason_unsupported.load(std::memory_order_acquire)) {
        // The runtime cannot identify wave exceptions here (no KFD or firmware support
        // for exception debugging), so only the callback status can be checked.
        std::cout << "PASSED (exception reason not supported; status checked only)"
                  << std::endl;
      } else if (expected_reason != 0) {
        uint32_t reason = test_data.exception_reason.load(std::memory_order_acquire);
        if (test_data.reason_query_failed.load(std::memory_order_acquire)) {
          std::cout << "FAILED (HSA_AMD_QUEUE_INFO_EXCEPTION_REASON query failed)" << std::endl;
          test_passed = false;
        } else if (reason != expected_reason) {
          std::cout << "FAILED (wrong exception reason: expected 0x" << std::hex
                    << expected_reason << " got 0x" << reason << std::dec << ")" << std::endl;
          test_passed = false;
        } else {
          std::cout << "PASSED" << std::endl;
        }
      } else {
        std::cout << "PASSED" << std::endl;
      }
    }
  } else if (test_passed) {
    // We expected normal completion
    if (test_data.trap_triggered.load(std::memory_order_acquire)) {
      std::cout << "FAILED (unexpected trap)" << std::endl;
      test_passed = false;
    } else if (completion != 0) {
      std::cout << "FAILED (kernel did not complete)" << std::endl;
      test_passed = false;
    } else {
      bool output_ok = true;
      if (out_multiplier != 0) {
        // A clean completion means every work item ran to the end, so the
        // output buffer must hold the values the kernel wrote.
        int64_t bad_index = -1;
        for (uint32_t i = 0; i < kNumWorkItems; ++i) {
          if (out_buffer[i] != static_cast<int>(i) * out_multiplier) {
            bad_index = static_cast<int64_t>(i);
            break;
          }
        }
        if (bad_index >= 0) {
          std::cout << "FAILED (out[" << bad_index << "] = " << out_buffer[bad_index]
                    << ", expected " << (bad_index * out_multiplier) << ")" << std::endl;
          test_passed = false;
          output_ok = false;
        }
      }
      if (output_ok) {
        // A queue that completed normally must not report a wave exception.
        uint32_t reason = 0;
        err = hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_EXCEPTION_REASON, &reason);
        if (err == static_cast<hsa_status_t>(HSA_STATUS_ERROR_NOT_SUPPORTED)) {
          std::cout << "PASSED (exception reason not supported)" << std::endl;
        } else if (err != HSA_STATUS_SUCCESS) {
          std::cout << "FAILED (HSA_AMD_QUEUE_INFO_EXCEPTION_REASON query failed)" << std::endl;
          test_passed = false;
        } else if (reason != 0) {
          std::cout << "FAILED (unexpected exception reason 0x" << std::hex << reason << std::dec
                    << ")" << std::endl;
          test_passed = false;
        } else {
          std::cout << "PASSED" << std::endl;
        }
      }
    }
  }

  // Cleanup - destroy queue first to ensure no pending work before freeing resources
  hsa_queue_destroy(queue);
  hsa_signal_destroy(signal);
  hsa_memory_free(kern_args);
  if (ptr_buffer) hsa_memory_free(ptr_buffer);
  hsa_memory_free(out_buffer);

  return test_passed;
}

void TrapHandlerTest::RunTestOnAllGPUs(const char* kernel_name, hsa_status_t expected_status,
                                       bool pass_null_ptr, bool skip_gfx110x,
                                       int out_multiplier, uint32_t expected_reason) {
  hsa_status_t err;

  // Find all CPU agents
  std::vector<hsa_agent_t> cpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  ASSERT_GT(cpus.size(), 0u);

  // Find all GPU agents
  std::vector<hsa_agent_t> gpus;
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  ASSERT_GT(gpus.size(), 0u);

  // Run test on each GPU
  uint32_t tests_failed_before = tests_failed_;
  size_t gpus_tested = 0;
  for (size_t i = 0; i < gpus.size(); ++i) {
    char gpu_name[64] = {0};
    hsa_agent_get_info(gpus[i], HSA_AGENT_INFO_NAME, gpu_name);
    // gfx110X does not service s_trap 2 (abort), so the callback never fires.
    if (skip_gfx110x && std::string(gpu_name).compare(0, 6, "gfx110") == 0) {
      std::cout << "  Testing " << kernel_name << " on " << gpu_name << "... SKIPPED (gfx110X)"
                << std::endl;
      continue;
    }

    ++gpus_tested;
    bool passed = RunTrapTest(cpus[0], gpus[i], kernel_name, expected_status, pass_null_ptr,
                              out_multiplier, expected_reason);
    if (passed) {
      tests_passed_++;
    } else {
      tests_failed_++;
    }
  }

  // If every present GPU was skipped, record the skip so it isn't silently
  // counted as a pass. The bundled gtest predates GTEST_SKIP(), so this uses the
  // same SkippedTestTracker summary mechanism as the core dump tests; gtest
  // itself still reports the test as passed.
  if (skip_gfx110x && gpus_tested == 0) {
    const ::testing::TestInfo* info = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string testName = std::string(info->test_case_name()) + "." + info->name();
    std::string reason =
        std::string(kernel_name) + " is not supported on any present GPU (gfx110X)";
    std::cout << "[ SKIPPED ] " << reason << std::endl;
    rocrtst::SkippedTestTracker::getInstance().recordSkip(testName, reason);
    return;
  }

  // Fail the gtest if any GPU failed this test
  EXPECT_EQ(tests_failed_, tests_failed_before)
      << "Test " << kernel_name << " failed on one or more GPUs";
}

void TrapHandlerTest::TestTrapAbort() {
  std::cout << "\n--- Test: S_TRAP Abort (s_trap 2) ---" << std::endl;
  RunTestOnAllGPUs("trap_abort", HSA_STATUS_ERROR_EXCEPTION, false /* pass_null_ptr */,
                   true /* skip_gfx110x */, 0 /* out_multiplier */,
                   HSA_AMD_QUEUE_EXCEPTION_WAVE_ABORT);
}

void TrapHandlerTest::TestTrapDebugger() {
  std::cout << "\n--- Test: Debugger Trap (s_trap 3, no debugger attached) ---" << std::endl;
  // __builtin_debugtrap emits s_trap 3. With no debugger attached the trap
  // handler advances the PC past it and resumes, so the kernel completes
  // and no queue error is raised. Verify the completion rather than a
  // callback: expecting an exception here asserted behaviour the handler
  // does not have.
  RunTestOnAllGPUs("trap_debugger", HSA_STATUS_SUCCESS, false /* pass_null_ptr */,
                   false /* skip_gfx110x */, 3 /* out_multiplier */);
}

void TrapHandlerTest::TestTrapGeneric() {
  std::cout << "\n--- Test: Generic Trap (__builtin_trap) ---" << std::endl;
  RunTestOnAllGPUs("trap_generic", HSA_STATUS_ERROR_EXCEPTION, false /* pass_null_ptr */,
                   false /* skip_gfx110x */, 0 /* out_multiplier */,
                   HSA_AMD_QUEUE_EXCEPTION_WAVE_ABORT);
}

void TrapHandlerTest::TestTrapOther() {
  std::cout << "\n--- Test: Other Trap (s_trap 1) ---" << std::endl;
  // Like trap_abort, a bare s_trap is a no-op on gfx110X, so skip it there.
  RunTestOnAllGPUs("trap_other", HSA_STATUS_ERROR_EXCEPTION, false /* pass_null_ptr */,
                   true /* skip_gfx110x */, 0 /* out_multiplier */,
                   HSA_AMD_QUEUE_EXCEPTION_WAVE_TRAP);
}

void TrapHandlerTest::TestTrapIllegalInstruction() {
  std::cout << "\n--- Test: Illegal Instruction ---" << std::endl;
  // gfx110X does not report an illegal instruction to the queue, so the callback never fires.
  RunTestOnAllGPUs("trap_illegal_instruction",
                   static_cast<hsa_status_t>(HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION),
                   false /* pass_null_ptr */, true /* skip_gfx110x */);
}

void TrapHandlerTest::TestNoTrap() {
  std::cout << "\n--- Test: No Trap (control test) ---" << std::endl;
  // trap_none writes out[gid] = gid * 2. Checking the buffer makes this a
  // real control: without it the test passes on a kernel that never ran.
  RunTestOnAllGPUs("trap_none", HSA_STATUS_SUCCESS, false /* pass_null_ptr */,
                   false /* skip_gfx110x */, 2 /* out_multiplier */);
}
