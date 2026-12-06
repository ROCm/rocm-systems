/*
 * Copyright (c) 2026, Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/memory_copy_concurrency.h"

#include <cstring>
#include <iostream>
#include <thread>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "gtest/gtest.h"

MemoryCopyConcurrencyTest::MemoryCopyConcurrencyTest()
    : TestBase(),
      copy_src_buffer_(nullptr),
      copy_dst_buffer_(nullptr),
      completion_signal_({0}),
      successful_iterations_(0),
      failed_iterations_(0) {
  set_title("Memory Copy Concurrency Test");
  set_description(
      "Drives hsa_amd_memory_async_copy to a GPU destination agent, once from "
      "a single thread and once from several threads concurrently, verifying "
      "the copied contents each time.");
}

MemoryCopyConcurrencyTest::~MemoryCopyConcurrencyTest() {}

void MemoryCopyConcurrencyTest::SetUp() {
  TestBase::SetUp();
  if (test_skipped_) return;

  hsa_status_t err;

  err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  err = rocrtst::SetPoolsTypical(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  hsa_agent_t ag_list[2] = {*gpu_device1(), *cpu_device()};

  // Allocate copy source buffer
  err = hsa_amd_memory_pool_allocate(cpu_pool(), kCopySize, 0, &copy_src_buffer_);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
  err = hsa_amd_agents_allow_access(2, ag_list, NULL, copy_src_buffer_);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  // Initialize source with pattern
  memset(copy_src_buffer_, 0xAB, kCopySize);

  // Allocate copy destination buffer. It stays in the host pool, with access granted to
  // the GPU, so that the test can memset and memcmp it directly. The transfer still runs
  // on the GPU's copy path: hsa_amd_memory_async_copy picks the engine from the agent
  // pair, and the destination agent passed below is gpu_device1(), not a CPU agent.
  err = hsa_amd_memory_pool_allocate(cpu_pool(), kCopySize, 0, &copy_dst_buffer_);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
  err = hsa_amd_agents_allow_access(2, ag_list, NULL, copy_dst_buffer_);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
  memset(copy_dst_buffer_, 0, kCopySize);

  // Create completion signal
  err = hsa_signal_create(1, 0, nullptr, &completion_signal_);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
}

void MemoryCopyConcurrencyTest::Run() {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
  TestBase::Run();
}

void MemoryCopyConcurrencyTest::Close() {
  if (copy_src_buffer_) {
    hsa_amd_memory_pool_free(copy_src_buffer_);
    copy_src_buffer_ = nullptr;
  }
  if (copy_dst_buffer_) {
    hsa_amd_memory_pool_free(copy_dst_buffer_);
    copy_dst_buffer_ = nullptr;
  }

  if (completion_signal_.handle != 0) {
    hsa_signal_destroy(completion_signal_);
    completion_signal_.handle = 0;
  }

  TestBase::Close();
}

void MemoryCopyConcurrencyTest::AbandonSharedResources() {
  copy_src_buffer_ = nullptr;
  copy_dst_buffer_ = nullptr;
  completion_signal_.handle = 0;
}

void MemoryCopyConcurrencyTest::DisplayResults() const {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }

  std::cout << "  Memory Copy Concurrency Test Results:" << std::endl;
  std::cout << "    Successful copies: " << successful_iterations_ << std::endl;
  std::cout << "    Failed copies: " << failed_iterations_ << std::endl;
  std::cout << "    Result: " << (failed_iterations_ == 0 ? "PASSED" : "FAILED") << std::endl;
}

void MemoryCopyConcurrencyTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

void MemoryCopyConcurrencyTest::BasicMemoryCopyTest() {
  hsa_status_t err;

  std::cout << "  Running Basic Memory Copy Test (hsa_amd_memory_async_copy)..." << std::endl;

  if (!SharedResourcesValid()) {
    std::cout << "    Skipped: an earlier copy is still outstanding and its buffers were"
                 " abandoned" << std::endl;
    return;
  }

  memset(copy_dst_buffer_, 0, kCopySize);

  // Reset signal
  hsa_signal_store_screlease(completion_signal_, 1);

  // Host-to-GPU copy. The destination agent is the GPU, so the runtime routes
  // the transfer through a GPU copy engine rather than a host memcpy.
  err = hsa_amd_memory_async_copy(copy_dst_buffer_, *gpu_device1(), copy_src_buffer_, *cpu_device(),
                                  kCopySize, 0, nullptr,  // No dependencies
                                  completion_signal_);

  if (err != HSA_STATUS_SUCCESS) {
    std::cout << "    hsa_amd_memory_async_copy failed: " << err << std::endl;
    failed_iterations_++;
    EXPECT_EQ(HSA_STATUS_SUCCESS, err);
    return;
  }

  hsa_signal_value_t result =
      hsa_signal_wait_scacquire(completion_signal_, HSA_SIGNAL_CONDITION_LT, 1,
                                5000000000ULL,  // 5 second timeout
                                HSA_WAIT_STATE_BLOCKED);

  if (result != 0) {
    std::cout << "    Copy did not complete in time" << std::endl;
    failed_iterations_++;
    AbandonSharedResources();
    EXPECT_EQ(result, 0);
    return;
  }

  bool copy_ok = (memcmp(copy_src_buffer_, copy_dst_buffer_, kCopySize) == 0);
  std::cout << "    Copy verification: " << (copy_ok ? "PASS" : "FAIL") << std::endl;

  if (copy_ok) {
    successful_iterations_++;
  } else {
    failed_iterations_++;
  }
  EXPECT_TRUE(copy_ok) << "Memory copy data mismatch";
}

void MemoryCopyConcurrencyTest::MultithreadedMemoryCopyTest() {
  std::cout << "  Running Multithreaded Memory Copy Test..." << std::endl;

  successful_iterations_ = 0;
  failed_iterations_ = 0;

  std::atomic<bool> stop_flag(false);
  std::atomic<uint32_t> total_copies(0);
  std::atomic<uint32_t> total_failures(0);

  // Allocate per-thread buffers
  constexpr uint32_t kNumThreads = 4;
  void* src_buffers[kNumThreads] = {};
  void* dst_buffers[kNumThreads] = {};
  hsa_signal_t signals[kNumThreads] = {};

  hsa_agent_t ag_list[2] = {*gpu_device1(), *cpu_device()};

  // Set by a worker that reaches its deadline with a copy still outstanding.
  // The engines may still be writing that thread's buffers and signal, so
  // nothing in this function may be released once it is set.
  std::atomic<bool> copies_outstanding(false);

  // Release whatever this function allocated. Safe to call part way through
  // setup: the arrays are zero-initialised, so an entry that was never filled
  // is skipped rather than freed.
  auto release_per_thread = [&]() {
    for (uint32_t t = 0; t < kNumThreads; t++) {
      if (signals[t].handle != 0) {
        hsa_signal_destroy(signals[t]);
        signals[t].handle = 0;
      }
      if (src_buffers[t] != nullptr) {
        hsa_amd_memory_pool_free(src_buffers[t]);
        src_buffers[t] = nullptr;
      }
      if (dst_buffers[t] != nullptr) {
        hsa_amd_memory_pool_free(dst_buffers[t]);
        dst_buffers[t] = nullptr;
      }
    }
  };

  // Allocate per-thread resources.
  //
  // A failure here is reported and then breaks out, rather than asserting in
  // place: an ASSERT_* returns from this function immediately and would skip
  // the cleanup below, leaking every buffer and signal the earlier iterations
  // had already created.
  hsa_status_t setup_err = HSA_STATUS_SUCCESS;
  for (uint32_t t = 0; t < kNumThreads && setup_err == HSA_STATUS_SUCCESS; t++) {
    setup_err = hsa_amd_memory_pool_allocate(cpu_pool(), kCopySize, 0, &src_buffers[t]);
    if (setup_err != HSA_STATUS_SUCCESS) break;
    setup_err = hsa_amd_agents_allow_access(2, ag_list, NULL, src_buffers[t]);
    if (setup_err != HSA_STATUS_SUCCESS) break;
    memset(src_buffers[t], 0xAB + t, kCopySize);

    setup_err = hsa_amd_memory_pool_allocate(cpu_pool(), kCopySize, 0, &dst_buffers[t]);
    if (setup_err != HSA_STATUS_SUCCESS) break;
    setup_err = hsa_amd_agents_allow_access(2, ag_list, NULL, dst_buffers[t]);
    if (setup_err != HSA_STATUS_SUCCESS) break;

    setup_err = hsa_signal_create(1, 0, nullptr, &signals[t]);
  }

  if (setup_err != HSA_STATUS_SUCCESS) {
    release_per_thread();
    FAIL() << "per-thread resource setup failed with status " << setup_err;
  }

  // Worker thread function
  auto worker = [&](uint32_t thread_id) {
    void* src = src_buffers[thread_id];
    void* dst = dst_buffers[thread_id];
    hsa_signal_t sig = signals[thread_id];

    while (!stop_flag.load(std::memory_order_relaxed)) {
      memset(dst, 0, kCopySize);
      hsa_signal_store_screlease(sig, 1);

      // Small delay
      if (kSubmitDelayUs > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(kSubmitDelayUs));
      }

      // GPU destination agent, so the runtime routes this through a GPU copy
      // engine rather than a host memcpy.
      hsa_status_t status = hsa_amd_memory_async_copy(dst, *gpu_device1(), src, *cpu_device(),
                                                      kCopySize, 0, nullptr, sig);

      if (status != HSA_STATUS_SUCCESS) {
        total_failures.fetch_add(1);
        continue;
      }

      hsa_signal_value_t result = hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_LT, 1,
                                                            500000000ULL,  // 500ms timeout
                                                            HSA_WAIT_STATE_BLOCKED);

      if (result != 0) {
        total_failures.fetch_add(1);
        // The copy is still running. Looping would memset dst and reset sig
        // under a live engine, so stop every worker and leave the per-thread
        // resources alone - see copies_outstanding above.
        copies_outstanding.store(true, std::memory_order_relaxed);
        stop_flag.store(true, std::memory_order_relaxed);
        return;
      }

      if (memcmp(src, dst, kCopySize) != 0) {
        total_failures.fetch_add(1);
      } else {
        total_copies.fetch_add(1);
      }
    }
  };

  // Start worker threads
  std::vector<std::thread> threads;
  for (uint32_t t = 0; t < kNumThreads; t++) {
    threads.emplace_back(worker, t);
  }

  // Run for 5 seconds
  std::this_thread::sleep_for(std::chrono::seconds(5));

  // Stop threads
  stop_flag.store(true, std::memory_order_relaxed);

  for (auto& th : threads) {
    th.join();
  }

  successful_iterations_ = total_copies.load();
  failed_iterations_ = total_failures.load();

  std::cout << "    Completed: " << successful_iterations_ << " successful, " << failed_iterations_
            << " failed" << std::endl;

  // Cleanup. Every worker has been joined, so unless one of them gave up on an
  // outstanding copy, nothing this function allocated is still reachable by an
  // engine. If one did, leak the lot rather than free memory under a live DMA.
  if (copies_outstanding.load(std::memory_order_relaxed)) {
    std::cout << "    Leaving per-thread buffers and signals allocated: a copy was still"
                 " outstanding at its deadline" << std::endl;
  } else {
    release_per_thread();
  }

  EXPECT_EQ(failed_iterations_, 0U) << "Concurrent memory copies had failures";
}
