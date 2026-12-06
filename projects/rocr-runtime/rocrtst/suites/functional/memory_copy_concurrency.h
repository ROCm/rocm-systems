/*
 * Copyright (c) 2026, Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_MEMORY_COPY_CONCURRENCY_H_
#define ROCRTST_SUITES_FUNCTIONAL_MEMORY_COPY_CONCURRENCY_H_

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "suites/test_common/test_base.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

/**
 * @brief Memory copy tests, single-threaded and concurrent.
 *
 * Both tests drive hsa_amd_memory_async_copy between a host pool allocation
 * and a GPU destination agent. Which engine carries the transfer - a DMA
 * engine or a blit kernel - is chosen by the runtime from the agent pair and
 * is deliberately not asserted here, so the tests are named for the operation
 * they perform rather than for the engine that happens to serve it.
 */
class MemoryCopyConcurrencyTest : public TestBase {
 public:
  MemoryCopyConcurrencyTest();
  virtual ~MemoryCopyConcurrencyTest();

  virtual void SetUp() override;
  virtual void Run() override;
  virtual void Close() override;
  virtual void DisplayResults() const override;
  virtual void DisplayTestInfo() override;

  /**
   * @brief Single host-to-GPU async copy, verified by content comparison.
   */
  void BasicMemoryCopyTest();

  /**
   * @brief Concurrent async copies from several threads, each on its own
   * buffers and signal, run for a fixed wall-clock period.
   */
  void MultithreadedMemoryCopyTest();

 private:
  // Test configuration
  static constexpr uint32_t kCopySize = 4096;  // 4KB copy size
  static constexpr uint32_t kSubmitDelayUs = 10;

  // Give up the shared source/destination buffers and the completion signal
  // without releasing them. Called only when a copy is still outstanding at
  // its deadline: the engines may still write those pages and that signal, so
  // freeing them would fault the device and abort the whole process, losing
  // every test that follows. Close() skips whatever this has cleared, which
  // leaks three objects for the rest of the run - the smaller cost on a path
  // that has already failed the test.
  void AbandonSharedResources();

  // False once AbandonSharedResources() has run. A later test in this fixture
  // must not touch the buffers or the signal after that point.
  bool SharedResourcesValid() const {
    return copy_src_buffer_ != nullptr && copy_dst_buffer_ != nullptr &&
           completion_signal_.handle != 0;
  }

  // Test state
  void* copy_src_buffer_;
  void* copy_dst_buffer_;
  hsa_signal_t completion_signal_;

  // Results
  uint32_t successful_iterations_;
  uint32_t failed_iterations_;
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_MEMORY_COPY_CONCURRENCY_H_
