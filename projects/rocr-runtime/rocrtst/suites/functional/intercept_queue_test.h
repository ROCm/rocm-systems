/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_INTERCEPT_QUEUE_TEST_H_
#define ROCRTST_SUITES_FUNCTIONAL_INTERCEPT_QUEUE_TEST_H_

#include <string>

#include "hsa/hsa.h"
#include "suites/functional/intercept_queue/intercept_queue_tool.h"
#include "suites/test_common/test_base.h"

// End to end test of ROCr's InterceptQueue (core/runtime/intercept_queue.cpp).
//
// ROCr only exposes hsa_amd_queue_intercept_create() / _register() through the HSA API table
// handed to tools. The test therefore loads libintercept_queue_test_tool.so with HSA_TOOLS_LIB.
// That library drives the intercept queue the way rocprofiler-sdk does: it wraps
// hsa_queue_create(), replaces every kernel dispatch with a dispatch that completes a private
// signal followed by a barrier that completes the application's signal, and tracks completion
// with asynchronous signal handlers. The test itself is an ordinary HSA application that
// creates a queue and submits packets, and checks that
//   * the application observes the same behavior as on a plain queue (results, completion
//     signals, barrier semantics),
//   * the interceptor sees every packet, in order, exactly once.
class InterceptQueueTest : public TestBase {
 public:
  InterceptQueueTest();
  virtual ~InterceptQueueTest();

  virtual void SetUp();
  virtual void Run();
  virtual void Close();
  virtual void DisplayResults() const;
  virtual void DisplayTestInfo(void);

  /// Single dispatches, one at a time, each with its own completion signal.
  void DispatchTest();

  /// Several packets published with one doorbell ring, with and without completion signals,
  /// crossing the end of the ring.
  void BatchTest();

  /// Far more dispatches than fit in the (minimum size) ring. Every dispatch becomes two
  /// packets on the hardware queue, which forces the overflow and retry barrier logic.
  void OverflowTest();

  /// Barrier-AND packets are forwarded untouched and keep their dependency semantics.
  void BarrierTest();

  /// The interceptor surrounds every dispatch with additional packets.
  void InjectTest();

  /// Several producers on one queue.
  void MultiThreadTest();

  /// Queue lifetime, including several live intercept queues.
  void CreateDestroyTest();

  /// Error paths of the intercept API and of hsa_amd_queue_get_info().
  void InvalidArgsTest();

 private:
  struct ToolApi {
    void* handle = nullptr;
    decltype(&intercept_test_tool_is_loaded) is_loaded = nullptr;
    decltype(&intercept_test_tool_reset_stats) reset_stats = nullptr;
    decltype(&intercept_test_tool_get_stats) get_stats = nullptr;
    decltype(&intercept_test_tool_set_inject) set_inject = nullptr;
    decltype(&intercept_test_tool_set_passthrough) set_passthrough = nullptr;
    decltype(&intercept_test_tool_wait_idle) wait_idle = nullptr;
    decltype(&intercept_test_tool_intercept_create) intercept_create = nullptr;
    decltype(&intercept_test_tool_intercept_register) intercept_register = nullptr;
  };

  static std::string FindToolLibrary();
  void LoadToolApi();
  void UnloadToolApi();

  // Loads the kernel and allocates the buffers shared by the dispatching tests.
  void PrepareDispatch();
  void ReleaseDispatch();

  // Creates a queue on the first GPU and checks the tool turned it into an intercept queue.
  hsa_queue_t* CreateInterceptQueue(uint32_t size);

  bool WaitForSpace(hsa_queue_t* queue, uint64_t index) const;
  void PublishDispatch(hsa_queue_t* queue, uint64_t index, hsa_signal_t completion,
                       bool barrier) const;
  void PublishBarrier(hsa_queue_t* queue, uint64_t index, hsa_signal_t dependency,
                      hsa_signal_t completion) const;
  // Reserves a slot, publishes a dispatch in it and rings the doorbell.
  bool SubmitDispatch(hsa_queue_t* queue, hsa_signal_t completion, bool barrier) const;

  bool WaitForZero(hsa_signal_t signal, double seconds) const;
  void ClearResult() const;
  bool VerifyResult() const;
  intercept_test_tool_stats_t Stats() const;
  // Waits for the tool's completion handlers, then returns the counters.
  intercept_test_tool_stats_t DrainedStats() const;

  ToolApi tool_;
  bool tool_ready_ = false;
  std::string tool_path_;
  bool tools_lib_was_set_ = false;
  std::string saved_tools_lib_;

  uint64_t timestamp_freq_ = 0;
  uint32_t* src_ = nullptr;
  uint32_t* dst_ = nullptr;
  void* kernarg_ = nullptr;
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_INTERCEPT_QUEUE_TEST_H_
