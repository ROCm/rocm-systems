/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_TRAP_HANDLER_TEST_H_
#define ROCRTST_SUITES_FUNCTIONAL_TRAP_HANDLER_TEST_H_

#include "common/base_rocr.h"
#include "hsa/hsa.h"
#include "suites/test_common/test_base.h"

#include <atomic>

/**
 * @brief Test data structure passed to queue error callback
 *
 * Contains synchronization primitives and result storage for
 * validating trap handler behavior.
 */
struct TrapTestData {
  std::atomic<bool> trap_triggered{false};
  std::atomic<hsa_status_t> received_status{HSA_STATUS_SUCCESS};
  // HSA_AMD_QUEUE_INFO_EXCEPTION_REASON queried inside the callback
  std::atomic<uint32_t> exception_reason{0};
  std::atomic<bool> reason_query_failed{false};
  // The runtime reported HSA_STATUS_ERROR_NOT_SUPPORTED for the reason query
  std::atomic<bool> reason_unsupported{false};
  std::atomic<bool> queue_mismatch{false};
  hsa_queue_t** queue_pointer{nullptr};
};

/**
 * @brief Comprehensive trap handler test suite
 *
 * Tests the ROCr trap handler's ability to correctly handle various
 * GPU exceptions and report them via queue error callbacks.
 *
 * Test coverage:
 * - S_TRAP instructions (abort, debug, generic)
 * - Illegal instruction execution
 *
 * Faults that are reported as VM faults rather than queue exceptions are
 * covered by TrapHandlerFaultTest instead; they never reach this callback.
 *
 * Each test verifies:
 * 1. Queue error callback is invoked
 * 2. Correct HSA status code is reported
 * 3. Queue pointer in callback matches expected queue
 */
class TrapHandlerTest : public TestBase {
 public:
  TrapHandlerTest();
  virtual ~TrapHandlerTest();

  // TestBase interface
  virtual void SetUp() override;
  virtual void Run() override;
  virtual void Close() override;
  virtual void DisplayResults() const override;
  virtual void DisplayTestInfo(void) override;

  /**
   * @brief Test S_TRAP 2 (abort trap)
   *
   * Dispatches kernel that executes s_trap 2 instruction.
   * Expects: HSA_STATUS_ERROR_EXCEPTION via callback, with
   * HSA_AMD_QUEUE_EXCEPTION_WAVE_ABORT reported by HSA_AMD_QUEUE_INFO_EXCEPTION_REASON
   */
  void TestTrapAbort();

  /**
   * @brief Test S_TRAP 3 (debugger trap)
   *
   * Dispatches kernel that executes __builtin_debugtrap().
   * With no debugger attached the handler advances the PC past the trap and
   * resumes, so the kernel completes and no queue error is raised.
   * Expects: HSA_STATUS_SUCCESS, out[i] == i * 3, and an exception reason of 0
   */
  void TestTrapDebugger();

  /**
   * @brief Test the generic trap emitted by __builtin_trap()
   *
   * Dispatches kernel that executes __builtin_trap(). That lowers to a bare
   * s_trap 2 on most generations, and to a simulated trap that raises the
   * wave-abort interrupt itself on the gfx11.0 family, so unlike TestTrapAbort
   * this test does not skip gfx110X.
   * Expects: HSA_STATUS_ERROR_EXCEPTION via callback, with
   * HSA_AMD_QUEUE_EXCEPTION_WAVE_ABORT reported
   */
  void TestTrapGeneric();

  /**
   * @brief Test S_TRAP 1 (a trap that is neither abort nor debugtrap)
   *
   * Dispatches kernel that executes s_trap 1. Skips gfx110X, where a bare
   * s_trap is a no-op.
   * Expects: HSA_STATUS_ERROR_EXCEPTION via callback, with
   * HSA_AMD_QUEUE_EXCEPTION_WAVE_TRAP (not WAVE_ABORT) reported
   */
  void TestTrapOther();

  /**
   * @brief Test illegal instruction execution
   *
   * Dispatches kernel that executes the designated-illegal code word
   * 0xFFFFFFFF.
   * Expects: HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION via callback
   */
  void TestTrapIllegalInstruction();

  // An aperture-hole access may be delivered as a VM fault rather than as a
  // queue exception, and a VM fault is not recoverable in-process, so that
  // case lives in TrapHandlerFaultTest, which forks.

  /**
   * @brief Control test - no trap
   *
   * Dispatches kernel that completes normally without trap.
   * Verifies test infrastructure works correctly.
   * Expects: No callback, kernel completes successfully, exception reason 0
   */
  void TestNoTrap();

 private:
  /**
   * @brief Run a single trap test with specified kernel and expectations
   *
   * @param cpuAgent CPU agent for memory allocation
   * @param gpuAgent GPU agent for kernel dispatch
   * @param kernel_name Name of kernel function in .hsaco file
   * @param expected_status Expected HSA status in callback (HSA_STATUS_SUCCESS means no callback
   * expected)
   * @param pass_null_ptr If true, pass NULL as first kernel argument
   * @param out_multiplier If non-zero, verify out[i] == i * out_multiplier after
   * a clean completion. Only meaningful when expected_status is
   * HSA_STATUS_SUCCESS; a kernel that traps leaves the buffer undefined.
   * @param expected_reason Expected HSA_AMD_QUEUE_INFO_EXCEPTION_REASON bitmask in the
   * callback (0 means not checked). A clean completion always requires a reason of 0.
   * @return true if test passed, false otherwise
   */
  bool RunTrapTest(hsa_agent_t cpuAgent, hsa_agent_t gpuAgent, const char* kernel_name,
                   hsa_status_t expected_status, bool pass_null_ptr = false,
                   int out_multiplier = 0, uint32_t expected_reason = 0);

  /**
   * @brief Helper to iterate over all GPU agents and run test
   *
   * @param kernel_name Kernel to dispatch
   * @param expected_status Expected callback status
   * @param pass_null_ptr Pass NULL argument flag
   * @param skip_gfx110x Skip gfx110X, which does not report some exceptions to the queue
   * @param out_multiplier Verify out[i] == i * out_multiplier when non-zero
   * @param expected_reason Expected exception reason bitmask (0 means not checked)
   */
  void RunTestOnAllGPUs(const char* kernel_name, hsa_status_t expected_status,
                        bool pass_null_ptr = false, bool skip_gfx110x = false,
                        int out_multiplier = 0, uint32_t expected_reason = 0);

  // Test results tracking
  int tests_passed_{0};
  int tests_failed_{0};
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_TRAP_HANDLER_TEST_H_
