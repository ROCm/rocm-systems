/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_HEAD_OF_LINE_BLOCKING_TEST_H_
#define ROCRTST_SUITES_FUNCTIONAL_HEAD_OF_LINE_BLOCKING_TEST_H_

#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "suites/test_common/test_base.h"

/// Functional tests for head-of-line blocking on the internal kernel-blit AQL
/// queue used when SDMA is unavailable (HSA_ENABLE_SDMA=0, or a same-GPU
/// copy, which always uses this queue regardless of SDMA availability).
///
/// Coverage: every test forces HSA_ENABLE_SDMA=0 so every copy in the test
/// routes through the kernel blit. No test covers a multi-GPU xGMI
/// configuration, where the same hazards can also reach the peer engines
/// that share this queue.
class HeadOfLineBlockingTest : public TestBase {
 public:
  HeadOfLineBlockingTest();
  virtual ~HeadOfLineBlockingTest();

  virtual void SetUp();
  virtual void Run();
  virtual void Close();
  virtual void DisplayResults() const;
  virtual void DisplayTestInfo(void);

  /// @brief Saturate the kernel blit's fixed-size ring with dependency-gated
  /// copies held open by one never-yet-released signal, then submit one more
  /// copy whose own dependency is already satisfied and check that its
  /// submission call returns in bounded time instead of spinning for ring
  /// room that only opens once the held signal is released.
  void QueueFullBoundedWaitTest();

  /// @brief Fill the ring with copies that each have their own dependency,
  /// then submit a copy needing many slots while the ring drains one copy at a
  /// time, each step well inside the ring-wait timeout. Checks the call is
  /// admitted even though its total wait is several times that timeout: the
  /// bound must fire only on a ring that makes no progress, never on ordinary
  /// backpressure.
  void DrainingRingDoesNotTimeOutTest();

  /// @brief Construct the kernel blit lazily with a dependency-gated copy
  /// held open on its queue, then issue an unrelated, dependency-free
  /// same-GPU copy that is the first to need the queue's lazily-built
  /// sibling blit object, and check that its submission is not blocked
  /// behind the first copy's still-pending dependency.
  void LazyBlitInitNotBlockedByPendingDependencyTest();

  /// @brief Hold a dependency-gated copy open on the internal kernel-blit
  /// queue, then make the process's first HSA_AMD_AGENT_INFO_AQL_EXTENSIONS
  /// query, which runs a CP firmware probe packet, and check that the query is
  /// not blocked behind the copy's still-pending dependency.
  void AqlExtensionsQueryNotBlockedByPendingDependencyTest();

  /// @brief Hold a dependency-gated copy open on the internal kernel-blit
  /// queue, then submit, with no dependent signals, a batch of more swap ops
  /// than the queue can hold, and check that the call does not fail once
  /// part of it is queued: it must wait for room and complete every swap.
  void BatchCallNotFailedAfterPartialSubmissionTest();
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_HEAD_OF_LINE_BLOCKING_TEST_H_
