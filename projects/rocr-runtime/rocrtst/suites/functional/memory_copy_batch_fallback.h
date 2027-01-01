/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_MEMORY_COPY_BATCH_FALLBACK_H_
#define ROCRTST_SUITES_FUNCTIONAL_MEMORY_COPY_BATCH_FALLBACK_H_

#include <string>

#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "suites/test_common/test_base.h"

/// Functional tests for hsa_amd_memory_async_batch_copy's LINEAR scalar and
/// list forms, covering GpuAgent::DmaCopyBatchFallback's dependency-signal
/// gating path (exercised directly when HSA_ENABLE_SDMA=0 forces the blit
/// kernel fallback, and indirectly otherwise).
class MemoryCopyBatchFallbackTest : public TestBase {
 public:
  MemoryCopyBatchFallbackTest();
  virtual ~MemoryCopyBatchFallbackTest();

  virtual void SetUp();
  virtual void Run();
  virtual void Close();
  virtual void DisplayResults() const;
  virtual void DisplayTestInfo(void);

  /// @brief Scalar LINEAR op (num_entries == 0) gated on a dependent signal,
  /// checked for correct data and for completion without a host-visible hang.
  void ScalarLinearDependencyTest();

  /// @brief Multi-entry LINEAR op (num_entries > 1) gated on a dependent
  /// signal, checked for correct data on every entry.
  void ListLinearDependencyTest();

  /// @brief Two threads repeatedly submit list-form LINEAR batches on the
  /// same agent with no host wait in between, so internal dispatch counter
  /// reclaim runs under real cross-thread
  /// contention. Deterministic-safe: completion and data correctness are
  /// checked every iteration with a bounded wait, not the race timing
  /// itself, so a hang or wrong data fails the test without depending on
  /// whether the counter-reuse race is hit on this particular run.
  void ConcurrentListFallbackTest();

  /// @brief Many threads repeatedly submit GATED (a real, already-satisfied
  /// dependency signal, so the call is gated the same way a held-open
  /// dependency is) list-form LINEAR batches on the same agent at once, so
  /// BlitQueueBudget::Reserve() is likely to find the shared blit queue
  /// busy on some attempt and have to retry. Every call must still return
  /// HSA_STATUS_SUCCESS; a surfaced HSA_STATUS_ERROR_OUT_OF_RESOURCES fails
  /// the test outright rather than being treated as an acceptable outcome,
  /// since that status is exactly what the retry exists to avoid on a busy
  /// (not structurally oversized) reservation.
  void ContendedGatedListFallbackTest();

  /// @brief 3-entry LINEAR list copy gated on a user dependency signal.
  /// While the dependency is held (not yet released), reads back entries
  /// 1 and 2's destination memory and confirms it still holds its sentinel
  /// value (not yet overwritten) -- i.e. the batch has not bypassed
  /// dep_signals for later list entries. Releases the dependency, then
  /// confirms all three entries match the expected copied data.
  void ListLinearDependencyOrderingTest();

 private:
  // HSA_ENABLE_SDMA value in effect before SetUp() forced it to "0", restored
  // in Close() the same way InitAndSetupHSA()/CommonCleanUp() restore
  // HSA_ENABLE_INTERRUPT (base_rocr_utils.cc).
  std::string orig_hsa_enable_sdma_;
  bool had_orig_hsa_enable_sdma_ = false;
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_MEMORY_COPY_BATCH_FALLBACK_H_
