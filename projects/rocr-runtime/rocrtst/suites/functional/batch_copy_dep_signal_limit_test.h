/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_DEP_SIGNAL_LIMIT_TEST_H_
#define ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_DEP_SIGNAL_LIMIT_TEST_H_

#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "suites/test_common/test_base.h"

/// Functional tests for the dependency-signal count on
/// hsa_amd_memory_async_batch_copy: the SDMA submission path stores every
/// caller-supplied dependency value in a fixed internal array sized to the
/// documented SDMA packet dependency count (5), while the public API takes an
/// unbounded uint32_t count. A batch copy with more than 5 dependency signals
/// must copy correctly and must not corrupt the stack.
///
/// Coverage: ManyDepSignalsTest exercises the scalar (num_entries == 0)
/// submission path (BlitSdma::SubmitCommand). ManyDepSignalsMultiEntryTest
/// exercises the multi-entry fan-out path's classic-target prologue
/// (BlitSdma::SubmitPrologue). Neither test reaches
/// BlitSdma::SubmitFusedCoordinator (gfx12.5+ only) or the
/// HSA_ENABLE_SDMA=0 host-wait fallback (GpuAgent::DmaCopyBatchFallback,
/// which never had a fixed-size array); those two paths are named gaps in
/// this test's coverage, not covered here.
class BatchCopyDepSignalLimitTest : public TestBase {
 public:
  BatchCopyDepSignalLimitTest();
  virtual ~BatchCopyDepSignalLimitTest();

  virtual void SetUp();
  virtual void Run();
  virtual void Close();
  virtual void DisplayResults() const;
  virtual void DisplayTestInfo(void);

  /// @brief Issue a scalar (single-entry) batch copy with more dependency
  /// signals than the SDMA submission path's internal per-packet dependency
  /// count (5), and check that the copy completes with correct data.
  void ManyDepSignalsTest();

  /// @brief Issue a multi-entry (num_entries >= 2) batch copy with more
  /// dependency signals than the SDMA submission path's internal per-packet
  /// dependency count (5), routing through the fan-out prologue
  /// (BlitSdma::SubmitPrologue on classic targets), and check that every
  /// entry's copy completes with correct data.
  void ManyDepSignalsMultiEntryTest();
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_DEP_SIGNAL_LIMIT_TEST_H_
