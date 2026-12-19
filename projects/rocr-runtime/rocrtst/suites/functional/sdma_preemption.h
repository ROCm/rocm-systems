/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_SDMA_PREEMPTION_H_
#define ROCRTST_SUITES_FUNCTIONAL_SDMA_PREEMPTION_H_

#include <cstdint>

#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "suites/test_common/test_base.h"

/// Stress test for preemption of user mode SDMA queues that have copies in
/// flight.
///
/// The test keeps large SDMA copies in flight on several SDMA engines and, while
/// they run, invalidates a host page that is registered with the GPU. KFD reacts
/// to the invalidation by evicting (unmapping) every user mode queue of the
/// process, SDMA queues included, and restores them once the page is valid
/// again. The evictions and restores are observed through the KFD SMI event
/// interface (queue eviction and queue restore events for this process), so the
/// test checks that a preemption really happened rather than assuming it. Every
/// copy must complete and every byte must match after each cycle.
class SdmaPreemptionTest : public TestBase {
 public:
  SdmaPreemptionTest();
  virtual ~SdmaPreemptionTest();

  virtual void SetUp();
  virtual void Run();
  virtual void Close();
  virtual void DisplayResults() const;
  virtual void DisplayTestInfo(void);

  /// @brief Force repeated queue evictions while host to device and device to
  /// host SDMA copies are in flight on several engines, check through KFD SMI
  /// events that each forced eviction and its restore happened, and check that
  /// at least one eviction landed while a copy was still outstanding. Every copy must
  /// complete and its data must match.
  void PreemptionStressTest();

 private:
  uint32_t streams_ = 0;
  int sdma_queues_ = -1;
  uint64_t forced_evictions_ = 0;
  uint64_t observed_evictions_ = 0;
  uint64_t observed_restores_ = 0;
  uint64_t rescheduled_restores_ = 0;
  uint64_t baseline_evictions_ = 0;
  uint64_t evictions_with_copy_in_flight_ = 0;
  uint64_t copies_in_flight_at_eviction_ = 0;
  uint64_t verified_copies_ = 0;
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_SDMA_PREEMPTION_H_
