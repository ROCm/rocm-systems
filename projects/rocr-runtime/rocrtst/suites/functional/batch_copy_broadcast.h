/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_BROADCAST_H_
#define ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_BROADCAST_H_

#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "suites/test_common/test_base.h"

/// Functional test for GpuAgent::DmaCopyBroadcast's fallback: a
/// LINEAR_BROADCAST op whose destination pair the SDMA broadcast packet cannot
/// encode (low address bits differ) must fall back to fan-out and complete,
/// rather than failing a legal op with INVALID_ARGUMENT (ROCM-34660).
class BatchCopyBroadcastTest : public TestBase {
 public:
  BatchCopyBroadcastTest();
  virtual ~BatchCopyBroadcastTest();

  virtual void SetUp();
  virtual void Run();
  virtual void Close();
  virtual void DisplayResults() const;
  virtual void DisplayTestInfo(void);

  /// @brief Broadcast to a misaligned destination pair (and an aligned one) on
  /// one GPU through the batch copy API, and check the data. Skipped on gfx125+
  /// (multicast packet) and when the GPU cannot broadcast at all.
  void MisalignedDstFallsBackTest();
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_BROADCAST_H_
