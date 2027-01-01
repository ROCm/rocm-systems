/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_B2B_DIRECTION_TEST_H_
#define ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_B2B_DIRECTION_TEST_H_

#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "suites/test_common/test_base.h"

/// Functional test for the linearB2B branch of GpuAgent::DmaCopyBatch: a
/// multi-entry LINEAR op whose entries all fall in the default
/// HSA_SDMA_LINEAR_B2B window runs on one SDMA engine, which must match the
/// op's direction. Each test holds the op on its engine behind a dependency
/// signal, reads hsa_amd_memory_copy_engine_status, then releases the op and
/// checks every destination's data. The broadcast cases do the same for a
/// LINEAR_BROADCAST op, whose linearB2B and broadcast-packet routes in
/// GpuAgent::DmaCopyBroadcast take the same engine choice.
class BatchCopyB2BDirectionTest : public TestBase {
 public:
  BatchCopyB2BDirectionTest();
  virtual ~BatchCopyB2BDirectionTest();

  virtual void SetUp();
  virtual void Run();
  virtual void Close();
  virtual void DisplayResults() const;
  virtual void DisplayTestInfo(void);

  /// @brief Device-to-host op: must occupy the device-to-host engine and leave
  /// the host-to-device engine free.
  void D2HAllB2BWindowTest();

  /// @brief Host-to-device op: must occupy the host-to-device engine and leave
  /// the device-to-host engine free.
  void H2DAllB2BWindowTest();

  /// @brief Device-source op whose destinations mix an xGMI peer and the host:
  /// where peer copies must use xGMI engines, the op must occupy one of them.
  void PeerAndHostAllB2BWindowTest();

  /// @brief Device-to-host LINEAR_BROADCAST below the linearB2B window (broadcast
  /// packet): must occupy the device-to-host engine.
  void D2HBroadcastPacketTest();

  /// @brief Device-to-host LINEAR_BROADCAST inside the linearB2B window: must
  /// occupy the device-to-host engine.
  void D2HBroadcastB2BWindowTest();

 private:
  void D2HBroadcast(size_t bytes, uint32_t num_dsts);
  static bool SdmaCopies(hsa_agent_t gpu);
  static bool DepWaitsOnEngine(hsa_agent_t gpu);
  static bool HostEnginesDistinct(hsa_agent_t gpu);
  static bool BroadcastUsesDirectionEngine(hsa_agent_t gpu);
  static bool LinearB2BEnabled();
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_B2B_DIRECTION_TEST_H_
