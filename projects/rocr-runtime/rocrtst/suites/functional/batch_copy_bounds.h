/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_BOUNDS_H_
#define ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_BOUNDS_H_

#include <vector>

#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

/// Every agent on the system, split by device type. Collected once so a test
/// can make an assertion about all of them rather than about whichever agent
/// happened to be found first.
struct BatchCopyAgentSet {
  std::vector<hsa_agent_t> gpus;
  std::vector<hsa_agent_t> cpus;
};

/// Entry-count, reserved-field and version bounds of hsa_amd_memory_async_batch_copy
/// (v1) and hsa_amd_memory_async_batch_copy_v2. Registers with rocrtst64's gtest
/// main, not suites/test_common.
class BatchCopyBounds : public ::testing::Test {
 protected:
  void SetUp() override;
  void TearDown() override;

  /// @brief Submit @p op on its own and check the runtime answered @p want. No
  /// copy is expected to start, so nothing is waited on.
  void ExpectRejected(const hsa_amd_memory_copy_op_t& op, hsa_status_t want, const char* what);

  /// @brief v2 counterpart of ExpectRejected.
  void ExpectRejectedV2(const hsa_amd_memory_copy_op_v2_t& op, hsa_status_t want, const char* what);

  /// @brief True once the reported AMD extension interface version is at
  /// least 1.42, the version that carries the v2 entry point.
  bool V2Available() const;

  BatchCopyAgentSet agents_;
  hsa_agent_t gpu_ = {0};
  hsa_agent_t cpu_ = {0};
  hsa_amd_memory_pool_t host_pool_ = {0};
  hsa_amd_memory_pool_t device_pool_ = {0};
  uint16_t ext_major_ = 0;
  uint16_t ext_minor_ = 0;
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_BOUNDS_H_
