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

/// Behavioural tests for the entry-count, reserved-field and struct-version
/// bounds of hsa_amd_memory_async_batch_copy (v1) and
/// hsa_amd_memory_async_batch_copy_v2.
///
/// hsa_amd_memory_copy_op_t::num_entries is a uint16_t, so every v1 form that
/// is bounded only by the field itself (LINEAR, SWAP, BROADCAST) tops out at
/// 65535 - the field cannot even express 65536, so there is no "one past the
/// ceiling" to drive for those forms. The indirect forms carry a tighter,
/// separately-checked bound of 1024, which 65535 does not reach, so that
/// ceiling is checked both at and above the limit.
///
/// hsa_amd_memory_copy_op_v2_t::num_entries is a size_t, so the v2 entry
/// point checks its bounds explicitly rather than relying on a field width:
/// HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES (262144) for LINEAR and SWAP, and
/// the uint16_t maximum (65535) for BROADCAST and RECT - both of the latter
/// kept at their v1 values, which HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS
/// also reports for BROADCAST.
///
/// The v2 entry point also reports where submission stopped via fail_index
/// on any error after validation has passed. A request this suite rejects at
/// the validation layer returns HSA_STATUS_ERROR_INVALID_ARGUMENT before
/// anything is queued, so fail_index must be left untouched.
///
/// These register with the rocrtst64 binary's gtest main rather than being
/// driven from suites/test_common/main.cc.
class BatchCopyBounds : public ::testing::Test {
 protected:
  void SetUp() override;
  void TearDown() override;

  /// @brief Submit @p op on its own and check the runtime answered @p want. No
  /// copy is expected to start, so nothing is waited on.
  void ExpectRejected(const hsa_amd_memory_copy_op_t& op, hsa_status_t want, const char* what);

  /// @brief v2 counterpart of ExpectRejected.
  void ExpectRejectedV2(const hsa_amd_memory_copy_op_v2_t& op, hsa_status_t want, const char* what);

  /// @brief True once the agent's reported AMD extension interface version is
  /// at least 1.42, the version that documents hsa_amd_memory_async_batch_copy_v2
  /// and hsa_amd_memory_copy_op_v2_t (see hsa_ext_amd.h's version-history
  /// comment). A runtime below that minor version does not carry the v2
  /// entry point at all, which is a configuration this suite tolerates by
  /// reporting through Note() rather than driving the v2-only tests - the
  /// vendored gtest here has no GTEST_SKIP, so a reported-and-returned test
  /// is this suite's established way of leaving a case undriven without
  /// reporting it as failed.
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
