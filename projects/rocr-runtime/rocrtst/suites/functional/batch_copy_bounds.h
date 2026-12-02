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

/// Behavioural tests for the entry-count and struct-version bounds of
/// hsa_amd_memory_async_batch_copy.
///
/// hsa_amd_memory_copy_op_t::num_entries is a uint32_t, so the value a caller
/// can express is far wider than the count the API accepts. The accepted count
/// comes from the header - HSA_AMD_MEMORY_COPY_OP_MAX_ENTRIES for the linear,
/// swap, broadcast and rect forms, and the tighter
/// HSA_AMD_MEMORY_COPY_OP_MAX_INDIRECT_ENTRIES for the indirect forms. A
/// constant that is only documented is not a contract, so each bound is checked
/// from the outside: the largest accepted count has to copy every entry, and
/// one past it has to be refused without starting any work.
///
/// The same applies to the two fields that exist only to be zero.
/// HSA_AMD_MEMORY_COPY_OP_VERSION was raised to 2 when num_entries widened, and
/// the bytes freed by that widening became reserved2. A caller built against the
/// older layout must be refused rather than reinterpreted, and a reserved field
/// must stay refusable so a later version can give it a meaning.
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

  BatchCopyAgentSet agents_;
  hsa_agent_t gpu_ = {0};
  hsa_agent_t cpu_ = {0};
  hsa_amd_memory_pool_t host_pool_ = {0};
  hsa_amd_memory_pool_t device_pool_ = {0};
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_BATCH_COPY_BOUNDS_H_
