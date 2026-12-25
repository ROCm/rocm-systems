/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Regression test: a single-entry (num_entries == 0) LINEAR op in
 * hsa_amd_memory_async_batch_copy with size == 0 must be rejected at
 * validation. The sibling scalar op types (INDIRECT_*, SWAP) already reject
 * size == 0 before any op is queued; LINEAR did not, so a zero-size entry
 * was silently dropped by the batch router and its completion signal was
 * never touched, stranding any waiter forever.
 *
 * Also covers LINEAR_BROADCAST, which carries a shared scalar size rather
 * than a per-entry size_list. A zero-size broadcast reached the SDMA command
 * builders, which reject it only at dispatch time without ever touching the
 * batch's shared completion signal.
 */

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstring>
#include <initializer_list>

#include "gtest/gtest.h"

namespace {

constexpr uint64_t kWaitTimeoutSeconds = 5;

struct AgentPick {
  hsa_agent_t gpu = {0};
  hsa_agent_t cpu = {0};
  bool found_gpu = false;
  bool found_cpu = false;
};

hsa_status_t CollectAgent(hsa_agent_t agent, void* data) {
  AgentPick* pick = static_cast<AgentPick*>(data);
  hsa_device_type_t type;
  hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (type == HSA_DEVICE_TYPE_GPU && !pick->found_gpu) {
    pick->gpu = agent;
    pick->found_gpu = true;
  } else if (type == HSA_DEVICE_TYPE_CPU && !pick->found_cpu) {
    pick->cpu = agent;
    pick->found_cpu = true;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t FindPoolCallback(hsa_amd_memory_pool_t pool, void* data, bool want_fine_grained) {
  hsa_amd_segment_t segment;
  if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
      HSA_STATUS_SUCCESS)
    return HSA_STATUS_SUCCESS;
  if (segment != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;

  bool alloc_allowed = false;
  if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                   &alloc_allowed) != HSA_STATUS_SUCCESS ||
      !alloc_allowed)
    return HSA_STATUS_SUCCESS;

  uint32_t flags = 0;
  if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
      HSA_STATUS_SUCCESS)
    return HSA_STATUS_SUCCESS;
  const bool is_fine = (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) != 0;
  if (want_fine_grained != is_fine) return HSA_STATUS_SUCCESS;

  *static_cast<hsa_amd_memory_pool_t*>(data) = pool;
  return HSA_STATUS_INFO_BREAK;
}

hsa_status_t FindFinePoolCallback(hsa_amd_memory_pool_t pool, void* data) {
  return FindPoolCallback(pool, data, true);
}

hsa_amd_memory_pool_t FindFinePool(hsa_agent_t agent) {
  hsa_amd_memory_pool_t pool = {0};
  hsa_amd_agent_iterate_memory_pools(agent, FindFinePoolCallback, &pool);
  return pool;
}

class ZeroSizeBatchCopyRegression : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    AgentPick pick;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectAgent, &pick));
    ASSERT_TRUE(pick.found_gpu) << "no GPU agent on this system";
    ASSERT_TRUE(pick.found_cpu) << "no CPU agent on this system";
    gpu_ = pick.gpu;
    cpu_ = pick.cpu;
  }

  void TearDown() override { EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down()); }

  hsa_agent_t gpu_ = {0};
  hsa_agent_t cpu_ = {0};
};

// A single-entry LINEAR op with size == 0 must be rejected up front, and the
// completion signal must still read its initial value afterward: on an
// unfixed build the op is silently dropped by the batch router instead, the
// call still reports success, and the signal is never decremented, so a
// caller waiting on it would block forever.
TEST_F(ZeroSizeBatchCopyRegression, ZeroSizeLinearOpIsRejectedNotStranded) {
  const hsa_amd_memory_pool_t host_pool = FindFinePool(cpu_);
  ASSERT_NE(0u, host_pool.handle) << "no fine-grained host pool";

  void* buf = nullptr;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(host_pool, 64, 0, &buf));

  constexpr hsa_signal_value_t kInitial = 1;
  hsa_signal_t completion;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(kInitial, 0, nullptr, &completion));

  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = 0;  // Scalar form.
  op.completion_signal = completion;
  op.src = buf;
  op.src_agent = cpu_;
  op.dst = buf;
  op.dst_agent = cpu_;
  op.size = 0;  // The condition under test.

  const hsa_status_t status = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, status)
      << "a zero-size single LINEAR op must be rejected at validation";

  // Whether rejected or (on an unfixed build) silently accepted, the signal
  // must not be left in an ambiguous state: a short bounded wait confirms it
  // was never touched rather than hanging the test suite on a stranded
  // signal forever.
  const uint64_t freq = [] {
    uint64_t f = 0;
    hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &f);
    return f;
  }();
  const hsa_signal_value_t observed = hsa_signal_wait_scacquire(
      completion, HSA_SIGNAL_CONDITION_LT, kInitial, freq * kWaitTimeoutSeconds,
      HSA_WAIT_STATE_BLOCKED);
  EXPECT_EQ(kInitial, observed)
      << "completion signal changed after a rejected/no-op zero-size copy";

  hsa_signal_destroy(completion);
  hsa_amd_memory_pool_free(buf);
}

// A LINEAR_BROADCAST op has no per-entry size_list; its single shared `size`
// field must be validated the same way the scalar LINEAR op's `size` is. A
// single-op batch cannot tell an UP-FRONT rejection apart from one found only
// at dispatch time: both return the same error code with nothing queued. The
// batch here pairs a real LINEAR copy with the zero-size broadcast, both
// routed to the same GPU copy agent and sharing one completion signal. On an
// unfixed build the real op is queued and later decrements the shared signal
// while the broadcast is rejected only at dispatch time without decrementing
// its share, so the signal strands one short of zero; the fix rejects the
// whole batch before anything is queued, so the signal is never touched.
TEST_F(ZeroSizeBatchCopyRegression, ZeroSizeBroadcastOpIsRejectedNotStranded) {
  const hsa_amd_memory_pool_t host_pool = FindFinePool(cpu_);
  ASSERT_NE(0u, host_pool.handle) << "no fine-grained host pool";

  void* real_src = nullptr;
  void* real_dst = nullptr;
  void* bcast_src = nullptr;
  void* bcast_dst = nullptr;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(host_pool, 64, 0, &real_src));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(host_pool, 64, 0, &real_dst));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(host_pool, 64, 0, &bcast_src));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(host_pool, 64, 0, &bcast_dst));
  // GPU access to system-pool memory is disallowed by default; grant it so an
  // unfixed build's queued copy completes and the regression surfaces through
  // the shared-signal check below rather than as a GPU memory fault.
  for (void* p : {real_src, real_dst, bcast_src, bcast_dst})
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, p));

  constexpr hsa_signal_value_t kNumOps = 2;
  hsa_signal_t completion;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(kNumOps, 0, nullptr, &completion));

  void* dst_list[1] = {bcast_dst};
  hsa_agent_t dst_agent_list[1] = {cpu_};

  hsa_amd_memory_copy_op_t ops[2];
  std::memset(ops, 0, sizeof(ops));

  // Op 0: a real device-to-host copy, routed through gpu_ as the copy agent.
  hsa_amd_memory_copy_op_t& real_op = ops[0];
  real_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  real_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  real_op.completion_signal = completion;
  real_op.src = real_src;
  real_op.src_agent = gpu_;
  real_op.dst = real_dst;
  real_op.dst_agent = cpu_;
  real_op.size = 64;

  // Op 1: the zero-size broadcast, same copy agent, same shared signal.
  hsa_amd_memory_copy_op_t& bcast_op = ops[1];
  bcast_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  bcast_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
  bcast_op.num_entries = 1;
  bcast_op.completion_signal = completion;
  bcast_op.src = bcast_src;
  bcast_op.src_agent = gpu_;
  bcast_op.dst_list = dst_list;
  bcast_op.dst_agent_list = dst_agent_list;
  bcast_op.size = 0;  // The condition under test.

  const hsa_status_t status = hsa_amd_memory_async_batch_copy(ops, 2, 0, nullptr);
  EXPECT_NE(HSA_STATUS_SUCCESS, status)
      << "a batch containing a zero-size LINEAR_BROADCAST op must not report success";

  const uint64_t freq = [] {
    uint64_t f = 0;
    hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &f);
    return f;
  }();
  // The whole batch must be refused up front: the shared signal must still
  // read its initial value afterward. On an unfixed build the real op is
  // queued before the broadcast's rejection is discovered, so the signal
  // drops to kNumOps - 1 as soon as the real op completes and then strands
  // there forever, because the broadcast's share is never decremented.
  const hsa_signal_value_t observed = hsa_signal_wait_scacquire(
      completion, HSA_SIGNAL_CONDITION_LT, kNumOps, freq * kWaitTimeoutSeconds,
      HSA_WAIT_STATE_BLOCKED);
  EXPECT_EQ(kNumOps, observed)
      << "completion signal changed: a zero-size op elsewhere in the batch "
         "must not allow a sibling op to be queued and then strand its share";

  hsa_signal_destroy(completion);
  hsa_amd_memory_pool_free(real_src);
  hsa_amd_memory_pool_free(real_dst);
  hsa_amd_memory_pool_free(bcast_src);
  hsa_amd_memory_pool_free(bcast_dst);
}

}  // namespace
