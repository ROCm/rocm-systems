/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Argument-validation tests for hsa_amd_memory_async_batch_copy().
 *
 * The batch API validates every op up front, before any op in the batch is
 * submitted, so that a malformed op is rejected without leaving earlier ops in
 * flight against a shared completion signal. A zero copy size is invalid for
 * every op form; before ROCM-34645 the single-linear form (and the broadcast
 * form) accepted a zero size, so a zero-size op in a batch was silently dropped
 * while its siblings ran - the shared completion signal then never reached the
 * value the caller expected.
 *
 * The rejection tests here use a TWO-op batch (a valid copy followed by the
 * zero-size op, sharing one completion signal initialised to 2) so that they
 * fail on the pre-fix code: there the valid op is dispatched and decrements the
 * signal while the zero-size op is dropped and the call returns SUCCESS. With
 * the fix the whole batch is rejected up front, nothing is dispatched, and the
 * signal and the valid op's destination are untouched.
 *
 * No main() is defined here - these register with the rocrtst64 binary's gtest
 * main, as in the other files in this directory.
 */

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace {

std::string AgentName(hsa_agent_t agent) {
  char name[64] = {0};
  hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
  return std::string(name);
}

hsa_status_t CollectGpu(hsa_agent_t agent, void* data) {
  auto* gpus = static_cast<std::vector<hsa_agent_t>*>(data);
  hsa_device_type_t type;
  hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (type == HSA_DEVICE_TYPE_GPU) gpus->push_back(agent);
  return HSA_STATUS_SUCCESS;
}

void Note(const std::string& text) { std::cout << "[   INFO   ] " << text << std::endl; }

// Bound the wait on the accepted copy so a path that never lands fails the test
// instead of wedging the device. Sixty seconds suits silicon; pre-silicon
// emulation widens it through the environment.
uint64_t WaitTimeoutSeconds() {
  constexpr uint64_t kDefaultSeconds = 60;
  const char* env = std::getenv("ROCRTST_WAIT_TIMEOUT_SEC");
  if (env == nullptr) return kDefaultSeconds;
  errno = 0;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(env, &end, 10);
  if (errno != 0 || end == env || *end != '\0' || parsed == 0) return kDefaultSeconds;
  return static_cast<uint64_t>(parsed);
}

uint64_t WaitTimeoutTicks() {
  uint64_t ticks_per_second = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second) !=
          HSA_STATUS_SUCCESS ||
      ticks_per_second == 0)
    // The timestamp frequency is only unavailable on a broken runtime; fall back
    // to an assumed 1 GHz so the wait stays bounded (a stuck copy fails the test
    // rather than hanging the run) instead of waiting forever on UINT64_MAX.
    ticks_per_second = 1000000000ULL;
  // Guard against overflow from a pathological ROCRTST_WAIT_TIMEOUT_SEC.
  const uint64_t seconds = WaitTimeoutSeconds();
  if (seconds > UINT64_MAX / ticks_per_second) return UINT64_MAX;
  return ticks_per_second * seconds;
}

// A coarse-grained, runtime-allocatable global pool on this agent, reachable by
// its own engines. Returns a zero handle if the agent has none.
hsa_amd_memory_pool_t FindAllocatableCoarseGlobalPool(hsa_agent_t agent) {
  hsa_amd_memory_pool_t pool = {0};
  const hsa_status_t status = hsa_amd_agent_iterate_memory_pools(
      agent,
      [](hsa_amd_memory_pool_t p, void* data) {
        hsa_amd_segment_t segment;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
                HSA_STATUS_SUCCESS ||
            segment != HSA_AMD_SEGMENT_GLOBAL)
          return HSA_STATUS_SUCCESS;

        uint32_t flags = 0;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
                HSA_STATUS_SUCCESS ||
            (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) == 0)
          return HSA_STATUS_SUCCESS;

        bool alloc_allowed = false;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                         &alloc_allowed) != HSA_STATUS_SUCCESS ||
            !alloc_allowed)
          return HSA_STATUS_SUCCESS;

        *static_cast<hsa_amd_memory_pool_t*>(data) = p;
        return HSA_STATUS_INFO_BREAK;
      },
      &pool);
  EXPECT_TRUE(status == HSA_STATUS_SUCCESS || status == HSA_STATUS_INFO_BREAK)
      << "pool iteration failed on " << AgentName(agent) << " with status " << status;
  return pool;
}

// Owns its handle so an ASSERT inside a loop still releases the allocation.
struct PoolAlloc {
  void* ptr = nullptr;
  PoolAlloc() = default;
  PoolAlloc(const PoolAlloc&) = delete;
  PoolAlloc& operator=(const PoolAlloc&) = delete;
  ~PoolAlloc() {
    if (ptr != nullptr) hsa_amd_memory_pool_free(ptr);
  }
  hsa_status_t Allocate(hsa_amd_memory_pool_t pool, size_t bytes) {
    return hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr);
  }
  void Disown() { ptr = nullptr; }
};

struct ScopedSignal {
  hsa_signal_t signal = {0};
  ScopedSignal() = default;
  ScopedSignal(const ScopedSignal&) = delete;
  ScopedSignal& operator=(const ScopedSignal&) = delete;
  ~ScopedSignal() {
    if (signal.handle != 0) hsa_signal_destroy(signal);
  }
  hsa_status_t Create(hsa_signal_value_t initial) {
    return hsa_signal_create(initial, 0, nullptr, &signal);
  }
  void Disown() { signal.handle = 0; }
};

hsa_signal_value_t WaitForCompletion(hsa_signal_t signal, uint64_t timeout_ticks) {
  uint64_t start = 0;
  const bool have_clock =
      hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &start) == HSA_STATUS_SUCCESS;
  while (true) {
    const hsa_signal_value_t value = hsa_signal_wait_scacquire(
        signal, HSA_SIGNAL_CONDITION_EQ, 0, timeout_ticks, HSA_WAIT_STATE_BLOCKED);
    if (value == 0) return 0;
    if (!have_clock || timeout_ticks == UINT64_MAX) return value;
    uint64_t now = 0;
    if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &now) != HSA_STATUS_SUCCESS) return value;
    if (now - start >= timeout_ticks) return value;
  }
}

hsa_amd_memory_copy_op_t MakeLinearOp(hsa_agent_t agent, const void* src, void* dst, size_t size,
                                      hsa_signal_t completion) {
  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = 0;
  op.completion_signal = completion;
  op.src = const_cast<void*>(src);
  op.src_agent = agent;
  op.dst = dst;
  op.dst_agent = agent;
  op.size = size;
  return op;
}

hsa_amd_memory_copy_op_t MakeBroadcastOp(hsa_agent_t agent, const void* src, std::vector<void*>& dsts,
                                         std::vector<hsa_agent_t>& dst_agents, size_t size,
                                         hsa_signal_t completion) {
  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
  op.num_entries = static_cast<uint16_t>(dsts.size());
  op.completion_signal = completion;
  op.src = const_cast<void*>(src);
  op.src_agent = agent;
  op.dst_list = dsts.data();
  op.dst_agent_list = dst_agents.data();
  op.size = size;
  return op;
}

class BatchCopyValidation : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectGpu, &gpus_));
    // A batch copy is a GPU-agent operation; a run with no GPU is a broken
    // environment, not a valid result. Fail rather than skip (a skip passes).
    ASSERT_FALSE(gpus_.empty()) << "no GPU agent on this system";
  }
  void TearDown() override { EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down()); }

  // Submit {valid LINEAR op0, zero-size op1} sharing one completion signal
  // initialised to 2, and assert the whole batch is rejected up front: the call
  // returns INVALID_ARGUMENT, the signal is still 2, and op0's destination is
  // unchanged (op0 was never dispatched). On the pre-fix code op1 was dropped,
  // op0 ran, and the call returned SUCCESS - so every assertion here fails there.
  void ExpectZeroSizeSecondOpRejectsWholeBatch(hsa_agent_t gpu,
                                               const hsa_amd_memory_copy_op_t& zero_op,
                                               const char* what) {
    constexpr size_t kBytes = 4096;
    hsa_amd_memory_pool_t pool = FindAllocatableCoarseGlobalPool(gpu);
    ASSERT_NE(0u, pool.handle) << "no coarse-grained global pool on " << AgentName(gpu);

    PoolAlloc src, dst0;
    ASSERT_EQ(HSA_STATUS_SUCCESS, src.Allocate(pool, kBytes));
    ASSERT_EQ(HSA_STATUS_SUCCESS, dst0.Allocate(pool, kBytes));

    std::vector<uint8_t> pattern(kBytes), zero(kBytes, 0);
    for (size_t i = 0; i < kBytes; ++i) pattern[i] = static_cast<uint8_t>(i & 0xFF);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(src.ptr, pattern.data(), kBytes));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(dst0.ptr, zero.data(), kBytes));

    ScopedSignal completion;
    ASSERT_EQ(HSA_STATUS_SUCCESS, completion.Create(2));

    hsa_amd_memory_copy_op_t ops[2];
    ops[0] = MakeLinearOp(gpu, src.ptr, dst0.ptr, kBytes, completion.signal);
    ops[1] = zero_op;
    ops[1].completion_signal = completion.signal;

    const hsa_status_t submit = hsa_amd_memory_async_batch_copy(ops, 2, 0, nullptr);

    EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, submit)
        << AgentName(gpu) << ": a batch containing a " << what
        << " must be rejected up front, not partially submitted";
    EXPECT_EQ(2, hsa_signal_load_scacquire(completion.signal))
        << AgentName(gpu) << ": completion signal moved, so an op in the batch was dispatched"
        << " before the batch was rejected (" << what << ")";

    std::vector<uint8_t> readback(kBytes, 0xAA);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), dst0.ptr, kBytes));
    EXPECT_EQ(0, std::memcmp(readback.data(), zero.data(), kBytes))
        << AgentName(gpu) << ": the valid op's destination was written, so it ran before the"
        << " batch was rejected (" << what << ")";

    Note(AgentName(gpu) + ": batch with a " + what + " rejected up front; signal and the valid"
         " op's destination untouched");
  }

  std::vector<hsa_agent_t> gpus_;
};

// A zero-size single LINEAR op anywhere in the batch must reject the whole batch
// up front.
TEST_F(BatchCopyValidation, ZeroSizeSingleLinearRejected) {
  for (hsa_agent_t gpu : gpus_) {
    // A well-formed single LINEAR op except size == 0. dst/src are filled in by
    // the helper's own allocations below via a fresh pool, so use a throwaway
    // valid-looking op here and let the helper supply pointers.
    hsa_amd_memory_pool_t pool = FindAllocatableCoarseGlobalPool(gpu);
    ASSERT_NE(0u, pool.handle) << "no coarse-grained global pool on " << AgentName(gpu);
    PoolAlloc s, d;
    ASSERT_EQ(HSA_STATUS_SUCCESS, s.Allocate(pool, 64));
    ASSERT_EQ(HSA_STATUS_SUCCESS, d.Allocate(pool, 64));
    hsa_amd_memory_copy_op_t zero = MakeLinearOp(gpu, s.ptr, d.ptr, 0, hsa_signal_t{0});
    ExpectZeroSizeSecondOpRejectsWholeBatch(gpu, zero, "zero-size single LINEAR op");
  }
}

// A zero-size LINEAR_BROADCAST op anywhere in the batch must reject the whole
// batch up front (ROCM-34645 also closes this form).
TEST_F(BatchCopyValidation, ZeroSizeBroadcastRejected) {
  for (hsa_agent_t gpu : gpus_) {
    hsa_amd_memory_pool_t pool = FindAllocatableCoarseGlobalPool(gpu);
    ASSERT_NE(0u, pool.handle) << "no coarse-grained global pool on " << AgentName(gpu);
    PoolAlloc s, d0, d1;
    ASSERT_EQ(HSA_STATUS_SUCCESS, s.Allocate(pool, 64));
    ASSERT_EQ(HSA_STATUS_SUCCESS, d0.Allocate(pool, 64));
    ASSERT_EQ(HSA_STATUS_SUCCESS, d1.Allocate(pool, 64));
    std::vector<void*> dsts = {d0.ptr, d1.ptr};
    std::vector<hsa_agent_t> dst_agents(2, gpu);
    hsa_amd_memory_copy_op_t zero =
        MakeBroadcastOp(gpu, s.ptr, dsts, dst_agents, 0, hsa_signal_t{0});
    ExpectZeroSizeSecondOpRejectsWholeBatch(gpu, zero, "zero-size LINEAR_BROADCAST op");
  }
}

// The valid op the rejection tests rely on must itself be accepted and actually
// copy - otherwise "signal/destination untouched" could pass vacuously.
TEST_F(BatchCopyValidation, NonZeroSingleLinearCompletes) {
  constexpr size_t kBytes = 4096;
  const uint64_t wait_timeout = WaitTimeoutTicks();

  for (hsa_agent_t gpu : gpus_) {
    hsa_amd_memory_pool_t pool = FindAllocatableCoarseGlobalPool(gpu);
    ASSERT_NE(0u, pool.handle) << "no coarse-grained global pool on " << AgentName(gpu);

    PoolAlloc src, dst;
    ASSERT_EQ(HSA_STATUS_SUCCESS, src.Allocate(pool, kBytes));
    ASSERT_EQ(HSA_STATUS_SUCCESS, dst.Allocate(pool, kBytes));

    std::vector<uint8_t> pattern(kBytes), zero(kBytes, 0);
    for (size_t i = 0; i < kBytes; ++i) pattern[i] = static_cast<uint8_t>(i & 0xFF);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(src.ptr, pattern.data(), kBytes));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(dst.ptr, zero.data(), kBytes));

    ScopedSignal completion;
    ASSERT_EQ(HSA_STATUS_SUCCESS, completion.Create(1));

    hsa_amd_memory_copy_op_t op = MakeLinearOp(gpu, src.ptr, dst.ptr, kBytes, completion.signal);
    const hsa_status_t submit = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);
    ASSERT_EQ(HSA_STATUS_SUCCESS, submit) << AgentName(gpu) << " refused a valid single LINEAR copy";

    if (WaitForCompletion(completion.signal, wait_timeout) != 0) {
      src.Disown();
      dst.Disown();
      completion.Disown();
      FAIL() << "the accepted copy did not complete within the timeout on " << AgentName(gpu);
    }

    std::vector<uint8_t> readback(kBytes, 0);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), dst.ptr, kBytes));
    EXPECT_EQ(0, std::memcmp(readback.data(), pattern.data(), kBytes))
        << AgentName(gpu) << ": accepted copy completed but did not move the bytes";

    Note(AgentName(gpu) + ": valid single LINEAR copy accepted and completed");
  }
}

}  // namespace
