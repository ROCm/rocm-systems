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
 * flight against a shared completion signal. This file checks that the
 * single-linear op (HSA_AMD_MEMORY_COPY_OP_LINEAR, num_entries == 0) rejects a
 * zero-size transfer in that up-front pass.
 *
 * Every other op type in the same validator already rejects a zero size - the
 * multi-linear entry loop, the scalar indirect form, and the swap form all do -
 * so a single linear copy that silently accepted size == 0 was the lone gap,
 * and one a caller reaches through the public batch entry point. (ROCM-34645.)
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

struct AgentSet {
  std::vector<hsa_agent_t> gpus;
  std::vector<hsa_agent_t> cpus;
};

hsa_status_t CollectAgent(hsa_agent_t agent, void* data) {
  AgentSet* set = static_cast<AgentSet*>(data);
  hsa_device_type_t type;
  hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (err != HSA_STATUS_SUCCESS) return err;

  if (type == HSA_DEVICE_TYPE_GPU) {
    set->gpus.push_back(agent);
  } else if (type == HSA_DEVICE_TYPE_CPU) {
    set->cpus.push_back(agent);
  }
  return HSA_STATUS_SUCCESS;
}

std::string AgentName(hsa_agent_t agent) {
  char name[64] = {0};
  hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
  return std::string(name);
}

void Note(const std::string& text) { std::cout << "[   INFO   ] " << text << std::endl; }

// Bound the wait on the accepted copy so a path that never lands fails the test
// instead of wedging the device for the run. Sixty seconds suits silicon;
// pre-silicon emulation widens it through the environment rather than blunting
// the default everywhere.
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
    return UINT64_MAX;
  return ticks_per_second * WaitTimeoutSeconds();
}

// Coarse-grained global memory on this agent, reachable by its own engines.
// Returns a zero handle if the agent has none.
hsa_amd_memory_pool_t FindAllocatableGlobalPool(hsa_agent_t agent) {
  hsa_amd_memory_pool_t pool = {0};
  const hsa_status_t status = hsa_amd_agent_iterate_memory_pools(
      agent,
      [](hsa_amd_memory_pool_t p, void* data) {
        hsa_amd_segment_t segment;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
            HSA_STATUS_SUCCESS)
          return HSA_STATUS_SUCCESS;
        if (segment != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;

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
  // Give up ownership without freeing: used only when a copy may still be in
  // flight at the deadline, where freeing pages an engine is mid-write to would
  // fault the device and abort the whole run. Leaking one allocation is cheaper.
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

// A single scalar LINEAR op. The rejected and accepted arms build an identical
// op and differ only in `size`, so the test turns on that one field and nothing
// else.
hsa_amd_memory_copy_op_t MakeSingleLinearOp(hsa_agent_t agent, const void* src, void* dst,
                                            size_t size, hsa_signal_t completion) {
  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = 0;  // scalar form
  op.completion_signal = completion;
  op.src = const_cast<void*>(src);
  op.src_agent = agent;
  op.dst = dst;
  op.dst_agent = agent;
  op.size = size;
  return op;
}

class BatchCopyValidation : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectAgent, &agents_));
    // A zero-size copy is a GPU-agent operation; a run with no GPU is a broken
    // environment, not a valid result. Fail rather than skip, since a skip
    // reports as a pass.
    ASSERT_FALSE(agents_.gpus.empty()) << "no GPU agent on this system";
  }

  void TearDown() override { EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down()); }

  AgentSet agents_;
};

// A single linear copy of zero bytes must be rejected in the up-front
// validation pass, and the rejection must be total: INVALID_ARGUMENT returned
// and the completion signal left untouched, proving no op was submitted.
//
// The acceptance arm is what keeps the rejection honest. It submits the same op
// with a non-zero size and requires it to be accepted, so a run cannot pass by
// rejecting the op for some unrelated reason - only `size` changes between the
// two arms, so only the zero size can account for the differing verdict.
TEST_F(BatchCopyValidation, ZeroSizeSingleLinearRejected) {
  constexpr size_t kCopyBytes = 4096;
  const uint64_t wait_timeout = WaitTimeoutTicks();

  for (hsa_agent_t gpu : agents_.gpus) {
    hsa_amd_memory_pool_t pool = FindAllocatableGlobalPool(gpu);
    ASSERT_NE(0u, pool.handle) << "no allocatable global pool on " << AgentName(gpu);

    PoolAlloc src, dst;
    ASSERT_EQ(HSA_STATUS_SUCCESS, src.Allocate(pool, kCopyBytes));
    ASSERT_EQ(HSA_STATUS_SUCCESS, dst.Allocate(pool, kCopyBytes));

    // --- Rejection arm: size == 0 must be refused before anything submits. ---
    {
      ScopedSignal completion;
      ASSERT_EQ(HSA_STATUS_SUCCESS, completion.Create(1));

      hsa_amd_memory_copy_op_t op =
          MakeSingleLinearOp(gpu, src.ptr, dst.ptr, 0, completion.signal);
      const hsa_status_t submit = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);

      EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, submit)
          << AgentName(gpu) << " accepted a zero-size single LINEAR copy; it must be rejected"
          << " in validation like every other op type in the batch validator";
      // Rejected in the up-front pass means nothing was queued, so the caller's
      // completion signal must be exactly as it was handed in. A decremented
      // signal here would mean an op reached an engine before the batch was
      // refused - the very failure mode the up-front validation exists to avoid.
      EXPECT_EQ(1, hsa_signal_load_scacquire(completion.signal))
          << AgentName(gpu) << " disturbed the completion signal while rejecting a zero-size copy";
    }

    // --- Acceptance arm: the same op with a real size must be accepted. ---
    {
      std::vector<uint8_t> pattern(kCopyBytes);
      for (size_t i = 0; i < kCopyBytes; ++i) pattern[i] = static_cast<uint8_t>(i & 0xFF);
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(src.ptr, pattern.data(), kCopyBytes));

      ScopedSignal completion;
      ASSERT_EQ(HSA_STATUS_SUCCESS, completion.Create(1));

      hsa_amd_memory_copy_op_t op =
          MakeSingleLinearOp(gpu, src.ptr, dst.ptr, kCopyBytes, completion.signal);
      const hsa_status_t submit = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);

      ASSERT_EQ(HSA_STATUS_SUCCESS, submit)
          << AgentName(gpu) << " refused an otherwise-identical non-zero single LINEAR copy;"
          << " without an accepted copy the rejection above proves nothing";

      const hsa_signal_value_t left = hsa_signal_wait_scacquire(
          completion.signal, HSA_SIGNAL_CONDITION_EQ, 0, wait_timeout, HSA_WAIT_STATE_BLOCKED);
      if (left != 0) {
        // The copy is still outstanding against these buffers and this signal;
        // freeing them now would fault the engine. Leak them for the rest of the
        // run instead of aborting every test after this one.
        src.Disown();
        dst.Disown();
        completion.Disown();
        FAIL() << "the accepted copy did not complete within the timeout on " << AgentName(gpu);
      }
    }

    Note(AgentName(gpu) + ": zero-size single LINEAR rejected, non-zero accepted and completed");
  }
}

}  // namespace
