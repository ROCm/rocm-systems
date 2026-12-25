/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Argument-validation test for the SWAP op of hsa_amd_memory_async_batch_copy().
 *
 * A LINEAR_SWAP exchanges two buffers and requires src_size == dst_size - no
 * blit natively supports an asymmetric swap, so one can never be serviced and
 * must be rejected with HSA_STATUS_ERROR_INVALID_ARGUMENT. On this stack the
 * scalar form is rejected on the dispatch path: DmaCopySwap synthesises a
 * one-element size list and hands both sizes to DmaCopyFanOutOp, which refuses
 * the pair (amd_gpu_agent.cpp) before any signal value or ring space is set up
 * (the shader-fallback route - no native swap engine, or HSA_ENABLE_SDMA=0 -
 * rejects it the same way, ahead of its blit submit). The multi-entry (list)
 * form carries one size per entry and cannot express an asymmetric pair.
 *
 * This asserts the rejection is total for a single op - INVALID_ARGUMENT
 * returned, the completion signal value untouched, and neither buffer modified -
 * not merely the status code. It deliberately stays single-op: a multi-op batch
 * call lets earlier ops stay queued (v2 additionally reports the stopping op via
 * fail_index), so an up-front all-or-nothing claim would not apply here; a v2
 * fail_index variant would be a worthwhile separate test. (ROCM-34655.)
 *
 * No main() is defined here - these register with the rocrtst64 binary's gtest
 * main, as in the other files in this directory.
 */

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdint>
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

// A sixty-second timeout in ticks, used only to bound the drain on the
// unexpected-success regression path below.
uint64_t SixtySecondTimeout() {
  uint64_t tps = 0;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &tps);
  return (tps != 0) ? tps * 60 : UINT64_MAX;
}

// Allocatable global memory on this agent, reachable by its own engines.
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
};

// Submit one scalar asymmetric LINEAR_SWAP (src_size != dst_size) and assert the
// rejection is total: INVALID_ARGUMENT, the completion signal value untouched,
// and both buffers unchanged. The buffers are kBytes (>= both sizes) and filled
// with distinct patterns, so a swap that actually ran - exchanging the two -
// would be caught even if it returned an error afterward.
void ExpectAsymmetricSwapRejected(hsa_agent_t gpu, hsa_amd_memory_pool_t pool, size_t src_size,
                                  size_t dst_size) {
  constexpr size_t kBytes = 4096;
  ASSERT_LE(src_size, kBytes);
  ASSERT_LE(dst_size, kBytes);
  ASSERT_NE(src_size, dst_size) << "this helper is for the asymmetric case only";

  PoolAlloc a, b;
  ASSERT_EQ(HSA_STATUS_SUCCESS, a.Allocate(pool, kBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, b.Allocate(pool, kBytes));

  // Distinct patterns so an executed swap is detectable byte-for-byte.
  std::vector<uint8_t> pat_a(kBytes), pat_b(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    pat_a[i] = static_cast<uint8_t>(i & 0xFF);
    pat_b[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
  }
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(a.ptr, pat_a.data(), kBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(b.ptr, pat_b.data(), kBytes));

  ScopedSignal completion;
  ASSERT_EQ(HSA_STATUS_SUCCESS, completion.Create(1));

  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
  op.num_entries = 0;  // scalar form
  op.completion_signal = completion.signal;
  op.src = a.ptr;
  op.src_agent = gpu;
  op.dst = b.ptr;
  op.dst_agent = gpu;
  op.src_size = src_size;
  op.dst_size = dst_size;  // asymmetric -> must be rejected

  const hsa_status_t submit = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);

  // If the runtime regresses and ACCEPTS the op, a swap is now in flight. Drain
  // it before reading the signal/buffers or letting RAII destroy the signal and
  // free the buffers, so a regression yields a clean test failure instead of
  // racing an engine (a GPU fault / use-after-free would take down the binary).
  if (submit == HSA_STATUS_SUCCESS) {
    hsa_signal_wait_scacquire(completion.signal, HSA_SIGNAL_CONDITION_EQ, 0,
                              SixtySecondTimeout(), HSA_WAIT_STATE_BLOCKED);
  }

  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, submit)
      << AgentName(gpu) << " accepted an asymmetric swap (src_size=" << src_size
      << ", dst_size=" << dst_size << "); it must be rejected - no blit supports an"
      << " asymmetric swap";
  // Rejected before anything was queued: the signal value must be exactly as
  // handed in. A changed value means an op reached an engine before being refused
  // (or, on the regression drain above, that it completed).
  EXPECT_EQ(1, hsa_signal_load_scacquire(completion.signal))
      << AgentName(gpu) << " changed the completion signal value while rejecting an asymmetric"
      << " swap (src_size=" << src_size << ", dst_size=" << dst_size << ")";

  // Neither buffer may have been touched.
  std::vector<uint8_t> read_a(kBytes, 0), read_b(kBytes, 0);
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(read_a.data(), a.ptr, kBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(read_b.data(), b.ptr, kBytes));
  EXPECT_EQ(0, std::memcmp(read_a.data(), pat_a.data(), kBytes))
      << AgentName(gpu) << " modified the source buffer of a rejected asymmetric swap";
  EXPECT_EQ(0, std::memcmp(read_b.data(), pat_b.data(), kBytes))
      << AgentName(gpu) << " modified the destination buffer of a rejected asymmetric swap";
}

class BatchCopySwapValidation : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    inited_ = true;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectAgent, &agents_));
    // A swap is a GPU-agent operation; a run with no GPU is a broken
    // environment, not a valid result. Fail rather than skip (a skip passes).
    ASSERT_FALSE(agents_.gpus.empty()) << "no GPU agent on this system";
  }

  void TearDown() override {
    // Only shut down if init succeeded, so a failed SetUp does not add a second,
    // confusing hsa_shut_down failure on top of the real one.
    if (inited_) EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down());
  }

  AgentSet agents_;
  bool inited_ = false;
};

// An asymmetric single SWAP (src_size != dst_size) must be rejected in either
// direction with INVALID_ARGUMENT and nothing submitted: the completion signal
// value untouched and both buffers unchanged.
TEST_F(BatchCopySwapValidation, AsymmetricSwapRejected) {
  constexpr size_t kBytes = 4096;

  for (hsa_agent_t gpu : agents_.gpus) {
    hsa_amd_memory_pool_t pool = FindAllocatableGlobalPool(gpu);
    ASSERT_NE(0u, pool.handle) << "no allocatable global pool on " << AgentName(gpu);

    ExpectAsymmetricSwapRejected(gpu, pool, kBytes, kBytes / 2);  // src > dst
    ExpectAsymmetricSwapRejected(gpu, pool, kBytes / 2, kBytes);  // src < dst

    Note(AgentName(gpu) +
         ": asymmetric swap rejected both directions, signal value and buffers untouched");
  }
}

}  // namespace
