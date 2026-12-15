/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Argument-validation test for the SWAP op of hsa_amd_memory_async_batch_copy().
 *
 * A LINEAR_SWAP exchanges two buffers and requires src_size == dst_size - no
 * blit supports an asymmetric swap. The batch API validates every op up front,
 * before any op is dispatched. Before ROCM-34655 the asymmetric-swap rejection
 * happened at dispatch time (in DmaCopyFanOutOp), so in a multi-op batch an
 * asymmetric swap was refused only after an earlier op had already been
 * dispatched against the shared completion signal - which could then never
 * reach zero.
 *
 * To fail on the pre-fix code this uses a TWO-op batch: a valid LINEAR copy
 * followed by the asymmetric swap, sharing one completion signal initialised to
 * 2. The call returns INVALID_ARGUMENT either way (pre-fix it is rejected at
 * dispatch, post-fix in validation), so the return code alone does not
 * discriminate. The discriminating signal is whether the *first* op ran: pre-fix
 * it is dispatched and decrements the signal and writes its destination, while
 * post-fix the whole batch is rejected up front and nothing is submitted. The
 * test therefore also asserts the shared signal is still 2 after a short settle
 * and the first op's destination is untouched.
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

// A coarse-grained, runtime-allocatable global pool on this agent. Zero handle
// if the agent has none.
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

// One second in ticks, for the settle window that lets a wrongly-dispatched
// first op complete and move the signal on the pre-fix code.
uint64_t OneSecondTicks() {
  uint64_t tps = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &tps) != HSA_STATUS_SUCCESS ||
      tps == 0)
    return 0;
  return tps;
}

class BatchCopySwapValidation : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    inited_ = true;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectGpu, &gpus_));
    ASSERT_FALSE(gpus_.empty()) << "no GPU agent on this system";
  }
  // Only shut down if init succeeded, so a failed SetUp does not add a second,
  // confusing hsa_shut_down failure on top of the real one.
  void TearDown() override {
    if (inited_) EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down());
  }
  std::vector<hsa_agent_t> gpus_;
  bool inited_ = false;
};

// A batch of {valid LINEAR copy, asymmetric scalar SWAP} must be rejected up
// front, leaving the first op undispatched: INVALID_ARGUMENT, the shared signal
// still 2 after a settle window, and neither the copy destination nor the swap
// buffers modified. On the pre-fix code the LINEAR op is dispatched (signal -> 1,
// destination written) before the swap is refused at dispatch, so the signal and
// destination assertions fail there. Both asymmetry directions are covered.
TEST_F(BatchCopySwapValidation, AsymmetricSwapRejected) {
  constexpr size_t kBytes = 4096;
  const uint64_t settle = OneSecondTicks();
  const struct {
    size_t src_size, dst_size;
  } kPairs[] = {{kBytes, kBytes / 2}, {kBytes / 2, kBytes}};

  for (hsa_agent_t gpu : gpus_) {
    hsa_amd_memory_pool_t pool = FindAllocatableCoarseGlobalPool(gpu);
    ASSERT_NE(0u, pool.handle) << "no coarse-grained global pool on " << AgentName(gpu);
    for (const auto& pair : kPairs) {
      // Tag any failure below with the direction under test.
      SCOPED_TRACE("swap src_size=" + std::to_string(pair.src_size) +
                   " dst_size=" + std::to_string(pair.dst_size));
      PoolAlloc csrc, cdst, a, b;
      ASSERT_EQ(HSA_STATUS_SUCCESS, csrc.Allocate(pool, kBytes));  // op0 copy source
      ASSERT_EQ(HSA_STATUS_SUCCESS, cdst.Allocate(pool, kBytes));  // op0 copy destination
      ASSERT_EQ(HSA_STATUS_SUCCESS, a.Allocate(pool, kBytes));     // op1 swap buffer a
      ASSERT_EQ(HSA_STATUS_SUCCESS, b.Allocate(pool, kBytes));     // op1 swap buffer b

      std::vector<uint8_t> pat(kBytes), zero(kBytes, 0), pat_a(kBytes), pat_b(kBytes);
      for (size_t i = 0; i < kBytes; ++i) {
        pat[i] = static_cast<uint8_t>(i & 0xFF);
        pat_a[i] = static_cast<uint8_t>((i * 3 + 1) & 0xFF);
        pat_b[i] = static_cast<uint8_t>((i * 7 + 5) & 0xFF);
      }
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(csrc.ptr, pat.data(), kBytes));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(cdst.ptr, zero.data(), kBytes));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(a.ptr, pat_a.data(), kBytes));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(b.ptr, pat_b.data(), kBytes));

      ScopedSignal completion;
      ASSERT_EQ(HSA_STATUS_SUCCESS, completion.Create(2));

      hsa_amd_memory_copy_op_t ops[2];
      std::memset(ops, 0, sizeof(ops));

      // op0: a valid LINEAR copy csrc -> cdst.
      ops[0].version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      ops[0].type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
      ops[0].num_entries = 0;
      ops[0].completion_signal = completion.signal;
      ops[0].src = csrc.ptr;
      ops[0].src_agent = gpu;
      ops[0].dst = cdst.ptr;
      ops[0].dst_agent = gpu;
      ops[0].size = kBytes;

      // op1: an asymmetric scalar SWAP of a and b (src_size != dst_size).
      ops[1].version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      ops[1].type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
      ops[1].num_entries = 0;
      ops[1].completion_signal = completion.signal;
      ops[1].src = a.ptr;
      ops[1].src_agent = gpu;
      ops[1].dst = b.ptr;
      ops[1].dst_agent = gpu;
      ops[1].src_size = pair.src_size;  // both sizes fit the kBytes allocations
      ops[1].dst_size = pair.dst_size;

      const hsa_status_t submit = hsa_amd_memory_async_batch_copy(ops, 2, 0, nullptr);

      // If a regression ACCEPTS the batch, both ops are in flight. Drain them
      // before reading the buffers or letting RAII destroy the signal and free the
      // buffers, so the regression fails cleanly instead of racing an engine.
      if (submit == HSA_STATUS_SUCCESS) {
        hsa_signal_wait_scacquire(completion.signal, HSA_SIGNAL_CONDITION_EQ, 0, 60 * settle,
                                  HSA_WAIT_STATE_BLOCKED);
      }

      EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, submit)
          << AgentName(gpu) << ": a batch containing an asymmetric swap must be rejected";

      // The first op must not have been dispatched. Wait up to ~1 s for the signal
      // to move away from 2; if it does, op0 ran before the batch was rejected.
      const hsa_signal_value_t after = hsa_signal_wait_scacquire(
          completion.signal, HSA_SIGNAL_CONDITION_NE, 2, settle, HSA_WAIT_STATE_BLOCKED);
      EXPECT_EQ(2, after)
          << AgentName(gpu) << ": the shared completion signal moved, so the valid first op was"
          << " dispatched before the asymmetric swap was rejected";

      std::vector<uint8_t> r_cdst(kBytes, 0xAA), r_a(kBytes, 0), r_b(kBytes, 0);
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(r_cdst.data(), cdst.ptr, kBytes));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(r_a.data(), a.ptr, kBytes));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(r_b.data(), b.ptr, kBytes));
      EXPECT_EQ(0, std::memcmp(r_cdst.data(), zero.data(), kBytes))
          << AgentName(gpu) << ": the valid copy op's destination was written before rejection";
      EXPECT_EQ(0, std::memcmp(r_a.data(), pat_a.data(), kBytes))
          << AgentName(gpu) << ": swap buffer a was modified by a rejected asymmetric swap";
      EXPECT_EQ(0, std::memcmp(r_b.data(), pat_b.data(), kBytes))
          << AgentName(gpu) << ": swap buffer b was modified by a rejected asymmetric swap";

      Note(AgentName(gpu) + ": batch with an asymmetric swap (src_size=" +
           std::to_string(pair.src_size) + ", dst_size=" + std::to_string(pair.dst_size) +
           ") rejected up front; signal, copy destination, and both swap buffers untouched");
    }
  }
}

}  // namespace
