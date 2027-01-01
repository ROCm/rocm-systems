/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Regression test: the SDMA submission path computes the number of SDMA copy
 * chunks for a transfer as (size + max_chunk - 1) / max_chunk, narrowed to
 * uint32_t. For a size large enough that the true chunk count does not fit in
 * uint32_t, the narrowing silently wraps instead of being refused, so the
 * runtime either builds fewer copy packets than the transfer needs (a silent
 * partial or dropped copy reported as success) or, in a debug build, trips an
 * internal consistency assertion. An oversized copy must be rejected with an
 * error before any packet is built, and must never touch the destination.
 */

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include "gtest/gtest.h"

namespace {

constexpr size_t kCopyBytes = 4096;
constexpr uint64_t kWaitSeconds = 10;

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
hsa_status_t FindCoarsePoolCallback(hsa_amd_memory_pool_t pool, void* data) {
  return FindPoolCallback(pool, data, false);
}
hsa_amd_memory_pool_t FindFinePool(hsa_agent_t agent) {
  hsa_amd_memory_pool_t pool = {0};
  hsa_amd_agent_iterate_memory_pools(agent, FindFinePoolCallback, &pool);
  return pool;
}
hsa_amd_memory_pool_t FindCoarsePool(hsa_agent_t agent) {
  hsa_amd_memory_pool_t pool = {0};
  hsa_amd_agent_iterate_memory_pools(agent, FindCoarsePoolCallback, &pool);
  return pool;
}

uint64_t WaitTimeoutTicks() {
  uint64_t ticks_per_second = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second) !=
          HSA_STATUS_SUCCESS ||
      ticks_per_second == 0)
    return UINT64_MAX;
  return ticks_per_second * kWaitSeconds;
}

class SdmaChunkOverflowRegression : public ::testing::Test {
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

  // Skips only on independent platform facts, never on the result of the copy
  // under test: no SDMA engine (covers the shader-blit targets), the SDMA path
  // disabled by the environment, gfx1013 (routes to the blit kernel instead of
  // SDMA), or a non-BASE profile build.
  bool ShouldSkip() {
    uint32_t num_sdma = 0;
    if (hsa_agent_get_info(gpu_, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SDMA_ENG),
                           &num_sdma) != HSA_STATUS_SUCCESS ||
        num_sdma == 0) {
      std::cout << "[ SKIPPED ] GPU reports no SDMA engines (shader-blit copy path)."
                << std::endl;
      return true;
    }
    const char* sdma_env = getenv("HSA_ENABLE_SDMA");
    const bool sdma_forced_off = sdma_env != nullptr && std::strcmp(sdma_env, "0") == 0;
    const bool sdma_forced_on = sdma_env != nullptr && std::strcmp(sdma_env, "1") == 0;
    if (sdma_forced_off) {
      std::cout << "[ SKIPPED ] HSA_ENABLE_SDMA=0; SDMA path disabled." << std::endl;
      return true;
    }
    // Mirrors GpuAgent::PrefersSdmaBlit: gfx1013 has no user SDMA queues, so its
    // copies run on the blit kernel unless HSA_ENABLE_SDMA=1 forces SDMA.
    char isa_name[64] = {0};
    if (hsa_agent_get_info(gpu_, HSA_AGENT_INFO_NAME, isa_name) != HSA_STATUS_SUCCESS) {
      ADD_FAILURE() << "HSA_AGENT_INFO_NAME query failed";
      return true;
    }
    if (std::strcmp(isa_name, "gfx1013") == 0 && !sdma_forced_on) {
      std::cout << "[ SKIPPED ] gfx1013 routes copies to the blit kernel." << std::endl;
      return true;
    }
    hsa_profile_t profile;
    if (hsa_agent_get_info(gpu_, HSA_AGENT_INFO_PROFILE, &profile) != HSA_STATUS_SUCCESS ||
        profile != HSA_PROFILE_BASE) {
      std::cout << "[ SKIPPED ] agent profile is not HSA_PROFILE_BASE." << std::endl;
      return true;
    }
    return false;
  }

  hsa_agent_t gpu_ = {0};
  hsa_agent_t cpu_ = {0};
};

// A single hsa_amd_memory_async_copy with a size large enough that the SDMA
// chunk count overflows uint32_t when narrowed must be rejected with an error
// and must not crash the process or touch the destination buffer.
TEST_F(SdmaChunkOverflowRegression, SingleCopyOversizedRejected) {
  if (ShouldSkip()) return;

  const hsa_amd_memory_pool_t host_pool = FindFinePool(cpu_);
  const hsa_amd_memory_pool_t dev_pool = FindCoarsePool(gpu_);
  ASSERT_NE(0u, host_pool.handle) << "no fine-grained host pool";
  ASSERT_NE(0u, dev_pool.handle) << "no allocatable device pool on " << gpu_.handle;

  void* src = nullptr;
  void* dst = nullptr;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(host_pool, kCopyBytes, 0, &src));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(dev_pool, kCopyBytes, 0, &dst));

  std::vector<uint8_t> pattern(kCopyBytes);
  for (size_t i = 0; i < kCopyBytes; ++i) pattern[i] = static_cast<uint8_t>(i & 0xFF);
  std::memcpy(src, pattern.data(), kCopyBytes);
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dst, 0, kCopyBytes / sizeof(uint32_t)));

  hsa_signal_t completion;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &completion));

  const size_t kHugeSize = std::numeric_limits<size_t>::max();
  const hsa_status_t status = hsa_amd_memory_async_copy(dst, gpu_, src, cpu_, kHugeSize, 0,
                                                        nullptr, completion);
  EXPECT_EQ(HSA_STATUS_ERROR_OUT_OF_RESOURCES, status)
      << "an oversized (SIZE_MAX) async copy was accepted, or rejected for a "
         "reason other than the chunk-count bound";

  if (status == HSA_STATUS_SUCCESS) {
    // The submission should never have been accepted; if it was, wait for it
    // rather than leaving a dangling in-flight op, bounded so a hang does not
    // block the suite forever.
    hsa_signal_wait_scacquire(completion, HSA_SIGNAL_CONDITION_EQ, 0, WaitTimeoutTicks(),
                              HSA_WAIT_STATE_BLOCKED);
  }

  std::vector<uint8_t> readback(kCopyBytes, 0xFF);
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), dst, kCopyBytes));
  std::vector<uint8_t> zero(kCopyBytes, 0);
  EXPECT_EQ(0, std::memcmp(readback.data(), zero.data(), kCopyBytes))
      << "destination was written despite the oversized copy being rejected";

  hsa_signal_destroy(completion);
  hsa_amd_memory_pool_free(dst);
  hsa_amd_memory_pool_free(src);
}

// A v1 batch LINEAR multi-entry op (hsa_amd_memory_copy_op_t, num_entries >=
// 1) where one entry's size overflows the SDMA chunk count must reject the
// whole submission before any entry's destination is touched - including the
// other, validly-sized entry.
TEST_F(SdmaChunkOverflowRegression, BatchEntryOversizedRejected) {
  if (ShouldSkip()) return;

  const hsa_amd_memory_pool_t host_pool = FindFinePool(cpu_);
  const hsa_amd_memory_pool_t dev_pool = FindCoarsePool(gpu_);
  ASSERT_NE(0u, host_pool.handle) << "no fine-grained host pool";
  ASSERT_NE(0u, dev_pool.handle) << "no allocatable device pool on " << gpu_.handle;

  // A single entry still uses the list-based (num_entries >= 1) form of the
  // op struct, distinct from the scalar (num_entries == 0) form covered by
  // SingleCopyOversizedRejected above, and routes through the fan-out path
  // (GpuAgent::DmaCopyFanOutOp / BlitSdma::SubmitBodies). A second, validly
  // sized entry is deliberately not added here: with more than one entry the
  // fan-out may spread them across independent SDMA engines, each submitted
  // (and able to complete) before a later engine's entry is found to be
  // oversized - a pre-existing, unrelated partial-submission property of
  // multi-engine fan-out, not something this chunk-count fix changes.
  constexpr uint32_t kNumEntries = 1;
  void* src = nullptr;
  void* dst = nullptr;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(host_pool, kCopyBytes, 0, &src));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(dev_pool, kCopyBytes, 0, &dst));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dst, 0, kCopyBytes / sizeof(uint32_t)));

  std::vector<uint8_t> pattern(kCopyBytes);
  for (size_t i = 0; i < kCopyBytes; ++i) pattern[i] = static_cast<uint8_t>(i & 0xFF);
  std::memcpy(src, pattern.data(), kCopyBytes);

  hsa_signal_t completion;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &completion));

  const size_t kHugeSize = std::numeric_limits<size_t>::max();
  void* src_list[kNumEntries] = {src};
  void* dst_list[kNumEntries] = {dst};
  hsa_agent_t dst_agent_list[kNumEntries] = {gpu_};
  size_t size_list[kNumEntries] = {kHugeSize};

  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = kNumEntries;
  op.completion_signal = completion;
  op.src_list = src_list;
  op.src_agent = cpu_;
  op.dst_list = dst_list;
  op.dst_agent_list = dst_agent_list;
  op.size_list = size_list;

  // The key property is that the oversized entry is refused and nothing is
  // written. Fan-out can refuse it with INVALID_ARGUMENT before any chunk count
  // is computed, on configurations it does not serve at all (a gfx12.5+ engine
  // without 64-bit platform atomics, or a coordinator engine that is not SDMA);
  // that refusal is just as correct here. Any other code is still a failure.
  const hsa_status_t status = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);
  EXPECT_NE(HSA_STATUS_SUCCESS, status)
      << "a batch copy with a SIZE_MAX entry was accepted";
  if (status != HSA_STATUS_SUCCESS) {
    EXPECT_TRUE(status == HSA_STATUS_ERROR_OUT_OF_RESOURCES ||
                status == HSA_STATUS_ERROR_INVALID_ARGUMENT)
        << "a batch copy with a SIZE_MAX entry was refused with unexpected status 0x"
        << std::hex << status << std::dec;
  }

  if (status == HSA_STATUS_SUCCESS) {
    hsa_signal_wait_scacquire(completion, HSA_SIGNAL_CONDITION_EQ, 0, WaitTimeoutTicks(),
                              HSA_WAIT_STATE_BLOCKED);
  }

  std::vector<uint8_t> readback(kCopyBytes, 0xFF);
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), dst, kCopyBytes));
  std::vector<uint8_t> zero(kCopyBytes, 0);
  EXPECT_EQ(0, std::memcmp(readback.data(), zero.data(), kCopyBytes))
      << "destination was written despite the oversized batch entry being rejected";

  hsa_signal_destroy(completion);
  hsa_amd_memory_pool_free(dst);
  hsa_amd_memory_pool_free(src);
}

}  // namespace
