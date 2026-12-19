/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Regression test: a multi-entry SDMA batch copy fans its entries out across
 * several SDMA engines and submits one engine group at a time. If a later
 * engine refuses its group after an earlier engine's group was already
 * submitted, the call reports failure while the earlier copies still run, and
 * a caller that frees its buffers after the failure races those copies. Every
 * engine's submission must be checked before the first one is made, so a
 * refused call writes no destination at all.
 *
 * The refusal is forced with one entry whose chunk count is too large for the
 * SDMA ring of its engine. Its size is chosen so the chunk count and the
 * command size both fit in 32 bits for every SDMA linear-copy chunk limit
 * (about 4 MiB up to about 1 GiB) while the command still exceeds the ring,
 * so the refusal does not depend on 32-bit wrap. Moving that entry through
 * every position places it behind another engine's group in at least one
 * position whenever the GPU has more than one SDMA engine.
 */

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

namespace {

constexpr size_t kCopyBytes = 4096;
constexpr uint32_t kNumEntries = 8;
// 384 TiB: see the file comment for why this size and not SIZE_MAX.
constexpr size_t kRingOverflowSize = (size_t{1} << 48) + (size_t{1} << 47);
constexpr uint64_t kWaitSeconds = 10;
// How long a refused call is given to (wrongly) land its other copies.
constexpr auto kSettle = std::chrono::milliseconds(500);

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

uint64_t WaitTimeoutTicks() {
  uint64_t ticks_per_second = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second) !=
          HSA_STATUS_SUCCESS ||
      ticks_per_second == 0)
    return UINT64_MAX;
  return ticks_per_second * kWaitSeconds;
}

class SdmaFanOutPartialRefusal : public ::testing::Test {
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

  void TearDown() override {
    for (void* d : dsts_) hsa_amd_memory_pool_free(d);
    if (src_ != nullptr) hsa_amd_memory_pool_free(src_);
    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down());
  }

  // Skips only on independent platform facts, never on the outcome of the
  // copy under test: SDMA disabled or absent, gfx1013 (blit kernel instead of
  // SDMA), a non-BASE profile, forced linearB2B, or fewer than two SDMA engines
  // (every entry then shares one engine group, refused or submitted as a whole).
  bool ShouldSkip() {
    uint32_t num_sdma = 0;
    if (hsa_agent_get_info(gpu_, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SDMA_ENG),
                           &num_sdma) != HSA_STATUS_SUCCESS ||
        num_sdma == 0) {
      std::cout << "[ SKIPPED ] GPU reports no SDMA engines (shader-blit copy path)."
                << std::endl;
      return true;
    }
    uint32_t num_xgmi = 0;
    if (hsa_agent_get_info(gpu_,
                           static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SDMA_XGMI_ENG),
                           &num_xgmi) != HSA_STATUS_SUCCESS)
      num_xgmi = 0;
    if (num_sdma + num_xgmi < 2) {
      std::cout << "[ SKIPPED ] fewer than two SDMA engines; fan-out uses one engine group."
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
    // Forced linearB2B serialises every entry on one engine (max_engines 1).
    const char* b2b_env = getenv("HSA_SDMA_LINEAR_B2B");
    if (b2b_env != nullptr && std::strcmp(b2b_env, "1") == 0) {
      std::cout << "[ SKIPPED ] HSA_SDMA_LINEAR_B2B=1; fan-out uses one engine." << std::endl;
      return true;
    }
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

  // One host source with a non-zero pattern, kNumEntries device destinations.
  void AllocateBuffers() {
    hsa_amd_memory_pool_t host_pool = {0};
    hsa_amd_memory_pool_t dev_pool = {0};
    hsa_amd_agent_iterate_memory_pools(cpu_, FindFinePoolCallback, &host_pool);
    hsa_amd_agent_iterate_memory_pools(gpu_, FindCoarsePoolCallback, &dev_pool);
    ASSERT_NE(0u, host_pool.handle) << "no fine-grained host pool";
    ASSERT_NE(0u, dev_pool.handle) << "no allocatable device pool";

    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(host_pool, kCopyBytes, 0, &src_));
    // The system pool is not accessible to GPUs by default.
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, src_));
    uint8_t* s = static_cast<uint8_t*>(src_);
    for (size_t i = 0; i < kCopyBytes; ++i) s[i] = static_cast<uint8_t>((i & 0x7F) | 0x80);

    for (uint32_t e = 0; e < kNumEntries; ++e) {
      void* d = nullptr;
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(dev_pool, kCopyBytes, 0, &d));
      dsts_.push_back(d);
    }
  }

  void ZeroDestinations() {
    for (void* d : dsts_)
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(d, 0, kCopyBytes / sizeof(uint32_t)));
  }

  // Number of destinations holding any non-zero byte.
  uint32_t WrittenDestinations() {
    uint32_t written = 0;
    std::vector<uint8_t> readback(kCopyBytes);
    const std::vector<uint8_t> zero(kCopyBytes, 0);
    for (void* d : dsts_) {
      EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), d, kCopyBytes));
      if (std::memcmp(readback.data(), zero.data(), kCopyBytes) != 0) ++written;
    }
    return written;
  }

  hsa_status_t BatchCopy(const std::vector<size_t>& sizes, hsa_signal_t completion) {
    std::vector<void*> src_list(kNumEntries, src_);
    std::vector<void*> dst_list(dsts_.begin(), dsts_.end());
    std::vector<hsa_agent_t> dst_agents(kNumEntries, gpu_);
    std::vector<size_t> size_list(sizes);

    hsa_amd_memory_copy_op_t op;
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    op.num_entries = kNumEntries;
    op.completion_signal = completion;
    op.src_list = src_list.data();
    op.src_agent = cpu_;
    op.dst_list = dst_list.data();
    op.dst_agent_list = dst_agents.data();
    op.size_list = size_list.data();
    return hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);
  }

  hsa_agent_t gpu_ = {0};
  hsa_agent_t cpu_ = {0};
  void* src_ = nullptr;
  std::vector<void*> dsts_;
};

// Control arm: the same batch with every entry valid completes and writes
// every destination, so the readback below can observe a write at all.
TEST_F(SdmaFanOutPartialRefusal, AllValidEntriesWriteEveryDestination) {
  if (ShouldSkip()) return;
  ASSERT_NO_FATAL_FAILURE(AllocateBuffers());
  ASSERT_NO_FATAL_FAILURE(ZeroDestinations());

  hsa_signal_t completion;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &completion));
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            BatchCopy(std::vector<size_t>(kNumEntries, kCopyBytes), completion));
  EXPECT_EQ(0, hsa_signal_wait_scacquire(completion, HSA_SIGNAL_CONDITION_EQ, 0,
                                         WaitTimeoutTicks(), HSA_WAIT_STATE_BLOCKED))
      << "valid fan-out batch did not complete";
  EXPECT_EQ(kNumEntries, WrittenDestinations());
  hsa_signal_destroy(completion);
}

// A batch whose one oversized entry is refused must write no destination,
// wherever that entry sits relative to the engine groups.
TEST_F(SdmaFanOutPartialRefusal, RefusedEntryWritesNoDestination) {
  if (ShouldSkip()) return;
  ASSERT_NO_FATAL_FAILURE(AllocateBuffers());

  for (uint32_t pos = 0; pos < kNumEntries; ++pos) {
    SCOPED_TRACE(testing::Message() << "oversized entry at position " << pos);
    ASSERT_NO_FATAL_FAILURE(ZeroDestinations());

    std::vector<size_t> sizes(kNumEntries, kCopyBytes);
    sizes[pos] = kRingOverflowSize;

    hsa_signal_t completion;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &completion));
    const hsa_status_t status = BatchCopy(sizes, completion);
    EXPECT_NE(HSA_STATUS_SUCCESS, status) << "a batch with a ring-overflowing entry was accepted";
    if (status == HSA_STATUS_SUCCESS) {
      hsa_signal_wait_scacquire(completion, HSA_SIGNAL_CONDITION_EQ, 0, WaitTimeoutTicks(),
                                HSA_WAIT_STATE_BLOCKED);
    } else {
      // gfx12.5+ fan-out may refuse earlier with INVALID_ARGUMENT (no 64-bit
      // platform atomics); either refusal must leave every destination alone.
      EXPECT_TRUE(status == HSA_STATUS_ERROR_OUT_OF_RESOURCES ||
                  status == HSA_STATUS_ERROR_INVALID_ARGUMENT)
          << "unexpected status 0x" << std::hex << status << std::dec;
      std::this_thread::sleep_for(kSettle);
    }

    EXPECT_EQ(0u, WrittenDestinations())
        << "the call failed but destinations of other engine groups were written";
    hsa_signal_destroy(completion);
  }
}

}  // namespace
