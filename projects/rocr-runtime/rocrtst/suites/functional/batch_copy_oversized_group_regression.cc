/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Regression test (ROCM-34655): an ungated multi-entry LINEAR batch copy (no
 * dependency signals, no wait condition) whose entries fan out across more
 * than one SDMA engine must be refused all-or-nothing, with nothing queued,
 * when any single engine group's command stream cannot fit in that engine's
 * ring. GpuAgent::DmaCopyFanOutOp sizes every engine group up front before
 * the first doorbell; a call with no dependency/wait never engages the
 * per-call ring budget, so that pre-check must not be conditioned on one
 * being present. An earlier group that queued for real before an oversized
 * group was reached would otherwise leave its destination modified and the
 * completion signal pending forever.
 *
 * Two entries target the same GPU but, since GpuAgent::ResolveFanOutEngines
 * has no registered engine preference for either (a GPU has no peer entry
 * for itself), both fall to the unresolved round-robin assignment, which
 * hands each a different SDMA engine when more than one is available. Using
 * one GPU for both entries keeps every real write - if the refusal ever
 * regresses - inside memory that GPU already has full access to.
 *
 * No main() is defined here - these register with the rocrtst64 binary's
 * gtest main, as in the other files in this directory.
 */

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

namespace {

struct AgentSet {
  std::vector<hsa_agent_t> gpus;
  hsa_agent_t cpu = {0};
  bool found_cpu = false;
};

hsa_status_t CollectAgent(hsa_agent_t agent, void* data) {
  AgentSet* set = static_cast<AgentSet*>(data);
  hsa_device_type_t type;
  hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (err != HSA_STATUS_SUCCESS) return err;

  if (type == HSA_DEVICE_TYPE_GPU) {
    set->gpus.push_back(agent);
  } else if (type == HSA_DEVICE_TYPE_CPU && !set->found_cpu) {
    set->cpu = agent;
    set->found_cpu = true;
  }
  return HSA_STATUS_SUCCESS;
}

std::string AgentName(hsa_agent_t agent) {
  char name[64] = {0};
  hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
  return std::string(name);
}

hsa_amd_memory_pool_t FindAllocatableGlobalPool(hsa_agent_t agent, bool fine_grained) {
  struct Ctx {
    hsa_amd_memory_pool_t pool = {0};
    bool fine_grained = false;
  } ctx;
  ctx.fine_grained = fine_grained;
  hsa_amd_agent_iterate_memory_pools(
      agent,
      [](hsa_amd_memory_pool_t p, void* data) {
        Ctx* c = static_cast<Ctx*>(data);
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

        uint32_t flags = 0;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
            HSA_STATUS_SUCCESS)
          return HSA_STATUS_SUCCESS;
        const bool is_fine = (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) != 0;
        if (c->fine_grained != is_fine) return HSA_STATUS_SUCCESS;

        c->pool = p;
        return HSA_STATUS_INFO_BREAK;
      },
      &ctx);
  return ctx.pool;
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

class BatchCopyOversizedGroupRegression : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    inited_ = true;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectAgent, &agents_));
  }

  void TearDown() override {
    if (inited_) EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down());
  }

  AgentSet agents_;
  bool inited_ = false;
};

TEST_F(BatchCopyOversizedGroupRegression, SecondEngineGroupRejectedBeforeAnythingQueued) {
  ASSERT_FALSE(agents_.gpus.empty()) << "no GPU agent on this system";
  ASSERT_TRUE(agents_.found_cpu) << "no CPU agent on this system";

  hsa_agent_t gpu = agents_.gpus[0];
  uint32_t num_sdma = 0;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_agent_get_info(gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SDMA_ENG),
                               &num_sdma));
  if (num_sdma < 2) {
    std::cout << "[ SKIPPED ] fewer than 2 SDMA engines on " << AgentName(gpu) << std::endl;
    return;
  }
  // Mirror GpuAgent::PrefersSdmaBlit(): any other route executes the oversized
  // entry as a real shader copy instead of refusing it.
  const char* sdma_env = getenv("HSA_ENABLE_SDMA");
  const std::string sdma_flag = sdma_env ? sdma_env : "";
  if (sdma_flag == "0") {
    std::cout << "[ SKIPPED ] HSA_ENABLE_SDMA=0, SDMA path disabled" << std::endl;
    return;
  }
  if (sdma_flag != "1") {
    hsa_profile_t profile;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_agent_get_info(gpu, HSA_AGENT_INFO_PROFILE, &profile));
    if (profile != HSA_PROFILE_BASE) {
      std::cout << "[ SKIPPED ] " << AgentName(gpu)
                << " is a full-profile agent, its batch copies use a shader blit" << std::endl;
      return;
    }
    if (AgentName(gpu) == "gfx1013") {
      std::cout << "[ SKIPPED ] gfx1013 has no user SDMA queues, its batch copies use a shader blit"
                << std::endl;
      return;
    }
  }

  const hsa_amd_memory_pool_t host_pool = FindAllocatableGlobalPool(agents_.cpu, true);
  const hsa_amd_memory_pool_t dev_pool = FindAllocatableGlobalPool(gpu, false);
  ASSERT_NE(0u, host_pool.handle) << "no fine-grained host pool";
  ASSERT_NE(0u, dev_pool.handle) << "no allocatable device pool on " << AgentName(gpu);

  constexpr size_t kBytes = 4096;
  PoolAlloc src, dst0, dst1;
  ASSERT_EQ(HSA_STATUS_SUCCESS, src.Allocate(host_pool, kBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, dst0.Allocate(dev_pool, kBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, dst1.Allocate(dev_pool, kBytes));

  std::vector<uint8_t> pattern(kBytes), sentinel0(kBytes), sentinel1(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    pattern[i] = static_cast<uint8_t>((i * 11 + 5) & 0xFF);
    sentinel0[i] = static_cast<uint8_t>((i * 13 + 1) & 0xFF);
    sentinel1[i] = static_cast<uint8_t>((i * 17 + 2) & 0xFF);
  }
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(src.ptr, pattern.data(), kBytes));
  // Pre-seed both destinations with a known sentinel, distinct from the
  // source pattern, so a modification by an improperly-queued copy is
  // detectable.
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(dst0.ptr, sentinel0.data(), kBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(dst1.ptr, sentinel1.data(), kBytes));

  ScopedSignal completion;
  ASSERT_EQ(HSA_STATUS_SUCCESS, completion.Create(1));

  void* dst_list[2] = {dst0.ptr, dst1.ptr};
  void* src_list[2] = {src.ptr, src.ptr};
  // Both entries target the same GPU: neither has a registered engine
  // preference (a GPU is not its own peer), so ResolveFanOutEngines assigns
  // each entry an engine via unresolved round-robin, which hands out a
  // different SDMA engine per entry while more than one remains free.
  hsa_agent_t dst_agent_list[2] = {gpu, gpu};
  // Entry 0's real share fits trivially. Entry 1's size_list value is chosen
  // so its SDMA command stream (chunked at the linear-copy packet limit)
  // alone exceeds the 8 MiB per-engine ring; the actual pointer is still a
  // valid 4 KiB allocation on this GPU's own memory, since a correctly
  // refused op never dereferences past what it queues, and even a wrongly
  // queued one would only write into memory this GPU already owns.
  // The per-chunk SDMA linear-copy limit on this agent/build has been measured
  // (not assumed) at roughly 1 GiB rather than SDMA_PKT_COPY_LINEAR::kMaxSize_
  // (max_single_linear_copy_size_ can be agent-tuned above the packet-format
  // maximum). 2,000,000 chunks comfortably clears the 8 MiB ring regardless of
  // which limit actually applies, with a wide margin either way.
  constexpr size_t kHugeSize = static_cast<size_t>(2000000) << 30;
  size_t size_list[2] = {kBytes, kHugeSize};

  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = 2;
  op.completion_signal = completion.signal;
  op.src_agent = agents_.cpu;
  op.src_list = src_list;
  op.dst_list = dst_list;
  op.dst_agent_list = dst_agent_list;
  op.size_list = size_list;

  // No dependency signals, no wait condition: this call never engages the
  // per-call SDMA ring budget (the batch-copy entry point's `gated` is false).
  const hsa_status_t submit = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);

  // Give any wrongly-queued real copy time to complete before reading back.
  std::this_thread::sleep_for(std::chrono::milliseconds(500));

  EXPECT_EQ(HSA_STATUS_ERROR_OUT_OF_RESOURCES, submit)
      << "an oversized second engine group's share was not refused";
  EXPECT_EQ(1, hsa_signal_load_scacquire(completion.signal))
      << "completion signal changed even though the op was refused";

  std::vector<uint8_t> read0(kBytes, 0), read1(kBytes, 0);
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(read0.data(), dst0.ptr, kBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(read1.data(), dst1.ptr, kBytes));
  EXPECT_EQ(0, std::memcmp(read0.data(), sentinel0.data(), kBytes))
      << AgentName(gpu) << ": entry 0's destination modified by a group queued before the"
      << " oversized group was discovered - the op was not refused with nothing queued";
  EXPECT_EQ(0, std::memcmp(read1.data(), sentinel1.data(), kBytes))
      << AgentName(gpu) << ": entry 1's destination modified despite the oversized group";
}

}  // namespace
