/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Multi-GPU fan-out coverage: a multi-entry hsa_amd_memory_async_batch_copy
 * LINEAR op whose dst_agent_list names every visible GPU (every buffer is host
 * memory) can fan out across more than one SDMA engine group
 * (GpuAgent::DmaCopyFanOutOp), and all groups rendezvous on one completion
 * signal. The test checks that the op completes with the source bytes at
 * every destination, with no crash and no hang.
 *
 * It is not a regression test for the platform-atomic choice in that
 * function: every SDMA engine of one GPU agent takes its 64-bit atomic support
 * from the same GPU-to-nearest-CPU link, so the engines of one fan-out never
 * differ and no topology turns this test red on code that reads the
 * coordinator engine alone.
 *
 * Skips are keyed only on facts independent of the op under test: fewer than
 * two GPU agents, a copy agent with no SDMA engines, or HSA_ENABLE_SDMA=0
 * (the op would then run on the shader blit and never reach the fan-out).
 */

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"

namespace {

constexpr size_t kCopyBytes = 4 * 1024;
constexpr uint64_t kWaitTimeoutSeconds = 30;

hsa_status_t CollectGpus(hsa_agent_t agent, void* data) {
  auto* gpus = static_cast<std::vector<hsa_agent_t>*>(data);
  hsa_device_type_t type;
  hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (type == HSA_DEVICE_TYPE_GPU) gpus->push_back(agent);
  return HSA_STATUS_SUCCESS;
}

hsa_status_t CollectCpu(hsa_agent_t agent, void* data) {
  auto* cpu = static_cast<hsa_agent_t*>(data);
  hsa_device_type_t type;
  hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (type == HSA_DEVICE_TYPE_CPU && cpu->handle == 0) *cpu = agent;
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

uint64_t WaitTimeoutTicks() {
  uint64_t ticks_per_second = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second) !=
          HSA_STATUS_SUCCESS ||
      ticks_per_second == 0)
    return UINT64_MAX;
  return ticks_per_second * kWaitTimeoutSeconds;
}

class FanOutSharedSignal : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectGpus, &gpus_));
    cpu_.handle = 0;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectCpu, &cpu_));
    ASSERT_NE(0u, cpu_.handle) << "no CPU agent on this system";
  }

  void TearDown() override { EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down()); }

  std::vector<hsa_agent_t> gpus_;
  hsa_agent_t cpu_ = {0};
};

// A multi-entry LINEAR batch copy to every available GPU shares one
// completion signal across whatever engine groups the fan-out resolves.
// Must complete correctly with no crash and no hang.
TEST_F(FanOutSharedSignal, MultiGpuFanOutSharedSignalCompletes) {
  // Independent topology fact, not an outcome of the op under test: fan-out
  // across more than one engine group needs more than one GPU destination.
  if (gpus_.size() < 2) {
    std::cout << "[ SKIPPED ] fewer than two GPU agents visible; no multi-engine fan-out "
                 "possible on this topology."
              << std::endl;
    return;
  }

  // The copy agent of a CPU-source op is its first destination GPU.
  uint32_t num_sdma = 0;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_agent_get_info(gpus_[0],
                               static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SDMA_ENG),
                               &num_sdma));
  if (num_sdma == 0) {
    // The vendored gtest predates GTEST_SKIP(); emit the grep-able marker instead.
    std::cout << "[ SKIPPED ] GPU reports no SDMA engines." << std::endl;
    return;
  }
  const char* sdma_env = getenv("HSA_ENABLE_SDMA");
  if (sdma_env != nullptr && sdma_env[0] == '0') {
    std::cout << "[ SKIPPED ] HSA_ENABLE_SDMA=0; SDMA path disabled." << std::endl;
    return;
  }

  const hsa_amd_memory_pool_t host_pool = FindFinePool(cpu_);
  ASSERT_NE(0u, host_pool.handle) << "no fine-grained host pool";

  const size_t num_entries = gpus_.size();
  std::vector<void*> srcs(num_entries);
  std::vector<void*> dsts(num_entries);
  std::vector<hsa_agent_t> dst_agents(num_entries);
  std::vector<size_t> sizes(num_entries, kCopyBytes);
  std::vector<uint8_t> pattern(kCopyBytes);
  for (size_t i = 0; i < kCopyBytes; ++i) pattern[i] = static_cast<uint8_t>(i & 0xFF);

  for (size_t e = 0; e < num_entries; ++e) {
    ASSERT_EQ(HSA_STATUS_SUCCESS,
              hsa_amd_memory_pool_allocate(host_pool, kCopyBytes, 0, &srcs[e]));
    ASSERT_EQ(HSA_STATUS_SUCCESS,
              hsa_amd_memory_pool_allocate(host_pool, kCopyBytes, 0, &dsts[e]));
    std::memcpy(srcs[e], pattern.data(), kCopyBytes);
    std::memset(dsts[e], 0, kCopyBytes);
    dst_agents[e] = gpus_[e];

    // The copy agent is gpus_[0]; it must reach every buffer, not only its own.
    std::vector<hsa_agent_t> access = {cpu_, gpus_[e]};
    if (e != 0) access.push_back(gpus_[0]);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(static_cast<uint32_t>(access.size()),
                                                              access.data(), nullptr, srcs[e]));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(static_cast<uint32_t>(access.size()),
                                                              access.data(), nullptr, dsts[e]));
  }

  hsa_signal_t completion;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &completion));

  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = static_cast<uint16_t>(num_entries);
  op.completion_signal = completion;
  op.src_list = srcs.data();
  op.src_agent = cpu_;
  op.dst_list = dsts.data();
  op.dst_agent_list = dst_agents.data();
  op.size_list = sizes.data();

  const hsa_status_t status = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status);

  const hsa_signal_value_t remaining = hsa_signal_wait_scacquire(
      completion, HSA_SIGNAL_CONDITION_EQ, 0, WaitTimeoutTicks(), HSA_WAIT_STATE_BLOCKED);
  ASSERT_EQ(0, remaining) << "multi-GPU fan-out batch copy did not complete within the timeout "
                             "(stranded or corrupted shared rendezvous signal)";

  for (size_t e = 0; e < num_entries; ++e) {
    EXPECT_EQ(0, std::memcmp(dsts[e], pattern.data(), kCopyBytes))
        << "destination " << e << " does not hold the source bytes";
  }

  hsa_signal_destroy(completion);
  for (size_t e = 0; e < num_entries; ++e) {
    hsa_amd_memory_pool_free(dsts[e]);
    hsa_amd_memory_pool_free(srcs[e]);
  }
}

}  // namespace
