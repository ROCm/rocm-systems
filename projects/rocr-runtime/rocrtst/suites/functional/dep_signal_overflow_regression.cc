/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Regression test: an SDMA async or batch copy with more than HSA_MAX_DEP_SIGNALS
 * dependency signals must not overflow the dependency cache and must honour every one.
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

constexpr uint32_t kNumDepSignals = 8;   // > HSA_MAX_DEP_SIGNALS (5)
constexpr uint32_t kNumPendingDeps = 3;  // indices 5-7, all past HSA_MAX_DEP_SIGNALS
constexpr uint32_t kFirstPendingDep = kNumDepSignals - kNumPendingDeps;
constexpr size_t kCopyBytes = 4096;
constexpr auto kReleaseDelay = std::chrono::milliseconds(200);

// Joins its thread in the destructor, so a failing ASSERT that returns early
// from the test body still joins instead of calling std::terminate.
class JoiningThread {
 public:
  explicit JoiningThread(std::thread t) : thread_(std::move(t)) {}
  ~JoiningThread() {
    if (thread_.joinable()) thread_.join();
  }
  void join() {
    if (thread_.joinable()) thread_.join();
  }
  JoiningThread(const JoiningThread&) = delete;
  JoiningThread& operator=(const JoiningThread&) = delete;

 private:
  std::thread thread_;
};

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

// hsa_amd_agent_iterate_memory_pools takes a plain function pointer, so the
// fine/coarse choice cannot ride in a capture. Two trampolines instead.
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
  constexpr uint64_t kSeconds = 30;
  return ticks_per_second * kSeconds;
}

uint64_t NowTicks() {
  uint64_t now = 0;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &now);
  return now;
}

class DepSignalOverflowRegression : public ::testing::Test {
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

// More than HSA_MAX_DEP_SIGNALS dependencies must not overflow the SDMA
// dependency cache, and every dependency must still be honoured.
TEST_F(DepSignalOverflowRegression, EightDependenciesCompleteCorrectly) {
  uint32_t num_sdma = 0;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_agent_get_info(gpu_,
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

  // Create the host-to-device blit before timing starts: it is built lazily on first use, and
  // that can take longer than kReleaseDelay, letting the releaser clear deps 5-7 before the
  // dependent copy below reads them.
  hsa_signal_t warm_signal;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &warm_signal));
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_amd_memory_async_copy(dst, gpu_, src, cpu_, kCopyBytes, 0, nullptr, warm_signal));
  ASSERT_EQ(0, hsa_signal_wait_scacquire(warm_signal, HSA_SIGNAL_CONDITION_EQ, 0,
                                        WaitTimeoutTicks(), HSA_WAIT_STATE_BLOCKED))
      << "H2D blit warm-up copy did not complete within the timeout";
  hsa_signal_destroy(warm_signal);

  // The warm-up already wrote the pattern into dst; zero it again so the
  // final memcmp still proves the dependent copy below did the real write.
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dst, 0, kCopyBytes / sizeof(uint32_t)));

  // Indices inside HSA_MAX_DEP_SIGNALS start satisfied; the last kNumPendingDeps
  // (all past the limit) start non-zero and are released after kReleaseDelay.
  std::vector<hsa_signal_t> deps(kNumDepSignals);
  for (uint32_t i = 0; i < kNumDepSignals; ++i) {
    const hsa_signal_value_t initial = (i >= kFirstPendingDep) ? 1 : 0;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(initial, 0, nullptr, &deps[i]));
  }

  hsa_signal_t completion;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &completion));

  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.completion_signal = completion;
  op.src = src;
  op.src_agent = cpu_;
  op.dst = dst;
  op.dst_agent = gpu_;
  op.size = kCopyBytes;

  const uint64_t submit_time = NowTicks();

  // Started before the submit: when the host-to-device blit is not SDMA, the submit waits on
  // every dependency synchronously, so a releaser started after it returns would never run.
  JoiningThread releaser(std::thread([&] {
    std::this_thread::sleep_for(kReleaseDelay);
    for (uint32_t i = kFirstPendingDep; i < kNumDepSignals; ++i) {
      hsa_signal_subtract_screlease(deps[i], 1);
    }
  }));

  const hsa_status_t submit =
      hsa_amd_memory_async_batch_copy(&op, 1, kNumDepSignals, deps.data());
  ASSERT_EQ(HSA_STATUS_SUCCESS, submit) << "batch copy with " << kNumDepSignals
                                        << " dependency signals was rejected";

  const hsa_signal_value_t remaining = hsa_signal_wait_scacquire(
      completion, HSA_SIGNAL_CONDITION_EQ, 0, WaitTimeoutTicks(), HSA_WAIT_STATE_BLOCKED);
  const uint64_t complete_time = NowTicks();
  // Join before any signal is destroyed; the releaser may still be inside SubRelease.
  releaser.join();

  ASSERT_EQ(0, remaining) << "copy did not complete within the timeout";

  uint64_t ticks_per_second = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second) ==
          HSA_STATUS_SUCCESS &&
      ticks_per_second != 0 && complete_time >= submit_time) {
    const double elapsed_ms =
        1000.0 * static_cast<double>(complete_time - submit_time) / ticks_per_second;
    EXPECT_GE(elapsed_ms, kReleaseDelay.count())
        << "copy completed before its host-released dependencies were cleared;"
        << " the dependency wait is not being honoured";
  }

  // dst is device memory; read it back through the HSA copy API rather than
  // a host memcpy, which is not valid on a coarse-grained pool allocation.
  std::vector<uint8_t> readback(kCopyBytes, 0);
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), dst, kCopyBytes));
  EXPECT_EQ(0, std::memcmp(readback.data(), pattern.data(), kCopyBytes))
      << "destination does not hold the source bytes";

  hsa_signal_destroy(completion);
  for (hsa_signal_t sig : deps) hsa_signal_destroy(sig);
  hsa_amd_memory_pool_free(dst);
  hsa_amd_memory_pool_free(src);
}

}  // namespace
