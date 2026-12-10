/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Regression: a multi-dispatch broadcast must not pre-raise a device-memory
// completion signal via a host read-modify-write, racing a concurrent GPU
// decrement. Needs HSA_ENABLE_SDMA=0 to reach the shader-blit path.

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "common/common.h"
#include "common/copy_test_context.h"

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

uint32_t MaxBroadcastDests(hsa_agent_t agent) {
  uint32_t max_dests = 0;
  EXPECT_EQ(HSA_STATUS_SUCCESS,
            hsa_agent_get_info(
                agent,
                static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS),
                &max_dests));
  return max_dests;
}

struct PoolInfo {
  hsa_amd_memory_pool_t pool;
  uint32_t global_flags;
};

hsa_status_t CollectGlobalPools(hsa_amd_memory_pool_t pool, void* data) {
  hsa_amd_segment_t segment;
  if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
      HSA_STATUS_SUCCESS)
    return HSA_STATUS_SUCCESS;
  if (segment != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  PoolInfo pool_info = {pool, 0};
  if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS,
                                   &pool_info.global_flags) != HSA_STATUS_SUCCESS)
    return HSA_STATUS_SUCCESS;
  static_cast<std::vector<PoolInfo>*>(data)->push_back(pool_info);
  return HSA_STATUS_SUCCESS;
}

std::vector<PoolInfo> GlobalPools(hsa_agent_t agent) {
  std::vector<PoolInfo> pools;
  EXPECT_EQ(hsa_amd_agent_iterate_memory_pools(agent, CollectGlobalPools, &pools),
            HSA_STATUS_SUCCESS);
  return pools;
}

bool AllocAllowed(hsa_amd_memory_pool_t pool) {
  bool allowed = false;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allowed);
  return allowed;
}

bool SignalCapable(hsa_amd_memory_pool_t pool) {
  bool signal_capable = false;
  EXPECT_EQ(hsa_amd_memory_pool_get_info(
                pool, static_cast<hsa_amd_memory_pool_info_t>(HSA_AMD_MEMORY_POOL_INFO_SIGNAL_CAPABLE),
                &signal_capable),
            HSA_STATUS_SUCCESS);
  return signal_capable;
}

// First allocatable global pool on the agent, or a zero handle.
hsa_amd_memory_pool_t AllocatableGlobalPool(hsa_agent_t agent) {
  for (const PoolInfo& pool_info : GlobalPools(agent)) {
    if (AllocAllowed(pool_info.pool)) return pool_info.pool;
  }
  return hsa_amd_memory_pool_t{0};
}

// First signal-capable global pool on the agent, or a zero handle. On a GPU
// agent this is device memory, the completion-signal backing a batch copy
// documents using.
hsa_amd_memory_pool_t SignalCapableGlobalPool(hsa_agent_t agent) {
  for (const PoolInfo& pool_info : GlobalPools(agent)) {
    if (SignalCapable(pool_info.pool)) return pool_info.pool;
  }
  return hsa_amd_memory_pool_t{0};
}

bool SdmaDisabledByEnvironment() {
  const char* value = getenv("HSA_ENABLE_SDMA");
  return value != nullptr && value[0] == '0' && value[1] == '\0';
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

// WaitTimeoutTicks() and WaitForCompletion() (the want == 0 case) come from
// the shared copy_test_context.h helper. WaitForValue() stays local: it is
// the only file in this pair that needs a non-zero target value.
hsa_signal_value_t WaitForValue(hsa_signal_t signal, hsa_signal_value_t want,
                                uint64_t timeout_ticks) {
  uint64_t start = 0;
  const bool have_clock =
      hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &start) == HSA_STATUS_SUCCESS;
  while (true) {
    const hsa_signal_value_t value = hsa_signal_wait_scacquire(
        signal, HSA_SIGNAL_CONDITION_EQ, want, timeout_ticks, HSA_WAIT_STATE_BLOCKED);
    if (value == want) return value;
    if (!have_clock || timeout_ticks == UINT64_MAX) return value;
    uint64_t now = 0;
    if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &now) != HSA_STATUS_SUCCESS) return value;
    if (now - start >= timeout_ticks) return value;
  }
}

class BroadcastDeviceSignalRaceRegression : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectAgent, &agents_));
    ASSERT_FALSE(agents_.gpus.empty()) << "no GPU agent on this system";
  }

  void TearDown() override { EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down()); }

  AgentSet agents_;
};

TEST_F(BroadcastDeviceSignalRaceRegression, TwoOperationsShareADeviceMemorySignal) {
  // Keyed on the independent environment fact, since an SDMA broadcast packet
  // bypasses BlitKernel entirely and never exercises this path.
  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; this regression only exercises the shader-blit "
        "broadcast path, which an SDMA broadcast packet bypasses entirely. See the "
        "device_signal_race_regression_sdma_off test category, which sets this "
        "environment variable for exactly this test.");
    return;
  }

  constexpr uint32_t kSecondBroadcastDests = 1025;  // crosses the 1024 per-dispatch chunk size
  constexpr size_t kEntryBytes = 256;
  constexpr int kIterations = 20;

  int exercised = 0;

  for (hsa_agent_t gpu : agents_.gpus) {
    const uint32_t max_dests = MaxBroadcastDests(gpu);
    // A 0 ceiling on an agent whose ISA should have the shader means the
    // shader table entry broke, which must fail red, not silently skip.
    if (BroadcastCopyIndependentlySupported(gpu)) {
      ASSERT_GT(max_dests, 0u) << AgentName(gpu) << " has a built BroadcastCopy shader for its "
                               << "ISA but reports a broadcast ceiling of 0";
    }
    if (max_dests < kSecondBroadcastDests) {
      std::cout << "[   INFO   ] " << AgentName(gpu) << " reports a broadcast ceiling of "
                << max_dests << ", below " << kSecondBroadcastDests
                << "; this agent cannot drive the multi-dispatch arm and is skipped" << std::endl;
      continue;
    }

    const hsa_amd_memory_pool_t data_pool = AllocatableGlobalPool(gpu);
    ASSERT_NE(data_pool.handle, 0u) << "no allocatable global pool on " << AgentName(gpu);
    const hsa_amd_memory_pool_t signal_pool = SignalCapableGlobalPool(gpu);
    if (signal_pool.handle == 0u) {
      std::cout << "[   INFO   ] " << AgentName(gpu)
                << " has no SIGNAL_CAPABLE global pool; device-memory-backed completion "
                   "signals cannot be driven on this agent and it is skipped"
                << std::endl;
      continue;
    }

    ++exercised;

    const size_t total_dests = 2 + kSecondBroadcastDests;
    PoolAlloc src;
    ASSERT_EQ(HSA_STATUS_SUCCESS, src.Allocate(data_pool, kEntryBytes));
    std::vector<PoolAlloc> dst_storage(total_dests);
    std::vector<void*> dsts(total_dests);
    for (size_t d = 0; d < total_dests; ++d) {
      ASSERT_EQ(HSA_STATUS_SUCCESS, dst_storage[d].Allocate(data_pool, kEntryBytes));
      dsts[d] = dst_storage[d].ptr;
    }
    std::vector<uint8_t> pattern(kEntryBytes);
    for (size_t i = 0; i < kEntryBytes; ++i) pattern[i] = static_cast<uint8_t>((i * 7 + 0xA5) & 0xFF);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(src.ptr, pattern.data(), kEntryBytes));

    for (int iter = 0; iter < kIterations; ++iter) {
      // Re-zeroed every iteration, so a prior iteration's correct broadcast
      // cannot be mistaken for this one having run at all.
      for (size_t d = 0; d < total_dests; ++d) {
        ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dsts[d], 0, kEntryBytes / 4));
      }

      constexpr hsa_signal_value_t kNumOps = 2;
      hsa_signal_t shared_signal = {0};
      hsa_amd_signal_batch_t batch;
      const hsa_signal_value_t initial = kNumOps;
      ASSERT_EQ(HSA_STATUS_SUCCESS,
                hsa_amd_signal_batch_create(1, &initial, 0, nullptr, 0, signal_pool, &batch,
                                            &shared_signal))
          << AgentName(gpu) << " iteration " << iter;

      std::vector<void*> first_dsts = {dsts[0], dsts[1]};
      std::vector<hsa_agent_t> first_dst_agents(2, gpu);
      std::vector<void*> second_dsts(dsts.begin() + 2, dsts.end());
      std::vector<hsa_agent_t> second_dst_agents(kSecondBroadcastDests, gpu);

      hsa_amd_memory_copy_op_t ops[2];
      std::memset(ops, 0, sizeof(ops));
      ops[0].version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      ops[0].type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
      ops[0].num_entries = static_cast<uint16_t>(first_dsts.size());
      ops[0].completion_signal = shared_signal;
      ops[0].src = src.ptr;
      ops[0].src_agent = gpu;
      ops[0].dst_list = first_dsts.data();
      ops[0].dst_agent_list = first_dst_agents.data();
      ops[0].size = kEntryBytes;

      ops[1] = ops[0];
      ops[1].num_entries = static_cast<uint16_t>(second_dsts.size());
      ops[1].dst_list = second_dsts.data();
      ops[1].dst_agent_list = second_dst_agents.data();

      const hsa_status_t submit = hsa_amd_memory_async_batch_copy(ops, 2, 0, nullptr);
      if (submit != HSA_STATUS_SUCCESS) {
        // An earlier op in this call may already be running: leak every buffer it can write.
        src.ptr = nullptr;
        for (size_t d = 0; d < total_dests; ++d) dst_storage[d].ptr = nullptr;
        ADD_FAILURE() << AgentName(gpu) << " iteration " << iter << ": batch copy returned "
                      << submit;
        return;
      }

      const hsa_signal_value_t remaining = WaitForCompletion(shared_signal, WaitTimeoutTicks());
      if (remaining != 0) {
        // A dispatch may still be writing src/dsts: leak them rather than
        // free memory a still-running GPU write could land on.
        src.ptr = nullptr;
        for (size_t d = 0; d < total_dests; ++d) dst_storage[d].ptr = nullptr;
        ADD_FAILURE() << AgentName(gpu) << " iteration " << iter << ": shared completion signal "
                      << "left at " << remaining << " instead of 0 after both broadcasts "
                      << "completed - a non-atomic host pre-raise racing a GPU-side decrement "
                      << "would under- or over-count here";
        return;
      }

      for (size_t d = 0; d < total_dests; ++d) {
        std::vector<uint8_t> readback(kEntryBytes, 0);
        ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), dsts[d], kEntryBytes));
        EXPECT_EQ(0, std::memcmp(readback.data(), pattern.data(), kEntryBytes))
            << AgentName(gpu) << " iteration " << iter << ": destination " << d
            << " does not match the source pattern";
      }

      // The batch memory is freed only once its member and the batch are both destroyed.
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(shared_signal));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_signal_batch_destroy(batch));
    }
  }

  if (exercised == 0) {
    rocrtst::SkipCurrentTest(
        "No GPU agent qualified: every agent either reports a broadcast ceiling below "
        "the multi-dispatch threshold this regression requires, or has no SIGNAL_CAPABLE "
        "global pool. Zero agents covered is not a pass.");
  }
}

// Coverage: a scalar LINEAR fallback and a shader-fallback broadcast sharing a
// device-memory completion signal in one batch must not lose either
// decrement. Not a discriminating regression for the race itself.
TEST_F(BroadcastDeviceSignalRaceRegression, LinearAndBroadcastShareADeviceMemorySignal) {
  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; this regression only exercises the shader-blit "
        "fallback paths for both the broadcast and the linear op, which SDMA copy/broadcast "
        "packets bypass entirely.");
    return;
  }

  // kEntryBytesMin << 9 is the largest size this test submits; buffers are
  // allocated at that size up front and each iteration uses a prefix of it.
  constexpr size_t kEntryBytesMin = 256;
  constexpr size_t kEntryBytesMax = kEntryBytesMin << 9;
  constexpr int kIterations = 20;

  int exercised = 0;

  for (hsa_agent_t gpu : agents_.gpus) {
    const uint32_t max_dests = MaxBroadcastDests(gpu);
    // A 0 ceiling on an agent that should have the shader is a broken shader
    // table, not absent hardware support.
    if (BroadcastCopyIndependentlySupported(gpu)) {
      ASSERT_GT(max_dests, 0u) << AgentName(gpu) << " has a built BroadcastCopy shader for its "
                               << "ISA but reports a broadcast ceiling of 0";
    }
    if (max_dests == 0) {
      std::cout << "[   INFO   ] " << AgentName(gpu)
                << " reports a broadcast ceiling of 0; this agent does not support the "
                   "broadcast op and is skipped"
                << std::endl;
      continue;
    }

    const hsa_amd_memory_pool_t data_pool = AllocatableGlobalPool(gpu);
    ASSERT_NE(data_pool.handle, 0u) << "no allocatable global pool on " << AgentName(gpu);
    const hsa_amd_memory_pool_t signal_pool = SignalCapableGlobalPool(gpu);
    if (signal_pool.handle == 0u) {
      std::cout << "[   INFO   ] " << AgentName(gpu)
                << " has no SIGNAL_CAPABLE global pool; device-memory-backed completion "
                   "signals cannot be driven on this agent and it is skipped"
                << std::endl;
      continue;
    }

    ++exercised;

    PoolAlloc broadcast_src;
    ASSERT_EQ(HSA_STATUS_SUCCESS, broadcast_src.Allocate(data_pool, kEntryBytesMax));
    std::vector<PoolAlloc> broadcast_dst_storage(2);
    std::vector<void*> broadcast_dsts(2);
    for (size_t d = 0; d < 2; ++d) {
      ASSERT_EQ(HSA_STATUS_SUCCESS, broadcast_dst_storage[d].Allocate(data_pool, kEntryBytesMax));
      broadcast_dsts[d] = broadcast_dst_storage[d].ptr;
    }
    PoolAlloc linear_src;
    ASSERT_EQ(HSA_STATUS_SUCCESS, linear_src.Allocate(data_pool, kEntryBytesMax));
    PoolAlloc linear_dst;
    ASSERT_EQ(HSA_STATUS_SUCCESS, linear_dst.Allocate(data_pool, kEntryBytesMax));

    std::vector<uint8_t> broadcast_pattern(kEntryBytesMax);
    std::vector<uint8_t> linear_pattern(kEntryBytesMax);
    for (size_t i = 0; i < kEntryBytesMax; ++i) {
      broadcast_pattern[i] = static_cast<uint8_t>((i * 7 + 0xA5) & 0xFF);
      linear_pattern[i] = static_cast<uint8_t>((i * 11 + 0x3C) & 0xFF);
    }

    for (int iter = 0; iter < kIterations; ++iter) {
      const size_t entry_bytes = kEntryBytesMin << (iter % 10);
      ASSERT_EQ(HSA_STATUS_SUCCESS,
                hsa_memory_copy(broadcast_src.ptr, broadcast_pattern.data(), entry_bytes));
      ASSERT_EQ(HSA_STATUS_SUCCESS,
                hsa_memory_copy(linear_src.ptr, linear_pattern.data(), entry_bytes));
      for (size_t d = 0; d < 2; ++d)
        ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(broadcast_dsts[d], 0, entry_bytes / 4));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(linear_dst.ptr, 0, entry_bytes / 4));

      constexpr hsa_signal_value_t kNumOps = 2;
      hsa_signal_t shared_signal = {0};
      hsa_amd_signal_batch_t batch;
      const hsa_signal_value_t initial = kNumOps;
      ASSERT_EQ(HSA_STATUS_SUCCESS,
                hsa_amd_signal_batch_create(1, &initial, 0, nullptr, 0, signal_pool, &batch,
                                            &shared_signal))
          << AgentName(gpu) << " iteration " << iter;

      std::vector<hsa_agent_t> broadcast_dst_agents(2, gpu);

      hsa_amd_memory_copy_op_t ops[2];
      std::memset(ops, 0, sizeof(ops));
      ops[0].version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      ops[0].type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
      ops[0].num_entries = static_cast<uint16_t>(broadcast_dsts.size());
      ops[0].completion_signal = shared_signal;
      ops[0].src = broadcast_src.ptr;
      ops[0].src_agent = gpu;
      ops[0].dst_list = broadcast_dsts.data();
      ops[0].dst_agent_list = broadcast_dst_agents.data();
      ops[0].size = entry_bytes;

      ops[1].version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      ops[1].type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
      ops[1].num_entries = 0;  // scalar form
      ops[1].completion_signal = shared_signal;
      ops[1].src = linear_src.ptr;
      ops[1].src_agent = gpu;
      ops[1].dst = linear_dst.ptr;
      ops[1].dst_agent = gpu;
      ops[1].size = entry_bytes;

      const hsa_status_t submit = hsa_amd_memory_async_batch_copy(ops, 2, 0, nullptr);
      if (submit != HSA_STATUS_SUCCESS) {
        // An earlier op in this call may already be running: leak every buffer it can write.
        broadcast_src.ptr = nullptr;
        for (size_t d = 0; d < 2; ++d) broadcast_dst_storage[d].ptr = nullptr;
        linear_src.ptr = nullptr;
        linear_dst.ptr = nullptr;
        ADD_FAILURE() << AgentName(gpu) << " iteration " << iter << ": batch copy returned "
                      << submit;
        return;
      }

      const hsa_signal_value_t remaining = WaitForCompletion(shared_signal, WaitTimeoutTicks());
      if (remaining != 0) {
        // A dispatch may still be writing through these buffers: leak them
        // rather than free memory a still-running GPU write could land on.
        broadcast_src.ptr = nullptr;
        for (size_t d = 0; d < 2; ++d) broadcast_dst_storage[d].ptr = nullptr;
        linear_src.ptr = nullptr;
        linear_dst.ptr = nullptr;
        ADD_FAILURE() << AgentName(gpu) << " iteration " << iter << ": shared completion signal "
                      << "left at " << remaining << " instead of 0 after both the broadcast and "
                      << "the linear op completed - a non-atomic host release of the linear op "
                      << "racing the broadcast's GPU-side decrement would under- or over-count "
                      << "here";
        return;
      }

      for (size_t d = 0; d < 2; ++d) {
        std::vector<uint8_t> readback(entry_bytes, 0);
        ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), broadcast_dsts[d], entry_bytes));
        EXPECT_EQ(0, std::memcmp(readback.data(), broadcast_pattern.data(), entry_bytes))
            << AgentName(gpu) << " iteration " << iter << ": broadcast destination " << d
            << " does not match the source pattern";
      }
      {
        std::vector<uint8_t> readback(entry_bytes, 0);
        ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), linear_dst.ptr, entry_bytes));
        EXPECT_EQ(0, std::memcmp(readback.data(), linear_pattern.data(), entry_bytes))
            << AgentName(gpu) << " iteration " << iter << ": linear destination does not match "
            << "the source pattern";
      }

      // The batch memory is freed only once its member and the batch are both destroyed.
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(shared_signal));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_signal_batch_destroy(batch));
    }
  }

  if (exercised == 0) {
    rocrtst::SkipCurrentTest(
        "No GPU agent qualified: every agent either reports a broadcast ceiling of 0 or has no "
        "SIGNAL_CAPABLE global pool. Zero agents covered is not a pass.");
  }
}

// Regression: a reservation sized to use every queue slot could leave no room
// for the trailing barrier, so out_signal never decrements. Sweeps dispatch
// counts around the agent's own minimum-queue-size boundary.
TEST_F(BroadcastDeviceSignalRaceRegression, DestinationCountSweepNeverLosesTheTrailingBarrier) {
  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; this regression only exercises the shader-blit "
        "broadcast path's reservation accounting, which an SDMA broadcast packet bypasses "
        "entirely.");
    return;
  }

  // Destinations one shader-blit broadcast dispatch drives
  // (BlitKernel::kMaxBroadcastDstPerDispatch).
  constexpr uint32_t kDstPerDispatch = 1024;
  constexpr size_t kEntryBytes = 16;

  uint64_t ticks_per_second = 0;
  const bool have_freq = hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY,
                                              &ticks_per_second) == HSA_STATUS_SUCCESS &&
                         ticks_per_second != 0;
  const uint64_t timeout_ticks = have_freq ? ticks_per_second * 10 : UINT64_MAX;

  std::vector<uint8_t> pattern(kEntryBytes);
  for (size_t i = 0; i < kEntryBytes; ++i)
    pattern[i] = static_cast<uint8_t>((i * 7 + 0xA5) & 0xFF);

  int exercised = 0;

  for (hsa_agent_t gpu : agents_.gpus) {
    const uint32_t max_dests = MaxBroadcastDests(gpu);
    // Same independent-fact guard as TwoOperationsShareADeviceMemorySignal
    // above: a 0 ceiling on an agent that should have the shader is a broken
    // shader table, not absent hardware support.
    if (BroadcastCopyIndependentlySupported(gpu)) {
      ASSERT_GT(max_dests, 0u) << AgentName(gpu) << " has a built BroadcastCopy shader for its "
                               << "ISA but reports a broadcast ceiling of 0";
    }
    if (max_dests == 0) {
      std::cout << "[   INFO   ] " << AgentName(gpu)
                << " reports a broadcast ceiling of 0; this agent does not support the "
                   "broadcast op and is skipped"
                << std::endl;
      continue;
    }

    // The internal blit queue is created at the agent's minimum AQL queue
    // size and one reservation is bounded to half of it, so a trailer
    // accounting error shows at multiples of half the minimum queue size.
    uint32_t queue_min_size = 0;
    ASSERT_EQ(HSA_STATUS_SUCCESS,
              hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &queue_min_size));
    const uint64_t boundary = std::max<uint64_t>(1, queue_min_size / 2);
    const uint64_t dispatch_targets[] = {boundary - 1, boundary, boundary + 1, 2 * boundary - 1,
                                         2 * boundary};

    const hsa_amd_memory_pool_t data_pool = AllocatableGlobalPool(gpu);
    ASSERT_NE(data_pool.handle, 0u) << "no allocatable global pool on " << AgentName(gpu);

    for (uint64_t target : dispatch_targets) {
      if (target < 2) continue;
      const uint32_t num_dests =
          static_cast<uint32_t>(std::min<uint64_t>(target * kDstPerDispatch, max_dests));
      if ((uint64_t(num_dests) + kDstPerDispatch - 1) / kDstPerDispatch != target) {
        std::cout << "[   INFO   ] " << AgentName(gpu) << " ceiling " << max_dests
                  << " cannot reach " << target << " dispatches; skipped" << std::endl;
        continue;
      }

      ++exercised;

      const size_t block_bytes = size_t(num_dests) * kEntryBytes;
      PoolAlloc src;
      ASSERT_EQ(HSA_STATUS_SUCCESS, src.Allocate(data_pool, kEntryBytes));
      PoolAlloc dst_block;
      ASSERT_EQ(HSA_STATUS_SUCCESS, dst_block.Allocate(data_pool, block_bytes));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dst_block.ptr, 0, block_bytes / 4));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(src.ptr, pattern.data(), kEntryBytes));

      std::vector<void*> dsts(num_dests);
      for (uint32_t d = 0; d < num_dests; ++d)
        dsts[d] = static_cast<uint8_t*>(dst_block.ptr) + size_t(d) * kEntryBytes;
      std::vector<hsa_agent_t> dst_agents(num_dests, gpu);

      hsa_signal_t signal;
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

      hsa_amd_memory_copy_op_t op;
      std::memset(&op, 0, sizeof(op));
      op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
      op.num_entries = static_cast<uint16_t>(num_dests);
      op.completion_signal = signal;
      op.src = src.ptr;
      op.src_agent = gpu;
      op.dst_list = dsts.data();
      op.dst_agent_list = dst_agents.data();
      op.size = kEntryBytes;

      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr))
          << AgentName(gpu) << " num_dests=" << num_dests;

      const hsa_signal_value_t remaining = WaitForCompletion(signal, timeout_ticks);
      if (remaining != 0) {
        // Timed out: the dispatch may still be writing src/dst_block. Leak
        // them rather than free memory a still-running GPU write could land on.
        src.ptr = nullptr;
        dst_block.ptr = nullptr;
        ADD_FAILURE() << AgentName(gpu) << " num_dests=" << num_dests << " (" << target
                      << " dispatches): completion signal never reached 0 within the timeout";
        return;
      }

      std::vector<uint8_t> readback(block_bytes, 0);
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), dst_block.ptr, block_bytes));
      uint32_t mismatches = 0;
      for (uint32_t d = 0; d < num_dests; ++d) {
        if (std::memcmp(readback.data() + size_t(d) * kEntryBytes, pattern.data(), kEntryBytes) != 0)
          ++mismatches;
      }
      EXPECT_EQ(0u, mismatches) << AgentName(gpu) << " num_dests=" << num_dests
                                << ": destinations not matching the source pattern";

      hsa_signal_destroy(signal);
    }
  }

  if (exercised == 0) {
    rocrtst::SkipCurrentTest(
        "No GPU agent qualified: every agent reports a broadcast ceiling too low to reach the "
        "reservation boundary. Zero agents covered is not a pass.");
  }
}

// Gated shader-blit broadcast ops past half the blit ring must be refused, not wait inside the
// call for space their own unreleased dependency barriers hold. A watchdog releases the
// dependency if the call blocks, so a broken build fails instead of hanging the box.
TEST_F(BroadcastDeviceSignalRaceRegression, GatedOpsPastOneReservationAreRefusedNotWaitedOn) {
  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; an SDMA broadcast packet bypasses the shader-blit queue. "
        "See the device_signal_race_regression_sdma_off test category.");
    return;
  }
  hsa_agent_t gpu = {0};
  for (hsa_agent_t agent : agents_.gpus) {
    if (BroadcastCopyIndependentlySupported(agent)) {
      gpu = agent;
      break;
    }
  }
  if (gpu.handle == 0) {
    rocrtst::SkipCurrentTest("No GPU agent has a broadcast shader built for its ISA.");
    return;
  }

  // A batch reserves every gated op's packets on a queue as one block; past half the minimum-size
  // ring the whole call is refused. Each op here is one dependency barrier plus one dispatch.
  uint32_t queue_min_size = 0;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &queue_min_size));
  ASSERT_GE(queue_min_size, 4u);
  constexpr uint32_t kPacketsPerOp = 2;
  // Twice the whole ring's worth of ops: enough to exceed the per-call reservation cap (half the
  // ring) and, without the fail-fast bound, enough that the call could not otherwise return.
  const uint32_t num_ops = queue_min_size;

  const hsa_amd_memory_pool_t data_pool = AllocatableGlobalPool(gpu);
  ASSERT_NE(data_pool.handle, 0u) << "no allocatable global pool on " << AgentName(gpu);
  constexpr size_t kEntryBytes = 256;
  const size_t block_bytes = kEntryBytes * num_ops;
  PoolAlloc src;
  PoolAlloc dst_block;
  ASSERT_EQ(HSA_STATUS_SUCCESS, src.Allocate(data_pool, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, dst_block.Allocate(data_pool, block_bytes));
  std::vector<uint8_t> pattern(kEntryBytes, 0xA5);
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(src.ptr, pattern.data(), kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dst_block.ptr, 0, block_bytes / 4));

  hsa_signal_t dep = {0};
  hsa_signal_t done = {0};
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &dep));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(num_ops, 0, nullptr, &done));

  std::vector<void*> dsts(num_ops);
  std::vector<hsa_agent_t> dst_agents(num_ops, gpu);
  std::vector<hsa_amd_memory_copy_op_t> ops(num_ops);
  for (uint32_t i = 0; i < num_ops; ++i) {
    dsts[i] = static_cast<uint8_t*>(dst_block.ptr) + size_t(i) * kEntryBytes;
    hsa_amd_memory_copy_op_t& op = ops[i];
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
    op.num_entries = 1;
    op.completion_signal = done;
    op.src = src.ptr;
    op.src_agent = gpu;
    op.dst_list = &dsts[i];
    op.dst_agent_list = &dst_agents[i];
    op.size = kEntryBytes;
  }

  std::atomic<bool> returned{false};
  std::atomic<bool> watchdog_fired{false};
  std::thread watchdog([&]() {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!returned.load() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (!returned.load()) {
      watchdog_fired.store(true);
      hsa_signal_store_screlease(dep, 0);
    }
  });

  const hsa_status_t status = hsa_amd_memory_async_batch_copy(ops.data(), num_ops, 1, &dep);
  returned.store(true);
  watchdog.join();
  hsa_signal_store_screlease(dep, 0);

  EXPECT_FALSE(watchdog_fired.load())
      << "the call blocked on queue space held by its own dependency barriers";
  EXPECT_EQ(HSA_STATUS_ERROR_OUT_OF_RESOURCES, status);

  // The whole call is refused before any op is admitted: done (initialised to num_ops) is never
  // decremented and every destination stays at its fill pattern.
  const hsa_signal_value_t want = hsa_signal_value_t(num_ops);
  const hsa_signal_value_t left = WaitForValue(done, want, WaitTimeoutTicks());
  if (left != want) {
    // A dispatch may still be writing these buffers: leak them rather than free under it.
    src.ptr = nullptr;
    dst_block.ptr = nullptr;
    ADD_FAILURE() << "completion signal left at " << left << ", expected " << want
                  << " (no op should have been admitted)";
    return;
  }

  if (status == HSA_STATUS_ERROR_OUT_OF_RESOURCES) {
    std::vector<uint8_t> readback(block_bytes, 0xFF);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), dst_block.ptr, block_bytes));
    for (uint32_t i = 0; i < num_ops; ++i) {
      EXPECT_EQ(0x00, readback[size_t(i) * kEntryBytes]) << "op " << i << " ran, but the call "
                                                             "was refused before any op admitted";
    }
  }

  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(dep));
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(done));
}

// A broadcast with a dependency signal must take the gated shader-blit admission path and,
// fitting one reservation, succeed rather than be refused with INVALID_ARGUMENT.
TEST_F(BroadcastDeviceSignalRaceRegression, GatedBroadcastFitsOneReservation) {
  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; an SDMA broadcast packet bypasses the shader-blit queue. "
        "See the device_signal_race_regression_sdma_off test category.");
    return;
  }
  hsa_agent_t gpu = {0};
  for (hsa_agent_t agent : agents_.gpus) {
    if (BroadcastCopyIndependentlySupported(agent)) {
      gpu = agent;
      break;
    }
  }
  if (gpu.handle == 0) {
    rocrtst::SkipCurrentTest("No GPU agent has a broadcast shader built for its ISA.");
    return;
  }

  const hsa_amd_memory_pool_t data_pool = AllocatableGlobalPool(gpu);
  ASSERT_NE(data_pool.handle, 0u) << "no allocatable global pool on " << AgentName(gpu);
  constexpr size_t kEntryBytes = 256;
  constexpr uint32_t kNumDestinations = 2;
  PoolAlloc src;
  PoolAlloc dsts[kNumDestinations];
  ASSERT_EQ(HSA_STATUS_SUCCESS, src.Allocate(data_pool, kEntryBytes));
  for (PoolAlloc& dst : dsts) ASSERT_EQ(HSA_STATUS_SUCCESS, dst.Allocate(data_pool, kEntryBytes));
  std::vector<uint8_t> pattern(kEntryBytes, 0x5A);
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(src.ptr, pattern.data(), kEntryBytes));
  for (PoolAlloc& dst : dsts)
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_fill(dst.ptr, 0, kEntryBytes / 4));

  // Already satisfied before the call is submitted: this test is about admission, not ordering.
  hsa_signal_t dep = {0};
  hsa_signal_t done = {0};
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(0, 0, nullptr, &dep));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &done));

  void* dst_list[kNumDestinations] = {dsts[0].ptr, dsts[1].ptr};
  hsa_agent_t dst_agents[kNumDestinations] = {gpu, gpu};
  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
  op.num_entries = kNumDestinations;
  op.completion_signal = done;
  op.src = src.ptr;
  op.src_agent = gpu;
  op.dst_list = dst_list;
  op.dst_agent_list = dst_agents;
  op.size = kEntryBytes;

  const hsa_status_t status = hsa_amd_memory_async_batch_copy(&op, 1, 1, &dep);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status)
      << "a gated broadcast that fits one reservation must be admitted, not rejected as if the "
         "shader-blit path had no plan step for it";

  ASSERT_EQ(hsa_signal_value_t(0), WaitForValue(done, 0, WaitTimeoutTicks()));
  for (uint32_t d = 0; d < kNumDestinations; ++d) {
    std::vector<uint8_t> readback(kEntryBytes);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), dsts[d].ptr, kEntryBytes));
    EXPECT_EQ(0, std::memcmp(readback.data(), pattern.data(), kEntryBytes))
        << "destination " << d << " did not receive the broadcast";
  }

  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(dep));
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(done));
}

// A multi-dispatch broadcast completes via a trailing barrier, so profiling
// must report HSA_STATUS_ERROR rather than a window timing the barrier itself.
TEST_F(BroadcastDeviceSignalRaceRegression, MultiDispatchProfilingReportsNoWindow) {
  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; this regression only exercises the shader-blit "
        "broadcast path, which an SDMA broadcast packet bypasses entirely.");
    return;
  }

  constexpr uint32_t kMultiDispatchDests = 1025;  // crosses the 1024 per-dispatch chunk size
  constexpr size_t kEntryBytes = 256;
  int exercised = 0;

  for (hsa_agent_t gpu : agents_.gpus) {
    const uint32_t max_dests = MaxBroadcastDests(gpu);
    if (max_dests < kMultiDispatchDests) {
      std::cout << "[   INFO   ] " << AgentName(gpu) << " reports a broadcast ceiling of "
                << max_dests << ", below " << kMultiDispatchDests
                << "; this agent cannot drive the multi-dispatch arm and is skipped" << std::endl;
      continue;
    }

    const hsa_amd_memory_pool_t data_pool = AllocatableGlobalPool(gpu);
    ASSERT_NE(data_pool.handle, 0u) << "no allocatable global pool on " << AgentName(gpu);

    ++exercised;

    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(true));

    // single_dispatch selects between a 2-destination broadcast and a
    // kMultiDispatchDests one, which forces the trailing-barrier path.
    auto timed_broadcast = [&](uint32_t num_dests, bool single_dispatch) {
      PoolAlloc src;
      ASSERT_EQ(HSA_STATUS_SUCCESS, src.Allocate(data_pool, kEntryBytes));
      std::vector<PoolAlloc> dst_storage(num_dests);
      std::vector<void*> dsts(num_dests);
      std::vector<hsa_agent_t> dst_agents(num_dests, gpu);
      for (uint32_t d = 0; d < num_dests; ++d) {
        ASSERT_EQ(HSA_STATUS_SUCCESS, dst_storage[d].Allocate(data_pool, kEntryBytes));
        dsts[d] = dst_storage[d].ptr;
      }

      hsa_signal_t signal;
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

      hsa_amd_memory_copy_op_t op;
      std::memset(&op, 0, sizeof(op));
      op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
      op.num_entries = static_cast<uint16_t>(num_dests);
      op.completion_signal = signal;
      op.src = src.ptr;
      op.src_agent = gpu;
      op.dst_list = dsts.data();
      op.dst_agent_list = dst_agents.data();
      op.size = kEntryBytes;

      const hsa_status_t submit_status = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);
      ASSERT_EQ(HSA_STATUS_SUCCESS, submit_status);
      if (submit_status != HSA_STATUS_SUCCESS) {
        hsa_signal_destroy(signal);
        return;
      }
      const hsa_signal_value_t remaining = WaitForCompletion(signal, WaitTimeoutTicks());
      EXPECT_EQ(0, remaining) << AgentName(gpu) << ": broadcast did not complete within the timeout";
      if (remaining != 0) {
        // Timed out: the dispatch may still be writing src/dst_storage. Leak
        // them rather than free memory a still-running GPU write could land on.
        src.ptr = nullptr;
        for (uint32_t d = 0; d < num_dests; ++d) dst_storage[d].ptr = nullptr;
        return;
      }

      hsa_amd_profiling_async_copy_time_t time = {0, 0};
      const hsa_status_t time_status = hsa_amd_profiling_get_async_copy_time(signal, &time);
      if (single_dispatch) {
        EXPECT_EQ(HSA_STATUS_SUCCESS, time_status)
            << AgentName(gpu) << ": single-dispatch broadcast must report a real profiling window";
        EXPECT_NE(0u, time.start) << AgentName(gpu) << ": profiling window start was never populated";
        EXPECT_GT(time.end, time.start) << AgentName(gpu) << ": profiling window did not advance";
      } else {
        EXPECT_EQ(HSA_STATUS_ERROR, time_status)
            << AgentName(gpu) << ": multi-dispatch broadcast must not report a profiling window - "
               "the only signal it carries belongs to the trailing barrier, not the copy";
      }

      hsa_signal_destroy(signal);
    };

    timed_broadcast(2, /*single_dispatch=*/true);
    timed_broadcast(kMultiDispatchDests, /*single_dispatch=*/false);

    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(false));
  }

  if (exercised == 0) {
    rocrtst::SkipCurrentTest(
        "No GPU agent qualified: every agent reports a broadcast ceiling below the "
        "multi-dispatch threshold this regression requires. Zero agents covered is not a "
        "pass.");
  }
}

// A reused signal handle must not still report an earlier, unrelated
// broadcast's profiling window.
TEST_F(BroadcastDeviceSignalRaceRegression, ReusedSignalDoesNotLeakAPriorProfilingWindow) {
  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; this regression only exercises the shader-blit "
        "broadcast path, which an SDMA broadcast packet bypasses entirely.");
    return;
  }

  constexpr uint32_t kMultiDispatchDests = 1025;  // crosses the 1024 per-dispatch chunk size
  constexpr size_t kEntryBytes = 256;
  int exercised = 0;

  for (hsa_agent_t gpu : agents_.gpus) {
    const uint32_t max_dests = MaxBroadcastDests(gpu);
    if (max_dests < kMultiDispatchDests) {
      std::cout << "[   INFO   ] " << AgentName(gpu) << " reports a broadcast ceiling of "
                << max_dests << ", below " << kMultiDispatchDests
                << "; this agent cannot drive the multi-dispatch arm and is skipped" << std::endl;
      continue;
    }

    const hsa_amd_memory_pool_t data_pool = AllocatableGlobalPool(gpu);
    ASSERT_NE(data_pool.handle, 0u) << "no allocatable global pool on " << AgentName(gpu);

    ++exercised;

    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(true));

    auto submit_broadcast = [&](hsa_signal_t signal, uint32_t num_dests) -> hsa_status_t {
      PoolAlloc src;
      EXPECT_EQ(HSA_STATUS_SUCCESS, src.Allocate(data_pool, kEntryBytes));
      std::vector<PoolAlloc> dst_storage(num_dests);
      std::vector<void*> dsts(num_dests);
      std::vector<hsa_agent_t> dst_agents(num_dests, gpu);
      for (uint32_t d = 0; d < num_dests; ++d) {
        EXPECT_EQ(HSA_STATUS_SUCCESS, dst_storage[d].Allocate(data_pool, kEntryBytes));
        dsts[d] = dst_storage[d].ptr;
      }

      hsa_amd_memory_copy_op_t op;
      std::memset(&op, 0, sizeof(op));
      op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
      op.num_entries = static_cast<uint16_t>(num_dests);
      op.completion_signal = signal;
      op.src = src.ptr;
      op.src_agent = gpu;
      op.dst_list = dsts.data();
      op.dst_agent_list = dst_agents.data();
      op.size = kEntryBytes;

      const hsa_status_t submit_status = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);
      if (submit_status != HSA_STATUS_SUCCESS) return submit_status;
      const hsa_signal_value_t remaining = WaitForCompletion(signal, WaitTimeoutTicks());
      EXPECT_EQ(0, remaining) << AgentName(gpu) << ": broadcast did not complete within the timeout";
      if (remaining != 0) {
        // Timed out: the dispatch may still be writing src/dst_storage. Leak
        // them rather than free memory a still-running GPU write could land on.
        src.ptr = nullptr;
        for (uint32_t d = 0; d < num_dests; ++d) dst_storage[d].ptr = nullptr;
        return HSA_STATUS_ERROR;
      }
      return HSA_STATUS_SUCCESS;
    };

    hsa_signal_t signal;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

    // First: a true single-dispatch broadcast on this handle, profiled successfully.
    ASSERT_EQ(HSA_STATUS_SUCCESS, submit_broadcast(signal, 2));
    hsa_amd_profiling_async_copy_time_t time = {0, 0};
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_get_async_copy_time(signal, &time))
        << AgentName(gpu) << ": the first, true single-dispatch broadcast on this handle "
           "must report a window";

    // Reset the same handle for reuse by a multi-dispatch broadcast.
    hsa_signal_store_relaxed(signal, 1);
    ASSERT_EQ(HSA_STATUS_SUCCESS, submit_broadcast(signal, kMultiDispatchDests));
    time = {0, 0};
    EXPECT_EQ(HSA_STATUS_ERROR, hsa_amd_profiling_get_async_copy_time(signal, &time))
        << AgentName(gpu) << ": a multi-dispatch broadcast on a reused handle must not report "
           "the earlier, unrelated single-dispatch broadcast's profiling window";

    hsa_signal_destroy(signal);
    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(false));
  }

  if (exercised == 0) {
    rocrtst::SkipCurrentTest(
        "No GPU agent qualified: every agent reports a broadcast ceiling below the "
        "multi-dispatch threshold this regression requires. Zero agents covered is not a "
        "pass.");
  }
}

}  // namespace
