/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Regression: a multi-dispatch swap must not pre-raise a device-memory
// completion signal via a host read-modify-write, racing a concurrent GPU
// decrement. Needs HSA_ENABLE_SDMA=0 to reach the shader-blit path; SKIPs otherwise.

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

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

bool SignalCapable(hsa_amd_memory_pool_t pool) {
  bool signal_capable = false;
  EXPECT_EQ(hsa_amd_memory_pool_get_info(
                pool, static_cast<hsa_amd_memory_pool_info_t>(HSA_AMD_MEMORY_POOL_INFO_SIGNAL_CAPABLE),
                &signal_capable),
            HSA_STATUS_SUCCESS);
  return signal_capable;
}

// First signal-capable global pool on the agent, or a zero handle.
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

// System-memory buffer reachable from both agents, so a cross-agent test can
// hand the same pointer to either side of an op depending on which agent
// carries it that iteration. Returns nullptr on allocation failure.
void* AllocateBufferAccessibleToBoth(hsa_amd_memory_pool_t cpu_pool, hsa_agent_t agent_a,
                                     hsa_agent_t agent_b, size_t size) {
  void* ptr = nullptr;
  if (hsa_amd_memory_pool_allocate(cpu_pool, size, 0, &ptr) != HSA_STATUS_SUCCESS) {
    return nullptr;
  }
  hsa_agent_t agents[2] = {agent_a, agent_b};
  if (hsa_amd_agents_allow_access(2, agents, nullptr, ptr) != HSA_STATUS_SUCCESS) {
    hsa_amd_memory_pool_free(ptr);
    return nullptr;
  }
  return ptr;
}

class SwapDeviceSignalRaceRegression : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_TRUE(ctx_.HasGPUAgent()) << "No GPU agent found";
    ctx_.SelectGPUAgentIf(AgentHasNativeSwap);
    ASSERT_TRUE(ctx_.HasGPUAgent()) << "No GPU agent with a usable pool found";
  }

  HsaTestContext ctx_;
};

TEST_F(SwapDeviceSignalRaceRegression, TwoEntryMultiSwapSharesADeviceMemorySignal) {
  if (!SwapCopyIndependentlySupported(ctx_.gpu_agent)) {
    rocrtst::SkipCurrentTest(
        "This agent's ISA family has no SwapCopy shader and its DMA engine has no "
        "swap packet: absent hardware/build support, not an operational failure.");
    return;
  }

  // An SDMA swap packet bypasses BlitKernel entirely, so this is keyed on
  // the independent environment fact rather than the operation's outcome.
  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; this regression only exercises the shader-blit swap "
        "path, which an SDMA swap packet bypasses entirely. See the "
        "device_signal_race_regression_sdma_off test category, which sets this "
        "environment variable for exactly this test.");
    return;
  }

  const hsa_amd_memory_pool_t signal_pool = SignalCapableGlobalPool(ctx_.gpu_agent);
  if (signal_pool.handle == 0u) {
    rocrtst::SkipCurrentTest(
        "This agent has no SIGNAL_CAPABLE global pool; device-memory-backed completion "
        "signals cannot be driven on it.");
    return;
  }

  constexpr size_t kEntryBytes = 4096;
  constexpr int kIterations = 20;

  // Two independent ops, each a two-entry multi-swap (one internal dispatch
  // counter apiece), each pair of buffers kept separate so the two ops cannot
  // mask each other's data-correctness failures.
  void* op1_a0 = ctx_.AllocateGPUBuffer(kEntryBytes);
  void* op1_b0 = ctx_.AllocateGPUBuffer(kEntryBytes);
  void* op1_a1 = ctx_.AllocateGPUBuffer(kEntryBytes);
  void* op1_b1 = ctx_.AllocateGPUBuffer(kEntryBytes);
  void* op2_a0 = ctx_.AllocateGPUBuffer(kEntryBytes);
  void* op2_b0 = ctx_.AllocateGPUBuffer(kEntryBytes);
  void* op2_a1 = ctx_.AllocateGPUBuffer(kEntryBytes);
  void* op2_b1 = ctx_.AllocateGPUBuffer(kEntryBytes);
  ASSERT_NE(nullptr, op1_a0);
  ASSERT_NE(nullptr, op1_b0);
  ASSERT_NE(nullptr, op1_a1);
  ASSERT_NE(nullptr, op1_b1);
  ASSERT_NE(nullptr, op2_a0);
  ASSERT_NE(nullptr, op2_b0);
  ASSERT_NE(nullptr, op2_a1);
  ASSERT_NE(nullptr, op2_b1);

  std::vector<uint8_t> pattern_a(kEntryBytes);
  std::vector<uint8_t> pattern_b(kEntryBytes);
  for (size_t i = 0; i < kEntryBytes; ++i) {
    pattern_a[i] = static_cast<uint8_t>((i * 7 + 0xAA) & 0xFF);
    pattern_b[i] = static_cast<uint8_t>((i * 13 + 0x55) & 0xFF);
  }

  // Set on a timeout and never cleared, to avoid a use-after-free on a
  // buffer a still-pending dispatch might be writing.
  bool leak_buffers = false;

  for (int iter = 0; iter < kIterations; ++iter) {
    std::memcpy(op1_a0, pattern_a.data(), kEntryBytes);
    std::memcpy(op1_b0, pattern_b.data(), kEntryBytes);
    std::memcpy(op1_a1, pattern_a.data(), kEntryBytes);
    std::memcpy(op1_b1, pattern_b.data(), kEntryBytes);
    std::memcpy(op2_a0, pattern_a.data(), kEntryBytes);
    std::memcpy(op2_b0, pattern_b.data(), kEntryBytes);
    std::memcpy(op2_a1, pattern_a.data(), kEntryBytes);
    std::memcpy(op2_b1, pattern_b.data(), kEntryBytes);

    // One shared device-memory signal, initialised to 2: one unit per op.
    hsa_signal_t shared_signal = {0};
    hsa_amd_signal_batch_t batch;
    const hsa_signal_value_t initial = 2;  // one unit per op, two ops
    ASSERT_EQ(HSA_STATUS_SUCCESS,
              hsa_amd_signal_batch_create(1, &initial, 0, nullptr, 0, signal_pool, &batch,
                                          &shared_signal))
        << "iteration " << iter;

    void* op1_src_list[2] = {op1_a0, op1_a1};
    void* op1_dst_list[2] = {op1_b0, op1_b1};
    void* op2_src_list[2] = {op2_a0, op2_a1};
    void* op2_dst_list[2] = {op2_b0, op2_b1};
    hsa_agent_t dst_agents[2] = {ctx_.gpu_agent, ctx_.gpu_agent};
    size_t size_list[2] = {kEntryBytes, kEntryBytes};

    hsa_amd_memory_copy_op_t op1;
    std::memset(&op1, 0, sizeof(op1));
    op1.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op1.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
    op1.num_entries = 2;
    op1.completion_signal = shared_signal;
    op1.src_list = op1_src_list;
    op1.src_agent = ctx_.gpu_agent;
    op1.dst_list = op1_dst_list;
    op1.dst_agent_list = dst_agents;
    op1.size_list = size_list;

    hsa_amd_memory_copy_op_t op2 = op1;
    op2.src_list = op2_src_list;
    op2.dst_list = op2_dst_list;

    // No wait between the two submissions: the race this guards only has a
    // window to land while the first op's trailing barrier is still queued,
    // which a wait here would close by construction.
    const hsa_status_t submit1 = hsa_amd_memory_async_batch_copy(&op1, 1, 0, nullptr);
    ASSERT_EQ(HSA_STATUS_SUCCESS, submit1) << "iteration " << iter << " op1";
    const hsa_status_t submit2 = hsa_amd_memory_async_batch_copy(&op2, 1, 0, nullptr);
    ASSERT_EQ(HSA_STATUS_SUCCESS, submit2) << "iteration " << iter << " op2";

    const hsa_signal_value_t remaining = WaitForCompletion(shared_signal, WaitTimeoutTicks());
    if (remaining != 0) {
      ADD_FAILURE() << "iteration " << iter << ": completion signal left at " << remaining
                    << " instead of 0 after both multi-swaps completed - a reclaimed internal "
                    << "counter slot reused across the two ops would under- or over-count here";
      // A dispatch may still be writing one of the buffers below: leak the
      // batch signal and every buffer rather than destroying or reusing them.
      leak_buffers = true;
      break;
    }

    EXPECT_EQ(0, std::memcmp(op1_a0, pattern_b.data(), kEntryBytes))
        << "iteration " << iter << ": op1 first pair did not exchange into a0";
    EXPECT_EQ(0, std::memcmp(op1_b0, pattern_a.data(), kEntryBytes))
        << "iteration " << iter << ": op1 first pair did not exchange into b0";
    EXPECT_EQ(0, std::memcmp(op1_a1, pattern_b.data(), kEntryBytes))
        << "iteration " << iter << ": op1 second pair did not exchange into a1";
    EXPECT_EQ(0, std::memcmp(op1_b1, pattern_a.data(), kEntryBytes))
        << "iteration " << iter << ": op1 second pair did not exchange into b1";
    EXPECT_EQ(0, std::memcmp(op2_a0, pattern_b.data(), kEntryBytes))
        << "iteration " << iter << ": op2 first pair did not exchange into a0";
    EXPECT_EQ(0, std::memcmp(op2_b0, pattern_a.data(), kEntryBytes))
        << "iteration " << iter << ": op2 first pair did not exchange into b0";
    EXPECT_EQ(0, std::memcmp(op2_a1, pattern_b.data(), kEntryBytes))
        << "iteration " << iter << ": op2 second pair did not exchange into a1";
    EXPECT_EQ(0, std::memcmp(op2_b1, pattern_a.data(), kEntryBytes))
        << "iteration " << iter << ": op2 second pair did not exchange into b1";

    // The batch memory is freed only once its member and the batch are both destroyed.
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(shared_signal));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_signal_batch_destroy(batch));
  }

  if (!leak_buffers) {
    ctx_.Free(op1_a0);
    ctx_.Free(op1_b0);
    ctx_.Free(op1_a1);
    ctx_.Free(op1_b1);
    ctx_.Free(op2_a0);
    ctx_.Free(op2_b0);
    ctx_.Free(op2_a1);
    ctx_.Free(op2_b1);
  }
}

// Coverage: a scalar LINEAR fallback and a shader-fallback swap sharing a
// device-memory completion signal in one batch must not lose either
// decrement. Not a discriminating regression for the race itself.
TEST_F(SwapDeviceSignalRaceRegression, LinearAndSwapShareADeviceMemorySignal) {
  if (!SwapCopyIndependentlySupported(ctx_.gpu_agent)) {
    rocrtst::SkipCurrentTest(
        "This agent's ISA family has no SwapCopy shader and its DMA engine has no "
        "swap packet: absent hardware/build support, not an operational failure.");
    return;
  }

  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; this regression only exercises the shader-blit "
        "fallback paths for both the swap and the linear op, which SDMA copy/swap packets "
        "bypass entirely.");
    return;
  }

  const hsa_amd_memory_pool_t signal_pool = SignalCapableGlobalPool(ctx_.gpu_agent);
  if (signal_pool.handle == 0u) {
    rocrtst::SkipCurrentTest(
        "This agent has no SIGNAL_CAPABLE global pool; device-memory-backed completion "
        "signals cannot be driven on it.");
    return;
  }

  // kSwapBytesMin << 14 is the largest size this test submits; buffers are
  // allocated at that size up front and each iteration uses a prefix of it.
  constexpr size_t kSwapBytesMin = 4096;
  constexpr size_t kSwapBytesMax = kSwapBytesMin << 14;
  constexpr size_t kLinearBytes = 4096;
  constexpr int kIterations = 20;

  void* swap_a = ctx_.AllocateGPUBuffer(kSwapBytesMax);
  void* swap_b = ctx_.AllocateGPUBuffer(kSwapBytesMax);
  void* linear_src = ctx_.AllocateGPUBuffer(kLinearBytes);
  void* linear_dst = ctx_.AllocateGPUBuffer(kLinearBytes);
  ASSERT_NE(nullptr, swap_a);
  ASSERT_NE(nullptr, swap_b);
  ASSERT_NE(nullptr, linear_src);
  ASSERT_NE(nullptr, linear_dst);

  std::vector<uint8_t> pattern_a(kSwapBytesMax);
  std::vector<uint8_t> pattern_b(kSwapBytesMax);
  std::vector<uint8_t> linear_pattern(kLinearBytes);
  for (size_t i = 0; i < kSwapBytesMax; ++i) {
    pattern_a[i] = static_cast<uint8_t>((i * 7 + 0xAA) & 0xFF);
    pattern_b[i] = static_cast<uint8_t>((i * 13 + 0x55) & 0xFF);
  }
  for (size_t i = 0; i < kLinearBytes; ++i) {
    linear_pattern[i] = static_cast<uint8_t>((i * 11 + 0x3C) & 0xFF);
  }

  // Set on a timeout and never cleared, to avoid a use-after-free on a
  // buffer a still-pending dispatch might be writing.
  bool leak_buffers = false;

  for (int iter = 0; iter < kIterations; ++iter) {
    const size_t swap_bytes = kSwapBytesMin << (iter % 15);
    std::memcpy(swap_a, pattern_a.data(), swap_bytes);
    std::memcpy(swap_b, pattern_b.data(), swap_bytes);
    std::memcpy(linear_src, linear_pattern.data(), kLinearBytes);
    std::memset(linear_dst, 0, kLinearBytes);

    hsa_signal_t shared_signal = {0};
    hsa_amd_signal_batch_t batch;
    const hsa_signal_value_t initial = 2;  // one unit per op, two ops
    ASSERT_EQ(HSA_STATUS_SUCCESS,
              hsa_amd_signal_batch_create(1, &initial, 0, nullptr, 0, signal_pool, &batch,
                                          &shared_signal))
        << "iteration " << iter;

    hsa_amd_memory_copy_op_t swap_op;
    std::memset(&swap_op, 0, sizeof(swap_op));
    swap_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    swap_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
    swap_op.num_entries = 0;  // scalar: single dispatch, out_signal rides it directly
    swap_op.completion_signal = shared_signal;
    swap_op.src = swap_a;
    swap_op.src_agent = ctx_.gpu_agent;
    swap_op.dst = swap_b;
    swap_op.dst_agent = ctx_.gpu_agent;
    swap_op.src_size = swap_bytes;
    swap_op.dst_size = swap_bytes;

    hsa_amd_memory_copy_op_t linear_op;
    std::memset(&linear_op, 0, sizeof(linear_op));
    linear_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    linear_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    linear_op.num_entries = 0;  // scalar form
    linear_op.completion_signal = shared_signal;
    linear_op.src = linear_src;
    linear_op.src_agent = ctx_.gpu_agent;
    linear_op.dst = linear_dst;
    linear_op.dst_agent = ctx_.gpu_agent;
    linear_op.size = kLinearBytes;

    // Both ops in one call on one copy agent (hsa_ext_amd.cpp groups by copy
    // agent).
    hsa_amd_memory_copy_op_t ops[2] = {swap_op, linear_op};
    const hsa_status_t submit = hsa_amd_memory_async_batch_copy(ops, 2, 0, nullptr);
    ASSERT_EQ(HSA_STATUS_SUCCESS, submit) << "iteration " << iter;

    const hsa_signal_value_t remaining = WaitForCompletion(shared_signal, WaitTimeoutTicks());
    if (remaining != 0) {
      ADD_FAILURE() << "iteration " << iter << ": shared completion signal left at " << remaining
                    << " instead of 0 after both the swap and the linear op completed - a "
                    << "non-atomic host release of the linear op racing the swap's GPU-side "
                    << "decrement would under- or over-count here";
      leak_buffers = true;
      break;
    }

    EXPECT_EQ(0, std::memcmp(swap_a, pattern_b.data(), swap_bytes))
        << "iteration " << iter << ": swap did not exchange into a (size " << swap_bytes << ")";
    EXPECT_EQ(0, std::memcmp(swap_b, pattern_a.data(), swap_bytes))
        << "iteration " << iter << ": swap did not exchange into b (size " << swap_bytes << ")";
    EXPECT_EQ(0, std::memcmp(linear_dst, linear_pattern.data(), kLinearBytes))
        << "iteration " << iter << ": linear destination does not match the source pattern";

    // The batch memory is freed only once its member and the batch are both destroyed.
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(shared_signal));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_signal_batch_destroy(batch));
  }

  if (!leak_buffers) {
    ctx_.Free(swap_a);
    ctx_.Free(swap_b);
    ctx_.Free(linear_src);
    ctx_.Free(linear_dst);
  }
}

// Coverage of the list form of the LINEAR fallback (op.num_entries > 0)
// sharing a completion signal with a swap, against both a device-pool
// signal and a plain hsa_signal_create signal.
TEST_F(SwapDeviceSignalRaceRegression, LinearListAndSwapShareACompletionSignal) {
  if (!SwapCopyIndependentlySupported(ctx_.gpu_agent)) {
    rocrtst::SkipCurrentTest(
        "This agent's ISA family has no SwapCopy shader and its DMA engine has no "
        "swap packet: absent hardware/build support, not an operational failure.");
    return;
  }

  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; this regression only exercises the shader-blit "
        "fallback paths for both the swap and the linear op, which SDMA copy/swap packets "
        "bypass entirely.");
    return;
  }

  constexpr size_t kSwapBytes = 4096;
  constexpr size_t kLinearEntryBytes = 4096;
  constexpr int kIterations = 20;

  void* swap_a = ctx_.AllocateGPUBuffer(kSwapBytes);
  void* swap_b = ctx_.AllocateGPUBuffer(kSwapBytes);
  void* linear_src0 = ctx_.AllocateGPUBuffer(kLinearEntryBytes);
  void* linear_dst0 = ctx_.AllocateGPUBuffer(kLinearEntryBytes);
  void* linear_src1 = ctx_.AllocateGPUBuffer(kLinearEntryBytes);
  void* linear_dst1 = ctx_.AllocateGPUBuffer(kLinearEntryBytes);
  ASSERT_NE(nullptr, swap_a);
  ASSERT_NE(nullptr, swap_b);
  ASSERT_NE(nullptr, linear_src0);
  ASSERT_NE(nullptr, linear_dst0);
  ASSERT_NE(nullptr, linear_src1);
  ASSERT_NE(nullptr, linear_dst1);

  std::vector<uint8_t> pattern_a(kSwapBytes);
  std::vector<uint8_t> pattern_b(kSwapBytes);
  std::vector<uint8_t> linear_pattern0(kLinearEntryBytes);
  std::vector<uint8_t> linear_pattern1(kLinearEntryBytes);
  for (size_t i = 0; i < kSwapBytes; ++i) {
    pattern_a[i] = static_cast<uint8_t>((i * 7 + 0xAA) & 0xFF);
    pattern_b[i] = static_cast<uint8_t>((i * 13 + 0x55) & 0xFF);
  }
  for (size_t i = 0; i < kLinearEntryBytes; ++i) {
    linear_pattern0[i] = static_cast<uint8_t>((i * 11 + 0x3C) & 0xFF);
    linear_pattern1[i] = static_cast<uint8_t>((i * 17 + 0x91) & 0xFF);
  }

  // Set on a timeout and never cleared, for the same reason as the test
  // above: a dispatch the test cannot wait on may still be writing a buffer.
  bool leak_buffers = false;

  bool variant_ran[2] = {false, false};

  for (int variant = 0; variant < 2 && !leak_buffers; ++variant) {
    hsa_amd_memory_pool_t signal_pool{0};
    if (variant == 0) {
      signal_pool = SignalCapableGlobalPool(ctx_.gpu_agent);
      if (signal_pool.handle == 0u) {
        // Variant 1 does not depend on this pool and still runs below: this
        // is a coverage gap for this variant alone, not a reason to mark the
        // whole test skipped.
        std::cout << "[ INFO ] This agent has no SIGNAL_CAPABLE global pool; the device-pool "
                     "signal variant is not covered.\n";
        continue;
      }
    }
    variant_ran[variant] = true;

    for (int iter = 0; iter < kIterations; ++iter) {
      std::memcpy(swap_a, pattern_a.data(), kSwapBytes);
      std::memcpy(swap_b, pattern_b.data(), kSwapBytes);
      std::memcpy(linear_src0, linear_pattern0.data(), kLinearEntryBytes);
      std::memcpy(linear_src1, linear_pattern1.data(), kLinearEntryBytes);
      std::memset(linear_dst0, 0, kLinearEntryBytes);
      std::memset(linear_dst1, 0, kLinearEntryBytes);

      hsa_signal_t shared_signal = {0};
      hsa_amd_signal_batch_t batch{0};
      if (variant == 0) {
        const hsa_signal_value_t initial = 2;  // one unit per op, two ops
        ASSERT_EQ(HSA_STATUS_SUCCESS,
                  hsa_amd_signal_batch_create(1, &initial, 0, nullptr, 0, signal_pool, &batch,
                                              &shared_signal))
            << "variant " << variant << " iteration " << iter;
      } else {
        ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(2, 0, nullptr, &shared_signal))
            << "variant " << variant << " iteration " << iter;
      }

      hsa_amd_memory_copy_op_t swap_op;
      std::memset(&swap_op, 0, sizeof(swap_op));
      swap_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      swap_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
      swap_op.num_entries = 0;  // scalar: single dispatch, out_signal rides it directly
      swap_op.completion_signal = shared_signal;
      swap_op.src = swap_a;
      swap_op.src_agent = ctx_.gpu_agent;
      swap_op.dst = swap_b;
      swap_op.dst_agent = ctx_.gpu_agent;
      swap_op.src_size = kSwapBytes;
      swap_op.dst_size = kSwapBytes;

      void* src_list[2] = {linear_src0, linear_src1};
      void* dst_list[2] = {linear_dst0, linear_dst1};
      hsa_agent_t dst_agents[2] = {ctx_.gpu_agent, ctx_.gpu_agent};
      size_t size_list[2] = {kLinearEntryBytes, kLinearEntryBytes};

      hsa_amd_memory_copy_op_t linear_op;
      std::memset(&linear_op, 0, sizeof(linear_op));
      linear_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      linear_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
      linear_op.num_entries = 2;  // list form
      linear_op.completion_signal = shared_signal;
      linear_op.src_list = src_list;
      linear_op.src_agent = ctx_.gpu_agent;
      linear_op.dst_list = dst_list;
      linear_op.dst_agent_list = dst_agents;
      linear_op.size_list = size_list;

      hsa_amd_memory_copy_op_t ops[2] = {swap_op, linear_op};
      const hsa_status_t submit = hsa_amd_memory_async_batch_copy(ops, 2, 0, nullptr);
      ASSERT_EQ(HSA_STATUS_SUCCESS, submit) << "variant " << variant << " iteration " << iter;

      const hsa_signal_value_t remaining = WaitForCompletion(shared_signal, WaitTimeoutTicks());
      if (remaining != 0) {
        ADD_FAILURE() << "variant " << variant << " iteration " << iter
                      << ": shared completion signal left at " << remaining << " instead of 0 "
                      << "after both the swap and the list-form linear op completed";
        // A dispatch may still be writing one of the buffers below: leak the
        // signal and every buffer rather than destroying or reusing them.
        leak_buffers = true;
        break;
      }

      EXPECT_EQ(0, std::memcmp(swap_a, pattern_b.data(), kSwapBytes))
          << "variant " << variant << " iteration " << iter << ": swap did not exchange into a";
      EXPECT_EQ(0, std::memcmp(swap_b, pattern_a.data(), kSwapBytes))
          << "variant " << variant << " iteration " << iter << ": swap did not exchange into b";
      EXPECT_EQ(0, std::memcmp(linear_dst0, linear_pattern0.data(), kLinearEntryBytes))
          << "variant " << variant << " iteration " << iter << ": list entry 0 mismatch";
      EXPECT_EQ(0, std::memcmp(linear_dst1, linear_pattern1.data(), kLinearEntryBytes))
          << "variant " << variant << " iteration " << iter << ": list entry 1 mismatch";

      // The batch memory is freed only once its member and the batch are both destroyed.
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(shared_signal));
      if (variant == 0) {
        ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_signal_batch_destroy(batch));
      }
    }
  }

  if (!variant_ran[0] && !variant_ran[1]) {
    rocrtst::SkipCurrentTest(
        "Neither signal variant ran: this agent has no SIGNAL_CAPABLE global pool.");
  }

  if (!leak_buffers) {
    ctx_.Free(swap_a);
    ctx_.Free(swap_b);
    ctx_.Free(linear_src0);
    ctx_.Free(linear_dst0);
    ctx_.Free(linear_src1);
    ctx_.Free(linear_dst1);
  }
}

// Cross-agent regression: submits the swap and the LINEAR op on two
// different copy agents in one batch call, alternating which runs first, so
// the host release and the swap's GPU decrement can actually overlap.
TEST_F(SwapDeviceSignalRaceRegression, LinearAndSwapAcrossTwoAgentsShareADeviceMemorySignal) {
  hsa_agent_t gpu_x{0};
  hsa_agent_t gpu_y{0};
  hsa_amd_memory_pool_t signal_pool{0};
  bool found_pair = false;

  for (hsa_agent_t candidate_x : ctx_.all_gpu_agents) {
    if (!SwapCopyIndependentlySupported(candidate_x)) continue;
    const hsa_amd_memory_pool_t candidate_pool = SignalCapableGlobalPool(candidate_x);
    if (candidate_pool.handle == 0u) continue;

    for (hsa_agent_t candidate_y : ctx_.all_gpu_agents) {
      if (candidate_y.handle == candidate_x.handle) continue;
      if (!SwapCopyIndependentlySupported(candidate_y)) continue;
      if (!PoolReachableOverXgmi(candidate_y, candidate_pool)) continue;

      gpu_x = candidate_x;
      gpu_y = candidate_y;
      signal_pool = candidate_pool;
      found_pair = true;
      break;
    }
    if (found_pair) break;
  }

  if (!found_pair) {
    rocrtst::SkipCurrentTest(
        "Fewer than two GPU agents with swap support, a SIGNAL_CAPABLE device pool, and an "
        "XGMI link from the second agent to the first agent's SIGNAL_CAPABLE pool; this "
        "regression needs a second copy agent's CP to decrement the shared completion signal "
        "independently of the host-waited linear copy running on the first agent.");
    return;
  }

  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; this regression only exercises the shader-blit "
        "fallback paths for both the swap and the linear op, which SDMA copy/swap packets "
        "bypass entirely.");
    return;
  }

  if (!ctx_.HasCPUAgent()) {
    rocrtst::SkipCurrentTest("No CPU agent/pool found; this regression stages its buffers "
                             "from system memory so the host can verify both agents' results.");
    return;
  }

  bool stores_need_flush = false;
  if (hsa_agent_get_info(gpu_x,
                          static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_PCIE_STORES_NEED_FLUSH),
                          &stores_need_flush) == HSA_STATUS_SUCCESS &&
      !stores_need_flush) {
    std::cout << "[ INFO ] Host release on this signal pool is atomic; the pre-fix race is not "
                 "reachable here and only the decrement count is checked.\n";
  }

  constexpr size_t kSwapBytesMin = 4096;
  constexpr int kIterations = 200;
  constexpr size_t kMaxSwapBytes = kSwapBytesMin * 64;  // kSwapBytesMin * (1 + iter % 64)

  void* swap_a = AllocateBufferAccessibleToBoth(ctx_.cpu_pool, gpu_x, gpu_y, kMaxSwapBytes);
  void* swap_b = AllocateBufferAccessibleToBoth(ctx_.cpu_pool, gpu_x, gpu_y, kMaxSwapBytes);
  void* linear_src = AllocateBufferAccessibleToBoth(ctx_.cpu_pool, gpu_x, gpu_y, kSwapBytesMin);
  void* linear_dst = AllocateBufferAccessibleToBoth(ctx_.cpu_pool, gpu_x, gpu_y, kSwapBytesMin);
  ASSERT_NE(nullptr, swap_a);
  ASSERT_NE(nullptr, swap_b);
  ASSERT_NE(nullptr, linear_src);
  ASSERT_NE(nullptr, linear_dst);

  std::vector<uint8_t> pattern_a(kMaxSwapBytes);
  std::vector<uint8_t> pattern_b(kMaxSwapBytes);
  std::vector<uint8_t> linear_pattern(kSwapBytesMin);
  for (size_t i = 0; i < kMaxSwapBytes; ++i) {
    pattern_a[i] = static_cast<uint8_t>((i * 7 + 0xAA) & 0xFF);
    pattern_b[i] = static_cast<uint8_t>((i * 13 + 0x55) & 0xFF);
  }
  for (size_t i = 0; i < kSwapBytesMin; ++i) {
    linear_pattern[i] = static_cast<uint8_t>((i * 11 + 0x3C) & 0xFF);
  }

  // Set on a timeout and never cleared, for the same reason as the tests
  // above: a dispatch the test cannot wait on may still be writing a buffer.
  bool leak_buffers = false;

  for (int iter = 0; iter < kIterations; ++iter) {
    const size_t swap_bytes = kSwapBytesMin * (1 + (iter % 64));
    std::memcpy(swap_a, pattern_a.data(), swap_bytes);
    std::memcpy(swap_b, pattern_b.data(), swap_bytes);
    std::memcpy(linear_src, linear_pattern.data(), kSwapBytesMin);
    std::memset(linear_dst, 0, kSwapBytesMin);

    // Alternate which agent carries which op so neither agent's CP is always
    // the first or the second decrementer across the run.
    const bool swap_on_x = (iter % 2) == 0;
    const hsa_agent_t swap_agent = swap_on_x ? gpu_x : gpu_y;
    const hsa_agent_t linear_agent = swap_on_x ? gpu_y : gpu_x;

    hsa_signal_t shared_signal = {0};
    hsa_amd_signal_batch_t batch{0};
    const hsa_signal_value_t initial = 2;  // one unit per op, two ops
    ASSERT_EQ(HSA_STATUS_SUCCESS,
              hsa_amd_signal_batch_create(1, &initial, 0, nullptr, 0, signal_pool, &batch,
                                          &shared_signal))
        << "iteration " << iter;

    hsa_amd_memory_copy_op_t swap_op;
    std::memset(&swap_op, 0, sizeof(swap_op));
    swap_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    swap_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
    swap_op.num_entries = 0;  // scalar: single dispatch, out_signal rides it directly
    swap_op.completion_signal = shared_signal;
    swap_op.src = swap_a;
    swap_op.src_agent = swap_agent;
    swap_op.dst = swap_b;
    swap_op.dst_agent = swap_agent;
    swap_op.src_size = swap_bytes;
    swap_op.dst_size = swap_bytes;

    hsa_amd_memory_copy_op_t linear_op;
    std::memset(&linear_op, 0, sizeof(linear_op));
    linear_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    linear_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    linear_op.num_entries = 0;  // scalar form
    linear_op.completion_signal = shared_signal;
    linear_op.src = linear_src;
    linear_op.src_agent = linear_agent;
    linear_op.dst = linear_dst;
    linear_op.dst_agent = linear_agent;
    linear_op.size = kSwapBytesMin;

    // Two entries on two different src_agents: the router (hsa_ext_amd.cpp)
    // groups batch-copy ops by copy agent, so this call reaches
    // GpuAgent::DmaCopyBatchFallback twice, once per agent's own queue.
    hsa_amd_memory_copy_op_t ops[2] = {swap_op, linear_op};
    const hsa_status_t submit = hsa_amd_memory_async_batch_copy(ops, 2, 0, nullptr);
    ASSERT_EQ(HSA_STATUS_SUCCESS, submit) << "iteration " << iter;

    const hsa_signal_value_t remaining = WaitForCompletion(shared_signal, WaitTimeoutTicks());
    if (remaining != 0) {
      ADD_FAILURE() << "iteration " << iter << ": shared completion signal left at " << remaining
                    << " instead of 0 after both cross-agent ops completed - a non-atomic host "
                    << "release of the linear op racing the swap's GPU-side decrement on the "
                    << "other agent would under- or over-count here";
      // A dispatch may still be writing one of the buffers below: leak the
      // batch signal and every buffer rather than destroying or reusing them.
      leak_buffers = true;
      break;
    }

    EXPECT_EQ(0, std::memcmp(swap_a, pattern_b.data(), swap_bytes))
        << "iteration " << iter << ": swap did not exchange into a (size " << swap_bytes << ")";
    EXPECT_EQ(0, std::memcmp(swap_b, pattern_a.data(), swap_bytes))
        << "iteration " << iter << ": swap did not exchange into b (size " << swap_bytes << ")";
    EXPECT_EQ(0, std::memcmp(linear_dst, linear_pattern.data(), kSwapBytesMin))
        << "iteration " << iter << ": linear destination does not match the source pattern";

    // The batch memory is freed only once its member and the batch are both destroyed.
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(shared_signal));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_signal_batch_destroy(batch));
  }

  if (!leak_buffers) {
    ctx_.Free(swap_a);
    ctx_.Free(swap_b);
    ctx_.Free(linear_src);
    ctx_.Free(linear_dst);
  }
}

// Gated shader-blit swap ops past half the blit ring must be refused, not wait inside the call
// for space their own unreleased dependency barriers hold. A watchdog releases the dependency if
// the call blocks, so a broken build fails instead of hanging the box.
TEST_F(SwapDeviceSignalRaceRegression, GatedSwapOpsPastOneReservationAreRefusedNotWaitedOn) {
  if (!SwapShaderBuiltForAgent(ctx_.gpu_agent)) {
    rocrtst::SkipCurrentTest("No swap shader is built for this agent's ISA.");
    return;
  }
  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; an SDMA swap packet bypasses the shader-blit queue. "
        "See the device_signal_race_regression_sdma_off test category.");
    return;
  }

  // The runtime's internal blit queues are created at the agent's minimum queue size, and one
  // call may hold half of that ring behind its own barriers. Each op here is one dependency
  // barrier plus one dispatch, so exactly the ops that fit half the ring are queued.
  uint32_t queue_min_size = 0;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_agent_get_info(ctx_.gpu_agent, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &queue_min_size));
  ASSERT_GE(queue_min_size, 4u);
  constexpr uint32_t kPacketsPerOp = 2;
  const uint32_t expected_queued = (queue_min_size / 2) / kPacketsPerOp;
  // Twice the whole ring's worth of ops: without the bound the call cannot return.
  const uint32_t num_ops = queue_min_size;

  constexpr size_t kOpBytes = 4096;
  const size_t total_bytes = kOpBytes * num_ops;
  uint8_t* buf_a = static_cast<uint8_t*>(ctx_.AllocateGPUBuffer(total_bytes));
  uint8_t* buf_b = static_cast<uint8_t*>(ctx_.AllocateGPUBuffer(total_bytes));
  ASSERT_NE(nullptr, buf_a);
  ASSERT_NE(nullptr, buf_b);
  std::memset(buf_a, 0xA5, total_bytes);
  std::memset(buf_b, 0x5A, total_bytes);

  hsa_signal_t dep = {0};
  hsa_signal_t done = {0};
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &dep));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(num_ops, 0, nullptr, &done));

  std::vector<hsa_amd_memory_copy_op_t> ops(num_ops);
  for (uint32_t i = 0; i < num_ops; ++i) {
    hsa_amd_memory_copy_op_t& op = ops[i];
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
    op.completion_signal = done;
    op.src = buf_a + i * kOpBytes;
    op.src_agent = ctx_.gpu_agent;
    op.src_size = kOpBytes;
    op.dst = buf_b + i * kOpBytes;
    op.dst_agent = ctx_.gpu_agent;
    op.dst_size = kOpBytes;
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

  // The call stops at the first refused op (index expected_queued): earlier ops complete once the
  // dependency is released, it and every later op never run (64-packet ring: 16 queued, 1 refused,
  // 47 not attempted), so done settles at num_ops - fail_index, with fail_index = expected_queued.
  const hsa_signal_value_t want =
      status == HSA_STATUS_ERROR_OUT_OF_RESOURCES ? hsa_signal_value_t(num_ops - expected_queued)
                                                  : 0;
  const hsa_signal_value_t left = WaitForValue(done, want, WaitTimeoutTicks());
  if (left != want) {
    ADD_FAILURE() << "completion signal left at " << left << ", expected " << want;
    // A dispatch may still be writing the buffers: leak them rather than free under it.
    return;
  }

  if (status == HSA_STATUS_ERROR_OUT_OF_RESOURCES) {
    // An op queued past the reservation runs right behind the last expected one on the same
    // in-order queue; give it one second to drive the signal below want.
    uint64_t ticks_per_second = 0;
    if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second) ==
            HSA_STATUS_SUCCESS &&
        ticks_per_second != 0) {
      const hsa_signal_value_t settled = hsa_signal_wait_scacquire(
          done, HSA_SIGNAL_CONDITION_LT, want, ticks_per_second, HSA_WAIT_STATE_BLOCKED);
      if (settled != want) {
        ADD_FAILURE() << "an op past the reservation ran: signal at " << settled;
        return;  // leak: dispatches may still be writing the buffers
      }
    }
  }

  if (status == HSA_STATUS_ERROR_OUT_OF_RESOURCES) {
    for (uint32_t i = 0; i < num_ops; ++i) {
      const bool queued = i < expected_queued;
      const uint8_t a = buf_a[i * kOpBytes];
      const uint8_t b = buf_b[i * kOpBytes];
      EXPECT_EQ(queued ? 0x5A : 0xA5, a) << "op " << i << (queued ? " not swapped" : " ran");
      EXPECT_EQ(queued ? 0xA5 : 0x5A, b) << "op " << i << (queued ? " not swapped" : " ran");
    }
  }

  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(dep));
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(done));
  ctx_.Free(buf_a);
  ctx_.Free(buf_b);
}

}  // namespace
