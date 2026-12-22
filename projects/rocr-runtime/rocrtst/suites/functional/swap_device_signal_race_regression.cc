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

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <utility>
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

// Positive count from the named environment variable, else the fallback; a malformed value
// falls back rather than silently disabling the loop.
uint32_t CountFromEnvironment(const char* name, uint32_t fallback) {
  const char* env = std::getenv(name);
  if (env == nullptr) return fallback;
  errno = 0;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(env, &end, 10);
  if (errno != 0 || end == env || *end != '\0' || parsed == 0 || parsed > UINT32_MAX)
    return fallback;
  return static_cast<uint32_t>(parsed);
}

// Releases dependency signals if the guarded call has not returned within the wait budget, so a
// call that blocks on its own dependency fails the test instead of hanging the device. Pass every
// signal that can hold the call up: a call stalled behind another call's dependency is only
// unblocked by releasing that one too.
class ReleaseDependencyOnTimeout {
 public:
  explicit ReleaseDependencyOnTimeout(hsa_signal_t dep)
      : ReleaseDependencyOnTimeout(std::vector<hsa_signal_t>{dep}) {}
  explicit ReleaseDependencyOnTimeout(std::vector<hsa_signal_t> deps)
      : deps_(std::move(deps)), thread_([this]() { Watch(); }) {}
  ~ReleaseDependencyOnTimeout() { Returned(); }

  ReleaseDependencyOnTimeout(const ReleaseDependencyOnTimeout&) = delete;
  ReleaseDependencyOnTimeout& operator=(const ReleaseDependencyOnTimeout&) = delete;

  void Returned() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      returned_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
  }

  bool Fired() const { return fired_.load(); }

 private:
  void Watch() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (cv_.wait_for(lock, std::chrono::seconds(WaitTimeoutSeconds()),
                     [this]() { return returned_; }))
      return;
    fired_.store(true);
    for (hsa_signal_t dep : deps_) hsa_signal_store_screlease(dep, 0);
  }

  std::vector<hsa_signal_t> deps_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool returned_ = false;
  std::atomic<bool> fired_{false};
  std::thread thread_;  // Declared last: it starts after every member it reads is built.
};

// One-line, single-write trace output so two threads' lines never interleave mid-line.
std::mutex& TraceMutex() {
  static std::mutex m;
  return m;
}
void TraceLine(const std::string& line) {
  std::lock_guard<std::mutex> lock(TraceMutex());
  std::cerr << line << std::flush;
}

hsa_amd_memory_copy_op_t ScalarSwapOp(hsa_agent_t agent, void* a, void* b, size_t bytes,
                                      hsa_signal_t completion) {
  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
  op.completion_signal = completion;
  op.src = a;
  op.src_agent = agent;
  op.src_size = bytes;
  op.dst = b;
  op.dst_agent = agent;
  op.dst_size = bytes;
  return op;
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
    if (submit2 != HSA_STATUS_SUCCESS) {
      ADD_FAILURE() << "iteration " << iter << " op2 status " << submit2;
      // op1 is in flight: wait for its unit, then leak everything it may still touch.
      WaitForValue(shared_signal, 1, WaitTimeoutTicks());
      leak_buffers = true;
      break;
    }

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
    swap_op.num_entries = 0;  // scalar: one dispatch; device-pool signal ends via trailer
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
      swap_op.num_entries = 0;  // scalar: one dispatch; device-pool signal ends via trailer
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
    swap_op.num_entries = 0;  // scalar: one dispatch; device-pool signal ends via trailer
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

// Shared skip guards for the gated shader-blit tests below; keyed on capability and environment.
bool SkipUnlessGatedShaderSwapReachable(hsa_agent_t agent) {
  if (!SwapShaderBuiltForAgent(agent)) {
    rocrtst::SkipCurrentTest("No swap shader is built for this agent's ISA.");
    return true;
  }
  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; an SDMA swap packet bypasses the shader-blit queue. "
        "See the device_signal_race_regression_sdma_off test category.");
    return true;
  }
  return false;
}

// A gated call that needs more than one queue reservation is refused before any op is queued,
// and the largest admitted call runs every op. Each op here is one dependency barrier plus one
// dispatch, and one call may hold half of the agent's minimum-size internal blit ring.
TEST_F(SwapDeviceSignalRaceRegression, GatedSwapOpsPastOneReservationAreRefusedNotWaitedOn) {
  if (SkipUnlessGatedShaderSwapReachable(ctx_.gpu_agent)) return;

  uint32_t queue_min_size = 0;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_agent_get_info(ctx_.gpu_agent, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &queue_min_size));
  ASSERT_GE(queue_min_size, 8u);
  constexpr uint32_t kPacketsPerOp = 2;
  const uint32_t admitted_ops = (queue_min_size / 2) / kPacketsPerOp;
  const uint32_t refused_ops = admitted_ops + 1;

  constexpr size_t kOpBytes = 4096;
  const size_t total_bytes = kOpBytes * refused_ops;
  uint8_t* buf_a = static_cast<uint8_t*>(ctx_.AllocateGPUBuffer(total_bytes));
  uint8_t* buf_b = static_cast<uint8_t*>(ctx_.AllocateGPUBuffer(total_bytes));
  ASSERT_NE(nullptr, buf_a);
  ASSERT_NE(nullptr, buf_b);
  std::memset(buf_a, 0xA5, total_bytes);
  std::memset(buf_b, 0x5A, total_bytes);

  uint64_t ticks_per_second = 0;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second));
  ASSERT_NE(0u, ticks_per_second);

  // Refused call: nothing may be queued, so nothing runs even after the dependency is released.
  {
    hsa_signal_t dep = {0};
    hsa_signal_t done = {0};
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &dep));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(refused_ops, 0, nullptr, &done));

    std::vector<hsa_amd_memory_copy_op_t> ops;
    for (uint32_t i = 0; i < refused_ops; ++i)
      ops.push_back(ScalarSwapOp(ctx_.gpu_agent, buf_a + i * kOpBytes, buf_b + i * kOpBytes,
                                 kOpBytes, done));

    ReleaseDependencyOnTimeout watchdog(dep);
    const hsa_status_t status =
        hsa_amd_memory_async_batch_copy(ops.data(), refused_ops, 1, &dep);
    watchdog.Returned();
    hsa_signal_store_screlease(dep, 0);

    EXPECT_FALSE(watchdog.Fired())
        << "the call blocked on queue space held by its own dependency barriers";
    EXPECT_EQ(HSA_STATUS_ERROR_OUT_OF_RESOURCES, status);

    // An op queued before the refusal would run right behind the released dependency.
    const hsa_signal_value_t settled = hsa_signal_wait_scacquire(
        done, HSA_SIGNAL_CONDITION_LT, hsa_signal_value_t(refused_ops), ticks_per_second,
        HSA_WAIT_STATE_BLOCKED);
    if (settled != hsa_signal_value_t(refused_ops)) {
      ADD_FAILURE() << "a refused call queued work: completion signal at " << settled
                    << ", expected " << refused_ops;
      return;  // leak: dispatches may still be writing the buffers
    }
    for (uint32_t i = 0; i < refused_ops; ++i) {
      EXPECT_EQ(0xA5, buf_a[i * kOpBytes]) << "op " << i << " of a refused call ran";
      EXPECT_EQ(0x5A, buf_b[i * kOpBytes]) << "op " << i << " of a refused call ran";
    }
    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(dep));
    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(done));
  }

  // Admitted call: exactly one reservation's worth is accepted and every op runs.
  {
    hsa_signal_t dep = {0};
    hsa_signal_t done = {0};
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &dep));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(admitted_ops, 0, nullptr, &done));

    std::vector<hsa_amd_memory_copy_op_t> ops;
    for (uint32_t i = 0; i < admitted_ops; ++i)
      ops.push_back(ScalarSwapOp(ctx_.gpu_agent, buf_a + i * kOpBytes, buf_b + i * kOpBytes,
                                 kOpBytes, done));

    ReleaseDependencyOnTimeout watchdog(dep);
    const hsa_status_t status =
        hsa_amd_memory_async_batch_copy(ops.data(), admitted_ops, 1, &dep);
    watchdog.Returned();
    hsa_signal_store_screlease(dep, 0);

    EXPECT_FALSE(watchdog.Fired())
        << "the call blocked on queue space held by its own dependency barriers";
    ASSERT_EQ(HSA_STATUS_SUCCESS, status);

    const hsa_signal_value_t left = WaitForCompletion(done, WaitTimeoutTicks());
    if (left != 0) {
      ADD_FAILURE() << "admitted call left its completion signal at " << left;
      return;  // leak: dispatches may still be writing the buffers
    }
    for (uint32_t i = 0; i < refused_ops; ++i) {
      const bool ran = i < admitted_ops;
      EXPECT_EQ(ran ? 0x5A : 0xA5, buf_a[i * kOpBytes]) << "op " << i;
      EXPECT_EQ(ran ? 0xA5 : 0x5A, buf_b[i * kOpBytes]) << "op " << i;
    }
    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(dep));
    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(done));
  }

  ctx_.Free(buf_a);
  ctx_.Free(buf_b);
}

// A gated call must complete or be refused with nothing queued, never stall, while another
// thread fills the same blit ring. Iterations: ROCRTST_SWAP_COMPETING_ITERS.
TEST_F(SwapDeviceSignalRaceRegression, CompetingSubmitterDoesNotStallGatedBatch) {
  if (SkipUnlessGatedShaderSwapReachable(ctx_.gpu_agent)) return;

  uint32_t queue_min_size = 0;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_agent_get_info(ctx_.gpu_agent, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &queue_min_size));
  ASSERT_GE(queue_min_size, 8u);
  // The largest admitted call (one barrier plus one dispatch per op) keeps the window in which
  // the competing thread can fill the ring as wide as possible.
  constexpr uint32_t kPacketsPerOp = 2;
  const uint32_t num_ops = (queue_min_size / 2) / kPacketsPerOp;
  const uint32_t iterations = CountFromEnvironment("ROCRTST_SWAP_COMPETING_ITERS", 50);

  constexpr size_t kOpBytes = 4096;
  const size_t total_bytes = kOpBytes * num_ops;
  uint8_t* buf_a = static_cast<uint8_t*>(ctx_.AllocateGPUBuffer(total_bytes));
  uint8_t* buf_b = static_cast<uint8_t*>(ctx_.AllocateGPUBuffer(total_bytes));
  void* other_a = ctx_.AllocateGPUBuffer(kOpBytes);
  void* other_b = ctx_.AllocateGPUBuffer(kOpBytes);
  ASSERT_NE(nullptr, buf_a);
  ASSERT_NE(nullptr, buf_b);
  ASSERT_NE(nullptr, other_a);
  ASSERT_NE(nullptr, other_b);

  hsa_signal_t other_done = {0};
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(0, 0, nullptr, &other_done));
  bool leak = false;

  for (uint32_t iter = 0; iter < iterations && !leak; ++iter) {
    std::memset(buf_a, 0xA5, total_bytes);
    std::memset(buf_b, 0x5A, total_bytes);

    hsa_signal_t dep = {0};
    hsa_signal_t done = {0};
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &dep));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(num_ops, 0, nullptr, &done));
    std::vector<hsa_amd_memory_copy_op_t> ops;
    for (uint32_t i = 0; i < num_ops; ++i)
      ops.push_back(ScalarSwapOp(ctx_.gpu_agent, buf_a + i * kOpBytes, buf_b + i * kOpBytes,
                                 kOpBytes, done));

    // Ungated swaps on the same agent's blit ring, submitted as fast as the runtime admits them.
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> other_submitted{0};
    std::atomic<hsa_status_t> other_error{HSA_STATUS_SUCCESS};
    const bool trace = getenv("ROCRTST_SWAP_COMPETING_TRACE") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    auto ms_since = [&]() {
      return std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - t0)
          .count();
    };
    auto trace_log = [&](const std::string& what) {
      if (!trace) return;
      std::ostringstream oss;
      oss << "[iter " << iter << " @" << ms_since() << "ms] " << what << "\n";
      TraceLine(oss.str());
    };
    std::thread competitor([&]() {
      hsa_amd_memory_copy_op_t other =
          ScalarSwapOp(ctx_.gpu_agent, other_a, other_b, kOpBytes, other_done);
      while (!stop.load()) {
        hsa_signal_add_screlease(other_done, 1);
        trace_log("competitor submit #" + std::to_string(other_submitted.load()) + " enter");
        const hsa_status_t st = hsa_amd_memory_async_batch_copy(&other, 1, 0, nullptr);
        trace_log("competitor submit #" + std::to_string(other_submitted.load()) +
                  " return st=" + std::to_string(st));
        if (st != HSA_STATUS_SUCCESS) {
          hsa_signal_subtract_screlease(other_done, 1);
          other_error.store(st);
          return;
        }
        other_submitted.fetch_add(1);
      }
      trace_log("competitor thread exiting, submitted=" + std::to_string(other_submitted.load()));
    });
    while (other_submitted.load() == 0 && other_error.load() == HSA_STATUS_SUCCESS)
      std::this_thread::yield();

    trace_log("main gated call enter, num_ops=" + std::to_string(num_ops));
    ReleaseDependencyOnTimeout watchdog(dep);
    const hsa_status_t status = hsa_amd_memory_async_batch_copy(ops.data(), num_ops, 1, &dep);
    watchdog.Returned();
    const bool blocked = watchdog.Fired();
    trace_log("main gated call return st=" + std::to_string(status) +
              " blocked=" + std::to_string(blocked));
    hsa_signal_store_screlease(dep, 0);
    trace_log("dep released");
    stop.store(true);
    competitor.join();
    trace_log("competitor joined, submitted=" + std::to_string(other_submitted.load()) +
              " other_error=" + std::to_string(other_error.load()) +
              " other_done=" + std::to_string(hsa_signal_load_scacquire(other_done)));

    EXPECT_EQ(HSA_STATUS_SUCCESS, other_error.load()) << "iteration " << iter;
    // The admission itself must never stall behind the competitor filling the same ring: either
    // outcome below is acceptable, but a stall (blocked) or any third status is not.
    EXPECT_FALSE(blocked) << "iteration " << iter
                          << ": the gated call waited on a ring its own barrier kept full";
    EXPECT_TRUE(status == HSA_STATUS_SUCCESS || status == HSA_STATUS_ERROR_OUT_OF_RESOURCES)
        << "iteration " << iter << ": unexpected status " << status;

    if (status == HSA_STATUS_ERROR_OUT_OF_RESOURCES) {
      // Refused call: the fail-fast admission publishes nothing, so completion and the buffers
      // must still read as never queued.
      EXPECT_EQ(hsa_signal_value_t(num_ops), hsa_signal_load_scacquire(done))
          << "iteration " << iter << ": a refused call queued work";
      for (uint32_t i = 0; i < num_ops; ++i) {
        EXPECT_EQ(0xA5, buf_a[i * kOpBytes]) << "iteration " << iter << " op " << i;
        EXPECT_EQ(0x5A, buf_b[i * kOpBytes]) << "iteration " << iter << " op " << i;
      }
    } else {
      if (WaitForCompletion(done, WaitTimeoutTicks()) != 0) {
        ADD_FAILURE() << "iteration " << iter << ": queued swaps did not complete";
        leak = true;  // dispatches may still be writing the buffers
        break;
      }
      for (uint32_t i = 0; i < num_ops; ++i) {
        EXPECT_EQ(0x5A, buf_a[i * kOpBytes]) << "iteration " << iter << " op " << i;
        EXPECT_EQ(0xA5, buf_b[i * kOpBytes]) << "iteration " << iter << " op " << i;
      }
    }

    {
      hsa_signal_value_t other_left = 0;
      if (trace) {
        uint64_t ticks_per_second = 0;
        hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second);
        const uint64_t poll_ticks =
            ticks_per_second ? ticks_per_second * 2 : WaitTimeoutTicks();
        uint64_t waited_ticks = 0;
        while (waited_ticks < WaitTimeoutTicks()) {
          other_left = WaitForValue(other_done, 0, poll_ticks);
          waited_ticks += poll_ticks;
          trace_log("other_done poll value=" + std::to_string(other_left));
          if (other_left == 0) break;
        }
      } else {
        other_left = WaitForCompletion(other_done, WaitTimeoutTicks());
      }
      if (other_left != 0) {
        ADD_FAILURE() << "iteration " << iter << ": the competitor's own swap did not complete";
        leak = true;  // dispatches may still be writing the buffers
        break;
      }
    }
    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(dep));
    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(done));
    if (blocked ||
        (status != HSA_STATUS_SUCCESS && status != HSA_STATUS_ERROR_OUT_OF_RESOURCES))
      break;
  }

  if (!leak) {
    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(other_done));
    ctx_.Free(buf_a);
    ctx_.Free(buf_b);
    ctx_.Free(other_a);
    ctx_.Free(other_b);
  }
}

// A second gated call must not deadlock in BlitQueueBudget::Reserve behind an unreserved
// submitter that holds reservation_lock_ while waiting for ring room behind the first call.
TEST_F(SwapDeviceSignalRaceRegression, SecondGatedCallDoesNotDeadlockBehindCompetingSubmitter) {
  if (SkipUnlessGatedShaderSwapReachable(ctx_.gpu_agent)) return;

  uint32_t queue_min_size = 0;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_agent_get_info(ctx_.gpu_agent, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &queue_min_size));
  ASSERT_GE(queue_min_size, 8u);
  constexpr uint32_t kPacketsPerOp = 2;
  const uint32_t num_ops = (queue_min_size / 2) / kPacketsPerOp;

  constexpr size_t kOpBytes = 4096;
  const size_t total_bytes = kOpBytes * num_ops;
  uint8_t* buf_a = static_cast<uint8_t*>(ctx_.AllocateGPUBuffer(total_bytes));
  uint8_t* buf_b = static_cast<uint8_t*>(ctx_.AllocateGPUBuffer(total_bytes));
  void* other_a = ctx_.AllocateGPUBuffer(kOpBytes);
  void* other_b = ctx_.AllocateGPUBuffer(kOpBytes);
  void* y_a = ctx_.AllocateGPUBuffer(kOpBytes);
  void* y_b = ctx_.AllocateGPUBuffer(kOpBytes);
  ASSERT_NE(nullptr, buf_a);
  ASSERT_NE(nullptr, buf_b);
  ASSERT_NE(nullptr, other_a);
  ASSERT_NE(nullptr, other_b);
  ASSERT_NE(nullptr, y_a);
  ASSERT_NE(nullptr, y_b);
  std::memset(buf_a, 0xA5, total_bytes);
  std::memset(buf_b, 0x5A, total_bytes);

  // First gated call: admitted (exactly one reservation's worth), dependency held open so its
  // GPU-side barrier keeps the ring stalled behind it.
  hsa_signal_t dep1 = {0};
  hsa_signal_t done1 = {0};
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &dep1));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(num_ops, 0, nullptr, &done1));
  // The second call's signals are created here, before the competitor thread exists: an ASSERT
  // that returns while that thread is joinable would end in std::terminate.
  hsa_signal_t dep2 = {0};
  hsa_signal_t done2 = {0};
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &dep2));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &done2));
  std::vector<hsa_amd_memory_copy_op_t> ops_x;
  for (uint32_t i = 0; i < num_ops; ++i)
    ops_x.push_back(
        ScalarSwapOp(ctx_.gpu_agent, buf_a + i * kOpBytes, buf_b + i * kOpBytes, kOpBytes, done1));

  ReleaseDependencyOnTimeout watchdog1(dep1);
  const hsa_status_t status_x = hsa_amd_memory_async_batch_copy(ops_x.data(), num_ops, 1, &dep1);
  watchdog1.Returned();
  EXPECT_FALSE(watchdog1.Fired()) << "the first call waited on its own ring room";
  ASSERT_EQ(HSA_STATUS_SUCCESS, status_x);
  // dep1 is deliberately left unreleased: the barrier it gates now stalls the ring.

  // Competitor: ungated swaps on the same agent's blit ring, submitted as fast as admitted, until
  // the remaining room is gone and every further submission spins behind dep1.
  hsa_signal_t other_done = {0};
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(0, 0, nullptr, &other_done));
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> other_submitted{0};
  std::atomic<hsa_status_t> other_error{HSA_STATUS_SUCCESS};
  std::thread competitor([&]() {
    hsa_amd_memory_copy_op_t other =
        ScalarSwapOp(ctx_.gpu_agent, other_a, other_b, kOpBytes, other_done);
    while (!stop.load()) {
      hsa_signal_add_screlease(other_done, 1);
      const hsa_status_t st = hsa_amd_memory_async_batch_copy(&other, 1, 0, nullptr);
      if (st != HSA_STATUS_SUCCESS) {
        hsa_signal_subtract_screlease(other_done, 1);
        other_error.store(st);
        return;
      }
      other_submitted.fetch_add(1);
    }
  });

  // Wait until the competitor's own submission count stops growing: the ring is now full and
  // every further call is spinning for room behind dep1, which this test alone can release.
  uint64_t last_seen = UINT64_MAX;
  int stable_polls = 0;
  const auto poll_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (stable_polls < 20 && other_error.load() == HSA_STATUS_SUCCESS &&
        std::chrono::steady_clock::now() < poll_deadline) {
    const uint64_t now_seen = other_submitted.load();
    stable_polls = (now_seen == last_seen) ? stable_polls + 1 : 0;
    last_seen = now_seen;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  // Second gated call on the same agent, while dep1 is still unreleased: must return a definite
  // status without blocking, never hang behind the competitor's own stalled wait.
  hsa_amd_memory_copy_op_t op_y = ScalarSwapOp(ctx_.gpu_agent, y_a, y_b, kOpBytes, done2);

  // A regressed runtime stalls this call on ring room held behind dep1, which only this test
  // releases, so the watchdog releases dep1 as well; otherwise the call would hang instead of
  // failing with y_blocked.
  ReleaseDependencyOnTimeout watchdog2({dep2, dep1});
  const hsa_status_t status_y = hsa_amd_memory_async_batch_copy(&op_y, 1, 1, &dep2);
  watchdog2.Returned();
  const bool y_blocked = watchdog2.Fired();
  hsa_signal_store_screlease(dep2, 0);

  // Release dep1 before joining the competitor: its in-flight call cannot return otherwise.
  hsa_signal_store_screlease(dep1, 0);
  stop.store(true);
  competitor.join();

  EXPECT_FALSE(y_blocked) << "the second gated call waited on ring room held by a competitor "
                          << "that was itself spinning behind the first call's own barrier";
  EXPECT_TRUE(status_y == HSA_STATUS_SUCCESS || status_y == HSA_STATUS_ERROR_OUT_OF_RESOURCES)
      << "unexpected status " << status_y;
  EXPECT_EQ(HSA_STATUS_SUCCESS, other_error.load());

  EXPECT_EQ(0, WaitForCompletion(done1, WaitTimeoutTicks())) << "first call's swaps did not complete";
  if (status_y == HSA_STATUS_SUCCESS) {
    EXPECT_EQ(0, WaitForCompletion(done2, WaitTimeoutTicks())) << "second call did not complete";
  }
  EXPECT_EQ(0, WaitForCompletion(other_done, WaitTimeoutTicks()))
      << "the competitor's own swap did not complete";

  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(dep1));
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(done1));
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(dep2));
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(done2));
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(other_done));
  ctx_.Free(buf_a);
  ctx_.Free(buf_b);
  ctx_.Free(other_a);
  ctx_.Free(other_b);
  ctx_.Free(y_a);
  ctx_.Free(y_b);
}

// A LINEAR fallback copy with a gated op on the same blit queue is refused up front: the fallback
// submits under BlitQueueBudget::Pause and never writes a slot Reserve() claims for it.
TEST_F(SwapDeviceSignalRaceRegression, MixedFallbackLinearAndGatedSwapIsRefusedNotWaitedOn) {
  if (SkipUnlessGatedShaderSwapReachable(ctx_.gpu_agent)) return;

  constexpr size_t kSwapBytes = 4096;
  constexpr size_t kLinearBytes = 4096;
  void* swap_a = ctx_.AllocateGPUBuffer(kSwapBytes);
  void* swap_b = ctx_.AllocateGPUBuffer(kSwapBytes);
  void* linear_src = ctx_.AllocateGPUBuffer(kLinearBytes);
  void* linear_dst = ctx_.AllocateGPUBuffer(kLinearBytes);
  ASSERT_NE(nullptr, swap_a);
  ASSERT_NE(nullptr, swap_b);
  ASSERT_NE(nullptr, linear_src);
  ASSERT_NE(nullptr, linear_dst);

  std::memset(swap_a, 0xA5, kSwapBytes);
  std::memset(swap_b, 0x5A, kSwapBytes);
  std::memset(linear_src, 0x3C, kLinearBytes);
  std::memset(linear_dst, 0, kLinearBytes);

  hsa_signal_t swap_done = {0};
  hsa_signal_t linear_done = {0};
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &swap_done));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &linear_done));

  hsa_amd_memory_copy_op_t swap_op =
      ScalarSwapOp(ctx_.gpu_agent, swap_a, swap_b, kSwapBytes, swap_done);

  hsa_amd_memory_copy_op_t linear_op;
  std::memset(&linear_op, 0, sizeof(linear_op));
  linear_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  linear_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  linear_op.num_entries = 0;
  linear_op.completion_signal = linear_done;
  linear_op.src = linear_src;
  linear_op.src_agent = ctx_.gpu_agent;
  linear_op.dst = linear_dst;
  linear_op.dst_agent = ctx_.gpu_agent;
  linear_op.size = kLinearBytes;

  // Both ops on one copy agent, one dependency the test alone controls so a non-refusal would
  // hang here rather than anywhere else.
  hsa_amd_memory_copy_op_t ops[2] = {linear_op, swap_op};
  hsa_signal_t dep = {0};
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &dep));

  ReleaseDependencyOnTimeout watchdog(dep);
  const hsa_status_t status = hsa_amd_memory_async_batch_copy(ops, 2, 1, &dep);
  watchdog.Returned();
  hsa_signal_store_screlease(dep, 0);

  EXPECT_FALSE(watchdog.Fired())
      << "the call blocked instead of refusing a LINEAR-fallback op sharing a gated batch's "
      << "blit queue with a dependency-gated op";
  EXPECT_EQ(HSA_STATUS_ERROR_OUT_OF_RESOURCES, status)
      << "a batch mixing an SDMA-disabled LINEAR copy with a dependency-gated op on the same "
      << "blit queue must be refused, not queued";

  // A refused call publishes nothing: neither op's buffers moved.
  EXPECT_EQ(0xA5, static_cast<uint8_t*>(swap_a)[0]) << "swap op ran despite the refusal";
  EXPECT_EQ(0x5A, static_cast<uint8_t*>(swap_b)[0]) << "swap op ran despite the refusal";
  EXPECT_EQ(0, static_cast<uint8_t*>(linear_dst)[0]) << "linear op ran despite the refusal";

  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(dep));
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(swap_done));
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(linear_done));
  ctx_.Free(swap_a);
  ctx_.Free(swap_b);
  ctx_.Free(linear_src);
  ctx_.Free(linear_dst);
}

// A gated call holding a shader swap and a peer LINEAR copy that peer SDMA off sends to the same
// shader blit queue must plan both, so the second op is not refused after the first is queued.
TEST_F(SwapDeviceSignalRaceRegression, GatedSwapAndPeerLinearOnShaderBlitBothComplete) {
  const char* peer_sdma = getenv("HSA_ENABLE_PEER_SDMA");
  if (peer_sdma == nullptr || std::strcmp(peer_sdma, "0") != 0 || SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest("Needs HSA_ENABLE_PEER_SDMA=0 with SDMA enabled.");
    return;
  }
  hsa_agent_t gpu_x{0};
  hsa_agent_t gpu_y{0};
  for (hsa_agent_t candidate : ctx_.all_gpu_agents) {
    if (gpu_x.handle == 0 && !AgentHasNativeSwap(candidate) && SwapShaderBuiltForAgent(candidate))
      gpu_x = candidate;
    else if (gpu_y.handle == 0)
      gpu_y = candidate;
  }
  if (gpu_x.handle == 0 || gpu_y.handle == 0) {
    rocrtst::SkipCurrentTest(
        "Needs two GPU agents, the first with a shader swap and no SDMA swap packet.");
    return;
  }

  constexpr size_t kBytes = 4096;
  void* swap_a = AllocateBufferAccessibleToBoth(ctx_.cpu_pool, gpu_x, gpu_y, kBytes);
  void* swap_b = AllocateBufferAccessibleToBoth(ctx_.cpu_pool, gpu_x, gpu_y, kBytes);
  void* linear_src = AllocateBufferAccessibleToBoth(ctx_.cpu_pool, gpu_x, gpu_y, kBytes);
  void* linear_dst = AllocateBufferAccessibleToBoth(ctx_.cpu_pool, gpu_x, gpu_y, kBytes);
  ASSERT_NE(nullptr, swap_a);
  ASSERT_NE(nullptr, swap_b);
  ASSERT_NE(nullptr, linear_src);
  ASSERT_NE(nullptr, linear_dst);
  std::memset(swap_a, 0xA5, kBytes);
  std::memset(swap_b, 0x5A, kBytes);
  std::memset(linear_src, 0x3C, kBytes);
  std::memset(linear_dst, 0, kBytes);

  hsa_signal_t swap_done = {0};
  hsa_signal_t linear_done = {0};
  hsa_signal_t dep = {0};
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &swap_done));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &linear_done));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &dep));

  // src_agent X makes X the copy agent for both ops; X -> Y with peer SDMA off is a shader blit.
  hsa_amd_memory_copy_op_t ops[2];
  ops[0] = ScalarSwapOp(gpu_x, swap_a, swap_b, kBytes, swap_done);
  std::memset(&ops[1], 0, sizeof(ops[1]));
  ops[1].version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  ops[1].type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  ops[1].completion_signal = linear_done;
  ops[1].src = linear_src;
  ops[1].src_agent = gpu_x;
  ops[1].dst = linear_dst;
  ops[1].dst_agent = gpu_y;
  ops[1].size = kBytes;

  ReleaseDependencyOnTimeout watchdog(dep);
  const hsa_status_t status = hsa_amd_memory_async_batch_copy(ops, 2, 1, &dep);
  watchdog.Returned();
  hsa_signal_store_screlease(dep, 0);

  EXPECT_FALSE(watchdog.Fired()) << "the gated call blocked on its own dependency";
  ASSERT_EQ(HSA_STATUS_SUCCESS, status)
      << "the peer LINEAR op was not planned with the swap on the shared shader blit queue";
  ASSERT_EQ(0, WaitForCompletion(swap_done, WaitTimeoutTicks())) << "swap did not complete";
  ASSERT_EQ(0, WaitForCompletion(linear_done, WaitTimeoutTicks())) << "linear did not complete";
  EXPECT_EQ(0x5A, static_cast<uint8_t*>(swap_a)[kBytes - 1]);
  EXPECT_EQ(0xA5, static_cast<uint8_t*>(swap_b)[kBytes - 1]);
  EXPECT_EQ(0x3C, static_cast<uint8_t*>(linear_dst)[kBytes - 1]);

  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(dep));
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(swap_done));
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(linear_done));
  hsa_amd_memory_pool_free(swap_a);
  hsa_amd_memory_pool_free(swap_b);
  hsa_amd_memory_pool_free(linear_src);
  hsa_amd_memory_pool_free(linear_dst);
}

}  // namespace
