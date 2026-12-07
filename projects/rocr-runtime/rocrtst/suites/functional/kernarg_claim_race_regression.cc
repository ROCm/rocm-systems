/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Regression: BlitKernel's kernarg ring claim must happen under
// reservation_lock_, or concurrent submitters can alias kernarg slots and
// corrupt each other's data. Needs HSA_ENABLE_SDMA=0 to reach BlitKernel.

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <atomic>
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

uint32_t MaxBroadcastDests(hsa_agent_t agent) {
  uint32_t max_dests = 0;
  EXPECT_EQ(HSA_STATUS_SUCCESS,
            hsa_agent_get_info(
                agent,
                static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS),
                &max_dests));
  return max_dests;
}

bool SdmaDisabledByEnvironment() {
  const char* value = getenv("HSA_ENABLE_SDMA");
  return value != nullptr && value[0] == '0' && value[1] == '\0';
}

// WaitForCompletion() comes from the shared copy_test_context.h helper. This
// file's own call sites want a fixed 30-second budget rather than the
// shared default, so it keeps this one-argument overload (distinct from the
// header's zero-argument WaitTimeoutTicks()) rather than reimplementing the
// wait loop itself.
uint64_t WaitTimeoutTicks(uint64_t seconds) {
  uint64_t ticks_per_second = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second) !=
          HSA_STATUS_SUCCESS ||
      ticks_per_second == 0)
    return UINT64_MAX;
  return ticks_per_second * seconds;
}

class KernargClaimRaceRegression : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_TRUE(ctx_.HasGPUAgent()) << "No GPU agent found";
    ctx_.SelectGPUAgentIf(SwapCopyIndependentlySupported);
    ASSERT_TRUE(ctx_.HasGPUAgent()) << "No GPU agent with a usable pool found";
  }

  HsaTestContext ctx_;
};

TEST_F(KernargClaimRaceRegression, ConcurrentMultiAndSingleDispatchSubmittersDoNotAliasKernargs) {
  if (!SwapCopyIndependentlySupported(ctx_.gpu_agent)) {
    rocrtst::SkipCurrentTest(
        "This agent's ISA family has no SwapCopy shader and its DMA engine has no swap "
        "packet: absent hardware/build support, not an operational failure.");
    return;
  }
  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; this regression only exercises BlitKernel's shared "
        "kernarg ring, which an SDMA path never reaches.");
    return;
  }

  constexpr uint32_t kSwapEntries = 64;
  constexpr size_t kSwapEntryBytes = 16;
  constexpr size_t kCopyBytes = 4096;
  constexpr int kIterations = 200;

  const uint32_t max_broadcast_dests = MaxBroadcastDests(ctx_.gpu_agent);
  // BlitKernel::kMaxBroadcastDstPerDispatch; rocrtst cannot include the
  // internal header.
  constexpr uint32_t kDstPerDispatch = 1024;
  const bool run_broadcast_arm = max_broadcast_dests >= kDstPerDispatch;
  const uint32_t broadcast_dests = std::min<uint32_t>(max_broadcast_dests, 65535u);

  std::atomic<uint32_t> swap_mismatches{0};
  std::atomic<uint32_t> broadcast_mismatches{0};
  std::atomic<uint32_t> copy_mismatches{0};
  std::atomic<uint32_t> submit_failures{0};
  std::atomic<uint32_t> timeouts{0};
  // Two-party barrier so the submissions below overlap on every agent,
  // rather than depending on which thread's allocation phase is shorter.
  std::atomic<int> threads_ready{0};
  // Set on an allocation failure during setup; still counts itself at the
  // barrier so the other thread's spin ends instead of hanging the process.
  std::atomic<bool> setup_failed{false};

  std::vector<uint8_t> pattern_a(kSwapEntryBytes), pattern_b(kSwapEntryBytes);
  for (size_t i = 0; i < kSwapEntryBytes; ++i) {
    pattern_a[i] = static_cast<uint8_t>((i * 7 + 0xAA) & 0xFF);
    pattern_b[i] = static_cast<uint8_t>((i * 13 + 0x55) & 0xFF);
  }
  std::vector<uint8_t> broadcast_pattern(kSwapEntryBytes);
  for (size_t i = 0; i < kSwapEntryBytes; ++i)
    broadcast_pattern[i] = static_cast<uint8_t>((i * 11 + 0x33) & 0xFF);

  // Thread 1: alternates 64-dispatch swaps with a multi-dispatch broadcast
  // (when the agent's ceiling supports one), both multi-dispatch claims on
  // the same BlitKernel that thread 2 submits single-dispatch work to.
  auto swap_and_broadcast_thread = [&]() {
    std::vector<void*> a_bufs(kSwapEntries), b_bufs(kSwapEntries);
    std::vector<hsa_agent_t> dst_agents(kSwapEntries, ctx_.gpu_agent);
    std::vector<size_t> sizes(kSwapEntries, kSwapEntryBytes);
    for (uint32_t e = 0; e < kSwapEntries; ++e) {
      a_bufs[e] = ctx_.AllocateGPUBuffer(kSwapEntryBytes);
      b_bufs[e] = ctx_.AllocateGPUBuffer(kSwapEntryBytes);
      if (a_bufs[e] == nullptr || b_bufs[e] == nullptr) {
        ++submit_failures;
        for (uint32_t freed = 0; freed <= e; ++freed) {
          if (a_bufs[freed] != nullptr) ctx_.Free(a_bufs[freed]);
          if (b_bufs[freed] != nullptr) ctx_.Free(b_bufs[freed]);
        }
        setup_failed.store(true, std::memory_order_release);
        threads_ready.fetch_add(1, std::memory_order_acq_rel);
        return;
      }
    }

    void* broadcast_src = nullptr;
    std::vector<void*> broadcast_dsts;
    std::vector<hsa_agent_t> broadcast_dst_agents;
    if (run_broadcast_arm) {
      broadcast_src = ctx_.AllocateGPUBuffer(kSwapEntryBytes);
      broadcast_dsts.resize(broadcast_dests);
      broadcast_dst_agents.assign(broadcast_dests, ctx_.gpu_agent);
      for (uint32_t d = 0; d < broadcast_dests; ++d) {
        broadcast_dsts[d] = ctx_.AllocateGPUBuffer(kSwapEntryBytes);
        if (broadcast_dsts[d] == nullptr) {
          ++submit_failures;
          for (uint32_t e = 0; e < kSwapEntries; ++e) {
            ctx_.Free(a_bufs[e]);
            ctx_.Free(b_bufs[e]);
          }
          if (broadcast_src != nullptr) ctx_.Free(broadcast_src);
          for (uint32_t freed = 0; freed <= d; ++freed)
            if (broadcast_dsts[freed] != nullptr) ctx_.Free(broadcast_dsts[freed]);
          setup_failed.store(true, std::memory_order_release);
          threads_ready.fetch_add(1, std::memory_order_acq_rel);
          return;
        }
      }
      if (broadcast_src == nullptr) {
        ++submit_failures;
        for (uint32_t e = 0; e < kSwapEntries; ++e) {
          ctx_.Free(a_bufs[e]);
          ctx_.Free(b_bufs[e]);
        }
        for (void* d : broadcast_dsts) ctx_.Free(d);
        setup_failed.store(true, std::memory_order_release);
        threads_ready.fetch_add(1, std::memory_order_acq_rel);
        return;
      }
    }

    threads_ready.fetch_add(1, std::memory_order_acq_rel);
    while (threads_ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
    if (setup_failed.load(std::memory_order_acquire)) {
      // The other thread failed its own setup: free this thread's buffers
      // (none of this thread's dispatches were ever submitted) and return
      // without entering the iteration loop.
      for (uint32_t e = 0; e < kSwapEntries; ++e) {
        ctx_.Free(a_bufs[e]);
        ctx_.Free(b_bufs[e]);
      }
      if (run_broadcast_arm) {
        ctx_.Free(broadcast_src);
        for (void* d : broadcast_dsts) ctx_.Free(d);
      }
      return;
    }

    // Set on a timeout and never cleared, to avoid a use-after-free on a
    // buffer a still-pending dispatch might be writing.
    bool leak_buffers = false;

    for (int iter = 0; iter < kIterations; ++iter) {
      for (uint32_t e = 0; e < kSwapEntries; ++e) {
        std::memcpy(a_bufs[e], pattern_a.data(), kSwapEntryBytes);
        std::memcpy(b_bufs[e], pattern_b.data(), kSwapEntryBytes);
      }

      hsa_signal_t swap_signal;
      if (hsa_signal_create(1, 0, nullptr, &swap_signal) != HSA_STATUS_SUCCESS) {
        ++submit_failures;
        continue;
      }

      hsa_amd_memory_copy_op_t swap_op;
      std::memset(&swap_op, 0, sizeof(swap_op));
      swap_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      swap_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
      swap_op.num_entries = kSwapEntries;
      swap_op.completion_signal = swap_signal;
      swap_op.src_list = a_bufs.data();
      swap_op.src_agent = ctx_.gpu_agent;
      swap_op.dst_list = b_bufs.data();
      swap_op.dst_agent_list = dst_agents.data();
      swap_op.size_list = sizes.data();

      if (hsa_amd_memory_async_batch_copy(&swap_op, 1, 0, nullptr) != HSA_STATUS_SUCCESS) {
        ++submit_failures;
        hsa_signal_destroy(swap_signal);
        continue;
      }
      if (WaitForCompletion(swap_signal, WaitTimeoutTicks(30)) != 0) {
        // Timed out: the dispatch may still be running and writing through
        // this signal and a_bufs/b_bufs, so leak the signal and stop this
        // thread's iteration loop instead of reusing or freeing either.
        ++timeouts;
        leak_buffers = true;
        break;
      }
      hsa_signal_destroy(swap_signal);

      for (uint32_t e = 0; e < kSwapEntries; ++e) {
        if (std::memcmp(a_bufs[e], pattern_b.data(), kSwapEntryBytes) != 0) ++swap_mismatches;
        if (std::memcmp(b_bufs[e], pattern_a.data(), kSwapEntryBytes) != 0) ++swap_mismatches;
      }

      if (!run_broadcast_arm) continue;

      for (uint32_t d = 0; d < broadcast_dests; ++d)
        std::memset(broadcast_dsts[d], 0, kSwapEntryBytes);
      std::memcpy(broadcast_src, broadcast_pattern.data(), kSwapEntryBytes);

      hsa_signal_t broadcast_signal;
      if (hsa_signal_create(1, 0, nullptr, &broadcast_signal) != HSA_STATUS_SUCCESS) {
        ++submit_failures;
        continue;
      }

      hsa_amd_memory_copy_op_t broadcast_op;
      std::memset(&broadcast_op, 0, sizeof(broadcast_op));
      broadcast_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      broadcast_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
      broadcast_op.num_entries = static_cast<uint16_t>(broadcast_dests);
      broadcast_op.completion_signal = broadcast_signal;
      broadcast_op.src = broadcast_src;
      broadcast_op.src_agent = ctx_.gpu_agent;
      broadcast_op.dst_list = broadcast_dsts.data();
      broadcast_op.dst_agent_list = broadcast_dst_agents.data();
      broadcast_op.size = kSwapEntryBytes;

      if (hsa_amd_memory_async_batch_copy(&broadcast_op, 1, 0, nullptr) != HSA_STATUS_SUCCESS) {
        ++submit_failures;
        hsa_signal_destroy(broadcast_signal);
        continue;
      }
      if (WaitForCompletion(broadcast_signal, WaitTimeoutTicks(30)) != 0) {
        // Timed out: leak the signal and the broadcast buffers rather than
        // destroy or reuse ones a still-running dispatch may write through.
        ++timeouts;
        leak_buffers = true;
        break;
      }
      hsa_signal_destroy(broadcast_signal);

      for (uint32_t d = 0; d < broadcast_dests; ++d) {
        if (std::memcmp(broadcast_dsts[d], broadcast_pattern.data(), kSwapEntryBytes) != 0)
          ++broadcast_mismatches;
      }
    }

    if (!leak_buffers) {
      for (uint32_t e = 0; e < kSwapEntries; ++e) {
        ctx_.Free(a_bufs[e]);
        ctx_.Free(b_bufs[e]);
      }
      if (run_broadcast_arm) {
        ctx_.Free(broadcast_src);
        for (void* d : broadcast_dsts) ctx_.Free(d);
      }
    }
  };

  // Thread 2: single-dispatch D2D copies on the same agent, the shape the
  // failure scenario needs interleaved with thread 1's multi-dispatch
  // claims.
  auto single_copy_thread = [&]() {
    void* src = ctx_.AllocateGPUBuffer(kCopyBytes);
    void* dst = ctx_.AllocateGPUBuffer(kCopyBytes);
    if (src == nullptr || dst == nullptr) {
      ++submit_failures;
      if (src != nullptr) ctx_.Free(src);
      if (dst != nullptr) ctx_.Free(dst);
      setup_failed.store(true, std::memory_order_release);
      threads_ready.fetch_add(1, std::memory_order_acq_rel);
      return;
    }
    std::vector<uint8_t> pattern(kCopyBytes);
    for (size_t i = 0; i < kCopyBytes; ++i) pattern[i] = static_cast<uint8_t>((i * 5 + 0x11) & 0xFF);

    threads_ready.fetch_add(1, std::memory_order_acq_rel);
    while (threads_ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
    if (setup_failed.load(std::memory_order_acquire)) {
      // The other thread failed its own setup: free this thread's buffers
      // and return without entering the iteration loop.
      ctx_.Free(src);
      ctx_.Free(dst);
      return;
    }

    // Set on a timeout and never cleared, to avoid a use-after-free on a
    // buffer a still-pending dispatch might be writing.
    bool leak_buffers = false;

    for (int iter = 0; iter < kIterations; ++iter) {
      std::memcpy(src, pattern.data(), kCopyBytes);
      std::memset(dst, 0, kCopyBytes);

      hsa_signal_t signal;
      if (hsa_signal_create(1, 0, nullptr, &signal) != HSA_STATUS_SUCCESS) {
        ++submit_failures;
        continue;
      }

      // A scalar LINEAR op through the batch-copy API, which claims the same
      // BlitKernel object and kernarg ring thread 1's submissions use.
      hsa_amd_memory_copy_op_t copy_op;
      std::memset(&copy_op, 0, sizeof(copy_op));
      copy_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      copy_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
      copy_op.completion_signal = signal;
      copy_op.src = src;
      copy_op.src_agent = ctx_.gpu_agent;
      copy_op.dst = dst;
      copy_op.dst_agent = ctx_.gpu_agent;
      copy_op.size = kCopyBytes;

      if (hsa_amd_memory_async_batch_copy(&copy_op, 1, 0, nullptr) != HSA_STATUS_SUCCESS) {
        ++submit_failures;
        hsa_signal_destroy(signal);
        continue;
      }
      if (WaitForCompletion(signal, WaitTimeoutTicks(30)) != 0) {
        // Timed out: leak the signal and src/dst rather than destroy or
        // reuse buffers a still-running dispatch may write through.
        ++timeouts;
        leak_buffers = true;
        break;
      }
      hsa_signal_destroy(signal);

      if (std::memcmp(dst, pattern.data(), kCopyBytes) != 0) ++copy_mismatches;
    }

    if (!leak_buffers) {
      ctx_.Free(src);
      ctx_.Free(dst);
    }
  };

  std::thread t1(swap_and_broadcast_thread);
  std::thread t2(single_copy_thread);
  t1.join();
  t2.join();

  EXPECT_EQ(0u, submit_failures) << "one or more submissions failed outright; see stderr above";
  EXPECT_EQ(0u, timeouts) << "one or more waits timed out; the owning signal was leaked rather "
                          << "than destroyed since a dispatch may still have been running";
  EXPECT_EQ(0u, swap_mismatches)
      << "a swap entry did not hold its swapped pattern - a concurrent submitter likely "
      << "overwrote its kernarg or destination-list payload slot before it launched";
  EXPECT_EQ(0u, copy_mismatches)
      << "a single-dispatch D2D copy did not hold its source pattern - a concurrent "
      << "multi-dispatch submitter likely overwrote its kernarg slot before it launched";
  if (run_broadcast_arm) {
    EXPECT_EQ(0u, broadcast_mismatches)
        << "a broadcast destination did not hold the source pattern - a concurrent submitter "
        << "likely overwrote its kernarg or destination-list payload slot before it launched";
  } else {
    std::cout << "[   INFO   ] " << HsaTestContext::AgentName(ctx_.gpu_agent)
              << " reports a broadcast ceiling of " << max_broadcast_dests << ", below "
              << kDstPerDispatch << "; the broadcast arm is not covered on this agent"
              << std::endl;
  }
}

}  // namespace
