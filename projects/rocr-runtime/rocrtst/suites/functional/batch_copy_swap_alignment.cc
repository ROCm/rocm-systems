/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Contract: a LINEAR_SWAP whose operands are misaligned for the agent's native
// SDMA swap packet (64 bytes on gfx94x/gfx95x, 32 on gfx125x) is refused with
// INVALID_ARGUMENT by hsa_amd_memory_async_batch_copy[_v2] before ANY op of the
// batch is queued, and the same swap is served wherever the shader blit takes
// it (no native swap packet, or HSA_ENABLE_SDMA=0), since that path has no
// alignment constraint.
//
// Each case submits a two-op batch on one agent: a valid LINEAR copy, then the
// swap. Refusing the swap only at dispatch would leave the copy already queued
// against the shared completion signal, so on the native route the test checks
// that the signal, the copy's destination and every swap operand are all
// untouched. Cases cover:
//  - offset 16 (misaligned for every native packet) and 32 (misaligned only
//    for the 64-byte one), so the refusal follows the agent's own packet;
//  - offset 4, an arbitrary alignment the shader route must still serve;
//  - only operand A or only operand B misaligned, so both are checked;
//  - the list form, where only the second entry is misaligned, and a fully
//    aligned list, which the native route must accept.

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "common/common.h"
#include "common/copy_test_context.h"

namespace {

constexpr size_t kLinearSize = 4096;
constexpr size_t kSwapSize = 4096;
// Room past each swap operand's base so it can be offset off its alignment.
constexpr size_t kSlack = 256;
constexpr hsa_signal_value_t kNumOps = 2;
constexpr uint8_t kLinearPattern = 0xA5;
constexpr uint8_t kSwapAPatternBase = 0x10;
constexpr uint8_t kSwapBPatternBase = 0x20;
constexpr size_t kFailIndexSentinel = std::numeric_limits<size_t>::max() - 1;
// How long a refused case watches for a queued op to land. Far beyond a 4 KiB
// copy on hardware. It is a bound, not a fence: on an engine slow enough that a
// wrongly queued copy lands after it (e.g. a simulator), a regression could go
// unobserved, so a run there needs a longer window.
constexpr auto kObserveWindow = std::chrono::milliseconds(500);
constexpr auto kDrainBound = std::chrono::seconds(60);

enum class Api { kV1, kV2 };
enum class Form { kScalar, kList };

// Byte offsets of one swap entry's two operands from their aligned bases.
struct SwapEntry {
  size_t offset_a;
  size_t offset_b;
};

bool SdmaDisabledByEnvironment() {
  const char* value = getenv("HSA_ENABLE_SDMA");
  return value != nullptr && value[0] == '0' && value[1] == '\0';
}

// The native swap packet's operand alignment, as documented for
// hsa_amd_memory_async_batch_copy, or 0 where the agent has no native swap
// packet and the shader blit serves the swap.
size_t DocumentedNativeSwapAlignment(hsa_agent_t agent) {
  if (!AgentHasNativeSwap(agent)) return 0;
  char name[64] = {0};
  int major = 0;
  int minor = 0;
  if (hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS ||
      !ParseGfxVersion(name, &major, &minor))
    return 0;
  return major == 9 ? 64 : 32;
}

bool AllBytes(const void* p, size_t n, uint8_t value) {
  const uint8_t* bytes = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i)
    if (bytes[i] != value) return false;
  return true;
}

// Waits, bounded, for @p signal to drop to @p target or below.
bool WaitForAtMost(hsa_signal_t signal, hsa_signal_value_t target) {
  uint64_t freq = 0;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq);
  const auto deadline = std::chrono::steady_clock::now() + kDrainBound;
  hsa_signal_value_t value;
  do {
    value = hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, target + 1, freq,
                                      HSA_WAIT_STATE_BLOCKED);
  } while (value > target && std::chrono::steady_clock::now() < deadline);
  return value <= target;
}

// Lowest value @p signal shows while polled for kObserveWindow.
hsa_signal_value_t LowestDuringWindow(hsa_signal_t signal) {
  const auto end = std::chrono::steady_clock::now() + kObserveWindow;
  hsa_signal_value_t lowest = hsa_signal_load_scacquire(signal);
  while (std::chrono::steady_clock::now() < end) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    lowest = std::min(lowest, hsa_signal_load_scacquire(signal));
  }
  return lowest;
}

// After the call refused the batch, watches the signal over the window and
// returns the lowest value seen. Only the LINEAR op can have been queued ahead
// of a late refusal; if one was, waits for it before the buffers are freed and
// sets *leak if it does not finish in time.
hsa_signal_value_t ObserveAfterRefusal(hsa_signal_t signal, bool* leak) {
  const hsa_signal_value_t lowest = LowestDuringWindow(signal);
  if (lowest != kNumOps && !WaitForAtMost(signal, kNumOps - 1)) *leak = true;
  return lowest;
}

// Caller-owned operand arrays for the list form; v1 and v2 ops share field
// names, so one builder serves both.
struct SwapLists {
  std::vector<void*> a;
  std::vector<void*> b;
  std::vector<hsa_agent_t> agents;
  std::vector<size_t> sizes;
};

// Buffers are GPU-accessible system memory with the GPU as both agents. The
// LINEAR op may then take SDMA or the shader blit; either way it decrements the
// shared signal and writes lin_dst, which is all the refusal checks observe.
template <typename OpT>
void BuildOps(OpT (&ops)[2], uint32_t version, hsa_agent_t agent, hsa_signal_t signal,
              void* lin_src, void* lin_dst, Form form, SwapLists& lists) {
  memset(ops, 0, sizeof(ops));

  ops[0].version = version;
  ops[0].type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  ops[0].completion_signal = signal;
  ops[0].src = lin_src;
  ops[0].src_agent = agent;
  ops[0].dst = lin_dst;
  ops[0].dst_agent = agent;
  ops[0].size = kLinearSize;

  ops[1].version = version;
  ops[1].type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
  ops[1].completion_signal = signal;
  ops[1].src_agent = agent;
  if (form == Form::kScalar) {
    ops[1].src = lists.a[0];
    ops[1].dst = lists.b[0];
    ops[1].dst_agent = agent;
    ops[1].src_size = kSwapSize;
    ops[1].dst_size = kSwapSize;
  } else {
    ops[1].num_entries = static_cast<decltype(ops[1].num_entries)>(lists.a.size());
    ops[1].src_list = lists.a.data();
    ops[1].dst_list = lists.b.data();
    ops[1].dst_agent_list = lists.agents.data();
    ops[1].size_list = lists.sizes.data();
  }
}

}  // namespace

class BatchCopySwapAlignment : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_TRUE(ctx_.HasGPUAgent()) << "No GPU agent with a usable pool found";
    ASSERT_TRUE(ctx_.HasCPUAgent()) << "No CPU agent with a usable pool found";
    // Prefer an agent with a native swap packet: only there can the refusal
    // be observed; elsewhere every case takes the shader path.
    ctx_.SelectGPUAgentIf(AgentHasNativeSwap);
  }

  void RunCase(Api api, Form form, const std::vector<SwapEntry>& entries);

  HsaTestContext ctx_;
};

void BatchCopySwapAlignment::RunCase(Api api, Form form, const std::vector<SwapEntry>& entries) {
  const hsa_agent_t agent = ctx_.gpu_agent;
  const size_t native_align =
      SdmaDisabledByEnvironment() ? 0 : DocumentedNativeSwapAlignment(agent);
  bool any_misaligned = false;
  for (const SwapEntry& e : entries)
    if (native_align != 0 && (e.offset_a % native_align != 0 || e.offset_b % native_align != 0))
      any_misaligned = true;
  const bool expect_refusal = any_misaligned;

  if (native_align == 0 && !SwapShaderBuiltForAgent(agent)) {
    rocrtst::SkipCurrentTest(
        "Swap would take the shader blit, which is not built for this agent's ISA.");
    return;
  }

  std::cout << "  [agent] " << HsaTestContext::AgentName(agent) << ", "
            << (form == Form::kScalar ? "scalar" : "list") << " swap, offsets";
  for (const SwapEntry& e : entries) std::cout << " (A+" << e.offset_a << ", B+" << e.offset_b << ")";
  std::cout << " -> "
            << (native_align == 0 ? std::string("shader blit (any alignment): must succeed")
                : expect_refusal
                    ? "native packet (" + std::to_string(native_align) +
                          "-byte): must be refused up front"
                    : "native packet (" + std::to_string(native_align) +
                          "-byte, aligned): must succeed")
            << std::endl;

  const size_t n = entries.size();
  void* lin_src = ctx_.AllocateGPUBuffer(kLinearSize);
  void* lin_dst = ctx_.AllocateGPUBuffer(kLinearSize);
  std::vector<void*> base_a(n, nullptr), base_b(n, nullptr);
  bool setup_ok = lin_src != nullptr && lin_dst != nullptr;
  for (size_t i = 0; i < n; ++i) {
    base_a[i] = ctx_.AllocateGPUBuffer(kSwapSize + kSlack);
    base_b[i] = ctx_.AllocateGPUBuffer(kSwapSize + kSlack);
    setup_ok = setup_ok && base_a[i] != nullptr && base_b[i] != nullptr;
  }
  hsa_signal_t signal = {0};
  setup_ok = setup_ok && hsa_signal_create(kNumOps, 0, nullptr, &signal) == HSA_STATUS_SUCCESS;

  // Left allocated if an op may still be touching it: freeing memory an
  // engine is writing is worse than leaking it from a failed test.
  bool leak = false;
  auto cleanup = [&]() {
    if (leak) {
      std::cout << "  [cleanup] work may still be in flight; leaking buffers and signal"
                << std::endl;
      return;
    }
    if (signal.handle != 0) hsa_signal_destroy(signal);
    ctx_.Free(lin_src);
    ctx_.Free(lin_dst);
    for (size_t i = 0; i < n; ++i) {
      ctx_.Free(base_a[i]);
      ctx_.Free(base_b[i]);
    }
  };
  if (!setup_ok) {
    cleanup();
    FAIL() << "Buffer or signal allocation failed";
  }
  // The offsets only mean what the case claims if the bases are aligned to
  // every native packet's requirement.
  for (size_t i = 0; i < n; ++i) {
    if ((reinterpret_cast<uintptr_t>(base_a[i]) | reinterpret_cast<uintptr_t>(base_b[i])) % 64 !=
        0) {
      cleanup();
      FAIL() << "Pool allocation not 64-byte aligned; offsets would be meaningless";
    }
  }

  SwapLists lists;
  for (size_t i = 0; i < n; ++i) {
    lists.a.push_back(static_cast<char*>(base_a[i]) + entries[i].offset_a);
    lists.b.push_back(static_cast<char*>(base_b[i]) + entries[i].offset_b);
    lists.agents.push_back(agent);
    lists.sizes.push_back(kSwapSize);
    memset(lists.a[i], kSwapAPatternBase + i, kSwapSize);
    memset(lists.b[i], kSwapBPatternBase + i, kSwapSize);
  }
  memset(lin_src, kLinearPattern, kLinearSize);
  memset(lin_dst, 0, kLinearSize);

  hsa_status_t status;
  size_t fail_index = kFailIndexSentinel;
  if (api == Api::kV1) {
    hsa_amd_memory_copy_op_t ops[2];
    BuildOps(ops, HSA_AMD_MEMORY_COPY_OP_VERSION, agent, signal, lin_src, lin_dst, form, lists);
    status = hsa_amd_memory_async_batch_copy(ops, 2, 0, nullptr);
  } else {
    hsa_amd_memory_copy_op_v2_t ops[2];
    BuildOps(ops, HSA_AMD_MEMORY_COPY_OP_V2_VERSION, agent, signal, lin_src, lin_dst, form,
             lists);
    status = hsa_amd_memory_async_batch_copy_v2(ops, 2, 0, nullptr, &fail_index);
  }

  if (expect_refusal) {
    EXPECT_EQ(status, HSA_STATUS_ERROR_INVALID_ARGUMENT)
        << "misaligned native swap was not refused";
    if (status == HSA_STATUS_SUCCESS) {
      // Accepted anyway: drain everything before the buffers are freed.
      leak = !WaitForAtMost(signal, 0);
    } else {
      // A copy queued ahead of a late refusal lands within microseconds;
      // watch the signal over a window rather than sample it once.
      const hsa_signal_value_t lowest = ObserveAfterRefusal(signal, &leak);
      EXPECT_EQ(lowest, kNumOps)
          << "an op of the refused batch was queued (completion signal decremented)";
      EXPECT_TRUE(AllBytes(lin_dst, kLinearSize, 0))
          << "the LINEAR op ahead of the refused swap was executed";
      for (size_t i = 0; i < n; ++i) {
        EXPECT_TRUE(AllBytes(lists.a[i], kSwapSize, kSwapAPatternBase + i))
            << "swap entry " << i << " operand A modified";
        EXPECT_TRUE(AllBytes(lists.b[i], kSwapSize, kSwapBPatternBase + i))
            << "swap entry " << i << " operand B modified";
      }
      if (api == Api::kV2)
        EXPECT_EQ(fail_index, kFailIndexSentinel)
            << "fail_index must be untouched on a validation error";
    }
  } else {
    EXPECT_EQ(status, HSA_STATUS_SUCCESS) << "swap the route can serve was refused";
    if (status != HSA_STATUS_SUCCESS) {
      // Refused anyway, possibly at dispatch after the LINEAR op was queued.
      ObserveAfterRefusal(signal, &leak);
    } else {
      const bool done = WaitForAtMost(signal, 0);
      EXPECT_TRUE(done) << "batch did not complete within the drain bound";
      leak = !done;
      if (done) {
        EXPECT_TRUE(AllBytes(lin_dst, kLinearSize, kLinearPattern)) << "LINEAR op data wrong";
        for (size_t i = 0; i < n; ++i) {
          EXPECT_TRUE(AllBytes(lists.a[i], kSwapSize, kSwapBPatternBase + i))
              << "swap entry " << i << " operand A not exchanged";
          EXPECT_TRUE(AllBytes(lists.b[i], kSwapSize, kSwapAPatternBase + i))
              << "swap entry " << i << " operand B not exchanged";
        }
      }
    }
  }

  // A failing case may have exposed a regression whose work is still in flight
  // beyond what the checks above could observe; do not free under it.
  if (HasFailure()) leak = true;
  cleanup();
}

// Both operands off by the same amount.
TEST_F(BatchCopySwapAlignment, V1_Offset16) { RunCase(Api::kV1, Form::kScalar, {{16, 16}}); }
TEST_F(BatchCopySwapAlignment, V1_Offset32) { RunCase(Api::kV1, Form::kScalar, {{32, 32}}); }
TEST_F(BatchCopySwapAlignment, V2_Offset16) { RunCase(Api::kV2, Form::kScalar, {{16, 16}}); }
TEST_F(BatchCopySwapAlignment, V2_Offset32) { RunCase(Api::kV2, Form::kScalar, {{32, 32}}); }
// An arbitrary alignment: refused natively, served by the shader route.
TEST_F(BatchCopySwapAlignment, V1_Offset4) { RunCase(Api::kV1, Form::kScalar, {{4, 4}}); }
// Only one operand misaligned: each side must be checked on its own.
TEST_F(BatchCopySwapAlignment, V1_OnlyAOffset16) { RunCase(Api::kV1, Form::kScalar, {{16, 0}}); }
TEST_F(BatchCopySwapAlignment, V1_OnlyBOffset16) { RunCase(Api::kV1, Form::kScalar, {{0, 16}}); }
// List form, first entry aligned: a later misaligned entry must still refuse.
TEST_F(BatchCopySwapAlignment, V1_List_SecondEntryAOffset16) {
  RunCase(Api::kV1, Form::kList, {{0, 0}, {16, 0}});
}
TEST_F(BatchCopySwapAlignment, V2_List_SecondEntryBOffset16) {
  RunCase(Api::kV2, Form::kList, {{0, 0}, {0, 16}});
}
// List form fully aligned (64 B suits every native packet): must be accepted,
// so the per-entry check does not over-refuse.
TEST_F(BatchCopySwapAlignment, V1_List_AllAligned) {
  RunCase(Api::kV1, Form::kList, {{0, 0}, {64, 64}});
}
