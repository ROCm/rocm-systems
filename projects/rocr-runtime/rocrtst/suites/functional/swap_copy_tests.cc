/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Tests for HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, which exchanges the contents
// of two buffers: A <-> B.

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>

#include "gtest/gtest.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "common/hsatimer.h"

// HsaTestContext: minimal standalone HSA setup, see the header.
#include "common/copy_test_context.h"

// =============================================================================
// SwapCopyTestUtils: Helper functions for swap copy tests
// =============================================================================

class SwapCopyTestUtils {
 public:
  // Fill buffer with a specific pattern based on buffer identity
  static void FillPatternA(void* buffer, size_t size) {
    uint8_t* ptr = static_cast<uint8_t*>(buffer);
    for (size_t i = 0; i < size; ++i) {
      ptr[i] = static_cast<uint8_t>((i * 7 + 0xAA) & 0xFF);
    }
  }

  static void FillPatternB(void* buffer, size_t size) {
    uint8_t* ptr = static_cast<uint8_t*>(buffer);
    for (size_t i = 0; i < size; ++i) {
      ptr[i] = static_cast<uint8_t>((i * 13 + 0x55) & 0xFF);
    }
  }

  // Create reference patterns for verification
  static std::vector<uint8_t> CreatePatternA(size_t size) {
    std::vector<uint8_t> pattern(size);
    for (size_t i = 0; i < size; ++i) {
      pattern[i] = static_cast<uint8_t>((i * 7 + 0xAA) & 0xFF);
    }
    return pattern;
  }

  static std::vector<uint8_t> CreatePatternB(size_t size) {
    std::vector<uint8_t> pattern(size);
    for (size_t i = 0; i < size; ++i) {
      pattern[i] = static_cast<uint8_t>((i * 13 + 0x55) & 0xFF);
    }
    return pattern;
  }

  // Verify buffer matches expected pattern
  static bool VerifyPattern(const void* buffer, const std::vector<uint8_t>& expected,
                            const char* buffer_name) {
    const uint8_t* ptr = static_cast<const uint8_t*>(buffer);
    size_t size = expected.size();
    bool match = true;

    for (size_t i = 0; i < size; ++i) {
      if (ptr[i] != expected[i]) {
        if (match) {
          std::cout << "  [" << buffer_name << "] First mismatch at offset " << i << ": expected=0x"
                    << std::hex << static_cast<int>(expected[i]) << ", actual=0x"
                    << static_cast<int>(ptr[i]) << std::dec << std::endl;
        }
        match = false;
        break;
      }
    }

    if (match) {
      std::cout << "  [" << buffer_name << "] [PASS] Pattern verified (" << size << " bytes)"
                << std::endl;
    }
    return match;
  }
};

// =============================================================================
// Convenience wrapper: hsa_amd_memory_swap_copy
// =============================================================================

// No null or zero-size screen of its own, so negative tests reach the
// runtime's own validation instead of being answered here.
static inline hsa_status_t hsa_amd_memory_swap_copy(void* buf_a, hsa_agent_t agent_a, void* buf_b,
                                                    hsa_agent_t agent_b, size_t size,
                                                    uint32_t num_dep_signals,
                                                    const hsa_signal_t* dep_signals,
                                                    hsa_signal_t out_signal) {
  hsa_amd_memory_copy_op_t op;
  memset(&op, 0, sizeof(op));

  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
  op.num_entries = 0;  // Single swap (not multi-swap)
  op.traffic_class = 0;
  op.completion_signal = out_signal;
  op.src = buf_a;
  op.src_agent = agent_a;
  op.dst = buf_b;
  op.dst_agent = agent_b;
  // For SWAP: use src_size/dst_size union members (both must be non-zero)
  op.src_size = size;
  op.dst_size = size;  // For symmetric swap, both sizes are equal

  return hsa_amd_memory_async_batch_copy(&op, 1, num_dep_signals, dep_signals);
}

// =============================================================================
// Engine arm
// =============================================================================

// Whether HSA_ENABLE_SDMA forces the shader-blit fallback path.
static bool SdmaDisabledByEnvironment() {
  const char* value = getenv("HSA_ENABLE_SDMA");
  return value != nullptr && value[0] == '0' && value[1] == '\0';
}


// Gated on the ISA/DMA capability fact, never on a submission outcome, so an
// operational failure still fails the test instead of reading as a skip.
#define SKIP_IF_SWAP_UNSUPPORTED()                                                      \
  do {                                                                                  \
    if (!SwapCopyIndependentlySupported(ctx_.gpu_agent)) {                              \
      rocrtst::SkipCurrentTest(                                                         \
          "This agent's ISA family has no SwapCopy shader and its DMA engine has no "   \
          "swap packet: absent hardware/build support, not an operational failure.");   \
      return;                                                                           \
    }                                                                                   \
  } while (0)

// =============================================================================
// Test Fixture
// =============================================================================

class SwapCopyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // HsaTestContext initializes HSA and finds agents/pools in constructor
    ASSERT_TRUE(ctx_.HasGPUAgent()) << "No GPU agent found";

    // Prefer an agent with a native swap packet so both arms of an
    // HSA_ENABLE_SDMA A/B actually exercise different engines.
    ctx_.SelectGPUAgentIf(AgentHasNativeSwap);
    ASSERT_TRUE(ctx_.HasGPUAgent()) << "No GPU agent with a usable pool found";

    // Report which engine the routing decision selects.
    const bool native_swap = AgentHasNativeSwap(ctx_.gpu_agent);
    std::cout << "  [agent] " << HsaTestContext::AgentName(ctx_.gpu_agent) << " selected from "
              << ctx_.all_gpu_agents.size() << " discovered GPU agent(s)" << std::endl;
    std::cout << "  [engine] HSA_ENABLE_SDMA="
              << (getenv("HSA_ENABLE_SDMA") ? getenv("HSA_ENABLE_SDMA") : "<unset>")
              << ", agent DMA swap packet " << (native_swap ? "present" : "absent")
              << " -> swap served by "
              << ((native_swap && !SdmaDisabledByEnvironment()) ? "DMA engine" : "shader blit")
              << std::endl;
  }

  void TearDown() override {
    // HsaTestContext destructor handles cleanup
  }

  HsaTestContext ctx_;
};

// =============================================================================
//
// =============================================================================
TEST_F(SwapCopyTest, TC_SWAP_001_BasicSwapSmall) {
  SKIP_IF_SWAP_UNSUPPORTED();

  std::cout << "\n=== Basic Swap Copy (4KB) ===" << std::endl;

  const size_t kSize = 4096;

  // Allocate buffers
  void* buf_a = ctx_.AllocateGPUBuffer(kSize);
  void* buf_b = ctx_.AllocateGPUBuffer(kSize);
  ASSERT_NE(nullptr, buf_a);
  ASSERT_NE(nullptr, buf_b);

  // Initialize with distinct patterns
  SwapCopyTestUtils::FillPatternA(buf_a, kSize);
  SwapCopyTestUtils::FillPatternB(buf_b, kSize);

  // Save expected patterns (swapped)
  auto expected_a = SwapCopyTestUtils::CreatePatternB(kSize);  // A should have B's pattern
  auto expected_b = SwapCopyTestUtils::CreatePatternA(kSize);  // B should have A's pattern

  // Create completion signal
  hsa_signal_t signal;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

  // Perform swap
  hsa_status_t status = hsa_amd_memory_swap_copy(buf_a, ctx_.gpu_agent, buf_b, ctx_.gpu_agent,
                                                 kSize, 0, nullptr, signal);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status) << "Swap copy submission failed";

  // Wait for completion
  ASSERT_EQ(0, WaitForCompletion(signal, WaitTimeoutTicks()))
      << "swap did not complete within the timeout";

  // Verify swap occurred correctly
  EXPECT_TRUE(
      SwapCopyTestUtils::VerifyPattern(buf_a, expected_a, "Buffer A (should have B's data)"));
  EXPECT_TRUE(
      SwapCopyTestUtils::VerifyPattern(buf_b, expected_b, "Buffer B (should have A's data)"));

  // Cleanup
  hsa_signal_destroy(signal);
  ctx_.Free(buf_a);
  ctx_.Free(buf_b);
}

// =============================================================================
//
// =============================================================================
TEST_F(SwapCopyTest, TC_SWAP_002_VariousSizes) {
  SKIP_IF_SWAP_UNSUPPORTED();

  std::cout << "\n=== Various Buffer Sizes ===" << std::endl;

  std::vector<size_t> sizes = {1, 16, 256, 4096, 65536, 1024 * 1024};

  const uint64_t wait_timeout = WaitTimeoutTicks();

  for (size_t size : sizes) {
    std::cout << "  Testing size: " << size << " bytes" << std::endl;

    void* buf_a = ctx_.AllocateGPUBuffer(size);
    void* buf_b = ctx_.AllocateGPUBuffer(size);
    ASSERT_NE(nullptr, buf_a);
    ASSERT_NE(nullptr, buf_b);

    SwapCopyTestUtils::FillPatternA(buf_a, size);
    SwapCopyTestUtils::FillPatternB(buf_b, size);

    auto expected_a = SwapCopyTestUtils::CreatePatternB(size);
    auto expected_b = SwapCopyTestUtils::CreatePatternA(size);

    hsa_signal_t signal;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

    hsa_status_t status = hsa_amd_memory_swap_copy(buf_a, ctx_.gpu_agent, buf_b, ctx_.gpu_agent,
                                                   size, 0, nullptr, signal);
    ASSERT_EQ(HSA_STATUS_SUCCESS, status);

    ASSERT_EQ(0, WaitForCompletion(signal, wait_timeout))
        << "size=" << size << ": swap did not complete within the timeout";

    EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_a, expected_a, "A"));
    EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_b, expected_b, "B"));

    hsa_signal_destroy(signal);
    ctx_.Free(buf_a);
    ctx_.Free(buf_b);
  }
}

// =============================================================================
//
// =============================================================================
TEST_F(SwapCopyTest, TC_SWAP_003_UnalignedSizes) {
  SKIP_IF_SWAP_UNSUPPORTED();

  std::cout << "\n=== Unaligned Buffer Sizes ===" << std::endl;

  // Test sizes that are not multiples of 16 (shader vectorization boundary)
  std::vector<size_t> sizes = {7, 13, 33, 127, 1000, 4097, 65537};

  const uint64_t wait_timeout = WaitTimeoutTicks();

  for (size_t size : sizes) {
    std::cout << "  Testing unaligned size: " << size << " bytes" << std::endl;

    void* buf_a = ctx_.AllocateGPUBuffer(size);
    void* buf_b = ctx_.AllocateGPUBuffer(size);
    ASSERT_NE(nullptr, buf_a);
    ASSERT_NE(nullptr, buf_b);

    SwapCopyTestUtils::FillPatternA(buf_a, size);
    SwapCopyTestUtils::FillPatternB(buf_b, size);

    auto expected_a = SwapCopyTestUtils::CreatePatternB(size);
    auto expected_b = SwapCopyTestUtils::CreatePatternA(size);

    hsa_signal_t signal;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

    hsa_status_t status = hsa_amd_memory_swap_copy(buf_a, ctx_.gpu_agent, buf_b, ctx_.gpu_agent,
                                                   size, 0, nullptr, signal);
    ASSERT_EQ(HSA_STATUS_SUCCESS, status);

    ASSERT_EQ(0, WaitForCompletion(signal, wait_timeout))
        << "size=" << size << ": swap did not complete within the timeout";

    EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_a, expected_a, "A"));
    EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_b, expected_b, "B"));

    hsa_signal_destroy(signal);
    ctx_.Free(buf_a);
    ctx_.Free(buf_b);
  }
}

// =============================================================================
//
// =============================================================================
TEST_F(SwapCopyTest, TC_SWAP_004_LargeBuffer) {
  SKIP_IF_SWAP_UNSUPPORTED();

  std::cout << "\n=== Large Buffer Swap (100MB) ===" << std::endl;

  const size_t kSize = 100 * 1024 * 1024;  // 100MB

  void* buf_a = ctx_.AllocateGPUBuffer(kSize);
  void* buf_b = ctx_.AllocateGPUBuffer(kSize);
  ASSERT_NE(nullptr, buf_a);
  ASSERT_NE(nullptr, buf_b);

  // Fill with simple patterns for large buffers
  memset(buf_a, 0xAA, kSize);
  memset(buf_b, 0x55, kSize);

  hsa_signal_t signal;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

  const uint64_t wait_timeout = WaitTimeoutTicks();

  auto start = std::chrono::high_resolution_clock::now();

  hsa_status_t status = hsa_amd_memory_swap_copy(buf_a, ctx_.gpu_agent, buf_b, ctx_.gpu_agent,
                                                 kSize, 0, nullptr, signal);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status);

  ASSERT_EQ(0, WaitForCompletion(signal, wait_timeout))
      << "large-buffer swap did not complete within the timeout";

  auto end = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

  std::cout << "  Swap completed in " << duration.count() << " ms" << std::endl;
  std::cout << "  Effective bandwidth: "
            << (2.0 * kSize / (1024.0 * 1024.0 * 1024.0)) / (duration.count() / 1000.0) << " GB/s"
            << std::endl;

  // Verify swap (spot check)
  const uint8_t* ptr_a = static_cast<const uint8_t*>(buf_a);
  const uint8_t* ptr_b = static_cast<const uint8_t*>(buf_b);

  bool swap_correct = true;
  for (size_t i = 0; i < 1000 && swap_correct; ++i) {
    if (ptr_a[i] != 0x55 || ptr_b[i] != 0xAA) {
      swap_correct = false;
    }
  }
  // Check end of buffers too
  for (size_t i = kSize - 1000; i < kSize && swap_correct; ++i) {
    if (ptr_a[i] != 0x55 || ptr_b[i] != 0xAA) {
      swap_correct = false;
    }
  }

  EXPECT_TRUE(swap_correct) << "Large buffer swap data verification failed";

  hsa_signal_destroy(signal);
  ctx_.Free(buf_a);
  ctx_.Free(buf_b);
}

// =============================================================================
//
// =============================================================================
TEST_F(SwapCopyTest, TC_SWAP_005_DoubleSwapRestoresOriginal) {
  SKIP_IF_SWAP_UNSUPPORTED();

  std::cout << "\n=== Double Swap Restores Original ===" << std::endl;

  const size_t kSize = 8192;

  void* buf_a = ctx_.AllocateGPUBuffer(kSize);
  void* buf_b = ctx_.AllocateGPUBuffer(kSize);
  ASSERT_NE(nullptr, buf_a);
  ASSERT_NE(nullptr, buf_b);

  // Initialize and save original patterns
  SwapCopyTestUtils::FillPatternA(buf_a, kSize);
  SwapCopyTestUtils::FillPatternB(buf_b, kSize);

  auto original_a = SwapCopyTestUtils::CreatePatternA(kSize);
  auto original_b = SwapCopyTestUtils::CreatePatternB(kSize);

  hsa_signal_t signal;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

  const uint64_t wait_timeout = WaitTimeoutTicks();

  // First swap
  std::cout << "  Performing first swap..." << std::endl;
  hsa_status_t status = hsa_amd_memory_swap_copy(buf_a, ctx_.gpu_agent, buf_b, ctx_.gpu_agent,
                                                 kSize, 0, nullptr, signal);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status);
  ASSERT_EQ(0, WaitForCompletion(signal, wait_timeout))
      << "first swap did not complete within the timeout";

  // Second swap (should restore original)
  std::cout << "  Performing second swap..." << std::endl;
  hsa_signal_store_relaxed(signal, 1);
  status = hsa_amd_memory_swap_copy(buf_a, ctx_.gpu_agent, buf_b, ctx_.gpu_agent, kSize, 0, nullptr,
                                    signal);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status);
  ASSERT_EQ(0, WaitForCompletion(signal, wait_timeout))
      << "second swap did not complete within the timeout";

  // Verify buffers are back to original
  EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_a, original_a, "A (should be original)"));
  EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_b, original_b, "B (should be original)"));

  hsa_signal_destroy(signal);
  ctx_.Free(buf_a);
  ctx_.Free(buf_b);
}

// =============================================================================
//
// =============================================================================
TEST_F(SwapCopyTest, TC_SWAP_006_SignalDependencies) {
  SKIP_IF_SWAP_UNSUPPORTED();

  std::cout << "\n=== Signal Dependency Handling ===" << std::endl;

  const size_t kSize = 4096;

  void* buf_a = ctx_.AllocateGPUBuffer(kSize);
  void* buf_b = ctx_.AllocateGPUBuffer(kSize);
  ASSERT_NE(nullptr, buf_a);
  ASSERT_NE(nullptr, buf_b);

  SwapCopyTestUtils::FillPatternA(buf_a, kSize);
  SwapCopyTestUtils::FillPatternB(buf_b, kSize);

  auto expected_a = SwapCopyTestUtils::CreatePatternB(kSize);
  auto expected_b = SwapCopyTestUtils::CreatePatternA(kSize);

  // Create dependency signal (initially blocked)
  hsa_signal_t dep_signal;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &dep_signal));

  // Create completion signal
  hsa_signal_t out_signal;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &out_signal));

  // Submit swap with dependency
  std::cout << "  Submitting swap with blocked dependency signal..." << std::endl;
  hsa_status_t status = hsa_amd_memory_swap_copy(buf_a, ctx_.gpu_agent, buf_b, ctx_.gpu_agent,
                                                 kSize, 1, &dep_signal, out_signal);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status);

  // Assert unresolved, not a specific value: a fan-out submission can raise
  // the count above its initial value before any contributor decrements it.
  hsa_signal_value_t val = hsa_signal_load_relaxed(out_signal);
  EXPECT_NE(0, val) << "Swap should not have completed yet";

  // With the dependency still blocked, neither buffer should have moved.
  EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_a, expected_b,
                                               "A (still original, dep blocked)"));
  EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_b, expected_a,
                                               "B (still original, dep blocked)"));

  // Release dependency
  std::cout << "  Releasing dependency signal..." << std::endl;
  hsa_signal_store_relaxed(dep_signal, 0);

  // Wait for completion
  ASSERT_EQ(0, WaitForCompletion(out_signal, WaitTimeoutTicks()))
      << "swap did not complete within the timeout after the dependency was released";

  std::cout << "  Swap completed after dependency released" << std::endl;

  // Verify swap
  EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_a, expected_a, "A"));
  EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_b, expected_b, "B"));

  hsa_signal_destroy(dep_signal);
  hsa_signal_destroy(out_signal);
  ctx_.Free(buf_a);
  ctx_.Free(buf_b);
}

// =============================================================================
//
// =============================================================================
TEST_F(SwapCopyTest, TC_SWAP_007_NullPointerValidation) {
  std::cout << "\n=== Null Pointer Validation ===" << std::endl;

  const size_t kSize = 4096;
  void* valid_buf = ctx_.AllocateGPUBuffer(kSize);
  ASSERT_NE(nullptr, valid_buf);

  // A real signal, so the rejection under test is the pointer check and not
  // the completion-signal check that precedes it.
  hsa_signal_t signal;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

  // Test null buf_a
  std::cout << "  Testing null buf_a..." << std::endl;
  hsa_status_t status = hsa_amd_memory_swap_copy(nullptr, ctx_.gpu_agent, valid_buf, ctx_.gpu_agent,
                                                 kSize, 0, nullptr, signal);
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, status);

  // Test null buf_b
  std::cout << "  Testing null buf_b..." << std::endl;
  status = hsa_amd_memory_swap_copy(valid_buf, ctx_.gpu_agent, nullptr, ctx_.gpu_agent, kSize, 0,
                                    nullptr, signal);
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, status);

  // Test both null
  std::cout << "  Testing both null..." << std::endl;
  status = hsa_amd_memory_swap_copy(nullptr, ctx_.gpu_agent, nullptr, ctx_.gpu_agent, kSize, 0,
                                    nullptr, signal);
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, status);

  std::cout << "  [PASS] Null pointer validation passed" << std::endl;

  hsa_signal_destroy(signal);
  ctx_.Free(valid_buf);
}

// =============================================================================
//
// =============================================================================
TEST_F(SwapCopyTest, TC_SWAP_008_ZeroSizeHandling) {
  std::cout << "\n=== Zero Size Handling ===" << std::endl;

  const size_t kSize = 4096;
  void* buf_a = ctx_.AllocateGPUBuffer(kSize);
  void* buf_b = ctx_.AllocateGPUBuffer(kSize);
  ASSERT_NE(nullptr, buf_a);
  ASSERT_NE(nullptr, buf_b);

  // A valid signal, so the rejection under test is the size check.
  hsa_signal_t signal;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

  std::cout << "  Testing size = 0..." << std::endl;
  hsa_status_t status =
      hsa_amd_memory_swap_copy(buf_a, ctx_.gpu_agent, buf_b, ctx_.gpu_agent, 0, 0, nullptr, signal);
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, status);

  std::cout << "  [PASS] Zero size validation passed" << std::endl;

  hsa_signal_destroy(signal);
  ctx_.Free(buf_a);
  ctx_.Free(buf_b);
}

// =============================================================================
//
// =============================================================================
TEST_F(SwapCopyTest, TC_SWAP_009_SameBuffer) {
  SKIP_IF_SWAP_UNSUPPORTED();

  std::cout << "\n=== Same Buffer (src == dst) ===" << std::endl;

  const size_t kSize = 4096;
  void* buf = ctx_.AllocateGPUBuffer(kSize);
  ASSERT_NE(nullptr, buf);

  // Fill with pattern
  SwapCopyTestUtils::FillPatternA(buf, kSize);
  auto original = SwapCopyTestUtils::CreatePatternA(kSize);

  hsa_signal_t signal;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

  // A swap naming one buffer twice is accepted and dispatched like any other.
  std::cout << "  Swapping buffer with itself..." << std::endl;
  hsa_status_t status =
      hsa_amd_memory_swap_copy(buf, ctx_.gpu_agent, buf, ctx_.gpu_agent, kSize, 0, nullptr, signal);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status) << "Same-buffer swap submission failed";

  ASSERT_EQ(0, WaitForCompletion(signal, WaitTimeoutTicks()))
      << "same-buffer swap did not complete within the timeout";

  // Exchanging a buffer with itself writes each byte back over its own value,
  // so the contents must be bit-identical to what was written before the swap.
  EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf, original, "Buffer (should be unchanged)"));

  hsa_signal_destroy(signal);
  ctx_.Free(buf);
}

// =============================================================================
//
// =============================================================================
TEST_F(SwapCopyTest, TC_SWAP_010_ChainedSwaps) {
  SKIP_IF_SWAP_UNSUPPORTED();

  std::cout << "\n=== Chained Swaps (A<->B, B<->C, C<->A) ===" << std::endl;

  const size_t kSize = 4096;

  void* buf_a = ctx_.AllocateGPUBuffer(kSize);
  void* buf_b = ctx_.AllocateGPUBuffer(kSize);
  void* buf_c = ctx_.AllocateGPUBuffer(kSize);
  ASSERT_NE(nullptr, buf_a);
  ASSERT_NE(nullptr, buf_b);
  ASSERT_NE(nullptr, buf_c);

  // Initialize: A=0xAA, B=0xBB, C=0xCC
  memset(buf_a, 0xAA, kSize);
  memset(buf_b, 0xBB, kSize);
  memset(buf_c, 0xCC, kSize);

  hsa_signal_t signal;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

  const uint64_t wait_timeout = WaitTimeoutTicks();

  // Swap A <-> B: A=0xBB, B=0xAA, C=0xCC
  std::cout << "  Step 1: A <-> B" << std::endl;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_amd_memory_swap_copy(buf_a, ctx_.gpu_agent, buf_b, ctx_.gpu_agent, kSize, 0,
                                     nullptr, signal));
  ASSERT_EQ(0, WaitForCompletion(signal, wait_timeout))
      << "step 1 (A<->B) did not complete within the timeout";

  // Swap B <-> C: A=0xBB, B=0xCC, C=0xAA
  std::cout << "  Step 2: B <-> C" << std::endl;
  hsa_signal_store_relaxed(signal, 1);
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_amd_memory_swap_copy(buf_b, ctx_.gpu_agent, buf_c, ctx_.gpu_agent, kSize, 0,
                                     nullptr, signal));
  ASSERT_EQ(0, WaitForCompletion(signal, wait_timeout))
      << "step 2 (B<->C) did not complete within the timeout";

  // Swap C <-> A: A=0xAA, B=0xCC, C=0xBB
  std::cout << "  Step 3: C <-> A" << std::endl;
  hsa_signal_store_relaxed(signal, 1);
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_amd_memory_swap_copy(buf_c, ctx_.gpu_agent, buf_a, ctx_.gpu_agent, kSize, 0,
                                     nullptr, signal));
  ASSERT_EQ(0, WaitForCompletion(signal, wait_timeout))
      << "step 3 (C<->A) did not complete within the timeout";

  // Final state: A=0xAA, B=0xCC, C=0xBB (cyclic rotation)
  const uint8_t* ptr_a = static_cast<const uint8_t*>(buf_a);
  const uint8_t* ptr_b = static_cast<const uint8_t*>(buf_b);
  const uint8_t* ptr_c = static_cast<const uint8_t*>(buf_c);

  bool correct = true;
  for (size_t i = 0; i < kSize && correct; ++i) {
    if (ptr_a[i] != 0xAA || ptr_b[i] != 0xCC || ptr_c[i] != 0xBB) {
      correct = false;
    }
  }

  EXPECT_TRUE(correct) << "Chained swap result incorrect";
  if (correct) {
    std::cout << "  [PASS] Chained swaps verified: A=0xAA, B=0xCC, C=0xBB" << std::endl;
  }

  hsa_signal_destroy(signal);
  ctx_.Free(buf_a);
  ctx_.Free(buf_b);
  ctx_.Free(buf_c);
}

// =============================================================================
// Shader Fallback Path
// =============================================================================
TEST_F(SwapCopyTest, TC_SWAP_011_ShaderFallbackPath) {
  SKIP_IF_SWAP_UNSUPPORTED();

  if (!SdmaDisabledByEnvironment() && AgentHasNativeSwap(ctx_.gpu_agent)) {
    rocrtst::SkipCurrentTest(
        "This agent's DMA engine issues the swap packet itself and HSA_ENABLE_SDMA is not 0, so "
        "the shader blit is not reached. Re-run with HSA_ENABLE_SDMA=0 to cover the fallback.");
    return;
  }

  std::cout << "\n=== Shader Fallback Path (SDMA disabled) ===" << std::endl;

  // Sizes chosen to drive each phase of the shader: under one 16-byte chunk per
  // workitem, across the unrolled body, and three that leave a byte remainder
  // so the tail loop runs with 1, 9 and 15 bytes left over.
  const size_t kSizes[] = {16, 4096, 4096 + 1, 65536 + 9, 1048576 + 15};

  const uint64_t wait_timeout = WaitTimeoutTicks();

  for (size_t size : kSizes) {
    std::cout << "  Size " << size << " bytes" << std::endl;

    void* buf_a = ctx_.AllocateGPUBuffer(size);
    void* buf_b = ctx_.AllocateGPUBuffer(size);
    ASSERT_NE(nullptr, buf_a) << "allocation failed at " << size << " bytes";
    ASSERT_NE(nullptr, buf_b) << "allocation failed at " << size << " bytes";

    SwapCopyTestUtils::FillPatternA(buf_a, size);
    SwapCopyTestUtils::FillPatternB(buf_b, size);

    auto expected_a = SwapCopyTestUtils::CreatePatternB(size);
    auto expected_b = SwapCopyTestUtils::CreatePatternA(size);

    hsa_signal_t signal;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

    ASSERT_EQ(HSA_STATUS_SUCCESS,
              hsa_amd_memory_swap_copy(buf_a, ctx_.gpu_agent, buf_b, ctx_.gpu_agent, size, 0,
                                       nullptr, signal));
    ASSERT_EQ(0, WaitForCompletion(signal, wait_timeout))
        << "size=" << size << ": shader-fallback swap did not complete within the timeout";

    EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_a, expected_a, "buf_a"));
    EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(buf_b, expected_b, "buf_b"));

    hsa_signal_destroy(signal);
    ctx_.Free(buf_a);
    ctx_.Free(buf_b);
  }
}

// A multi-dispatch swap completes via a trailing barrier, so profiling must
// report HSA_STATUS_ERROR rather than a window timing the barrier itself.
TEST_F(SwapCopyTest, TC_SWAP_012_MultiDispatchProfilingReportsNoWindow) {
  SKIP_IF_SWAP_UNSUPPORTED();

  if (!SdmaDisabledByEnvironment() && AgentHasNativeSwap(ctx_.gpu_agent)) {
    rocrtst::SkipCurrentTest(
        "This agent's DMA engine issues the swap packet itself and HSA_ENABLE_SDMA is not 0, so "
        "the shader blit is not reached. Re-run with HSA_ENABLE_SDMA=0 to cover this profiling "
        "path.");
    return;
  }

  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(true));

  // 64 MiB total, submitted both as a single entry (true single-dispatch,
  // must report a real window) and as two entries (forces multi-dispatch).
  constexpr size_t kTotalBytes = 64ull * 1024 * 1024;

  // single_dispatch selects which outcome is expected: a real window, or
  // HSA_STATUS_ERROR.
  auto timed_swap = [&](size_t num_entries, size_t* sizes, bool single_dispatch) -> uint64_t {
    std::vector<void*> a_bufs(num_entries), b_bufs(num_entries);
    std::vector<hsa_agent_t> dst_agents(num_entries, ctx_.gpu_agent);
    for (size_t e = 0; e < num_entries; ++e) {
      a_bufs[e] = ctx_.AllocateGPUBuffer(sizes[e]);
      b_bufs[e] = ctx_.AllocateGPUBuffer(sizes[e]);
      EXPECT_NE(nullptr, a_bufs[e]);
      EXPECT_NE(nullptr, b_bufs[e]);
      // Check before filling: a null buffer here must fail the test (above),
      // not crash the whole binary on a null-pointer write.
      if (a_bufs[e] == nullptr || b_bufs[e] == nullptr) return 0;
      SwapCopyTestUtils::FillPatternA(a_bufs[e], sizes[e]);
      SwapCopyTestUtils::FillPatternB(b_bufs[e], sizes[e]);
    }

    hsa_signal_t signal;
    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

    hsa_amd_memory_copy_op_t op;
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
    op.num_entries = static_cast<uint32_t>(num_entries);
    op.completion_signal = signal;
    op.src_list = a_bufs.data();
    op.src_agent = ctx_.gpu_agent;
    op.dst_list = b_bufs.data();
    op.dst_agent_list = dst_agents.data();
    op.size_list = sizes;

    // A failed submit never queues the trailing barrier that would decrement
    // signal, so waiting on it unconditionally hangs the test forever. Bail
    // out on failure instead of waiting.
    const hsa_status_t submit_status = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);
    EXPECT_EQ(HSA_STATUS_SUCCESS, submit_status);
    if (submit_status != HSA_STATUS_SUCCESS) {
      hsa_signal_destroy(signal);
      for (size_t e = 0; e < num_entries; ++e) {
        ctx_.Free(a_bufs[e]);
        ctx_.Free(b_bufs[e]);
      }
      return 0;
    }
    const hsa_signal_value_t remaining = WaitForCompletion(signal, WaitTimeoutTicks());
    EXPECT_EQ(0, remaining) << "swap did not complete within the timeout";
    if (remaining != 0) {
      // Timed out: the dispatch may still be writing these buffers. Leak
      // them rather than free memory a still-running GPU write could land on.
      return 0;
    }

    hsa_amd_profiling_async_copy_time_t time = {0, 0};
    const hsa_status_t time_status = hsa_amd_profiling_get_async_copy_time(signal, &time);
    uint64_t span = 0;
    if (single_dispatch) {
      EXPECT_EQ(HSA_STATUS_SUCCESS, time_status)
          << "single-dispatch swap must report a real profiling window";
      EXPECT_NE(0u, time.start) << "profiling window start was never populated";
      EXPECT_GT(time.end, time.start) << "profiling window did not advance";
      span = time.end - time.start;
    } else {
      // A multi-dispatch swap completes through a trailing BARRIER_AND, which
      // does not time the copy; out_signal must not claim async-copy
      // profiling support for that shape (see the comment above this test).
      EXPECT_EQ(HSA_STATUS_ERROR, time_status)
          << "multi-dispatch swap must not report a profiling window - the only "
             "signal it carries belongs to the trailing barrier, not the copy";
    }

    hsa_signal_destroy(signal);
    for (size_t e = 0; e < num_entries; ++e) {
      ctx_.Free(a_bufs[e]);
      ctx_.Free(b_bufs[e]);
    }
    return span;
  };

  size_t single_size[1] = {kTotalBytes};
  size_t multi_size[2] = {kTotalBytes / 2, kTotalBytes / 2};

  const uint64_t single_span = timed_swap(1, single_size, /*single_dispatch=*/true);
  timed_swap(2, multi_size, /*single_dispatch=*/false);

  std::cout << "  swap profiling window: single-entry=" << single_span
            << " (see the comment above this test)" << std::endl;

  // Same check with many more reservations: 40 entries of 1 MiB against a
  // single 40 MiB entry, so the sweep also covers a batch that spans two
  // queue reservations rather than only the two-dispatch case above.
  constexpr size_t kManyEntries = 40;
  constexpr size_t kPerEntryBytes = 1ull * 1024 * 1024;
  size_t many_sizes[kManyEntries];
  for (size_t& s : many_sizes) s = kPerEntryBytes;
  size_t one_big_size[1] = {kManyEntries * kPerEntryBytes};

  const uint64_t one_big_span = timed_swap(1, one_big_size, /*single_dispatch=*/true);
  timed_swap(kManyEntries, many_sizes, /*single_dispatch=*/false);

  std::cout << "  swap profiling window: one-entry=" << one_big_span
            << " (see the comment above this test for what this window does and does "
            << "not cover)" << std::endl;

  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(false));
}

// Regression: a reservation sized to use every queue slot could leave no room
// for the trailing barrier, so out_signal never decrements. Sweeps entry
// counts around every plausible reservation-size boundary.
TEST_F(SwapCopyTest, TC_SWAP_013_EntryCountSweepNeverLosesTheTrailingBarrier) {
  SKIP_IF_SWAP_UNSUPPORTED();

  if (!SdmaDisabledByEnvironment()) {
    rocrtst::SkipCurrentTest(
        "HSA_ENABLE_SDMA=0 is not set; this regression only exercises the shader-blit swap "
        "path's reservation accounting, which an SDMA swap packet bypasses entirely.");
    return;
  }

  constexpr size_t kEntryBytes = 16;
  constexpr uint32_t kEntryCounts[] = {31,   32,   33,   63,   64,   65,   255,  256,  257,
                                       511,  512,  513,  1023, 1024, 1025, 2047, 2048, 2049};

  const uint64_t timeout_ticks = WaitTimeoutTicks();

  for (uint32_t num_entries : kEntryCounts) {
    std::vector<void*> a_bufs(num_entries), b_bufs(num_entries);
    std::vector<size_t> sizes(num_entries, kEntryBytes);
    std::vector<hsa_agent_t> dst_agents(num_entries, ctx_.gpu_agent);
    bool alloc_ok = true;
    for (uint32_t e = 0; e < num_entries; ++e) {
      a_bufs[e] = ctx_.AllocateGPUBuffer(kEntryBytes);
      b_bufs[e] = ctx_.AllocateGPUBuffer(kEntryBytes);
      if (a_bufs[e] == nullptr || b_bufs[e] == nullptr) {
        // Check before filling: do not write through a null pointer.
        alloc_ok = false;
        continue;
      }
      SwapCopyTestUtils::FillPatternA(a_bufs[e], kEntryBytes);
      SwapCopyTestUtils::FillPatternB(b_bufs[e], kEntryBytes);
    }
    ASSERT_TRUE(alloc_ok) << "num_entries=" << num_entries;

    hsa_signal_t signal;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal))
        << "num_entries=" << num_entries;

    hsa_amd_memory_copy_op_t op;
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
    op.num_entries = num_entries;
    op.completion_signal = signal;
    op.src_list = a_bufs.data();
    op.src_agent = ctx_.gpu_agent;
    op.dst_list = b_bufs.data();
    op.dst_agent_list = dst_agents.data();
    op.size_list = sizes.data();

    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr))
        << "num_entries=" << num_entries;

    const hsa_signal_value_t remaining = WaitForCompletion(signal, timeout_ticks);
    ASSERT_EQ(0, remaining)
        << "num_entries=" << num_entries << ": completion signal never reached 0 within the "
        << "timeout - the trailing barrier that decrements it was likely never queued";

    auto expected_a = SwapCopyTestUtils::CreatePatternB(kEntryBytes);
    auto expected_b = SwapCopyTestUtils::CreatePatternA(kEntryBytes);
    for (uint32_t e = 0; e < num_entries; ++e) {
      EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(a_bufs[e], expected_a, "a"))
          << "num_entries=" << num_entries << " entry=" << e;
      EXPECT_TRUE(SwapCopyTestUtils::VerifyPattern(b_bufs[e], expected_b, "b"))
          << "num_entries=" << num_entries << " entry=" << e;
    }

    hsa_signal_destroy(signal);
    for (uint32_t e = 0; e < num_entries; ++e) {
      ctx_.Free(a_bufs[e]);
      ctx_.Free(b_bufs[e]);
    }
  }
}

// Regression: a signal handle reused across submissions must not still
// report an earlier profiled copy's window for a later one.
TEST_F(SwapCopyTest, TC_SWAP_014_ReusedSignalDoesNotLeakAPriorProfilingWindow) {
  SKIP_IF_SWAP_UNSUPPORTED();

  if (!SdmaDisabledByEnvironment() && AgentHasNativeSwap(ctx_.gpu_agent)) {
    rocrtst::SkipCurrentTest(
        "This agent's DMA engine issues the swap packet itself and HSA_ENABLE_SDMA is not 0, so "
        "the shader blit is not reached. Re-run with HSA_ENABLE_SDMA=0 to cover this profiling "
        "path.");
    return;
  }

  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(true));

  constexpr size_t kSingleDispatchBytes = 1ull * 1024 * 1024;
  constexpr size_t kMultiDispatchBytes = 64ull * 1024 * 1024;

  hsa_signal_t signal;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

  const uint64_t wait_timeout = WaitTimeoutTicks();

  // First: a true single-dispatch swap on this handle, profiled successfully.
  {
    void* a_buf = ctx_.AllocateGPUBuffer(kSingleDispatchBytes);
    void* b_buf = ctx_.AllocateGPUBuffer(kSingleDispatchBytes);
    ASSERT_NE(nullptr, a_buf);
    ASSERT_NE(nullptr, b_buf);
    SwapCopyTestUtils::FillPatternA(a_buf, kSingleDispatchBytes);
    SwapCopyTestUtils::FillPatternB(b_buf, kSingleDispatchBytes);

    hsa_amd_memory_copy_op_t op;
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
    op.completion_signal = signal;
    op.src = a_buf;
    op.src_agent = ctx_.gpu_agent;
    op.dst_agent = ctx_.gpu_agent;
    op.dst = b_buf;
    op.src_size = kSingleDispatchBytes;
    op.dst_size = kSingleDispatchBytes;

    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr));
    ASSERT_EQ(0, WaitForCompletion(signal, wait_timeout))
        << "single-dispatch swap did not complete within the timeout";

    hsa_amd_profiling_async_copy_time_t time = {0, 0};
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_get_async_copy_time(signal, &time))
        << "the first, true single-dispatch copy on this handle must report a window";

    ctx_.Free(a_buf);
    ctx_.Free(b_buf);
  }

  // Reuse the handle for a multi-dispatch swap; the query on it must now fail.
  hsa_signal_store_relaxed(signal, 1);
  {
    constexpr size_t kEntryBytes = kMultiDispatchBytes / 2;
    void* a_bufs[2] = {ctx_.AllocateGPUBuffer(kEntryBytes), ctx_.AllocateGPUBuffer(kEntryBytes)};
    void* b_bufs[2] = {ctx_.AllocateGPUBuffer(kEntryBytes), ctx_.AllocateGPUBuffer(kEntryBytes)};
    size_t sizes[2] = {kEntryBytes, kEntryBytes};
    hsa_agent_t dst_agents[2] = {ctx_.gpu_agent, ctx_.gpu_agent};
    for (int e = 0; e < 2; ++e) {
      ASSERT_NE(nullptr, a_bufs[e]);
      ASSERT_NE(nullptr, b_bufs[e]);
      SwapCopyTestUtils::FillPatternA(a_bufs[e], kEntryBytes);
      SwapCopyTestUtils::FillPatternB(b_bufs[e], kEntryBytes);
    }

    hsa_amd_memory_copy_op_t op;
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
    op.num_entries = 2;
    op.completion_signal = signal;
    op.src_list = a_bufs;
    op.src_agent = ctx_.gpu_agent;
    op.dst_list = b_bufs;
    op.dst_agent_list = dst_agents;
    op.size_list = sizes;

    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr));
    ASSERT_EQ(0, WaitForCompletion(signal, wait_timeout))
        << "multi-dispatch swap did not complete within the timeout";

    hsa_amd_profiling_async_copy_time_t time = {0, 0};
    EXPECT_EQ(HSA_STATUS_ERROR, hsa_amd_profiling_get_async_copy_time(signal, &time))
        << "a multi-dispatch swap on a reused handle must not report the earlier, "
           "unrelated single-dispatch copy's profiling window";

    for (int e = 0; e < 2; ++e) {
      ctx_.Free(a_bufs[e]);
      ctx_.Free(b_bufs[e]);
    }
  }

  hsa_signal_destroy(signal);
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(false));
}

// No main() here. These register with the rocrtst64 binary's own gtest main,
// as every other file in this directory does.
